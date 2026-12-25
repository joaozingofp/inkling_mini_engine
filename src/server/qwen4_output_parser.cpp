#include "server/qwen4_output_parser.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

#include <nlohmann/json.hpp>

namespace qwen4 {

namespace {

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

// Coerces a raw parameter value string according to its JSON Schema type.
// Never throws; falls back to string if coercion fails.
nlohmann::json coerce_param_value(std::string_view raw_val, const std::string& schema_type) {
    if (schema_type == "string") {
        return std::string(raw_val);
    }

    const std::string trimmed = trim_ws(raw_val);

    if (schema_type == "boolean") {
        if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE") return true;
        if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE") return false;
        return std::string(raw_val);
    }

    if (schema_type == "integer") {
        if (!trimmed.empty()) {
            char* endptr = nullptr;
            long long v = std::strtoll(trimmed.c_str(), &endptr, 10);
            if (endptr && *endptr == '\0') {
                return static_cast<int64_t>(v);
            }
        }
        return std::string(raw_val);
    }

    if (schema_type == "number") {
        if (!trimmed.empty()) {
            char* endptr = nullptr;
            double v = std::strtod(trimmed.c_str(), &endptr);
            if (endptr && *endptr == '\0') {
                return v;
            }
        }
        return std::string(raw_val);
    }

    if (schema_type == "object" || schema_type == "array") {
        try {
            nlohmann::json parsed = nlohmann::json::parse(trimmed);
            if ((schema_type == "object" && parsed.is_object()) ||
                (schema_type == "array" && parsed.is_array())) {
                return parsed;
            }
        } catch (...) {
        }
        return std::string(raw_val);
    }

    // No explicit schema type: match encoding_qwen4.py (_parse_parameters):
    // try json.loads(value), fallback to raw string.
    if (!trimmed.empty()) {
        try {
            return nlohmann::json::parse(trimmed);
        } catch (...) {
        }
    }
    return std::string(raw_val);
}

// Hand-written XML tool-call parser (zero std::regex):
//   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
bool parse_xml_tool_call(std::string_view payload,
                         std::string& out_name,
                         std::vector<std::pair<std::string, std::string>>& out_params) {
    const std::string_view fn_open = "<function=";
    const size_t fn_pos = payload.find(fn_open);
    if (fn_pos == std::string_view::npos) return false;

    const size_t name_start = fn_pos + fn_open.size();
    const size_t name_end = payload.find('>', name_start);
    if (name_end == std::string_view::npos) return false;

    out_name = trim_ws(payload.substr(name_start, name_end - name_start));
    if (out_name.empty()) return false;

    size_t body_start = name_end + 1u;
    if (body_start < payload.size() && payload[body_start] == '\r') ++body_start;
    if (body_start < payload.size() && payload[body_start] == '\n') ++body_start;

    const size_t fn_close = payload.rfind("</function>");
    const size_t body_end = (fn_close != std::string_view::npos && fn_close >= body_start)
        ? fn_close
        : payload.size();

    const std::string_view body = payload.substr(body_start, body_end - body_start);

    const std::string_view p_open  = "<parameter=";
    const std::string_view p_close = "</parameter>";

    size_t pos = 0;
    while (pos < body.size()) {
        const size_t p_pos = body.find(p_open, pos);
        if (p_pos == std::string_view::npos) break;

        const size_t k_start = p_pos + p_open.size();
        const size_t k_end = body.find('>', k_start);
        if (k_end == std::string_view::npos) break;

        std::string key = trim_ws(body.substr(k_start, k_end - k_start));
        size_t v_start = k_end + 1u;
        if (v_start < body.size() && body[v_start] == '\r') ++v_start;
        if (v_start < body.size() && body[v_start] == '\n') ++v_start;

        const size_t c_pos = body.find(p_close, v_start);
        if (c_pos == std::string_view::npos) break;

        size_t v_end = c_pos;
        if (v_end > v_start && body[v_end - 1u] == '\n') --v_end;
        if (v_end > v_start && body[v_end - 1u] == '\r') --v_end;

        out_params.emplace_back(std::move(key), std::string(body.substr(v_start, v_end - v_start)));
        pos = c_pos + p_close.size();
    }

    return true;
}

// Adjusts `len` downward so it does not split a multi-byte UTF-8 codepoint.
size_t utf8_safe_prefix_len(const std::string& s, size_t len) noexcept {
    if (len >= s.size()) return s.size();
    while (len > 0 && (static_cast<uint8_t>(s[len]) & 0xC0u) == 0x80u) {
        --len;
    }
    return len;
}

} // namespace

Qwen4OutputParser::Qwen4OutputParser(const Qwen4Tokenizer& tokenizer,
                                     const OutputParserConfig& cfg)
    : tok_(tokenizer),
      cfg_(tokenizer.config()),
      state_(cfg.start_in_think ? State::THINKING : State::CONTENT) {
    for (const auto& s : cfg.stop_strings) {
        if (!s.empty() && stop_strings_.size() < 4u) {
            stop_strings_.push_back(s);
            if (s.size() > max_stop_len_) max_stop_len_ = s.size();
        }
    }
    parse_tool_schemas(cfg.tools);
}

void Qwen4OutputParser::parse_tool_schemas(const std::vector<ToolDefinition>& tools) {
    for (const auto& t : tools) {
        try {
            nlohmann::json j = nlohmann::json::parse(t.schema_json);
            const nlohmann::json* fn = nullptr;
            if (j.is_object() && j.contains("function") && j["function"].is_object()) {
                fn = &j["function"];
            } else if (j.is_object() && j.contains("name")) {
                fn = &j;
            }
            if (!fn || !fn->contains("name") || !(*fn)["name"].is_string()) continue;
            const std::string fn_name = (*fn)["name"].get<std::string>();
            ParamTypeMap pmap;
            if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                const auto& params = (*fn)["parameters"];
                if (params.contains("properties") && params["properties"].is_object()) {
                    for (auto it = params["properties"].begin();
                         it != params["properties"].end(); ++it) {
                        if (it.value().is_object() &&
                            it.value().contains("type") &&
                            it.value()["type"].is_string()) {
                            pmap[it.key()] = it.value()["type"].get<std::string>();
                        }
                    }
                }
            }
            tool_param_types_[fn_name] = std::move(pmap);
        } catch (...) {
            // Never crash on malformed schema.
        }
    }
}

void Qwen4OutputParser::emit_finished(const char* reason, std::vector<OutputEvent>& out_events) {
    if (finished_) return;
    finished_ = true;
    OutputEvent ev{};
    ev.type          = OutputEventType::FINISHED;
    ev.finish_reason = reason;
    out_events.push_back(std::move(ev));
}

void Qwen4OutputParser::flush_holdback(OutputEventType delta_type,
                                       std::vector<OutputEvent>& out_events) {
    std::string flushed_utf8;
    utf8_buf_.flush(flushed_utf8);
    if (!flushed_utf8.empty()) {
        holdback_.append(flushed_utf8);
    }
    if (!holdback_.empty()) {
        OutputEvent ev{};
        ev.type = delta_type;
        ev.text = std::move(holdback_);
        holdback_.clear();
        out_events.push_back(std::move(ev));
    }
}

void Qwen4OutputParser::emit_text_with_stop_holdback(std::string_view utf8_chunk,
                                                     OutputEventType delta_type,
                                                     std::vector<OutputEvent>& out_events) {
    if (utf8_chunk.empty()) return;

    if (stop_strings_.empty()) {
        OutputEvent ev{};
        ev.type = delta_type;
        ev.text.assign(utf8_chunk.data(), utf8_chunk.size());
        out_events.push_back(std::move(ev));
        return;
    }

    holdback_.append(utf8_chunk.data(), utf8_chunk.size());

    // Check for earliest stop-string match in holdback_.
    size_t earliest = std::string::npos;
    for (const auto& stop : stop_strings_) {
        const size_t pos = holdback_.find(stop);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
            earliest = pos;
        }
    }

    if (earliest != std::string::npos) {
        if (earliest > 0u) {
            OutputEvent ev{};
            ev.type = delta_type;
            ev.text = holdback_.substr(0, earliest);
            out_events.push_back(std::move(ev));
        }
        holdback_.clear();
        emit_finished(tool_call_count_ > 0u ? "tool_calls" : "stop", out_events);
        return;
    }

    // Hold back up to (max_stop_len_ - 1) trailing bytes so a split stop suffix never leaks.
    const size_t keep = (max_stop_len_ > 1u) ? (max_stop_len_ - 1u) : 0u;
    if (holdback_.size() > keep) {
        const size_t emit_len = utf8_safe_prefix_len(holdback_, holdback_.size() - keep);
        if (emit_len > 0u) {
            OutputEvent ev{};
            ev.type = delta_type;
            ev.text = holdback_.substr(0, emit_len);
            holdback_.erase(0, emit_len);
            out_events.push_back(std::move(ev));
        }
    }
}

void Qwen4OutputParser::finalize_tool_call(std::vector<OutputEvent>& out_events) {
    tool_utf8_buf_.flush(tool_payload_);

    std::string fn_name;
    nlohmann::json args_obj = nlohmann::json::object();

    std::vector<std::pair<std::string, std::string>> xml_params;
    if (parse_xml_tool_call(tool_payload_, fn_name, xml_params)) {
        const auto schema_it = tool_param_types_.find(fn_name);
        for (const auto& [k, v] : xml_params) {
            std::string stype;
            if (schema_it != tool_param_types_.end()) {
                auto pit = schema_it->second.find(k);
                if (pit != schema_it->second.end()) {
                    stype = pit->second;
                }
            }
            args_obj[k] = coerce_param_value(v, stype);
        }
    } else {
        // JSON fallback: {"name": "...", "arguments": {...}}
        try {
            nlohmann::json j = nlohmann::json::parse(trim_ws(tool_payload_));
            if (j.is_object() && j.contains("name") && j["name"].is_string()) {
                fn_name = j["name"].get<std::string>();
                if (j.contains("arguments")) {
                    if (j["arguments"].is_object()) {
                        args_obj = j["arguments"];
                    } else if (j["arguments"].is_string()) {
                        try {
                            auto parsed = nlohmann::json::parse(j["arguments"].get<std::string>());
                            if (parsed.is_object()) args_obj = std::move(parsed);
                        } catch (...) {
                        }
                    }
                }
            }
        } catch (...) {
            // Malformed tool call: never crash; emit empty name/args or ignore.
        }
    }

    tool_payload_.clear();
    tool_utf8_buf_.reset();

    if (!fn_name.empty()) {
        OutputEvent ev{};
        ev.type                = OutputEventType::TOOL_CALL_COMPLETE;
        ev.tool_call_index     = tool_call_count_;
        ev.tool_call_id        = "call_" + std::to_string(tool_call_count_);
        ev.tool_name           = std::move(fn_name);
        ev.tool_arguments_json = args_obj.dump(-1, ' ', false);
        ++tool_call_count_;
        out_events.push_back(std::move(ev));
    }
}

bool Qwen4OutputParser::push_token(uint32_t token_id, std::vector<OutputEvent>& out_events) {
    if (finished_) return false;

    // 1. End-of-turn special tokens.
    if (token_id == cfg_.endoftext_id || token_id == cfg_.im_end_id) {
        if (state_ == State::THINKING) {
            flush_holdback(OutputEventType::REASONING_DELTA, out_events);
        } else if (state_ == State::CONTENT) {
            flush_holdback(OutputEventType::CONTENT_DELTA, out_events);
        } else if (state_ == State::TOOL_CALL) {
            finalize_tool_call(out_events);
        }
        emit_finished(tool_call_count_ > 0u ? "tool_calls" : "stop", out_events);
        return true;
    }

    // 2. Think open / close special tokens.
    if (token_id == cfg_.think_open_id) {
        if (state_ == State::CONTENT) {
            flush_holdback(OutputEventType::CONTENT_DELTA, out_events);
        }
        state_ = State::THINKING;
        ++completion_tokens_;
        return true;
    }
    if (token_id == cfg_.think_close_id) {
        if (state_ == State::THINKING) {
            flush_holdback(OutputEventType::REASONING_DELTA, out_events);
        }
        state_ = State::CONTENT;
        ++completion_tokens_;
        return true;
    }

    // 3. Tool-call open / close special tokens.
    if (token_id == cfg_.tool_call_open_id) {
        if (state_ == State::THINKING) {
            flush_holdback(OutputEventType::REASONING_DELTA, out_events);
        } else if (state_ == State::CONTENT) {
            flush_holdback(OutputEventType::CONTENT_DELTA, out_events);
        }
        tool_payload_.clear();
        tool_utf8_buf_.reset();
        state_ = State::TOOL_CALL;
        ++completion_tokens_;
        return true;
    }
    if (token_id == cfg_.tool_call_close_id) {
        if (state_ == State::TOOL_CALL) {
            finalize_tool_call(out_events);
        }
        state_ = State::CONTENT;
        ++completion_tokens_;
        return true;
    }

    // 4. Ordinary token.
    ++completion_tokens_;
    if (state_ == State::THINKING) {
        ++reasoning_tokens_;
    }

    const std::string_view raw_bytes = tok_.decode_token_bytes(token_id, false);
    if (raw_bytes.empty()) return true;

    if (state_ == State::TOOL_CALL) {
        tool_utf8_buf_.push_bytes(raw_bytes, tool_payload_);
        return true;
    }

    std::string valid_utf8;
    utf8_buf_.push_bytes(raw_bytes, valid_utf8);
    if (!valid_utf8.empty()) {
        const OutputEventType dtype = (state_ == State::THINKING)
            ? OutputEventType::REASONING_DELTA
            : OutputEventType::CONTENT_DELTA;
        emit_text_with_stop_holdback(valid_utf8, dtype, out_events);
    }
    return true;
}

void Qwen4OutputParser::finish_length(std::vector<OutputEvent>& out_events) {
    if (finished_) return;
    if (state_ == State::THINKING) {
        flush_holdback(OutputEventType::REASONING_DELTA, out_events);
    } else if (state_ == State::CONTENT) {
        flush_holdback(OutputEventType::CONTENT_DELTA, out_events);
    } else if (state_ == State::TOOL_CALL) {
        finalize_tool_call(out_events);
    }
    emit_finished("length", out_events);
}

} // namespace qwen4
