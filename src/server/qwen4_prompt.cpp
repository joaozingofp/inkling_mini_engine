#include "server/qwen4_prompt.h"

#include <algorithm>
#include <cctype>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace qwen4 {

namespace {

std::string trim_whitespace(std::string_view s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

// Dumps JSON with Python's default separators (", ", ": ") and ensure_ascii=False
// so tool schemas and non-string parameter values match encoding_qwen4.py byte-for-byte.
void dump_python_json_impl(const nlohmann::json& j, std::string& out) {
    if (j.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) out.append(", ");
            first = false;
            out.append(nlohmann::json(it.key()).dump(-1, ' ', false));
            out.append(": ");
            dump_python_json_impl(it.value(), out);
        }
        out.push_back('}');
    } else if (j.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) out.append(", ");
            dump_python_json_impl(j[i], out);
        }
        out.push_back(']');
    } else {
        out.append(j.dump(-1, ' ', false));
    }
}

std::string dump_python_json(const nlohmann::json& j) {
    std::string out;
    dump_python_json_impl(j, out);
    return out;
}

std::vector<ChatMessage> reorder_tool_results(const std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> out;
    out.reserve(msgs.size());
    std::unordered_map<std::string, size_t> id_pos;

    size_t i = 0;
    const size_t n = msgs.size();
    while (i < n) {
        const auto& m = msgs[i];
        if (m.role == "assistant") {
            id_pos.clear();
            for (size_t pos = 0; pos < m.tool_calls.size(); ++pos) {
                if (!m.tool_calls[pos].id.empty() &&
                    id_pos.find(m.tool_calls[pos].id) == id_pos.end()) {
                    id_pos[m.tool_calls[pos].id] = pos + 1u;
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (m.role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }

        struct RunItem {
            size_t pos;
            size_t off;
            const ChatMessage* msg;
        };
        std::vector<RunItem> run;
        size_t off = 0;
        bool unresolved = false;
        while (i < n && msgs[i].role == "tool") {
            auto it = id_pos.find(msgs[i].tool_call_id);
            if (it == id_pos.end()) {
                unresolved = true;
                run.push_back(RunItem{0u, off, &msgs[i]});
            } else {
                run.push_back(RunItem{it->second, off, &msgs[i]});
            }
            ++off;
            ++i;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                return a.pos < b.pos;
            });
        }
        for (const auto& item : run) {
            out.push_back(*item.msg);
        }
    }
    return out;
}

} // namespace

bool Qwen4PromptAssembler::assemble(const std::vector<ChatMessage>& messages,
                                    const std::vector<ToolDefinition>& tools,
                                    const PromptAssemblyOptions& opts,
                                    std::vector<uint32_t>& out_tokens,
                                    std::string* err) const {
    if (!tok_.is_loaded()) {
        if (err) *err = "tokenizer is not loaded";
        return false;
    }

    const TokenizerConfig& cfg = tok_.config();

    // 1. Resolve effective reasoning effort.
    ReasoningEffort effort = opts.reasoning_effort;
    if (!opts.enable_thinking) {
        effort = ReasoningEffort::OFF;
    }

    // 2. Normalize messages (developer -> system, validate roles, preserve_thinking).
    std::vector<ChatMessage> msgs = messages;
    for (auto& m : msgs) {
        if (m.role == "developer") {
            m.role = "system";
        }
        if (m.role != "system" && m.role != "user" &&
            m.role != "assistant" && m.role != "tool") {
            if (err) *err = "unsupported message role: '" + m.role + "'";
            return false;
        }
    }

    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[static_cast<size_t>(i)].role == "user") {
                last_user = i;
                break;
            }
        }
        for (int i = 0; i < last_user; ++i) {
            if (msgs[static_cast<size_t>(i)].role == "assistant") {
                msgs[static_cast<size_t>(i)].reasoning_content.clear();
            }
        }
    }

    msgs = reorder_tool_results(msgs);

    // 3. Normalize tools JSON.
    std::vector<std::string> tools_norm;
    tools_norm.reserve(tools.size());
    for (const auto& t : tools) {
        try {
            nlohmann::json j = nlohmann::json::parse(t.schema_json);
            if (!j.is_object()) {
                if (err) *err = "tool schema must be a JSON object";
                return false;
            }
            if (j.contains("type") && j["type"] == "function" && j.contains("function")) {
                tools_norm.push_back(dump_python_json(j));
            } else if (j.contains("function")) {
                nlohmann::json wrapped = {{"type", "function"}, {"function", j["function"]}};
                tools_norm.push_back(dump_python_json(wrapped));
            } else {
                nlohmann::json wrapped = {{"type", "function"}, {"function", j}};
                tools_norm.push_back(dump_python_json(wrapped));
            }
        } catch (const std::exception& ex) {
            if (err) *err = std::string("invalid tool schema JSON: ") + ex.what();
            return false;
        }
    }

    // 4. Insert leading reasoning-effort system message.
    ChatMessage effort_msg;
    effort_msg.role = "system";
    effort_msg.content = std::string("Reasoning effort is set to ") +
                         reasoning_effort_to_string(effort) + ".";
    msgs.insert(msgs.begin(), std::move(effort_msg));

    const bool has_tools = !tools_norm.empty();

    // 5. Render directly into token IDs.
    out_tokens.clear();

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "system") {
            out_tokens.push_back(cfg.im_start_id);
            tok_.encode_ordinary("system\n", out_tokens);
            tok_.encode_ordinary(m.content, out_tokens);

            if (has_tools && i == 0u) {
                if (!m.content.empty()) {
                    tok_.encode_ordinary("\n\n", out_tokens);
                }
                tok_.encode_ordinary(
                    "# Tools\n\n"
                    "You may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n"
                    "<tools>\n",
                    out_tokens);
                for (const auto& ts : tools_norm) {
                    tok_.encode_ordinary(ts, out_tokens);
                    tok_.encode_ordinary("\n", out_tokens);
                }
                tok_.encode_ordinary(
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                    out_tokens);
                out_tokens.push_back(cfg.tool_call_open_id);
                tok_.encode_ordinary("\n", out_tokens);
                tok_.encode_ordinary(
                    "<function={function-name}>\n"
                    "<parameter={parameter-name}>\n"
                    "{parameter-value}\n"
                    "</parameter>\n"
                    "</function>\n",
                    out_tokens);
                out_tokens.push_back(cfg.tool_call_close_id);
            }

            out_tokens.push_back(cfg.im_end_id);
            tok_.encode_ordinary("\n", out_tokens);
        } else if (m.role == "user") {
            out_tokens.push_back(cfg.im_start_id);
            tok_.encode_ordinary("user\n", out_tokens);
            tok_.encode_ordinary(m.content, out_tokens);
            out_tokens.push_back(cfg.im_end_id);
            tok_.encode_ordinary("\n", out_tokens);
        } else if (m.role == "tool") {
            out_tokens.push_back(cfg.im_start_id);
            tok_.encode_ordinary("tool\n", out_tokens);
            tok_.encode_ordinary(m.content, out_tokens);
            tok_.encode_ordinary("\n", out_tokens);
            out_tokens.push_back(cfg.im_end_id);
            tok_.encode_ordinary("\n", out_tokens);
        } else if (m.role == "assistant") {
            out_tokens.push_back(cfg.im_start_id);
            tok_.encode_ordinary("assistant\n", out_tokens);

            const std::string reasoning_trimmed = trim_whitespace(m.reasoning_content);
            const std::string content_trimmed   = trim_whitespace(m.content);

            out_tokens.push_back(cfg.think_open_id);
            tok_.encode_ordinary(reasoning_trimmed, out_tokens);
            out_tokens.push_back(cfg.think_close_id);

            tok_.encode_ordinary(content_trimmed, out_tokens);

            for (const auto& tc : m.tool_calls) {
                std::string body;
                body.append("<function=");
                body.append(tc.name);
                body.append(">\n");

                if (!tc.arguments_json.empty()) {
                    try {
                        nlohmann::json args = nlohmann::json::parse(tc.arguments_json);
                        if (args.is_object()) {
                            for (auto it = args.begin(); it != args.end(); ++it) {
                                body.append("<parameter=");
                                body.append(it.key());
                                body.append(">\n");
                                if (it.value().is_string()) {
                                    body.append(it.value().get<std::string>());
                                } else {
                                    body.append(dump_python_json(it.value()));
                                }
                                body.append("\n</parameter>\n");
                            }
                        }
                    } catch (const std::exception& ex) {
                        if (err) *err = std::string("invalid tool_call arguments JSON: ") + ex.what();
                        return false;
                    }
                }
                body.append("</function>\n");

                out_tokens.push_back(cfg.tool_call_open_id);
                tok_.encode_ordinary("\n", out_tokens);
                tok_.encode_ordinary(body, out_tokens);
                out_tokens.push_back(cfg.tool_call_close_id);
            }

            out_tokens.push_back(cfg.im_end_id);
            tok_.encode_ordinary("\n", out_tokens);
        }
    }

    // 6. Optional generation prompt.
    if (opts.add_generation_prompt) {
        out_tokens.push_back(cfg.im_start_id);
        tok_.encode_ordinary("assistant\n", out_tokens);
        out_tokens.push_back(cfg.think_open_id);
        if (effort == ReasoningEffort::OFF) {
            out_tokens.push_back(cfg.think_close_id);
        }
    }

    return true;
}

} // namespace qwen4
