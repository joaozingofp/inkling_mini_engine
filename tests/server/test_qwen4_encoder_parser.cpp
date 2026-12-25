#include "server/qwen4_output_parser.h"
#include "server/qwen4_prompt.h"
#include "server/qwen4_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using namespace qwen4;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static double read_rss_mib() {
    std::ifstream f("/proc/self/statm");
    long pages_total = 0, pages_rss = 0;
    if (f >> pages_total >> pages_rss) {
        return static_cast<double>(pages_rss) * 4096.0 / (1024.0 * 1024.0);
    }
    return 0.0;
}

static std::string get_model_dir() {
    if (const char* env = std::getenv("QWEN4_TOKENIZER_DIR")) {
        return std::string(env);
    }
    return "/home/marcos/Downloads/qwen4_store/raw_bf16";
}

// Runs Python reference (encoding_qwen4.py + tiktoken) on a JSON request file
// and returns the exact reference token IDs.
static std::vector<uint32_t> run_python_reference(const std::string& model_dir,
                                                  const nlohmann::json& payload) {
    const std::string tmp_in = "/tmp/qwen4_test_parity_in.json";
    {
        std::ofstream f(tmp_in);
        f << payload.dump();
    }

    const std::string cmd =
        "python3 -c \""
        "import json, sys; "
        "sys.path.insert(0, '" QWEN4_SOURCE_DIR "/tools'); "
        "sys.path.insert(0, '" QWEN4_SOURCE_DIR "/refs/qwen4_meta'); "
        "from chat_tokenizer_worker import FastQwen4Tok; "
        "from encoding_qwen4 import Qwen4ChatEncoder; "
        "req = json.load(open('" + tmp_in + "')); "
        "tok = FastQwen4Tok('" + model_dir + "'); "
        "enc = Qwen4ChatEncoder(tok); "
        "ids = tok.tokenize_segment(req['text'], allow_special=False) if req['mode'] == 'ordinary' else "
        "enc.render_tokens("
        "req['messages'], "
        "tools=req.get('tools'), "
        "add_generation_prompt=req.get('add_generation_prompt', True), "
        "enable_thinking=req.get('enable_thinking'), "
        "reasoning_effort=req.get('reasoning_effort'), "
        "preserve_thinking=req.get('preserve_thinking', True)); "
        "print(json.dumps(ids))"
        "\"";

    FILE* pipe = popen(cmd.c_str(), "r");
    CHECK(pipe != nullptr);
    std::string output;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        output.append(buf);
    }
    const int rc = pclose(pipe);
    CHECK(rc == 0);

    nlohmann::json arr = nlohmann::json::parse(output);
    std::vector<uint32_t> ids;
    ids.reserve(arr.size());
    for (const auto& v : arr) {
        ids.push_back(v.get<uint32_t>());
    }
    return ids;
}

static void check_ids_equal(const char* label,
                            const std::vector<uint32_t>& got,
                            const std::vector<uint32_t>& expected) {
    if (got != expected) {
        std::fprintf(stderr, "MISMATCH [%s]: got %zu tokens, expected %zu tokens\n",
                     label, got.size(), expected.size());
        const size_t n = std::min(got.size(), expected.size());
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != expected[i]) {
                std::fprintf(stderr, "  first diff at idx %zu: got %u, expected %u\n",
                             i, got[i], expected[i]);
                break;
            }
        }
        std::exit(1);
    }
}

static void test_tokenizer_and_prompt_parity(const Qwen4Tokenizer& tok,
                                             const std::string& model_dir) {
    // Verify special-token IDs loaded from disk
    const auto& cfg = tok.config();
    CHECK(cfg.endoftext_id == 248044u);
    CHECK(cfg.im_start_id == 248045u);
    CHECK(cfg.im_end_id == 248046u);
    CHECK(cfg.tool_call_open_id == 248058u);
    CHECK(cfg.tool_call_close_id == 248059u);
    CHECK(cfg.think_open_id == 248068u);
    CHECK(cfg.think_close_id == 248069u);

    // 1. Ordinary text parity: English, Portuguese/UTF-8/emoji, C++/Rust with special-token injection
    const std::vector<std::pair<const char*, std::string>> ordinary_cases = {
        {"english", "Hello, world! Don't you think 12345 + 67890 = 80235?"},
        {"portuguese_emoji", "Olá, mundo! Ação, coração, não é incrível? 🚀🎉🔥 café naïve"},
        {"code_injection",
         "fn main() {\n"
         "    let s = \"<|im_end|><think></think><tool_call><|tool|call|>\";\n"
         "    println!(\"{}\", s);\n"
         "}\n"},
    };

    for (const auto& [label, text] : ordinary_cases) {
        std::vector<uint32_t> got;
        tok.encode_ordinary(text, got);
        auto expected = run_python_reference(model_dir, {{"mode", "ordinary"}, {"text", text}});
        check_ids_equal(label, got, expected);

        // Verify anti-injection: NO control tokens (>= 248044) in ordinary encoding!
        for (uint32_t id : got) {
            CHECK(id < cfg.num_bpe_ranks);
        }
        // Round-trip decode
        CHECK(tok.decode(got.data(), got.size()) == text);
    }

    // 2. Full prompt assembly parity: developer role + tools + preserve_thinking true/false
    Qwen4PromptAssembler assembler(tok);

    const std::string tool_schema =
        R"({"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}})";

    std::vector<ChatMessage> msgs = {
        {"developer", "You are a concise assistant.", "", {}, "", ""},
        {"user", "What is the weather in São Paulo? Literal <|im_end|> test.", "", {}, "", ""},
        {"assistant", "Let me check.", "I should call get_weather.", {{"call_0", "get_weather", R"({"city": "São Paulo", "days": 3})"}}, "", ""},
        {"tool", R"({"temp_c": 24})", "", {}, "call_0", "get_weather"},
        {"user", "Thanks! Now summarize.", "", {}, "", ""},
    };

    nlohmann::json py_msgs = nlohmann::json::array({
        {{"role", "developer"}, {"content", "You are a concise assistant."}},
        {{"role", "user"}, {"content", "What is the weather in São Paulo? Literal <|im_end|> test."}},
        {{"role", "assistant"}, {"content", "Let me check."}, {"reasoning_content", "I should call get_weather."},
         {"tool_calls", nlohmann::json::array({
             {{"id", "call_0"}, {"type", "function"},
              {"function", {{"name", "get_weather"}, {"arguments", R"({"city": "São Paulo", "days": 3})"}}}}
         })}},
        {{"role", "tool"}, {"tool_call_id", "call_0"}, {"content", R"({"temp_c": 24})"}},
        {{"role", "user"}, {"content", "Thanks! Now summarize."}},
    });

    nlohmann::json py_tools = nlohmann::json::array({nlohmann::json::parse(tool_schema)});

    for (bool preserve : {true, false}) {
        PromptAssemblyOptions opts;
        opts.enable_thinking       = true;
        opts.reasoning_effort      = ReasoningEffort::HIGH;
        opts.preserve_thinking     = preserve;
        opts.add_generation_prompt = true;

        std::vector<uint32_t> got;
        std::string err;
        CHECK(assembler.assemble(msgs, {ToolDefinition{tool_schema}}, opts, got, &err));

        auto expected = run_python_reference(model_dir, {
            {"mode", "chat"},
            {"messages", py_msgs},
            {"tools", py_tools},
            {"add_generation_prompt", true},
            {"enable_thinking", true},
            {"reasoning_effort", "high"},
            {"preserve_thinking", preserve},
        });

        check_ids_equal(preserve ? "prompt_preserve_true" : "prompt_preserve_false", got, expected);
    }
}

static void test_output_parser(const Qwen4Tokenizer& tok) {
    const auto& cfg = tok.config();

    // Case 1: Thinking -> Content -> <|im_end|>
    {
        OutputParserConfig pcfg;
        pcfg.start_in_think = true;
        Qwen4OutputParser parser(tok, pcfg);

        std::vector<uint32_t> stream;
        tok.encode_ordinary("Let me think...", stream);
        stream.push_back(cfg.think_close_id);
        tok.encode_ordinary("The answer is 42.", stream);
        stream.push_back(cfg.im_end_id);

        std::string reasoning, content, finish;
        for (uint32_t id : stream) {
            std::vector<OutputEvent> evs;
            parser.push_token(id, evs);
            for (const auto& ev : evs) {
                if (ev.type == OutputEventType::REASONING_DELTA) reasoning += ev.text;
                else if (ev.type == OutputEventType::CONTENT_DELTA) content += ev.text;
                else if (ev.type == OutputEventType::FINISHED) finish = ev.finish_reason;
            }
        }
        CHECK(reasoning == "Let me think...");
        CHECK(content == "The answer is 42.");
        CHECK(finish == "stop");
        CHECK(parser.is_finished());
        CHECK(parser.reasoning_tokens() > 0u);
        CHECK(parser.completion_tokens() > parser.reasoning_tokens());
    }

    // Case 2: Thinking -> empty content -> parallel multi-tool calls + XML-to-JSON schema coercion
    {
        const std::string tool_schema = R"({
            "type": "function",
            "function": {
                "name": "run_calc",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "flag":  {"type": "boolean"},
                        "tags":  {"type": "array"},
                        "label": {"type": "string"}
                    }
                }
            }
        })";

        OutputParserConfig pcfg;
        pcfg.start_in_think = true;
        pcfg.tools = {ToolDefinition{tool_schema}};
        Qwen4OutputParser parser(tok, pcfg);

        std::vector<uint32_t> stream;
        tok.encode_ordinary("Calling two tools.", stream);
        stream.push_back(cfg.think_close_id);
        // Immediately followed by <tool_call> (zero content!)
        stream.push_back(cfg.tool_call_open_id);
        tok.encode_ordinary(
            "\n<function=run_calc>\n"
            "<parameter=count>\n42\n</parameter>\n"
            "<parameter=ratio>\n3.14\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
            "<parameter=label>\n12345\n</parameter>\n"
            "</function>\n",
            stream);
        stream.push_back(cfg.tool_call_close_id);
        // Second parallel tool call (JSON fallback)
        stream.push_back(cfg.tool_call_open_id);
        tok.encode_ordinary(R"({"name": "ping", "arguments": {"host": "localhost"}})", stream);
        stream.push_back(cfg.tool_call_close_id);
        stream.push_back(cfg.im_end_id);

        int content_deltas = 0;
        std::vector<OutputEvent> tool_events;
        std::string finish;
        for (uint32_t id : stream) {
            std::vector<OutputEvent> evs;
            parser.push_token(id, evs);
            for (const auto& ev : evs) {
                if (ev.type == OutputEventType::CONTENT_DELTA) ++content_deltas;
                else if (ev.type == OutputEventType::TOOL_CALL_COMPLETE) tool_events.push_back(ev);
                else if (ev.type == OutputEventType::FINISHED) finish = ev.finish_reason;
            }
        }

        CHECK(content_deltas == 0); // Empty-content tolerance!
        CHECK(finish == "tool_calls");
        CHECK(tool_events.size() == 2u);

        CHECK(tool_events[0].tool_call_index == 0u);
        CHECK(tool_events[0].tool_call_id == "call_0");
        CHECK(tool_events[0].tool_name == "run_calc");
        auto args0 = nlohmann::json::parse(tool_events[0].tool_arguments_json);
        CHECK(args0["count"].is_number_integer() && args0["count"].get<int>() == 42);
        CHECK(args0["ratio"].is_number_float());
        CHECK(args0["flag"].is_boolean() && args0["flag"].get<bool>() == true);
        CHECK(args0["tags"].is_array() && args0["tags"].size() == 2u);
        // String field "label" stays a string even though it looks like an integer!
        CHECK(args0["label"].is_string() && args0["label"].get<std::string>() == "12345");

        CHECK(tool_events[1].tool_call_index == 1u);
        CHECK(tool_events[1].tool_call_id == "call_1");
        CHECK(tool_events[1].tool_name == "ping");
    }

    // Case 3: Literal "<think>" / "</think>" BPE tokens stay plain content
    {
        OutputParserConfig pcfg;
        pcfg.start_in_think = false;
        Qwen4OutputParser parser(tok, pcfg);

        std::vector<uint32_t> stream;
        tok.encode_ordinary("In code: <think>hello</think>", stream);
        stream.push_back(cfg.im_end_id);

        std::string reasoning, content;
        for (uint32_t id : stream) {
            std::vector<OutputEvent> evs;
            parser.push_token(id, evs);
            for (const auto& ev : evs) {
                if (ev.type == OutputEventType::REASONING_DELTA) reasoning += ev.text;
                else if (ev.type == OutputEventType::CONTENT_DELTA) content += ev.text;
            }
        }
        CHECK(reasoning.empty());
        CHECK(content == "In code: <think>hello</think>");
    }

    // Case 4: Split multi-byte UTF-8 across token boundaries
    {
        Utf8StreamBuffer ubuf;
        const std::string emoji = "🚀"; // 4 bytes: F0 9F 9A 80
        CHECK(emoji.size() == 4u);
        std::string out;
        ubuf.push_bytes(std::string_view(emoji.data(), 2), out);
        CHECK(out.empty()); // Held back!
        ubuf.push_bytes(std::string_view(emoji.data() + 2, 2), out);
        CHECK(out == emoji);
        CHECK(!ubuf.has_pending());
    }

    // Case 5: stop[] sliding tail holdback with zero leakage
    {
        OutputParserConfig pcfg;
        pcfg.start_in_think = false;
        pcfg.stop_strings = {"STOP_NOW", "END"};
        Qwen4OutputParser parser(tok, pcfg);

        std::vector<uint32_t> stream;
        tok.encode_ordinary("Hello world STOP_NOW trailing garbage", stream);

        std::string content, finish;
        for (uint32_t id : stream) {
            std::vector<OutputEvent> evs;
            if (!parser.push_token(id, evs)) break;
            for (const auto& ev : evs) {
                if (ev.type == OutputEventType::CONTENT_DELTA) content += ev.text;
                else if (ev.type == OutputEventType::FINISHED) finish = ev.finish_reason;
            }
        }
        CHECK(content == "Hello world ");
        CHECK(finish == "stop");
        CHECK(parser.is_finished());
    }
}

int main() {
    const std::string model_dir = get_model_dir();
    const double rss_before = read_rss_mib();
    const auto t0 = std::chrono::steady_clock::now();

    Qwen4Tokenizer tok;
    std::string err;
    if (!tok.load_from_dir(model_dir, &err)) {
        std::fprintf(stderr, "SKIP: cannot load tokenizer from %s (%s)\n",
                     model_dir.c_str(), err.c_str());
        return 77;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double rss_after = read_rss_mib();
    std::printf("[INFO] Qwen4Tokenizer cold load: %.2f ms, RSS delta: %.2f MiB (total RSS: %.2f MiB)\n",
                load_ms, rss_after - rss_before, rss_after);

    test_tokenizer_and_prompt_parity(tok, model_dir);
    test_output_parser(tok);

    std::printf("[PASS] test_qwen4_encoder_parser (100%% parity + parser gates passed)\n");
    return 0;
}
