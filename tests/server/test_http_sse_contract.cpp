#include "qwen4/engine_backend.h"
#include "qwen4/http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

using namespace qwen4;
using json = nlohmann::json;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

double read_rss_mib() {
    std::ifstream f("/proc/self/statm");
    long pages_total = 0, pages_rss = 0;
    if (f >> pages_total >> pages_rss) {
        return static_cast<double>(pages_rss) * 4096.0 / (1024.0 * 1024.0);
    }
    return 0.0;
}

std::string get_model_dir() {
    if (const char* env = std::getenv("QWEN4_TOKENIZER_DIR")) return std::string(env);
    return "/home/marcos/Downloads/qwen4_store/raw_bf16";
}

class ScriptedMockBackend final : public IEngineBackend {
public:
    std::atomic<bool> lost{false};
    std::atomic<unsigned> aborted{0};
    bool read_m1_head_input(std::span<float> out) override {
        std::fill(out.begin(), out.end(), 7.0f);
        return true;
    }
    void on_turn_aborted() override { ++aborted; }
    bool device_lost() const noexcept override { return lost.load(); }
    explicit ScriptedMockBackend(uint32_t vocab_size) {
        cap_.model_id           = "Qwen4-35B-A3B";
        cap_.model_alias        = "qwen4-local";
        cap_.profile_name       = "mock";
        cap_.vocab_size         = vocab_size;
        cap_.max_context_tokens = 2048u;
        cap_.eos_token_id       = 248044u;
        cap_.has_mtp            = true;
        cap_.max_mtp_depth      = 3u;
        cap_.kvc_dir            = "/tmp/mock_http_kvc";
        cap_.model_sha256.fill(0xABu);
        cap_.engram_sha256.fill(0xCDu);
        cap_.adapter_sha256.fill(0x00u);
    }

    void set_script(std::vector<uint32_t> tokens, int delay_ms_per_step = 0) {
        script_ = std::move(tokens);
        script_pos_ = 0u;
        delay_ms_ = delay_ms_per_step;
    }

    const EngineCapabilities& capabilities() const noexcept override { return cap_; }
    const EngineRuntimeSettings& runtime_settings() const noexcept override { return rt_; }
    bool apply_runtime_settings(const EngineRuntimeSettings& s, std::string*) override {
        rt_ = s;
        return true;
    }
    uint32_t seq_len() const noexcept override { return static_cast<uint32_t>(committed_.size()); }
    std::span<const uint32_t> committed_tokens() const noexcept override { return committed_; }

    bool reset_sequence(std::string*) override {
        committed_.clear();
        return true;
    }

    bool prefill_tokens(const uint32_t* toks, uint32_t count,
                        PrefillBackendStats* out, std::string*) override {
        committed_.insert(committed_.end(), toks, toks + count);
        if (out) {
            out->tokens_prefilled = count;
            out->elapsed_ms = 0.5;
        }
        return true;
    }

    bool read_last_logits(float* out_logits, std::string*) override {
        write_next_script_logits(out_logits);
        return true;
    }

    bool step_greedy_mtp(uint32_t input_token, uint32_t,
                         GreedyMtpStepResult* out, std::string*) override {
        if (delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
        committed_.push_back(input_token);
        out->accepted_count  = 1u;
        out->accepted_drafts = 0u;
        out->tokens[0]       = next_script_token();
        return true;
    }

    bool step_decode_m1_logits(uint32_t input_token, float* out_logits, std::string*) override {
        if (delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
        committed_.push_back(input_token);
        write_next_script_logits(out_logits);
        return true;
    }

    bool step_stochastic_mtp(uint32_t, const ResolvedSamplingParams&,
                             const SamplerStepContext&, SamplerScratch&,
                             StochasticMtpStepResult*, std::string*) override {
        return false;
    }

    bool save_kvc_v2(const std::string& path, std::string*) override {
        saved_kvc_[path] = committed_;
        return true;
    }

    bool load_kvc_v2(const std::string& path, KvcLoadResult* out, std::string* err) override {
        auto it = saved_kvc_.find(path);
        if (it == saved_kvc_.end()) {
            if (err) *err = "not found";
            return false;
        }
        committed_ = it->second;
        if (out) out->restored_seq_len = static_cast<uint32_t>(committed_.size());
        return true;
    }

private:
    uint32_t next_script_token() {
        if (script_pos_ < script_.size()) return script_[script_pos_++];
        return 248046u; // <|im_end|>
    }

    void write_next_script_logits(float* out_logits) {
        std::fill(out_logits, out_logits + cap_.vocab_size, -100.0f);
        const uint32_t tid = next_script_token();
        if (tid < cap_.vocab_size) out_logits[tid] = 100.0f;
    }

    EngineCapabilities cap_{};
    EngineRuntimeSettings rt_{};
    std::vector<uint32_t> committed_;
    std::vector<uint32_t> script_;
    size_t script_pos_ = 0u;
    int delay_ms_ = 0;
    std::unordered_map<std::string, std::vector<uint32_t>> saved_kvc_;
};

struct HttpResp {
    int         status = 0;
    std::string headers;
    std::string body;
};

int connect_local(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    return fd;
}

HttpResp http_req(uint16_t port, const std::string& method, const std::string& path,
                  const std::string& body = "", const std::string& extra_hdrs = "") {
    int fd = connect_local(port);
    std::ostringstream oss;
    oss << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << extra_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    const std::string wire = oss.str();
    CHECK(::send(fd, wire.data(), wire.size(), 0) == static_cast<ssize_t>(wire.size()));

    std::string raw;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    HttpResp r;
    const size_t sep = raw.find("\r\n\r\n");
    CHECK(sep != std::string::npos);
    r.headers = raw.substr(0, sep);
    r.body    = raw.substr(sep + 4u);
    const size_t sp1 = r.headers.find(' ');
    CHECK(sp1 != std::string::npos);
    r.status = std::stoi(r.headers.substr(sp1 + 1u, 3u));
    return r;
}

} // namespace

int main() {
    Qwen4Tokenizer tok;
    std::string err;
    if (!tok.load_from_dir(get_model_dir(), &err)) {
        std::fprintf(stderr, "SKIP: cannot load tokenizer (%s)\n", err.c_str());
        return 77;
    }

    const double rss_before_srv = read_rss_mib();
    ScriptedMockBackend backend(tok.config().vocab_size);
    ServerRuntimeSettings settings;
    settings.capabilities = backend.capabilities();
    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0u; // ephemeral

    HttpServer server(backend, tok, settings, cfg);
    CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CHECK(port > 0u);
    const double rss_after_srv = read_rss_mib();
    std::printf("[INFO] Mock HttpServer extra RSS: %.2f MiB (port=%u)\n",
                rss_after_srv - rss_before_srv, port);

    // 1. GET /health, GET /v1/models, GET /v1/models/{id}, OPTIONS CORS
    {
        auto r = http_req(port, "GET", "/health");
        CHECK(r.status == 200);
        auto j = json::parse(r.body);
        CHECK(j["status"] == "ok" && j["busy"] == false && j["model"] == "Qwen4-35B-A3B");

        auto m = http_req(port, "GET", "/v1/models");
        CHECK(m.status == 200);
        auto mj = json::parse(m.body);
        CHECK(mj["object"] == "list" && mj["data"].size() == 2u);

        CHECK(http_req(port, "GET", "/v1/models/qwen4-local").status == 200);
        CHECK(http_req(port, "GET", "/v1/models/unknown-model").status == 404);

        auto opt = http_req(port, "OPTIONS", "/v1/chat/completions");
        CHECK(opt.status == 204);
        CHECK(opt.headers.find("Access-Control-Allow-Origin: *") != std::string::npos);
    }

    // 2. Streaming SSE (include_usage: true): role + reasoning + empty content + parallel tool_calls + usage + [DONE]
    {
        const auto& tcfg = tok.config();
        std::vector<uint32_t> script;
        tok.encode_ordinary("Thinking...", script);
        script.push_back(tcfg.think_close_id);
        script.push_back(tcfg.tool_call_open_id);
        tok.encode_ordinary("\n<function=add>\n<parameter=a>\n2\n</parameter>\n</function>\n", script);
        script.push_back(tcfg.tool_call_close_id);
        script.push_back(tcfg.tool_call_open_id);
        tok.encode_ordinary("\n<function=mul>\n<parameter=b>\n3\n</parameter>\n</function>\n", script);
        script.push_back(tcfg.tool_call_close_id);
        script.push_back(tcfg.im_end_id);
        backend.set_script(script);

        json req = {
            {"model", "Qwen4-35B-A3B"},
            {"messages", json::array({{{"role", "user"}, {"content", "Compute"}}})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
            {"temperature", 0.0},
        };
        auto r = http_req(port, "POST", "/v1/chat/completions", req.dump());
        CHECK(r.status == 200);
        CHECK(r.headers.find("text/event-stream") != std::string::npos);
        CHECK(r.body.find("\"role\":\"assistant\"") != std::string::npos);
        CHECK(r.body.find("\"reasoning_content\"") != std::string::npos);
        CHECK(r.body.find("\"call_0\"") != std::string::npos);
        CHECK(r.body.find("\"call_1\"") != std::string::npos);
        CHECK(r.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(r.body.find("\"reasoning_tokens\"") != std::string::npos);
        CHECK(r.body.find("data: [DONE]\n\n") != std::string::npos);
    }

    // 3. Non-streaming JSON: reasoning_effort "none" -> "off", stop[]
    {
        std::vector<uint32_t> script;
        tok.encode_ordinary("Hello world STOP_HERE ignored", script);
        script.push_back(tok.config().im_end_id);
        backend.set_script(script);

        json req = {
            {"model", "Qwen4-35B-A3B"},
            {"messages", json::array({{{"role", "user"}, {"content", "Hi"}}})},
            {"stream", false},
            {"temperature", 0.0},
            {"chat_template_kwargs", {{"reasoning_effort", "none"}}},
            {"stop", json::array({"STOP_HERE"})},
        };
        auto r = http_req(port, "POST", "/v1/chat/completions", req.dump());
        CHECK(r.status == 200);
        auto j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == "Hello world ");
        CHECK(j["choices"][0]["finish_reason"] == "stop");
        CHECK(!j["choices"][0]["message"].contains("tool_calls"));
    }

    // 4. Concurrency (429 engine_busy + non-blocking GET /health & GET /v1/qwen4/settings) + client disconnect
    {
        std::vector<uint32_t> slow_script(40u, 100u);
        slow_script.push_back(tok.config().im_end_id);
        backend.set_script(slow_script, /*delay_ms_per_step=*/25);

        // Start a slow streaming client and disconnect after reading first chunk
        std::thread slow_client([port]() {
            int fd = connect_local(port);
            json req = {
                {"model", "Qwen4-35B-A3B"},
                {"messages", json::array({{{"role", "user"}, {"content", "Slow"}}})},
                {"stream", true},
                {"temperature", 0.0},
            };
            std::string b = req.dump();
            std::ostringstream oss;
            oss << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                << "Content-Type: application/json\r\nContent-Length: " << b.size() << "\r\n\r\n" << b;
            std::string w = oss.str();
            (void)::send(fd, w.data(), w.size(), 0);
            char buf[512];
            (void)::recv(fd, buf, sizeof(buf), 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
            ::close(fd); // mid-stream disconnect!
        });

        // Wait until server is busy
        for (int i = 0; i < 50 && !server.is_busy(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(server.is_busy());

        // Non-blocking reads return 200 immediately while busy!
        auto h = http_req(port, "GET", "/health");
        CHECK(h.status == 200 && json::parse(h.body)["busy"] == true);
        CHECK(http_req(port, "GET", "/v1/qwen4/settings").status == 200);

        // Concurrent generation -> 429 engine_busy
        json c_req = {{"messages", json::array({{{"role", "user"}, {"content", "Busy"}}})}};
        auto busy_r = http_req(port, "POST", "/v1/chat/completions", c_req.dump());
        CHECK(busy_r.status == 429);
        CHECK(json::parse(busy_r.body)["error"]["code"] == "engine_busy");

        // Busy runtime PATCH -> 429
        auto rt_busy = http_req(port, "PATCH", "/v1/qwen4/settings", R"({"engine_runtime":{"mtp_depth":1}})");
        CHECK(rt_busy.status == 429);

        slow_client.join();
        // Wait for clean step-boundary release
        for (int i = 0; i < 50 && server.is_busy(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(!server.is_busy());
        CHECK(server.session_cache().committed_tokens().size() == backend.committed_tokens().size());
    }

    // 5. Settings PATCH (valid, invalid atomic 400, reset)
    {
        auto ok = http_req(port, "PATCH", "/v1/qwen4/settings",
                           R"({"generation_defaults":{"enable_thinking":false},"engine_runtime":{"mtp_depth":1}})");
        CHECK(ok.status == 200);
        auto j = json::parse(ok.body);
        CHECK(j["generation_defaults"]["enable_thinking"] == false);
        CHECK(j["engine_runtime"]["mtp_depth"] == 1);

        auto bad = http_req(port, "PATCH", "/v1/qwen4/settings",
                            R"({"generation_defaults":{"enable_thinking":true,"thinking_sampling":{"top_p":0.0}}})");
        CHECK(bad.status == 400);
        // Atomic: enable_thinking still false!
        auto after = json::parse(http_req(port, "GET", "/v1/qwen4/settings").body);
        CHECK(after["generation_defaults"]["enable_thinking"] == false);

        auto rst = http_req(port, "POST", "/v1/qwen4/settings/reset");
        CHECK(rst.status == 200);
        auto rj = json::parse(rst.body);
        CHECK(rj["generation_defaults"]["enable_thinking"] == true);
        CHECK(rj["engine_runtime"]["mtp_depth"] == kMtpDepthDefault);
    }

    // 6. KVC & session routes
    {
        CHECK(http_req(port, "GET", "/v1/qwen4/kvc").status == 200);
        CHECK(http_req(port, "POST", "/v1/qwen4/kvc/save", R"({"name":"../escape"})").status == 400);
        CHECK(http_req(port, "POST", "/v1/qwen4/kvc/save", R"({"name":"snap1"})").status == 200);
        CHECK(http_req(port, "POST", "/v1/qwen4/kvc/load", R"({"name":"snap1"})").status == 200);
        CHECK(http_req(port, "POST", "/v1/qwen4/kvc/load", R"({"name":"missing"})").status == 404);
        CHECK(http_req(port, "POST", "/v1/qwen4/session/reset").status == 200);
    }

    // 7. Error handling: malformed JSON, n=2, context_length_exceeded
    {
        CHECK(http_req(port, "POST", "/v1/chat/completions", "{bad json").status == 400);
        CHECK(http_req(port, "POST", "/v1/chat/completions",
                       R"({"messages":[{"role":"user","content":"hi"}],"n":2})").status == 400);
        std::string huge;
        huge.reserve(15000u);
        for (int i = 0; i < 2500; ++i) huge += " word";
        json big_req = {{"messages", json::array({{{"role", "user"}, {"content", huge}}})}};
        auto ctx_r = http_req(port, "POST", "/v1/chat/completions", big_req.dump());
        CHECK(ctx_r.status == 400);
        CHECK(json::parse(ctx_r.body)["error"]["code"] == "context_length_exceeded");
    }

    {
        ::setenv("Q4_VERIFY_REPETITION", "1", 1);
        for (unsigned count : {15u, 16u}) {
            std::vector<uint32_t> script(count, 100u);
            script.push_back(tok.config().im_end_id);
            backend.set_script(script);
            json req = {{"messages", json::array({{{"role", "user"}, {"content", std::to_string(count)}}})},
                        {"temperature", 0.0}, {"max_tokens", 80}};
            auto r = http_req(port, "POST", "/v1/chat/completions", req.dump());
            CHECK(r.status == (count == 16 ? 500 : 200));
            if (count == 16) CHECK(r.body.find("16 consecutive") != std::string::npos);
        }
        ::setenv("Q4_VERIFY_DIRECT_M1", "1", 1);
        char capture[] = "/tmp/q4-head-XXXXXX";
        if (!::mkdtemp(capture)) return 1;
        ::setenv("Q4_VERIFY_HEAD_DIR", capture, 1);
        std::vector<uint32_t> run(24u, 176591u);
        run[0] = 100u;
        backend.set_script(run);
        json direct = {{"messages", json::array({{{"role", "user"}, {"content", "Direct control"}}})},
                       {"temperature", 1.0}, {"top_k", 1}, {"max_tokens", 24}};
        auto res = http_req(port, "POST", "/v1/chat/completions", direct.dump());
        CHECK(res.status == 500 && res.body.find("16 consecutive") != std::string::npos);
        // An isolated word inside a successful output needs a head row too.
        run[2] = 363u;
        for (unsigned i = 3; i < run.size(); ++i) run[i] = 100u + i;
        run[6] = 161090u;
        run.back() = tok.config().im_end_id;
        direct["messages"][0]["content"] = "Single hit";
        backend.set_script(run);
        res = http_req(port, "POST", "/v1/chat/completions", direct.dump());
        CHECK(res.status == 200);
        ::unsetenv("Q4_VERIFY_HEAD_DIR");
        unsigned files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(capture)) {
            ++files;
            if (entry.path().extension() == ".f32") {
                CHECK(entry.file_size() == (2048u + tok.config().vocab_size) * sizeof(float));
                std::ifstream file(entry.path(), std::ios::binary);
                float h = 0, logit = 0;
                file.read(reinterpret_cast<char*>(&h), sizeof(float));
                file.seekg((2048u + 176591u) * sizeof(float));
                file.read(reinterpret_cast<char*>(&logit), sizeof(float));
                CHECK(h == 7.0f && logit == 100.0f);
            } else if (entry.path().string().ends_with(".output.u32")) {
                CHECK(entry.file_size() == 17u * sizeof(uint32_t));
            }
            std::filesystem::remove(entry.path());
        }
        CHECK(files == 6);
        std::filesystem::remove(capture);
        ::unsetenv("Q4_VERIFY_DIRECT_M1");
        CHECK(backend.aborted == 2u);
        direct["max_tokens"] = 40;
        for (unsigned count : {31u, 32u}) {
            direct["messages"][0]["content"] = "Alternating " + std::to_string(count);
            run.clear();
            for (unsigned i = 0; i < count; ++i) run.push_back(i % 2 ? 1076u : 208764u);
            run.push_back(tok.config().im_end_id);
            backend.set_script(run);
            res = http_req(port, "POST", "/v1/chat/completions", direct.dump());
            CHECK(res.status == (count == 32 ? 500 : 200));
            if (count == 32) CHECK(res.body.find("token pairs") != std::string::npos);
        }
        for (unsigned count : {16u, 31u, 32u}) {
            direct["messages"][0]["content"] = "Decimal " + std::to_string(count);
            run = {15u, 13u, 15u, 16u}; // 0.01
            run.insert(run.end(), count, 21u); // sixes
            run.push_back(23u); // final 8
            run.push_back(tok.config().im_end_id);
            backend.set_script(run);
            res = http_req(port, "POST", "/v1/chat/completions", direct.dump());
            CHECK(res.status == (count == 32 ? 500 : 200));
            if (count == 32) CHECK(res.body.find("32 consecutive") != std::string::npos);
            else CHECK(res.body.find("0.01" + std::string(count, '6') + "8") != std::string::npos);
        }
        ::unsetenv("Q4_VERIFY_REPETITION");
    }
    backend.lost = true;
    for (const char* path : {"/health", "/v1/health", "/v1/chat/completions"}) {
        const auto response = http_req(port, std::strstr(path, "chat") ? "POST" : "GET", path, "{}");
        CHECK(response.status == 503);
        CHECK(json::parse(response.body)["error"]["type"] == "engine_device_lost");
    }
    server.stop();
    backend.lost = false; // The independent authentication fixture reuses this mock.

    // 8. API key authentication (401 on missing/wrong key, 200 on valid Bearer key)
    {
        HttpServerConfig auth_cfg;
        auth_cfg.host    = "127.0.0.1";
        auth_cfg.port    = 0u;
        auth_cfg.api_key = "secret-key-123";
        HttpServer auth_srv(backend, tok, settings, auth_cfg);
        CHECK(auth_srv.start(&err));
        const uint16_t aport = auth_srv.bound_port();
        CHECK(http_req(aport, "GET", "/v1/models").status == 401);
        CHECK(http_req(aport, "GET", "/v1/models", "", "Authorization: Bearer wrong\r\n").status == 401);
        CHECK(http_req(aport, "GET", "/v1/models", "", "Authorization: Bearer secret-key-123\r\n").status == 200);
        auth_srv.stop();
    }

    std::printf("[PASS] test_http_sse_contract (all localhost HTTP/1.1 + SSE + control routes passed)\n");
    return 0;
}
