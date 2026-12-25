#include <unordered_set>
#include "qwen4/http_server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>

#include <nlohmann/json.hpp>

#include "server/qwen4_output_parser.h"
#include "server/qwen4_prompt.h"

namespace qwen4 {

namespace {

using json = nlohmann::json;

const char* http_status_text(int code) noexcept {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 503: return "Service Unavailable";
        case 500: return "Internal Server Error";
        default:  return "Error";
    }
}

std::string to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

std::string trim_sv(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string hex_prefix(const std::array<uint8_t, 32>& sha, size_t hex_chars) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(hex_chars);
    for (size_t i = 0; i < sha.size() && out.size() < hex_chars; ++i) {
        out.push_back(kHex[(sha[i] >> 4) & 0xFu]);
        if (out.size() < hex_chars) out.push_back(kHex[sha[i] & 0xFu]);
    }
    return out;
}

std::string make_completion_id(uint64_t seq) {
    char buf[32];
    const uint64_t t = static_cast<uint64_t>(std::time(nullptr));
    const uint64_t mixed = (t << 20) ^ (seq * 0x9E3779B97F4A7C15ULL);
    std::snprintf(buf, sizeof(buf), "chatcmpl-%016llx",
                  static_cast<unsigned long long>(mixed));
    return std::string(buf);
}

json sampling_preset_to_json(const SamplingPreset& p) {
    return json{
        {"temperature", p.temperature},
        {"top_p", p.top_p},
        {"top_k", p.top_k},
        {"min_p", p.min_p},
        {"presence_penalty", p.presence_penalty},
        {"frequency_penalty", p.frequency_penalty},
        {"repetition_penalty", p.repetition_penalty},
        {"rep_last_n", p.rep_last_n},
    };
}

void parse_preset_patch(const json& j, SamplingPresetPatch& p) {
    if (j.contains("temperature"))        p.temperature        = j["temperature"].get<float>();
    if (j.contains("top_p"))              p.top_p              = j["top_p"].get<float>();
    if (j.contains("top_k"))              p.top_k              = j["top_k"].get<uint32_t>();
    if (j.contains("min_p"))              p.min_p              = j["min_p"].get<float>();
    if (j.contains("presence_penalty"))   p.presence_penalty   = j["presence_penalty"].get<float>();
    if (j.contains("frequency_penalty"))  p.frequency_penalty  = j["frequency_penalty"].get<float>();
    if (j.contains("repetition_penalty")) p.repetition_penalty = j["repetition_penalty"].get<float>();
    if (j.contains("rep_last_n"))         p.rep_last_n         = j["rep_last_n"].get<uint32_t>();
}

// Verification diagnostics only. Log the slot lifetime, including prefill,
// without copying request bodies, tool arguments, credentials or messages.
long long request_time_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

struct ChatSlotTrace {
    unsigned long long id;
    ~ChatSlotTrace() {
        if (id) std::fprintf(stderr, "[verify_request] unix_ms=%lld id=%llu event=release\n",
                             request_time_ms(), id);
    }
};

// A capture contains recoverable prompt IDs. Create new owner-only files.
bool write_private_file(const std::string& path, const void* data, size_t bytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    auto* src = static_cast<const char*>(data);
    while (bytes) {
        const ssize_t n = ::write(fd, src, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        src += n;
        bytes -= static_cast<size_t>(n);
    }
    const bool ok = ::close(fd) == 0 && bytes == 0;
    if (!ok) ::unlink(path.c_str());
    return ok;
}

struct BusySlotGuard {
    std::atomic<bool>& flag;
    bool acquired = false;
    explicit BusySlotGuard(std::atomic<bool>& f) noexcept : flag(f) {
        bool expected = false;
        acquired = flag.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    ~BusySlotGuard() {
        if (acquired) flag.store(false, std::memory_order_release);
    }
};

} // namespace

HttpServer::HttpServer(IEngineBackend& backend,
                       const Qwen4Tokenizer& tokenizer,
                       ServerRuntimeSettings initial_settings,
                       HttpServerConfig config)
    : backend_(backend),
      tokenizer_(tokenizer),
      config_(std::move(config)),
      settings_(std::move(initial_settings)),
      cache_(backend),
      start_time_(std::chrono::steady_clock::now()),
      sampler_scratch_(backend.capabilities().vocab_size) {
    settings_.capabilities = backend_.capabilities();
    settings_.snapshot_startup_baseline();
    system_fingerprint_ = hex_prefix(settings_.capabilities.model_sha256, 12u);
    std::lock_guard<std::mutex> lk(meta_mu_);
    sync_snapshots_locked();
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::sync_snapshots_locked() {
    snapshot_ctx_pos_    = cache_.ctx_pos();
    snapshot_active_kvc_ = cache_.active_kvc_name();
    snapshot_cartridges_ = cache_.list_cartridges();
}

bool HttpServer::start(std::string* err) {
    if (running_.load(std::memory_order_acquire)) return true;

    // Ignore SIGPIPE process-wide so client disconnects never terminate the server.
    ::signal(SIGPIPE, SIG_IGN);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(config_.port);
    if (::inet_pton(AF_INET, config_.host.c_str(), &addr.sin_addr) != 1) {
        if (err) *err = "invalid bind host: " + config_.host;
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (err) *err = "bind() failed: " + std::string(std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = config_.port;
    }

    if (::listen(listen_fd_, 64) < 0) {
        if (err) *err = "listen() failed: " + std::string(std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    start_time_ = std::chrono::steady_clock::now();
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return true;
}

void HttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    stop_requested_.store(true, std::memory_order_release);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    // Wait briefly for in-flight worker threads to finish cleanly.
    while (active_workers_.load(std::memory_order_acquire) > 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void HttpServer::accept_loop() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd     = listen_fd_;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 50);
        if (prc <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;

        active_workers_.fetch_add(1u, std::memory_order_acq_rel);
        std::thread([this, cfd]() {
            handle_client(cfd);
            ::close(cfd);
            active_workers_.fetch_sub(1u, std::memory_order_acq_rel);
        }).detach();
    }
}

bool HttpServer::send_all(int fd, const char* data, size_t len) noexcept {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

void HttpServer::send_json_response(int fd, int status_code, const std::string& body,
                                    const std::string& extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << http_status_text(status_code) << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, PATCH, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Connection: close\r\n";
    if (!extra_headers.empty()) {
        oss << extra_headers;
    }
    oss << "\r\n" << body;
    const std::string wire = oss.str();
    (void)send_all(fd, wire.data(), wire.size());
}

void HttpServer::send_error_response(int fd, int status_code,
                                     const std::string& message,
                                     const std::string& type,
                                     const std::string& code,
                                     const std::string& extra_headers) {
    if (status_code == 500 && backend_.device_lost()) {
        send_error_response(fd, 503, "GPU device lost", "engine_device_lost", "engine_device_lost");
        return;
    }
    json err = {
        {"error", {
            {"message", message},
            {"type", type},
            {"param", nullptr},
            {"code", code},
        }}
    };
    send_json_response(fd, status_code, err.dump(), extra_headers);
}

bool HttpServer::read_http_request(int fd, HttpRequest& req,
                                   int& out_err_status, std::string& out_err_msg) {
    std::string raw;
    raw.reserve(4096u);
    char buf[4096];

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 65536u && header_end == std::string::npos) {
            out_err_status = 400;
            out_err_msg    = "HTTP headers too large";
            return false;
        }
    }

    const std::string_view header_block(raw.data(), header_end);
    const size_t first_crlf = header_block.find("\r\n");
    const std::string_view req_line = (first_crlf == std::string_view::npos)
        ? header_block
        : header_block.substr(0, first_crlf);

    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1u);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        out_err_status = 400;
        out_err_msg    = "malformed HTTP request line";
        return false;
    }

    req.method  = std::string(req_line.substr(0, sp1));
    std::string full_path(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    const size_t qpos = full_path.find('?');
    req.path    = (qpos == std::string::npos) ? full_path : full_path.substr(0, qpos);
    req.version = std::string(req_line.substr(sp2 + 1u));

    if (first_crlf != std::string_view::npos) {
        size_t pos = first_crlf + 2u;
        while (pos < header_block.size()) {
            size_t next = header_block.find("\r\n", pos);
            if (next == std::string_view::npos) next = header_block.size();
            const std::string_view line = header_block.substr(pos, next - pos);
            const size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                const std::string key = to_lower(trim_sv(line.substr(0, colon)));
                const std::string val = trim_sv(line.substr(colon + 1u));
                if (key == "content-length") {
                    try {
                        req.content_length = static_cast<size_t>(std::stoull(val));
                    } catch (...) {
                        out_err_status = 400;
                        out_err_msg    = "invalid Content-Length";
                        return false;
                    }
                } else if (key == "authorization") {
                    req.authorization = val;
                }
            }
            pos = next + 2u;
        }
    }

    if (req.content_length > config_.max_body_bytes) {
        out_err_status = 413;
        out_err_msg    = "request body exceeds 32 MiB limit";
        return false;
    }

    const size_t body_offset = header_end + 4u;
    req.body.assign(raw.data() + body_offset, raw.size() - body_offset);
    while (req.body.size() < req.content_length) {
        const size_t rem = req.content_length - req.body.size();
        const ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), rem), 0);
        if (n <= 0) return false;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > req.content_length && req.content_length > 0u) {
        req.body.resize(req.content_length);
    }
    return true;
}

void HttpServer::handle_client(int fd) {
    HttpRequest req;
    int err_status = 0;
    std::string err_msg;
    if (!read_http_request(fd, req, err_status, err_msg)) {
        if (err_status != 0) {
            send_error_response(fd, err_status, err_msg,
                                err_status == 413 ? "invalid_request_error" : "invalid_request_error",
                                err_status == 413 ? "payload_too_large" : "bad_request");
        }
        return;
    }

    // CORS preflight
    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, PATCH, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        (void)send_all(fd, resp.data(), resp.size());
        return;
    }

    // Optional Bearer API key check on /v1/*
    if (!config_.api_key.empty() && req.path.rfind("/v1/", 0) == 0) {
        const std::string expected = "Bearer " + config_.api_key;
        if (req.authorization != expected) {
            send_error_response(fd, 401, "Invalid or missing API key",
                                "authentication_error", "invalid_api_key");
            return;
        }
    }

    // Routing
    if (backend_.device_lost()) {
        send_error_response(fd, 503, "GPU device lost", "engine_device_lost", "engine_device_lost");
        return;
    }
    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
        handle_health(fd);
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models_list(fd);
    } else if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0) {
        handle_model_get(fd, req.path.substr(11u));
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(fd, req.body);
    } else if (req.method == "GET" && req.path == "/v1/qwen4/settings") {
        handle_settings_get(fd);
    } else if (req.method == "PATCH" && req.path == "/v1/qwen4/settings") {
        handle_settings_patch(fd, req.body);
    } else if (req.method == "POST" && req.path == "/v1/qwen4/settings/reset") {
        handle_settings_reset(fd);
    } else if (req.method == "GET" && req.path == "/v1/qwen4/kvc") {
        handle_kvc_list(fd);
    } else if (req.method == "POST" && req.path == "/v1/qwen4/kvc/save") {
        handle_kvc_save(fd, req.body);
    } else if (req.method == "POST" && req.path == "/v1/qwen4/kvc/load") {
        handle_kvc_load(fd, req.body);
    } else if (req.method == "POST" && req.path == "/v1/qwen4/session/reset") {
        handle_session_reset(fd);
    } else {
        send_error_response(fd, 404, "Unknown route: " + req.method + " " + req.path,
                            "invalid_request_error", "not_found");
    }
}

void HttpServer::handle_health(int fd) {
    ServerRuntimeSettings snap;
    uint32_t ctx_pos = 0u;
    std::string active_kvc;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        snap       = settings_;
        ctx_pos    = snapshot_ctx_pos_;
        active_kvc = snapshot_active_kvc_;
    }
    const auto uptime = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - start_time_).count();

    json j = {
        {"status", "ok"},
        {"busy", is_busy()},
        {"ctx_pos", ctx_pos},
        {"max_ctx", snap.capabilities.max_context_tokens},
        {"active_kvc", active_kvc},
        {"model", snap.capabilities.model_id},
        {"profile", snap.capabilities.profile_name},
        {"mtp_depth", snap.engine_runtime.mtp_depth},
        {"uptime_sec", uptime},
    };
    send_json_response(fd, 200, j.dump());
}

void HttpServer::handle_models_list(int fd) {
    EngineCapabilities cap;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        cap = settings_.capabilities;
    }
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    auto make_model = [&](const std::string& id) {
        return json{
            {"id", id},
            {"object", "model"},
            {"created", created},
            {"owned_by", "local"},
            {"max_model_len", cap.max_context_tokens},
            {"capabilities", {
                {"thinking", true},
                {"tool_calling", true},
                {"mtp", cap.has_mtp},
            }},
        };
    };

    json data = json::array();
    data.push_back(make_model(cap.model_id));
    if (!cap.model_alias.empty() && cap.model_alias != cap.model_id) {
        data.push_back(make_model(cap.model_alias));
    }

    send_json_response(fd, 200, json{{"object", "list"}, {"data", data}}.dump());
}

void HttpServer::handle_model_get(int fd, const std::string& model_id) {
    EngineCapabilities cap;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        cap = settings_.capabilities;
    }
    if (model_id != cap.model_id && (cap.model_alias.empty() || model_id != cap.model_alias)) {
        send_error_response(fd, 404, "Model not found: " + model_id,
                            "invalid_request_error", "model_not_found");
        return;
    }
    json m = {
        {"id", model_id},
        {"object", "model"},
        {"created", static_cast<int64_t>(std::time(nullptr))},
        {"owned_by", "local"},
        {"max_model_len", cap.max_context_tokens},
        {"capabilities", {
            {"thinking", true},
            {"tool_calling", true},
            {"mtp", cap.has_mtp},
        }},
    };
    send_json_response(fd, 200, m.dump());
}

void HttpServer::handle_settings_get(int fd) {
    ServerRuntimeSettings snap;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        snap = settings_;
    }
    json j = {
        {"capabilities", {
            {"model_id", snap.capabilities.model_id},
            {"model_alias", snap.capabilities.model_alias},
            {"profile_name", snap.capabilities.profile_name},
            {"vocab_size", snap.capabilities.vocab_size},
            {"max_context_tokens", snap.capabilities.max_context_tokens},
            {"eos_token_id", snap.capabilities.eos_token_id},
            {"has_mtp", snap.capabilities.has_mtp},
            {"max_mtp_depth", snap.capabilities.max_mtp_depth},
            {"dedicated_sdma", snap.capabilities.dedicated_sdma},
            {"supports_resskip", snap.capabilities.supports_resskip},
            {"kvc_dir", snap.capabilities.kvc_dir},
        }},
        {"generation_defaults", {
            {"enable_thinking", snap.generation.enable_thinking},
            {"reasoning_effort", reasoning_effort_to_string(snap.generation.reasoning_effort)},
            {"preserve_thinking", snap.generation.preserve_thinking},
            {"guard_eot_in_think", snap.generation.guard_eot_in_think},
            {"default_max_tokens", snap.generation.default_max_tokens},
            {"thinking_sampling", sampling_preset_to_json(snap.generation.thinking_sampling)},
            {"non_thinking_sampling", sampling_preset_to_json(snap.generation.non_thinking_sampling)},
        }},
        {"engine_runtime", {
            {"mtp_depth", snap.engine_runtime.mtp_depth},
            {"mtp_p_min", snap.engine_runtime.mtp_p_min},
            {"mtp_joint_p_min", snap.engine_runtime.mtp_joint_p_min},
            {"mtp_d2_joint_p_min", snap.engine_runtime.mtp_d2_joint_p_min},
            {"pld_enabled", snap.engine_runtime.pld_enabled},
            {"draft_shortlist", snap.engine_runtime.draft_shortlist},
            {"enable_headless_lfu", snap.engine_runtime.enable_headless_lfu},
            {"prefill_fast", snap.engine_runtime.prefill_fast},
            {"resskip_enabled", snap.engine_runtime.resskip_enabled},
            {"resskip_thresh", snap.engine_runtime.resskip_thresh},
            {"kvc_auto_checkpoint", snap.engine_runtime.kvc_auto_checkpoint},
            {"kvc_min_prefix_tokens", snap.engine_runtime.kvc_min_prefix_tokens},
            {"kvc_checkpoint_interval_tokens", snap.engine_runtime.kvc_checkpoint_interval_tokens},
            {"kvc_checkpoint_interval_sec", snap.engine_runtime.kvc_checkpoint_interval_sec},
            {"record_routing_trace", snap.engine_runtime.record_routing_trace},
            {"trace_out_path", snap.engine_runtime.trace_out_path},
        }},
        {"busy", is_busy()},
    };
    send_json_response(fd, 200, j.dump());
}

void HttpServer::handle_settings_patch(int fd, const std::string& body) {
    json j;
    try {
        j = json::parse(body);
        if (!j.is_object()) throw std::runtime_error("body must be JSON object");
    } catch (const std::exception& ex) {
        send_error_response(fd, 400, std::string("invalid JSON: ") + ex.what(),
                            "invalid_request_error", "invalid_json");
        return;
    }

    SettingsPatch patch{};
    try {
        if (j.contains("generation_defaults") && j["generation_defaults"].is_object()) {
            const auto& g = j["generation_defaults"];
            if (g.contains("enable_thinking"))    patch.enable_thinking    = g["enable_thinking"].get<bool>();
            if (g.contains("reasoning_effort"))   patch.reasoning_effort_str = g["reasoning_effort"].get<std::string>();
            if (g.contains("preserve_thinking"))  patch.preserve_thinking  = g["preserve_thinking"].get<bool>();
            if (g.contains("guard_eot_in_think")) patch.guard_eot_in_think = g["guard_eot_in_think"].get<bool>();
            if (g.contains("default_max_tokens")) patch.default_max_tokens = g["default_max_tokens"].get<uint32_t>();
            if (g.contains("thinking_sampling") && g["thinking_sampling"].is_object()) {
                parse_preset_patch(g["thinking_sampling"], patch.thinking_sampling);
            }
            if (g.contains("non_thinking_sampling") && g["non_thinking_sampling"].is_object()) {
                parse_preset_patch(g["non_thinking_sampling"], patch.non_thinking_sampling);
            }
        }
        if (j.contains("engine_runtime") && j["engine_runtime"].is_object()) {
            const auto& r = j["engine_runtime"];
            if (r.contains("mtp_depth"))                      patch.mtp_depth                      = r["mtp_depth"].get<uint32_t>();
            if (r.contains("mtp_p_min"))                      patch.mtp_p_min                      = r["mtp_p_min"].get<float>();
            if (r.contains("mtp_joint_p_min"))                patch.mtp_joint_p_min                = r["mtp_joint_p_min"].get<float>();
            if (r.contains("mtp_d2_joint_p_min"))             patch.mtp_d2_joint_p_min             = r["mtp_d2_joint_p_min"].get<float>();
            if (r.contains("pld_enabled"))                    patch.pld_enabled                    = r["pld_enabled"].get<bool>();
            if (r.contains("draft_shortlist"))                patch.draft_shortlist                = r["draft_shortlist"].get<uint32_t>();
            if (r.contains("enable_headless_lfu"))            patch.enable_headless_lfu            = r["enable_headless_lfu"].get<bool>();
            if (r.contains("prefill_fast"))                   patch.prefill_fast                   = r["prefill_fast"].get<bool>();
            if (r.contains("resskip_enabled"))                patch.resskip_enabled                = r["resskip_enabled"].get<bool>();
            if (r.contains("resskip_thresh"))                 patch.resskip_thresh                 = r["resskip_thresh"].get<float>();
            if (r.contains("kvc_auto_checkpoint"))            patch.kvc_auto_checkpoint            = r["kvc_auto_checkpoint"].get<bool>();
            if (r.contains("kvc_min_prefix_tokens"))          patch.kvc_min_prefix_tokens          = r["kvc_min_prefix_tokens"].get<uint32_t>();
            if (r.contains("kvc_checkpoint_interval_tokens")) patch.kvc_checkpoint_interval_tokens = r["kvc_checkpoint_interval_tokens"].get<uint32_t>();
            if (r.contains("kvc_checkpoint_interval_sec"))    patch.kvc_checkpoint_interval_sec    = r["kvc_checkpoint_interval_sec"].get<uint32_t>();
            if (r.contains("record_routing_trace"))           patch.record_routing_trace           = r["record_routing_trace"].get<bool>();
            if (r.contains("trace_out_path"))                 patch.trace_out_path                 = r["trace_out_path"].get<std::string>();
        }
    } catch (const std::exception& ex) {
        send_error_response(fd, 400, std::string("invalid field type: ") + ex.what(),
                            "invalid_request_error", "invalid_argument");
        return;
    }

    const bool touches_rt = patch.has_engine_runtime_patch();
    std::unique_ptr<BusySlotGuard> guard;
    if (touches_rt) {
        guard = std::make_unique<BusySlotGuard>(busy_);
        if (!guard->acquired) {
            send_error_response(fd, 429, "Engine is busy; cannot mutate engine_runtime",
                                "engine_busy", "engine_busy", "Retry-After: 1\r\n");
            return;
        }
    }

    std::string err;
    SettingsPatchStatus st;
    EngineRuntimeSettings new_rt;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        st = apply_settings_patch(settings_, patch, /*engine_busy=*/false, &err);
        if (st == SettingsPatchStatus::OK && touches_rt) {
            new_rt = settings_.engine_runtime;
        }
    }

    if (st == SettingsPatchStatus::INVALID_ARGUMENT) {
        send_error_response(fd, 400, err, "invalid_request_error", "invalid_argument");
        return;
    }
    if (st == SettingsPatchStatus::BUSY) {
        send_error_response(fd, 429, err, "engine_busy", "engine_busy", "Retry-After: 1\r\n");
        return;
    }

    if (touches_rt) {
        if (!backend_.apply_runtime_settings(new_rt, &err)) {
            send_error_response(fd, 500, err, "server_error", "backend_error");
            return;
        }
    }

    handle_settings_get(fd);
}

void HttpServer::handle_settings_reset(int fd) {
    bool rt_differs = false;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        const auto& a = settings_.engine_runtime;
        const auto& b = settings_.startup_engine_runtime;
        rt_differs = (a.mtp_depth != b.mtp_depth ||
                      a.prefill_fast != b.prefill_fast ||
                      a.resskip_enabled != b.resskip_enabled ||
                      a.resskip_thresh != b.resskip_thresh ||
                      a.kvc_auto_checkpoint != b.kvc_auto_checkpoint ||
                      a.kvc_min_prefix_tokens != b.kvc_min_prefix_tokens ||
                      a.kvc_checkpoint_interval_tokens != b.kvc_checkpoint_interval_tokens ||
                      a.kvc_checkpoint_interval_sec != b.kvc_checkpoint_interval_sec ||
                      a.record_routing_trace != b.record_routing_trace ||
                      a.trace_out_path != b.trace_out_path);
    }

    std::unique_ptr<BusySlotGuard> guard;
    if (rt_differs) {
        guard = std::make_unique<BusySlotGuard>(busy_);
        if (!guard->acquired) {
            send_error_response(fd, 429, "Engine is busy; cannot reset engine_runtime",
                                "engine_busy", "engine_busy", "Retry-After: 1\r\n");
            return;
        }
    }

    EngineRuntimeSettings rt_after;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        settings_.reset_to_startup();
        rt_after = settings_.engine_runtime;
    }

    if (rt_differs) {
        std::string err;
        if (!backend_.apply_runtime_settings(rt_after, &err)) {
            send_error_response(fd, 500, err, "server_error", "backend_error");
            return;
        }
    }

    handle_settings_get(fd);
}

void HttpServer::handle_kvc_list(int fd) {
    std::string kvc_dir, active;
    std::vector<KvcCartridgeInfo> carts;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        kvc_dir = cache_.kvc_dir();
        active  = snapshot_active_kvc_;
        carts   = snapshot_cartridges_;
    }

    json arr = json::array();
    for (const auto& c : carts) {
        arr.push_back({
            {"name", c.name},
            {"seq_len", c.seq_len},
            {"generation_seq", c.generation_seq},
        });
    }
    send_json_response(fd, 200, json{
        {"kvc_dir", kvc_dir},
        {"active_kvc", active},
        {"cartridges", arr},
    }.dump());
}

void HttpServer::handle_kvc_save(int fd, const std::string& body) {
    json j;
    try {
        j = json::parse(body);
        if (!j.is_object() || !j.contains("name") || !j["name"].is_string()) {
            send_error_response(fd, 400, "missing string field 'name'",
                                "invalid_request_error", "invalid_argument");
            return;
        }
    } catch (...) {
        send_error_response(fd, 400, "invalid JSON", "invalid_request_error", "invalid_json");
        return;
    }

    const std::string name = j["name"].get<std::string>();
    if (!is_valid_kvc_name(name)) {
        send_error_response(fd, 400, "invalid cartridge name",
                            "invalid_request_error", "invalid_kvc_name");
        return;
    }

    BusySlotGuard guard(busy_);
    if (!guard.acquired) {
        send_error_response(fd, 429, "Engine is busy",
                            "engine_busy", "engine_busy", "Retry-After: 1\r\n");
        return;
    }

    std::string err;
    const KvcOpStatus st = cache_.save_kvc(name, &err);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        sync_snapshots_locked();
    }

    if (st == KvcOpStatus::INVALID_NAME || st == KvcOpStatus::NO_KVC_DIR) {
        send_error_response(fd, 400, err, "invalid_request_error", "invalid_kvc_request");
        return;
    }
    if (st != KvcOpStatus::OK) {
        send_error_response(fd, 500, err, "server_error", "kvc_save_failed");
        return;
    }

    send_json_response(fd, 200, json{
        {"saved", true},
        {"name", name},
        {"seq_len", cache_.ctx_pos()},
    }.dump());
}

void HttpServer::handle_kvc_load(int fd, const std::string& body) {
    json j;
    try {
        j = json::parse(body);
        if (!j.is_object() || !j.contains("name") || !j["name"].is_string()) {
            send_error_response(fd, 400, "missing string field 'name'",
                                "invalid_request_error", "invalid_argument");
            return;
        }
    } catch (...) {
        send_error_response(fd, 400, "invalid JSON", "invalid_request_error", "invalid_json");
        return;
    }

    const std::string name = j["name"].get<std::string>();
    if (!is_valid_kvc_name(name)) {
        send_error_response(fd, 400, "invalid cartridge name",
                            "invalid_request_error", "invalid_kvc_name");
        return;
    }

    BusySlotGuard guard(busy_);
    if (!guard.acquired) {
        send_error_response(fd, 429, "Engine is busy",
                            "engine_busy", "engine_busy", "Retry-After: 1\r\n");
        return;
    }

    uint32_t seq_len = 0u;
    std::string err;
    const KvcOpStatus st = cache_.load_kvc(name, &seq_len, &err);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        sync_snapshots_locked();
    }

    if (st == KvcOpStatus::INVALID_NAME || st == KvcOpStatus::NO_KVC_DIR) {
        send_error_response(fd, 400, err, "invalid_request_error", "invalid_kvc_request");
        return;
    }
    if (st == KvcOpStatus::NOT_FOUND) {
        send_error_response(fd, 404, err, "invalid_request_error", "kvc_not_found");
        return;
    }
    if (st == KvcOpStatus::HASH_MISMATCH) {
        send_error_response(fd, 409, err, "conflict_error", "kvc_hash_mismatch");
        return;
    }
    if (st != KvcOpStatus::OK) {
        send_error_response(fd, 500, err, "server_error", "kvc_load_failed");
        return;
    }

    send_json_response(fd, 200, json{
        {"loaded", true},
        {"name", name},
        {"seq_len", seq_len},
    }.dump());
}

void HttpServer::handle_session_reset(int fd) {
    BusySlotGuard guard(busy_);
    if (!guard.acquired) {
        send_error_response(fd, 429, "Engine is busy",
                            "engine_busy", "engine_busy", "Retry-After: 1\r\n");
        return;
    }

    std::string err;
    if (!cache_.reset_session(&err)) {
        send_error_response(fd, 500, err, "server_error", "session_reset_failed");
        return;
    }
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        sync_snapshots_locked();
    }
    send_json_response(fd, 200, json{{"reset", true}, {"ctx_pos", 0}}.dump());
}

void HttpServer::handle_chat_completions(int fd, const std::string& body) {
    json req;
    try {
        req = json::parse(body);
        if (!req.is_object()) throw std::runtime_error("body must be JSON object");
    } catch (const std::exception& ex) {
        send_error_response(fd, 400, std::string("malformed JSON: ") + ex.what(),
                            "invalid_request_error", "invalid_json");
        return;
    }

    // Validate n == 1
    if (req.contains("n") && (!req["n"].is_number_integer() || req["n"].get<int>() != 1)) {
        send_error_response(fd, 400, "only n=1 is supported",
                            "invalid_request_error", "invalid_n");
        return;
    }

    // Parse messages
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty()) {
        send_error_response(fd, 400, "missing or empty 'messages' array",
                            "invalid_request_error", "invalid_messages");
        return;
    }

    std::vector<ChatMessage> messages;
    messages.reserve(req["messages"].size());
    for (const auto& jm : req["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            send_error_response(fd, 400, "each message must be an object with string 'role'",
                                "invalid_request_error", "invalid_messages");
            return;
        }
        ChatMessage m;
        m.role = jm["role"].get<std::string>();
        if (jm.contains("content") && !jm["content"].is_null()) {
            if (jm["content"].is_string()) {
                m.content = jm["content"].get<std::string>();
            } else if (jm["content"].is_array()) {
                for (const auto& part : jm["content"]) {
                    if (!part.is_object() || !part.contains("type") ||
                        part["type"] != "text" || !part.contains("text") || !part["text"].is_string()) {
                        send_error_response(fd, 400, "only text content parts are supported",
                                            "invalid_request_error", "unsupported_content_part");
                        return;
                    }
                    m.content.append(part["text"].get<std::string>());
                }
            } else {
                send_error_response(fd, 400, "message 'content' must be string, null, or text array",
                                    "invalid_request_error", "invalid_content");
                return;
            }
        }
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            m.reasoning_content = jm["reasoning_content"].get<std::string>();
        } else if (jm.contains("reasoning") && jm["reasoning"].is_string()) {
            m.reasoning_content = jm["reasoning"].get<std::string>();
        }
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) {
            m.tool_call_id = jm["tool_call_id"].get<std::string>();
        }
        if (jm.contains("name") && jm["name"].is_string()) {
            m.name = jm["name"].get<std::string>();
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& tc : jm["tool_calls"]) {
                if (!tc.is_object()) continue;
                ChatToolCall ctc;
                if (tc.contains("id") && tc["id"].is_string()) ctc.id = tc["id"].get<std::string>();
                if (tc.contains("function") && tc["function"].is_object()) {
                    const auto& fn = tc["function"];
                    if (fn.contains("name") && fn["name"].is_string()) ctc.name = fn["name"].get<std::string>();
                    if (fn.contains("arguments")) {
                        ctc.arguments_json = fn["arguments"].is_string()
                            ? fn["arguments"].get<std::string>()
                            : fn["arguments"].dump();
                    }
                }
                messages.push_back(m); // Wait: don't push m inside loop!
                messages.pop_back();
                m.tool_calls.push_back(std::move(ctc));
            }
        }
        messages.push_back(std::move(m));
    }

    // Parse tools
    std::vector<ToolDefinition> tools;
    if (req.contains("tools") && req["tools"].is_array()) {
        for (const auto& t : req["tools"]) {
            tools.push_back(ToolDefinition{t.dump()});
        }
    }

    // Parse stop strings (string or array <= 4)
    std::vector<std::string> stop_strings;
    if (req.contains("stop") && !req["stop"].is_null()) {
        if (req["stop"].is_string()) {
            stop_strings.push_back(req["stop"].get<std::string>());
        } else if (req["stop"].is_array()) {
            if (req["stop"].size() > 4u) {
                send_error_response(fd, 400, "stop array may contain at most 4 strings",
                                    "invalid_request_error", "invalid_stop");
                return;
            }
            for (const auto& s : req["stop"]) {
                if (!s.is_string()) {
                    send_error_response(fd, 400, "stop array elements must be strings",
                                        "invalid_request_error", "invalid_stop");
                    return;
                }
                stop_strings.push_back(s.get<std::string>());
            }
        } else {
            send_error_response(fd, 400, "stop must be string or array of strings",
                                "invalid_request_error", "invalid_stop");
            return;
        }
    }

    // Parse stream & stream_options
    const bool stream = req.value("stream", false);
    bool include_usage = false;
    if (req.contains("stream_options") && req["stream_options"].is_object()) {
        include_usage = req["stream_options"].value("include_usage", false);
    }

    // Parse overrides (top-level + chat_template_kwargs)
    RequestOverrides ov{};
    try {
        auto parse_thinking_from = [&](const json& obj) {
            if (obj.contains("enable_thinking") && obj["enable_thinking"].is_boolean()) {
                ov.enable_thinking = obj["enable_thinking"].get<bool>();
            }
            if (obj.contains("reasoning_effort") && obj["reasoning_effort"].is_string()) {
                ov.reasoning_effort_str = obj["reasoning_effort"].get<std::string>();
            }
            if (obj.contains("preserve_thinking") && obj["preserve_thinking"].is_boolean()) {
                ov.preserve_thinking = obj["preserve_thinking"].get<bool>();
            }
        };
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            parse_thinking_from(req["chat_template_kwargs"]);
        }
        parse_thinking_from(req);

        if (req.contains("max_completion_tokens") && !req["max_completion_tokens"].is_null()) {
            ov.max_tokens = req["max_completion_tokens"].get<uint32_t>();
        } else if (req.contains("max_tokens") && !req["max_tokens"].is_null()) {
            ov.max_tokens = req["max_tokens"].get<uint32_t>();
        }
        if (req.contains("temperature") && !req["temperature"].is_null())        ov.temperature        = req["temperature"].get<float>();
        if (req.contains("top_p") && !req["top_p"].is_null())                    ov.top_p              = req["top_p"].get<float>();
        if (req.contains("top_k") && !req["top_k"].is_null())                    ov.top_k              = req["top_k"].get<uint32_t>();
        if (req.contains("min_p") && !req["min_p"].is_null())                    ov.min_p              = req["min_p"].get<float>();
        if (req.contains("presence_penalty") && !req["presence_penalty"].is_null())   ov.presence_penalty   = req["presence_penalty"].get<float>();
        if (req.contains("frequency_penalty") && !req["frequency_penalty"].is_null()) ov.frequency_penalty  = req["frequency_penalty"].get<float>();
        if (req.contains("repetition_penalty") && !req["repetition_penalty"].is_null()) ov.repetition_penalty = req["repetition_penalty"].get<float>();
        if (req.contains("rep_last_n") && !req["rep_last_n"].is_null())          ov.rep_last_n         = req["rep_last_n"].get<uint32_t>();
        if (req.contains("seed") && !req["seed"].is_null())                      ov.seed               = req["seed"].get<uint64_t>();
    } catch (const std::exception& ex) {
        send_error_response(fd, 400, std::string("invalid parameter: ") + ex.what(),
                            "invalid_request_error", "invalid_argument");
        return;
    }

    if (ov.reasoning_effort_str.has_value() && !parse_reasoning_effort(*ov.reasoning_effort_str).has_value()) {
        send_error_response(fd, 400, "invalid reasoning_effort: " + *ov.reasoning_effort_str,
                            "invalid_request_error", "invalid_argument");
        return;
    }

    // Snapshot settings for this request
    ServerRuntimeSettings snap;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        snap = settings_;
    }

    const std::string resp_model = req.contains("model") && req["model"].is_string()
        ? req["model"].get<std::string>()
        : snap.capabilities.model_id;

    // Resolve thinking/sampling params before prompt assembly (prompt_tokens checked right after)
    auto prelim = resolve_request_params(snap, ov, 0u);

    // Assemble prompt token IDs
    PromptAssemblyOptions popts{};
    popts.enable_thinking       = prelim.thinking_on;
    popts.reasoning_effort      = prelim.reasoning_effort;
    popts.preserve_thinking     = prelim.preserve_thinking;
    popts.add_generation_prompt = true;

    std::vector<uint32_t> prompt_ids;
    std::string err;
    Qwen4PromptAssembler assembler(tokenizer_);
    if (!assembler.assemble(messages, tools, popts, prompt_ids, &err)) {
        send_error_response(fd, 400, err, "invalid_request_error", "prompt_assembly_error");
        return;
    }

    const uint32_t prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    if (prompt_tokens >= snap.capabilities.max_context_tokens) {
        send_error_response(fd, 400,
                            "prompt_tokens (" + std::to_string(prompt_tokens) +
                                ") exceeds max_context_tokens (" +
                                std::to_string(snap.capabilities.max_context_tokens) + ")",
                            "invalid_request_error", "context_length_exceeded");
        return;
    }

    auto resolved = resolve_request_params(snap, ov, prompt_tokens);

    // Acquire single-slot engine concurrency guard (non-blocking -> 429)
    const bool verify = std::getenv("Q4_VERIFY_REPETITION") != nullptr;
    static std::atomic<unsigned long long> next_trace_id{1};
    BusySlotGuard guard(busy_);
    const auto trace_id = verify ? next_trace_id.fetch_add(1, std::memory_order_relaxed) : 0ULL;
    ChatSlotTrace trace{guard.acquired ? trace_id : 0ULL};
    if (verify) {
        std::fprintf(stderr, "[verify_request] unix_ms=%lld id=%llu event=%s messages=%zu tools=%zu "
                     "prompt=%u max_tokens=%u stream=%d thinking=%d explicit_seed=%d\n",
                     request_time_ms(), trace_id, guard.acquired ? "acquire" : "busy_429",
                     messages.size(), tools.size(), prompt_tokens, resolved.max_tokens,
                     stream, prelim.thinking_on, ov.seed.has_value());
    }
    if (!guard.acquired) {
        send_error_response(fd, 429, "Engine is busy processing another request",
                            "engine_busy", "engine_busy", "Retry-After: 1\r\n");
        return;
    }

    // Snapshot per-turn telemetry counters before prefill/decode

    // Prepare prefix via DeltaNet-safe 3-tier FSM
    PrefixPlan plan{};
    PrefillBackendStats pf_stats{};
    if (!cache_.prepare_prefix(prompt_ids, &plan, &pf_stats, &err)) {
        send_error_response(fd, 500, err, "server_error", "prefill_failed");
        return;
    }
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        sync_snapshots_locked();
    }

    const std::string cmpl_id = make_completion_id(req_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));

    // Hold headers and the cached first token until the first GPU round succeeds.
    bool pending = stream;
    std::string initial;
    auto flush_initial = [&] {
        if (!pending) return true;
        pending = false;
        return send_all(fd, initial.data(), initial.size());
    };
    auto send_sse_chunk = [&](const json& chunk) -> bool {
        const std::string line = "data: " + chunk.dump() + "\n\n";
        if (pending) {
            initial += line;
            return true;
        }
        return send_all(fd, line.data(), line.size());
    };

    auto make_chunk = [&](const json& delta, const json& finish_reason) -> json {
        json c = {
            {"id", cmpl_id},
            {"object", "chat.completion.chunk"},
            {"created", created},
            {"model", resp_model},
            {"system_fingerprint", system_fingerprint_},
            {"choices", json::array({
                {
                    {"index", 0},
                    {"delta", delta},
                    {"finish_reason", finish_reason},
                }
            })},
        };
        if (include_usage) {
            c["usage"] = nullptr;
        }
        return c;
    };

    bool client_disconnected = false;
    if (stream) {
        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache, no-transform\r\n"
            "Connection: keep-alive\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        initial = hdr;
        if (!send_sse_chunk(make_chunk(json{{"role", "assistant"}}, nullptr))) {
            client_disconnected = true;
        }
    }

    // Output parser
    OutputParserConfig pcfg{};
    pcfg.start_in_think = resolved.thinking_on;
    pcfg.stop_strings   = std::move(stop_strings);
    pcfg.tools          = std::move(tools);
    Qwen4OutputParser parser(tokenizer_, pcfg);

    // Non-streaming accumulators
    std::string acc_reasoning;
    std::string acc_content;
    json        acc_tool_calls = json::array();
    std::string final_finish_reason = "stop";

    auto emit_events = [&](const std::vector<OutputEvent>& evs) {
        for (const auto& ev : evs) {
            if (ev.type == OutputEventType::REASONING_DELTA) {
                if (stream) {
                    if (!client_disconnected && !send_sse_chunk(make_chunk(json{{"reasoning_content", ev.text}}, nullptr))) {
                        client_disconnected = true;
                    }
                } else {
                    acc_reasoning += ev.text;
                }
            } else if (ev.type == OutputEventType::CONTENT_DELTA) {
                if (stream) {
                    if (!client_disconnected && !send_sse_chunk(make_chunk(json{{"content", ev.text}}, nullptr))) {
                        client_disconnected = true;
                    }
                } else {
                    acc_content += ev.text;
                }
            } else if (ev.type == OutputEventType::TOOL_CALL_COMPLETE) {
                json tc = {
                    {"index", ev.tool_call_index},
                    {"id", ev.tool_call_id},
                    {"type", "function"},
                    {"function", {
                        {"name", ev.tool_name},
                        {"arguments", ev.tool_arguments_json},
                    }},
                };
                if (stream) {
                    if (!client_disconnected && !send_sse_chunk(make_chunk(json{{"tool_calls", json::array({tc})}}, nullptr))) {
                        client_disconnected = true;
                    }
                } else {
                    acc_tool_calls.push_back(std::move(tc));
                }
            } else if (ev.type == OutputEventType::FINISHED) {
                final_finish_reason = ev.finish_reason;
            }
        }
    };

    // Generation loop
    backend_.begin_turn_telemetry();
    const auto gen_t0 = std::chrono::steady_clock::now();
    sampler_scratch_.clear_generated_tokens();
    SamplingParams sp = resolved.sampling;
    const uint32_t vocab_size = snap.capabilities.vocab_size;

    uint32_t generated = 0u;
    uint32_t prev_token = 0u;
    bool mid_stream_error = false;
    std::string mid_err_msg;

    // Verification only. Observe committed output without modifying the
    // proposal, target distribution or RNG. Fail explicitly at a round boundary.
    // Keep MTP weights, VRAM layout, prefill and ERT identical to the
    // full-single control. Only bypass speculation for generated tokens.
    const bool direct = verify && std::getenv("Q4_VERIFY_DIRECT_M1");
    sampler_scratch_.observe_direct = direct;
    sampler_scratch_.observe_targets = verify;
    sampler_scratch_.target_rows = 0;
    uint32_t run_length = 0, run_id = 0, pair_matches = 0;
    bool fractional_digits = false;
    bool loop_detected = false;
    const char* capture_dir = direct ? std::getenv("Q4_VERIFY_HEAD_DIR") : nullptr;
    std::vector<float> onset;
    uint32_t onset_pos = 0;
    bool have_onset = false;
    std::string isolated_base;
    uint32_t isolated_pos = 0;
    float selected_probability = 0.0f;
    auto record_token = [&](uint32_t id) {
        sampler_scratch_.note_generated_token(id);
        if (!verify || loop_detected) return;
        run_length = id == run_id ? run_length + 1 : 1;
        run_id = id;
        const auto& history = sampler_scratch_.generated_tokens;
        // Qwen4 encodes "." as 13 and digits as 15..24. A decimal such as
        // 1/60 can legitimately contain 16 consecutive sixes.
        const auto digit = [](uint32_t t) { return t >= 15 && t <= 24; };
        if (!digit(id)) {
            fractional_digits = id == 13 && history.size() >= 2 && digit(history[history.size() - 2]);
        }
        // Thirty lag-two matches establish sixteen copies of a distinct pair.
        pair_matches = run_length == 1 && history.size() >= 3 && history[history.size() - 3] == id
            ? pair_matches + 1 : 0;
        const bool watched = id == 176591 || id == 161090 || id == 208764;
        if (!capture_dir && run_length == 1 && watched) {
            // A speculative round may have advanced the cache past this sample.
            std::fprintf(stderr, "[verify_hit] id=%llu pos=%u token=%u in_think=%d\n",
                         trace_id, prompt_tokens + generated, id, parser.in_think());
        }
        // For direct M1, cache_.last_logits() corresponds to the input just
        // committed. The first sample instead comes from a prior prefill.
        if (capture_dir && run_length == 1) {
            // The previous run ended before the repetition threshold. Retain
            // its first row once per request, even on a successful tool call.
            if (have_onset && isolated_base.empty()) {
                isolated_pos = onset_pos;
                isolated_base = std::string(capture_dir) + "/hit-" + std::to_string(trace_id);
                if (!write_private_file(isolated_base + ".head.f32", onset.data(), onset.size() * sizeof(float)))
                    std::fprintf(stderr, "[capture] isolated head write failed id=%llu\n", trace_id);
            }
            have_onset = false;
            if (watched) {
                std::fprintf(stderr, "[verify_hit] id=%llu pos=%u token=%u p=%.9g in_think=%d\n",
                             trace_id, cache_.ctx_pos(), id, selected_probability, parser.in_think());
            }
            if (generated > 0 && watched) {
                constexpr size_t hidden = 2048;
                onset.resize(hidden + vocab_size);
                onset_pos = cache_.ctx_pos();
                std::copy_n(cache_.last_logits(), vocab_size, onset.data() + hidden);
                have_onset = backend_.read_m1_head_input({onset.data(), hidden});
                if (!have_onset) std::fprintf(stderr, "[capture] hidden readback failed\n");
            }
        }
        loop_detected = run_length >= (fractional_digits ? 32u : 16u) || pair_matches >= 30;
    };
    if (verify) {
        std::fprintf(stderr, "[verify] temp=%g top_k=%u top_p=%g min_p=%g presence=%g frequency=%g repetition=%g "
                     "guard_eot=%d greedy=%d compact_eligible=%d single_query=%d direct_m1=%d max_tokens=%u\n",
                     sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.presence_penalty,
                     sp.frequency_penalty, sp.repetition_penalty, sp.guard_eot_in_think,
                     resolved.eligible_greedy_mtp_fastpath,
                     can_use_gpu_topk64(sp) && !std::getenv("Q4_FORCE_FULL_LOGITS"),
                     std::getenv("Q4_SINGLE_QUERY_INDEXER") != nullptr, direct, resolved.max_tokens);
    }
    while (!loop_detected && !client_disconnected && !parser.is_finished() && generated < resolved.max_tokens) {
        if (stop_requested_.load(std::memory_order_acquire)) {
            mid_stream_error = true;
            mid_err_msg = "Server shutdown requested";
            final_finish_reason = "cancelled";
            break;
        }
        uint32_t next_tok = 0u;
        if (generated == 0u) {
            // Sample first token directly from cached last_logits (0 extra forward pass!)
            sp.seq_pos  = cache_.ctx_pos();
            sp.in_think = parser.in_think();
            next_tok = sample_from_logits(cache_.last_logits(), vocab_size, sp, sampler_scratch_,
                                          capture_dir ? &selected_probability : nullptr);
            record_token(next_tok);
            prev_token = next_tok;
            ++generated;

            std::vector<OutputEvent> evs;
            parser.push_token(next_tok, evs);
            emit_events(evs);
            continue;
        }

        // Subsequent tokens: advance backend with prev_token
        if (!direct && resolved.eligible_greedy_mtp_fastpath) {
            GreedyMtpStepResult gres{};
            if (!backend_.step_greedy_mtp(prev_token, resolved.max_tokens - generated, &gres, &mid_err_msg)) {
                mid_stream_error = true;
                break;
            }
            // Backend committed prev_token + any accepted drafts; mirror exact committed tokens.
            cache_.note_generated_tokens(&prev_token, 1u, false);
            for (uint32_t k = 0u; k < gres.accepted_count && generated < resolved.max_tokens; ++k) {
                next_tok = gres.tokens[k];
                if (k + 1u < gres.accepted_count) {
                    cache_.note_generated_tokens(&next_tok, 1u, false);
                }
                record_token(next_tok);
                prev_token = next_tok;
                ++generated;

                std::vector<OutputEvent> evs;
                parser.push_token(next_tok, evs);
                emit_events(evs);
                if (parser.is_finished() || client_disconnected) break;
            }
        } else {
            bool used_stoch_mtp = false;
            if (!direct && snap.capabilities.has_mtp && snap.engine_runtime.mtp_depth > 0u) {
                SamplerStepContext sctx{};
                sctx.seq_pos         = cache_.ctx_pos();
                sctx.stream_id       = 0u;
                sctx.in_think        = parser.in_think();
                sctx.generated_ids   = sampler_scratch_.generated_tokens.data();
                sctx.generated_count = static_cast<uint32_t>(sampler_scratch_.generated_tokens.size());

                StochasticMtpStepResult sres{};
                std::string stoch_err;
                if (backend_.step_stochastic_mtp(prev_token, resolved, sctx, sampler_scratch_, &sres, &stoch_err)) {
                    used_stoch_mtp = true;
                    cache_.note_generated_tokens(&prev_token, 1u, false);
                    for (uint32_t k = 0u; k < sres.accepted_count && generated < resolved.max_tokens; ++k) {
                        next_tok = sres.tokens[k];
                        if (k + 1u < sres.accepted_count) {
                            cache_.note_generated_tokens(&next_tok, 1u, false);
                        }
                        record_token(next_tok);
                        prev_token = next_tok;
                        ++generated;

                        std::vector<OutputEvent> evs;
                        parser.push_token(next_tok, evs);
                        emit_events(evs);
                        if (parser.is_finished() || client_disconnected) break;
                    }
                }
            }
            if (backend_.device_lost()) {
                mid_stream_error = true;
                break;
            }
            if (!used_stoch_mtp) {
                // Write the full row once. A failed step must not expose a partial row.
                cache_.set_last_logits_valid(false);
                if (!backend_.step_decode_m1_logits(prev_token, cache_.mutable_last_logits(), &mid_err_msg)) {
                    mid_stream_error = true;
                    break;
                }
                cache_.note_generated_tokens(&prev_token, 1u, true);

                sp.seq_pos  = cache_.ctx_pos();
                sp.in_think = parser.in_think();
                next_tok = sample_from_logits(cache_.last_logits(), vocab_size, sp, sampler_scratch_,
                                              capture_dir ? &selected_probability : nullptr);
                record_token(next_tok);
                prev_token = next_tok;
                ++generated;

                std::vector<OutputEvent> evs;
                parser.push_token(next_tok, evs);
                emit_events(evs);
            }
        }
        if (backend_.device_lost()) {
            mid_stream_error = true;
            break;
        }
        if (!flush_initial()) client_disconnected = true;
    }

    if (!isolated_base.empty()) {
        // Align the first of the final 16 replay rows with the isolated hit
        // whenever the response provides at least 15 subsequent tokens.
        const auto& output = sampler_scratch_.generated_tokens;
        const size_t count = std::min<size_t>(output.size(), isolated_pos - prompt_tokens + 16u);
        const bool saved = write_private_file(isolated_base + ".prompt.u32", prompt_ids.data(),
                                              prompt_ids.size() * sizeof(uint32_t)) &&
            write_private_file(isolated_base + ".output.u32", output.data(), count * sizeof(uint32_t));
        std::fprintf(stderr, "[capture] isolated id=%llu onset=%u saved_tokens=%zu tokens_ok=%d\n",
                     trace_id, isolated_pos, count, saved);
    }
    if (loop_detected) {
        mid_stream_error = true;
        const bool alternating = pair_matches >= 30;
        const uint32_t loop_tokens = alternating ? 32u : run_length;
        mid_err_msg = alternating ? "Verification failed: 16 consecutive identical token pairs"
                                  : "Verification failed: " + std::to_string(run_length) +
                                    " consecutive identical tokens";
        final_finish_reason = "repetition";
        std::fprintf(stderr, "[verify] FAIL repetition id=%u generated=%u in_think=%d\n",
                     run_id, generated, parser.in_think());
        if (capture_dir) {
            const std::string base = std::string(capture_dir) + "/failure-" + std::to_string(trace_id);
            const auto& output = sampler_scratch_.generated_tokens;
            const bool tokens_ok = write_private_file(base + ".prompt.u32", prompt_ids.data(),
                                                      prompt_ids.size() * sizeof(uint32_t)) &&
                write_private_file(base + ".output.u32", output.data(), output.size() * sizeof(uint32_t));
            const bool head_ok = have_onset && onset_pos + loop_tokens == prompt_tokens + generated &&
                write_private_file(base + ".head.f32", onset.data(), onset.size() * sizeof(float));
            std::fprintf(stderr, "[capture] id=%llu prompt=%u generated=%u onset=%u tokens_ok=%d head_ok=%d\n",
                         trace_id, prompt_tokens, generated, prompt_tokens + generated - loop_tokens,
                         tokens_ok, head_ok);
        }
        const auto& rows = sampler_scratch_.targets;
        const size_t end = sampler_scratch_.target_rows;
        for (size_t i = end > rows.size() ? end - rows.size() : 0; i < end; ++i) {
            const auto& row = rows[i % rows.size()];
            std::fprintf(stderr, "[verify_target] pos=%u best=%u logit=%g gap=%g p=%g support=%u\n",
                         row.pos, row.best, row.logit, row.gap, row.probability, row.support);
        }
    }
    if (!parser.is_finished() && !mid_stream_error && !client_disconnected) {
        std::vector<OutputEvent> evs;
        parser.finish_length(evs);
        emit_events(evs);
    }

    // TBW-safe auto-checkpoint & snapshot sync
    (void)cache_.maybe_auto_checkpoint(snap.engine_runtime, std::chrono::steady_clock::now(), nullptr);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        sync_snapshots_locked();
    }

    const double gen_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - gen_t0).count();
    const double pf_tok_s = (pf_stats.elapsed_ms > 0.0 && pf_stats.tokens_prefilled > 0u)
        ? (static_cast<double>(pf_stats.tokens_prefilled) * 1000.0 / pf_stats.elapsed_ms)
        : 0.0;
    const double gen_tok_s = (gen_ms > 0.0 && generated > 0u)
        ? (static_cast<double>(generated) * 1000.0 / gen_ms)
        : 0.0;

    // Quiescent turn-boundary promotion (runs after decode completes, 0 ms decode/TTFT impact)
    if (backend_.device_lost()) {
        mid_stream_error = true;
        mid_err_msg = "GPU device lost";
    }
    if (!mid_stream_error) {
        backend_.on_turn_complete();
    } else {
        backend_.on_turn_aborted();
    }

    // Bound diagnostic work to the final 1024 tokens, independent of context length.
    const auto& history = sampler_scratch_.generated_tokens;
    if (history.size() >= 128 || final_finish_reason == "length") {
        const size_t start = history.size() > 1024 ? history.size()-1024 : 0;
        std::unordered_set<uint32_t> unique;
        std::unordered_set<uint64_t> grams;
        unsigned repeated = 0, opens = 0, closes = 0;
        for (size_t i=start; i<history.size(); ++i) {
            unique.insert(history[i]);
            opens += sampler_token_opens_think(history[i], sp);
            closes += sampler_token_closes_think(history[i], sp);
            if (i-start < 15) continue;
            uint64_t hash = 14695981039346656037ULL;
            for (size_t j=i-15; j<=i; ++j) hash = (hash ^ history[j])*1099511628211ULL;
            repeated += !grams.insert(hash).second;
        }
        if (final_finish_reason == "length" || repeated*2 > history.size()-start)
            std::fprintf(stderr,"[repetition] repeat_16gram=%u unique_last_1024=%zu think_open=%u think_close=%u\n",
                         repeated, unique.size(), opens, closes);
    }
    const std::string extra_tel = backend_.format_turn_telemetry(gen_ms);
    const uint32_t comp_tokens = parser.completion_tokens();
    const uint32_t reas_tokens = parser.reasoning_tokens();
    std::fprintf(stderr,
                 "[qwen4_serve][turn] action=%s prompt=%u cached=%u pf=%.1fms (%.1f tok/s) | gen=%u tok (%.1f tok/s) comp=%u reas=%u tools=%u finish=%s%s%s\n",
                 prefix_action_to_string(plan.action),
                 prompt_tokens,
                 plan.cached_tokens,
                 pf_stats.elapsed_ms,
                 pf_tok_s,
                 generated,
                 gen_tok_s,
                 comp_tokens,
                 reas_tokens,
                 parser.tool_call_count(),
                 final_finish_reason.c_str(),
                 extra_tel.empty() ? "" : " | ",
                 extra_tel.c_str());
    std::fflush(stderr);
    const json usage_obj = {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", comp_tokens},
        {"total_tokens", prompt_tokens + comp_tokens},
        {"prompt_tokens_details", {{"cached_tokens", plan.cached_tokens}}},
        {"completion_tokens_details", {{"reasoning_tokens", reas_tokens}}},
    };

    if (stream) {
        if (pending && backend_.device_lost()) {
            send_error_response(fd, 503, "GPU device lost", "engine_device_lost", "engine_device_lost");
            return;
        }
        if (!client_disconnected && flush_initial()) {
            if (mid_stream_error) {
                const std::string err_ev = "event: error\ndata: " +
                    json{{"error", {{"message", mid_err_msg}, {"type", backend_.device_lost() ? "engine_device_lost" : "server_error"}, {"param", nullptr}, {"code", "decode_error"}}}}.dump() +
                    "\n\n";
                (void)send_all(fd, err_ev.data(), err_ev.size());
            } else {
                (void)send_sse_chunk(make_chunk(json::object(), final_finish_reason));
                if (include_usage) {
                    json uchunk = {
                        {"id", cmpl_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", resp_model},
                        {"system_fingerprint", system_fingerprint_},
                        {"choices", json::array()},
                        {"usage", usage_obj},
                    };
                    (void)send_sse_chunk(uchunk);
                }
            }
            const char done_msg[] = "data: [DONE]\n\n";
            (void)send_all(fd, done_msg, sizeof(done_msg) - 1u);
        }
        return;
    }

    if (mid_stream_error) {
        send_error_response(fd, 500, mid_err_msg, "server_error", "decode_error");
        return;
    }

    json msg = {{"role", "assistant"}};
    if (!acc_reasoning.empty()) {
        msg["reasoning_content"] = acc_reasoning;
    }
    if (!acc_tool_calls.empty()) {
        msg["content"]    = acc_content.empty() ? json(nullptr) : json(acc_content);
        msg["tool_calls"] = acc_tool_calls;
    } else {
        msg["content"] = acc_content;
    }

    json resp = {
        {"id", cmpl_id},
        {"object", "chat.completion"},
        {"created", created},
        {"model", resp_model},
        {"system_fingerprint", system_fingerprint_},
        {"choices", json::array({
            {
                {"index", 0},
                {"message", msg},
                {"finish_reason", final_finish_reason},
            }
        })},
        {"usage", usage_obj},
    };
    send_json_response(fd, 200, resp.dump());
}

} // namespace qwen4
