#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "qwen4/engine_backend.h"
#include "qwen4/sampler.h"
#include "qwen4/server_settings.h"
#include "qwen4/session_cache.h"
#include "server/qwen4_tokenizer.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 2: Localhost HTTP/1.1 + SSE OpenAI-Compatible Server
// ============================================================================

struct HttpServerConfig {
    std::string host           = "127.0.0.1";
    uint16_t    port           = 8080u; // 0 = ephemeral OS-assigned port
    std::string api_key;                // empty = no auth required
    size_t      max_body_bytes = 32u * 1024u * 1024u; // 32 MiB
};

class HttpServer {
public:
    HttpServer(IEngineBackend& backend,
               const Qwen4Tokenizer& tokenizer,
               ServerRuntimeSettings initial_settings,
               HttpServerConfig config = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Binds socket and starts background accept loop.
    bool start(std::string* err = nullptr);
    void stop();

    bool     is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const noexcept { return bound_port_; }
    bool     is_busy() const noexcept { return busy_.load(std::memory_order_acquire); }

    // Accessor for tests / Slice 3 CLI inspection.
    SessionCacheManager& session_cache() noexcept { return cache_; }

private:
    struct HttpRequest {
        std::string method;
        std::string path;
        std::string version;
        std::string authorization;
        size_t      content_length = 0u;
        std::string body;
    };

    void accept_loop();
    void handle_client(int client_fd);
    bool read_http_request(int fd, HttpRequest& req, int& out_err_status, std::string& out_err_msg);

    static bool send_all(int fd, const char* data, size_t len) noexcept;
    static void send_json_response(int fd, int status_code, const std::string& body,
                                   const std::string& extra_headers = {});
    void send_error_response(int fd, int status_code,
                                    const std::string& message,
                                    const std::string& type,
                                    const std::string& code,
                                    const std::string& extra_headers = {});

    void handle_health(int fd);
    void handle_models_list(int fd);
    void handle_model_get(int fd, const std::string& model_id);
    void handle_settings_get(int fd);
    void handle_settings_patch(int fd, const std::string& body);
    void handle_settings_reset(int fd);
    void handle_kvc_list(int fd);
    void handle_kvc_save(int fd, const std::string& body);
    void handle_kvc_load(int fd, const std::string& body);
    void handle_session_reset(int fd);
    void handle_chat_completions(int fd, const std::string& body);

    IEngineBackend&       backend_;
    const Qwen4Tokenizer& tokenizer_;
    HttpServerConfig      config_;

    mutable std::mutex    meta_mu_;
    ServerRuntimeSettings settings_;
    SessionCacheManager   cache_;
    uint32_t              snapshot_ctx_pos_ = 0u;
    std::string           snapshot_active_kvc_;
    std::vector<KvcCartridgeInfo> snapshot_cartridges_;

    std::atomic<bool>     busy_{false};
    std::atomic<bool>     running_{false};
    std::atomic<bool>     stop_requested_{false};
    std::atomic<uint64_t> active_workers_{0u};
    std::atomic<uint64_t> req_seq_{0u};

    int                   listen_fd_  = -1;
    uint16_t              bound_port_ = 0u;
    std::thread           accept_thread_;
    std::chrono::steady_clock::time_point start_time_;
    std::string           system_fingerprint_;
    SamplerScratch        sampler_scratch_;

    void sync_snapshots_locked();
};

} // namespace qwen4
