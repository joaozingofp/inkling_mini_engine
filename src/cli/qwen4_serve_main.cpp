#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/http_server.h"
#include "qwen4/server_settings.h"
#include "server/live_engine_backend.h"
#include "server/qwen4_tokenizer.h"

namespace {

using namespace qwen4;
using namespace qwen4::runtime;
namespace fs = std::filesystem;

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

double read_rss_mib() {
    std::ifstream f("/proc/self/statm");
    long pages_total = 0, pages_rss = 0;
    if (f >> pages_total >> pages_rss) {
        return static_cast<double>(pages_rss) * 4096.0 / (1024.0 * 1024.0);
    }
    return 0.0;
}

std::string read_cpu_governor() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    std::string gov;
    if (f >> gov) return gov;
    return "unknown";
}

bool file_exists(const std::string& p) {
    std::error_code ec;
    return !p.empty() && fs::exists(p, ec);
}

struct ServeOptions {
    std::string mode_str          = "headless-32k";
    std::string q4k_path          = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k";
    std::string engram_path       = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
    bool        load_engram       = true;
    std::string tokenizer_dir     = "/home/marcos/Downloads/qwen4_store/raw_bf16";
    std::string ert_manifest_path = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";
    bool        use_ert_manifest  = true;
    std::string ert_state_path;
    bool stall_weighted_lfu = true;
    uint32_t    ram_4p5_budget    = 1024u;
    bool        ram_budget_set    = false;
    bool        cpu_moe_int8      = true;
    bool        elastic_vram      = true;
    bool        prefill_warmup    = true;
    bool        enable_lfu        = true;
    bool        lfu_set           = false;
    bool        pld_enabled       = true;
    uint32_t    draft_shortlist   = 49152u;
    bool auto_depth = false;
    uint32_t    mtp_depth         = 2u;
    bool        mtp_depth_set     = false;
    float       mtp_p_min         = 0.80f;
    float       mtp_joint_p_min   = 0.60f;
    float       mtp_d2_joint_p_min = 0.55f;
    uint32_t    tb_nvme_promo     = 48u;
    bool        tb_nvme_promo_set = false;
    bool        allow_cow_dev     = false;

    std::string host              = "127.0.0.1";
    uint16_t    port              = 8080u;
    std::string model_id          = "qwen4-35b-a3b";
    std::string model_alias;
    std::string api_key;
    std::string kvc_dir;
    std::string trace_out;

    std::string reasoning_effort  = "high";
    bool        enable_thinking   = true;
    bool        preserve_thinking = true;
    uint32_t    default_max_tokens = 65536u;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --mode <headless-32k|headless-264k|wayland-32k>  Runtime profile (default: headless-32k)\n"
        "  --model <path.q4k>            Path to dual-slab .q4k v1.2 file\n"
        "  --engram <path>               Path to .engram file (auto-default if present)\n"
        "  --no-engram                   Disable .engram loading\n"
        "  --tokenizer-dir <dir>         Tokenizer directory (tiktoken.model + tokenizer_config.json)\n"
        "  --ert-manifest <path>         ERT priority manifest JSON (auto-default if present)\n"
        "  --no-ert-manifest             Disable ERT manifest\n"
        "  --[no-]stall-weighted-lfu     Weight expert heat by exposed wait (default on)\n"
        "  --ram-4p5-budget <N>          4.5-bpw RAM slot budget (default: 1024)\n"
        "  --cpu-moe-int8 / --cpu-moe-fp32  Enable/disable AVX2 int8 CPU MoE (default: on)\n"
        "  --mtp-depth <0|1|2|3|auto>    MTP depth (default 2 headless, 0 wayland)\n"
        "  --host <ip>                   Bind host (default: 127.0.0.1)\n"
        "  --port <port>                 Bind port (default: 8080)\n"
        "  --model-id <id>               OpenAI model ID (default: qwen4-35b-a3b)\n"
        "  --model-alias <alias>         Optional secondary model alias\n"
        "  --api-key <secret>            Optional Bearer API key for /v1/*\n"
        "  --kvc-dir <dir>               NOCOW directory for .kvc v2 cartridges\n"
        "  --trace-out <path>            Optional .q4rtr routing trace path\n"
        "  --reasoning-effort <off|low|high|xhigh>  Default reasoning effort (default: high)\n"
        "  --no-thinking                 Disable thinking by default\n"
        "  --no-preserve-thinking        Strip prior turns' thinking by default\n"
        "  --default-max-tokens <N>      Default max completion tokens (default: 65536)\n"
        "  --allow-cow-dev               Allow COW filesystem for .kvc dev testing\n"
        "  --help                        Show this help\n",
        prog);
}

bool parse_args(int argc, char** argv, ServeOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--mode") {
            const char* v = need("--mode"); if (!v) return false; opts.mode_str = v;
        } else if (arg == "--model") {
            const char* v = need("--model"); if (!v) return false; opts.q4k_path = v;
        } else if (arg == "--engram") {
            const char* v = need("--engram"); if (!v) return false; opts.engram_path = v; opts.load_engram = true;
        } else if (arg == "--no-engram") {
            opts.load_engram = false;
        } else if (arg == "--tokenizer-dir") {
            const char* v = need("--tokenizer-dir"); if (!v) return false; opts.tokenizer_dir = v;
        } else if (arg == "--ert-manifest") {
            const char* v = need("--ert-manifest"); if (!v) return false; opts.ert_manifest_path = v; opts.use_ert_manifest = true;
        } else if (arg == "--no-ert-manifest") {
            opts.use_ert_manifest = false;
        } else if (arg == "--ert-state") {
            const char* v = need("--ert-state"); if (!v) return false; opts.ert_state_path = v;
        } else if (arg == "--ram-4p5-budget") {
            const char* v = need("--ram-4p5-budget"); if (!v) return false;
            opts.ram_4p5_budget = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.ram_budget_set = true;
        } else if (arg == "--cpu-moe-int8") {
            opts.cpu_moe_int8 = true;
        } else if (arg == "--cpu-moe-fp32") {
            opts.cpu_moe_int8 = false;
        } else if (arg == "--elastic-vram") {
            opts.elastic_vram = true;
        } else if (arg == "--no-elastic-vram") {
            opts.elastic_vram = false;
        } else if (arg == "--prefill-warmup") {
            opts.prefill_warmup = true;
        } else if (arg == "--no-prefill-warmup") {
            opts.prefill_warmup = false;
        } else if (arg == "--stall-weighted-lfu" || arg == "--no-stall-weighted-lfu") {
            opts.stall_weighted_lfu = arg == "--stall-weighted-lfu";
        } else if (arg == "--enable-headless-lfu") {
            opts.enable_lfu = true; opts.lfu_set = true;
        } else if (arg == "--no-headless-lfu") {
            opts.enable_lfu = false; opts.lfu_set = true;
        } else if (arg == "--pld") {
            opts.pld_enabled = true;
        } else if (arg == "--no-pld") {
            opts.pld_enabled = false;
        } else if (arg == "--draft-shortlist") {
            const char* v = need("--draft-shortlist"); if (!v) return false;
            opts.draft_shortlist = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--mtp-depth") {
            const char* v = need("--mtp-depth"); if (!v) return false;
            opts.auto_depth = std::string(v) == "auto";
            opts.mtp_depth = opts.auto_depth ? 3u : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.mtp_depth_set = true;
        } else if (arg == "--mtp-p-min") {
            const char* v = need("--mtp-p-min"); if (!v) return false;
            opts.mtp_p_min = std::strtof(v, nullptr);
        } else if (arg == "--mtp-joint-p-min") {
            const char* v = need("--mtp-joint-p-min"); if (!v) return false;
            opts.mtp_joint_p_min = std::strtof(v, nullptr);
        } else if (arg == "--mtp-d2-joint-p-min") {
            const char* v = need("--mtp-d2-joint-p-min"); if (!v) return false;
            opts.mtp_d2_joint_p_min = std::strtof(v, nullptr);
        } else if (arg == "--turn-boundary-nvme-promo") {
            const char* v = need("--turn-boundary-nvme-promo"); if (!v) return false;
            opts.tb_nvme_promo = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.tb_nvme_promo_set = true;
        } else if (arg == "--host") {
            const char* v = need("--host"); if (!v) return false; opts.host = v;
        } else if (arg == "--port") {
            const char* v = need("--port"); if (!v) return false;
            opts.port = static_cast<uint16_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--model-id") {
            const char* v = need("--model-id"); if (!v) return false; opts.model_id = v;
        } else if (arg == "--model-alias") {
            const char* v = need("--model-alias"); if (!v) return false; opts.model_alias = v;
        } else if (arg == "--api-key") {
            const char* v = need("--api-key"); if (!v) return false; opts.api_key = v;
        } else if (arg == "--kvc-dir") {
            const char* v = need("--kvc-dir"); if (!v) return false; opts.kvc_dir = v;
        } else if (arg == "--trace-out") {
            const char* v = need("--trace-out"); if (!v) return false; opts.trace_out = v;
        } else if (arg == "--reasoning-effort") {
            const char* v = need("--reasoning-effort"); if (!v) return false; opts.reasoning_effort = v;
        } else if (arg == "--no-thinking") {
            opts.enable_thinking = false;
        } else if (arg == "--no-preserve-thinking") {
            opts.preserve_thinking = false;
        } else if (arg == "--default-max-tokens") {
            const char* v = need("--default-max-tokens"); if (!v) return false;
            opts.default_max_tokens = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--allow-cow-dev") {
            opts.allow_cow_dev = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    ServeOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // 1. Load pure C++20 tiktoken tokenizer
    Qwen4Tokenizer tokenizer;
    std::string err;
    if (!tokenizer.load_from_dir(opts.tokenizer_dir, &err)) {
        std::fprintf(stderr, "[qwen4_serve] Tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    // 2. Configure DecodeSchedulerInitParams
    DecodeSchedulerInitParams init_p{};
    init_p.q4k_path        = opts.q4k_path;
    init_p.load_engram     = opts.load_engram && file_exists(opts.engram_path);
    init_p.engram_path     = init_p.load_engram ? opts.engram_path : std::string{};
    init_p.allow_cow_dev   = opts.allow_cow_dev;
    init_p.cpu_moe_int8_act = opts.cpu_moe_int8;

    Q4RuntimeProfile profile = Q4RuntimeProfile::HEADLESS_32K;
    if (opts.mode_str == "headless-264k") {
        profile = Q4RuntimeProfile::HEADLESS_264K;
    } else if (opts.mode_str == "wayland-32k") {
        profile = Q4RuntimeProfile::WAYLAND_32K;
    } else if (opts.mode_str != "headless-32k") {
        std::fprintf(stderr, "[qwen4_serve] Unknown --mode '%s'\n", opts.mode_str.c_str());
        return 1;
    }
    init_p.config.profile            = profile;
    init_p.config.max_context_tokens = (profile == Q4RuntimeProfile::HEADLESS_264K) ? 264192u : 32768u;
    init_p.elastic_vram              = opts.elastic_vram;
    init_p.enable_prefill_warmup     = opts.prefill_warmup;
    init_p.draft_shortlist_k         = opts.draft_shortlist;
    init_p.enable_headless_lfu_promo = opts.lfu_set ? opts.enable_lfu : (profile != Q4RuntimeProfile::WAYLAND_32K);

    if (!opts.ram_budget_set) {
        opts.ram_4p5_budget = 1024u;
    }
    init_p.committed_trace_path = opts.trace_out;
    init_p.stall_weighted_lfu = opts.stall_weighted_lfu;
    init_p.ram_4p5_budget = opts.ram_4p5_budget;
    if (opts.use_ert_manifest && file_exists(opts.ert_manifest_path)) {
        init_p.ert_manifest_path = opts.ert_manifest_path;
    }

    if (!opts.mtp_depth_set) {
        opts.mtp_depth = (profile == Q4RuntimeProfile::WAYLAND_32K) ? 0u : 2u;
    }
    init_p.config.mtp_depth = opts.mtp_depth;

    // 3. Initialize LiveEngineBackend
    LiveEngineBackend backend;
    if (!backend.init(init_p, opts.model_id, opts.model_alias, opts.mode_str,
                      opts.kvc_dir, opts.mtp_depth, &err)) {
        std::fprintf(stderr, "[qwen4_serve] Engine init failed: %s\n", err.c_str());
        return 1;
    }

    const auto effective_ram_slots = backend.scheduler().telemetry().ram_4p5_active_slots;
    if ((std::getenv("Q4_VERIFY_REPETITION") || std::getenv("Q4_VERIFY_HEAD_DIR")) &&
        opts.ram_budget_set && opts.elastic_vram &&
        profile == Q4RuntimeProfile::HEADLESS_264K && effective_ram_slots != opts.ram_4p5_budget) {
        std::fprintf(stderr, "[qwen4_serve] Verification stopped before serving: "
                     "requested %u RAM slots, effective %u\n", opts.ram_4p5_budget, effective_ram_slots);
        return 1;
    }

    if (!opts.tb_nvme_promo_set) {
        opts.tb_nvme_promo = (profile == Q4RuntimeProfile::HEADLESS_264K && opts.elastic_vram) ? 48u : 0u;
    }
    backend.set_turn_boundary_nvme_promo(opts.tb_nvme_promo);

    if (!opts.ert_state_path.empty() && file_exists(opts.ert_state_path)) {
        uint32_t warmed = 0u;
        std::string ert_err;
        if (!backend.load_ert_state(opts.ert_state_path, &warmed, &ert_err)) {
            std::fprintf(stderr, "[qwen4_serve] Warning: --ert-state load failed: %s\n", ert_err.c_str());
        }
    }

    // 4. Build startup ServerRuntimeSettings
    ServerRuntimeSettings settings;
    settings.capabilities   = backend.capabilities();
    settings.engine_runtime = backend.runtime_settings();
    settings.engine_runtime.auto_depth = opts.auto_depth;
    settings.engine_runtime.mtp_p_min          = opts.mtp_p_min;
    settings.engine_runtime.mtp_joint_p_min    = opts.mtp_joint_p_min;
    settings.engine_runtime.mtp_d2_joint_p_min = opts.mtp_d2_joint_p_min;
    settings.engine_runtime.pld_enabled        = opts.pld_enabled;
    settings.engine_runtime.draft_shortlist    = opts.draft_shortlist;
    settings.engine_runtime.enable_headless_lfu = init_p.enable_headless_lfu_promo;
    settings.engine_runtime.record_routing_trace = !opts.trace_out.empty();
    settings.engine_runtime.trace_out_path     = opts.trace_out;
    (void)backend.apply_runtime_settings(settings.engine_runtime, nullptr);
    settings.generation.enable_thinking    = opts.enable_thinking;
    if (auto eff = parse_reasoning_effort(opts.reasoning_effort)) {
        settings.generation.reasoning_effort = *eff;
    }
    if (!settings.generation.enable_thinking) {
        settings.generation.reasoning_effort = ReasoningEffort::OFF;
    }
    settings.generation.preserve_thinking  = opts.preserve_thinking;
    settings.generation.default_max_tokens = std::min(opts.default_max_tokens,
                                                      settings.capabilities.max_context_tokens);
    settings.snapshot_startup_baseline();

    // 5. Start HTTP/1.1 + SSE server
    HttpServerConfig hcfg{};
    hcfg.host    = opts.host;
    hcfg.port    = opts.port;
    hcfg.api_key = opts.api_key;

    HttpServer server(backend, tokenizer, settings, hcfg);
    if (!server.start(&err)) {
        std::fprintf(stderr, "[qwen4_serve] HTTP start failed: %s\n", err.c_str());
        backend.shutdown();
        return 1;
    }

    const auto& cap = backend.capabilities();
    const auto& rt  = backend.runtime_settings();
    const std::string gov = read_cpu_governor();
    std::fprintf(stderr,
        "[qwen4_serve] READY http://%s:%u/v1\n"
        "  model=%s%s%s profile=%s max_ctx=%u mtp_depth=%u (p_min=%.2f jp_min=%.2f) sdma=%s\n"
        "  elastic_vram=%d ram_4p5=%u lfu=%d pld=%d draft_shortlist=%u cpu_governor=%s\n"
        "  ert=%s kvc_dir=%s rss=%.1f MiB swap=%llu KiB\n",
        opts.host.c_str(), server.bound_port(),
        cap.model_id.c_str(),
        cap.model_alias.empty() ? "" : " alias=",
        cap.model_alias.c_str(),
        cap.profile_name.c_str(),
        cap.max_context_tokens,
        rt.mtp_depth, rt.mtp_p_min, rt.mtp_joint_p_min,
        cap.dedicated_sdma ? "dedicated" : "fallback",
        init_p.elastic_vram ? 1 : 0,
        init_p.ram_4p5_budget,
        rt.enable_headless_lfu ? 1 : 0,
        rt.pld_enabled ? 1 : 0,
        rt.draft_shortlist,
        gov.c_str(),
        init_p.ert_manifest_path.empty() ? "none" : init_p.ert_manifest_path.c_str(),
        cap.kvc_dir.empty() ? "none" : cap.kvc_dir.c_str(),
        read_rss_mib(),
        static_cast<unsigned long long>(DecodeScheduler::query_process_vm_swap_kib()));
    std::fflush(stderr);

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::fprintf(stderr, "[qwen4_serve] Shutting down cleanly...\n");
    server.stop();
    if (!opts.ert_state_path.empty()) {
        std::string save_err;
        if (!backend.save_ert_state(opts.ert_state_path, &save_err)) {
            std::fprintf(stderr, "[qwen4_serve] Warning: --ert-state save failed: %s\n", save_err.c_str());
        }
    }
    backend.shutdown();
    return 0;
}
