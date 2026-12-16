#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "qwen4/decode_graph_abi.h"
#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "runtime/decode_scheduler.h"
#include "runtime/mtp_orchestrator.h"

namespace {

using namespace qwen4;
using namespace qwen4::runtime;

struct CliOptions {
    std::string      q4k_path       = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dual.q4k";
    std::string      engram_path    = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_q8_0.engram";
    std::string      mode_str       = "headless-32k";
    std::string      tokens_csv;
    std::string      tokens_in_path;   // --tokens-in <path.u32> (raw uint32 token IDs)
    std::string      dump_logits_path; // --dump-logits <path.bin> (raw [T-1, 248320] FP32 logits)
    std::string      prompt_text;
    std::string      kvc_load_path;
    std::string      kvc_save_path;
    std::string      trace_out_path;
    std::string      telemetry_json_path;
    std::string      shader_dir;
    uint32_t         mtp_depth      = 2u; // Default depth-2 (M=3) for Headless
    bool             mtp_depth_set  = false;
    uint32_t         max_new_tokens = 32u;
    bool             greedy         = true;
    float            temperature    = 0.0f;
    uint32_t         top_k          = 64u;
    uint64_t         seed           = 0x20261207ULL;
    bool             resskip        = false;
    float            resskip_thresh = 0.04f;
    bool             load_engram    = true;
    bool             allow_cow_dev  = false;
    bool             stop_on_eos    = true;
    bool             uniform_4p5    = false;
    // Milestone 1F: Option C-HQ3 ERT manifest & TinyLFU policy
    std::string      ert_manifest_path;
    uint32_t         ram_4p5_budget                     = 2000u;
    bool             unpin_cold_exit_boundary_to_ram4p5 = true;
    bool             enable_headless_lfu_promo          = false;
    uint32_t         lfu_promo_cadence                  = 16u;
    bool             allow_nvme_promo_headless          = false;
    // Milestone 1G Slice 1: opt-in vpmaddubsw (Q8_0_BLK16) CPU MoE activations
    bool             cpu_moe_int8_act                   = false;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "Options:\n"
        "  --model <path.q4k>            Path to dual-slab .q4k v1.2 file\n"
        "  --engram <path.engram>        Path to companion .engram v1 file\n"
        "  --no-engram                   Disable .engram loading\n"
        "  --mode <headless-32k|headless-264k|wayland-32k>  Runtime profile\n"
        "  --mtp-depth <0|1|2|3>         MTP draft depth (default 2 Headless, 0 Wayland)\n"
        "  --tokens <id1,id2,...>        Comma-separated prompt token IDs\n"
        "  --tokens-in <path.u32>        Binary uint32 prompt token IDs file\n"
        "  --dump-logits <path.bin>      Teacher-forced M=1 FP32 [T-1, 248320] logits dump\n"
        "  --prompt <text>               Prompt text (tokenized via encoding_qwen4.py / tiktoken)\n"
        "  --max-new-tokens <N>          Number of tokens to generate (default 32)\n"
        "  --greedy                      Force greedy lowest-vocab_id decoding (default)\n"
        "  --temperature <T>             Stochastic temperature (Philox-4x32-10)\n"
        "  --top-k <K>                   Top-K sampling cap (1..64, default 64)\n"
        "  --seed <u64>                  Philox-4x32-10 PRNG seed\n"
        "  --resskip                     Enable opt-in Wayland ResSkip (#32)\n"
        "  --resskip-thresh <F>          Wayland ResSkip threshold (default 0.04)\n"
        "  --kvc-load <path.kvc>         Restore .kvc v2 cartridge before decoding\n"
        "  --kvc-save <path.kvc>         Save .kvc v2 cartridge after decoding\n"
        "  --trace-out <path.q4rtr>      Export .q4rtr v1 routing trace (alias: --dump-rtr)\n"
        "  --telemetry-json <path.json>  Write telemetry summary JSON\n"
        "  --shader-dir <dir>            Override compiled SPIR-V directory\n"
        "  --allow-cow-dev               Allow COW filesystem when FS_NOCOW_FL unavailable\n"
        "  --uniform-4p5                 Evaluate all non-VRAM interior experts in 4.5-bpw NVFP4 (HQ-3 ref)\n"
        "  --no-stop-eos                 Do not stop early on eos_token_id (248044)\n"
        "  --ert-manifest <path.json>    Option C-HQ3 ERT priority manifest JSON (M1F)\n"
        "  --ram-4p5-budget <N>          4.5-bpw RAM slot budget when manifest supplied (default 2000)\n"
        "  --no-unpin-exit-boundary      Keep all L38-L39 exit-boundary experts pinned in VRAM\n"
        "  --enable-headless-lfu         Enable Headless TinyLFU RAM-DMA swapping (M1F)\n"
        "  --lfu-cadence <N>             TinyLFU swap check cadence in committed tokens (default 16)\n"
        "  --allow-nvme-promo            Allow NVMe slab_4p5 promotion in Headless mode\n"
        "  --cpu-moe-int8                Enable AVX2 vpmaddubsw (Q8_0_BLK16) CPU MoE for MC=1..3 (M1G)\n"
        "  --cpu-moe-fp32                Force legacy FP32 AVX2 CPU MoE path (default in Slice 1)\n"
        "  --help                        Show this help\n",
        prog);
}

bool parse_csv_tokens(const std::string& csv, std::vector<uint32_t>* out) {
    out->clear();
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char* end = nullptr;
        unsigned long val = std::strtoul(item.c_str(), &end, 10);
        if (end == item.c_str() || val >= kVocabSize) return false;
        out->push_back(static_cast<uint32_t>(val));
    }
    return !out->empty();
}

bool tokenize_prompt_tiktoken(const std::string& prompt, std::vector<uint32_t>* out) {
    // Uses upstream tiktoken / encoding_qwen4.py via python3 subprocess (no cl100k_base fallback).
    std::string cmd =
        "python3 -c \"import sys; sys.path.insert(0, 'tools/oracle'); "
        "from hf_qwen4_loader import load_qwen4_tokenizer; "
        "tok = load_qwen4_tokenizer('/home/marcos/Downloads/qwen4_store/raw_bf16'); "
        "ids = tok.encode(sys.stdin.read()); "
        "print(','.join(str(i) for i in ids))\"";
    FILE* pipe = nullptr;
    // Write prompt to temp file or pass via env to avoid shell quoting hazards
    const char* tmp_path = "/tmp/qwen4_cli_prompt.txt";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        if (!ofs) return false;
        ofs << prompt;
    }
    std::string full_cmd = cmd + " < " + tmp_path;
    pipe = ::popen(full_cmd.c_str(), "r");
    if (!pipe) return false;
    char buf[4096];
    std::string result;
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        result += buf;
    }
    const int rc = ::pclose(pipe);
    if (rc != 0) return false;
    while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    return parse_csv_tokens(result, out);
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--model") {
            const char* v = need("--model"); if (!v) return false; opts.q4k_path = v;
        } else if (arg == "--engram") {
            const char* v = need("--engram"); if (!v) return false; opts.engram_path = v;
        } else if (arg == "--no-engram") {
            opts.load_engram = false;
        } else if (arg == "--mode") {
            const char* v = need("--mode"); if (!v) return false; opts.mode_str = v;
        } else if (arg == "--mtp-depth") {
            const char* v = need("--mtp-depth"); if (!v) return false;
            opts.mtp_depth = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.mtp_depth_set = true;
        } else if (arg == "--tokens") {
            const char* v = need("--tokens"); if (!v) return false; opts.tokens_csv = v;
        } else if (arg == "--tokens-in") {
            const char* v = need("--tokens-in"); if (!v) return false; opts.tokens_in_path = v;
        } else if (arg == "--dump-logits") {
            const char* v = need("--dump-logits"); if (!v) return false; opts.dump_logits_path = v;
        } else if (arg == "--prompt") {
            const char* v = need("--prompt"); if (!v) return false; opts.prompt_text = v;
        } else if (arg == "--max-new-tokens") {
            const char* v = need("--max-new-tokens"); if (!v) return false;
            opts.max_new_tokens = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--greedy") {
            opts.greedy = true; opts.temperature = 0.0f;
        } else if (arg == "--temperature") {
            const char* v = need("--temperature"); if (!v) return false;
            opts.temperature = std::strtof(v, nullptr);
            opts.greedy = (opts.temperature <= 1e-6f);
        } else if (arg == "--top-k") {
            const char* v = need("--top-k"); if (!v) return false;
            opts.top_k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--seed") {
            const char* v = need("--seed"); if (!v) return false;
            opts.seed = std::strtoull(v, nullptr, 0);
        } else if (arg == "--resskip") {
            opts.resskip = true;
        } else if (arg == "--resskip-thresh") {
            const char* v = need("--resskip-thresh"); if (!v) return false;
            opts.resskip_thresh = std::strtof(v, nullptr);
        } else if (arg == "--kvc-load") {
            const char* v = need("--kvc-load"); if (!v) return false; opts.kvc_load_path = v;
        } else if (arg == "--kvc-save") {
            const char* v = need("--kvc-save"); if (!v) return false; opts.kvc_save_path = v;
        } else if (arg == "--trace-out" || arg == "--dump-rtr") {
            const char* v = need(arg.c_str()); if (!v) return false; opts.trace_out_path = v;
        } else if (arg == "--telemetry-json") {
            const char* v = need("--telemetry-json"); if (!v) return false; opts.telemetry_json_path = v;
        } else if (arg == "--shader-dir") {
            const char* v = need("--shader-dir"); if (!v) return false; opts.shader_dir = v;
        } else if (arg == "--allow-cow-dev") {
            opts.allow_cow_dev = true;
        } else if (arg == "--uniform-4p5") {
            opts.uniform_4p5 = true;
        } else if (arg == "--no-stop-eos") {
            opts.stop_on_eos = false;
        } else if (arg == "--ert-manifest") {
            const char* v = need("--ert-manifest"); if (!v) return false; opts.ert_manifest_path = v;
        } else if (arg.rfind("--ert-manifest=", 0) == 0) {
            opts.ert_manifest_path = arg.substr(15);
        } else if (arg == "--ram-4p5-budget") {
            const char* v = need("--ram-4p5-budget"); if (!v) return false;
            opts.ram_4p5_budget = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg.rfind("--ram-4p5-budget=", 0) == 0) {
            opts.ram_4p5_budget = static_cast<uint32_t>(std::strtoul(arg.c_str() + 17, nullptr, 10));
        } else if (arg == "--no-unpin-exit-boundary") {
            opts.unpin_cold_exit_boundary_to_ram4p5 = false;
        } else if (arg == "--enable-headless-lfu") {
            opts.enable_headless_lfu_promo = true;
        } else if (arg == "--lfu-cadence") {
            const char* v = need("--lfu-cadence"); if (!v) return false;
            opts.lfu_promo_cadence = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg.rfind("--lfu-cadence=", 0) == 0) {
            opts.lfu_promo_cadence = static_cast<uint32_t>(std::strtoul(arg.c_str() + 14, nullptr, 10));
        } else if (arg == "--allow-nvme-promo") {
            opts.allow_nvme_promo_headless = true;
        } else if (arg == "--cpu-moe-int8" || arg == "--cpu-moe-int8=1") {
            opts.cpu_moe_int8_act = true;
        } else if (arg == "--cpu-moe-fp32" || arg == "--cpu-moe-int8=0") {
            opts.cpu_moe_int8_act = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

void write_telemetry_json(const std::string& path,
                          const Q4DecodeTelemetry& t,
                          const MtpStats& mtp,
                          const std::vector<uint32_t>& generated_tokens) {
    std::ofstream ofs(path);
    if (!ofs) return;
    ofs << "{\n"
        << "  \"steps_executed\": " << t.steps_executed << ",\n"
        << "  \"tokens_generated\": " << t.tokens_generated << ",\n"
        << "  \"dispatches_per_step\": " << t.dispatches_per_step << ",\n"
        << "  \"decode_tok_s\": " << t.decode_tok_s << ",\n"
        << "  \"avg_step_ms\": " << t.avg_step_ms << ",\n"
        << "  \"pure_gpu_ms\": " << t.pure_gpu_ms << ",\n"
        << "  \"cpu_compute_ms\": " << t.cpu_compute_ms << ",\n"
        << "  \"gpu_wait_ms\": " << t.gpu_wait_ms << ",\n"
        << "  \"engram_wait_ms\": " << t.engram_wait_ms << ",\n"
        << "  \"cb_record_ms\": " << t.cb_record_ms << ",\n"
        << "  \"mtp_draft_ms\": " << t.mtp_draft_ms << ",\n"
        << "  \"mtp_verify_ms\": " << t.mtp_verify_ms << ",\n"
        << "  \"mtp_rollback_ms\": " << t.mtp_rollback_ms << ",\n"
        << "  \"max_wayland_block_ms\": " << t.max_wayland_block_ms << ",\n"
        << "  \"lm_head_gb_s\": " << t.lm_head_gb_s << ",\n"
        << "  \"kvc_restore_gb_s\": " << t.kvc_restore_gb_s << ",\n"
        << "  \"total_vram_hits\": " << t.total_vram_hits << ",\n"
        << "  \"total_cpu_misses\": " << t.total_cpu_misses << ",\n"
        << "  \"total_disk_misses\": " << t.total_disk_misses << ",\n"
        << "  \"boundary_cpu_misses\": " << t.boundary_cpu_misses << ",\n"
        << "  \"interior_vram_hits\": " << t.interior_vram_hits << ",\n"
        << "  \"interior_cpu_misses\": " << t.interior_cpu_misses << ",\n"
        << "  \"skipped_disk_count\": " << t.skipped_disk_count << ",\n"
        << "  \"hq2_promo_violations\": " << t.hq2_promo_violations << ",\n"
        << "  \"engram_cache_hits\": " << t.engram_cache_hits << ",\n"
        << "  \"engram_cache_misses\": " << t.engram_cache_misses << ",\n"
        << "  \"engram_watchdog_trips\": " << t.engram_watchdog_trips << ",\n"
        << "  \"moe_watchdog_trips\": " << t.moe_watchdog_trips << ",\n"
        << "  \"mtp_draft_tokens\": " << mtp.draft_tokens << ",\n"
        << "  \"mtp_accepted_drafts\": " << mtp.accepted_drafts << ",\n"
        << "  \"mtp_rollbacks\": " << mtp.rollbacks << ",\n"
        << "  \"mtp_mean_accepted\": " << mtp.mean_accepted_tokens_per_step() << ",\n"
        << "  \"dynamic_vk_allocs\": " << t.dynamic_vk_allocs << ",\n"
        << "  \"cached_delta_mib\": " << t.cached_delta_mib << ",\n"
        << "  \"swap_delta_kib\": " << t.swap_delta_kib << ",\n"
        << "  \"process_vm_swap_kib\": " << t.process_vm_swap_kib << ",\n"
        << "  \"major_faults\": " << t.major_faults << ",\n"
        << "  \"l2_l39_vram_hit_rate\": " << t.l2_l39_vram_hit_rate << ",\n"
        << "  \"promo_ms\": " << t.promo_ms << ",\n"
        << "  \"promo_ram_dma_count\": " << t.promo_ram_dma_count << ",\n"
        << "  \"promo_nvme_count\": " << t.promo_nvme_count << ",\n"
        << "  \"ram_4p5_active_slots\": " << t.ram_4p5_active_slots << ",\n"
        << "  \"entry_boundary_cpu_misses\": " << t.entry_boundary_cpu_misses << ",\n"
        << "  \"exit_boundary_ram4p5_hits\": " << t.exit_boundary_ram4p5_hits << ",\n"
        << "  \"generated_tokens\": [";
    for (size_t i = 0; i < generated_tokens.size(); ++i) {
        if (i) ofs << ", ";
        ofs << generated_tokens[i];
    }
    ofs << "]\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    DecodeSchedulerInitParams init_p{};
    init_p.q4k_path              = opts.q4k_path;
    init_p.engram_path           = opts.engram_path;
    init_p.shader_dir            = opts.shader_dir;
    init_p.allow_cow_dev         = opts.allow_cow_dev;
    init_p.load_engram           = opts.load_engram;
    init_p.force_uniform_4p5_cpu = opts.uniform_4p5;
    init_p.cpu_moe_int8_act      = opts.cpu_moe_int8_act;

    if (opts.mode_str == "headless-264k") {
        init_p.config.profile            = Q4RuntimeProfile::HEADLESS_264K;
        init_p.config.max_context_tokens = kQsaMaxSeqLen;
    } else if (opts.mode_str == "wayland-32k") {
        init_p.config.profile            = Q4RuntimeProfile::WAYLAND_32K;
        init_p.config.max_context_tokens = 32768u;
        init_p.config.moe_watchdog_us    = 100000ULL;
        init_p.config.engram_watchdog_us = 20000ULL;
        if (!opts.mtp_depth_set) opts.mtp_depth = 0u;
    } else {
        init_p.config.profile            = Q4RuntimeProfile::HEADLESS_32K;
        init_p.config.max_context_tokens = 32768u;
    }

    init_p.config.mtp_depth            = opts.mtp_depth;
    init_p.config.resskip_enabled      = opts.resskip;
    init_p.config.resskip_thresh       = opts.resskip_thresh;
    init_p.config.greedy               = opts.greedy;
    init_p.config.temperature          = opts.temperature;
    init_p.config.top_k                = opts.top_k;
    init_p.config.philox_seed          = opts.seed;
    init_p.config.record_routing_trace = !opts.trace_out_path.empty();
    init_p.config.ert_manifest_path    = opts.ert_manifest_path;
    init_p.config.ram_4p5_budget       = opts.ram_4p5_budget;
    init_p.config.unpin_cold_exit_boundary_to_ram4p5 = opts.unpin_cold_exit_boundary_to_ram4p5;
    init_p.config.enable_headless_lfu_promo          = opts.enable_headless_lfu_promo;
    init_p.config.lfu_promo_cadence                  = opts.lfu_promo_cadence;
    init_p.config.allow_nvme_promo_headless          = opts.allow_nvme_promo_headless;

    init_p.ert_manifest_path                  = opts.ert_manifest_path;
    init_p.ram_4p5_budget                     = opts.ram_4p5_budget;
    init_p.unpin_cold_exit_boundary_to_ram4p5 = opts.unpin_cold_exit_boundary_to_ram4p5;
    init_p.enable_headless_lfu_promo          = opts.enable_headless_lfu_promo;
    init_p.lfu_promo_cadence                  = opts.lfu_promo_cadence;
    init_p.allow_nvme_promo_headless          = opts.allow_nvme_promo_headless;

    std::vector<uint32_t> prompt_tokens;
    if (!opts.tokens_in_path.empty()) {
        std::ifstream tf(opts.tokens_in_path, std::ios::binary | std::ios::ate);
        if (!tf) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", opts.tokens_in_path.c_str());
            return 1;
        }
        const std::streamsize bytes = tf.tellg();
        if (bytes < 8 || (bytes % 4) != 0) {
            std::fprintf(stderr, "ERROR: bad .u32 size (%lld B) in %s\n",
                         static_cast<long long>(bytes), opts.tokens_in_path.c_str());
            return 1;
        }
        prompt_tokens.resize(static_cast<size_t>(bytes / 4));
        tf.seekg(0);
        tf.read(reinterpret_cast<char*>(prompt_tokens.data()), bytes);
        if (!tf) {
            std::fprintf(stderr, "ERROR: failed reading %s\n", opts.tokens_in_path.c_str());
            return 1;
        }
    } else if (!opts.tokens_csv.empty()) {
        if (!parse_csv_tokens(opts.tokens_csv, &prompt_tokens)) {
            std::fprintf(stderr, "Failed to parse --tokens CSV\n");
            return 1;
        }
    } else if (!opts.prompt_text.empty()) {
        if (!tokenize_prompt_tiktoken(opts.prompt_text, &prompt_tokens)) {
            std::fprintf(stderr, "Failed to tokenize --prompt via encoding_qwen4.py / tiktoken\n");
            return 1;
        }
    } else {
        prompt_tokens = {kBosTokenId};
    }

    DecodeScheduler scheduler;
    std::string err;
    Q4Status st = scheduler.init(init_p, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "DecodeScheduler::init failed (%s): %s\n", q4_status_name(st), err.c_str());
        return 1;
    }

    if (!opts.dump_logits_path.empty()) {
        if (prompt_tokens.size() < 2u) {
            std::fprintf(stderr, "ERROR: --dump-logits requires at least 2 prompt tokens\n");
            return 1;
        }
        std::ofstream lf(opts.dump_logits_path, std::ios::binary | std::ios::trunc);
        if (!lf) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", opts.dump_logits_path.c_str());
            return 1;
        }
        st = scheduler.reset_sequence(&err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "ERROR: reset_sequence failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }

        std::vector<float> logits;
        logits.reserve(kVocabSize);
        const size_t n_eval = prompt_tokens.size() - 1u; // evaluate tokens[0 .. T-2]

        for (size_t t = 0u; t < n_eval; ++t) {
            const uint32_t tok = prompt_tokens[t];
            DecodeStepOutput step_out{};
            st = scheduler.step_decode(&tok, 1u, &step_out, true, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "ERROR: step_decode failed at t=%zu (%s): %s\n",
                             t, q4_status_name(st), err.c_str());
                return 1;
            }
            st = scheduler.read_last_logits(0u, &logits, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "ERROR: read_last_logits failed at t=%zu (%s): %s\n",
                             t, q4_status_name(st), err.c_str());
                return 1;
            }
            if (logits.size() != kVocabSize) {
                std::fprintf(stderr, "ERROR: unexpected logits size %zu (expected %u) at t=%zu\n",
                             logits.size(), kVocabSize, t);
                return 1;
            }
            lf.write(reinterpret_cast<const char*>(logits.data()),
                     static_cast<std::streamsize>(kVocabSize * sizeof(float)));
        }
        lf.flush();
        std::fprintf(stderr, "[qwen4_decode] dumped %zu x %u FP32 logits -> %s\n",
                     n_eval, kVocabSize, opts.dump_logits_path.c_str());
        return lf.good() ? 0 : 1;
    }

    if (!opts.kvc_load_path.empty()) {
        io::KvcIoStats kstats{};
        st = scheduler.load_kvc_v2(opts.kvc_load_path, &kstats, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "load_kvc_v2 failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[kvc_load] slot=%c gen=%llu seq_len=%u %.2f GB/s\n",
                     kstats.active_slot,
                     static_cast<unsigned long long>(kstats.generation_seq),
                     kstats.seq_len,
                     kstats.throughput_gbps);
    }

    MtpOrchestrator mtp;
    mtp.init(&scheduler, opts.mtp_depth, opts.greedy, opts.temperature, opts.top_k, opts.seed);

    std::vector<uint32_t> generated;
    st = mtp.generate(prompt_tokens, opts.max_new_tokens, opts.stop_on_eos, &generated, &err);
    if (!is_ok(st)) {
        std::fprintf(stderr, "MtpOrchestrator::generate failed (%s): %s\n", q4_status_name(st), err.c_str());
        return 1;
    }

    std::printf("GENERATED_TOKENS:");
    for (size_t i = 0u; i < generated.size(); ++i) {
        std::printf("%s%u", (i == 0u) ? " " : ",", generated[i]);
    }
    std::printf("\n");

    const Q4DecodeTelemetry& tel = scheduler.telemetry();
    std::fprintf(stderr,
                 "[qwen4_decode] mode=%s mtp_depth=%u dispatches=%u tok_s=%.2f avg_ms=%.2f "
                 "vram_hits=%llu cpu_misses=%llu disk_misses=%llu\n",
                 opts.mode_str.c_str(),
                 opts.mtp_depth,
                 tel.dispatches_per_step,
                 tel.decode_tok_s,
                 tel.avg_step_ms,
                 static_cast<unsigned long long>(tel.total_vram_hits),
                 static_cast<unsigned long long>(tel.total_cpu_misses),
                 static_cast<unsigned long long>(tel.total_disk_misses));

    if (!opts.kvc_save_path.empty()) {
        io::KvcIoStats kstats{};
        st = scheduler.save_kvc_v2(opts.kvc_save_path, &kstats, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "save_kvc_v2 failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
    }

    if (!opts.trace_out_path.empty()) {
        st = scheduler.export_q4rtr_trace(opts.trace_out_path, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "export_q4rtr_trace failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
    }

    if (!opts.telemetry_json_path.empty()) {
        write_telemetry_json(opts.telemetry_json_path, tel, mtp.stats(), generated);
    }

    return 0;
}
