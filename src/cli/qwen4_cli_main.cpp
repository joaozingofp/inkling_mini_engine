#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <deque>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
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
    bool auto_depth = false;
    bool             mtp_depth_set  = false;
    float            mtp_p_min      = 0.80f; // Stage-1 gate for adaptive M=2 <-> M=3 when mtp_depth==2
    bool             mtp_p_min_set  = false;
    float            mtp_joint_p_min = 0.60f; // Stage-2 joint p0*p1 gate before M=3 verify (0.0 disables)
    bool             mtp_joint_p_min_set = false;
    float            mtp_d2_joint_p_min = 0.55f; // Stage-3 joint p0*p1*p2 gate before M=4 verify (0.0 disables)
    bool             mtp_d2_joint_p_min_set = false;
    bool             pld_enabled    = true;  // Zero-VRAM Core-0 Prompt-Lookup Decoding (default ON)
    uint32_t         max_new_tokens = 32u;
    bool             max_new_set    = false;
    bool             greedy         = true;
    bool             sampling_set   = false;
    float            temperature    = 0.0f;
    uint32_t         top_k          = 64u;
    bool             top_k_set      = false;
    float            top_p          = 1.0f;
    bool             top_p_set      = false;
    float            presence_penalty = 0.0f;
    bool             presence_set     = false;
    uint64_t         seed           = 0x20261207ULL;
    bool             seed_set       = false;
    bool             model_set      = false;
    bool             cpu_int8_set   = false;
    // Interactive multi-turn chat mode
    bool             chat_mode      = false;
    // Phase 2B headless line-protocol server mode
    bool             repl_mode      = false;
    bool             chat_thinking  = true;
    std::string      system_prompt;
    std::string      tokenizer_dir  = "/home/marcos/Downloads/qwen4_store/raw_bf16";
    bool             resskip        = false;
    float            resskip_thresh = 0.04f;
    bool             load_engram    = true;
    bool             allow_cow_dev  = false;
    bool             stop_on_eos    = true;
    bool             uniform_4p5    = false;
    // Milestone 1F: Option C-HQ3 ERT manifest & TinyLFU policy
    std::string      ert_manifest_path;
    std::string      ert_state_path;
    bool stall_weighted_lfu = true;
    uint32_t         ram_4p5_budget                     = 2000u;
    bool             ram_4p5_budget_set                 = false;
    bool             unpin_cold_exit_boundary_to_ram4p5 = true;
    bool             enable_headless_lfu_promo          = false;
    uint32_t         lfu_promo_cadence                  = 16u;
    uint32_t         lfu_max_swaps                      = 4u;
    uint32_t         lfu_age_period                     = 128u;
    bool             allow_nvme_promo_headless          = false;
    // Milestone 1G Slice 1: opt-in vpmaddubsw (Q8_0_BLK16) CPU MoE activations
    bool             cpu_moe_int8_act                   = false;
    // Phase 2A Slice 3: chunked prefill (default ON for prompt.size() > 16 unless --dump-logits)
    bool             prefill_fast                       = true;
    // Step 0: opt-in per-kernel-family GPU timestamp profiler (M=1,2,3; zero overhead when OFF)
    uint32_t         profile_seq_len = 0;
    bool             profile_position_set = false;
    unsigned replay_m = 0;
    std::string replay_failure;
    uint32_t replay_cold = 0, replay_cached = 0;
    bool profile_cpu_layers = false, diag_first = false, profile_i8_m4 = false;
    bool             profile_kernels                    = false;
    // Slice 4A / Slice 6: Elastic bidirectional VRAM arena (+934 ram_4p5 shadow slots),
    // prefill-guided elastic warmup, & draft-only shortlist
    bool             elastic_vram                       = true;
    bool             enable_prefill_warmup              = true;
    uint32_t         draft_shortlist_k                  = 49152u;
    bool             gdn_o_fp16                         = false;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "Options:\n"
        "  --model <path.q4k>            Path to dual-slab .q4k v1.2 file\n"
        "  --engram <path.engram>        Path to companion .engram v1 file\n"
        "  --no-engram                   Disable .engram loading\n"
        "  --mode <headless-32k|headless-264k|wayland-32k>  Runtime profile\n"
        "  --mtp-depth <0|1|2|3|auto>         MTP draft depth (default 2 Headless, 0 Wayland)\n"
        "  --mtp-p-min <F>               Stage-1 adaptive M=2<->M=3 draft0 gate (default 0.80 for depth=2, 0.0=off)\n"
        "  --mtp-joint-p-min <F>         Stage-2 adaptive M=2<->M=3 joint p0*p1 gate (default 0.60 for depth=2, 0.0=off)\n"
        "  --pld / --no-pld              Enable/disable zero-VRAM Core-0 Prompt-Lookup Decoding (default ON)\n"
        "  --elastic-vram / --no-elastic-vram  Enable/disable elastic bidirectional VRAM arena in headless-264k (default ON)\n"
        "  --prefill-warmup / --no-prefill-warmup  Enable/disable prefill-guided elastic VRAM warmup (default ON)\n"
        "  --draft-shortlist <K>         Draft-only lm_head shortlist size (default 49152; 0 = full 248320)\n"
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
        "  --replay-split <cold> <cached> Replay prior M1 turn before long suffix prefill\n"
        "  --replay-failure <output.u32>  Prefill --tokens-in, force output, dump last 16 target rows\n"
        "  --replay-m <1..4>             Replay input tokens in fixed batches at --profile-seq-len\n"
        "  --[no-]stall-weighted-lfu     Weight expert heat by exposed wait (default on)\n"
        "  --ram-4p5-budget <N>          4.5-bpw RAM slot budget when manifest supplied (default 2000)\n"
        "  --no-unpin-exit-boundary      Keep all L38-L39 exit-boundary experts pinned in VRAM\n"
        "  --enable-headless-lfu         Enable Headless TinyLFU RAM-DMA swapping (M1F)\n"
        "  --lfu-cadence <N>             TinyLFU swap check cadence in committed tokens (default 16)\n"
        "  --lfu-max-swaps <K>           Max TinyLFU RAM<->VRAM swaps per boundary (1..8, default 4)\n"
        "  --lfu-age-period <N>          TinyLFU heat-halving period in committed tokens (default 128)\n"
        "  --allow-nvme-promo            Allow NVMe slab_4p5 promotion in Headless mode\n"
        "  --cpu-moe-int8                Enable AVX2 vpmaddubsw (Q8_0_BLK16) CPU MoE for MC=1..3 (M1G)\n"
        "  --cpu-moe-fp32                Force legacy FP32 AVX2 CPU MoE path (default in Slice 1)\n"
        "  --prefill-fast                Use Phase 2A chunked prefill for prompts > 16 tokens (default)\n"
        "  --prefill-serial              Force M=1 serial prompt feeding via step_decode\n"
        "  --profile-seq-len N           Synthetic profile position (omit to keep prompt)\n"
        "  --diag-first-token            Compare two prefills and sequential M1, then exit\n"
        "  --profile-cpu-int8-m4         Profile only, enable M4 INT8 CPU groups for A/B\n"
        "  --profile-cpu-layers          Include per-layer CPU service and poll costs\n"
        "  --profile-kernels             Run per-kernel-family GPU timestamp profile for M=1,2,3,4 and exit\n"
        "  --chat                        Interactive multi-turn chat REPL (loads model-card gen defaults)\n"
        "  --repl                        Persistent line-protocol server mode for qwen4_tty_chat.py\n"
        "  --top-p <P>                   Nucleus sampling top-p (0.01..1.0, chat default 0.95 / 0.80)\n"
        "  --presence-penalty <F>        Presence penalty (0..2, chat default 0.0 thinking / 1.5 no-think)\n"
        "  --system <text>               Optional system prompt for --chat\n"
        "  --no-thinking                 Disable <think> reasoning block in --chat\n"
        "  --tokenizer-dir <dir>         Tokenizer directory (default /home/marcos/Downloads/qwen4_store/raw_bf16)\n"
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

bool tokenize_prompt_tiktoken(const std::string& prompt,
                              const std::string& tokenizer_dir,
                              std::vector<uint32_t>* out) {
    // Uses upstream tiktoken.model + Qwen4 special tokens via tools/chat_tokenizer_worker.py (no cl100k_base fallback).
    std::string cmd =
        "python3 -c \"import sys; sys.path.insert(0, 'tools'); "
        "from chat_tokenizer_worker import FastQwen4Tok; "
        "tok = FastQwen4Tok(sys.argv[1]); "
        "ids = tok.tokenize_segment(sys.stdin.read(), allow_special=True); "
        "print(','.join(str(i) for i in ids))\" \"" + tokenizer_dir + "\"";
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
            const char* v = need("--model"); if (!v) return false; opts.q4k_path = v; opts.model_set = true;
        } else if (arg == "--engram") {
            const char* v = need("--engram"); if (!v) return false; opts.engram_path = v;
        } else if (arg == "--no-engram") {
            opts.load_engram = false;
        } else if (arg == "--mode") {
            const char* v = need("--mode"); if (!v) return false; opts.mode_str = v;
        } else if (arg == "--mtp-depth") {
            const char* v = need("--mtp-depth"); if (!v) return false;
            opts.auto_depth = std::string(v) == "auto";
            opts.mtp_depth = opts.auto_depth ? 3u : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.mtp_depth_set = true;
        } else if (arg == "--mtp-p-min") {
            const char* v = need("--mtp-p-min"); if (!v) return false;
            opts.mtp_p_min = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            opts.mtp_p_min_set = true;
        } else if (arg == "--mtp-joint-p-min") {
            const char* v = need("--mtp-joint-p-min"); if (!v) return false;
            opts.mtp_joint_p_min = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            opts.mtp_joint_p_min_set = true;
        } else if (arg == "--mtp-d2-joint-p-min") {
            const char* v = need("--mtp-d2-joint-p-min"); if (!v) return false;
            opts.mtp_d2_joint_p_min = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            opts.mtp_d2_joint_p_min_set = true;
        } else if (arg == "--pld") {
            opts.pld_enabled = true;
        } else if (arg == "--no-pld") {
            opts.pld_enabled = false;
        } else if (arg == "--elastic-vram") {
            opts.elastic_vram = true;
        } else if (arg == "--no-elastic-vram") {
            opts.elastic_vram = false;
        } else if (arg == "--prefill-warmup") {
            opts.enable_prefill_warmup = true;
        } else if (arg == "--no-prefill-warmup") {
            opts.enable_prefill_warmup = false;
        } else if (arg == "--draft-shortlist") {
            const char* v = need("--draft-shortlist"); if (!v) return false;
            opts.draft_shortlist_k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--gdn-o-fp16") {
            opts.gdn_o_fp16 = true;
        } else if (arg == "--no-gdn-o-fp16") {
            opts.gdn_o_fp16 = false;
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
            opts.max_new_set = true;
        } else if (arg == "--greedy") {
            opts.greedy = true; opts.temperature = 0.0f; opts.sampling_set = true;
        } else if (arg == "--temperature") {
            const char* v = need("--temperature"); if (!v) return false;
            opts.temperature = std::strtof(v, nullptr);
            opts.greedy = (opts.temperature <= 1e-6f);
            opts.sampling_set = true;
        } else if (arg == "--top-k") {
            const char* v = need("--top-k"); if (!v) return false;
            opts.top_k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.top_k_set = true;
        } else if (arg == "--top-p") {
            const char* v = need("--top-p"); if (!v) return false;
            opts.top_p = std::strtof(v, nullptr);
            opts.top_p_set = true;
        } else if (arg == "--presence-penalty") {
            const char* v = need("--presence-penalty"); if (!v) return false;
            opts.presence_penalty = std::strtof(v, nullptr);
            opts.presence_set = true;
        } else if (arg == "--seed") {
            const char* v = need("--seed"); if (!v) return false;
            opts.seed = std::strtoull(v, nullptr, 0);
            opts.seed_set = true;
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
        } else if (arg == "--ert-state") {
            const char* v = need("--ert-state"); if (!v) return false; opts.ert_state_path = v;
        } else if (arg.rfind("--ert-state=", 0) == 0) {
            opts.ert_state_path = arg.substr(12);
        } else if (arg == "--ram-4p5-budget") {
            const char* v = need("--ram-4p5-budget"); if (!v) return false;
            opts.ram_4p5_budget = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.ram_4p5_budget_set = true;
        } else if (arg.rfind("--ram-4p5-budget=", 0) == 0) {
            opts.ram_4p5_budget = static_cast<uint32_t>(std::strtoul(arg.c_str() + 17, nullptr, 10));
            opts.ram_4p5_budget_set = true;
        } else if (arg == "--no-unpin-exit-boundary") {
            opts.unpin_cold_exit_boundary_to_ram4p5 = false;
        } else if (arg == "--stall-weighted-lfu" || arg == "--no-stall-weighted-lfu") {
            opts.stall_weighted_lfu = arg == "--stall-weighted-lfu";
        } else if (arg == "--enable-headless-lfu") {
            opts.enable_headless_lfu_promo = true;
        } else if (arg == "--lfu-cadence") {
            const char* v = need("--lfu-cadence"); if (!v) return false;
            opts.lfu_promo_cadence = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg.rfind("--lfu-cadence=", 0) == 0) {
            opts.lfu_promo_cadence = static_cast<uint32_t>(std::strtoul(arg.c_str() + 14, nullptr, 10));
        } else if (arg == "--lfu-max-swaps") {
            const char* v = need("--lfu-max-swaps"); if (!v) return false;
            opts.lfu_max_swaps = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg.rfind("--lfu-max-swaps=", 0) == 0) {
            opts.lfu_max_swaps = static_cast<uint32_t>(std::strtoul(arg.c_str() + 16, nullptr, 10));
        } else if (arg == "--lfu-age-period") {
            const char* v = need("--lfu-age-period"); if (!v) return false;
            opts.lfu_age_period = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg.rfind("--lfu-age-period=", 0) == 0) {
            opts.lfu_age_period = static_cast<uint32_t>(std::strtoul(arg.c_str() + 17, nullptr, 10));
        } else if (arg == "--allow-nvme-promo") {
            opts.allow_nvme_promo_headless = true;
        } else if (arg == "--cpu-moe-int8" || arg == "--cpu-moe-int8=1") {
            opts.cpu_moe_int8_act = true; opts.cpu_int8_set = true;
        } else if (arg == "--cpu-moe-fp32" || arg == "--cpu-moe-int8=0") {
            opts.cpu_moe_int8_act = false; opts.cpu_int8_set = true;
        } else if (arg == "--prefill-fast") {
            opts.prefill_fast = true;
        } else if (arg == "--prefill-serial") {
            opts.prefill_fast = false;
        } else if (arg == "--replay-split") {
            for (auto* value : {&opts.replay_cold, &opts.replay_cached}) {
                const char* v = need("--replay-split");
                if (!v || *v < '1' || *v > '9') return false;
                char* end = nullptr;
                const auto n = std::strtoul(v, &end, 10);
                if (*end || n > UINT32_MAX) return false;
                *value = static_cast<uint32_t>(n);
            }
            if (opts.replay_cold >= opts.replay_cached) return false;
        } else if (arg == "--replay-failure") {
            const char* v = need("--replay-failure"); if (!v || !*v) return false;
            opts.replay_failure = v;
        } else if (arg == "--replay-m") {
            const char* v = need("--replay-m");
            if (!v || v[0] < '1' || v[0] > '4' || v[1]) return false;
            opts.replay_m = v[0] - '0';
        } else if (arg == "--diag-first-token") {
            opts.diag_first = true;
        } else if (arg == "--profile-cpu-int8-m4") {
            opts.profile_i8_m4 = opts.profile_cpu_layers = opts.profile_kernels = true;
        } else if (arg == "--profile-cpu-layers") {
            opts.profile_cpu_layers = opts.profile_kernels = true;
        } else if (arg == "--profile-kernels") {
            opts.profile_kernels = true;
        } else if (arg == "--profile-seq-len") {
            const char* v = need("--profile-seq-len");
            if (!v || !*v) return false;
            char* end = nullptr;
            const auto n = std::strtoul(v, &end, 10);
            if (*end || n > kQsaMaxSeqLen - 4u) return false;
            opts.profile_seq_len = static_cast<uint32_t>(n);
            opts.profile_position_set = true;
        } else if (arg == "--chat") {
            opts.chat_mode = true;
        } else if (arg == "--repl") {
            opts.repl_mode = true;
        } else if (arg == "--system") {
            const char* v = need("--system"); if (!v) return false; opts.system_prompt = v;
        } else if (arg == "--no-thinking") {
            opts.chat_thinking = false;
        } else if (arg == "--tokenizer-dir") {
            const char* v = need("--tokenizer-dir"); if (!v) return false; opts.tokenizer_dir = v;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return !opts.replay_cached || !opts.replay_failure.empty();
}

void write_telemetry_json(const std::string& path,
                          const Q4DecodeTelemetry& t,
                          const MtpStats& mtp,
                          const std::vector<uint32_t>& generated_tokens) {
    std::ofstream ofs(path);
    if (!ofs) return;
    const double committed_tok_s = (mtp.gen_wall_ms > 0.0)
                                       ? mtp.committed_tok_s(generated_tokens.size())
                                       : t.decode_tok_s;
    const double avg_round_ms = (mtp.verify_steps > 0ULL && mtp.gen_wall_ms > 0.0)
                                    ? mtp.avg_round_ms()
                                    : t.avg_round_ms;
    ofs << "{\n"
        << "  \"steps_executed\": " << t.steps_executed << ",\n"
        << "  \"rounds_executed\": " << mtp.verify_steps << ",\n"
        << "  \"tokens_generated\": " << generated_tokens.size() << ",\n"
        << "  \"tokens_verified\": " << t.tokens_verified << ",\n"
        << "  \"dispatches_per_step\": " << t.dispatches_per_step << ",\n"
        << "  \"committed_tok_s\": " << committed_tok_s << ",\n"
        << "  \"decode_tok_s\": " << committed_tok_s << ",\n"
        << "  \"verify_slot_tok_s\": " << t.raw_verify_tok_s << ",\n"
        << "  \"gen_wall_ms\": " << mtp.gen_wall_ms << ",\n"
        << "  \"avg_round_ms\": " << avg_round_ms << ",\n"
        << "  \"avg_verify_ms\": " << t.avg_step_ms << ",\n"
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
        << "  \"mtp_m2_rounds\": " << mtp.mtp_m2_rounds << ",\n"
        << "  \"mtp_m3_rounds\": " << mtp.mtp_m3_rounds << ",\n"
        << "  \"mtp_m4_rounds\": " << mtp.mtp_m4_rounds << ",\n"
        << "  \"mtp_d1_skipped\": " << mtp.mtp_d1_skipped << ",\n"
        << "  \"mtp_d1_dropped\": " << mtp.mtp_d1_dropped << ",\n"
        << "  \"mtp_d2_dropped\": " << mtp.mtp_d2_dropped << ",\n"
        << "  \"pld_hits\": " << mtp.pld_hits << ",\n"
        << "  \"pld_accepted\": " << mtp.pld_accepted << ",\n"
        << "  \"pld_draft_ms_saved\": " << mtp.pld_draft_ms_saved << ",\n"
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
        << "  \"elastic_vram_slots\": " << t.elastic_vram_slots << ",\n"
        << "  \"elastic_evictions\": " << t.elastic_evictions << ",\n"
        << "  \"elastic_boot_dma_ms\": " << t.elastic_boot_dma_ms << ",\n"
        << "  \"entry_boundary_cpu_misses\": " << t.entry_boundary_cpu_misses << ",\n"
        << "  \"exit_boundary_ram4p5_hits\": " << t.exit_boundary_ram4p5_hits << ",\n"
        << "  \"generated_tokens\": [";
    for (size_t i = 0; i < generated_tokens.size(); ++i) {
        if (i) ofs << ", ";
        ofs << generated_tokens[i];
    }
    ofs << "]\n}\n";
}

bool file_readable(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

std::string bytes_to_hex(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(s.size() * 2u);
    for (size_t i = 0u; i < s.size(); ++i) {
        const uint8_t b = static_cast<uint8_t>(s[i]);
        out[i * 2u + 0u] = kHex[(b >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[b & 0xFu];
    }
    return out;
}

std::string hex_to_bytes(const std::string& h) {
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    std::string out;
    out.reserve(h.size() / 2u);
    for (size_t i = 0u; i + 1u < h.size(); i += 2u) {
        const int hi = nib(h[i]);
        const int lo = nib(h[i + 1u]);
        if (hi < 0 || lo < 0) break;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

class TokenizerWorker {
public:
    ~TokenizerWorker() { stop(); }

    bool start(const std::string& worker_script, const std::string& tok_dir) {
        int p2c[2]{-1, -1}, c2p[2]{-1, -1};
        if (::pipe(p2c) != 0 || ::pipe(c2p) != 0) return false;

        pid_ = ::fork();
        if (pid_ < 0) {
            ::close(p2c[0]); ::close(p2c[1]);
            ::close(c2p[0]); ::close(c2p[1]);
            return false;
        }
        if (pid_ == 0) {
            ::dup2(p2c[0], STDIN_FILENO);
            ::dup2(c2p[1], STDOUT_FILENO);
            ::close(p2c[0]); ::close(p2c[1]);
            ::close(c2p[0]); ::close(c2p[1]);
            const char* argv[] = {"python3", worker_script.c_str(), tok_dir.c_str(), nullptr};
            ::execvp("python3", const_cast<char* const*>(argv));
            ::_exit(127);
        }

        ::close(p2c[0]);
        ::close(c2p[1]);
        to_child_   = ::fdopen(p2c[1], "w");
        from_child_ = ::fdopen(c2p[0], "r");
        if (!to_child_ || !from_child_) {
            stop();
            return false;
        }

        std::string line;
        if (!read_line(&line)) {
            stop();
            return false;
        }
        return line.find("\"ok\": true") != std::string::npos || line.find("\"ok\":true") != std::string::npos;
    }

    void stop() noexcept {
        if (to_child_) {
            std::fputs("{\"op\":\"quit\"}\n", to_child_);
            std::fflush(to_child_);
            std::fclose(to_child_);
            to_child_ = nullptr;
        }
        if (from_child_) {
            std::fclose(from_child_);
            from_child_ = nullptr;
        }
        if (pid_ > 0) {
            int status = 0;
            ::waitpid(pid_, &status, 0);
            pid_ = -1;
        }
    }

    bool encode_turn(bool is_first,
                     bool need_im_end,
                     bool thinking,
                     const std::string& system_msg,
                     const std::string& user_msg,
                     std::vector<uint32_t>* out_ids) {
        if (!to_child_ || !from_child_) return false;
        std::fprintf(to_child_,
                     "{\"op\":\"encode_turn\",\"is_first\":%s,\"need_im_end\":%s,\"thinking\":%s,"
                     "\"system_hex\":\"%s\",\"user_hex\":\"%s\"}\n",
                     is_first ? "true" : "false",
                     need_im_end ? "true" : "false",
                     thinking ? "true" : "false",
                     bytes_to_hex(system_msg).c_str(),
                     bytes_to_hex(user_msg).c_str());
        std::fflush(to_child_);

        std::string line;
        if (!read_line(&line)) return false;
        const size_t lb = line.find('[');
        const size_t rb = line.find(']', (lb == std::string::npos) ? 0u : lb);
        if (lb == std::string::npos || rb == std::string::npos) return false;
        return parse_csv_tokens(line.substr(lb + 1u, rb - lb - 1u), out_ids);
    }

    bool decode_delta(const std::vector<uint32_t>& ids, std::string* out_text) {
        if (!to_child_ || !from_child_ || ids.empty()) {
            out_text->clear();
            return true;
        }
        std::fputs("{\"op\":\"decode_delta\",\"ids\":[", to_child_);
        for (size_t i = 0u; i < ids.size(); ++i) {
            std::fprintf(to_child_, "%s%u", (i == 0u) ? "" : ",", ids[i]);
        }
        std::fputs("]}\n", to_child_);
        std::fflush(to_child_);

        std::string line;
        if (!read_line(&line)) return false;
        const size_t key = line.find("\"hex\"");
        if (key == std::string::npos) return false;
        const size_t q1 = line.find('"', line.find(':', key) + 1u);
        if (q1 == std::string::npos) return false;
        const size_t q2 = line.find('"', q1 + 1u);
        if (q2 == std::string::npos) return false;
        *out_text = hex_to_bytes(line.substr(q1 + 1u, q2 - q1 - 1u));
        return true;
    }

    void reset_stream() {
        if (!to_child_ || !from_child_) return;
        std::fputs("{\"op\":\"reset_stream\"}\n", to_child_);
        std::fflush(to_child_);
        std::string line;
        read_line(&line);
    }

private:
    bool read_line(std::string* out) {
        out->clear();
        char buf[4096];
        while (std::fgets(buf, sizeof(buf), from_child_) != nullptr) {
            out->append(buf);
            if (!out->empty() && out->back() == '\n') {
                return true;
            }
        }
        return !out->empty();
    }

    pid_t pid_        = -1;
    FILE* to_child_   = nullptr;
    FILE* from_child_ = nullptr;
};

volatile std::sig_atomic_t g_chat_interrupt = 0;

void chat_sigint_handler(int /*sig*/) {
    g_chat_interrupt = 1;
}

void apply_chat_model_card_sampling(CliOptions& opts, bool thinking) {
    if (!opts.sampling_set) {
        opts.temperature = thinking ? 1.0f : 0.7f;
        opts.greedy      = false;
    }
    if (!opts.top_k_set) {
        opts.top_k = 20u;
    }
    if (!opts.top_p_set) {
        opts.top_p = thinking ? 0.95f : 0.80f;
    }
    if (!opts.presence_set) {
        opts.presence_penalty = thinking ? 0.0f : 1.5f;
    }
}

int run_chat_repl(DecodeScheduler& scheduler,
                  MtpOrchestrator& mtp,
                  CliOptions& opts,
                  bool initial_loaded_kvc) {
    std::string worker_path = "tools/chat_tokenizer_worker.py";
    if (!file_readable(worker_path)) {
        worker_path = "../tools/chat_tokenizer_worker.py";
    }
    if (!file_readable(worker_path)) {
        std::fprintf(stderr, "ERROR: cannot find tools/chat_tokenizer_worker.py (run from repo root)\n");
        return 1;
    }

    TokenizerWorker tok_worker;
    if (!tok_worker.start(worker_path, opts.tokenizer_dir)) {
        std::fprintf(stderr, "ERROR: failed starting tokenizer worker for %s\n", opts.tokenizer_dir.c_str());
        return 1;
    }

    std::signal(SIGINT, chat_sigint_handler);

    bool thinking = opts.chat_thinking;
    apply_chat_model_card_sampling(opts, thinking);
    mtp.set_sampling(opts.greedy, opts.temperature, opts.top_k, opts.top_p, opts.presence_penalty);

    std::printf("\n=== Qwen4-35B-A3B Live Multi-Turn Chat ===\n");
    std::printf("Engine: mode=%s mtp_depth=%u ctx_max=%u | thinking=%s temp=%.2f top_k=%u top_p=%.2f presence=%.2f\n",
                opts.mode_str.c_str(), opts.mtp_depth, scheduler.config().max_context_tokens,
                thinking ? "ON(high)" : "OFF", opts.temperature, opts.top_k, opts.top_p, opts.presence_penalty);
    std::printf("Commands: /reset, /think on|off, /save <path.kvc>, /load <path.kvc>, /stats, /quit\n\n");
    std::fflush(stdout);

    uint32_t turn_idx = initial_loaded_kvc ? 1u : 0u;
    bool need_im_end  = initial_loaded_kvc;
    bool has_pending_tail = false;
    uint32_t pending_tail_tok = 0u;
    std::vector<uint8_t> seen_tmp;

    std::string line;
    while (true) {
        std::printf("You> ");
        std::fflush(stdout);
        g_chat_interrupt = 0;
        if (!std::getline(std::cin, line)) {
            if (std::cin.eof()) {
                std::printf("\n");
                break;
            }
            std::cin.clear();
            std::printf("\n");
            continue;
        }
        if (line.empty()) continue;

        if (line[0] == '/') {
            std::istringstream iss(line);
            std::string cmd, arg;
            iss >> cmd >> arg;
            if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
                break;
            } else if (cmd == "/reset") {
                std::string rerr;
                Q4Status rst = scheduler.reset_sequence(&rerr);
                if (!is_ok(rst)) {
                    std::fprintf(stderr, "[error] reset_sequence failed: %s\n", rerr.c_str());
                } else {
                    turn_idx = 0u;
                    need_im_end = true;
                    has_pending_tail = false;
                    mtp.reset_anchor();
                    mtp.reset_stats();
                    tok_worker.reset_stream();
                    std::printf("[reset] KV/GDN/PLE state cleared (seq_len=0).\n\n");
                }
                continue;
            } else if (cmd == "/think") {
                if (arg == "on" || arg == "ON") thinking = true;
                else if (arg == "off" || arg == "OFF") thinking = false;
                else thinking = !thinking;
                opts.sampling_set = false;
                opts.top_p_set    = false;
                opts.presence_set = false;
                apply_chat_model_card_sampling(opts, thinking);
                mtp.set_sampling(opts.greedy, opts.temperature, opts.top_k, opts.top_p, opts.presence_penalty);
                std::printf("[think] %s | temp=%.2f top_k=%u top_p=%.2f presence=%.2f\n\n",
                            thinking ? "ON(high)" : "OFF", opts.temperature, opts.top_k, opts.top_p, opts.presence_penalty);
                continue;
            } else if (cmd == "/save" && !arg.empty()) {
                io::KvcIoStats ks{};
                std::string kerr;
                Q4Status kst = scheduler.save_kvc_v2(arg, &ks, &kerr);
                if (!is_ok(kst)) std::fprintf(stderr, "[error] save_kvc_v2: %s\n", kerr.c_str());
                else std::printf("[kvc_save] %s (seq_len=%u, %.2f ms)\n\n", arg.c_str(), ks.seq_len, ks.elapsed_ms);
                continue;
            } else if (cmd == "/load" && !arg.empty()) {
                io::KvcIoStats ks{};
                std::string kerr;
                Q4Status kst = scheduler.load_kvc_v2(arg, &ks, &kerr);
                if (!is_ok(kst)) {
                    std::fprintf(stderr, "[error] load_kvc_v2: %s\n", kerr.c_str());
                } else {
                    turn_idx = (ks.seq_len > 0u) ? 1u : 0u;
                    need_im_end = (ks.seq_len > 0u);
                    has_pending_tail = false;
                    mtp.reset_anchor();
                    std::printf("[kvc_load] %s (seq_len=%u, %.2f GB/s)\n\n", arg.c_str(), ks.seq_len, ks.throughput_gbps);
                }
                continue;
            } else if (cmd == "/stats") {
                const auto& tel = scheduler.telemetry();
                const auto& ms  = mtp.stats();
                std::printf("[stats] ctx=%u/%u vram_hits=%llu cpu_misses=%llu disk_misses=%llu mtp_acc=%.2f tok/step (%.1f%%)\n\n",
                            scheduler.seq_len(), scheduler.config().max_context_tokens,
                            static_cast<unsigned long long>(tel.total_vram_hits),
                            static_cast<unsigned long long>(tel.total_cpu_misses),
                            static_cast<unsigned long long>(tel.total_disk_misses),
                            ms.mean_accepted_tokens_per_step(),
                            ms.draft_acceptance_rate() * 100.0);
                continue;
            } else {
                std::printf("Commands: /reset, /think on|off, /save <path.kvc>, /load <path.kvc>, /stats, /quit\n\n");
                continue;
            }
        }

        // 1. Encode user turn delta tokens via upstream Qwen4ChatEncoder
        std::vector<uint32_t> turn_tokens;
        if (!tok_worker.encode_turn(turn_idx == 0u, need_im_end, thinking,
                                    (turn_idx == 0u) ? opts.system_prompt : std::string(),
                                    line, &turn_tokens)) {
            std::fprintf(stderr, "[error] tokenizer worker failed encoding turn\n");
            break;
        }
        if (turn_idx > 0u && has_pending_tail) {
            turn_tokens.insert(turn_tokens.begin(), pending_tail_tok);
            has_pending_tail = false;
        }

        // 2. Prefill ONLY the new turn delta tokens onto live KV/GDN/PLE state
        std::string err;
        PrefillStats pstats{};
        const auto pf_t0 = std::chrono::steady_clock::now();
        Q4Status st = scheduler.prefill_tokens(turn_tokens.data(),
                                               static_cast<uint32_t>(turn_tokens.size()),
                                               &pstats, &err);
        const auto pf_t1 = std::chrono::steady_clock::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(pf_t1 - pf_t0).count();
        if (!is_ok(st)) {
            std::fprintf(stderr, "\n[error] prefill_tokens failed (%s): %s\n", q4_status_name(st), err.c_str());
            if (st == Q4Status::INVALID_ARGUMENT) {
                std::printf("[hint] Context full — use /reset to start a fresh session.\n\n");
                continue;
            }
            return 1;
        }
        mtp.reset_anchor();

        // 3. Stream assistant response (displaying <think>...</think> cleanly)
        std::printf("Assistant> %s", thinking ? "<think>" : "");
        std::fflush(stdout);

        const auto gen_t0 = std::chrono::steady_clock::now();
        uint32_t gen_count = 0u;
        uint32_t cur_tok = 0u;
        bool stop_hit = false;
        uint32_t stop_tok_val = 0u;

        auto emit_stream = [&](const std::vector<uint32_t>& ids) {
            if (ids.empty()) return;
            std::string txt;
            if (tok_worker.decode_delta(ids, &txt) && !txt.empty()) {
                std::fwrite(txt.data(), 1u, txt.size(), stdout);
                std::fflush(stdout);
            }
        };

        if (opts.max_new_tokens > 0u) {
            if (opts.presence_penalty > 0.0f) {
                seen_tmp.assign((kVocabSize + 7u) / 8u, 0u);
                for (uint32_t h : scheduler.token_history()) {
                    if (h < kVocabSize) seen_tmp[h >> 3u] |= static_cast<uint8_t>(1u << (h & 7u));
                }
            }
            const uint32_t first_pos = (scheduler.seq_len() > 0u) ? (scheduler.seq_len() - 1u) : 0u;
            cur_tok = sample_token_from_lm_out(
                pstats.last_lm_out, opts.greedy, opts.temperature, opts.top_k, opts.seed, first_pos,
                nullptr, opts.top_p, opts.presence_penalty,
                (opts.presence_penalty > 0.0f) ? &seen_tmp : nullptr);

            if (cur_tok == kEosTokenId || cur_tok == 248046u) {
                stop_hit = true;
                stop_tok_val = cur_tok;
            } else {
                emit_stream({cur_tok});
                ++gen_count;
            }
        }

        while (!stop_hit && !g_chat_interrupt && gen_count < opts.max_new_tokens) {
            MtpStepResult res{};
            st = mtp.step(cur_tok, &res, &err, /*stop_at_eos=*/true);
            if (!is_ok(st)) {
                std::fprintf(stderr, "\n[error] step failed (%s): %s\n", q4_status_name(st), err.c_str());
                if (st == Q4Status::INVALID_ARGUMENT) {
                    std::printf("\n[hint] Context capacity reached; closing turn cleanly.\n");
                    stop_hit = false;
                    break;
                }
                return 1;
            }
            std::vector<uint32_t> print_batch;
            for (uint32_t tok : res.emitted_tokens) {
                if (tok == kEosTokenId || tok == 248046u) {
                    stop_hit = true;
                    stop_tok_val = tok;
                    break;
                }
                if (gen_count >= opts.max_new_tokens) break;
                print_batch.push_back(tok);
                cur_tok = tok;
                ++gen_count;
            }
            emit_stream(print_batch);
        }

        const auto gen_t1 = std::chrono::steady_clock::now();
        const double gen_ms = std::chrono::duration<double, std::milli>(gen_t1 - gen_t0).count();
        std::printf("\n");
        if (g_chat_interrupt) {
            std::printf("[interrupted]\n");
        }
        std::fprintf(stderr,
                     "[turn %u] prefill=%zu tok (%.1f ms, %.1f tok/s) | gen=%u tok (%.1f ms, %.2f tok/s) | ctx=%u/%u\n\n",
                     turn_idx, turn_tokens.size(), pf_ms,
                     (pf_ms > 0.0) ? (static_cast<double>(turn_tokens.size()) * 1000.0 / pf_ms) : 0.0,
                     gen_count, gen_ms,
                     (gen_ms > 0.0) ? (static_cast<double>(gen_count) * 1000.0 / gen_ms) : 0.0,
                     scheduler.seq_len(), scheduler.config().max_context_tokens);

        ++turn_idx;
        if (stop_hit && stop_tok_val == 248046u) {
            // Stopped cleanly at <|im_end|> before committing it: next turn begins with <|im_end|>!
            has_pending_tail = false;
            need_im_end      = true;
        } else if (stop_hit && stop_tok_val == kEosTokenId) {
            // Stopped at <|endoftext|> without committing it: append <|im_end|> on next turn cleanly
            has_pending_tail = false;
            need_im_end      = true;
        } else if (gen_count > 0u) {
            // Hit max_new_tokens or Ctrl+C: cur_tok is sampled & printed, not yet committed into KV/GDN
            has_pending_tail = true;
            pending_tail_tok = cur_tok;
            need_im_end      = true;
        } else {
            has_pending_tail = false;
            need_im_end      = true;
        }
    }
    return 0;
}


class ReplInput {
public:
    bool read_line(std::string* out) {
        if (extract_pending(out)) return true;
        if (eof_) return false;
        while (true) {
            if (extract_pending(out)) return true;
            if (eof_) return false;
            pollfd pfd{};
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, -1);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) continue;
            char tmp[65536];
            const ssize_t n = ::read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n > 0) {
                buf_.append(tmp, static_cast<size_t>(n));
                continue;
            }
            if (n == 0) {
                eof_ = true;
                if (!buf_.empty()) {
                    *out = buf_;
                    buf_.clear();
                    return true;
                }
                return false;
            }
            if (errno == EINTR) continue;
            return false;
        }
    }

    // Non-blocking poll used between generation steps. Returns true if a
    // CANCEL line was received. Any other pipelined lines are preserved in
    // order for the command loop after GENERATE finishes.
    bool poll_cancel() {
        // Preserve any lines that were already buffered before the step.
        std::deque<std::string> deferred;
        for (const auto& l : pending_) {
            if (trim(l) == "CANCEL") {
                cancel_buffered_ = true;
            } else {
                deferred.push_back(l);
            }
        }
        pending_.swap(deferred);
        if (cancel_buffered_) {
            cancel_buffered_ = false;
            return true;
        }

        while (true) {
            std::string completed;
            if (extract_from_buf(&completed)) {
                const std::string t = trim(completed);
                if (t == "CANCEL") return true;
                if (!t.empty()) pending_.push_back(t);
                continue;
            }
            if (eof_) break;
            pollfd pfd{};
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 0);
            if (pr <= 0) break;
            if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) break;
            char tmp[65536];
            const ssize_t n = ::read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n > 0) {
                buf_.append(tmp, static_cast<size_t>(n));
                continue;
            }
            if (n == 0) {
                eof_ = true;
                break;
            }
            if (errno == EINTR) continue;
            break;
        }
        return false;
    }

private:
    static std::string trim(const std::string& in) {
        size_t a = 0u, b = in.size();
        while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
        while (b > a && (in[b - 1u] == ' ' || in[b - 1u] == '\t' || in[b - 1u] == '\r' || in[b - 1u] == '\n')) --b;
        return in.substr(a, b - a);
    }

    bool extract_pending(std::string* out) {
        while (!pending_.empty()) {
            *out = pending_.front();
            pending_.pop_front();
            return true;
        }
        std::string line;
        if (extract_from_buf(&line)) {
            *out = line;
            return true;
        }
        return false;
    }

    bool extract_from_buf(std::string* out) {
        const size_t nl = buf_.find('\n');
        if (nl == std::string::npos) return false;
        *out = buf_.substr(0u, nl);
        buf_.erase(0u, nl + 1u);
        if (!out->empty() && out->back() == '\r') out->pop_back();
        return true;
    }

    std::string             buf_;
    std::deque<std::string> pending_;
    bool                    eof_ = false;
    bool                    cancel_buffered_ = false;
};

// Dedicated protocol stdout. In --repl mode we dup the original stdout fd
// before engine initialization and redirect fd 1 to stderr, so any stray
// engine/runtime stdout logs can never corrupt the line protocol.
static FILE* g_proto_out = nullptr;

void init_repl_protocol_stdout() {
    if (g_proto_out != nullptr) return;
    std::fflush(stdout);
    const int fd = ::dup(STDOUT_FILENO);
    if (fd >= 0) {
        g_proto_out = ::fdopen(fd, "w");
        if (g_proto_out != nullptr) {
            std::setvbuf(g_proto_out, nullptr, _IONBF, 0);
        } else {
            ::close(fd);
        }
    }
    if (::dup2(STDERR_FILENO, STDOUT_FILENO) >= 0) {
        std::clearerr(stdout);
        std::setvbuf(stdout, nullptr, _IONBF, 0);
    }
}

void proto_printf(const char* fmt, ...) {
    FILE* out = (g_proto_out != nullptr) ? g_proto_out : stdout;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(out, fmt, ap);
    va_end(ap);
    std::fflush(out);
}

std::string repl_trim(const std::string& in) {
    size_t a = 0u, b = in.size();
    while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
    while (b > a && (in[b - 1u] == ' ' || in[b - 1u] == '\t' || in[b - 1u] == '\r' || in[b - 1u] == '\n')) --b;
    return in.substr(a, b - a);
}

bool parse_bool_str(const std::string& v, bool* out) {
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" || v == "yes") {
        *out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" || v == "no") {
        *out = false;
        return true;
    }
    return false;
}

int run_repl_server(DecodeScheduler& scheduler,
                    MtpOrchestrator& mtp,
                    CliOptions& opts) {
    SamplingParams params{};
    params.temperature = opts.greedy ? 0.0f : opts.temperature;
    params.top_k = opts.top_k_set ? opts.top_k : 64u;
    params.top_p = opts.top_p_set ? opts.top_p : 1.0f;
    params.min_p = 0.0f;
    params.presence_penalty = opts.presence_set ? opts.presence_penalty : 0.0f;
    params.frequency_penalty = 0.0f;
    params.repetition_penalty = 1.0f;
    params.seed = opts.seed;
    params.guard_eot_in_think = true;
    params.in_think = false;
    params.eot_token_id = kEosTokenId;

    SamplerScratch scratch;
    std::vector<float> logits;
    logits.resize(kVocabSize);
    std::vector<uint32_t> generated_ids;
    generated_ids.reserve(4096u);
    generated_ids.clear();
    scratch.clear_generated_tokens();

    bool pending_prefill = false;
    const std::string mode_str = opts.mode_str;
    PromptLookup repl_pld;

    auto print_info = [&]() {
        const bool has_mtp = scheduler.q4k_reader().header().mtp_head_bytes > 0ULL;
        const bool dedicated_sdma = scheduler.vk().has_dedicated_sdma_queue();
        proto_printf("INFO vocab=%u n_vocab=%u max_context_tokens=%u mode=%s mtp_depth=%u "
                     "seq_len=%u committed_len=%u eos=248044 im_start=248045 im_end=248046 "
                     "think_open=248068 think_close=248069 dedicated_sdma=%d has_mtp=%d "
                     "mtp_p_min=%.4g mtp_joint_p_min=%.4g pld=%d\n",
                     kVocabSize, kVocabSize, scheduler.config().max_context_tokens,
                     mode_str.c_str(), mtp.mtp_depth(),
                     scheduler.seq_len(), scheduler.seq_len(),
                     dedicated_sdma ? 1 : 0, has_mtp ? 1 : 0,
                     static_cast<double>(mtp.mtp_p_min()),
                     static_cast<double>(mtp.mtp_joint_p_min()),
                     mtp.pld_enabled() ? 1 : 0);
    };

    auto print_params = [&]() {
        proto_printf("OK SET temperature=%.7g top_k=%u top_p=%.7g min_p=%.7g "
                     "presence_penalty=%.7g frequency_penalty=%.7g repetition_penalty=%.7g "
                     "seed=%llu guard_eot_in_think=%d mtp_depth=%u mtp_p_min=%.4g mtp_joint_p_min=%.4g pld=%d\n",
                     static_cast<double>(params.temperature), params.top_k,
                     static_cast<double>(params.top_p), static_cast<double>(params.min_p),
                     static_cast<double>(params.presence_penalty),
                     static_cast<double>(params.frequency_penalty),
                     static_cast<double>(params.repetition_penalty),
                     static_cast<unsigned long long>(params.seed),
                     params.guard_eot_in_think ? 1 : 0,
                     mtp.mtp_depth(),
                     static_cast<double>(mtp.mtp_p_min()),
                     static_cast<double>(mtp.mtp_joint_p_min()),
                     mtp.pld_enabled() ? 1 : 0);
    };

    auto prompt_in_think = [&]() -> bool {
        bool in_think = false;
        for (uint32_t tok : scheduler.token_history()) {
            if (tok == params.think_open_token_id) in_think = true;
            else if (tok == params.think_close_token_id) in_think = false;
        }
        return in_think;
    };

    auto is_stop_token = [&](uint32_t tok) -> bool {
        return tok == params.eot_token_id || tok == 248046u;
    };

    // Strict stdout protocol: startup INFO line + flushed responses only.
    print_info();

    ReplInput input;
    std::string line;
    bool quit = false;
    while (!quit && input.read_line(&line)) {
        const std::string trimmed = repl_trim(line);
        if (trimmed.empty()) continue;

        std::string cmd;
        std::string rest;
        {
            const size_t sp = trimmed.find_first_of(" \t");
            if (sp == std::string::npos) {
                cmd = trimmed;
            } else {
                cmd = trimmed.substr(0u, sp);
                rest = repl_trim(trimmed.substr(sp + 1u));
            }
        }

        if (cmd == "QUIT" || cmd == "quit") {
            proto_printf("OK QUIT\n");
            quit = true;
            continue;
        }
        if (cmd == "INFO") {
            print_info();
            continue;
        }
        if (cmd == "CANCEL") {
            // Idle/late cancel acknowledgement: consume silently so a CANCEL
            // racing with DONE can never pollute the next command response.
            continue;
        }
        if (cmd == "RESET") {
            std::string err;
            const Q4Status st = scheduler.reset_sequence(&err);
            if (!is_ok(st)) {
                proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                continue;
            }
            mtp.reset_anchor();
            mtp.reset_pld();
            repl_pld.reset();
            pending_prefill = false;
            generated_ids.clear();
            scratch.clear_generated_tokens();
            proto_printf("OK RESET seq_len=%u committed_len=%u\n",
                         scheduler.seq_len(), scheduler.seq_len());
            continue;
        }
        if (cmd == "SET") {
            if (rest.empty()) {
                print_params();
                continue;
            }
            SamplingParams next = params;
            uint32_t next_mtp_depth = mtp.mtp_depth();
            float next_mtp_p_min = mtp.mtp_p_min();
            float next_mtp_joint_p_min = mtp.mtp_joint_p_min();
            bool next_pld = mtp.pld_enabled();
            bool ok = true;
            std::string bad;
            std::istringstream ss(rest);
            std::string kv;
            while (ss >> kv) {
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) {
                    ok = false;
                    bad = "expected key=value token: " + kv;
                    break;
                }
                const std::string key = kv.substr(0u, eq);
                const std::string val = kv.substr(eq + 1u);
                char* endp = nullptr;
                if (key == "temperature" || key == "temp") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
                        ok = false; bad = "invalid temperature"; break;
                    }
                    next.temperature = v;
                } else if (key == "top_k") {
                    const unsigned long v = std::strtoul(val.c_str(), &endp, 10);
                    if (endp == val.c_str() || *endp != '\0' || v > 64ul) {
                        ok = false; bad = "invalid top_k (0..64)"; break;
                    }
                    next.top_k = static_cast<uint32_t>(v);
                } else if (key == "top_p") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                        ok = false; bad = "invalid top_p"; break;
                    }
                    next.top_p = v;
                } else if (key == "min_p") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                        ok = false; bad = "invalid min_p"; break;
                    }
                    next.min_p = v;
                } else if (key == "presence_penalty") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 20.0f) {
                        ok = false; bad = "invalid presence_penalty"; break;
                    }
                    next.presence_penalty = v;
                } else if (key == "frequency_penalty") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 20.0f) {
                        ok = false; bad = "invalid frequency_penalty"; break;
                    }
                    next.frequency_penalty = v;
                } else if (key == "repetition_penalty") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 20.0f) {
                        ok = false; bad = "invalid repetition_penalty"; break;
                    }
                    next.repetition_penalty = v;
                } else if (key == "seed") {
                    errno = 0;
                    const unsigned long long v = std::strtoull(val.c_str(), &endp, 0);
                    if (errno != 0 || endp == val.c_str() || *endp != '\0') {
                        ok = false; bad = "invalid seed"; break;
                    }
                    next.seed = static_cast<uint64_t>(v);
                } else if (key == "guard_eot_in_think") {
                    bool b = false;
                    if (!parse_bool_str(val, &b)) {
                        ok = false; bad = "invalid guard_eot_in_think"; break;
                    }
                    next.guard_eot_in_think = b;
                } else if (key == "mtp_depth") {
                    const unsigned long v = std::strtoul(val.c_str(), &endp, 10);
                    if (endp == val.c_str() || *endp != '\0' || v > 3ul) {
                        ok = false; bad = "invalid mtp_depth (0..3)"; break;
                    }
                    next_mtp_depth = static_cast<uint32_t>(v);
                } else if (key == "mtp_p_min") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                        ok = false; bad = "invalid mtp_p_min (0..1)"; break;
                    }
                    next_mtp_p_min = v;
                } else if (key == "mtp_joint_p_min") {
                    const float v = std::strtof(val.c_str(), &endp);
                    if (endp == val.c_str() || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                        ok = false; bad = "invalid mtp_joint_p_min (0..1)"; break;
                    }
                    next_mtp_joint_p_min = v;
                } else if (key == "pld") {
                    bool b = false;
                    if (!parse_bool_str(val, &b)) {
                        ok = false; bad = "invalid pld (on/off)"; break;
                    }
                    next_pld = b;
                } else {
                    ok = false; bad = "unknown setting: " + key; break;
                }
            }
            if (!ok) {
                proto_printf("ERR INVALID_ARGUMENT %s\n", bad.c_str());
                continue;
            }
            params = next;
            mtp.set_mtp_depth(next_mtp_depth);
            mtp.set_mtp_p_min(next_mtp_p_min);
            mtp.set_mtp_joint_p_min(next_mtp_joint_p_min);
            mtp.set_pld_enabled(next_pld);
            print_params();
            continue;
        }
        if (cmd == "PREFILL") {
            if (rest.empty()) {
                proto_printf("ERR INVALID_ARGUMENT PREFILL expects <count> <token_ids...>\n");
                continue;
            }
            std::string normalized = rest;
            for (char& c : normalized) {
                if (c == ',') c = ' ';
            }
            std::istringstream ss(normalized);
            std::vector<unsigned long long> nums;
            nums.reserve(1024u);
            bool nums_ok = true;
            std::string tokstr;
            while (ss >> tokstr) {
                char* endp = nullptr;
                errno = 0;
                const unsigned long long v = std::strtoull(tokstr.c_str(), &endp, 10);
                if (errno != 0 || endp == tokstr.c_str() || *endp != '\0') {
                    nums_ok = false;
                    break;
                }
                nums.push_back(v);
            }
            if (!nums_ok || nums.empty()) {
                proto_printf("ERR INVALID_ARGUMENT bad PREFILL token list\n");
                continue;
            }
            const unsigned long long count64 = nums[0];
            if (count64 == 0ull || nums.size() != count64 + 1ull || count64 > 10000000ull) {
                proto_printf("ERR INVALID_ARGUMENT PREFILL token count mismatch (declared=%llu actual=%zu)\n",
                             count64, nums.size() > 0u ? (nums.size() - 1u) : 0u);
                continue;
            }
            std::vector<uint32_t> toks;
            toks.reserve(static_cast<size_t>(count64));
            bool ids_ok = true;
            for (size_t i = 1u; i < nums.size(); ++i) {
                if (nums[i] >= kVocabSize) {
                    ids_ok = false;
                    break;
                }
                toks.push_back(static_cast<uint32_t>(nums[i]));
            }
            if (!ids_ok) {
                proto_printf("ERR INVALID_ARGUMENT PREFILL token id out of range (vocab=%u)\n", kVocabSize);
                continue;
            }
            std::string err;
            PrefillStats ps{};
            const auto t0 = std::chrono::steady_clock::now();
            const Q4Status st = scheduler.prefill_tokens(toks.data(),
                                                        static_cast<uint32_t>(toks.size()),
                                                        &ps, &err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!is_ok(st)) {
                proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double tok_s = (ms > 0.0) ? (static_cast<double>(toks.size()) * 1000.0 / ms) : 0.0;
            mtp.reset_anchor();
            pending_prefill = true;
            proto_printf("OK PREFILL tokens=%u seq_len=%u committed_len=%u ms=%.3f tok_s=%.2f\n",
                         static_cast<uint32_t>(toks.size()),
                         scheduler.seq_len(), scheduler.seq_len(), ms, tok_s);
            continue;
        }
        if (cmd == "KVC_SAVE") {
            if (rest.empty()) {
                proto_printf("ERR INVALID_ARGUMENT KVC_SAVE expects path\n");
                continue;
            }
            io::KvcIoStats ks{};
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const Q4Status st = scheduler.save_kvc_v2(rest, &ks, &err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!is_ok(st)) {
                proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            proto_printf("OK KVC_SAVE seq_len=%u committed_len=%u ms=%.3f\n",
                         ks.seq_len, scheduler.seq_len(), ms);
            continue;
        }
        if (cmd == "KVC_LOAD") {
            if (rest.empty()) {
                proto_printf("ERR INVALID_ARGUMENT KVC_LOAD expects path\n");
                continue;
            }
            io::KvcIoStats ks{};
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const Q4Status st = scheduler.load_kvc_v2(rest, &ks, &err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!is_ok(st)) {
                proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            mtp.reset_anchor();
            mtp.reset_pld();
            repl_pld.reset();
            pending_prefill = false;
            generated_ids.clear();
            scratch.clear_generated_tokens();
            proto_printf("OK KVC_LOAD seq_len=%u committed_len=%u ms=%.3f gbps=%.2f\n",
                         ks.seq_len, scheduler.seq_len(), ms,
                         static_cast<double>(ks.throughput_gbps));
            continue;
        }
        if (cmd == "GENERATE") {
            if (!pending_prefill) {
                proto_printf("ERR INVALID_ARGUMENT GENERATE requires a preceding PREFILL\n");
                continue;
            }
            uint32_t max_new = opts.max_new_tokens;
            bool args_ok = true;
            if (!rest.empty()) {
                std::istringstream ss(rest);
                std::string arg;
                while (ss >> arg) {
                    const size_t eq = arg.find('=');
                    std::string val;
                    if (eq == std::string::npos) {
                        val = arg;
                    } else {
                        const std::string key = arg.substr(0u, eq);
                        val = arg.substr(eq + 1u);
                        if (key != "max_new_tokens" && key != "max_tokens" && key != "n_predict") {
                            args_ok = false;
                            break;
                        }
                    }
                    char* endp = nullptr;
                    errno = 0;
                    const unsigned long v = std::strtoul(val.c_str(), &endp, 10);
                    if (errno != 0 || endp == val.c_str() || *endp != '\0' || v > 10000000ul) {
                        args_ok = false;
                        break;
                    }
                    max_new = static_cast<uint32_t>(v);
                }
            }
            if (!args_ok) {
                proto_printf("ERR INVALID_ARGUMENT bad GENERATE arguments\n");
                continue;
            }

            pending_prefill = false;
            generated_ids.clear();
            scratch.clear_generated_tokens();

            std::string err;
            const Q4Status lst = scheduler.read_last_logits(0u, &logits, &err);
            if (!is_ok(lst) || logits.size() != static_cast<size_t>(kVocabSize)) {
                proto_printf("ERR %s %s\n", q4_status_name(lst),
                             err.empty() ? "read_last_logits failed" : err.c_str());
                continue;
            }

            bool in_think = prompt_in_think();
            bool cancel_req = false;
            bool stop_hit = false;
            bool context_full = false;
            bool gen_error = false;
            uint32_t stop_id = 0u;
            uint32_t gen_count = 0u;
            uint32_t cur_tok = 0u;

            const auto gen_t0 = std::chrono::steady_clock::now();

            auto make_sampling_params = [&](uint32_t seq_pos, bool think_flag) {
                SamplingParams p = params;
                p.in_think = think_flag;
                p.seq_pos = seq_pos;
                p.generated_ids = generated_ids.empty() ? nullptr : generated_ids.data();
                p.generated_count = static_cast<uint32_t>(generated_ids.size());
                return p;
            };

            auto sample_full = [&](uint32_t seq_pos, bool think_flag, float* out_prob,
                                   const float* custom_logits = nullptr) -> uint32_t {
                const SamplingParams p = make_sampling_params(seq_pos, think_flag);
                const float* src = (custom_logits != nullptr) ? custom_logits : logits.data();
                return sample_from_logits(src, kVocabSize, p, scratch, out_prob);
            };

            auto note_think = [&](uint32_t tok) {
                if (tok == params.think_open_token_id) in_think = true;
                else if (tok == params.think_close_token_id) in_think = false;
            };

            auto emit_tok = [&](uint32_t tok) {
                proto_printf("TOK %u\n", tok);
                generated_ids.push_back(tok);
                note_think(tok);
                ++gen_count;
                cur_tok = tok;
            };

            // First generated token is sampled from the last PREFILL/step logits.
            uint32_t first_tok = 0u;
            bool first_sampled = false;
            if (max_new > 0u) {
                first_tok = sample_full(scheduler.seq_len(), in_think, nullptr);
                first_sampled = true;
                if (is_stop_token(first_tok)) {
                    stop_hit = true;
                    stop_id = first_tok;
                } else {
                    emit_tok(first_tok);
                }
            }

            const bool neutral_penalties =
                params.presence_penalty == 0.0f &&
                params.frequency_penalty == 0.0f &&
                params.repetition_penalty == 1.0f;
            const bool greedy_requested =
                !(params.temperature > 0.0f) ||
                !std::isfinite(params.temperature) ||
                params.top_k == 1u;
            const bool simple_greedy = greedy_requested && neutral_penalties;
            const bool model_has_mtp =
                scheduler.q4k_reader().header().mtp_head_bytes > 0ULL;
            const bool stochastic_mtp =
                !simple_greedy && !greedy_requested &&
                mtp.mtp_depth() >= 1u && model_has_mtp;

            uint64_t mtp_drafted = 0ULL;
            uint64_t mtp_accepted = 0ULL;
            uint32_t speculative_anchor_slot = 0u;

            // Allocation-free M=1 fallback / ordinary decode step.
            // Returns 0 to continue the loop, 1 to stop (reason/flag already
            // recorded), or -1 on fatal error.
            auto run_m1_step = [&]() -> int {
                DecodeStepOutput step_out{};
                const Q4Status st = scheduler.step_decode(
                    &cur_tok, 1u, &step_out, true, &err, /*copy_logits_to_host=*/true);
                if (!is_ok(st)) {
                    if (st == Q4Status::INVALID_ARGUMENT) {
                        context_full = true;
                        return 1;
                    }
                    proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                    gen_error = true;
                    return -1;
                }
                speculative_anchor_slot = 0u;
                if (input.poll_cancel()) {
                    cancel_req = true;
                    return 1;
                }
                const float* mapped_row0 = scheduler.mapped_last_logits(0u);
                if (mapped_row0 == nullptr) {
                    const Q4Status rl = scheduler.read_last_logits(0u, &logits, &err);
                    if (!is_ok(rl)) {
                        proto_printf("ERR %s %s\n", q4_status_name(rl), err.c_str());
                        gen_error = true;
                        return -1;
                    }
                    mapped_row0 = logits.data();
                }
                const uint32_t next_tok = sample_full(scheduler.seq_len(), in_think, nullptr, mapped_row0);
                if (is_stop_token(next_tok)) {
                    stop_hit = true;
                    stop_id = next_tok;
                    return 1;
                }
                emit_tok(next_tok);
                return 0;
            };

            while (!stop_hit && !cancel_req && gen_count < max_new) {
                if (input.poll_cancel()) {
                    cancel_req = true;
                    break;
                }
                const uint32_t remaining = max_new - gen_count;
                if (simple_greedy) {
                    MtpStepResult res{};
                    const Q4Status st = mtp.step_advanced_greedy(
                        cur_tok, remaining, /*stop_on_turn_end=*/true,
                        params, &in_think, &res, &err);
                    if (!is_ok(st)) {
                        if (st == Q4Status::INVALID_ARGUMENT) {
                            context_full = true;
                            break;
                        }
                        proto_printf("ERR %s %s\n", q4_status_name(st), err.c_str());
                        gen_error = true;
                        break;
                    }
                    if (res.initial_m > 1u) {
                        const uint64_t drafted = static_cast<uint64_t>(res.initial_m - 1u);
                        mtp_drafted += drafted;
                        if (res.accepted_count >= res.initial_m) {
                            mtp_accepted += drafted;
                        } else if (res.accepted_count > 1u) {
                            mtp_accepted += static_cast<uint64_t>(res.accepted_count - 1u);
                        }
                    }
                    bool stop_in_batch = false;
                    for (uint32_t tok : res.emitted_tokens) {
                        if (is_stop_token(tok)) {
                            stop_hit = true;
                            stop_id = tok;
                            stop_in_batch = true;
                            break;
                        }
                        if (gen_count >= max_new) break;
                        emit_tok(tok);
                    }
                    if (stop_in_batch) break;
                } else if (stochastic_mtp && remaining >= 2u) {
                    const uint32_t pos_base = scheduler.seq_len();
                    const uint32_t max_ctx = scheduler.config().max_context_tokens;
                    bool cadence_block = false;
                    if (scheduler.promo_controller().headless_lfu_active()) {
                        const uint32_t rem = scheduler.promo_controller().tokens_until_next_headless_swap();
                        if (rem > 0u && 2u > rem) cadence_block = true;
                    }
                    bool m2_handled = false;

                    if (pos_base + 2u <= max_ctx && !cadence_block) {
                        bool used_pld = false;
                        bool draft_ok = false;
                        uint32_t d0 = 0u;
                        uint32_t d1 = 0u;
                        uint32_t eff_drafts = 1u;
                        float draft_prob0 = 0.0f;
                        float draft_prob1 = 0.0f;

                        // Try zero-VRAM Core-0 Prompt-Lookup Decoding first (0 ms GPU draft!).
                        if (mtp.pld_enabled()) {
                            const auto& hist = scheduler.token_history();
                            repl_pld.sync(hist.data(), hist.size());
                            const PromptLookupResult pld_res =
                                repl_pld.lookup(hist.data(), hist.size(), cur_tok, 1u);
                            if (pld_res.count > 0u) {
                                d0 = pld_res.tokens[0];
                                used_pld = true;
                                draft_ok = true;
                            }
                        }

                        if (!draft_ok) {
                            const uint32_t sl_k = scheduler.draft_shortlist_k();
                            const uint32_t* sl_ids = scheduler.draft_shortlist_ids();
                            const bool use_sl_draft = (sl_k > 0u && sl_ids != nullptr);
                            Q4LmHeadOut draft_lm{};
                            const Q4Status dst = scheduler.run_mtp_draft_step(
                                cur_tok, pos_base, &draft_lm, &err, 0u,
                                speculative_anchor_slot, /*copy_logits_to_host=*/use_sl_draft);
                            if (!is_ok(dst)) {
                                if (dst != Q4Status::INVALID_ARGUMENT) {
                                    proto_printf("ERR %s %s\n", q4_status_name(dst), err.c_str());
                                    gen_error = true;
                                    break;
                                }
                            } else {
                                if (input.poll_cancel()) {
                                    cancel_req = true;
                                    break;
                                }
                                SamplingParams draft_p =
                                    make_sampling_params(pos_base + 1u, in_think);
                                draft_p.stream_id = 0u;
                                const float* sl_logits = use_sl_draft ? scheduler.mapped_last_logits(0u) : nullptr;
                                if (use_sl_draft && sl_logits != nullptr) {
                                    d0 = sample_and_build_processed_distribution(
                                        sl_logits, sl_ids, sl_k, kVocabSize,
                                        draft_p, scratch, scratch.spec_q.data(), &draft_prob0, 1.f, 0.f, scratch.proposals[0]);
                                } else {
                                    std::fill(scratch.spec_draft_logits.begin(),
                                              scratch.spec_draft_logits.end(),
                                              -std::numeric_limits<float>::infinity());
                                    for (uint32_t i = 0u; i < kRebarTopKLogits; ++i) {
                                        const uint32_t id = draft_lm.top64_ids[i];
                                        if (id < kVocabSize) {
                                            scratch.spec_draft_logits[id] = draft_lm.top64_logits[i];
                                        }
                                    }
                                    d0 = sample_and_build_processed_distribution(scratch.spec_draft_logits.data(), nullptr, kVocabSize, kVocabSize, draft_p, scratch, scratch.spec_q.data(), &draft_prob0, 1.f, 0.f, scratch.proposals[0]);
                                }
                                draft_ok = true;

                                // Slice 5: Two-Stage Adaptive M=2 <-> M=3 for stochastic --mtp-depth 2
                                bool lfu_allows_m3 = true;
                                if (scheduler.promo_controller().headless_lfu_active()) {
                                    const uint32_t rem = scheduler.promo_controller().tokens_until_next_headless_swap();
                                    if (rem > 0u && 3u > rem) lfu_allows_m3 = false;
                                }
                                if (mtp.mtp_depth() >= 2u && remaining >= 3u &&
                                    pos_base + 3u <= max_ctx && lfu_allows_m3) {
                                    const float p_min = mtp.mtp_p_min();
                                    if (p_min > 0.0f && draft_prob0 < p_min) {
                                        mtp.record_mtp_d1_skipped();
                                    } else {
                                        Q4LmHeadOut draft_lm1{};
                                        const Q4Status dst1 = scheduler.run_mtp_draft_step(
                                            d0, pos_base + 1u, &draft_lm1, &err, 1u,
                                            speculative_anchor_slot, /*copy_logits_to_host=*/use_sl_draft);
                                        if (is_ok(dst1)) {
                                            bool in_think_d0 = in_think;
                                            if (sampler_token_opens_think(d0, params)) in_think_d0 = true;
                                            else if (sampler_token_closes_think(d0, params)) in_think_d0 = false;
                                            SamplingParams draft1_p =
                                                make_sampling_params(pos_base + 2u, in_think_d0);
                                            draft1_p.stream_id = 0u;
                                            draft1_p.extra_generated_ids[0] = d0;
                                            draft1_p.extra_generated_count  = 1u;
                                            const float* sl_logits1 = use_sl_draft ? scheduler.mapped_last_logits(0u) : nullptr;
                                            if (use_sl_draft && sl_logits1 != nullptr) {
                                                d1 = sample_and_build_processed_distribution(
                                                    sl_logits1, sl_ids, sl_k, kVocabSize,
                                                    draft1_p, scratch, scratch.spec_q1.data(), &draft_prob1, draft_prob0, mtp.mtp_joint_p_min(), scratch.proposals[1]);
                                            } else {
                                                std::fill(scratch.spec_draft_logits.begin(),
                                                          scratch.spec_draft_logits.end(),
                                                          -std::numeric_limits<float>::infinity());
                                                for (uint32_t i = 0u; i < kRebarTopKLogits; ++i) {
                                                    const uint32_t id = draft_lm1.top64_ids[i];
                                                    if (id < kVocabSize) {
                                                        scratch.spec_draft_logits[id] = draft_lm1.top64_logits[i];
                                                    }
                                                }
                                                d1 = sample_and_build_processed_distribution(scratch.spec_draft_logits.data(), nullptr, kVocabSize, kVocabSize, draft1_p, scratch, scratch.spec_q1.data(), &draft_prob1, draft_prob0, mtp.mtp_joint_p_min(), scratch.proposals[1]);
                                            }
                                            if (d1 == UINT32_MAX) {
                                                mtp.record_mtp_d1_dropped();
                                            } else {
                                                eff_drafts = 2u;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (draft_ok && eff_drafts == 2u) {
                            const uint32_t verify_tokens[3] = {cur_tok, d0, d1};
                            DecodeStepOutput verify_out{};
                            const Q4Status vst = scheduler.step_decode(
                                verify_tokens, 3u, &verify_out, false, &err,
                                /*copy_logits_to_host=*/true);
                            if (!is_ok(vst)) {
                                if (vst != Q4Status::INVALID_ARGUMENT) {
                                    proto_printf("ERR %s %s\n", q4_status_name(vst), err.c_str());
                                    gen_error = true;
                                    break;
                                }
                            } else {
                                mtp_drafted += 2u;
                                m2_handled = true;
                                if (input.poll_cancel()) {
                                    cancel_req = true;
                                    const Q4Status rst = scheduler.run_gdn_rollback(1u, pos_base, &err);
                                    if (!is_ok(rst)) {
                                        proto_printf("ERR %s %s\n", q4_status_name(rst), err.c_str());
                                        gen_error = true;
                                    } else {
                                        scheduler.commit_tokens(verify_tokens, 1u);
                                        speculative_anchor_slot = 0u;
                                        mtp.record_speculative_step(2u, 0u, 0u, false, true, false);
                                    }
                                    break;
                                }

                                const float* row0 = scheduler.mapped_last_logits(0u);
                                const float* row1 = scheduler.mapped_last_logits(1u);
                                const float* row2 = scheduler.mapped_last_logits(2u);
                                std::vector<float> fb1, fb2;
                                if (row0 == nullptr) {
                                    if (!is_ok(scheduler.read_last_logits(0u, &logits, &err))) {
                                        proto_printf("ERR INTERNAL %s\n", err.c_str());
                                        gen_error = true; break;
                                    }
                                    row0 = logits.data();
                                }
                                if (row1 == nullptr) {
                                    if (!is_ok(scheduler.read_last_logits(1u, &fb1, &err))) {
                                        proto_printf("ERR INTERNAL %s\n", err.c_str());
                                        gen_error = true; break;
                                    }
                                    row1 = fb1.data();
                                }
                                if (row2 == nullptr) {
                                    if (!is_ok(scheduler.read_last_logits(2u, &fb2, &err))) {
                                        proto_printf("ERR INTERNAL %s\n", err.c_str());
                                        gen_error = true; break;
                                    }
                                    row2 = fb2.data();
                                }

                                SamplingParams verify_p = make_sampling_params(pos_base + 1u, in_think);
                                verify_p.stream_id = 1u;
                                const SpeculativeVerify2Result sv = used_pld
                    ? speculative_verify_2draft_dirac(row0, row1, row2, kVocabSize, d0, d1, verify_p, scratch)
                    : speculative_verify_2draft(
                                    row0, row1, row2, kVocabSize,
                                    scratch.spec_q.data(), scratch.spec_q1.data(),
                                    d0, d1, verify_p, scratch);

                                // Check stop tokens in emitted order and commit exact accepted prefix
                                uint32_t emit_list[3]{};
                                uint32_t emit_n = 0u;
                                uint32_t commit_n = sv.accepted_count;
                                for (uint32_t k = 0u; k < sv.accepted_count; ++k) {
                                    const uint32_t tk = sv.tokens[k];
                                    if (is_stop_token(tk)) {
                                        stop_hit = true;
                                        stop_id = tk;
                                        commit_n = k + 1u;
                                        break;
                                    }
                                    if (gen_count + emit_n < max_new) {
                                        emit_list[emit_n++] = tk;
                                    } else {
                                        commit_n = k + 1u;
                                        break;
                                    }
                                }
                                if (commit_n == 0u) commit_n = 1u;
                                const bool full_acc = (commit_n == 3u && sv.accepted_count == 3u);
                                if (full_acc) {
                                    scheduler.flip_state_buf_idx();
                                } else {
                                    const Q4Status rst = scheduler.run_gdn_rollback(commit_n, pos_base, &err);
                                    if (!is_ok(rst)) {
                                        proto_printf("ERR %s %s\n", q4_status_name(rst), err.c_str());
                                        gen_error = true;
                                        break;
                                    }
                                }
                                scheduler.commit_tokens(verify_tokens, commit_n);
                                speculative_anchor_slot = commit_n - 1u;
                                for (uint32_t k = 0u; k < emit_n; ++k) {
                                    emit_tok(emit_list[k]);
                                }
                                mtp_accepted += sv.accepted_drafts;
                                mtp.record_speculative_step(2u, sv.accepted_drafts, emit_n, full_acc, !full_acc, false);
                                if (stop_hit) break;
                                continue;
                            }
                        } else if (draft_ok) {
                            const uint32_t verify_tokens[2] = {cur_tok, d0};
                            DecodeStepOutput verify_out{};
                            const Q4Status vst = scheduler.step_decode(
                                verify_tokens, 2u, &verify_out, false, &err,
                                /*copy_logits_to_host=*/true);
                            if (!is_ok(vst)) {
                                if (vst != Q4Status::INVALID_ARGUMENT) {
                                    proto_printf("ERR %s %s\n", q4_status_name(vst), err.c_str());
                                    gen_error = true;
                                    break;
                                }
                                // INVALID_ARGUMENT (headroom / context): fall back to M=1 below.
                            } else {
                                ++mtp_drafted;
                                m2_handled = true;
                                if (input.poll_cancel()) {
                                    cancel_req = true;
                                    const Q4Status rst = scheduler.run_gdn_rollback(1u, pos_base, &err);
                                    if (!is_ok(rst)) {
                                        proto_printf("ERR %s %s\n", q4_status_name(rst), err.c_str());
                                        gen_error = true;
                                    } else {
                                        scheduler.commit_tokens(verify_tokens, 1u);
                                        speculative_anchor_slot = 0u;
                                        mtp.record_speculative_step(1u, 0u, 0u, false, true, used_pld);
                                    }
                                    break;
                                }

                                // Zero-fence piggybacked logits from HOST_CACHED MemType[5] staging ring
                                const float* row0_logits = scheduler.mapped_last_logits(0u);
                                if (row0_logits == nullptr) {
                                    const Q4Status rl0 = scheduler.read_last_logits(0u, &logits, &err);
                                    if (!is_ok(rl0)) {
                                        proto_printf("ERR %s %s\n", q4_status_name(rl0), err.c_str());
                                        gen_error = true;
                                        break;
                                    }
                                    row0_logits = logits.data();
                                }
                                SamplingParams verify_p =
                                    make_sampling_params(pos_base + 1u, in_think);
                                verify_p.stream_id = 1u;
                                bool accepted = false;
                                float verify_prob = 0.0f;
                                const uint32_t next_tok = used_pld
                                    ? speculative_verify_1draft_dirac(
                                          row0_logits, kVocabSize, d0,
                                          verify_p, scratch, &accepted, &verify_prob)
                                    : speculative_verify_1draft(
                                          row0_logits, kVocabSize, scratch.spec_q.data(),
                                          d0, verify_p, scratch, &accepted, &verify_prob);
                                (void)verify_prob;

                                if (accepted) {
                                    ++mtp_accepted;
                                    if (is_stop_token(next_tok)) {
                                        // Accepted draft is the turn-stop token: do not emit
                                        // or commit it; commit the pending anchor token only.
                                        const Q4Status rst = scheduler.run_gdn_rollback(1u, pos_base, &err);
                                        if (!is_ok(rst)) {
                                            proto_printf("ERR %s %s\n", q4_status_name(rst), err.c_str());
                                            gen_error = true;
                                            break;
                                        }
                                        scheduler.commit_tokens(verify_tokens, 1u);
                                        speculative_anchor_slot = 0u;
                                        stop_hit = true;
                                        stop_id = next_tok;
                                        mtp.record_speculative_step(1u, 1u, 0u, false, true, used_pld);
                                        break;
                                    }

                                    // Both verify inputs accepted: 0-ULP ping-pong commit.
                                    scheduler.flip_state_buf_idx();
                                    scheduler.commit_tokens(verify_tokens, 2u);
                                    speculative_anchor_slot = 1u;
                                    emit_tok(d0);
                                    uint32_t emitted_now = 1u;

                                    // Bonus token from the target model row 1 (zero-fence piggybacked logits).
                                    if (gen_count < max_new) {
                                        const float* row1_logits = scheduler.mapped_last_logits(1u);
                                        if (row1_logits == nullptr) {
                                            const Q4Status rl1 = scheduler.read_last_logits(1u, &logits, &err);
                                            if (!is_ok(rl1)) {
                                                proto_printf("ERR %s %s\n", q4_status_name(rl1), err.c_str());
                                                gen_error = true;
                                                break;
                                            }
                                            row1_logits = logits.data();
                                        }
                                        const uint32_t bonus = sample_full(pos_base + 2u, in_think, nullptr, row1_logits);
                                        if (is_stop_token(bonus)) {
                                            stop_hit = true;
                                            stop_id = bonus;
                                        } else {
                                            emit_tok(bonus);
                                            ++emitted_now;
                                        }
                                    }
                                    mtp.record_speculative_step(1u, 1u, emitted_now, true, false, used_pld);
                                    if (stop_hit) break;
                                    m2_handled = true;
                                    continue;
                                }

                                // Draft rejected: roll back the speculative 2-token state and
                                // commit only the pending anchor token.
                                const Q4Status rst = scheduler.run_gdn_rollback(1u, pos_base, &err);
                                if (!is_ok(rst)) {
                                    proto_printf("ERR %s %s\n", q4_status_name(rst), err.c_str());
                                    gen_error = true;
                                    break;
                                }
                                scheduler.commit_tokens(verify_tokens, 1u);
                                speculative_anchor_slot = 0u;
                                const bool stop_next = is_stop_token(next_tok);
                                mtp.record_speculative_step(1u, 0u, stop_next ? 0u : 1u, false, true, used_pld);
                                if (stop_next) {
                                    stop_hit = true;
                                    stop_id = next_tok;
                                    break;
                                }
                                emit_tok(next_tok);
                                continue;
                            }
                        }
                    }

                    if (!m2_handled) {
                        if (run_m1_step() != 0) break;
                    }
                    continue;
                } else {
                    if (run_m1_step() != 0) break;
                }
            }
            (void)first_sampled;
            if (gen_error) {
                continue;
            }

            const auto gen_t1 = std::chrono::steady_clock::now();
            const double gen_ms = std::chrono::duration<double, std::milli>(gen_t1 - gen_t0).count();
            const char* reason = "length";
            if (stop_hit) reason = "stop";
            else if (cancel_req) reason = "cancel";
            proto_printf("DONE reason=%s generated=%u stop_id=%u committed_len=%u seq_len=%u ms=%.3f ms_per_tok=%.3f context_full=%d mtp_accept=%llu/%llu\n",
                         reason, gen_count, stop_id,
                         scheduler.seq_len(), scheduler.seq_len(),
                         gen_ms,
                         (gen_count > 0u) ? (gen_ms / static_cast<double>(gen_count)) : 0.0,
                         context_full ? 1 : 0,
                         static_cast<unsigned long long>(mtp_accepted),
                         static_cast<unsigned long long>(mtp_drafted));
            continue;
        }

        proto_printf("ERR UNKNOWN_COMMAND %s\n", cmd.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }
    if (opts.repl_mode) init_repl_protocol_stdout();

    if (opts.chat_mode || opts.repl_mode) {
        if (!opts.model_set) {
            const std::string dense8 = "/home/marcos/Downloads/qwen4_store/qwen4_35b_a3b_dense8_4o6.q4k";
            if (file_readable(dense8)) opts.q4k_path = dense8;
        }
        if (opts.ert_manifest_path.empty()) {
            const std::string mf = "/home/marcos/Downloads/qwen4_store/ert_manifest_option_c_hq3.json";
            if (file_readable(mf)) opts.ert_manifest_path = mf;
        }
        if (!opts.cpu_int8_set) {
            opts.cpu_moe_int8_act = true;
        }
        if (!opts.max_new_set) {
            opts.max_new_tokens = 4096u;
        }
        if (!opts.seed_set) {
            opts.seed = static_cast<uint64_t>(
                std::chrono::high_resolution_clock::now().time_since_epoch().count());
        }
        if (opts.chat_mode) {
            apply_chat_model_card_sampling(opts, opts.chat_thinking);
        }
    }

    DecodeSchedulerInitParams init_p{};
    init_p.q4k_path              = opts.q4k_path;
    init_p.engram_path           = opts.engram_path;
    init_p.shader_dir            = opts.shader_dir;
    init_p.allow_cow_dev         = opts.allow_cow_dev;
    init_p.load_engram           = opts.load_engram;
    init_p.force_uniform_4p5_cpu    = opts.uniform_4p5;
    init_p.cpu_moe_int8_act         = opts.cpu_moe_int8_act;
    init_p.elastic_vram             = opts.elastic_vram;
    init_p.enable_prefill_warmup    = opts.enable_prefill_warmup;
    init_p.draft_shortlist_k        = opts.draft_shortlist_k;
    init_p.gdn_o_fp16               = opts.gdn_o_fp16;
    init_p.config.elastic_vram      = opts.elastic_vram;
    init_p.config.draft_shortlist_k = opts.draft_shortlist_k;

    if (opts.mode_str == "headless-264k") {
        init_p.config.profile            = Q4RuntimeProfile::HEADLESS_264K;
        init_p.config.max_context_tokens = kQsaMaxSeqLen;
        if (!opts.ram_4p5_budget_set) opts.ram_4p5_budget = 3500u;
    } else if (opts.mode_str == "wayland-32k") {
        init_p.config.profile            = Q4RuntimeProfile::WAYLAND_32K;
        init_p.config.max_context_tokens = 32768u;
        init_p.config.moe_watchdog_us    = (opts.chat_mode || opts.repl_mode) ? 500000ULL : 100000ULL;
        init_p.config.engram_watchdog_us = (opts.chat_mode || opts.repl_mode) ? 100000ULL : 20000ULL;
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
    if (opts.diag_first) opts.enable_headless_lfu_promo = false;
    init_p.config.enable_headless_lfu_promo          = opts.enable_headless_lfu_promo;
    init_p.config.lfu_promo_cadence                  = opts.lfu_promo_cadence;
    init_p.config.lfu_max_swaps                      = opts.lfu_max_swaps;
    init_p.config.lfu_age_period                     = opts.lfu_age_period;
    init_p.config.allow_nvme_promo_headless          = opts.allow_nvme_promo_headless;

    init_p.ert_manifest_path                  = opts.ert_manifest_path;
    init_p.stall_weighted_lfu = opts.stall_weighted_lfu;
    init_p.ram_4p5_budget                     = opts.ram_4p5_budget;
    init_p.unpin_cold_exit_boundary_to_ram4p5 = opts.unpin_cold_exit_boundary_to_ram4p5;
    init_p.enable_headless_lfu_promo          = opts.enable_headless_lfu_promo;
    init_p.lfu_promo_cadence                  = opts.lfu_promo_cadence;
    init_p.lfu_max_swaps                      = opts.lfu_max_swaps;
    init_p.lfu_age_period                     = opts.lfu_age_period;
    init_p.allow_nvme_promo_headless          = opts.allow_nvme_promo_headless;

    std::vector<uint32_t> prompt_tokens;
    if (!opts.chat_mode && !opts.repl_mode && !opts.tokens_in_path.empty()) {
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
    } else if (!opts.chat_mode && !opts.repl_mode && !opts.tokens_csv.empty()) {
        if (!parse_csv_tokens(opts.tokens_csv, &prompt_tokens)) {
            std::fprintf(stderr, "Failed to parse --tokens CSV\n");
            return 1;
        }
    } else if (!opts.chat_mode && !opts.repl_mode && !opts.prompt_text.empty()) {
        if (!tokenize_prompt_tiktoken(opts.prompt_text, opts.tokenizer_dir, &prompt_tokens)) {
            std::fprintf(stderr, "Failed to tokenize --prompt via FastQwen4Tok / tiktoken\n");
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
    std::fprintf(stderr, "[queue] sdma=%s\n", scheduler.vk().has_dedicated_sdma_queue() ? "dedicated" : "fallback");
    if (!opts.ert_state_path.empty()) {
        uint32_t warmed = 0u;
        st = scheduler.load_ert_state(opts.ert_state_path, &warmed, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "load_ert_state warning (%s): %s\n", q4_status_name(st), err.c_str());
        }
    }

    if (!opts.replay_failure.empty()) {
        if (opts.ram_4p5_budget_set && !opts.ert_manifest_path.empty() && opts.elastic_vram &&
            scheduler.telemetry().ram_4p5_active_slots != opts.ram_4p5_budget) {
            std::fprintf(stderr, "Replay stopped before prefill: requested %u RAM slots, effective %u\n",
                         opts.ram_4p5_budget, scheduler.telemetry().ram_4p5_active_slots);
            return 1;
        }
        // Row j predicts output[j]. The sampled token itself is never fed
        // before measuring its target distribution.
        std::ifstream f(opts.replay_failure, std::ios::binary | std::ios::ate);
        const auto bytes = f.tellg();
        if (!f || opts.tokens_in_path.empty() || opts.dump_logits_path.empty() ||
            opts.replay_m || opts.profile_seq_len || opts.diag_first || opts.chat_mode || opts.repl_mode ||
            bytes < 64 || bytes % 4 != 0 ||
            prompt_tokens.size() + size_t(bytes / 4) > scheduler.config().max_context_tokens) {
            std::fprintf(stderr, "Invalid failure replay inputs or incompatible options\n");
            return 1;
        }
        std::vector<uint32_t> output(size_t(bytes / 4));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(output.data()), bytes);
        auto invalid = [](uint32_t v) { return v >= kVocabSize; };
        if (!f || std::any_of(output.begin(), output.end(), invalid) ||
            std::any_of(prompt_tokens.begin(), prompt_tokens.end(), invalid)) return 1;
        const bool report_progress = std::getenv("Q4_REPLAY_PROGRESS") != nullptr;
        const auto prefill_range = [&](uint32_t begin, uint32_t end) {
            PrefillStats stats{};
            if (is_ok(scheduler.prefill_tokens(prompt_tokens.data() + begin, end - begin, &stats, &err)))
                return true;
            std::fprintf(stderr, "Failure prefill: %s\n", err.c_str());
            return false;
        };
        const auto prompt_end = static_cast<uint32_t>(prompt_tokens.size());
        if (opts.replay_cached) {
            // LiveEngineBackend feeds suffixes of 32 or fewer via batched decode.
            if (opts.replay_cached >= prompt_end || prompt_end - opts.replay_cached <= 32u) {
                std::fprintf(stderr, "Split replay requires a suffix longer than 32 tokens\n");
                return 1;
            }
            std::fprintf(stderr, "[progress] Split cold=%u cached=%u suffix=%u\n",
                         opts.replay_cold, opts.replay_cached, prompt_end - opts.replay_cached);
            if (!prefill_range(0, opts.replay_cold)) return 1;
            auto next = std::chrono::steady_clock::now();
            for (uint32_t i = opts.replay_cold; i < opts.replay_cached; ++i) {
                if (report_progress && std::chrono::steady_clock::now() >= next) {
                    std::fprintf(stderr, "[progress] Prior M1 turn %u/%u tokens\n",
                                 i - opts.replay_cold, opts.replay_cached - opts.replay_cold);
                    next = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                }
                DecodeStepOutput prior{};
                if (!is_ok(scheduler.step_decode(&prompt_tokens[i], 1, &prior, true, &err, true))) {
                    std::fprintf(stderr, "Prior M1 failed at %u: %s\n", i, err.c_str());
                    return 1;
                }
            }
        }
        if (!prefill_range(opts.replay_cached, prompt_end)) return 1;
        std::ofstream dump(opts.dump_logits_path, std::ios::binary);
        if (!dump) return 1;
        std::vector<float> first;
        const auto replay_start = std::chrono::steady_clock::now();
        auto next_report = replay_start;
        for (size_t i = 0; i < output.size(); ++i) {
            if (report_progress && std::chrono::steady_clock::now() >= next_report) {
                const auto now = std::chrono::steady_clock::now();
                const double seconds = std::chrono::duration<double>(now - replay_start).count();
                std::fprintf(stderr, "[progress] Replay %zu/%zu tokens (%.1f%%), %.1fs elapsed\n",
                             i, output.size(), 100.0 * i / output.size(), seconds);
                next_report = now + std::chrono::seconds(5);
            }
            DecodeStepOutput step{};
            if (i && !is_ok(scheduler.step_decode(&output[i-1], 1, &step, true, &err, true, false, false))) {
                std::fprintf(stderr, "Failure replay at %zu: %s\n", i, err.c_str());
                return 1;
            }
            if (i < output.size()-16) continue;
            if (!i && !is_ok(scheduler.read_last_logits(0, &first, &err))) return 1;
            const auto* row = i ? scheduler.mapped_last_logits(0) : first.data();
            if (!row || !std::all_of(row, row+kVocabSize, [](float x) { return std::isfinite(x); })) return 1;
            dump.write(reinterpret_cast<const char*>(row), kVocabSize*sizeof(float));
        }
        dump.close();
        scheduler.report_residency();
        std::fprintf(stderr, "[failure_replay] start=%zu rows=16\n", prompt_tokens.size()+output.size()-16);
        return dump && !scheduler.telemetry().promo_nvme_count ? 0 : 1;
    }
    if (opts.replay_m) {
        const auto count = prompt_tokens.size();
        if (!count || count + opts.profile_seq_len > scheduler.config().max_context_tokens ||
            std::any_of(prompt_tokens.begin(), prompt_tokens.end(), [](auto id){return id >= kVocabSize;})) return 1;
        const bool dump = !opts.dump_logits_path.empty();
        std::ofstream replay_file;
        if (dump) {
            replay_file.open(opts.dump_logits_path, std::ios::binary);
            if (!replay_file) return 1;
        }
        // Synthetic position uses the same empty KV convention as --profile-kernels.
        if (!is_ok(scheduler.ensure_kv_capacity(opts.profile_seq_len, &err))) return 1;
        scheduler.set_seq_len(opts.profile_seq_len);
        DecodeScheduler::LayerCosts costs{};
        scheduler.layer_costs = &costs;
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < count; i += opts.replay_m) {
            DecodeStepOutput step{};
            const auto m = std::min<size_t>(count-i, opts.replay_m);
            if (!is_ok(scheduler.step_decode(&prompt_tokens[i], m, &step, true, &err, dump, false, dump))) {
                std::fprintf(stderr, "Replay failed at %zu %s\n", i, err.c_str());
                return 1;
            }
            if (dump) {
                std::vector<uint32_t> ids(kVocabSize);
                for (uint32_t j = 0; j < kVocabSize; ++j) ids[j] = j;
                for (unsigned row = 0; row < m; ++row) {
                    const float* logits = scheduler.mapped_last_logits(row);
                    if (!logits || !std::all_of(logits, logits+kVocabSize, [](float x) { return std::isfinite(x); }))
                        return 1;
                    std::partial_sort(ids.begin(), ids.begin()+64, ids.end(), [&](auto a, auto b) {
                        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
                    });
                    for (unsigned k = 0; k < 64; ++k) {
                        if (ids[k] != step.lm_out[row].top64_ids[k] ||
                            std::memcmp(logits+ids[k], &step.lm_out[row].top64_logits[k], sizeof(float))) {
                            std::fprintf(stderr, "Top-64 mismatch at token %zu rank %u\n", i+row, k);
                            return 1;
                        }
                    }
                    replay_file.write(reinterpret_cast<const char*>(logits), kVocabSize*sizeof(float));
                }
            }
        }
        if (dump) {
            replay_file.close();
            if (!replay_file) return 1;
        }
        scheduler.layer_costs = nullptr;
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        const auto& t = scheduler.telemetry();
        const auto counters = scheduler.turn_counters();
        size_t groups = 0, compact = 0;
        for (const auto& layer : costs) {
            groups += layer.unique;
            compact += layer.assignments - layer.native_assignments;
        }
        scheduler.report_residency();
        std::fprintf(stderr, "[replay] pos=%u m=%u tokens=%zu tok_s=%.2f gpu_ms=%.3f wait_ms_per_token=%.4f "
            "cpu_groups=%zu native_fraction=%.6f promo_ms=%.3f ram4p5_promos=%llu\n", opts.profile_seq_len,
            opts.replay_m, count, 1000.*count/ms, counters.gpu, counters.wait/count, groups,
            1.-double(compact)/(count*40*kTopK), t.promo_ms, (unsigned long long)t.promo_ram_dma_count);
        return t.total_disk_misses || t.hq2_promo_violations || t.promo_nvme_count ? 1 : 0;
    }
    if (!opts.diag_first && !opts.dump_logits_path.empty()) {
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

    if (opts.profile_kernels) {
        static const std::vector<uint32_t> kDefaultProfilePrompt = {
            623u, 6278u, 32335u, 380u, 12370u, 8404u, 12u, 83167u,
            3992u, 3983u, 11u, 4779u, 32288u, 4598u, 1056u, 33633u
        };
        const std::vector<uint32_t>& ptoks =
            (prompt_tokens.size() > 1u) ? prompt_tokens : kDefaultProfilePrompt;

        if (opts.kvc_load_path.empty()) {
            st = scheduler.reset_sequence(&err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "ERROR: reset_sequence failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
        }
        DecodeStepOutput pout{};
        for (uint32_t tok : ptoks) {
            st = scheduler.step_decode(&tok, 1u, &pout, true, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "ERROR: profile prompt step failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
        }
        uint32_t cur_tok = pout.lm_out[0].argmax_id;
        for (uint32_t w = 0u; w < 4u; ++w) {
            st = scheduler.step_decode(&cur_tok, 1u, &pout, true, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "ERROR: profile warmup step failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
            cur_tok = pout.lm_out[0].argmax_id;
        }

        if (opts.profile_position_set) {
            if (opts.profile_seq_len == 0u && !is_ok(scheduler.reset_sequence(&err))) {
                std::fprintf(stderr, "Profile reset failed %s\n", err.c_str());
                return 1;
            }
            if (opts.profile_seq_len + 4u > scheduler.config().max_context_tokens ||
                !is_ok(scheduler.ensure_kv_capacity(opts.profile_seq_len + 4u, &err))) {
                std::fprintf(stderr, "Invalid profile position or allocation failure %s\n", err.c_str());
                return 1;
            }
            scheduler.set_seq_len(opts.profile_seq_len);
            std::fprintf(stderr, "Synthetic profile position %u\n", scheduler.seq_len());
        }
        const uint32_t prof_toks[4] = {cur_tok, 314u, 9338u, 1280u};
        std::array<KernelProfileResult, 4> res{};
        for (uint32_t m = 1u; m <= 4u; ++m) {
            DecodeScheduler::LayerCosts costs{};
            scheduler.profile_i8_m4 = opts.profile_i8_m4;
            if (opts.profile_cpu_layers) scheduler.layer_costs = &costs;
            constexpr int kSamples = 3;
            std::vector<KernelProfileResult> samples(kSamples);
            for (int s = 0; s < kSamples; ++s) {
                st = scheduler.profile_decode_step(prof_toks, m, &samples[s], false, &err);
                if (!is_ok(st)) {
                    std::fprintf(stderr, "ERROR: profile_decode_step M=%u sample %d failed (%s): %s\n",
                                 m, s, q4_status_name(st), err.c_str());
                    return 1;
                }
            }
            scheduler.layer_costs = nullptr;
            if (opts.profile_cpu_layers) {
                std::printf("M=%u mean of %d: layer unique_exp total_assign fmt45/35 m_eff1/2/3/4 cpu_us overlap_est_us wait_us nonkernel_us\n", m, kSamples);
                for (unsigned j = 2; j < 40; ++j) {
                    const auto& v = costs[j];
                    constexpr double n = kSamples;
                    std::printf("L%02u %.1f %.1f %.1f/%.1f %.1f/%.1f/%.1f/%.1f %.2f %.2f %.2f %.2f\n",
                        j, v.unique/n, v.assignments/n, v.fmt45/n, (v.unique-v.fmt45)/n,
                        v.masks[0]/n, v.masks[1]/n, v.masks[2]/n, v.masks[3]/n, v.service_us/n,
                        std::max(0., v.service_us-v.wait_us)/n, v.wait_us/n, (v.service_us-v.kernels_us)/n);
                }
            }
            KernelProfileResult med{};
            med.active_m         = m;
            med.total_dispatches = samples[0].total_dispatches;
            med.bucket_count     = samples[0].bucket_count;
            std::vector<double> vals(kSamples);
            auto take_med = [&](auto getter) {
                for (int s = 0; s < kSamples; ++s) vals[s] = getter(samples[s]);
                std::sort(vals.begin(), vals.end());
                return vals[kSamples / 2];
            };
            med.cb_gpu_ms   = take_med([](const KernelProfileResult& r) { return r.cb_gpu_ms; });
            med.gpu_spin_ms = take_med([](const KernelProfileResult& r) { return r.gpu_spin_ms; });
            med.pure_gpu_ms = take_med([](const KernelProfileResult& r) { return r.pure_gpu_ms; });
            med.unique_vram_experts = static_cast<uint32_t>(
                take_med([](const KernelProfileResult& r) { return static_cast<double>(r.unique_vram_experts); }));
            for (size_t b = 0u; b < static_cast<size_t>(Q4KernelBucket::COUNT); ++b) {
                med.bucket_ms[b] = take_med([b](const KernelProfileResult& r) { return r.bucket_ms[b]; });
            }
            res[m - 1u] = med;
        }

        const auto& l0 = scheduler.weight_bdas().layers[0];
        const auto& l3 = scheduler.weight_bdas().layers[3];
        const bool hc_wd_q8  = l0.attn_hc_wdown_is_q8;
        const bool hc_wu_q8  = l0.attn_hc_wup_is_q8;
        const bool gdn_in_q8 = l0.gdn_inproj_qkv_is_q8 && l0.gdn_inproj_z_is_q8;
        const bool gdn_o_q8  = l0.gdn_out_proj_is_q8;
        const bool qsa_q_q8  = l3.qsa_q_proj_is_q8 && l3.qsa_k_proj_is_q8 &&
                               l3.qsa_v_proj_is_q8 && l3.qsa_idx_qk_is_q8;
        const bool qsa_o_q8  = l3.qsa_o_proj_is_q8;
        const bool sh_q8     = l0.shared_expert_is_q8;

        const GpuDpmStatus dpm = DecodeScheduler::query_gpu_dpm_status();
        std::printf("\n=== Kernel-Family GPU Timestamp Profile (mode=%s, cpu_int8=%d, dense8_q8=%d, disp=%u) ===\n",
                    opts.mode_str.c_str(), opts.cpu_moe_int8_act ? 1 : 0, sh_q8 ? 1 : 0, res[0].total_dispatches);
        std::printf("  Model: %s\n", opts.q4k_path.c_str());
        std::printf("  GPU  : perf=%s sclk=[%s] mclk=[%s]\n",
                    dpm.perf_level.c_str(), dpm.sclk_active.c_str(), dpm.mclk_active.c_str());

        struct RowDef {
            Q4KernelBucket bucket;
            const char*    name;
            double         bytes_mib;
        };
        const RowDef rows[] = {
            {Q4KernelBucket::PREAMBLE,           "preamble (setup + embed_hc)",                                 0.0},
            {Q4KernelBucket::HC_PRE_MIX,         "hc_pre_mix_rebar_merge (raw)",                                0.0},
            {Q4KernelBucket::HC_POST_MIXER,      "hc_post_mixer_pre_moe",                                       0.0},
            {Q4KernelBucket::HC_WDOWN,           hc_wd_q8  ? "hc_wdown_q8 (81x, 172.1 MiB)"   : "hc_wdown (81x, 91.1 MiB)",       hc_wd_q8  ? 172.125 : 91.125},
            {Q4KernelBucket::HC_WUP_COMBINE,     hc_wu_q8  ? "hc_wup_combine_q8 (81x)"        : "hc_wup_combine_nvfp4 (81x)",     hc_wu_q8  ? 172.125 : 91.125},
            {Q4KernelBucket::GDN_INPROJ,         gdn_in_q8 ? "gdn_inproj_q8 (30x, 772.5 MiB)" : "gdn_inproj_nvfp4 (30x)",         gdn_in_q8 ? 772.500 : 412.500},
            {Q4KernelBucket::GDN_CONV1D,         "gdn_conv1d_silu_l2norm (30x)",                                0.0},
            {Q4KernelBucket::GDN_DECODE,         "gated_deltanet_decode (30x)",                                 0.0},
            {Q4KernelBucket::GDN_OUT_PROJ,       gdn_o_q8  ? "gdn_out_proj_q8 (30x, 255 MiB)" : "gdn_out_proj (30x)",             gdn_o_q8  ? 255.000 : 135.000},
            {Q4KernelBucket::QSA_QKV_IDX,        qsa_q_q8  ? "qsa_qkv_idx_q8 (10x, 204.5MiB)" : "qsa_qkv_idx_nvfp4 (10x)",        qsa_q_q8  ? 204.531 : 108.281},
            {Q4KernelBucket::QSA_ATTN_CHAIN,     "qsa_rope+idx+attn+splitk (10x)",                              0.0},
            {Q4KernelBucket::QSA_O_PROJ,         qsa_o_q8  ? "qsa_o_proj_q8 (10x, 85 MiB)"    : "qsa_o_proj (10x)",               qsa_o_q8  ?  85.000 :  45.000},
            {Q4KernelBucket::ROUTER_GEMV,        "router_fp16_gemv_q4 (40x, 40MiB)",                           40.0},
            {Q4KernelBucket::ROUTER_TOP8,        "router_top8_ert_dispatch (40x)",                              0.0},
            {Q4KernelBucket::MOE_GATE_UP,        "moe_nvfp4_gate_up_swiglu (40x)",                              0.0},
            {Q4KernelBucket::MOE_DOWN_PROJ,      "moe_nvfp4_down_proj (40x)",                                   0.0},
            {Q4KernelBucket::SHARED_Q8_GATE_UP,  "shared_q8_gate_up_swiglu (40x)",                             85.0},
            {Q4KernelBucket::SHARED_Q8_DOWN_PROJ,"shared_q8_down_proj (40x)",                                  42.5},
            {Q4KernelBucket::ENGRAM_L1_POLL, "engram_l1_poll", 0.0},
            {Q4KernelBucket::ENGRAM_L1_KEY_GEMV, "engram_l1_key_gemv", 0.0},
            {Q4KernelBucket::ENGRAM_L1_VAL_GEMV, "engram_l1_val_gemv", 0.0},
            {Q4KernelBucket::ENGRAM_L1_GATE_CONV, "engram_l1_gate_conv", 0.0},
            {Q4KernelBucket::FINAL_HC_COLLAPSE,  "final_hc_collapse_q4 (raw)",                                  0.0},
            {Q4KernelBucket::LM_HEAD_Q8,         "lm_head_q8_gemv_q4 (515.4 MiB)",                            515.39},
            {Q4KernelBucket::LM_HEAD_ARGMAX,     "lm_head_argmax_topk (2x)",                                    0.0},
        };

        std::printf("| %-33s | cnt | M=1 ms | M=2 ms | M=3 ms | M=4 ms | M=1 GB/s | M=2 GB/s | M=3 GB/s | M=4 GB/s |\n", "Kernel Family");
        std::printf("|-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|\n");
        double sum_raw[4] = {0.0, 0.0, 0.0, 0.0};
        for (const auto& rd : rows) {
            const size_t idx = static_cast<size_t>(rd.bucket);
            const uint32_t cnt = res[0].bucket_count[idx];
            if (cnt == 0u && (rd.bucket == Q4KernelBucket::SHARED_Q8_GATE_UP ||
                              rd.bucket == Q4KernelBucket::SHARED_Q8_DOWN_PROJ)) {
                continue;
            }
            const double m1 = res[0].bucket_ms[idx];
            const double m2 = res[1].bucket_ms[idx];
            const double m3 = res[2].bucket_ms[idx];
            const double m4 = res[3].bucket_ms[idx];
            sum_raw[0] += m1;
            sum_raw[1] += m2;
            sum_raw[2] += m3;
            sum_raw[3] += m4;
            if (rd.bucket == Q4KernelBucket::MOE_GATE_UP || rd.bucket == Q4KernelBucket::MOE_DOWN_PROJ) {
                const double per_exp_gb = (rd.bucket == Q4KernelBucket::MOE_GATE_UP)
                                              ? (1179648.0 / 1e9)
                                              : (589824.0 / 1e9);
                const double g1 = (m1 > 0.0) ? ((res[0].unique_vram_experts * per_exp_gb) / (m1 * 1e-3)) : 0.0;
                const double g2 = (m2 > 0.0) ? ((res[1].unique_vram_experts * per_exp_gb) / (m2 * 1e-3)) : 0.0;
                const double g3 = (m3 > 0.0) ? ((res[2].unique_vram_experts * per_exp_gb) / (m3 * 1e-3)) : 0.0;
                const double g4 = (m4 > 0.0) ? ((res[3].unique_vram_experts * per_exp_gb) / (m4 * 1e-3)) : 0.0;
                std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f | %8.1f | %8.1f | %8.1f | %8.1f |\n",
                            rd.name, cnt, m1, m2, m3, m4, g1, g2, g3, g4);
            } else if (rd.bytes_mib > 0.0) {
                const double bytes_gb = rd.bytes_mib * (1024.0 * 1024.0) / 1e9;
                const double g1 = (m1 > 0.0) ? (bytes_gb / (m1 * 1e-3)) : 0.0;
                const double g2 = (m2 > 0.0) ? (bytes_gb / (m2 * 1e-3)) : 0.0;
                const double g3 = (m3 > 0.0) ? (bytes_gb / (m3 * 1e-3)) : 0.0;
                const double g4 = (m4 > 0.0) ? (bytes_gb / (m4 * 1e-3)) : 0.0;
                std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f | %8.1f | %8.1f | %8.1f | %8.1f |\n",
                            rd.name, cnt, m1, m2, m3, m4, g1, g2, g3, g4);
            } else {
                std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                            rd.name, cnt, m1, m2, m3, m4);
            }
        }
        std::printf("[qwen4_prof] unique_vram_experts: M=1 %u | M=2 %u | M=3 %u | M=4 %u\n",
                    res[0].unique_vram_experts, res[1].unique_vram_experts,
                    res[2].unique_vram_experts, res[3].unique_vram_experts);
        const double hc_pre_net[4] = {
            std::max(0.0, res[0].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                          res[0].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[0].gpu_spin_ms),
            std::max(0.0, res[1].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                          res[1].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[1].gpu_spin_ms),
            std::max(0.0, res[2].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                          res[2].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[2].gpu_spin_ms),
            std::max(0.0, res[3].bucket_ms[static_cast<size_t>(Q4KernelBucket::HC_PRE_MIX)] +
                          res[3].bucket_ms[static_cast<size_t>(Q4KernelBucket::FINAL_HC_COLLAPSE)] - res[3].gpu_spin_ms),
        };
        std::printf("|-----------------------------------|-----|--------|--------|--------|--------|----------|----------|----------|----------|\n");
        std::printf("| %-33s |  41 | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                    "hc_pre_mix + final (net of spin)", hc_pre_net[0], hc_pre_net[1], hc_pre_net[2], hc_pre_net[3]);
        std::printf("| %-33s |   - | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                    "gpu_spin_ms (ReBAR wait)", res[0].gpu_spin_ms, res[1].gpu_spin_ms, res[2].gpu_spin_ms, res[3].gpu_spin_ms);
        std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                    "BUCKET SUM (net of spin)", res[0].total_dispatches,
                    std::max(0.0, sum_raw[0] - res[0].gpu_spin_ms),
                    std::max(0.0, sum_raw[1] - res[1].gpu_spin_ms),
                    std::max(0.0, sum_raw[2] - res[2].gpu_spin_ms),
                    std::max(0.0, sum_raw[3] - res[3].gpu_spin_ms));
        std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                    "WHOLE-CB pure_gpu_ms", res[0].total_dispatches,
                    res[0].pure_gpu_ms, res[1].pure_gpu_ms, res[2].pure_gpu_ms, res[3].pure_gpu_ms);
        std::printf("| %-33s | %3u | %6.3f | %6.3f | %6.3f | %6.3f |        - |        - |        - |        - |\n",
                    "WHOLE-CB cb_gpu_ms (pure + spin)", res[0].total_dispatches,
                    res[0].cb_gpu_ms, res[1].cb_gpu_ms, res[2].cb_gpu_ms, res[3].cb_gpu_ms);
        return 0;
    }

    MtpOrchestrator mtp;
    mtp.init(&scheduler, opts.mtp_depth, opts.greedy, opts.temperature, opts.top_k, opts.seed,
             opts.top_p, opts.presence_penalty);
    const float eff_p_min = opts.mtp_p_min_set
                                ? opts.mtp_p_min
                                : ((opts.mtp_depth >= 2u) ? 0.80f : 0.0f);
    const float eff_joint_p_min = opts.mtp_joint_p_min_set
                                      ? opts.mtp_joint_p_min
                                      : ((opts.mtp_depth >= 2u) ? 0.60f : 0.0f);
    const float eff_d2_joint_p_min = opts.mtp_d2_joint_p_min_set
                                         ? opts.mtp_d2_joint_p_min
                                         : ((opts.mtp_depth >= 3u) ? 0.55f : 0.0f);
    mtp.set_mtp_p_min(eff_p_min);
    mtp.set_mtp_joint_p_min(eff_joint_p_min);
    mtp.set_mtp_d2_joint_p_min(eff_d2_joint_p_min);
    mtp.set_pld_enabled(opts.pld_enabled);

    if (opts.repl_mode) {
        const int rc = run_repl_server(scheduler, mtp, opts);
        if (!opts.ert_state_path.empty()) {
            (void)scheduler.save_ert_state(opts.ert_state_path, &err);
        }
        return rc;
    }

    if (opts.chat_mode) {
        const int rc = run_chat_repl(scheduler, mtp, opts, !opts.kvc_load_path.empty());
        if (rc == 0 && !opts.kvc_save_path.empty()) {
            io::KvcIoStats kstats{};
            st = scheduler.save_kvc_v2(opts.kvc_save_path, &kstats, &err);
            if (!is_ok(st)) {
                std::fprintf(stderr, "save_kvc_v2 failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
        }
        return rc;
    }

    std::vector<uint32_t> generated;
    PrefillStats pstats{};
    mtp.auto_depth = opts.auto_depth;
    const bool run_fast_prefill = opts.prefill_fast && (prompt_tokens.size() > 16u);
    if (opts.diag_first) {
        scheduler.diag_first = true;
        auto crc = [](const void* data, size_t bytes) {
            uint32_t sum = ~0u;
            auto* p = static_cast<const unsigned char*>(data);
            while (bytes--) {
                sum ^= *p++;
                for (int b=0; b<8; ++b) sum = (sum >> 1) ^ ((0u-(sum&1u)) & 0x82f63b78u);
            }
            return ~sum;
        };
        if (prompt_tokens.empty()) return 1;
        std::vector<float> reference;
        for (unsigned pass=0; pass<3; ++pass) {
            if (!is_ok(scheduler.reset_sequence(&err))) return 1;
            if (pass < 2) {
                if (!is_ok(scheduler.prefill_tokens(prompt_tokens.data(), prompt_tokens.size(), &pstats, &err))) return 1;
            } else {
                DecodeStepOutput step{};
                for (auto token : prompt_tokens)
                    if (!is_ok(scheduler.step_decode(&token, 1, &step, true, &err))) return 1;
            }
            std::vector<float> logits;
            if (!is_ok(scheduler.read_last_logits(0, &logits, &err))) return 1;
            if (!pass) {
                reference = logits;
                if (!opts.dump_logits_path.empty()) {
                    std::ofstream file(opts.dump_logits_path, std::ios::binary);
                    file.write(reinterpret_cast<const char*>(logits.data()), logits.size()*sizeof(float));
                    file.close();
                    if (!file) return 1;
                }
            }
            float worst = 0;
            unsigned where = 0, changed = 0;
            std::vector<unsigned> ids;
            for (unsigned i=0; i<logits.size(); ++i) {
                if (!std::isfinite(logits[i])) return 1;
                ids.push_back(i);
                changed += std::memcmp(&logits[i], &reference[i], sizeof(float)) != 0;
                const float diff = std::abs(logits[i]-reference[i]);
                if (diff > worst) { worst = diff; where = i; }
            }
            std::partial_sort(ids.begin(), ids.begin()+10, ids.end(), [&](unsigned a,unsigned b) {
                return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
            });
            std::printf("[first_token] pass=%u greedy=%d temp=%g depth=%u prompt_crc=%08x logits_crc=%08x changed=%u max_abs=%g id=%u",
                pass, opts.greedy, opts.temperature, opts.mtp_depth, crc(prompt_tokens.data(),prompt_tokens.size()*4),
                crc(logits.data(),logits.size()*4), changed, worst, where);
            for (unsigned i=0;i<10;++i) std::printf(" %u:%.9g",ids[i],logits[ids[i]]);
            std::puts("");
            if (pass < 2 && pstats.last_lm_out.argmax_id != ids.front()) {
                std::fprintf(stderr,"Mailbox argmax=%u, full logits argmax=%u\n",
                    pstats.last_lm_out.argmax_id, ids.front());
                return 1;
            }
            if (pass == 1 && changed) return 1;
        }
        return 0;
    }
    const bool run_exact_stochastic = (!opts.greedy && opts.temperature > 1e-6f);
    DepthPolicy stochastic_policy;
    if (!run_exact_stochastic) {
        st = mtp.generate(prompt_tokens, opts.max_new_tokens, opts.stop_on_eos, &generated, &err,
                          run_fast_prefill, &pstats);
        if (!is_ok(st)) {
            std::fprintf(stderr, "MtpOrchestrator::generate failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
    } else {
        // Slice 5: Exact full-vocab 0-KLD stochastic decode loop with two-stage M=2 <-> M=3
        // (pre-draw max q0 and joint max q0 * max q1), 48k shortlist drafting, PLD, and
        // zero-fence piggybacked 3-slot mapped_last_logits(0..2) verification.
        st = scheduler.reset_sequence(&err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "reset_sequence failed (%s): %s\n", q4_status_name(st), err.c_str());
            return 1;
        }
        mtp.reset_stats();
        mtp.reset_anchor();
        mtp.reset_pld();

        SamplerScratch scratch(kVocabSize);
        std::vector<float> fb_logits0, fb_logits1, fb_logits2;
        PromptLookup cli_pld;
        SamplingParams base_p{};
        base_p.temperature      = opts.temperature;
        base_p.top_k            = opts.top_k;
        base_p.top_p            = opts.top_p;
        base_p.presence_penalty = opts.presence_penalty;
        base_p.seed             = opts.seed;

        const bool compact = can_use_gpu_topk64(base_p) && !std::getenv("Q4_FORCE_FULL_LOGITS");
        std::fprintf(stderr, "[sampling] gpu_top64=%d\n", int(compact));
        DecodeStepOutput vout{};
        if (compact) {
            base_p.compact_rows = vout.lm_out;
            base_p.compact_count = 4;
        }
        auto make_p = [&](uint32_t sp, uint32_t sid) -> SamplingParams {
            SamplingParams p = base_p;
            p.seq_pos = sp;
            p.stream_id = sid;
            p.generated_ids = generated.empty() ? nullptr : generated.data();
            p.generated_count = static_cast<uint32_t>(generated.size());
            return p;
        };
        auto is_eos = [&](uint32_t t) noexcept -> bool {
            return opts.stop_on_eos && (t == kEosTokenId || t == 248046u);
        };

        // 1. Prefill prompt_tokens[0..N-2], then decode last prompt token for first emitted token
        if (prompt_tokens.size() > 1u) {
            const uint32_t pre_n = static_cast<uint32_t>(prompt_tokens.size() - 1u);
            if (run_fast_prefill) {
                st = scheduler.prefill_tokens(prompt_tokens.data(), pre_n, &pstats, &err);
                if (!is_ok(st)) {
                    std::fprintf(stderr, "prefill_tokens failed (%s): %s\n", q4_status_name(st), err.c_str());
                    return 1;
                }
            } else {
                for (uint32_t i = 0u; i < pre_n; ++i) {
                    DecodeStepOutput pout{};
                    st = scheduler.step_decode(&prompt_tokens[i], 1u, &pout, true, &err, false, true);
                    if (!is_ok(st)) {
                        std::fprintf(stderr, "prompt step_decode failed (%s): %s\n", q4_status_name(st), err.c_str());
                        return 1;
                    }
                }
            }
        }

        const auto gen_t0 = std::chrono::steady_clock::now();
        uint32_t cur_tok = prompt_tokens.back();
        uint32_t anchor_slot = 0u;
        const bool model_has_mtp = scheduler.q4k_reader().header().mtp_head_bytes > 0ULL;
        const uint32_t max_ctx = scheduler.config().max_context_tokens;

        if (opts.max_new_tokens > 0u) {
            const auto v0 = std::chrono::steady_clock::now();
            auto& first_out = vout;
            st = scheduler.step_decode(&cur_tok, 1u, &first_out, true, &err, !compact, false, compact);
            if (!is_ok(st)) {
                std::fprintf(stderr, "first step_decode failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
            const double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count();
            scheduler.record_mtp_round_timing(0.0, v_ms, 0.0, 1u, 1u);
            const float* r0 = compact ? vout.lm_out[0].top64_logits : scheduler.mapped_last_logits(0u);
            if (r0 == nullptr) {
                st = scheduler.read_last_logits(0u, &fb_logits0, &err);
                if (!is_ok(st)) return 1;
                r0 = fb_logits0.data();
            }
            const uint32_t first_tok = sample_from_logits(r0, kVocabSize, make_p(scheduler.seq_len(), 0u), scratch);
            generated.push_back(first_tok);
            cur_tok = first_tok;
            mtp.record_speculative_step(0u, 0u, 1u, true, false, false);
        }

        bool stopped = (!generated.empty() && is_eos(generated.back()));
        auto& policy = stochastic_policy;
        while (!stopped && generated.size() < opts.max_new_tokens) {
            const auto round_start = std::chrono::steady_clock::now();
            if (opts.auto_depth) mtp.set_mtp_depth(3);
            const uint32_t remaining = opts.max_new_tokens - static_cast<uint32_t>(generated.size());
            const uint32_t pos_base = scheduler.seq_len();
            uint32_t lfu_rem = 0u;
            if (scheduler.promo_controller().headless_lfu_active()) {
                lfu_rem = scheduler.promo_controller().tokens_until_next_headless_swap();
            }
            const bool can_m2 = model_has_mtp && mtp.mtp_depth() >= 1u &&
                                remaining >= 2u && (pos_base + 2u <= max_ctx) &&
                                (lfu_rem == 0u || lfu_rem >= 2u);

            if (!can_m2) {
                const auto v0 = std::chrono::steady_clock::now();
                auto& sout = vout;
                st = scheduler.step_decode(&cur_tok, 1u, &sout, true, &err, !compact, false, compact);
                if (!is_ok(st)) {
                    std::fprintf(stderr, "step_decode M=1 failed (%s): %s\n", q4_status_name(st), err.c_str());
                    return 1;
                }
                const double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count();
                scheduler.record_mtp_round_timing(0.0, v_ms, 0.0, 1u, 1u);
                const float* r0 = compact ? vout.lm_out[0].top64_logits : scheduler.mapped_last_logits(0u);
                if (r0 == nullptr) {
                    st = scheduler.read_last_logits(0u, &fb_logits0, &err);
                    if (!is_ok(st)) return 1;
                    r0 = fb_logits0.data();
                }
                const uint32_t nt = sample_from_logits(r0, kVocabSize, make_p(scheduler.seq_len(), 0u), scratch);
                generated.push_back(nt);
                cur_tok = nt;
                anchor_slot = 0u;
                mtp.record_speculative_step(0u, 0u, 1u, true, false, false);
                if (is_eos(nt)) stopped = true;
                continue;
            }

            // Draft stage (PLD -> shortlist MTP d0 -> optional two-stage MTP d1)
            bool used_pld = false;
            uint32_t d0 = 0u;
            uint32_t d1 = 0u;
            uint32_t d2 = 0u;
            uint32_t eff_drafts = 1u;
            float draft_prob0 = 0.0f;
            float draft_prob1 = 0.0f;
            double draft_ms = 0.0;

            const unsigned available = std::min({mtp.mtp_depth(), remaining-1u, max_ctx-pos_base-1u,
                lfu_rem ? lfu_rem-1u : 3u});
            PromptLookupResult pr{};
            if (mtp.pld_enabled()) {
                const auto& hist = scheduler.token_history();
                cli_pld.sync(hist.data(), hist.size());
                pr = cli_pld.lookup(hist.data(), hist.size(), cur_tok, available);
            }
            unsigned match = pr.matched_n >= 4 ? pr.count : std::min(pr.count, 1u);
            if (opts.auto_depth) {
                policy.refresh(scheduler);
                mtp.set_mtp_depth(policy.choose(available, match));
                used_pld = policy.lookup;
            } else used_pld = match != 0;
            if (used_pld) {
                eff_drafts = match;
                d0 = pr.tokens[0];
                if (match >= 2) d1 = pr.tokens[1];
                if (match >= 3) d2 = pr.tokens[2];
            }

            if (!used_pld) {
                const auto d_t0 = std::chrono::steady_clock::now();
                const uint32_t sl_k = scheduler.draft_shortlist_k();
                const uint32_t* sl_ids = scheduler.draft_shortlist_ids();
                const bool use_sl = (sl_k > 0u && sl_ids != nullptr);
                Q4LmHeadOut dlm0{};
                st = scheduler.run_mtp_draft_step(cur_tok, pos_base, &dlm0, &err, 0u, anchor_slot, !compact, compact);
                if (!is_ok(st)) {
                    std::fprintf(stderr, "run_mtp_draft_step(d0) failed (%s): %s\n", q4_status_name(st), err.c_str());
                    return 1;
                }
                SamplingParams dp0 = make_p(pos_base + 1u, 0u);
                const float* sl0 = compact ? dlm0.top64_logits : scheduler.mapped_last_logits(0u);
                if (!sl0) return 1;
                d0 = sample_and_build_processed_distribution(sl0, compact ? dlm0.top64_ids : sl_ids,
                    compact ? 64u : (use_sl ? sl_k : kVocabSize), kVocabSize, dp0, scratch, scratch.spec_q.data(), &draft_prob0, 1.f, 0.f, scratch.proposals[0]);

                const bool can_m3 = mtp.mtp_depth() >= 2u && remaining >= 3u &&
                                    (pos_base + 3u <= max_ctx) && (lfu_rem == 0u || lfu_rem >= 3u);
                if (can_m3) {
                    if (mtp.mtp_p_min() > 0.0f && draft_prob0 < mtp.mtp_p_min()) {
                        mtp.record_mtp_d1_skipped();
                    } else {
                        Q4LmHeadOut dlm1{};
                        st = scheduler.run_mtp_draft_step(d0, pos_base + 1u, &dlm1, &err, 1u, anchor_slot, !compact, compact);
                        if (!is_ok(st)) {
                            std::fprintf(stderr, "run_mtp_draft_step(d1) failed (%s): %s\n", q4_status_name(st), err.c_str());
                            return 1;
                        }
                        SamplingParams dp1 = make_p(pos_base + 2u, 0u);
                        dp1.extra_generated_ids[0] = d0;
                        dp1.extra_generated_count  = 1u;
                        const float* sl1 = compact ? dlm1.top64_logits : scheduler.mapped_last_logits(0u);
                        if (!sl1) return 1;
                        d1 = sample_and_build_processed_distribution(sl1, compact ? dlm1.top64_ids : sl_ids,
                            compact ? 64u : (use_sl ? sl_k : kVocabSize), kVocabSize, dp1, scratch, scratch.spec_q1.data(), &draft_prob1, draft_prob0, mtp.mtp_joint_p_min(), scratch.proposals[1]);
                        if (d1 == UINT32_MAX) {
                            mtp.record_mtp_d1_dropped();
                        } else {
                            eff_drafts = 2u;
                            // Stage 3 (M=4): only fire d=2 when mtp_depth >= 3 and p0*p1 >= 0.72
                            const bool can_m4 = mtp.mtp_depth() >= 3u && remaining >= 4u &&
                                                (pos_base + 4u <= max_ctx) && (lfu_rem == 0u || lfu_rem >= 4u) &&
                                                ((draft_prob0 * draft_prob1) >= 0.72f);
                            if (can_m4) {
                                Q4LmHeadOut dlm2{};
                                st = scheduler.run_mtp_draft_step(d1, pos_base + 2u, &dlm2, &err, 2u, anchor_slot, !compact, compact);
                                if (!is_ok(st)) {
                                    std::fprintf(stderr, "run_mtp_draft_step(d2) failed (%s): %s\n", q4_status_name(st), err.c_str());
                                    return 1;
                                }
                                SamplingParams dp2 = make_p(pos_base + 3u, 0u);
                                dp2.extra_generated_ids[0] = d0;
                                dp2.extra_generated_ids[1] = d1;
                                dp2.extra_generated_count  = 2u;
                                float draft_prob2 = 1.0f;
                                const float* sl2 = compact ? dlm2.top64_logits : scheduler.mapped_last_logits(0u);
                                if (!sl2) return 1;
                                d2 = sample_and_build_processed_distribution(sl2, compact ? dlm2.top64_ids : sl_ids,
                                    compact ? 64u : (use_sl ? sl_k : kVocabSize), kVocabSize, dp2, scratch, scratch.spec_q2.data(), &draft_prob2, draft_prob0*draft_prob1, mtp.mtp_d2_joint_p_min(), scratch.proposals[2]);
                                if (d2 == UINT32_MAX) {
                                    mtp.record_mtp_d2_dropped();
                                } else {
                                    eff_drafts = 3u;
                                }
                            }
                        }
                    }
                }
                draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d_t0).count();
            }

            const uint32_t verify_tokens[4] = {cur_tok, d0, d1, d2};
            const uint32_t eff_m = 1u + eff_drafts;
            const auto v_t0 = std::chrono::steady_clock::now();
            st = scheduler.step_decode(verify_tokens, eff_m, &vout, false, &err, !compact, false, compact);
            if (!is_ok(st)) {
                std::fprintf(stderr, "verify step_decode failed (%s): %s\n", q4_status_name(st), err.c_str());
                return 1;
            }
            const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v_t0).count();

            const float* row0 = compact ? vout.lm_out[0].top64_logits : scheduler.mapped_last_logits(0u);
            if (row0 == nullptr) {
                st = scheduler.read_last_logits(0u, &fb_logits0, &err);
                if (!is_ok(st)) return 1;
                row0 = fb_logits0.data();
            }

            uint32_t emitted_now = 0u;
            uint32_t acc_drafts = 0u;
            uint32_t commit_n = 1u;
            bool full_acc = false;

            if (eff_drafts == 3u) {
                const float* row1 = compact ? vout.lm_out[1].top64_logits : scheduler.mapped_last_logits(1u);
                const float* row2 = compact ? vout.lm_out[2].top64_logits : scheduler.mapped_last_logits(2u);
                const float* row3 = compact ? vout.lm_out[3].top64_logits : scheduler.mapped_last_logits(3u);
                std::vector<float> fb_logits3;
                if (row1 == nullptr) { st = scheduler.read_last_logits(1u, &fb_logits1, &err); if (!is_ok(st)) return 1; row1 = fb_logits1.data(); }
                if (row2 == nullptr) { st = scheduler.read_last_logits(2u, &fb_logits2, &err); if (!is_ok(st)) return 1; row2 = fb_logits2.data(); }
                if (row3 == nullptr) { st = scheduler.read_last_logits(3u, &fb_logits3, &err); if (!is_ok(st)) return 1; row3 = fb_logits3.data(); }
                const SpeculativeVerify3Result sv = used_pld
                    ? speculative_verify_3draft_dirac(row0, row1, row2, row3, kVocabSize, d0, d1, d2, make_p(pos_base + 1u, 1u), scratch)
                    : speculative_verify_3draft(
                    row0, row1, row2, row3, kVocabSize,
                    scratch.spec_q.data(), scratch.spec_q1.data(), scratch.spec_q2.data(),
                    d0, d1, d2, make_p(pos_base + 1u, 1u), scratch);
                acc_drafts = sv.accepted_drafts;
                commit_n = sv.accepted_count;
                for (uint32_t k = 0u; k < sv.accepted_count && generated.size() < opts.max_new_tokens; ++k) {
                    generated.push_back(sv.tokens[k]);
                    cur_tok = sv.tokens[k];
                    ++emitted_now;
                    if (is_eos(sv.tokens[k])) {
                        stopped = true;
                        commit_n = k + 1u;
                        break;
                    }
                }
                full_acc = (commit_n == 4u && sv.accepted_count == 4u);
            } else if (eff_drafts == 2u) {
                const float* row1 = compact ? vout.lm_out[1].top64_logits : scheduler.mapped_last_logits(1u);
                const float* row2 = compact ? vout.lm_out[2].top64_logits : scheduler.mapped_last_logits(2u);
                if (row1 == nullptr) { st = scheduler.read_last_logits(1u, &fb_logits1, &err); if (!is_ok(st)) return 1; row1 = fb_logits1.data(); }
                if (row2 == nullptr) { st = scheduler.read_last_logits(2u, &fb_logits2, &err); if (!is_ok(st)) return 1; row2 = fb_logits2.data(); }
                const SpeculativeVerify2Result sv = used_pld
                    ? speculative_verify_2draft_dirac(row0, row1, row2, kVocabSize, d0, d1, make_p(pos_base + 1u, 1u), scratch)
                    : speculative_verify_2draft(
                    row0, row1, row2, kVocabSize,
                    scratch.spec_q.data(), scratch.spec_q1.data(),
                    d0, d1, make_p(pos_base + 1u, 1u), scratch);
                acc_drafts = sv.accepted_drafts;
                commit_n = sv.accepted_count;
                for (uint32_t k = 0u; k < sv.accepted_count && generated.size() < opts.max_new_tokens; ++k) {
                    generated.push_back(sv.tokens[k]);
                    cur_tok = sv.tokens[k];
                    ++emitted_now;
                    if (is_eos(sv.tokens[k])) {
                        stopped = true;
                        commit_n = k + 1u;
                        break;
                    }
                }
                full_acc = (commit_n == 3u && sv.accepted_count == 3u);
            } else {
                bool acc0 = false;
                const uint32_t t0 = used_pld
                    ? speculative_verify_1draft_dirac(row0, kVocabSize, d0, make_p(pos_base + 1u, 1u), scratch, &acc0, nullptr)
                    : speculative_verify_1draft(row0, kVocabSize, scratch.spec_q.data(), d0, make_p(pos_base + 1u, 1u), scratch, &acc0, nullptr);
                if (acc0) {
                    acc_drafts = 1u;
                    generated.push_back(d0);
                    cur_tok = d0;
                    ++emitted_now;
                    if (is_eos(d0)) {
                        stopped = true;
                        commit_n = 1u;
                        full_acc = false;
                    } else {
                        commit_n = 2u;
                        full_acc = true;
                        if (generated.size() < opts.max_new_tokens) {
                            const float* row1 = compact ? vout.lm_out[1].top64_logits : scheduler.mapped_last_logits(1u);
                            if (row1 == nullptr) { st = scheduler.read_last_logits(1u, &fb_logits1, &err); if (!is_ok(st)) return 1; row1 = fb_logits1.data(); }
                            const uint32_t bonus = sample_from_logits(row1, kVocabSize, make_p(pos_base + 2u, 0u), scratch);
                            generated.push_back(bonus);
                            cur_tok = bonus;
                            ++emitted_now;
                            if (is_eos(bonus)) stopped = true;
                        }
                    }
                } else {
                    generated.push_back(t0);
                    cur_tok = t0;
                    ++emitted_now;
                    commit_n = 1u;
                    full_acc = false;
                    if (is_eos(t0)) stopped = true;
                }
            }

            double rb_ms = 0.0;
            if (full_acc) {
                scheduler.flip_state_buf_idx();
            } else {
                const auto rb0 = std::chrono::steady_clock::now();
                st = scheduler.run_gdn_rollback(commit_n, pos_base, &err);
                if (!is_ok(st)) {
                    std::fprintf(stderr, "run_gdn_rollback failed (%s): %s\n", q4_status_name(st), err.c_str());
                    return 1;
                }
                rb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rb0).count();
            }
            scheduler.record_mtp_round_timing(draft_ms, verify_ms, rb_ms, emitted_now, eff_m);
            scheduler.commit_tokens(verify_tokens, commit_n);
            anchor_slot = (commit_n > 0u) ? (commit_n - 1u) : 0u;
            if (opts.auto_depth) policy.observe(eff_drafts, emitted_now,
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-round_start).count(), used_pld, acc_drafts, draft_ms, verify_ms, rb_ms);
            mtp.record_speculative_step(eff_drafts, acc_drafts, emitted_now, full_acc, !full_acc, used_pld);
        }
        const double gen_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_t0).count();
        mtp.set_gen_wall_ms(gen_wall_ms);
    }
    if (run_fast_prefill) {
        std::fprintf(stderr,
                     "[prefill] tokens=%u ms=%.2f tok/s=%.2f max_submit_ms=%.2f restore_ms=%.2f "
                     "borrowed_slots=%u prefetch_ring_mib=%.1f submits=%u dedicated_sdma=%d engram_wait_ms=%.2f "
                     "(dense=%.1f gdn=%.1f qsa=%.1f moe_gpu=%.1f moe_h2d=%.1f engram=%.1f)\n",
                     pstats.tokens_prefilled, pstats.total_ms, pstats.prefill_tok_s,
                     pstats.max_submit_ms, pstats.restore_ms, pstats.borrowed_vram_slots,
                     pstats.prefetch_ring_mib, pstats.total_submits, pstats.dedicated_sdma ? 1 : 0,
                     pstats.engram_wait_ms,
                     pstats.dense_ms, pstats.gdn_ms, pstats.qsa_ms,
                     pstats.moe_compute_ms, pstats.moe_h2d_ms, pstats.engram_ms);
    }

    std::printf("GENERATED_TOKENS:");
    for (size_t i = 0u; i < generated.size(); ++i) {
        std::printf("%s%u", (i == 0u) ? " " : ",", generated[i]);
    }
    std::printf("\n");
    std::fflush(stdout);

    scheduler.report_residency();
    if (opts.auto_depth) (run_exact_stochastic ? stochastic_policy : mtp.policy).report();
    const auto counters = scheduler.turn_counters();
    std::fprintf(stderr, "[generation] wait_ms_per_token=%.4f l2_l39_hit=%.2f%%\n",
        counters.wait / std::max<size_t>(1, generated.size()),
        100. * counters.hits / std::max<uint64_t>(1, counters.hits + counters.misses));
    const Q4DecodeTelemetry& tel = scheduler.telemetry();
    const MtpStats& ms           = mtp.stats();
    const double committed_tok_s = (ms.gen_wall_ms > 0.0)
                                       ? ms.committed_tok_s(generated.size())
                                       : tel.decode_tok_s;
    const double avg_round_ms    = (ms.verify_steps > 0ULL && ms.gen_wall_ms > 0.0)
                                       ? ms.avg_round_ms()
                                       : tel.avg_round_ms;
    std::fprintf(stderr,
                 "[qwen4_decode] mode=%s mtp_depth=%u p_min=%.2f joint_p_min=%.2f d2_jp_min=%.2f pld=%d dispatches=%u "
                 "committed_tok_s=%.2f (verify_slot_tok_s=%.2f) "
                 "avg_round_ms=%.2f (verify_ms=%.2f draft_ms=%.2f rb_ms=%.2f) "
                 "mtp_mean_accepted=%.2f (m2=%llu m3=%llu m4=%llu d1_skip=%llu d1_drop=%llu d2_drop=%llu) "
                 "pld_hits=%llu pld_acc=%llu pld_saved_ms=%.1f emitted=%zu/%llu "
                 "vram_hits=%llu cpu_misses=%llu disk_misses=%llu\n",
                 opts.mode_str.c_str(),
                 opts.mtp_depth,
                 static_cast<double>(mtp.mtp_p_min()),
                 static_cast<double>(mtp.mtp_joint_p_min()),
                 static_cast<double>(mtp.mtp_d2_joint_p_min()),
                 mtp.pld_enabled() ? 1 : 0,
                 tel.dispatches_per_step,
                 committed_tok_s,
                 tel.raw_verify_tok_s,
                 avg_round_ms,
                 tel.avg_step_ms,
                 tel.mtp_draft_ms,
                 tel.mtp_rollback_ms,
                 ms.mean_accepted_tokens_per_step(),
                 static_cast<unsigned long long>(ms.mtp_m2_rounds),
                 static_cast<unsigned long long>(ms.mtp_m3_rounds),
                 static_cast<unsigned long long>(ms.mtp_m4_rounds),
                 static_cast<unsigned long long>(ms.mtp_d1_skipped),
                 static_cast<unsigned long long>(ms.mtp_d1_dropped),
                 static_cast<unsigned long long>(ms.mtp_d2_dropped),
                 static_cast<unsigned long long>(ms.pld_hits),
                 static_cast<unsigned long long>(ms.pld_accepted),
                 ms.pld_draft_ms_saved,
                 generated.size(),
                 static_cast<unsigned long long>(tel.tokens_verified),
                 static_cast<unsigned long long>(tel.total_vram_hits),
                 static_cast<unsigned long long>(tel.total_cpu_misses),
                 static_cast<unsigned long long>(tel.total_disk_misses));

    if (!opts.ert_state_path.empty()) {
        st = scheduler.save_ert_state(opts.ert_state_path, &err);
        if (!is_ok(st)) {
            std::fprintf(stderr, "save_ert_state warning (%s): %s\n", q4_status_name(st), err.c_str());
        }
    }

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
