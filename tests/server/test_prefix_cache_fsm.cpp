#include "qwen4/engine_backend.h"
#include "qwen4/session_cache.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace qwen4;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

class MockPrefixBackend final : public IEngineBackend {
public:
    MockPrefixBackend() {
        cap_.vocab_size = 128u;
        cap_.kvc_dir    = "/tmp/mock_kvc_dir";
        cap_.model_sha256.fill(0x11u);
        cap_.engram_sha256.fill(0x22u);
        cap_.adapter_sha256.fill(0x00u);
    }

    const EngineCapabilities& capabilities() const noexcept override { return cap_; }
    const EngineRuntimeSettings& runtime_settings() const noexcept override { return rt_; }
    bool apply_runtime_settings(const EngineRuntimeSettings& s, std::string*) override {
        rt_ = s;
        return true;
    }

    uint32_t seq_len() const noexcept override { return static_cast<uint32_t>(tokens_.size()); }
    std::span<const uint32_t> committed_tokens() const noexcept override { return tokens_; }

    bool reset_sequence(std::string*) override {
        ++reset_calls;
        tokens_.clear();
        return true;
    }

    bool prefill_tokens(const uint32_t* toks, uint32_t count,
                        PrefillBackendStats* out, std::string*) override {
        ++prefill_calls;
        last_prefill_count = count;
        tokens_.insert(tokens_.end(), toks, toks + count);
        if (out) {
            out->tokens_prefilled = count;
            out->elapsed_ms = 0.1;
        }
        return true;
    }

    bool read_last_logits(float* out_logits, std::string*) override {
        std::memset(out_logits, 0, cap_.vocab_size * sizeof(float));
        out_logits[0] = 1.0f;
        return true;
    }

    bool step_greedy_mtp(uint32_t, uint32_t, GreedyMtpStepResult*, std::string*) override {
        return true;
    }

    bool step_decode_m1_logits(uint32_t input_token, float* out_logits, std::string*) override {
        tokens_.push_back(input_token);
        std::memset(out_logits, 0, cap_.vocab_size * sizeof(float));
        out_logits[1] = 1.0f;
        return true;
    }

    bool step_stochastic_mtp(uint32_t, const ResolvedSamplingParams&,
                             const SamplerStepContext&, SamplerScratch&,
                             StochasticMtpStepResult*, std::string*) override {
        return true;
    }

    bool save_kvc_v2(const std::string& path, std::string*) override {
        ++save_calls;
        saved_kvc[path] = tokens_;
        return true;
    }

    bool load_kvc_v2(const std::string& path, KvcLoadResult* out, std::string* err) override {
        auto it = saved_kvc.find(path);
        if (it == saved_kvc.end()) {
            if (err) *err = "missing mock kvc";
            return false;
        }
        ++load_calls;
        tokens_ = it->second;
        if (out) out->restored_seq_len = static_cast<uint32_t>(tokens_.size());
        return true;
    }

    EngineCapabilities cap_{};
    EngineRuntimeSettings rt_{};
    std::vector<uint32_t> tokens_;
    std::unordered_map<std::string, std::vector<uint32_t>> saved_kvc;
    int reset_calls = 0;
    int prefill_calls = 0;
    uint32_t last_prefill_count = 0u;
    int save_calls = 0;
    int load_calls = 0;
};

std::vector<uint32_t> make_seq(uint32_t n, uint32_t base = 10u) {
    std::vector<uint32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = base + i;
    return v;
}

} // namespace

int main() {
    // 1. Cartridge name validation
    CHECK(is_valid_kvc_name("session_01.v2-ok"));
    CHECK(!is_valid_kvc_name(""));
    CHECK(!is_valid_kvc_name("."));
    CHECK(!is_valid_kvc_name(".."));
    CHECK(!is_valid_kvc_name("../escape"));
    CHECK(!is_valid_kvc_name("dir/file"));
    CHECK(!is_valid_kvc_name("a..b"));

    MockPrefixBackend backend;
    SessionCacheManager cache(backend);

    // 2. Case C: Cold reset + full prefill
    auto seq_a = make_seq(1500u, 100u);
    PrefixPlan plan{};
    std::string err;
    CHECK(cache.prepare_prefix(seq_a, &plan, nullptr, &err));
    CHECK(plan.action == PrefixAction::COLD_RESET_PREFILL);
    CHECK(plan.cached_tokens == 0u);
    CHECK(plan.prefill_tokens == 1500u);
    CHECK(cache.ctx_pos() == 1500u);

    // 3. Case A (exact): REUSE_EXACT_LIVE (0 prefill!)
    const int prefill_before = backend.prefill_calls;
    CHECK(cache.prepare_prefix(seq_a, &plan, nullptr, &err));
    CHECK(plan.action == PrefixAction::REUSE_EXACT_LIVE);
    CHECK(plan.cached_tokens == 1500u);
    CHECK(plan.prefill_tokens == 0u);
    CHECK(backend.prefill_calls == prefill_before);

    // 4. Case A (append-only): EXTEND_LIVE_SUFFIX
    auto seq_a_ext = seq_a;
    seq_a_ext.push_back(9991u);
    seq_a_ext.push_back(9992u);
    CHECK(cache.prepare_prefix(seq_a_ext, &plan, nullptr, &err));
    CHECK(plan.action == PrefixAction::EXTEND_LIVE_SUFFIX);
    CHECK(plan.cached_tokens == 1500u);
    CHECK(plan.prefill_tokens == 2u);
    CHECK(backend.last_prefill_count == 2u);
    CHECK(cache.ctx_pos() == 1502u);

    // 5. Save valid cartridge (>= 1024) + register a shorter (< 1024) and a mismatched-SHA cartridge
    CHECK(cache.save_kvc("ckpt_1502", &err) == KvcOpStatus::OK);

    KvcCartridgeInfo short_c{};
    short_c.name           = "short_500";
    short_c.path           = "/tmp/mock_kvc_dir/short_500.kvc";
    short_c.seq_len        = 500u;
    short_c.model_sha256   = backend.cap_.model_sha256;
    short_c.engram_sha256  = backend.cap_.engram_sha256;
    short_c.adapter_sha256 = backend.cap_.adapter_sha256;
    short_c.token_ids      = make_seq(500u, 5000u);
    backend.saved_kvc[short_c.path] = short_c.token_ids;
    cache.upsert_cartridge_index(short_c);

    KvcCartridgeInfo bad_sha{};
    bad_sha.name           = "bad_sha_1502";
    bad_sha.path           = "/tmp/mock_kvc_dir/bad_sha_1502.kvc";
    bad_sha.seq_len        = 1502u;
    bad_sha.model_sha256.fill(0xFFu); // mismatch!
    bad_sha.engram_sha256  = backend.cap_.engram_sha256;
    bad_sha.adapter_sha256 = backend.cap_.adapter_sha256;
    bad_sha.token_ids      = seq_a_ext;
    backend.saved_kvc[bad_sha.path] = bad_sha.token_ids;
    cache.upsert_cartridge_index(bad_sha);

    // Diverge live state to a different branch
    auto seq_b = make_seq(600u, 5000u); // shares 500 tokens with short_500 (< 1024 -> must skip!)
    CHECK(cache.prepare_prefix(seq_b, &plan, nullptr, &err));
    CHECK(plan.action == PrefixAction::COLD_RESET_PREFILL);
    CHECK(plan.cached_tokens == 0u);

    // Case B: request extending seq_a_ext -> must restore ckpt_1502 (ignoring bad_sha_1502) + prefill 3 suffix tokens!
    auto seq_a_branch2 = seq_a_ext;
    seq_a_branch2.push_back(7771u);
    seq_a_branch2.push_back(7772u);
    seq_a_branch2.push_back(7773u);
    CHECK(cache.prepare_prefix(seq_a_branch2, &plan, nullptr, &err));
    CHECK(plan.action == PrefixAction::RESTORE_KVC_SUFFIX);
    CHECK(plan.cached_tokens == 1502u);
    CHECK(plan.prefill_tokens == 3u);
    CHECK(plan.restored_kvc_name == "ckpt_1502");
    CHECK(cache.ctx_pos() == 1505u);

    // Explicit load_kvc on bad_sha_1502 -> HASH_MISMATCH (409)
    CHECK(cache.load_kvc("bad_sha_1502", nullptr, &err) == KvcOpStatus::HASH_MISMATCH);
    CHECK(cache.load_kvc("does_not_exist", nullptr, &err) == KvcOpStatus::NOT_FOUND);
    CHECK(cache.load_kvc("../bad", nullptr, &err) == KvcOpStatus::INVALID_NAME);

    // 6. Step-boundary sync (mid-stream abort keeps committed_tokens synced with backend)
    std::vector<float> dummy_logits(backend.cap_.vocab_size, 0.0f);
    CHECK(backend.step_decode_m1_logits(42u, dummy_logits.data(), &err));
    cache.note_generated_tokens(&backend.tokens_.back(), 1u, true);
    CHECK(cache.committed_tokens().size() == backend.committed_tokens().size());
    CHECK(cache.committed_tokens().back() == 42u);

    // 7. TBW-safe auto-checkpointing thresholds (min_prefix=4096, interval_tokens=4096, interval_sec=60)
    EngineRuntimeSettings rt{};
    rt.kvc_auto_checkpoint            = true;
    rt.kvc_min_prefix_tokens          = 4096u;
    rt.kvc_checkpoint_interval_tokens = 4096u;
    rt.kvc_checkpoint_interval_sec    = 60u;

    const auto t0 = std::chrono::steady_clock::now();
    // Below 4096 -> no save
    CHECK(!cache.maybe_auto_checkpoint(rt, t0, &err));

    // Grow to 4100 -> first auto-checkpoint fires!
    auto big_seq = make_seq(4100u, 10u);
    CHECK(cache.prepare_prefix(big_seq, &plan, nullptr, &err));
    CHECK(cache.maybe_auto_checkpoint(rt, t0, &err));

    // +100 tokens, +10s -> below both thresholds -> no save
    uint32_t extra = 88u;
    cache.note_generated_tokens(&extra, 1u, false);
    CHECK(!cache.maybe_auto_checkpoint(rt, t0 + std::chrono::seconds(10), &err));

    // +61s -> time threshold met -> saves!
    CHECK(cache.maybe_auto_checkpoint(rt, t0 + std::chrono::seconds(61), &err));

    std::printf("[PASS] test_prefix_cache_fsm (Case A/B/C, SHA guard, step sync, TBW auto-ckpt)\n");
    return 0;
}
