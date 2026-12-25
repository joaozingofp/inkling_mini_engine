#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "qwen4/engine_backend.h"
#include "qwen4/server_settings.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 2: DeltaNet-Safe .kvc v2 Prefix Cache FSM
// ============================================================================

inline constexpr uint32_t kKvcMinRestoreTokens = 1024u;

enum class PrefixAction : uint8_t {
    REUSE_EXACT_LIVE   = 0, // Case A: req == live && last_logits_valid
    EXTEND_LIVE_SUFFIX = 1, // Case A: live is strict prefix of req
    RESTORE_KVC_SUFFIX = 2, // Case B: longest valid .kvc v2 (>= 1024) + suffix
    COLD_RESET_PREFILL = 3, // Case C: full reset + prefill from 0
};

const char* prefix_action_to_string(PrefixAction action) noexcept;

struct PrefixPlan {
    PrefixAction action         = PrefixAction::COLD_RESET_PREFILL;
    uint32_t     cached_tokens  = 0u;
    uint32_t     prefill_tokens = 0u;
    std::string  restored_kvc_name;
};

struct KvcCartridgeInfo {
    std::string             name;
    std::string             path;
    uint32_t                seq_len        = 0u;
    uint64_t                generation_seq = 0u;
    std::array<uint8_t, 32> model_sha256{};
    std::array<uint8_t, 32> engram_sha256{};
    std::array<uint8_t, 32> adapter_sha256{};
    std::vector<uint32_t>   token_ids;
};

enum class KvcOpStatus : uint8_t {
    OK               = 0,
    INVALID_NAME     = 1, // 400
    NO_KVC_DIR       = 2, // 400
    NOT_FOUND        = 3, // 404
    HASH_MISMATCH    = 4, // 409
    IO_ERROR         = 5, // 500
};

// Strict cartridge name validator: ^[A-Za-z0-9._-]{1,128}$ (rejects '/', "..", empty).
bool is_valid_kvc_name(std::string_view name) noexcept;

class SessionCacheManager {
public:
    explicit SessionCacheManager(IEngineBackend& backend);

    void set_kvc_dir(std::string dir);
    const std::string& kvc_dir() const noexcept { return kvc_dir_; }

    // Scans kvc_dir_ for valid .kvc v2 cartridges and populates in-memory index.
    void refresh_kvc_index();

    // Registers/updates a cartridge entry in the in-memory index (useful for tests & save_kvc).
    void upsert_cartridge_index(KvcCartridgeInfo info);

    std::vector<KvcCartridgeInfo> list_cartridges() const { return cartridges_; }
    const std::string& active_kvc_name() const noexcept { return active_kvc_name_; }
    uint32_t ctx_pos() const noexcept { return static_cast<uint32_t>(committed_tokens_.size()); }
    std::span<const uint32_t> committed_tokens() const noexcept { return committed_tokens_; }

    bool last_logits_valid() const noexcept { return last_logits_valid_; }
    const float* last_logits() const noexcept { return last_logits_.data(); }
    float* mutable_last_logits() noexcept { return last_logits_.data(); }
    void set_last_logits_valid(bool valid) noexcept { last_logits_valid_ = valid; }

    // 3-tier prefix resolution (Case A -> Case B -> Case C).
    bool prepare_prefix(std::span<const uint32_t> req_tokens,
                        PrefixPlan* out_plan,
                        PrefillBackendStats* out_stats = nullptr,
                        std::string* err = nullptr);

    // Called at clean step boundaries after backend commits generated tokens.
    void note_generated_tokens(const uint32_t* tokens, uint32_t count, bool logits_valid = false);

    // Explicit KVC & session operations.
    KvcOpStatus save_kvc(std::string_view name, std::string* err = nullptr);
    KvcOpStatus load_kvc(std::string_view name, uint32_t* out_seq_len = nullptr, std::string* err = nullptr);
    bool reset_session(std::string* err = nullptr);

    // TBW-safe auto-checkpointing. Returns true if a checkpoint was written.
    bool maybe_auto_checkpoint(const EngineRuntimeSettings& rt,
                               std::chrono::steady_clock::time_point now,
                               std::string* err = nullptr);

private:
    bool hashes_match_backend(const KvcCartridgeInfo& c) const noexcept;
    std::string cartridge_path_for(std::string_view name) const;
    bool read_kvc_file_info(const std::string& path,
                            const std::string& name,
                            KvcCartridgeInfo& out) const;

    IEngineBackend& backend_;
    std::string     kvc_dir_;
    std::string     active_kvc_name_;

    std::vector<uint32_t>         committed_tokens_;
    std::vector<float>            last_logits_;
    bool                          last_logits_valid_ = false;
    std::vector<KvcCartridgeInfo> cartridges_;

    // TBW-safe auto-checkpoint tracking
    bool                                  auto_ckpt_has_saved_   = false;
    uint32_t                              auto_ckpt_last_tokens_ = 0u;
    std::chrono::steady_clock::time_point auto_ckpt_last_time_{};
};

} // namespace qwen4
