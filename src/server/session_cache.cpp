#include "qwen4/session_cache.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "qwen4/kvc_format.h"

namespace qwen4 {

namespace fs = std::filesystem;

const char* prefix_action_to_string(PrefixAction action) noexcept {
    switch (action) {
        case PrefixAction::REUSE_EXACT_LIVE:   return "reuse_exact_live";
        case PrefixAction::EXTEND_LIVE_SUFFIX: return "extend_live_suffix";
        case PrefixAction::RESTORE_KVC_SUFFIX: return "restore_kvc_suffix";
        case PrefixAction::COLD_RESET_PREFILL: return "cold_reset_prefill";
    }
    return "cold_reset_prefill";
}

bool is_valid_kvc_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128u) return false;
    if (name == "." || name == "..") return false;
    if (name.find("..") != std::string_view::npos) return false;
    for (unsigned char c : name) {
        const bool ok = std::isalnum(c) || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

SessionCacheManager::SessionCacheManager(IEngineBackend& backend)
    : backend_(backend),
      kvc_dir_(backend.capabilities().kvc_dir),
      last_logits_(backend.capabilities().vocab_size, 0.0f) {
    auto committed = backend_.committed_tokens();
    committed_tokens_.assign(committed.begin(), committed.end());
    if (!kvc_dir_.empty()) {
        refresh_kvc_index();
    }
}

void SessionCacheManager::set_kvc_dir(std::string dir) {
    kvc_dir_ = std::move(dir);
    refresh_kvc_index();
}

std::string SessionCacheManager::cartridge_path_for(std::string_view name) const {
    if (kvc_dir_.empty()) return {};
    std::string p = kvc_dir_;
    if (!p.empty() && p.back() != '/') p.push_back('/');
    p.append(name.data(), name.size());
    if (name.size() < 4u || name.substr(name.size() - 4u) != ".kvc") {
        p.append(".kvc");
    }
    return p;
}

bool SessionCacheManager::hashes_match_backend(const KvcCartridgeInfo& c) const noexcept {
    const auto& cap = backend_.capabilities();
    return c.model_sha256 == cap.model_sha256 &&
           c.engram_sha256 == cap.engram_sha256 &&
           c.adapter_sha256 == cap.adapter_sha256;
}

bool SessionCacheManager::read_kvc_file_info(const std::string& path,
                                             const std::string& name,
                                             KvcCartridgeInfo& out) const {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    KvcV2ManifestHeader hdr_a{};
    KvcV2ManifestHeader hdr_b{};
    f.seekg(static_cast<std::streamoff>(kKvcHeaderAOffset), std::ios::beg);
    const bool got_a = static_cast<bool>(f.read(reinterpret_cast<char*>(&hdr_a), sizeof(hdr_a)));
    f.seekg(static_cast<std::streamoff>(kKvcHeaderBOffset), std::ios::beg);
    const bool got_b = static_cast<bool>(f.read(reinterpret_cast<char*>(&hdr_b), sizeof(hdr_b)));

    const bool valid_a = got_a && has_valid_kvc_magic(hdr_a);
    const bool valid_b = got_b && has_valid_kvc_magic(hdr_b);
    if (!valid_a && !valid_b) return false;

    const KvcV2ManifestHeader& best =
        (valid_a && valid_b)
            ? ((hdr_b.generation_seq > hdr_a.generation_seq) ? hdr_b : hdr_a)
            : (valid_a ? hdr_a : hdr_b);

    out = KvcCartridgeInfo{};
    out.name           = name;
    out.path           = path;
    out.seq_len        = best.seq_len;
    out.generation_seq = best.generation_seq;
    std::memcpy(out.model_sha256.data(), best.model_sha256, 32u);
    std::memcpy(out.engram_sha256.data(), best.engram_sha256, 32u);
    std::memcpy(out.adapter_sha256.data(), best.adapter_sha256, 32u);

    if (best.seq_len > 0u && best.token_ids_offset > 0u) {
        out.token_ids.resize(best.seq_len);
        f.seekg(static_cast<std::streamoff>(best.token_ids_offset), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(out.token_ids.data()),
                    static_cast<std::streamsize>(best.seq_len * sizeof(uint32_t)))) {
            out.token_ids.clear();
            return false;
        }
    }
    return true;
}

void SessionCacheManager::refresh_kvc_index() {
    cartridges_.clear();
    if (kvc_dir_.empty()) return;
    std::error_code ec;
    if (!fs::exists(kvc_dir_, ec) || !fs::is_directory(kvc_dir_, ec)) return;

    for (const auto& entry : fs::directory_iterator(kvc_dir_, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto p = entry.path();
        if (p.extension() != ".kvc") continue;
        const std::string stem = p.stem().string();
        if (!is_valid_kvc_name(stem)) continue;

        KvcCartridgeInfo info;
        if (read_kvc_file_info(p.string(), stem, info)) {
            cartridges_.push_back(std::move(info));
        }
    }
}

void SessionCacheManager::upsert_cartridge_index(KvcCartridgeInfo info) {
    for (auto& c : cartridges_) {
        if (c.name == info.name) {
            c = std::move(info);
            return;
        }
    }
    cartridges_.push_back(std::move(info));
}

bool SessionCacheManager::prepare_prefix(std::span<const uint32_t> req_tokens,
                                         PrefixPlan* out_plan,
                                         PrefillBackendStats* out_stats,
                                         std::string* err) {
    PrefixPlan plan{};
    const uint32_t req_len  = static_cast<uint32_t>(req_tokens.size());
    const uint32_t live_len = static_cast<uint32_t>(committed_tokens_.size());

    // Compute longest common prefix with live VRAM state.
    uint32_t lcp = 0u;
    const uint32_t min_len = std::min(req_len, live_len);
    while (lcp < min_len && req_tokens[lcp] == committed_tokens_[lcp]) {
        ++lcp;
    }

    // Case A: Live VRAM Exact / Append-Only Prefix (lcp == live_len && live_len > 0)
    if (live_len > 0u && lcp == live_len) {
        if (req_len == live_len && last_logits_valid_) {
            plan.action         = PrefixAction::REUSE_EXACT_LIVE;
            plan.cached_tokens  = live_len;
            plan.prefill_tokens = 0u;
            if (out_stats) *out_stats = PrefillBackendStats{};
            if (out_plan) *out_plan = plan;
            return true;
        }
        if (req_len > live_len) {
            const uint32_t suffix_len = req_len - live_len;
            if (!backend_.prefill_tokens(req_tokens.data() + live_len, suffix_len, out_stats, err)) {
                return false;
            }
            committed_tokens_.insert(committed_tokens_.end(),
                                     req_tokens.begin() + static_cast<std::ptrdiff_t>(live_len),
                                     req_tokens.end());
            last_logits_valid_ = backend_.read_last_logits(last_logits_.data(), err);
            if (!last_logits_valid_) return false;

            plan.action         = PrefixAction::EXTEND_LIVE_SUFFIX;
            plan.cached_tokens  = live_len;
            plan.prefill_tokens = suffix_len;
            if (out_plan) *out_plan = plan;
            return true;
        }
    }

    // Case B: .kvc v2 Cartridge Restore (longest valid match with seq_len >= 1024)
    const KvcCartridgeInfo* best_kvc = nullptr;
    for (const auto& c : cartridges_) {
        if (c.seq_len < kKvcMinRestoreTokens) continue;
        if (c.seq_len > req_len) continue;
        if (c.token_ids.size() < c.seq_len) continue;
        if (!hashes_match_backend(c)) continue;
        if (std::memcmp(c.token_ids.data(), req_tokens.data(), c.seq_len * sizeof(uint32_t)) != 0) {
            continue;
        }
        if (!best_kvc || c.seq_len > best_kvc->seq_len) {
            best_kvc = &c;
        }
    }

    if (best_kvc != nullptr) {
        KvcLoadResult load_res{};
        if (!backend_.load_kvc_v2(best_kvc->path, &load_res, err)) {
            return false;
        }
        committed_tokens_.assign(best_kvc->token_ids.begin(),
                                 best_kvc->token_ids.begin() + static_cast<std::ptrdiff_t>(best_kvc->seq_len));
        active_kvc_name_   = best_kvc->name;
        last_logits_valid_ = false;

        const uint32_t suffix_len = req_len - best_kvc->seq_len;
        if (suffix_len > 0u) {
            if (!backend_.prefill_tokens(req_tokens.data() + best_kvc->seq_len, suffix_len, out_stats, err)) {
                return false;
            }
            committed_tokens_.insert(committed_tokens_.end(),
                                     req_tokens.begin() + static_cast<std::ptrdiff_t>(best_kvc->seq_len),
                                     req_tokens.end());
        } else if (out_stats) {
            *out_stats = PrefillBackendStats{};
        }

        last_logits_valid_ = backend_.read_last_logits(last_logits_.data(), err);
        if (!last_logits_valid_) return false;

        plan.action            = PrefixAction::RESTORE_KVC_SUFFIX;
        plan.cached_tokens     = best_kvc->seq_len;
        plan.prefill_tokens    = suffix_len;
        plan.restored_kvc_name = best_kvc->name;
        if (out_plan) *out_plan = plan;
        return true;
    }

    std::fprintf(stderr, "[reset] reset_reason=%s live_len=%u incoming_len=%u common_prefix=%u first_mismatch=%u\n",
        !live_len ? "empty" : lcp < min_len ? "history_divergence" :
        req_len < live_len ? "truncated" : "logits_invalid", live_len, req_len, lcp, lcp);
    // Case C: Cold Reset + Full Prefill
    if (!backend_.reset_sequence(err)) {
        return false;
    }
    committed_tokens_.clear();
    active_kvc_name_.clear();
    last_logits_valid_ = false;

    if (req_len > 0u) {
        if (!backend_.prefill_tokens(req_tokens.data(), req_len, out_stats, err)) {
            return false;
        }
        committed_tokens_.assign(req_tokens.begin(), req_tokens.end());
        last_logits_valid_ = backend_.read_last_logits(last_logits_.data(), err);
        if (!last_logits_valid_) return false;
    } else if (out_stats) {
        *out_stats = PrefillBackendStats{};
    }

    plan.action         = PrefixAction::COLD_RESET_PREFILL;
    plan.cached_tokens  = 0u;
    plan.prefill_tokens = req_len;
    if (out_plan) *out_plan = plan;
    return true;
}

void SessionCacheManager::note_generated_tokens(const uint32_t* tokens,
                                                uint32_t count,
                                                bool logits_valid) {
    if (tokens && count > 0u) {
        committed_tokens_.insert(committed_tokens_.end(), tokens, tokens + count);
    }
    last_logits_valid_ = logits_valid;
}

KvcOpStatus SessionCacheManager::save_kvc(std::string_view name, std::string* err) {
    if (!is_valid_kvc_name(name)) {
        if (err) *err = "invalid cartridge name (must match ^[A-Za-z0-9._-]{1,128}$ without '..')";
        return KvcOpStatus::INVALID_NAME;
    }
    if (kvc_dir_.empty()) {
        if (err) *err = "kvc_dir is not configured";
        return KvcOpStatus::NO_KVC_DIR;
    }

    const std::string path = cartridge_path_for(name);
    if (!backend_.save_kvc_v2(path, err)) {
        return KvcOpStatus::IO_ERROR;
    }

    const auto& cap = backend_.capabilities();
    KvcCartridgeInfo info{};
    info.name           = std::string(name);
    info.path           = path;
    info.seq_len        = static_cast<uint32_t>(committed_tokens_.size());
    info.generation_seq = 1u;
    info.model_sha256   = cap.model_sha256;
    info.engram_sha256  = cap.engram_sha256;
    info.adapter_sha256 = cap.adapter_sha256;
    info.token_ids      = committed_tokens_;
    upsert_cartridge_index(std::move(info));
    active_kvc_name_ = std::string(name);
    return KvcOpStatus::OK;
}

KvcOpStatus SessionCacheManager::load_kvc(std::string_view name,
                                          uint32_t* out_seq_len,
                                          std::string* err) {
    if (!is_valid_kvc_name(name)) {
        if (err) *err = "invalid cartridge name (must match ^[A-Za-z0-9._-]{1,128}$ without '..')";
        return KvcOpStatus::INVALID_NAME;
    }
    if (kvc_dir_.empty()) {
        if (err) *err = "kvc_dir is not configured";
        return KvcOpStatus::NO_KVC_DIR;
    }

    const KvcCartridgeInfo* found = nullptr;
    for (const auto& c : cartridges_) {
        if (c.name == name) {
            found = &c;
            break;
        }
    }
    if (!found) {
        // Try reading directly from disk in case a new cartridge was placed in kvc_dir_.
        const std::string path = cartridge_path_for(name);
        KvcCartridgeInfo disk_info;
        if (read_kvc_file_info(path, std::string(name), disk_info)) {
            upsert_cartridge_index(std::move(disk_info));
            for (const auto& c : cartridges_) {
                if (c.name == name) {
                    found = &c;
                    break;
                }
            }
        }
    }
    if (!found) {
        if (err) *err = "cartridge not found: " + std::string(name);
        return KvcOpStatus::NOT_FOUND;
    }

    if (!hashes_match_backend(*found)) {
        if (err) *err = "cartridge SHA-256 mismatch with loaded model/engram/adapter";
        return KvcOpStatus::HASH_MISMATCH;
    }

    KvcLoadResult res{};
    if (!backend_.load_kvc_v2(found->path, &res, err)) {
        return KvcOpStatus::IO_ERROR;
    }

    committed_tokens_  = found->token_ids;
    active_kvc_name_   = found->name;
    last_logits_valid_ = false;
    if (out_seq_len) *out_seq_len = static_cast<uint32_t>(committed_tokens_.size());
    return KvcOpStatus::OK;
}

bool SessionCacheManager::reset_session(std::string* err) {
    if (!backend_.reset_sequence(err)) {
        return false;
    }
    committed_tokens_.clear();
    active_kvc_name_.clear();
    last_logits_valid_ = false;
    return true;
}

bool SessionCacheManager::maybe_auto_checkpoint(const EngineRuntimeSettings& rt,
                                                std::chrono::steady_clock::time_point now,
                                                std::string* err) {
    if (!rt.kvc_auto_checkpoint || kvc_dir_.empty()) return false;
    const uint32_t cur_tokens = static_cast<uint32_t>(committed_tokens_.size());
    if (cur_tokens < rt.kvc_min_prefix_tokens) return false;

    bool should_save = false;
    if (!auto_ckpt_has_saved_) {
        should_save = true;
    } else {
        const uint32_t new_tokens = (cur_tokens > auto_ckpt_last_tokens_)
            ? (cur_tokens - auto_ckpt_last_tokens_)
            : 0u;
        const auto elapsed_sec = std::chrono::duration_cast<std::chrono::seconds>(
            now - auto_ckpt_last_time_).count();
        if (new_tokens >= rt.kvc_checkpoint_interval_tokens ||
            elapsed_sec >= static_cast<int64_t>(rt.kvc_checkpoint_interval_sec)) {
            should_save = true;
        }
    }

    if (!should_save) return false;

    if (save_kvc("auto_checkpoint", err) == KvcOpStatus::OK) {
        auto_ckpt_has_saved_   = true;
        auto_ckpt_last_tokens_ = cur_tokens;
        auto_ckpt_last_time_   = now;
        return true;
    }
    return false;
}

} // namespace qwen4
