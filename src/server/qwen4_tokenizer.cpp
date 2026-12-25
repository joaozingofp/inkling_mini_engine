#include "server/qwen4_tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <nlohmann/json.hpp>

namespace qwen4 {

namespace {

// Exact upstream Qwen4 tiktoken pre-tokenization regex (tokenization_qwen4.py).
constexpr const char* kQwen4PatStr =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

constexpr uint8_t kB64Invalid = 0xFFu;

inline std::array<uint8_t, 256> make_b64_table() noexcept {
    std::array<uint8_t, 256> t{};
    t.fill(kB64Invalid);
    for (uint8_t c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<uint8_t>(c - 'A');
    for (uint8_t c = 'a'; c <= 'z'; ++c) t[c] = static_cast<uint8_t>(26 + (c - 'a'));
    for (uint8_t c = '0'; c <= '9'; ++c) t[c] = static_cast<uint8_t>(52 + (c - '0'));
    t[static_cast<uint8_t>('+')] = 62u;
    t[static_cast<uint8_t>('/')] = 63u;
    return t;
}

bool base64_decode_append(const char* src, size_t len, std::vector<uint8_t>& out) {
    static const auto kTable = make_b64_table();
    uint32_t val = 0u;
    int valb = -8;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == '=') break;
        const uint8_t d = kTable[c];
        if (d == kB64Invalid) return false;
        val = (val << 6) | d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

constexpr const char* kUtf8Replacement = "\xEF\xBF\xBD";

} // namespace

// ============================================================================
// Utf8StreamBuffer
// ============================================================================

void Utf8StreamBuffer::push_bytes(std::string_view bytes, std::string& out_utf8) {
    if (bytes.empty()) return;
    pending_.append(bytes.data(), bytes.size());

    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            out_utf8.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u) {
            need = 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            need = 3;
        } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u) {
            need = 4;
        } else {
            // Invalid lead byte or lone continuation byte.
            out_utf8.append(kUtf8Replacement, 3);
            ++i;
            continue;
        }

        if (i + need > n) {
            // Validate the continuation bytes we DO have so far; if any is invalid,
            // emit replacement immediately instead of stalling.
            bool prefix_valid = true;
            for (size_t k = 1; i + k < n; ++k) {
                const uint8_t bk = static_cast<uint8_t>(pending_[i + k]);
                if ((bk & 0xC0u) != 0x80u) {
                    prefix_valid = false;
                    break;
                }
            }
            if (prefix_valid) {
                break; // Hold incomplete valid UTF-8 sequence in pending_.
            }
            out_utf8.append(kUtf8Replacement, 3);
            ++i;
            continue;
        }

        // We have all `need` bytes; validate continuation bytes and overlong/surrogate bounds.
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const uint8_t bk = static_cast<uint8_t>(pending_[i + k]);
            if ((bk & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        if (ok && need == 3) {
            const uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
                ok = false; // overlong or UTF-16 surrogate
            }
        } else if (ok && need == 4) {
            const uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
                ok = false; // overlong or > U+10FFFF
            }
        }

        if (ok) {
            out_utf8.append(pending_.data() + i, need);
            i += need;
        } else {
            out_utf8.append(kUtf8Replacement, 3);
            ++i;
        }
    }

    if (i > 0) {
        pending_.erase(0, i);
    }
}

void Utf8StreamBuffer::flush(std::string& out_utf8) {
    if (!pending_.empty()) {
        out_utf8.append(kUtf8Replacement, 3);
        pending_.clear();
    }
}

// ============================================================================
// Qwen4Tokenizer
// ============================================================================

Qwen4Tokenizer::Qwen4Tokenizer() = default;

Qwen4Tokenizer::~Qwen4Tokenizer() {
    destroy_regex();
}

Qwen4Tokenizer::Qwen4Tokenizer(Qwen4Tokenizer&& other) noexcept
    : loaded_(other.loaded_),
      cfg_(other.cfg_),
      byte_arena_(std::move(other.byte_arena_)),
      id_to_span_(std::move(other.id_to_span_)),
      rank_table_(std::move(other.rank_table_)),
      rank_mask_(other.rank_mask_),
      special_to_id_(std::move(other.special_to_id_)),
      id_to_special_(std::move(other.id_to_special_)),
      pcre2_code_(other.pcre2_code_) {
    other.loaded_ = false;
    other.pcre2_code_ = nullptr;
}

Qwen4Tokenizer& Qwen4Tokenizer::operator=(Qwen4Tokenizer&& other) noexcept {
    if (this != &other) {
        destroy_regex();
        loaded_        = other.loaded_;
        cfg_           = other.cfg_;
        byte_arena_    = std::move(other.byte_arena_);
        id_to_span_    = std::move(other.id_to_span_);
        rank_table_    = std::move(other.rank_table_);
        rank_mask_     = other.rank_mask_;
        special_to_id_ = std::move(other.special_to_id_);
        id_to_special_ = std::move(other.id_to_special_);
        pcre2_code_    = other.pcre2_code_;
        other.loaded_     = false;
        other.pcre2_code_ = nullptr;
    }
    return *this;
}

void Qwen4Tokenizer::destroy_regex() noexcept {
    if (pcre2_code_) {
        pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
        pcre2_code_ = nullptr;
    }
}

uint32_t Qwen4Tokenizer::fnv1a_32(const uint8_t* data, size_t len) noexcept {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

uint32_t Qwen4Tokenizer::lookup_rank(const uint8_t* data, size_t len) const noexcept {
    if (rank_table_.empty()) return UINT32_MAX;
    const uint32_t h = fnv1a_32(data, len);
    uint32_t slot = h & rank_mask_;
    while (true) {
        const HashSlot& s = rank_table_[slot];
        if (s.rank == UINT32_MAX) return UINT32_MAX;
        if (s.hash == h) {
            const TokenSpan& span = id_to_span_[s.rank];
            if (span.len == len &&
                (len == 0 || std::memcmp(byte_arena_.data() + span.offset, data, len) == 0)) {
                return s.rank;
            }
        }
        slot = (slot + 1u) & rank_mask_;
    }
}

bool Qwen4Tokenizer::load_from_dir(const std::string& model_dir, std::string* err) {
    destroy_regex();
    loaded_ = false;
    byte_arena_.clear();
    id_to_span_.clear();
    rank_table_.clear();
    special_to_id_.clear();
    id_to_special_.clear();
    cfg_ = TokenizerConfig{};

    // 1. Compile PCRE2 pre-tokenizer regex with UTF + UCP + JIT.
    int errcode = 0;
    PCRE2_SIZE erroffset = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kQwen4PatStr),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP,
        &errcode,
        &erroffset,
        nullptr);
    if (!re) {
        if (err) *err = "failed to compile Qwen4 PCRE2 pre-tokenizer regex";
        return false;
    }
    (void)pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    pcre2_code_ = re;

    // 2. Load tiktoken.model (base64_token rank).
    const std::string tiktoken_path = model_dir + "/tiktoken.model";
    std::ifstream tf(tiktoken_path, std::ios::binary | std::ios::ate);
    if (!tf.is_open()) {
        if (err) *err = "failed to open " + tiktoken_path;
        destroy_regex();
        return false;
    }
    const std::streamsize fsize = tf.tellg();
    tf.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(fsize), '\0');
    if (fsize > 0 && !tf.read(raw.data(), fsize)) {
        if (err) *err = "failed to read " + tiktoken_path;
        destroy_regex();
        return false;
    }

    byte_arena_.reserve(2u * 1024u * 1024u);
    id_to_span_.reserve(250000u);

    const char* p = raw.data();
    const char* end = p + raw.size();
    uint32_t max_rank = 0u;
    uint32_t num_ranks = 0u;

    while (p < end) {
        while (p < end && (*p == '\n' || *p == '\r')) ++p;
        if (p >= end) break;

        const char* tok_start = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
        const size_t tok_len = static_cast<size_t>(p - tok_start);

        while (p < end && (*p == ' ' || *p == '\t')) ++p;
        uint32_t rank = 0u;
        bool has_digit = false;
        while (p < end && *p >= '0' && *p <= '9') {
            rank = rank * 10u + static_cast<uint32_t>(*p - '0');
            has_digit = true;
            ++p;
        }
        while (p < end && *p != '\n') ++p;

        if (!has_digit || tok_len == 0) continue;

        const uint32_t offset = static_cast<uint32_t>(byte_arena_.size());
        if (!base64_decode_append(tok_start, tok_len, byte_arena_)) {
            if (err) *err = "invalid base64 token in " + tiktoken_path;
            destroy_regex();
            return false;
        }
        const uint32_t decoded_len = static_cast<uint32_t>(byte_arena_.size()) - offset;

        if (rank >= id_to_span_.size()) {
            id_to_span_.resize(static_cast<size_t>(rank) + 1u);
        }
        id_to_span_[rank] = TokenSpan{offset, decoded_len};
        if (rank > max_rank) max_rank = rank;
        ++num_ranks;
    }

    if (num_ranks == 0) {
        if (err) *err = "empty tiktoken.model: " + tiktoken_path;
        destroy_regex();
        return false;
    }

    // Build compact open-addressing hash table (load factor <= 0.5).
    uint32_t table_cap = 1u;
    while (table_cap < num_ranks * 2u) table_cap <<= 1u;
    rank_table_.assign(table_cap, HashSlot{});
    rank_mask_ = table_cap - 1u;

    for (uint32_t rank = 0; rank < id_to_span_.size(); ++rank) {
        const TokenSpan& sp = id_to_span_[rank];
        if (sp.len == 0 && rank != 0) continue;
        const uint32_t h = fnv1a_32(byte_arena_.data() + sp.offset, sp.len);
        uint32_t slot = h & rank_mask_;
        while (rank_table_[slot].rank != UINT32_MAX) {
            slot = (slot + 1u) & rank_mask_;
        }
        rank_table_[slot] = HashSlot{h, rank};
    }

    cfg_.num_bpe_ranks = num_ranks;
    cfg_.vocab_size    = num_ranks + 276u;

    // 3. Load tokenizer_config.json for exact special-token IDs.
    const std::string cfg_path = model_dir + "/tokenizer_config.json";
    std::ifstream cf(cfg_path);
    if (cf.is_open()) {
        try {
            nlohmann::json j;
            cf >> j;
            if (j.contains("added_tokens_decoder") && j["added_tokens_decoder"].is_object()) {
                for (auto it = j["added_tokens_decoder"].begin();
                     it != j["added_tokens_decoder"].end(); ++it) {
                    const uint32_t tid = static_cast<uint32_t>(std::stoul(it.key()));
                    std::string content;
                    if (it.value().is_object() && it.value().contains("content")) {
                        content = it.value()["content"].get<std::string>();
                    } else if (it.value().is_string()) {
                        content = it.value().get<std::string>();
                    }
                    if (content.empty()) continue;

                    special_to_id_[content] = tid;
                    id_to_special_[tid]     = content;
                    if (tid + 1u > cfg_.vocab_size) {
                        cfg_.vocab_size = tid + 1u;
                    }

                    if (content == "<|endoftext|>")      cfg_.endoftext_id = tid;
                    else if (content == "<|im_start|>")  cfg_.im_start_id = tid;
                    else if (content == "<|im_end|>")    cfg_.im_end_id = tid;
                    else if (content == "<|vision_start|>") cfg_.vision_start_id = tid;
                    else if (content == "<|vision_end|>")   cfg_.vision_end_id = tid;
                    else if (content == "<|image_pad|>")    cfg_.image_pad_id = tid;
                    else if (content == "<|video_pad|>")    cfg_.video_pad_id = tid;
                    else if (content == "<tool_call>")      cfg_.tool_call_open_id = tid;
                    else if (content == "</tool_call>")     cfg_.tool_call_close_id = tid;
                    else if (content == "<tool_response>")  cfg_.tool_response_open_id = tid;
                    else if (content == "</tool_response>") cfg_.tool_response_close_id = tid;
                    else if (content == "<think>")          cfg_.think_open_id = tid;
                    else if (content == "</think>")         cfg_.think_close_id = tid;
                    else if (content == "<|audio_start|>")  cfg_.audio_start_id = tid;
                    else if (content == "<|audio_end|>")    cfg_.audio_end_id = tid;
                    else if (content == "<|audio_pad|>")    cfg_.audio_pad_id = tid;
                }
            }
        } catch (const std::exception& ex) {
            if (err) *err = std::string("failed to parse tokenizer_config.json: ") + ex.what();
            destroy_regex();
            return false;
        }
    }

    loaded_ = true;
    return true;
}

void Qwen4Tokenizer::bpe_encode_piece(const uint8_t* data, size_t len,
                                      std::vector<uint32_t>& out) const {
    if (len == 0) return;

    // Fast path: whole piece is a single BPE token.
    const uint32_t direct = lookup_rank(data, len);
    if (direct != UINT32_MAX) {
        out.push_back(direct);
        return;
    }

    // Exact tiktoken byte_pair_merge algorithm.
    struct Part {
        size_t   pos;
        uint32_t rank;
    };

    std::vector<Part> parts;
    parts.reserve(len + 1u);
    for (size_t i = 0; i <= len; ++i) {
        parts.push_back(Part{i, UINT32_MAX});
    }

    auto get_rank = [&](size_t idx, size_t skip) -> uint32_t {
        if (idx + skip + 2u < parts.size()) {
            const size_t start = parts[idx].pos;
            const size_t end   = parts[idx + skip + 2u].pos;
            return lookup_rank(data + start, end - start);
        }
        return UINT32_MAX;
    };

    for (size_t i = 0; i + 2u < parts.size(); ++i) {
        parts[i].rank = get_rank(i, 0u);
    }

    while (parts.size() > 2u) {
        uint32_t min_rank = UINT32_MAX;
        size_t   min_idx  = 0u;
        const size_t limit = parts.size() - 1u;
        for (size_t i = 0; i < limit; ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx  = i;
            }
        }
        if (min_rank == UINT32_MAX) break;

        parts[min_idx].rank = get_rank(min_idx, 1u);
        if (min_idx > 0u) {
            parts[min_idx - 1u].rank = get_rank(min_idx - 1u, 1u);
        }
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1u));
    }

    for (size_t i = 0; i + 1u < parts.size(); ++i) {
        const size_t start = parts[i].pos;
        const size_t end   = parts[i + 1u].pos;
        const uint32_t r = lookup_rank(data + start, end - start);
        if (r != UINT32_MAX) {
            out.push_back(r);
        }
    }
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<uint32_t>& out) const {
    if (!loaded_ || text.empty()) return;

    auto* re = static_cast<pcre2_code*>(pcre2_code_);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
    if (!md) return;

    const auto* subject = reinterpret_cast<PCRE2_SPTR>(text.data());
    const PCRE2_SIZE subject_len = static_cast<PCRE2_SIZE>(text.size());
    PCRE2_SIZE offset = 0;

    while (offset < subject_len) {
        const int rc = pcre2_match(re, subject, subject_len, offset, 0, md, nullptr);
        if (rc < 0) break;
        const PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(md);
        const PCRE2_SIZE start = ovec[0];
        const PCRE2_SIZE end   = ovec[1];
        if (end <= start) {
            ++offset;
            continue;
        }
        bpe_encode_piece(
            reinterpret_cast<const uint8_t*>(text.data() + start),
            static_cast<size_t>(end - start),
            out);
        offset = end;
    }

    pcre2_match_data_free(md);
}

std::string_view Qwen4Tokenizer::decode_token_bytes(uint32_t token_id,
                                                    bool include_special) const noexcept {
    if (token_id < id_to_span_.size()) {
        const TokenSpan& sp = id_to_span_[token_id];
        return std::string_view(
            reinterpret_cast<const char*>(byte_arena_.data() + sp.offset),
            sp.len);
    }
    if (include_special) {
        auto it = id_to_special_.find(token_id);
        if (it != id_to_special_.end()) {
            return it->second;
        }
    }
    return {};
}

std::string Qwen4Tokenizer::decode_token(uint32_t token_id, bool include_special) const {
    const std::string_view sv = decode_token_bytes(token_id, include_special);
    return std::string(sv.data(), sv.size());
}

std::string Qwen4Tokenizer::decode(const uint32_t* ids, size_t count,
                                   bool include_special) const {
    std::string out;
    Utf8StreamBuffer buf;
    for (size_t i = 0; i < count; ++i) {
        buf.push_bytes(decode_token_bytes(ids[i], include_special), out);
    }
    buf.flush(out);
    return out;
}

uint32_t Qwen4Tokenizer::special_token_id(std::string_view text) const noexcept {
    auto it = special_to_id_.find(std::string(text));
    return (it != special_to_id_.end()) ? it->second : UINT32_MAX;
}

} // namespace qwen4
