#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 1: Pure C++20 Qwen4 tiktoken Tokenizer & UTF-8 Stream Buffer
// ============================================================================

struct TokenizerConfig {
    uint32_t vocab_size           = 248320u;
    uint32_t num_bpe_ranks        = 248044u;
    uint32_t endoftext_id         = 248044u; // <|endoftext|>
    uint32_t im_start_id          = 248045u; // <|im_start|>
    uint32_t im_end_id            = 248046u; // <|im_end|>
    uint32_t vision_start_id      = 248053u; // <|vision_start|>
    uint32_t vision_end_id        = 248054u; // <|vision_end|>
    uint32_t image_pad_id         = 248056u; // <|image_pad|>
    uint32_t video_pad_id         = 248057u; // <|video_pad|>
    uint32_t tool_call_open_id    = 248058u; // <tool_call>
    uint32_t tool_call_close_id   = 248059u; // </tool_call>
    uint32_t tool_response_open_id  = 248066u; // <tool_response>
    uint32_t tool_response_close_id = 248067u; // </tool_response>
    uint32_t think_open_id        = 248068u; // <think>
    uint32_t think_close_id       = 248069u; // </think>
    uint32_t audio_start_id       = 248070u; // <|audio_start|>
    uint32_t audio_end_id         = 248071u; // <|audio_end|>
    uint32_t audio_pad_id         = 248076u; // <|audio_pad|>
};

// Holds incomplete trailing 2-4 byte UTF-8 sequences across token boundaries.
class Utf8StreamBuffer {
public:
    void push_bytes(std::string_view bytes, std::string& out_utf8);
    void flush(std::string& out_utf8);
    void reset() noexcept { pending_.clear(); }
    bool has_pending() const noexcept { return !pending_.empty(); }

private:
    std::string pending_;
};

class Qwen4Tokenizer {
public:
    Qwen4Tokenizer();
    ~Qwen4Tokenizer();

    Qwen4Tokenizer(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer& operator=(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer(Qwen4Tokenizer&&) noexcept;
    Qwen4Tokenizer& operator=(Qwen4Tokenizer&&) noexcept;

    // Loads tiktoken.model + tokenizer_config.json from `model_dir`.
    bool load_from_dir(const std::string& model_dir, std::string* err = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    const TokenizerConfig& config() const noexcept { return cfg_; }

    // Encodes ordinary text with split_special_tokens = true (anti-injection:
    // literal "<|im_end|>", "<think>", "<tool_call>", "<|tool|call|>" are NEVER
    // mapped to control token IDs). Thread-safe after load_from_dir().
    void encode_ordinary(std::string_view text, std::vector<uint32_t>& out) const;

    // Decodes a single token ID to its raw bytes (empty if out of range).
    // For special tokens, returns their string representation if include_special == true.
    std::string_view decode_token_bytes(uint32_t token_id, bool include_special = false) const noexcept;

    // Convenience single-token and multi-token decode to UTF-8 string.
    std::string decode_token(uint32_t token_id, bool include_special = false) const;
    std::string decode(const uint32_t* ids, size_t count, bool include_special = false) const;

    // Lookup special token ID by exact string (returns UINT32_MAX if not found).
    uint32_t special_token_id(std::string_view text) const noexcept;

private:
    struct TokenSpan {
        uint32_t offset = 0u;
        uint32_t len    = 0u;
    };

    struct HashSlot {
        uint32_t hash = 0u;
        uint32_t rank = UINT32_MAX;
    };

    static uint32_t fnv1a_32(const uint8_t* data, size_t len) noexcept;
    uint32_t lookup_rank(const uint8_t* data, size_t len) const noexcept;
    void bpe_encode_piece(const uint8_t* data, size_t len, std::vector<uint32_t>& out) const;
    void destroy_regex() noexcept;

    bool loaded_ = false;
    TokenizerConfig cfg_{};

    // Compact flat byte arena for all BPE tokens (~1.5 MiB for 248k vocab).
    std::vector<uint8_t>   byte_arena_;
    std::vector<TokenSpan> id_to_span_;

    // Open-addressing hash table: token bytes -> rank (~4 MiB for 524,288 slots).
    std::vector<HashSlot>  rank_table_;
    uint32_t               rank_mask_ = 0u;

    // Special token tables (276 entries).
    std::unordered_map<std::string, uint32_t> special_to_id_;
    std::unordered_map<uint32_t, std::string> id_to_special_;

    // Opaque pcre2_code* pointer (avoid leaking pcre2.h into header).
    void* pcre2_code_ = nullptr;
};

} // namespace qwen4
