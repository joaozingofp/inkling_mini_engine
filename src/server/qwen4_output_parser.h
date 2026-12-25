#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "server/qwen4_prompt.h"
#include "server/qwen4_tokenizer.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 1: Token-ID Driven Output & Tool-Call Parser
// State machine driven strictly by exact special token IDs from TokenizerConfig
// (zero regexes on decoded UTF-8).
// ============================================================================

enum class OutputEventType : uint8_t {
    REASONING_DELTA    = 0,
    CONTENT_DELTA      = 1,
    TOOL_CALL_COMPLETE = 2,
    FINISHED           = 3,
};

struct OutputEvent {
    OutputEventType type = OutputEventType::CONTENT_DELTA;
    std::string     text;               // REASONING_DELTA / CONTENT_DELTA
    uint32_t        tool_call_index = 0u;
    std::string     tool_call_id;       // "call_0", "call_1", ...
    std::string     tool_name;
    std::string     tool_arguments_json;
    std::string     finish_reason;      // "stop", "tool_calls", "length"
};

struct OutputParserConfig {
    bool                     start_in_think = true;
    std::vector<std::string> stop_strings;  // up to 4 stop sequences
    std::vector<ToolDefinition> tools;      // optional schemas for arg coercion
};

class Qwen4OutputParser {
public:
    Qwen4OutputParser(const Qwen4Tokenizer& tokenizer, const OutputParserConfig& cfg);

    // Feeds one generated token ID into the state machine.
    // Returns false if already finished (token ignored).
    bool push_token(uint32_t token_id, std::vector<OutputEvent>& out_events);

    // Call when max_tokens is reached without an EOS/stop token.
    void finish_length(std::vector<OutputEvent>& out_events);

    bool     is_finished() const noexcept { return finished_; }
    bool     in_think() const noexcept { return state_ == State::THINKING; }
    uint32_t completion_tokens() const noexcept { return completion_tokens_; }
    uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }
    uint32_t tool_call_count() const noexcept { return tool_call_count_; }

private:
    enum class State : uint8_t {
        THINKING  = 0,
        CONTENT   = 1,
        TOOL_CALL = 2,
    };

    using ParamTypeMap = std::unordered_map<std::string, std::string>; // param_name -> JSON schema type

    void parse_tool_schemas(const std::vector<ToolDefinition>& tools);
    void emit_text_with_stop_holdback(std::string_view utf8_chunk,
                                      OutputEventType delta_type,
                                      std::vector<OutputEvent>& out_events);
    void flush_holdback(OutputEventType delta_type, std::vector<OutputEvent>& out_events);
    void finalize_tool_call(std::vector<OutputEvent>& out_events);
    void emit_finished(const char* reason, std::vector<OutputEvent>& out_events);

    const Qwen4Tokenizer& tok_;
    TokenizerConfig       cfg_;
    State                 state_             = State::THINKING;
    bool                  finished_          = false;
    uint32_t              completion_tokens_ = 0u;
    uint32_t              reasoning_tokens_  = 0u;
    uint32_t              tool_call_count_   = 0u;

    std::vector<std::string> stop_strings_;
    size_t                   max_stop_len_ = 0u;

    Utf8StreamBuffer utf8_buf_;
    std::string      holdback_;

    Utf8StreamBuffer tool_utf8_buf_;
    std::string      tool_payload_;

    // tool_name -> (param_name -> schema type: "integer"|"number"|"boolean"|"object"|"array"|"string")
    std::unordered_map<std::string, ParamTypeMap> tool_param_types_;
};

} // namespace qwen4
