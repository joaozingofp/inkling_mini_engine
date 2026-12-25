#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4/server_settings.h"
#include "server/qwen4_tokenizer.h"

namespace qwen4 {

// ============================================================================
// Phase 2B — Slice 1: Direct Token-ID Qwen4 Prompt Assembler
// Mirrors refs/qwen4_meta/encoding_qwen4.py (Qwen4ChatEncoder) with zero
// flat-string re-tokenization and strict split_special_tokens = true on data.
// ============================================================================

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string (e.g. "{\"x\": 1}")
};

struct ChatMessage {
    std::string               role; // "system", "developer", "user", "assistant", "tool"
    std::string               content;
    std::string               reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::string               tool_call_id;
    std::string               name;
};

struct ToolDefinition {
    // OpenAI tool JSON (either {"type":"function","function":{...}} or bare function schema).
    std::string schema_json;
};

struct PromptAssemblyOptions {
    bool            enable_thinking       = true;
    ReasoningEffort reasoning_effort      = ReasoningEffort::HIGH;
    bool            preserve_thinking     = true;
    bool            add_generation_prompt = true;
};

class Qwen4PromptAssembler {
public:
    explicit Qwen4PromptAssembler(const Qwen4Tokenizer& tokenizer) noexcept
        : tok_(tokenizer) {}

    // Assembles structured OpenAI messages + tools directly into token IDs.
    bool assemble(const std::vector<ChatMessage>& messages,
                  const std::vector<ToolDefinition>& tools,
                  const PromptAssemblyOptions& opts,
                  std::vector<uint32_t>& out_tokens,
                  std::string* err = nullptr) const;

private:
    const Qwen4Tokenizer& tok_;
};

} // namespace qwen4
