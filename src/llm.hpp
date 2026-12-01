#pragma once

#include <string>
#include <vector>

#include "common.hpp"

struct ToolCall {
    std::string id, name, arguments;
};

struct Reply {
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Minimal client for vLLM's OpenAI-compatible API.
class LlmClient {
public:
    LlmClient(std::string base_url, std::string api_key);

    // ID of the first model the server reports at /models.
    std::string first_model();

    // One assistant message, no streaming.
    Reply complete(const std::string& model, const json& messages, const json& tools);

    // Stream one assistant message to stdout (reasoning dimmed) and return it.
    Reply stream_chat(const std::string& model, const json& messages, const json& tools);

private:
    std::string base_url_, api_key_;
};
