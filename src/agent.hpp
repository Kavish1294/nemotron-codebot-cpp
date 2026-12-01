#pragma once

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.hpp"
#include "llm.hpp"
#include "tools.hpp"

// Raised when a message is sent while an action awaits approval, or vice versa.
struct AgentBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Rough: ~4 characters per token. Good enough for trimming decisions.
size_t estimate_tokens(const json& messages);

// Conversation engine shared by the terminal client and the REST API.
//
// A turn alternates model calls and tool calls until the model stops calling
// tools. A tool that changes files or runs a command pauses the turn: the step
// returns a "needs_approval" event, and resolve() continues the turn once the
// user approves or declines.
class Agent {
public:
    using Complete = std::function<Reply(const json& messages, const json& tools)>;
    // Told about "trimmed", "tool_call" and "tool_result" as they happen.
    using OnEvent = std::function<void(const std::string& kind, const json& data)>;

    Agent(Complete complete, Toolbox toolbox, size_t budget, OnEvent on_event = nullptr);

    // Start a turn with a user message. Returns an event:
    //   {"status": "done", "reply": ..., "steps": [...]} or
    //   {"status": "needs_approval", "action": {...}, "steps": [...]}
    json send(const std::string& text);

    // Approve or decline the pending action and continue the turn.
    json resolve(bool approved);

    void reset();

    json messages;
    const Toolbox& toolbox() const { return toolbox_; }
    const Pending* pending() const { return pending_ ? &pending_->second : nullptr; }

private:
    json run(json steps);
    json advance(json& steps);
    void add_result(const ToolCall& call, const std::string& result);
    void rollback();

    Complete complete_;
    Toolbox toolbox_;
    size_t budget_;
    OnEvent on_event_;
    json system_;
    std::optional<std::pair<ToolCall, Pending>> pending_;
    std::vector<ToolCall> queue_;  // tool calls from the last reply not yet run
    bool in_turn_ = false;
    int rounds_ = 0;
};
