#include "agent.hpp"

namespace {

constexpr int MAX_TOOL_ROUNDS = 25;
const char* SYSTEM_PROMPT =
    "You are an expert software engineer and coding assistant working in the project at {root}. Use the tools to "
    "explore the code before answering questions about it, and to make changes the user asks for: prefer small "
    "edit_file changes over rewriting whole files, and run tests when that helps confirm a change. Write correct, "
    "idiomatic code. Be concise.";

json parse_args(const std::string& raw) {
    json j = json::parse(raw.empty() ? "{}" : raw, nullptr, false);
    return j.is_discarded() ? json(raw) : j;
}

// Drop the oldest whole turns until the prompt fits the budget. A turn starts
// at a user message, so an assistant tool call is never separated from its
// tool results. The system prompt and the current turn are always kept.
int trim_history(json& messages, size_t budget) {
    int dropped = 0;
    while (estimate_tokens(messages) > budget) {
        std::vector<size_t> starts;
        for (size_t i = 0; i < messages.size(); ++i)
            if (messages[i]["role"] == "user") starts.push_back(i);
        if (starts.size() < 2) break;
        messages.erase(messages.begin() + starts[0], messages.begin() + starts[1]);
        ++dropped;
    }
    return dropped;
}

}  // namespace

size_t estimate_tokens(const json& messages) {
    return messages.dump().size() / 4;
}

Agent::Agent(Complete complete, Toolbox toolbox, size_t budget, OnEvent on_event)
    : complete_(std::move(complete)),
      toolbox_(std::move(toolbox)),
      budget_(budget),
      on_event_(on_event ? std::move(on_event) : [](const std::string&, const json&) {}) {
    std::string text = SYSTEM_PROMPT;
    text.replace(text.find("{root}"), 6, toolbox_.root().string());
    system_ = {{"role", "system"}, {"content", text}};
    reset();
}

void Agent::reset() {
    messages = json::array({system_});
    pending_.reset();
    queue_.clear();
    in_turn_ = false;
    rounds_ = 0;
}

json Agent::send(const std::string& text) {
    if (pending_) throw AgentBusy("an action is waiting for approval");
    messages.push_back({{"role", "user"}, {"content", text}});
    in_turn_ = true;
    rounds_ = 0;
    return run(json::array());
}

json Agent::resolve(bool approved) {
    if (!pending_) throw AgentBusy("no action is waiting for approval");
    auto [call, action] = std::move(*pending_);
    pending_.reset();
    std::string result = "The user declined this action. Ask them what they want instead.";
    if (approved) {
        try {
            result = action.apply();
        } catch (...) {  // e.g. Ctrl-C during a command
            rollback();
            throw;
        }
    }
    add_result(call, result);
    json steps = json::array(
        {{{"tool", call.name}, {"arguments", action.arguments}, {"approved", approved}, {"result", result}}});
    return run(std::move(steps));
}

void Agent::add_result(const ToolCall& call, const std::string& result) {
    on_event_("tool_result", {{"name", call.name}, {"result", result}});
    messages.push_back({{"role", "tool"}, {"tool_call_id", call.id}, {"content", result}});
}

json Agent::run(json steps) {
    try {
        return advance(steps);
    } catch (...) {
        rollback();
        throw;
    }
}

json Agent::advance(json& steps) {
    while (true) {
        while (!queue_.empty()) {
            ToolCall call = queue_.front();
            queue_.erase(queue_.begin());
            on_event_("tool_call", {{"name", call.name}, {"arguments", call.arguments}});
            ToolOutcome out = toolbox_.prepare(call.name, call.arguments);
            if (auto* p = std::get_if<Pending>(&out)) {
                json action = p->to_json();
                pending_.emplace(call, std::move(*p));
                return {{"status", "needs_approval"}, {"action", action}, {"steps", steps}};
            }
            const std::string& result = std::get<std::string>(out);
            add_result(call, result);
            steps.push_back({{"tool", call.name}, {"arguments", parse_args(call.arguments)}, {"result", result}});
        }

        if (rounds_ >= MAX_TOOL_ROUNDS) {
            in_turn_ = false;
            return {{"status", "done"},
                    {"reply", ""},
                    {"steps", steps},
                    {"note", "stopped after " + std::to_string(MAX_TOOL_ROUNDS) + " tool rounds"}};
        }
        ++rounds_;
        if (int dropped = trim_history(messages, budget_)) on_event_("trimmed", dropped);
        Reply reply = complete_(messages, Toolbox::schemas());
        json msg = {{"role", "assistant"}, {"content", reply.content}};
        if (!reply.tool_calls.empty()) {
            msg["tool_calls"] = json::array();
            for (const auto& c : reply.tool_calls)
                msg["tool_calls"].push_back(
                    {{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
        }
        messages.push_back(msg);
        if (reply.tool_calls.empty()) {
            in_turn_ = false;
            return {{"status", "done"}, {"reply", reply.content}, {"steps", steps}};
        }
        queue_ = reply.tool_calls;
    }
}

// Remove the unfinished turn: everything from its user message on. Trimming
// may have shifted indices, but the current turn is always the last user
// message (tool results have role "tool").
void Agent::rollback() {
    pending_.reset();
    queue_.clear();
    if (!in_turn_) return;
    for (size_t i = messages.size(); i-- > 0;) {
        if (messages[i]["role"] == "user") {
            messages.erase(messages.begin() + i, messages.end());
            break;
        }
    }
    in_turn_ = false;
}
