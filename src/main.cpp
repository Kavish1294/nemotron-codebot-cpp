// Terminal code assistant backed by a vLLM-served model (Nemotron 3 Ultra or Gemma 4 31B).
//
// The model can list, read and search files in a project folder, and propose
// edits or shell commands, which you approve before they happen.
//
// Usage:
//   export VLLM_URL=http://<gpu-host>:8000/v1   # default: http://localhost:8000/v1
//   ./build/codebot [project_dir]               # default project_dir: current directory
//   MODEL=gemma-4-31b ./build/codebot           # pick a served model explicitly
//
// Commands inside the chat:
//   /add <path>   attach a file's contents to the conversation
//   /save <path>  write the last code block from the reply to a file
//   /context      show how much of the context budget is in use
//   /clear        reset the conversation
//   /exit         quit

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include <curl/curl.h>
#include <signal.h>

#include "llm.hpp"
#include "tools.hpp"

namespace fs = std::filesystem;

std::atomic<bool> g_interrupted{false};

bool read_line(std::string& out) {
    if (std::getline(std::cin, out)) return true;
    if (g_interrupted) {  // Ctrl-C interrupted the read; stdin itself is still usable
        g_interrupted = false;
        std::cin.clear();
        clearerr(stdin);
    }
    return false;
}

namespace {

constexpr int MAX_TOOL_ROUNDS = 25;
const char* SYSTEM_PROMPT =
    "You are an expert software engineer and coding assistant working in the project at {root}. Use the tools to "
    "explore the code before answering questions about it, and to make changes the user asks for: prefer small "
    "edit_file changes over rewriting whole files, and run tests when that helps confirm a change. Write correct, "
    "idiomatic code. Be concise.";

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

// Rough: ~4 characters per token. Good enough for trimming decisions.
size_t estimate_tokens(const json& messages) {
    return messages.dump().size() / 4;
}

// Drop the oldest whole turns until the prompt fits the budget. A turn starts
// at a user message, so an assistant tool call is never separated from its
// tool results. The system prompt and the current turn are always kept.
void trim_history(json& messages, size_t budget) {
    int dropped = 0;
    while (estimate_tokens(messages) > budget) {
        std::vector<size_t> starts;
        for (size_t i = 0; i < messages.size(); ++i)
            if (messages[i]["role"] == "user") starts.push_back(i);
        if (starts.size() < 2) break;
        messages.erase(messages.begin() + starts[0], messages.begin() + starts[1]);
        ++dropped;
    }
    if (dropped)
        std::cout << DIM << "[dropped " << dropped << " old turn(s) to stay under " << budget << " tokens]" << RESET
                  << "\n";
}

// Let the model answer, running any tools it calls, until it stops calling tools.
std::string run_turn(LlmClient& llm, const std::string& model, json& messages, Toolbox& toolbox, size_t budget) {
    std::string content;
    for (int round = 0; round < MAX_TOOL_ROUNDS; ++round) {
        trim_history(messages, budget);
        Reply reply = llm.stream_chat(model, messages, Toolbox::schemas());
        content = reply.content;
        json msg = {{"role", "assistant"}, {"content", reply.content}};
        if (!reply.tool_calls.empty()) {
            msg["tool_calls"] = json::array();
            for (const auto& c : reply.tool_calls)
                msg["tool_calls"].push_back(
                    {{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
        }
        messages.push_back(msg);
        if (reply.tool_calls.empty()) return content;
        for (const auto& c : reply.tool_calls) {
            std::cout << DIM << "-> " << c.name << "(" << c.arguments << ")" << RESET << "\n";
            std::string result = toolbox.run(c.name, c.arguments);
            messages.push_back({{"role", "tool"}, {"tool_call_id", c.id}, {"content", result}});
        }
    }
    std::cout << "Stopped after " << MAX_TOOL_ROUNDS << " tool rounds.\n";
    return content;
}

std::string last_code_block(const std::string& text) {
    std::string last;
    size_t pos = 0;
    while ((pos = text.find("```", pos)) != std::string::npos) {
        size_t body = text.find('\n', pos);
        if (body == std::string::npos) break;
        size_t close = text.find("```", body + 1);
        if (close == std::string::npos) break;
        last = text.substr(body + 1, close - body - 1);
        pos = close + 3;
    }
    return last;
}

std::string trim(std::string s) {
    s.erase(0, s.find_first_not_of(" \t\r\n"));
    s.erase(s.find_last_not_of(" \t\r\n") + 1);
    return s;
}

fs::path expand_user(const std::string& p) {
    if (p.rfind("~/", 0) == 0) return fs::path(env_or("HOME", "")) / p.substr(2);
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    // No SA_RESTART: Ctrl-C interrupts a blocking read instead of being ignored.
    struct sigaction sa {};
    sa.sa_handler = [](int) { g_interrupted = true; };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    fs::path root = argc > 1 ? fs::path(argv[1]) : fs::current_path();
    if (!fs::is_directory(root)) {
        std::cerr << root << " is not a directory\n";
        return 1;
    }
    Toolbox toolbox(root);
    root = fs::canonical(root);

    std::string base_url = env_or("VLLM_URL", "http://localhost:8000/v1");
    size_t budget = std::stoul(env_or("CONTEXT_BUDGET", "24000"));
    LlmClient llm(base_url, env_or("VLLM_API_KEY", "EMPTY"));

    std::string model = env_or("MODEL", "");
    if (model.empty()) {
        try {
            model = llm.first_model();
        } catch (const std::exception& e) {
            std::cerr << "Could not reach vLLM at " << base_url << ": " << e.what() << "\n";
            return 1;
        }
    }

    std::string system_text = SYSTEM_PROMPT;
    system_text.replace(system_text.find("{root}"), 6, root.string());
    const json system = {{"role", "system"}, {"content", system_text}};
    json messages = json::array({system});
    std::string last_reply;
    std::cout << "Code bot (" << model << " @ " << base_url << "), project: " << root.string()
              << ". /exit to quit.\n";

    while (true) {
        std::cout << "\n> " << std::flush;
        std::string line;
        if (!read_line(line)) {
            std::cout << "\n";
            break;
        }
        std::string user = trim(line);
        if (user.empty()) continue;

        if (user == "/exit") break;
        if (user == "/clear") {
            messages = json::array({system});
            std::cout << "Conversation cleared.\n";
            continue;
        }
        if (user == "/context") {
            std::cout << "~" << estimate_tokens(messages) << " / " << budget << " tokens\n";
            continue;
        }
        if (user.rfind("/add ", 0) == 0) {
            fs::path path = expand_user(trim(user.substr(5)));
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                std::cout << "Could not read " << path.string() << "\n";
                continue;
            }
            std::ostringstream ss;
            ss << in.rdbuf();
            std::string name = path.filename().string();
            messages.push_back(
                {{"role", "user"}, {"content", "Here is the file `" + name + "`:\n```\n" + ss.str() + "\n```"}});
            messages.push_back({{"role", "assistant"}, {"content", "Got `" + name + "`."}});
            std::cout << "Attached " << path.string() << " (" << ss.str().size() << " chars).\n";
            continue;
        }
        if (user.rfind("/save ", 0) == 0) {
            std::string code = last_code_block(last_reply);
            if (code.empty()) {
                std::cout << "No code block in the last reply.\n";
                continue;
            }
            fs::path path = expand_user(trim(user.substr(6)));
            std::ofstream(path, std::ios::binary) << code;
            std::cout << "Wrote " << path.string() << ".\n";
            continue;
        }

        size_t turn_start = messages.size();
        messages.push_back({{"role", "user"}, {"content", user}});
        auto rollback = [&] {
            // trim_history may have dropped earlier turns, shifting indices; the
            // unfinished turn starts at the last user message.
            size_t start = turn_start;
            for (size_t i = messages.size(); i-- > 0;)
                if (messages[i]["role"] == "user") {
                    start = i;
                    break;
                }
            messages.erase(messages.begin() + start, messages.end());
        };
        try {
            last_reply = run_turn(llm, model, messages, toolbox, budget);
        } catch (const Interrupted&) {
            g_interrupted = false;
            rollback();
            std::cout << "\nInterrupted.\n";
        } catch (const std::exception& e) {
            rollback();
            std::cerr << "Request failed: " << e.what() << "\n";
        }
    }
    curl_global_cleanup();
    return 0;
}
