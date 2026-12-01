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

#include "agent.hpp"

namespace fs = std::filesystem;

namespace {

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

// Read a line from stdin. Returns false on EOF or Ctrl-C (and clears the interrupt).
bool read_line(std::string& out) {
    if (std::getline(std::cin, out)) return true;
    if (g_interrupted) {  // Ctrl-C interrupted the read; stdin itself is still usable
        g_interrupted = false;
        std::cin.clear();
        clearerr(stdin);
    }
    return false;
}

bool confirm(const std::string& prompt) {
    std::cout << prompt << " [y/N] " << std::flush;
    std::string answer;
    if (!read_line(answer)) {
        std::cout << "\n";
        return false;
    }
    return answer == "y" || answer == "Y" || answer == "yes";
}

void print_diff(const std::string& diff) {
    std::istringstream in(diff);
    for (std::string line; std::getline(in, line);) {
        const char* color = line.rfind("+++", 0) == 0 || line.rfind("---", 0) == 0 ? BOLD
                            : line.rfind('+', 0) == 0                                ? GREEN
                            : line.rfind('-', 0) == 0                                ? RED
                                                                                     : "";
        std::cout << color << line << (*color ? RESET : "") << "\n";
    }
}

bool ask_approval(const json& action) {
    if (action["tool"] == "run_command") {
        std::cout << "\nThe model wants to run:\n  $ " << action["preview"].get<std::string>() << "\n";
        return confirm("Run it?");
    }
    std::cout << "\nProposed change:\n";
    print_diff(action["preview"]);
    return confirm(action["question"]);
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

    auto on_event = [budget](const std::string& kind, const json& data) {
        if (kind == "tool_call") {
            std::cout << DIM << "-> " << data["name"].get<std::string>() << "("
                      << data["arguments"].get<std::string>() << ")" << RESET << "\n";
        } else if (kind == "tool_result" && data["name"] == "run_command") {
            const std::string result = data["result"];
            if (result.rfind("The user declined", 0) != 0) std::cout << truncate(result, 2000) << "\n";
        } else if (kind == "trimmed") {
            std::cout << DIM << "[dropped " << data.get<int>() << " old turn(s) to stay under " << budget
                      << " tokens]" << RESET << "\n";
        }
    };
    Agent agent([&](const json& messages, const json& tools) { return llm.stream_chat(model, messages, tools); },
                Toolbox(root), budget, on_event);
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
            agent.reset();
            std::cout << "Conversation cleared.\n";
            continue;
        }
        if (user == "/context") {
            std::cout << "~" << estimate_tokens(agent.messages) << " / " << budget << " tokens\n";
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
            agent.messages.push_back(
                {{"role", "user"}, {"content", "Here is the file `" + name + "`:\n```\n" + ss.str() + "\n```"}});
            agent.messages.push_back({{"role", "assistant"}, {"content", "Got `" + name + "`."}});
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

        try {
            json event = agent.send(user);
            while (event["status"] == "needs_approval") event = agent.resolve(ask_approval(event["action"]));
            if (event.contains("note")) std::cout << event["note"].get<std::string>() << "\n";
            last_reply = event["reply"];
        } catch (const Interrupted&) {
            g_interrupted = false;
            std::cout << "\nInterrupted.\n";
        } catch (const std::exception& e) {
            std::cerr << "Request failed: " << e.what() << "\n";
        }
    }
    curl_global_cleanup();
    return 0;
}
