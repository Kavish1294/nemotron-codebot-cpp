// Measure the code bot on a fixed task suite: task success rate and time per turn.
//
// Each task in bench/tasks/<name>/ is a small project (repo/), a request
// (task.json) and a hidden check (check.py). For every task the bench copies the
// project to a temp folder, sends the request as one user turn, approves every
// edit and command the model proposes, then runs `python3 check.py` in that
// folder. The check passes when it exits 0; it can read the bot's final reply
// from the file named by BENCH_REPLY_FILE.
//
// Usage:
//   export VLLM_URL=http://<gpu-host>:8000/v1
//   ./build/codebot-bench                          # all tasks once
//   ./build/codebot-bench --repeat 3 --out results.json
//   ./build/codebot-bench fix-median add-cli-flag  # just these tasks
//   ./build/codebot-bench --tasks-dir path/to/tasks

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <thread>

#include <curl/curl.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include "agent.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int CHECK_TIMEOUT = 60;

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double round3(double x) { return std::round(x * 1000) / 1000; }

std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

fs::path make_temp_dir(const std::string& prefix) {
    std::string tmpl = (fs::temp_directory_path() / (prefix + "XXXXXX")).string();
    if (!mkdtemp(tmpl.data())) throw std::runtime_error("mkdtemp failed");
    return tmpl;
}

// Run python3 check.py in work with a timeout. Returns {passed, output tail}.
std::pair<bool, std::string> run_check(const fs::path& task_dir, const fs::path& work, const std::string& reply) {
    fs::path scratch = make_temp_dir("bench-check-");
    fs::path reply_file = scratch / "reply.txt", log_file = scratch / "output.txt";
    std::ofstream(reply_file, std::ios::binary) << reply;
    std::string check = (task_dir / "check.py").string();

    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
        setpgid(0, 0);  // own process group so a timeout can kill the whole tree
        int log = open(log_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        int devnull = open("/dev/null", O_RDONLY);
        dup2(devnull, STDIN_FILENO);
        dup2(log, STDOUT_FILENO);
        dup2(log, STDERR_FILENO);
        if (chdir(work.c_str()) != 0) _exit(127);
        setenv("BENCH_REPLY_FILE", reply_file.c_str(), 1);
        execlp("python3", "python3", check.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    auto deadline = Clock::now() + std::chrono::seconds(CHECK_TIMEOUT);
    int status = 0;
    bool timed_out = false;
    while (waitpid(pid, &status, WNOHANG) == 0) {
        if (Clock::now() > deadline) {
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
            timed_out = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::string output = read_text(log_file);
    fs::remove_all(scratch);
    if (timed_out) return {false, "check timed out after " + std::to_string(CHECK_TIMEOUT) + "s"};
    if (output.size() > 500) output = output.substr(output.size() - 500);
    while (!output.empty() && std::isspace(static_cast<unsigned char>(output.back()))) output.pop_back();
    return {WIFEXITED(status) && WEXITSTATUS(status) == 0, output};
}

json run_task(const fs::path& task_dir, LlmClient& llm, const std::string& model, size_t budget) {
    json spec = json::parse(read_text(task_dir / "task.json"));
    int model_calls = 0, tool_calls = 0, approvals = 0;
    double model_seconds = 0;

    auto complete = [&](const json& messages, const json& tools) {
        auto t = Clock::now();
        struct Count {
            int& calls;
            double& secs;
            Clock::time_point t;
            ~Count() { ++calls, secs += seconds_since(t); }
        } count{model_calls, model_seconds, t};
        return llm.complete(model, messages, tools);
    };
    auto on_event = [&](const std::string& kind, const json&) { tool_calls += kind == "tool_call"; };

    json result = {{"task", task_dir.filename().string()}};
    fs::path tmp = make_temp_dir("bench-" + task_dir.filename().string() + "-");
    fs::path work = tmp / "repo";
    fs::copy(task_dir / "repo", work, fs::copy_options::recursive);

    std::string reply, error;
    auto start = Clock::now();
    try {
        Agent agent(complete, Toolbox(fs::canonical(work)), budget, on_event);
        json event = agent.send(spec.at("prompt").get<std::string>());
        while (event["status"] == "needs_approval") {
            ++approvals;
            event = agent.resolve(true);
        }
        reply = event["reply"];
        if (event.contains("note")) error = event["note"];
    } catch (const std::exception& e) {  // model server down, bad response, ...
        error = e.what();
    }
    result["turn_seconds"] = round3(seconds_since(start));
    auto [passed, check_output] = run_check(task_dir, work, reply);
    fs::remove_all(tmp);

    result["passed"] = passed;
    result["model_calls"] = model_calls;
    result["model_seconds"] = round3(model_seconds);
    result["tool_calls"] = tool_calls;
    result["approvals"] = approvals;
    if (!error.empty()) result["error"] = error;
    if (!passed) result["check_output"] = check_output;
    return result;
}

json summarize(const json& runs) {
    std::vector<double> turns;
    int passed = 0, calls = 0;
    double model_seconds = 0;
    for (const json& r : runs) {
        turns.push_back(r["turn_seconds"]);
        passed += r["passed"].get<bool>();
        calls += r["model_calls"].get<int>();
        model_seconds += r["model_seconds"].get<double>();
    }
    std::sort(turns.begin(), turns.end());
    size_t n = turns.size();
    double median = n % 2 ? turns[n / 2] : (turns[n / 2 - 1] + turns[n / 2]) / 2;
    return {
        {"tasks_run", n},
        {"passed", passed},
        {"success_rate", round3(double(passed) / n)},
        {"turn_seconds_mean", round3(std::accumulate(turns.begin(), turns.end(), 0.0) / n)},
        {"turn_seconds_median", round3(median)},
        {"turn_seconds_max", round3(turns.back())},
        {"model_calls_per_turn", std::round(100.0 * calls / n) / 100},
        {"seconds_per_model_call", calls ? json(round3(model_seconds / calls)) : json(nullptr)},
    };
}

std::string utc_now() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S+00:00", std::gmtime(&t));
    return buf;
}

int usage(const char* argv0) {
    std::cerr << "usage: " << argv0 << " [--repeat N] [--out FILE] [--tasks-dir DIR] [task ...]\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    // Ctrl-C aborts the current model request (see llm.cpp) and stops the run.
    struct sigaction sa {};
    sa.sa_handler = [](int) { g_interrupted = true; };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    int repeat = 1;
    std::string out;
    fs::path tasks_dir = "bench/tasks";
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--repeat" || a == "--out" || a == "--tasks-dir") && i + 1 >= argc) return usage(argv[0]);
        if (a == "--repeat") {
            repeat = std::atoi(argv[++i]);
            if (repeat < 1) return usage(argv[0]);
        } else if (a == "--out") {
            out = argv[++i];
        } else if (a == "--tasks-dir") {
            tasks_dir = argv[++i];
        } else if (a == "-h" || a == "--help" || a.rfind("--", 0) == 0) {
            return usage(argv[0]);
        } else {
            names.push_back(a);
        }
    }
    if (!fs::is_directory(tasks_dir)) {
        std::cerr << tasks_dir << " not found; run from the repo root or pass --tasks-dir\n";
        return 1;
    }
    tasks_dir = fs::canonical(tasks_dir);
    if (names.empty()) {
        for (const auto& e : fs::directory_iterator(tasks_dir))
            if (fs::exists(e.path() / "task.json")) names.push_back(e.path().filename().string());
        std::sort(names.begin(), names.end());
    }
    for (const auto& n : names) {
        if (!fs::exists(tasks_dir / n / "task.json")) {
            std::cerr << "unknown task: " << n << "\n";
            return 1;
        }
    }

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
    std::cout << "Benchmarking " << model << " @ " << base_url << ": " << names.size() << " task(s) x " << repeat
              << "\n\n";

    json runs = json::array();
    for (int i = 0; i < repeat && !g_interrupted; ++i) {
        for (const auto& name : names) {
            if (g_interrupted) break;
            json r = run_task(tasks_dir / name, llm, model, budget);
            r["run"] = i + 1;
            runs.push_back(r);
            std::cout << (r["passed"].get<bool>() ? "PASS" : "FAIL") << "  " << std::left << std::setw(20) << name
                      << std::right << std::fixed << std::setprecision(1) << std::setw(7)
                      << r["turn_seconds"].get<double>() << "s  " << std::setw(2) << r["model_calls"].get<int>()
                      << " model calls  " << std::setw(2) << r["tool_calls"].get<int>() << " tool calls"
                      << (r.contains("error") ? "  (" + r["error"].get<std::string>() + ")" : "") << "\n";
        }
    }
    if (runs.empty()) return 1;

    json s = summarize(runs);
    std::cout << std::fixed << std::setprecision(1) << "\nSuccess rate: " << s["passed"].get<int>() << "/"
              << s["tasks_run"].get<int>() << " (" << std::setprecision(0) << s["success_rate"].get<double>() * 100
              << "%)\n"
              << std::setprecision(1) << "Time per turn: mean " << s["turn_seconds_mean"].get<double>() << "s, median "
              << s["turn_seconds_median"].get<double>() << "s, max " << s["turn_seconds_max"].get<double>() << "s\n";
    if (!s["seconds_per_model_call"].is_null())
        std::cout << "Model calls per turn: " << std::setprecision(2) << s["model_calls_per_turn"].get<double>()
                  << ", " << s["seconds_per_model_call"].get<double>() << "s per call\n";

    if (!out.empty()) {
        json report = {{"bot", "cpp"},    {"model", model},   {"url", base_url},
                       {"date", utc_now()}, {"summary", s}, {"runs", runs}};
        std::ofstream(out) << report.dump(2) << "\n";
        std::cout << "Wrote " << out << "\n";
    }
    curl_global_cleanup();
    return 0;
}
