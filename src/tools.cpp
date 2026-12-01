#include "tools.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <fcntl.h>
#include <fnmatch.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

constexpr size_t MAX_OUTPUT_CHARS = 20000;
constexpr size_t MAX_LIST_ENTRIES = 500;
constexpr size_t MAX_SEARCH_HITS = 200;
constexpr int COMMAND_TIMEOUT = 120;
const std::set<std::string> SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv",
                                         ".mypy_cache", ".pytest_cache", "dist", "build"};

struct ToolError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string run_shell(const std::string& command, const fs::path& root);

json fn(const char* name, const char* description, json properties, json required = json::array()) {
    return {{"type", "function"},
            {"function",
             {{"name", name},
              {"description", description},
              {"parameters", {{"type", "object"}, {"properties", properties}, {"required", required}}}}}};
}

std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw ToolError("cannot read " + p.string() + ": " + std::strerror(errno));
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
}

std::string opt_str(const json& args, const char* key, const std::string& fallback = "") {
    return args.contains(key) && args[key].is_string() ? args[key].get<std::string>() : fallback;
}

long opt_int(const json& args, const char* key, long fallback) {
    return args.contains(key) && args[key].is_number() ? args[key].get<long>() : fallback;
}

// Line diff via LCS on the region between the common prefix and suffix,
// returned as unified-diff hunks with 3 lines of context.
std::string make_diff(const std::string& rel, const std::string& old_text, const std::string& new_text) {
    auto a = split_lines(old_text), b = split_lines(new_text);
    size_t pre = 0;
    while (pre < a.size() && pre < b.size() && a[pre] == b[pre]) ++pre;
    size_t suf = 0;
    while (suf < a.size() - pre && suf < b.size() - pre && a[a.size() - 1 - suf] == b[b.size() - 1 - suf]) ++suf;

    struct Op {
        char kind;
        std::string text;
    };
    std::vector<Op> ops;
    for (size_t i = 0; i < pre; ++i) ops.push_back({' ', a[i]});
    size_t n = a.size() - pre - suf, m = b.size() - pre - suf;
    if (n * m <= 4'000'000) {
        std::vector<std::vector<int>> lcs(n + 1, std::vector<int>(m + 1, 0));
        for (size_t i = n; i-- > 0;)
            for (size_t j = m; j-- > 0;)
                lcs[i][j] = a[pre + i] == b[pre + j] ? lcs[i + 1][j + 1] + 1 : std::max(lcs[i + 1][j], lcs[i][j + 1]);
        size_t i = 0, j = 0;
        while (i < n || j < m) {
            if (i < n && j < m && a[pre + i] == b[pre + j]) {
                ops.push_back({' ', a[pre + i++]});
                ++j;
            } else if (i < n && (j == m || lcs[i + 1][j] >= lcs[i][j + 1])) {
                ops.push_back({'-', a[pre + i++]});
            } else {
                ops.push_back({'+', b[pre + j++]});
            }
        }
    } else {  // too big for a table: show the changed region as removed then added
        for (size_t i = 0; i < n; ++i) ops.push_back({'-', a[pre + i]});
        for (size_t j = 0; j < m; ++j) ops.push_back({'+', b[pre + j]});
    }
    for (size_t i = a.size() - suf; i < a.size(); ++i) ops.push_back({' ', a[i]});

    std::ostringstream out;
    out << "--- a/" << rel << "\n+++ b/" << rel << "\n";
    // Line numbers where each op sits in the old and new file.
    std::vector<size_t> old_no(ops.size()), new_no(ops.size());
    for (size_t k = 0, o = 1, nw = 1; k < ops.size(); ++k) {
        old_no[k] = o;
        new_no[k] = nw;
        if (ops[k].kind != '+') ++o;
        if (ops[k].kind != '-') ++nw;
    }
    size_t k = 0;
    while (k < ops.size()) {
        if (ops[k].kind == ' ') {
            ++k;
            continue;
        }
        size_t start = k >= 3 ? k - 3 : 0, last = k, j = k;
        for (; j < ops.size(); ++j) {
            if (ops[j].kind != ' ') last = j;
            else if (j - last > 6) break;
        }
        size_t stop = std::min(ops.size(), last + 4);
        size_t old_count = 0, new_count = 0;
        for (size_t x = start; x < stop; ++x) {
            if (ops[x].kind != '+') ++old_count;
            if (ops[x].kind != '-') ++new_count;
        }
        out << "@@ -" << old_no[start] << "," << old_count << " +" << new_no[start] << "," << new_count
                  << " @@\n";
        for (size_t x = start; x < stop; ++x) out << ops[x].kind << ops[x].text << "\n";
        k = stop;
    }
    return out.str();
}

}  // namespace

Toolbox::Toolbox(const fs::path& root) : root_(fs::canonical(root)) {}

json Toolbox::schemas() {
    json str = {{"type", "string"}};
    return json::array({
        fn("list_files",
           "List files under a directory in the project, recursively. Skips .git, node_modules, virtualenvs and "
           "build output.",
           {{"path", {{"type", "string"}, {"description", "Directory relative to the project root. Default: '.'"}}},
            {"pattern", {{"type", "string"}, {"description", "Optional glob on the file name, e.g. '*.cpp'"}}}}),
        fn("read_file", "Read a text file with line numbers. Use start_line/end_line for large files.",
           {{"path", str},
            {"start_line", {{"type", "integer"}, {"description", "1-indexed, inclusive"}}},
            {"end_line", {{"type", "integer"}, {"description", "1-indexed, inclusive"}}}},
           {"path"}),
        fn("search", "Search file contents with a regular expression. Returns path:line: text for each match.",
           {{"pattern", {{"type", "string"}, {"description", "ECMAScript regular expression"}}},
            {"path", {{"type", "string"}, {"description", "Directory to search. Default: '.'"}}},
            {"glob", {{"type", "string"}, {"description", "Optional glob on the file name, e.g. '*.cpp'"}}}},
           {"pattern"}),
        fn("edit_file",
           "Replace an exact snippet in a file. old_str must appear exactly once; include enough surrounding lines "
           "to make it unique. The user must approve the change.",
           {{"path", str}, {"old_str", str}, {"new_str", str}}, {"path", "old_str", "new_str"}),
        fn("write_file",
           "Create a file or overwrite it entirely. Prefer edit_file for changes to existing files. The user must "
           "approve the change.",
           {{"path", str}, {"content", str}}, {"path", "content"}),
        fn("run_command",
           "Run a shell command in the project root, e.g. tests or a build. Times out after 120s. The user must "
           "approve it.",
           {{"command", str}}, {"command"}),
    });
}

fs::path Toolbox::resolve(const std::string& path) const {
    fs::path p = fs::weakly_canonical(root_ / (path.empty() ? "." : path));
    fs::path r = p.lexically_relative(root_);
    if (r.empty() || *r.begin() == "..") throw ToolError(path + " is outside the project root " + root_.string());
    return p;
}

std::string Toolbox::rel(const fs::path& p) const {
    return p.lexically_relative(root_).string();
}

json Pending::to_json() const {
    return {{"tool", tool}, {"arguments", arguments}, {"question", question}, {"preview", preview}};
}

ToolOutcome Toolbox::prepare(const std::string& name, const std::string& raw_args) {
    json args = json::parse(raw_args.empty() ? "{}" : raw_args, nullptr, false);
    if (args.is_discarded() || !args.is_object()) return std::string("Error: arguments were not a valid JSON object");
    try {
        std::string out;
        if (name == "list_files") out = list_files(args);
        else if (name == "read_file") out = read_file(args);
        else if (name == "search") out = search(args);
        else if (name == "edit_file" || name == "write_file" || name == "run_command") {
            Pending p = name == "edit_file" ? edit_file(args) : name == "write_file" ? write_file(args) : run_command(args);
            p.tool = name;
            p.arguments = args;
            // Errors while applying become a result string, like errors anywhere else.
            p.apply = [apply = std::move(p.apply)]() -> std::string {
                try {
                    return truncate(apply(), MAX_OUTPUT_CHARS);
                } catch (const Interrupted&) {
                    throw;
                } catch (const std::exception& e) {
                    return std::string("Error: ") + e.what();
                }
            };
            return p;
        } else return "Error: unknown tool " + name;
        return truncate(out, MAX_OUTPUT_CHARS);
    } catch (const json::exception& e) {
        return "Error: bad arguments for " + name + ": " + e.what();
    } catch (const Interrupted&) {
        throw;
    } catch (const std::exception& e) {
        return std::string("Error: ") + e.what();
    }
}

namespace {

// Files under base, sorted, skipping SKIP_DIRS and filtered by an optional glob.
std::vector<fs::path> walk(const fs::path& base, const std::string& pattern) {
    std::vector<fs::path> files;
    auto it = fs::recursive_directory_iterator(base, fs::directory_options::skip_permission_denied);
    for (auto end = fs::recursive_directory_iterator(); it != end; ++it) {
        const auto name = it->path().filename().string();
        if (it->is_directory() && SKIP_DIRS.count(name)) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file() && (pattern.empty() || fnmatch(pattern.c_str(), name.c_str(), 0) == 0))
            files.push_back(it->path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

}  // namespace

std::string Toolbox::list_files(const json& args) {
    std::string path = opt_str(args, "path", ".");
    fs::path base = resolve(path);
    if (!fs::is_directory(base)) throw ToolError(path + " is not a directory");
    std::string out;
    size_t count = 0;
    for (const auto& p : walk(base, opt_str(args, "pattern"))) {
        if (count++ == MAX_LIST_ENTRIES) {
            out += "... [stopped at " + std::to_string(MAX_LIST_ENTRIES) + " entries]\n";
            break;
        }
        out += rel(p) + "\n";
    }
    return out.empty() ? "(no files)" : out;
}

std::string Toolbox::read_file(const json& args) {
    fs::path p = resolve(args.at("path").get<std::string>());
    auto lines = split_lines(read_text(p));
    long total = static_cast<long>(lines.size());
    long start = std::max(1L, opt_int(args, "start_line", 1));
    long end = std::min(total, opt_int(args, "end_line", total));
    std::ostringstream out;
    out << rel(p) << " (lines " << start << "-" << end << " of " << total << ")\n";
    for (long i = start; i <= end; ++i) out << std::setw(5) << i << "  " << lines[i - 1] << "\n";
    return out.str();
}

std::string Toolbox::search(const json& args) {
    std::regex re;
    try {
        re = std::regex(args.at("pattern").get<std::string>());
    } catch (const std::regex_error& e) {
        throw ToolError(std::string("invalid regex: ") + e.what());
    }
    std::string out;
    size_t hits = 0;
    for (const auto& p : walk(resolve(opt_str(args, "path", ".")), opt_str(args, "glob"))) {
        std::string text;
        try {
            text = read_text(p);
        } catch (const ToolError&) {
            continue;
        }
        if (text.find('\0') != std::string::npos) continue;  // binary
        auto lines = split_lines(text);
        for (size_t n = 0; n < lines.size(); ++n) {
            if (!std::regex_search(lines[n], re)) continue;
            std::string line = lines[n];
            line.erase(0, line.find_first_not_of(" \t"));
            out += rel(p) + ":" + std::to_string(n + 1) + ": " + line.substr(0, 200) + "\n";
            if (++hits == MAX_SEARCH_HITS)
                return out + "... [stopped at " + std::to_string(MAX_SEARCH_HITS) + " matches]";
        }
    }
    return out.empty() ? "(no matches)" : out;
}

Pending Toolbox::edit_file(const json& args) {
    std::string path = args.at("path");
    std::string old_str = args.at("old_str"), new_str = args.at("new_str");
    if (old_str.empty()) throw ToolError("old_str must not be empty");
    fs::path p = resolve(path);
    std::string text = read_text(p);
    size_t count = 0, first = std::string::npos;
    for (size_t pos = text.find(old_str); pos != std::string::npos; pos = text.find(old_str, pos + old_str.size())) {
        if (count++ == 0) first = pos;
    }
    if (count != 1)
        throw ToolError("old_str appears " + std::to_string(count) + " times in " + path +
                        "; it must appear exactly once");
    std::string updated = text;
    updated.replace(first, old_str.size(), new_str);
    return change(p, text, updated);
}

Pending Toolbox::write_file(const json& args) {
    fs::path p = resolve(args.at("path").get<std::string>());
    std::string content = args.at("content");
    std::string old_text = fs::exists(p) ? read_text(p) : "";
    return change(p, old_text, content);
}

Pending Toolbox::change(const fs::path& p, const std::string& old_text, const std::string& new_text) {
    std::string r = rel(p);
    Pending pending;
    pending.question = "Apply this change to " + r + "?";
    pending.preview = make_diff(r, old_text, new_text);
    pending.apply = [p, r, new_text]() -> std::string {
        fs::create_directories(p.parent_path());
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        if (!(out << new_text)) throw ToolError("failed to write " + r);
        return "Wrote " + r + ".";
    };
    return pending;
}

Pending Toolbox::run_command(const json& args) {
    std::string command = args.at("command");
    Pending pending;
    pending.question = "Run this command in " + root_.string() + "?";
    pending.preview = command;
    pending.apply = [command, root = root_]() { return run_shell(command, root); };
    return pending;
}

namespace {

std::string run_shell(const std::string& command, const fs::path& root) {
    int out_pipe[2], err_pipe[2];
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) throw ToolError("pipe failed");
    pid_t pid = fork();
    if (pid < 0) throw ToolError("fork failed");
    if (pid == 0) {
        setpgid(0, 0);  // own process group so a timeout can kill the whole tree
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        int devnull = open("/dev/null", O_RDONLY);
        dup2(devnull, STDIN_FILENO);
        close(out_pipe[0]), close(out_pipe[1]), close(err_pipe[0]), close(err_pipe[1]);
        if (chdir(root.c_str()) != 0) _exit(127);
        execl("/bin/sh", "sh", "-c", command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(out_pipe[1]);
    close(err_pipe[1]);

    std::string out, err;
    pollfd fds[2] = {{out_pipe[0], POLLIN, 0}, {err_pipe[0], POLLIN, 0}};
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(COMMAND_TIMEOUT);
    bool timed_out = false, interrupted = false;
    int open_fds = 2;
    while (open_fds > 0) {
        if (g_interrupted) {
            interrupted = true;
            break;
        }
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) {
            timed_out = true;
            break;
        }
        if (poll(fds, 2, static_cast<int>(std::min<long long>(left.count(), 200))) < 0 && errno != EINTR) break;
        for (int i = 0; i < 2; ++i) {
            if (fds[i].fd < 0 || !(fds[i].revents & (POLLIN | POLLHUP))) continue;
            char buf[4096];
            ssize_t got = ::read(fds[i].fd, buf, sizeof buf);
            if (got > 0) {
                (i == 0 ? out : err).append(buf, got);
            } else {
                close(fds[i].fd);
                fds[i].fd = -1;
                --open_fds;
            }
        }
    }
    if (timed_out || interrupted) kill(-pid, SIGKILL);
    for (auto& f : fds)
        if (f.fd >= 0) close(f.fd);
    int status = 0;
    waitpid(pid, &status, 0);

    if (interrupted) throw Interrupted();
    if (timed_out) return "Command timed out after " + std::to_string(COMMAND_TIMEOUT) + "s.";
    std::string combined = out + (err.empty() ? "" : "\n[stderr]\n" + err);
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    return "exit code " + std::to_string(code) + "\n" + combined;
}

}  // namespace
