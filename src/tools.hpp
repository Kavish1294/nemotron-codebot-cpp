#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <variant>

#include "common.hpp"

// A tool call that needs the user's approval before it runs.
struct Pending {
    std::string tool;
    json arguments;
    std::string question;  // e.g. "Apply this change to calc.py?"
    std::string preview;   // unified diff, or the command to run
    std::function<std::string()> apply;

    json to_json() const;
};

// Either the tool's result for the model, or an action awaiting approval.
using ToolOutcome = std::variant<std::string, Pending>;

// File and shell tools the code bot can call, confined to a project root.
// Reads run immediately. Anything that changes files or runs a command comes
// back as a Pending action with a preview, and only happens when the caller
// approves it.
class Toolbox {
public:
    explicit Toolbox(const std::filesystem::path& root);

    // JSON tool definitions to send with each chat request.
    static json schemas();

    // Start a tool call.
    ToolOutcome prepare(const std::string& name, const std::string& raw_args);

    const std::filesystem::path& root() const { return root_; }

private:
    std::filesystem::path resolve(const std::string& path) const;
    std::string rel(const std::filesystem::path& p) const;

    std::string list_files(const json& args);
    std::string read_file(const json& args);
    std::string search(const json& args);
    Pending edit_file(const json& args);
    Pending write_file(const json& args);
    Pending run_command(const json& args);
    Pending change(const std::filesystem::path& p, const std::string& old_text, const std::string& new_text);

    std::filesystem::path root_;
};
