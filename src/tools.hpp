#pragma once

#include <filesystem>
#include <string>

#include "common.hpp"

// File and shell tools the code bot can call, confined to a project root.
// Reads run freely; anything that changes files or runs a command shows what
// it will do and asks for confirmation first.
class Toolbox {
public:
    explicit Toolbox(const std::filesystem::path& root);

    // JSON tool definitions to send with each chat request.
    static json schemas();

    // Run a tool call and return its result as a string for the model.
    std::string run(const std::string& name, const std::string& raw_args);

private:
    std::filesystem::path resolve(const std::string& path) const;
    std::string rel(const std::filesystem::path& p) const;

    std::string list_files(const json& args);
    std::string read_file(const json& args);
    std::string search(const json& args);
    std::string edit_file(const json& args);
    std::string write_file(const json& args);
    std::string run_command(const json& args);
    std::string apply(const std::filesystem::path& p, const std::string& old_text, const std::string& new_text);

    std::filesystem::path root_;
};
