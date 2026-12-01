#pragma once

#include <atomic>
#include <exception>
#include <string>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

// Set by the SIGINT handler; long-running work checks it and throws Interrupted.
extern std::atomic<bool> g_interrupted;

struct Interrupted : std::exception {
    const char* what() const noexcept override { return "interrupted"; }
};

inline const char* DIM = "\033[2m";
inline const char* BOLD = "\033[1m";
inline const char* RED = "\033[31m";
inline const char* GREEN = "\033[32m";
inline const char* RESET = "\033[0m";

inline std::string truncate(const std::string& text, size_t limit) {
    if (text.size() <= limit) return text;
    return text.substr(0, limit) + "\n... [truncated " + std::to_string(text.size() - limit) + " chars]";
}

// Read a line from stdin. Returns false on EOF or Ctrl-C (and clears the interrupt).
bool read_line(std::string& out);
