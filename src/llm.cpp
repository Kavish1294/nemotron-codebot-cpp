#include "llm.hpp"

#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>

#include <curl/curl.h>

std::atomic<bool> g_interrupted{false};

namespace {

struct CurlHandle {
    CURL* curl = curl_easy_init();
    curl_slist* headers = nullptr;
    ~CurlHandle() {
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
    }
};

size_t append_body(char* data, size_t size, size_t n, void* out) {
    static_cast<std::string*>(out)->append(data, size * n);
    return size * n;
}

int check_interrupt(void*, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    return g_interrupted ? 1 : 0;  // non-zero aborts the transfer
}

// Accumulates a server-sent-events stream of chat.completion.chunk objects.
struct StreamState {
    std::string pending;      // bytes not yet forming a full line
    std::string non_sse;      // anything that wasn't a data: line (error bodies)
    std::string content;
    std::map<int, ToolCall> calls;
    bool in_reasoning = false;

    void handle_line(std::string line) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data:", 0) != 0) {
            non_sse += line + "\n";
            return;
        }
        std::string payload = line.substr(5);
        if (!payload.empty() && payload[0] == ' ') payload.erase(0, 1);
        if (payload == "[DONE]") return;

        json chunk = json::parse(payload, nullptr, false);
        if (chunk.is_discarded() || !chunk.contains("choices") || chunk["choices"].empty()) return;
        const json& delta = chunk["choices"][0].value("delta", json::object());

        for (const char* key : {"reasoning", "reasoning_content"}) {
            if (delta.contains(key) && delta[key].is_string()) {
                if (!in_reasoning) {
                    std::cout << DIM;
                    in_reasoning = true;
                }
                std::cout << delta[key].get<std::string>() << std::flush;
                break;
            }
        }
        if (delta.contains("content") && delta["content"].is_string()) {
            std::string text = delta["content"];
            if (in_reasoning && !text.empty()) {
                std::cout << RESET << "\n";
                in_reasoning = false;
            }
            std::cout << text << std::flush;
            content += text;
        }
        if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
            for (const json& tc : delta["tool_calls"]) {
                ToolCall& call = calls[tc.value("index", 0)];
                if (tc.contains("id") && tc["id"].is_string()) call.id = tc["id"];
                if (tc.contains("function")) {
                    const json& fn = tc["function"];
                    if (fn.contains("name") && fn["name"].is_string()) call.name += fn["name"].get<std::string>();
                    if (fn.contains("arguments") && fn["arguments"].is_string())
                        call.arguments += fn["arguments"].get<std::string>();
                }
            }
        }
    }

    static size_t on_data(char* data, size_t size, size_t n, void* self_ptr) {
        auto* self = static_cast<StreamState*>(self_ptr);
        self->pending.append(data, size * n);
        size_t pos;
        while ((pos = self->pending.find('\n')) != std::string::npos) {
            std::string line = self->pending.substr(0, pos);
            self->pending.erase(0, pos + 1);
            if (!line.empty() && line != "\r") self->handle_line(line);
        }
        return size * n;
    }
};

}  // namespace

LlmClient::LlmClient(std::string base_url, std::string api_key)
    : base_url_(std::move(base_url)), api_key_(std::move(api_key)) {
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
}

std::string LlmClient::first_model() {
    CurlHandle h;
    std::string body;
    h.headers = curl_slist_append(h.headers, ("Authorization: Bearer " + api_key_).c_str());
    curl_easy_setopt(h.curl, CURLOPT_URL, (base_url_ + "/models").c_str());
    curl_easy_setopt(h.curl, CURLOPT_HTTPHEADER, h.headers);
    curl_easy_setopt(h.curl, CURLOPT_WRITEFUNCTION, append_body);
    curl_easy_setopt(h.curl, CURLOPT_WRITEDATA, &body);
    curl_easy_setopt(h.curl, CURLOPT_TIMEOUT, 15L);
    CURLcode rc = curl_easy_perform(h.curl);
    if (rc != CURLE_OK) throw std::runtime_error(curl_easy_strerror(rc));
    json resp = json::parse(body, nullptr, false);
    if (resp.is_discarded() || !resp.contains("data") || resp["data"].empty())
        throw std::runtime_error("unexpected /models response: " + truncate(body, 300));
    return resp["data"][0].at("id").get<std::string>();
}

Reply LlmClient::complete(const std::string& model, const json& messages, const json& tools) {
    json req = {
        {"model", model}, {"messages", messages}, {"tools", tools}, {"temperature", 0.2}, {"max_tokens", 8192},
    };
    std::string payload = req.dump();

    CurlHandle h;
    std::string body;
    h.headers = curl_slist_append(h.headers, "Content-Type: application/json");
    h.headers = curl_slist_append(h.headers, ("Authorization: Bearer " + api_key_).c_str());
    curl_easy_setopt(h.curl, CURLOPT_URL, (base_url_ + "/chat/completions").c_str());
    curl_easy_setopt(h.curl, CURLOPT_HTTPHEADER, h.headers);
    curl_easy_setopt(h.curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(h.curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(h.curl, CURLOPT_WRITEFUNCTION, append_body);
    curl_easy_setopt(h.curl, CURLOPT_WRITEDATA, &body);

    CURLcode rc = curl_easy_perform(h.curl);
    if (rc != CURLE_OK) throw std::runtime_error(curl_easy_strerror(rc));
    long status = 0;
    curl_easy_getinfo(h.curl, CURLINFO_RESPONSE_CODE, &status);
    if (status != 200) throw std::runtime_error("HTTP " + std::to_string(status) + ": " + truncate(body, 1000));

    json resp = json::parse(body, nullptr, false);
    if (resp.is_discarded() || !resp.contains("choices") || resp["choices"].empty())
        throw std::runtime_error("unexpected response: " + truncate(body, 300));
    const json& msg = resp["choices"][0]["message"];
    Reply reply;
    if (msg.contains("content") && msg["content"].is_string()) reply.content = msg["content"];
    if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
        for (const json& tc : msg["tool_calls"]) {
            const json& fn = tc.at("function");
            reply.tool_calls.push_back({tc.value("id", ""), fn.value("name", ""), fn.value("arguments", "")});
        }
    }
    return reply;
}

Reply LlmClient::stream_chat(const std::string& model, const json& messages, const json& tools) {
    json req = {
        {"model", model},
        {"messages", messages},
        {"tools", tools},
        {"temperature", 0.2},
        {"max_tokens", 8192},
        {"stream", true},
    };
    std::string payload = req.dump();

    CurlHandle h;
    StreamState state;
    h.headers = curl_slist_append(h.headers, "Content-Type: application/json");
    h.headers = curl_slist_append(h.headers, ("Authorization: Bearer " + api_key_).c_str());
    curl_easy_setopt(h.curl, CURLOPT_URL, (base_url_ + "/chat/completions").c_str());
    curl_easy_setopt(h.curl, CURLOPT_HTTPHEADER, h.headers);
    curl_easy_setopt(h.curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(h.curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(h.curl, CURLOPT_WRITEFUNCTION, StreamState::on_data);
    curl_easy_setopt(h.curl, CURLOPT_WRITEDATA, &state);
    curl_easy_setopt(h.curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(h.curl, CURLOPT_XFERINFOFUNCTION, check_interrupt);

    CURLcode rc = curl_easy_perform(h.curl);
    if (!state.pending.empty()) state.handle_line(state.pending);
    if (state.in_reasoning) std::cout << RESET;
    std::cout << std::endl;

    if (rc == CURLE_ABORTED_BY_CALLBACK) throw Interrupted();
    if (rc != CURLE_OK) throw std::runtime_error(curl_easy_strerror(rc));
    long status = 0;
    curl_easy_getinfo(h.curl, CURLINFO_RESPONSE_CODE, &status);
    if (status != 200)
        throw std::runtime_error("HTTP " + std::to_string(status) + ": " + truncate(state.non_sse, 1000));

    Reply reply{state.content, {}};
    for (auto& [_, call] : state.calls) reply.tool_calls.push_back(call);
    return reply;
}
