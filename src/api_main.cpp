// REST API for the code bot, built with cpp-httplib.
//
// Each session is a conversation about one project folder. Sending a message
// runs the model and its read-only tools; when the model wants to edit a file
// or run a command, the response has status "needs_approval" with a diff or
// the command, and nothing happens until you POST an approval.
//
// Usage:
//   export VLLM_URL=http://<gpu-host>:8000/v1
//   ./build/codebot-api ~/code/myproject                  # serves on 127.0.0.1:8080
//   ./build/codebot-api ~/code/myproject --host 0.0.0.0 --port 9000
//   CODEBOT_API_TOKEN=secret ./build/codebot-api ...      # require "Authorization: Bearer secret"
//
// The web UI is served at http://127.0.0.1:8080/.

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>

#include <curl/curl.h>
#include <httplib.h>
#include <signal.h>

#include "agent.hpp"
#include "web_ui.hpp"

namespace fs = std::filesystem;

namespace {

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

std::string new_id() {
    static std::mutex m;
    static std::mt19937_64 rng{std::random_device{}()};
    std::lock_guard<std::mutex> lock(m);
    char buf[33];
    std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return buf;
}

void send_json(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void send_error(httplib::Response& res, int status, const std::string& detail) {
    send_json(res, status, {{"detail", detail}});
}

struct Session {
    explicit Session(Agent a) : agent(std::move(a)) {}
    std::mutex lock;  // one request at a time per session
    Agent agent;
};

}  // namespace

int main(int argc, char** argv) {
    std::string root_arg = ".", host = "127.0.0.1";
    int port = 8080;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::cout << "usage: codebot-api [project_dir] [--host HOST] [--port PORT]\n";
            return 0;
        } else root_arg = a;
    }
    if (!fs::is_directory(root_arg)) {
        std::cerr << root_arg << " is not a directory\n";
        return 1;
    }
    const fs::path root = fs::canonical(root_arg);

    signal(SIGPIPE, SIG_IGN);
    curl_global_init(CURL_GLOBAL_DEFAULT);
    const std::string base_url = env_or("VLLM_URL", "http://localhost:8000/v1");
    const size_t budget = std::stoul(env_or("CONTEXT_BUDGET", "24000"));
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
    const std::string token = env_or("CODEBOT_API_TOKEN", "");
    if (token.empty() && host != "127.0.0.1" && host != "localhost" && host != "::1")
        std::cerr << "Warning: listening beyond localhost without CODEBOT_API_TOKEN; anyone who can reach this "
                     "port can approve edits and commands.\n";

    std::map<std::string, std::shared_ptr<Session>> sessions;
    std::mutex sessions_lock;
    auto find_session = [&](const std::string& id) -> std::shared_ptr<Session> {
        std::lock_guard<std::mutex> lock(sessions_lock);
        auto it = sessions.find(id);
        return it == sessions.end() ? nullptr : it->second;
    };

    // Validate the body's one field, then run one agent step under the session
    // lock, mapping errors to HTTP.
    auto step = [&](const httplib::Request& req, httplib::Response& res, const char* field,
                    json::value_t type, const std::function<json(Agent&, const json&)>& fn) {
        auto s = find_session(req.matches[1]);
        if (!s) return send_error(res, 404, "no such session");
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object() || !body.contains(field) || body[field].type() != type)
            return send_error(res, 422, std::string("body must be a JSON object with \"") + field + "\" (" +
                                            (type == json::value_t::boolean ? "boolean" : "string") + ")");
        std::unique_lock<std::mutex> lock(s->lock, std::try_to_lock);
        if (!lock) return send_error(res, 409, "session is busy with another request");
        try {
            send_json(res, 200, fn(s->agent, body[field]));
        } catch (const AgentBusy& e) {
            send_error(res, 409, e.what());
        } catch (const std::exception& e) {
            send_error(res, 502, std::string("model request failed: ") + e.what());
        }
    };

    httplib::Server svr;
    // Everything except the static web UI needs the token; the page asks for it.
    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        if (req.path == "/") return httplib::Server::HandlerResponse::Unhandled;
        if (!token.empty() && req.get_header_value("Authorization") != "Bearer " + token) {
            send_error(res, 401, "missing or wrong bearer token");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(WEB_UI_HTML, "text/html; charset=utf-8");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, {{"status", "ok"}, {"model", model}, {"root", root.string()}});
    });

    svr.Post("/sessions", [&](const httplib::Request&, httplib::Response& res) {
        std::string id = new_id();
        Agent agent([&](const json& messages, const json& tools) { return llm.complete(model, messages, tools); },
                    Toolbox(root), budget);
        {
            std::lock_guard<std::mutex> lock(sessions_lock);
            sessions[id] = std::make_shared<Session>(std::move(agent));
        }
        send_json(res, 201, {{"id", id}, {"root", root.string()}});
    });

    svr.Get(R"(/sessions/([0-9a-f]+))", [&](const httplib::Request& req, httplib::Response& res) {
        auto s = find_session(req.matches[1]);
        if (!s) return send_error(res, 404, "no such session");
        std::unique_lock<std::mutex> lock(s->lock, std::try_to_lock);
        if (!lock) return send_error(res, 409, "session is busy with another request");
        const Pending* p = s->agent.pending();
        send_json(res, 200,
                  {{"id", req.matches[1]},
                   {"messages", s->agent.messages},
                   {"pending", p ? p->to_json() : json(nullptr)},
                   {"context_tokens", estimate_tokens(s->agent.messages)},
                   {"context_budget", budget}});
    });

    svr.Delete(R"(/sessions/([0-9a-f]+))", [&](const httplib::Request& req, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(sessions_lock);
        if (sessions.erase(req.matches[1]) == 0) return send_error(res, 404, "no such session");
        res.status = 204;
    });

    svr.Post(R"(/sessions/([0-9a-f]+)/messages)", [&](const httplib::Request& req, httplib::Response& res) {
        step(req, res, "content", json::value_t::string,
             [](Agent& agent, const json& content) { return agent.send(content.get<std::string>()); });
    });

    svr.Post(R"(/sessions/([0-9a-f]+)/approval)", [&](const httplib::Request& req, httplib::Response& res) {
        step(req, res, "approve", json::value_t::boolean,
             [](Agent& agent, const json& approve) { return agent.resolve(approve.get<bool>()); });
    });

    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.body.empty()) send_error(res, res.status, res.status == 404 ? "not found" : "error");
    });

    std::cout << "Code bot API (" << model << " @ " << base_url << "), project: " << root.string() << "\n"
              << "Web UI and API on http://" << host << ":" << port << "/\n";
    if (!svr.listen(host, port)) {
        std::cerr << "Could not listen on " << host << ":" << port << "\n";
        return 1;
    }
    curl_global_cleanup();
    return 0;
}
