# nemotron-codebot-cpp

A C++ port of [nemotron-codebot](https://github.com/Kavish1294/nemotron-codebot): a
terminal coding assistant backed by a vLLM-served model. It can explore and
change a project folder: the model lists, reads and searches files on its own,
and proposes edits (shown as a diff) and shell commands that you approve with
`y` before anything happens.

| Preset     | Model                                            | Minimum hardware                                  |
|------------|--------------------------------------------------|---------------------------------------------------|
| `nemotron` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | 4x B200/GB200 or 8x H100 (BF16: 8x B200/H200 or 16x H100) |
| `gemma`    | `google/gemma-4-31B-it`                          | 1x 80GB GPU                                       |

## Server (Linux GPU host)

```bash
pip install vllm
./serve.sh nemotron        # Nemotron 3 Ultra, tensor parallel 8
TP=4 ./serve.sh nemotron   # Nemotron on 4x B200/GB200
./serve.sh gemma           # Gemma 4 31B on one GPU
TP=2 ./serve.sh gemma      # Gemma on 2x A100/H100
```

## Terminal client

Needs a C++17 compiler, CMake 3.16+ and libcurl (preinstalled on macOS; on
Debian/Ubuntu `apt install libcurl4-openssl-dev`). nlohmann/json and
cpp-httplib are downloaded by CMake. Runs on macOS and Linux.

```bash
cmake -S . -B build
cmake --build build -j        # builds ./build/codebot, codebot-api and codebot-bench
export VLLM_URL=http://<gpu-host>:8000/v1
./build/codebot ~/code/myproject     # project folder; defaults to the current directory
```

The bot can only touch files inside the project folder you give it.

| Tool           | What it does                                     | Asks first |
|----------------|--------------------------------------------------|------------|
| `list_files`   | List files (skips `.git`, `node_modules`, venvs) | no         |
| `read_file`    | Read a file, optionally a line range             | no         |
| `search`       | Regex search across files (ECMAScript syntax)    | no         |
| `edit_file`    | Replace one exact snippet, shown as a diff       | yes        |
| `write_file`   | Create or overwrite a file, shown as a diff      | yes        |
| `run_command`  | Run a shell command in the project folder        | yes        |

Old turns are dropped when the conversation passes `CONTEXT_BUDGET` tokens
(default 24000, sized for Gemma's 32K window). Raise it for Nemotron, e.g.
`CONTEXT_BUDGET=200000`. Ctrl-C stops the current reply or command.

Chat commands: `/add <path>`, `/save <path>`, `/context`, `/clear`, `/exit`.

## Web UI

Start the API server (below) and open http://127.0.0.1:8080/ in a browser:

```bash
export VLLM_URL=http://<gpu-host>:8000/v1
CODEBOT_API_TOKEN=secret ./build/codebot-api ~/code/myproject
```

Chat with the bot about the project; tool calls show up as collapsible steps,
and proposed edits appear as a diff (commands as the command line) with
**Apply/Run** and **Decline** buttons. Nothing changes until you click one. If the
server has a token, the page asks for it once and remembers it in the browser.
The conversation survives a page reload; **New chat** starts over.

CMake embeds `web/index.html` in the `codebot-api` binary, so rebuild after editing it. It only talks to the REST API, so it works the same with the Python and C++ servers.

## REST API

`codebot-api` serves the same bot over HTTP (built with
[cpp-httplib](https://github.com/yhirose/cpp-httplib)), for editors, scripts or
a web UI. It exposes the same endpoints and JSON as the Python version's FastAPI
server, so clients work with either.

```bash
export VLLM_URL=http://<gpu-host>:8000/v1
CODEBOT_API_TOKEN=secret ./build/codebot-api ~/code/myproject   # 127.0.0.1:8080; --host/--port to change
```

| Method   | Path                          | Body                  | Does |
|----------|-------------------------------|-----------------------|------|
| `GET`    | `/health`                     |                       | Server status, model and project folder |
| `POST`   | `/sessions`                   |                       | Start a conversation; returns `{"id": ...}` |
| `GET`    | `/sessions/{id}`              |                       | Message history, pending action, context use |
| `DELETE` | `/sessions/{id}`              |                       | End a conversation |
| `POST`   | `/sessions/{id}/messages`     | `{"content": "..."}`  | Send a message and run the turn |
| `POST`   | `/sessions/{id}/approval`     | `{"approve": true}`   | Approve or decline the pending action and continue |

Message and approval calls return one of:

```jsonc
{"status": "done", "reply": "...", "steps": [/* tools run during this call */]}
{"status": "needs_approval",
 "action": {"tool": "edit_file", "arguments": {...},
            "question": "Apply this change to calc.py?",
            "preview": "--- a/calc.py\n+++ b/calc.py\n..."},   // diff, or the command
 "steps": [...]}
```

Nothing is written or run until you approve it. Errors come back as
`{"detail": "..."}`: `401` wrong or missing token, `404` unknown session, `409`
session busy or wrong state (e.g. messaging while an approval is pending), `422`
bad body, `502` model server unreachable (the turn is rolled back).

**Security:** an approval runs edits and shell commands on the API host. The server
binds to `127.0.0.1` by default; set `CODEBOT_API_TOKEN` before exposing it with
`--host 0.0.0.0`, and put it behind a TLS proxy.

## Benchmark

`./build/codebot-bench` measures the bot against the served model on a fixed suite of six
small coding tasks in `bench/tasks/`: fix a bug that breaks tests, implement a
function from its docstring, rename a function across files, add a CLI flag,
fix a broken config file, and answer a question about the code.

```bash
export VLLM_URL=http://<gpu-host>:8000/v1
./build/codebot-bench                          # every task once
./build/codebot-bench --repeat 3 --out results.json
./build/codebot-bench fix-median add-cli-flag  # just these tasks
```

Each task is one user turn in a fresh copy of its project. The bench approves
every edit and command, then runs the task's hidden `check.py` (it needs
`python3`); the task passes if the check exits 0. It reports:

| Metric                  | Meaning                                              |
|-------------------------|------------------------------------------------------|
| Success rate            | Tasks whose check passed                             |
| Time per turn           | Wall time from sending the request to the final reply (mean, median, max) |
| Model calls per turn    | Model requests the bot made to finish a task         |
| Seconds per model call  | Average latency of one model request                 |

`--out` saves the summary and every run (pass/fail, timings, tool calls, the
check's output on failure) as JSON. The task suite is the same as the Python version's `bench.py`,
so the two bots can be compared on the same model. To add a task, create
`bench/tasks/<name>/` with `repo/`, `task.json` (`{"prompt": "..."}`) and a
`check.py` that runs in the finished project and can read the bot's reply from
the file named by `BENCH_REPLY_FILE`.

## Contributors

- Kavish Imam ([@Kavish1294](https://github.com/Kavish1294))
- Claude (Anthropic)
