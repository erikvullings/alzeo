#!/usr/bin/env python3
"""Collect a first-turn request inside nano-warmup.py's disposable offline namespace."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if (
    socket.if_nameindex() != [(1, "lo")]
    or os.environ.get("HOME") not in ("/home/first", "/home/second")
    or Path.cwd() != Path("/work")
):
    raise RuntimeError("expected isolated namespace")
case = sys.argv[1]
suffix = sys.argv[2]
if case not in ("opencode", "claude") or suffix not in ("first", "second"):
    raise SystemExit(2)
marker = "ORANGE sample" if suffix == "first" else "VIOLET sample"
project = None
if sys.argv[3:] == ["--project"]:
    project = json.load(sys.stdin)
    directory = Path(project["directory"])
    if not directory.is_absolute() or ".." in directory.parts or directory.exists():
        raise SystemExit(2)
    # Claude puts its memory folder before the tools. Only reuse a name
    # already in the project path or separately allowed for this one run.
    empty_home = None
    if "home_name" in project:
        name = project["home_name"]
        if (
            case != "claude"
            or not isinstance(name, str)
            or name in ("", ".", "..")
            or "/" in name
            or "\0" in name
        ):
            raise SystemExit(2)
        empty_home = Path("/home") / name
    elif len(directory.parts) > 3 and directory.parts[1] == "home":
        empty_home = Path(*directory.parts[:3])
    if empty_home is not None:
        empty_home.mkdir(exist_ok=True)
        os.environ["HOME"] = str(empty_home)
elif sys.argv[3:]:
    raise SystemExit(2)
model = "mistral-5-nano"
# Only this script and the local client enter the isolated namespace. These
# public values are checked against the real provider for every window.
window = int(os.environ.get("ALZ_NANO_WINDOW", "1048576"))
label, context, prompt, output = {
    131072: ("128K", 129000, 128000, 32000),
    262144: ("256K", 259000, 258000, 64000),
    524288: ("512K", 519000, 518000, 64000),
    1048576: ("1M", 1038000, 1037000, 64000),
}[window]
received = []
event = threading.Event()


class Capture(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body):
        b = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self.reply(
                200,
                {
                    "object": "list",
                    "data": [
                        {"object": "model", "id": model, "max_model_len": window}
                    ],
                },
            )
        else:
            self.reply(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n) if 0 < n < 4000000 else b"{}"
        try:
            obj = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.reply(400, {})
            return
        if not isinstance(obj, dict):
            self.reply(400, {})
            return
        if (
            self.path.startswith(("/v1/chat/completions", "/v1/messages"))
            and "/count_tokens" not in self.path
        ):
            received.append((self.path, obj))
            if marker in data.decode() and obj.get("tools"):
                event.set()
                time.sleep(2)
            else:
                self.reply(400, {"error": {"message": "probe"}})
        else:
            self.reply(200, {"input_tokens": 10})


with ThreadingHTTPServer(("127.0.0.1", 0), Capture) as server:
    base = f"http://127.0.0.1:{server.server_port}"
    conf = Path.home() / ".config/qwen38"
    conf.mkdir(parents=True)
    (conf / "api-key").write_text("only-a-probe\n")
    provider = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Mistral 5 Nano (DGX Spark)",
        "options": {"baseURL": base + "/v1", "apiKey": "only-a-probe"},
        "models": {
            model: {
                "name": f"Mistral 5 Nano (preview) (local, {label})",
                "limit": {"context": context, "input": prompt, "output": output},
                "variants": {
                    level: {"reasoning_effort": level}
                    for level in ("high", "low", "max")
                },
                "attachment": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "tool_call": True,
            }
        },
    }
    # Match the Agent tab. Filtering providers also removes built-in tool
    # descriptions from the prompt. The offline namespace has loopback only.
    settings = {
        "model": model + "/" + model,
        "small_model": model + "/" + model,
        "provider": {model: provider},
    }
    config = conf / "opencode.json"
    config.write_text(json.dumps(settings))
    os.environ.update(
        CLAUDE_LOCAL_URL=base,
        OPENCODE_CONFIG=str(config),
        OPENCODE_DISABLE_SHARE="1",
        OPENCODE_DISABLE_PROJECT_CONFIG="true",
        OPENCODE_DISABLE_CLAUDE_CODE="true",
        OPENCODE_DISABLE_EXTERNAL_SKILLS="true",
        OPENCODE_DISABLE_CLAUDE_CODE_PROMPT="true",
        NO_PROXY="*",
        no_proxy="*",
        TERM="dumb",
        NO_COLOR="1",
    )
    cwd = Path("/work") / suffix
    if project is not None:
        cwd = directory
        if not cwd.is_absolute() or ".." in cwd.parts or cwd.exists():
            raise SystemExit(2)
        cwd.mkdir(parents=True)
        if project.get("git_root") is True:
            # Give both clients the same repository flag as the chosen root.
            # Create an empty, temporary repository without host Git data.
            for folder in ("objects", "refs"):
                (cwd / ".git" / folder).mkdir(parents=True)
            (cwd / ".git/HEAD").write_text("ref: refs/heads/main\n", encoding="ascii")
        # This folder is new, offline and empty. Allow the top-level AGENTS.md
        # only in this namespace. No host configuration or plugins are mounted.
        os.environ["OPENCODE_DISABLE_PROJECT_CONFIG"] = "false"
        if project["text"]:
            name = "AGENTS.md" if case == "opencode" else "CLAUDE.md"
            (cwd / name).write_text(project["text"])
    else:
        cwd.mkdir()
    if case == "opencode":
        # OpenCode 1.19.6 resolves the project from PWD before process.cwd().
        # Bubblewrap sets it to /work and Popen(cwd=...) leaves it unchanged.
        os.environ["PWD"] = str(cwd)
    cmd = (
        ["opencode", "run", "-m", settings["model"], marker]
        if case == "opencode"
        else ["python3", "-IB", "/opt/claude-local.py", "-p", marker]
    )
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    start = time.monotonic()
    with open(os.devnull, "wb") as f:
        proc = subprocess.Popen(
            cmd, cwd=cwd, stdin=subprocess.DEVNULL, stderr=f, stdout=f
        )
        while (
            time.monotonic() - start < 27
            and proc.poll() is None
            and not event.wait(0.1)
        ):
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    server.shutdown()
    if not event.is_set():
        raise SystemExit(1)
    data = max(
        [d for p, d in received if marker in json.dumps(d) and d.get("tools")],
        key=lambda d: len(d["tools"]),
    )
    # Only the synthetic template, tools and reasoning setting. Exclude client metadata.
    keys = ("messages", "system", "tools", "reasoning_effort", "output_config")
    json.dump({k: data[k] for k in keys if k in data}, sys.stdout, ensure_ascii=False)
