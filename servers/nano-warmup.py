#!/usr/bin/env python3
"""Warm the common prefixes of isolated first turns. No history. Projects require explicit opt-in."""

import argparse
import hashlib
import hmac
import http.client
import json
import os
import secrets
import shutil
import stat
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "mistral-5-nano"
ROOT = Path(__file__).resolve().parent
LIMIT = 32768
WARM_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    TypeError,
    StopIteration,
    subprocess.SubprocessError,
    http.client.HTTPException,
)


def executable(client):
    home = Path.home()
    for candidate in (
        home / ".opencode/bin" / client if client == "opencode" else None,
        home / ".local/bin" / client,
        shutil.which(client),
    ):
        if candidate and os.access(candidate, os.X_OK):
            path = Path(candidate).resolve()
            if path.is_file():
                with path.open("rb") as stream:
                    if stream.read(4) == b"\x7fELF":
                        return path
    return None


class ProjectFolderError(ValueError):
    """The resolved project root is outside the allowed locations."""


def project_input(client, directory, *, include_home_path=False):
    """Explicit, one-shot opt-in. Read only the client's top-level instructions."""
    if directory is None:
        if include_home_path:
            raise ValueError("the home path requires project opt-in")
        return None
    if client not in ("opencode", "claude"):
        raise ValueError("unknown client")
    root = Path(directory).resolve(strict=True)
    if (
        len(root.parts) < 3
        or root.parts[1]
        not in {"home", "mnt", "media", "tmp", "work", "workspace", "srv"}
        or root == Path.home()
    ):
        raise ProjectFolderError("choose an allowed project folder")
    name = "AGENTS.md" if client == "opencode" else "CLAUDE.md"
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Both clients mention the presence of Git before listing their tools.
        # Inspect only the entry type. A worktree has a plain .git file.
        try:
            mode = os.stat(".git", dir_fd=fd, follow_symlinks=False).st_mode
            git_root = stat.S_ISDIR(mode) or stat.S_ISREG(mode)
        except FileNotFoundError:
            git_root = False
        try:
            src = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except FileNotFoundError:
            text = ""
        else:
            with os.fdopen(src, "rb") as f:
                st = os.fstat(f.fileno())
                if (
                    not stat.S_ISREG(st.st_mode)
                    or st.st_nlink != 1
                    or st.st_size > 131072
                ):
                    raise ValueError("unsafe or oversized instruction file")
                text = f.read(131073)
            if len(text) > 131072:
                raise ValueError("oversized instruction file")
            text = text.decode("utf-8")
    finally:
        os.close(fd)
    data = {"directory": str(root), "text": text}
    if git_root:
        data["git_root"] = True
    if include_home_path and client == "claude":
        # A name only. The probe creates an empty home inside its private namespace.
        home = Path.home()
        if home.parent != Path("/home") or home.name == "..":
            raise ValueError("expected /home/USER")
        data["home_name"] = home.name
    return json.dumps(data).encode("utf-8")


def collect(client, variant, root=ROOT, *, scope=None, window=1048576):
    if client not in ("opencode", "claude") or variant not in ("first", "second"):
        raise ValueError("unsupported capture")
    binary = executable(client)
    if not binary or not Path("/usr/bin/bwrap").is_file():
        return None
    home = "/home/" + variant
    # Deliberately omit the host home, working tree, credentials, proxy and network.
    argv = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/etc",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--dir",
        "/home",
        "--dir",
        home,
        "--dir",
        "/work",
        "--chdir",
        "/work",
        "--dir",
        "/opt",
        "--dir",
        "/opt/bin",
        "--ro-bind",
        str(binary),
        "/opt/bin/" + client,
        "--ro-bind",
        str(root / "nano-prefix.py"),
        "/opt/probe.py",
    ]
    if client == "claude":
        argv.extend(
            ("--ro-bind", str(root / "nano-claude-local.py"), "/opt/claude-local.py")
        )
    for name, value in {
        "HOME": home,
        "USER": variant,
        "LANG": "C.UTF-8",
        "PATH": "/opt/bin:/usr/bin:/bin",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "true",
        "ALZ_NANO_WINDOW": str(window),
        "OPENCODE_DISABLE_MODELS_FETCH": "true",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "true",
    }.items():
        argv.extend(("--setenv", name, value))
    argv.extend(("/usr/bin/python3", "-IB", "/opt/probe.py", client, variant))
    if scope is not None:
        argv.append("--project")
    probe = subprocess.run(
        argv,
        input=scope,
        stdin=None if scope is not None else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        env={"PATH": "/usr/bin:/bin"},
        timeout=34,
        check=True,
    )
    if len(probe.stdout) > 4000000:
        raise ValueError("client request too large")
    return json.loads(probe.stdout)


def texts(blocks):
    if isinstance(blocks, str):
        blocks = [{"type": "text", "text": blocks}]
    return "".join(
        b["text"]
        for b in blocks
        if b.get("type") == "text"
        and not b["text"].startswith("x-anthropic-billing-header")
    )


def template(client, body):
    """Match Mistral's system-first rendering, keeping only the opening context."""
    messages = body["messages"]
    if client == "opencode":
        system = "".join(texts(m["content"]) for m in messages if m["role"] == "system")
        tools = body["tools"]
        effort = body.get("reasoning_effort", "high")
    else:
        system = texts(body.get("system", [])) + "".join(
            texts(m["content"]) for m in messages if m["role"] == "system"
        )
        tools = []
        for tool in body["tools"]:
            fn = {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            }
            for k in ("strict", "defer_loading"):
                if k in tool:
                    fn[k] = tool[k]
            tools.append({"type": "function", "function": fn})
        effort = body.get("output_config", {}).get("effort", "high")
    if not system or not tools:
        raise ValueError("no system prompt or tools")
    user = next(texts(m["content"]) for m in messages if m["role"] == "user")
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "tools": tools,
        "reasoning_effort": effort,
    }


def common(a, b):
    if not (isinstance(a, list) and isinstance(b, list)) or a == b:
        return []
    i = 0
    for x, y in zip(a, b):
        if (
            i >= LIMIT
            or x != y
            or type(x) is not int
            or type(y) is not int
            or not 0 <= x < 262144
        ):
            break
        i += 1
    return a[:i]


class Local:
    def __init__(self, port, key):
        if not 1 <= port <= 65535 or not key or "\n" in key or "\r" in key:
            raise ValueError("invalid loopback endpoint")
        self.window = int(os.environ.get("ALZ_NANO_WINDOW", "1048576"))
        self.port = port
        self.key = key

    def verify_listener(self, conn):
        # The port may already belong to an unrelated service when the unit
        # starts. Authenticate the listener on this socket before sending a
        # bearer token or any optional project data. Never follow a redirect.
        nonce = secrets.token_hex(32)
        conn.request("GET", "/v1/models", headers={"X-Alzeo-Warmup": nonce})
        res = conn.getresponse()
        proof = res.getheader("X-Alzeo-Proof", "")
        digest = hashlib.sha256(self.key.encode("utf-8")).digest()
        expected = hmac.new(
            digest, b"alzeo/nano/warmup/v1/" + nonce.encode("ascii"), "sha256"
        )
        if (
            res.status != 401
            or not proof.isascii()
            or not hmac.compare_digest(proof, expected.hexdigest())
            or len(res.read(4097)) > 4096
            or conn.sock is None
        ):
            raise RuntimeError("local Nano listener unverified")
        # A reconnect could reach a different process after a stop or switch.
        conn.auto_open = 0

    def request(self, path, payload=None, timeout=30):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            self.verify_listener(conn)
            headers = {
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            }
            data = (
                json.dumps(payload, allow_nan=False).encode()
                if payload is not None
                else None
            )
            conn.request("POST" if data else "GET", path, body=data, headers=headers)
            res = conn.getresponse()
            raw = res.read(4194305)
            if res.status != 200 or len(raw) > 4194304:
                raise RuntimeError("local request refused")
            return json.loads(raw)
        finally:
            conn.close()

    def ready(self):
        try:
            rows = self.request("/v1/models", timeout=3)["data"]
            if not rows or rows[0]["id"] != MODEL:
                return False
            self.window = int(rows[0].get("max_model_len") or self.window)
            return self.window in (131072, 262144, 524288, 1048576)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            http.client.HTTPException,
        ):
            return False

    def warm(self, client, pair, *, boundary=None):
        def tokens(capture):
            return self.request("/tokenize", template(client, capture))["tokens"]

        first, second = map(tokens, pair)
        ids = common(first, second)
        if not ids:
            return 0
        # The recurrent cache can miss the whole prefix if a project branches
        # before the saved state. Keep both positions, shortest first.
        if client == "opencode" and boundary:
            try:
                earlier = common(first, tokens(boundary))
                if 0 < len(earlier) < len(ids):
                    self.fill(earlier)
                    print(
                        f"Nano opencode early prefix {len(earlier)} tokens",
                        flush=True,
                    )
            except WARM_ERRORS:
                print("Nano opencode early prefix unavailable.", flush=True)
        return self.fill(ids)

    def fill(self, ids):
        data = {
            "model": MODEL,
            "prompt": ids,
            # A single output exercises prefill only. Warm the first MTP3
            # decode steps as well, using only the captured common prefix.
            "max_tokens": 8,
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 14731,
            "stream": False,
        }
        used = self.request("/v1/completions", data, timeout=90)["usage"][
            "prompt_tokens"
        ]
        if used != len(ids):
            raise RuntimeError("prefix width mismatch")
        return used


def capture_pair(client, scope, *, parallel, window):
    if parallel:
        # A manual warmup is on the user's critical path. The two captures
        # have separate namespaces, empty homes and local listeners.
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(collect, client, variant, scope=scope, window=window)
                for variant in ("first", "second")
            ]
            return tuple(job.result() for job in jobs)
    # During service startup, use less memory while the weights load.
    first = collect(client, "first", scope=scope, window=window)
    return first, first and collect(client, "second", scope=scope, window=window)


def main(port, project=None, *, include_home_path=False, client=None):
    started = time.monotonic()
    manual = project is not None or client is not None
    clients = (client,) if client else ("opencode", "claude")
    # Read the installer's choice on each load, before looking up an executable
    # or opening AGENTS.md. A separate OpenCode install can still be on PATH.
    if "opencode" in clients and os.path.lexists(ROOT / "opencode.off"):
        print("Nano skips OpenCode (./install.sh --no-opencode).", flush=True)
        if client == "opencode":
            return 1
        clients = ("claude",)
    try:
        key = (ROOT / "api-key").read_text().partition("\n")[0].strip()
        local = Local(port, key)
    except (OSError, ValueError):
        print("Nano warmup skipped. Check the local port and API key.", flush=True)
        return int(manual)
    if manual and not local.ready():
        print(
            "Nano is not ready. Load Nano before warming a project or client.",
            flush=True,
        )
        return 1
    samples = {}
    for app in clients:
        try:
            scope = project_input(app, project, include_home_path=include_home_path)
        except ProjectFolderError:
            print(f"Nano {app} rejected this project folder. Check the allowed roots.", flush=True)
            continue
        except WARM_ERRORS:
            print(f"Nano {app} requires a readable project folder and a UTF-8 instruction file "
                  "without links, up to 128 KiB.", flush=True)
            continue
        try:
            pair = capture_pair(app, scope, parallel=manual, window=local.window)
            if all(pair):
                samples[app] = pair
                continue
        except WARM_ERRORS:
            pass
        print("Nano isolated capture unavailable for", app, flush=True)
    if not samples:
        print("Nano warmup skipped. No usable prefix captured.", flush=True)
        return int(manual)
    boundary = None
    if not manual and "opencode" in samples:
        # A third empty namespace reveals where optional instructions begin.
        # This literal goes to the isolated client only. No project is read.
        scope = json.dumps({
            "directory": "/work/second",
            "text": "Isolated warmup marker for a new folder.",
        }).encode()
        try:
            boundary = collect("opencode", "second", scope=scope, window=local.window)
        except WARM_ERRORS:
            print("Nano optional OpenCode capture unavailable.", flush=True)
    if not manual:
        while not local.ready():
            if time.monotonic() - started >= 3500:
                print("Nano warmup timed out waiting for the server.", flush=True)
                return 0
            time.sleep(2)
    warmed = 0
    for app, pair in samples.items():
        try:
            before = time.monotonic()
            if app == "opencode" and boundary:
                count = local.warm(app, pair, boundary=boundary)
            else:
                count = local.warm(app, pair)
            warmed += int(count > 0)
            print(
                f"Nano {app} common prefix {count} tokens in {time.monotonic() - before:.2f} s",
                flush=True,
            )
        except WARM_ERRORS:
            print("Nano warmup unavailable for", app, flush=True)
    if manual and warmed < len(clients):
        print(f"Nano warmed {warmed} of {len(clients)} requested clients.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, help="Local Nano engine port")
    parser.add_argument(
        "--project",
        type=Path,
        help="Warm this path once using its root AGENTS.md and CLAUDE.md. Never reads history or settings.",
    )
    parser.add_argument(
        "--include-home-path",
        action="store_true",
        help="With --project, include the /home/USER path in Claude's local prompt. No home files are mounted.",
    )
    parser.add_argument(
        "--client",
        choices=("opencode", "claude"),
        help="Warm just this client on a running Nano engine.",
    )
    args = parser.parse_args()
    if args.include_home_path and args.project is None:
        parser.error("--include-home-path requires --project")
    if args.include_home_path and args.client == "opencode":
        parser.error("--include-home-path only applies to Claude")
    raise SystemExit(
        main(
            args.port,
            args.project,
            include_home_path=args.include_home_path,
            client=args.client,
        )
    )
