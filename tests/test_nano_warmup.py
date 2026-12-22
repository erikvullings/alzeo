"""Exercise Nano warmup without a GPU, a user profile or installed clients."""

import importlib.util
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "servers/nano-warmup.py"
SPEC = importlib.util.spec_from_file_location("warm", SRC)
warm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(warm)


def request(text):
    return {
        "messages": [
            {"role": "system", "content": "common"},
            {"role": "user", "content": text},
        ],
        "tools": [{"type": "function", "function": {"name": "ask"}}],
    }


class Prefix(unittest.TestCase):
    def test_opt_out_skips_opencode_before_project_access_or_capture(self):
        with tempfile.TemporaryDirectory() as home:
            cfg = Path(home)
            off = cfg / "opencode.off"
            off.touch()
            (cfg / "api-key").write_text("fixture\n")
            with (
                patch.object(warm, "ROOT", cfg),
                patch.object(warm, "Local") as local,
                patch.object(warm, "project_input", return_value=None) as project,
                patch.object(warm, "collect", return_value=None) as capture,
                patch.object(sys, "stdout", io.StringIO()) as output,
            ):
                self.assertEqual(warm.main(30000, cfg, client="opencode"), 1)
                self.assertIn("--no-opencode", output.getvalue())
                local.assert_not_called()
                project.assert_not_called()
                capture.assert_not_called()
                for path in (None, cfg):
                    project.reset_mock()
                    capture.reset_mock()
                    self.assertEqual(warm.main(30000, path), int(path is not None))
                    project.assert_called_once_with(
                        "claude", path, include_home_path=False
                    )
                    self.assertEqual(
                        {c.args[0] for c in capture.call_args_list}, {"claude"}
                    )
                off.unlink()
                capture.reset_mock()
                self.assertEqual(warm.main(30000), 0)
                self.assertEqual(
                    {c.args[0] for c in capture.call_args_list}, {"claude", "opencode"}
                )

    def test_claude_discovery_does_not_inspect_the_opencode_installation(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            other = root / ".opencode/bin/claude"
            other.parent.mkdir(parents=True)
            other.write_bytes(b"\x7fELF")
            other.chmod(0o700)
            with (
                patch.object(Path, "home", return_value=root),
                patch.dict(os.environ, PATH=""),
            ):
                self.assertIsNone(warm.executable("claude"))

    def test_only_shared_tokens_are_sent_to_the_generator(self):
        pair = [request("orange"), request("violet")]
        server = warm.Local(30040, "local")
        answers = [
            {"tokens": [1, 2, 3, 7, 9]},
            {"tokens": [1, 2, 3, 8, 9]},
            {"usage": {"prompt_tokens": 3}},
        ]
        with patch.object(server, "request", side_effect=answers) as call:
            self.assertEqual(server.warm("opencode", pair), 3)
        self.assertEqual(
            [x.args[0] for x in call.call_args_list],
            ["/tokenize", "/tokenize", "/v1/completions"],
        )
        body = call.call_args.args[1]
        self.assertEqual(body["prompt"], [1, 2, 3])
        self.assertEqual(body["max_tokens"], 8)
        self.assertEqual(body["temperature"], 1.0)
        self.assertEqual(body["min_p"], 0.005)
        self.assertEqual(body["top_p"], 1.0)
        self.assertFalse(body["stream"])
        self.assertNotIn("orange", str(body))
        self.assertNotIn("violet", str(body))

    def test_opencode_can_warm_two_prefix_lengths_without_sending_the_difference(self):
        pair = [request("orange"), request("violet")]
        server = warm.Local(30040, "local")
        for extra, expected in (
            ({"tokens": [1, 2, 9]}, [[1, 2], [1, 2, 3]]),
            ({"tokens": [1, 2, 3, 5]}, [[1, 2, 3]]),
            ({"tokens": [1, 2, 3, 7, 5]}, [[1, 2, 3]]),
            ({"tokens": [9, 2]}, [[1, 2, 3]]),
            ({"tokens": []}, [[1, 2, 3]]),
            (ValueError("rejected"), [[1, 2, 3]]),
        ):
            results = [
                {"tokens": [1, 2, 3, 7, 9]},
                {"tokens": [1, 2, 3, 8, 9]},
                extra,
                *({"usage": {"prompt_tokens": len(ids)}} for ids in expected),
            ]
            with (
                self.subTest(extra=extra),
                patch.object(server, "request", side_effect=results) as call,
                patch("sys.stdout", io.StringIO()),
            ):
                self.assertEqual(server.warm("opencode", pair, boundary=request("other")), 3)
                bodies = [c.args[1] for c in call.call_args_list if c.args[0] == "/v1/completions"]
                self.assertEqual([body["prompt"] for body in bodies], expected)
                self.assertNotIn("other", str(bodies))

    def test_clean_prefix_survives_a_failed_optional_fill(self):
        server = warm.Local(30040, "local")
        answers = [
            {"tokens": [1, 2, 3, 7]},
            {"tokens": [1, 2, 3, 8]},
            {"tokens": [1, 2, 9]},
            TimeoutError(),
            {"usage": {"prompt_tokens": 3}},
        ]
        with (
            patch.object(server, "request", side_effect=answers) as call,
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(
                server.warm("opencode", [request("one"), request("two")], boundary=request("other")), 3
            )
            self.assertEqual(call.call_args.args[1]["prompt"], [1, 2, 3])

    def test_never_warm_identical_captures_or_out_of_range_ids(self):
        self.assertEqual(warm.common([1, 2], [1, 2]), [])
        self.assertEqual(warm.common([True, 1], [1, 2]), [])
        self.assertEqual(warm.common([-1, 1], [-1, 2]), [])
        self.assertEqual(warm.common([262144, 1], [262144, 2]), [])
        self.assertEqual(warm.common([0, 2, 3], [0, 4]), [0])
        x = [9] * (warm.LIMIT + 1)
        self.assertEqual(len(warm.common(x + [1], x + [2])), warm.LIMIT)

    def test_claude_system_and_tool_conversion(self):
        body = {
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: hidden"},
                {"type": "text", "text": "first"},
            ],
            "tools": [{"name": "read", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "ask"},
                {"role": "system", "content": "second"},
            ],
            "output_config": {"effort": "max"},
        }
        result = warm.template("claude", body)
        self.assertEqual(result["messages"][0]["content"], "firstsecond")
        self.assertEqual(result["reasoning_effort"], "max")
        self.assertEqual(
            result["tools"][0]["function"]["parameters"], {"type": "object"}
        )
        self.assertNotIn("hidden", str(result))

    def test_manual_warmup_checks_the_model_before_reading_any_project_file(self):
        with (
            patch.object(warm, "Local") as local,
            patch.object(Path, "read_text", return_value="example-only"),
            patch.object(warm, "project_input") as project,
            patch.object(warm, "collect") as collect,
            patch.object(warm.time, "sleep", side_effect=AssertionError),
            patch.object(sys, "stdout", io.StringIO()),
        ):
            local.return_value.ready.return_value = False
            self.assertNotEqual(warm.main(30000, Path("/work/project")), 0)
            project.assert_not_called()
            collect.assert_not_called()
            local.return_value.warm.assert_not_called()

    def test_manual_warmup_only_opens_the_requested_client_and_pairs_its_turns(self):
        root = Path("/work/project")
        ready = threading.Barrier(2, timeout=5)

        def fake(client, variant, *, scope, window):
            self.assertEqual((client, scope), ("opencode", b"fixture"))
            ready.wait()
            return request(variant)

        with (
            patch.object(warm, "Local") as local,
            patch.object(Path, "read_text", return_value="example-only"),
            patch.object(warm, "project_input", return_value=b"fixture") as project,
            patch.object(warm, "collect", side_effect=fake),
            patch.object(sys, "stdout", io.StringIO()),
        ):
            local.return_value.ready.return_value = True
            local.return_value.warm.return_value = 4200
            self.assertEqual(warm.main(30000, root, client="opencode"), 0)
            project.assert_called_once_with("opencode", root, include_home_path=False)
            local.return_value.warm.assert_called_once_with(
                "opencode", (request("first"), request("second"))
            )
            local.return_value.warm.return_value = 0
            self.assertNotEqual(warm.main(30000, root, client="opencode"), 0)

    def test_manual_warmup_reports_partial_and_refused_inputs_without_contents(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            folder = Path(work)
            (folder / "api-key").write_text("fixture")
            note = folder / "AGENTS.md"
            note.write_text("private" * 20000)
            output = io.StringIO()
            with (patch.object(warm, "ROOT", folder), patch.object(warm, "Local") as local,
                  patch.object(warm, "capture_pair", return_value=(request("a"), request("b"))) as capture,
                  patch.object(sys, "stdout", output)):
                local.return_value.ready.return_value = True
                local.return_value.warm.return_value = 1200
                self.assertEqual(warm.main(30000, folder), 1)
                self.assertEqual(capture.call_count, 1)
                self.assertEqual(capture.call_args.args[0], "claude")
                self.assertIn("128 KiB", output.getvalue())
                self.assertIn("1 of 2", output.getvalue())
                with patch.object(Path, "resolve", return_value=Path("/opt/example")):
                    self.assertEqual(warm.main(30000, folder), 1)
                self.assertIn("project folder", output.getvalue())
                note.unlink()
                note.symlink_to(folder / "api-key")
                self.assertEqual(warm.main(30000, folder, client="opencode"), 1)
                self.assertIn("instruction file", output.getvalue())
                for text in (str(folder), "private", "fixture", "example"):
                    self.assertNotIn(text, output.getvalue())
                note.unlink()
                local.return_value.warm.side_effect = [1000, 0]
                self.assertEqual(warm.main(30000, folder), 1)
                local.return_value.warm.side_effect = None
                self.assertEqual(warm.main(30000, folder), 0)

    def test_automatic_warmup_keeps_waiting_and_skips_a_missing_client(self):
        def fake(client, variant, *, scope, window):
            if scope is not None:
                self.assertEqual(client, "opencode")
                return None
            return request(variant) if client == "opencode" else None

        with (
            patch.object(warm, "Local") as local,
            patch.object(Path, "read_text", return_value="example-only"),
            patch.object(warm, "collect", side_effect=fake),
            patch.object(warm.time, "sleep") as pause,
            patch.object(sys, "stdout", io.StringIO()),
        ):
            local.return_value.ready.side_effect = (False, True)
            local.return_value.warm.return_value = 1400
            self.assertEqual(warm.main(30000), 0)
            pause.assert_called_once_with(2)
            local.return_value.warm.assert_called_once_with(
                "opencode", (request("first"), request("second"))
            )

    def test_extra_capture_uses_only_throwaway_instructions(self):
        for failure in (False, True):
            seen = []

            def collect(client, variant, *, scope, window, failure=failure, seen=seen):
                if client != "opencode":
                    return None
                if scope is None:
                    return request(variant)
                seen.append(json.loads(scope))
                if failure:
                    raise TimeoutError
                return request("other")

            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as home,
                patch.object(warm, "Local") as local,
                patch.object(warm, "ROOT", Path(home)),
                patch.object(warm, "collect", side_effect=collect),
                patch.object(sys, "stdout", io.StringIO()),
            ):
                (Path(home) / "api-key").write_text("only-a-test")
                (Path(home) / "AGENTS.md").write_text("never copy this")
                local.return_value.warm.return_value = 1400
                self.assertEqual(warm.main(30000), 0)
                self.assertEqual(seen, [{"directory": "/work/second", "text": "Isolated warmup marker for a new folder."}])
                kwargs = {} if failure else {"boundary": request("other")}
                local.return_value.warm.assert_called_once_with(
                    "opencode", (request("first"), request("second")), **kwargs
                )

    def test_default_captures_have_no_host_state(self):
        fake = subprocess.CompletedProcess([], 0, b'{"ok":1}')
        with (
            patch.object(warm, "executable", return_value=Path("/bin/mock")),
            patch.object(Path, "is_file", return_value=True),
            patch.object(subprocess, "run", return_value=fake) as run,
        ):
            self.assertEqual(warm.collect("claude", "first"), {"ok": 1})
        argv = run.call_args.args[0]
        self.assertIn("--unshare-all", argv)
        self.assertIn("--clearenv", argv)
        self.assertIn("--disable-userns", argv)
        self.assertNotIn("--share-net", argv)
        self.assertNotIn("--project", argv)
        self.assertNotIn("--bind", argv)
        self.assertIsNone(run.call_args.kwargs["input"])
        self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(set(run.call_args.kwargs["env"]), {"PATH"})
        self.assertIsNone(warm.project_input("opencode", None))

    def test_isolated_provider_matches_the_installed_opencode_profile(self):
        for window in (131072, 262144, 524288, 1048576):
            with self.subTest(window=window):
                self.assert_provider(window)

    def assert_provider(self, window):
        # The model label and optional provider filters change the system text
        # well before the first project path, including in the Agent tab.
        class Captured(Exception):
            pass

        def record(path, value):
            if path.name == "opencode.json":
                config.update(json.loads(value))
                raise Captured

        config = {}
        script = SRC.with_name("nano-prefix.py")
        with (
            patch.object(sys, "argv", [str(script), "opencode", "first"]),
            patch.dict(
                os.environ, {"HOME": "/home/first", "ALZ_NANO_WINDOW": str(window)}
            ),
            patch("socket.if_nameindex", return_value=[(1, "lo")]),
            patch.object(Path, "cwd", return_value=Path("/work")),
            patch.object(Path, "mkdir"),
            patch.object(Path, "write_text", record),
            patch("http.server.ThreadingHTTPServer") as server,
        ):
            server.return_value.__enter__.return_value.server_port = 32123
            with self.assertRaises(Captured):
                runpy.run_path(str(script))

        clients = SRC.parents[1] / "clients"
        label = runpy.run_path(str(clients / "oc-point-default.py"))["label_for"]
        profile = runpy.run_path(str(clients / "oc-mistral-5-nano.py"))
        model = profile["MODEL"]
        ctx, out = map(
            int,
            subprocess.check_output(
                [str(clients / "oc-limits.sh"), model, str(window)], text=True
            ).split()[:2],
        )
        expected = profile["provider"](
            "http://127.0.0.1:32123/v1",
            "unused",
            ctx,
            out,
            label(model, str(window)),
            "2",
        )
        expected["options"]["apiKey"] = "only-a-probe"
        self.assertEqual(config["provider"], {model: expected})
        self.assertEqual(config["model"], f"{model}/{model}")
        self.assertEqual(config["small_model"], config["model"])
        self.assertNotIn("enabled_providers", config)
        self.assertNotIn("disabled_providers", config)

    def test_opencode_uses_the_captured_directory_for_both_pwd_and_cwd(self):
        class Captured(Exception):
            pass

        script = SRC.with_name("nano-prefix.py")
        for project in (None, "/work/offline project"):
            argv = [str(script), "opencode", "first"]
            if project:
                argv.append("--project")
            expected = project or "/work/first"

            def check(command, *, cwd, expected=expected, **kwargs):
                self.assertEqual(command[0], "opencode")
                self.assertEqual(str(cwd), expected)
                self.assertEqual(os.environ["PWD"], expected)
                raise Captured

            with (
                self.subTest(directory=project),
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdin", io.StringIO(json.dumps({"directory": project, "text": ""}))),
                patch.dict(os.environ, {"HOME": "/home/first", "PWD": "/work"}),
                patch("socket.if_nameindex", return_value=[(1, "lo")]),
                patch.object(Path, "cwd", return_value=Path("/work")),
                patch.object(Path, "mkdir"),
                patch.object(Path, "write_text"),
                patch("http.server.ThreadingHTTPServer") as server,
                patch("threading.Thread"),
                patch("subprocess.Popen", side_effect=check),
            ):
                server.return_value.__enter__.return_value.server_port = 32123
                with self.assertRaises(Captured):
                    runpy.run_path(str(script))

    def test_isolated_home_uses_only_an_explicit_project_path(self):
        class Captured(Exception):
            pass

        # Stop just before starting the capture server. Simulate the empty
        # mount namespace and assert that no host path is actually created.
        for directory, hint, expected in (
            (None, None, "/home/first"),
            ("/tmp/work/demo", None, "/home/first"),
            ("/home/demo/projects/one", None, "/home/demo"),
            ("/etc/../home/demo", None, None),
            ("relative/path", None, None),
            ("/mnt/storage/repo", "demo", "/home/demo"),
            ("/tmp/work/demo", "..", None),
            ("/tmp/work/demo", "/home/demo", None),
            ("/tmp/work/demo", "nested/name", None),
            ("/tmp/work/demo", "", None),
        ):
            with self.subTest(directory=directory, hint=hint):
                script = SRC.with_name("nano-prefix.py")
                argv = [str(script), "claude", "first"]
                if directory:
                    argv.append("--project")
                data = {"directory": directory, "text": ""}
                if hint is not None:
                    data["home_name"] = hint
                body = io.StringIO(json.dumps(data))
                made = []

                def remember(p, made=made, **kwargs):
                    made.append(str(p))

                with (
                    patch.object(sys, "argv", argv),
                    patch.object(sys, "stdin", body),
                    patch.dict(os.environ, {"HOME": "/home/first"}),
                    patch("socket.if_nameindex", return_value=[(1, "lo")]),
                    patch.object(Path, "cwd", return_value=Path("/work")),
                    patch.object(Path, "exists", return_value=False),
                    patch.object(Path, "mkdir", remember),
                    patch("http.server.ThreadingHTTPServer", side_effect=Captured),
                ):
                    with self.assertRaises(Captured if expected else SystemExit):
                        runpy.run_path(str(script))
                    self.assertEqual(os.environ["HOME"], expected or "/home/first")
                    self.assertEqual(
                        made, [expected] if expected == "/home/demo" else []
                    )

    def test_home_path_requires_explicit_project_and_only_reaches_claude(self):
        with self.assertRaises(ValueError):
            warm.project_input("claude", None, include_home_path=True)
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as directory,
            patch.object(Path, "home", return_value=Path("/home/dev-example")),
        ):
            root = Path(directory)
            self.assertNotIn(
                "home_name", json.loads(warm.project_input("claude", root))
            )
            self.assertNotIn(
                "home_name",
                json.loads(
                    warm.project_input("opencode", root, include_home_path=True)
                ),
            )
            self.assertEqual(
                json.loads(warm.project_input("claude", root, include_home_path=True)),
                {
                    "directory": str(root.resolve()),
                    "text": "",
                    "home_name": "dev-example",
                },
            )
            with (
                patch.object(Path, "home", return_value=Path("/root")),
                self.assertRaises(ValueError),
            ):
                warm.project_input("claude", root, include_home_path=True)

    def test_project_option_passes_only_the_document_for_this_client(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            p = Path(directory)
            (p / "AGENTS.md").write_text("one")
            (p / "CLAUDE.md").write_text("two")
            (p / ".env").write_text("irrelevant")
            for client, expected in [("opencode", "one"), ("claude", "two")]:
                data = warm.project_input(client, p)
                self.assertEqual(
                    json.loads(data), {"directory": str(p.resolve()), "text": expected}
                )
                fake = subprocess.CompletedProcess([], 0, b"{}")
                with (
                    patch.object(warm, "executable", return_value=Path("/bin/mock")),
                    patch.object(Path, "is_file", return_value=True),
                    patch.object(subprocess, "run", return_value=fake) as run,
                ):
                    warm.collect(client, "first", scope=data)
                self.assertNotIn(directory, run.call_args.args[0])
                self.assertEqual(run.call_args.kwargs["input"], data)
                self.assertIn("--project", run.call_args.args[0])

    def test_git_warmup_copies_only_the_repository_flag(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            root = Path(work).resolve()
            marker = root / ".git"

            def expect(git):
                expected = {"directory": str(root), "text": ""}
                if git:
                    expected["git_root"] = True
                for client in ("opencode", "claude"):
                    self.assertEqual(
                        json.loads(warm.project_input(client, root)), expected
                    )

            expect(False)
            marker.write_bytes(b"gitdir: /some/private/path\xff")
            expect(True)
            marker.unlink()
            marker.symlink_to(root)
            expect(False)
            marker.unlink()
            os.mkfifo(marker)
            expect(False)
            marker.unlink()
            marker.mkdir()
            (marker / "HEAD").write_text("private-branch")
            expect(True)

    def test_project_option_rejects_links_devices_and_oversized_files(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            p = Path(directory)
            f = p / "AGENTS.md"
            original = p / "other"
            original.write_text("not instructions")
            for make in [
                lambda: f.symlink_to(original),
                lambda: f.hardlink_to(original),
                lambda: os.mkfifo(f),
                lambda: f.write_bytes(b"a" * 131073),
            ]:
                make()
                with self.assertRaises((ValueError, OSError)):
                    warm.project_input("opencode", p)
                f.unlink()
        with self.assertRaises(ValueError):
            warm.project_input("opencode", Path.home())
        with self.assertRaises(ValueError):
            warm.project_input("claude", Path("/etc"))

    def test_no_keys_are_sent_to_unverified_ports(self):
        for status, proof in (
            (200, ""),
            (307, ""),
            (401, ""),
            (401, "a" * 64),
            (401, "ä"),
        ):
            with (
                self.subTest(status=status, proof=proof),
                patch.object(warm.http.client, "HTTPConnection") as start,
            ):
                conn = start.return_value
                response = conn.getresponse.return_value
                response.status = status
                response.getheader.return_value = proof
                client = warm.Local(30040, "dummy-bearer")
                self.assertFalse(client.ready())
                with self.assertRaises(RuntimeError):
                    client.request("/tokenize", {"prompt": "private text"})
                self.assertEqual(start.call_args.args, ("127.0.0.1", 30040))
                self.assertEqual(conn.request.call_count, 2)
                for call in conn.request.call_args_list:
                    self.assertEqual(call.args, ("GET", "/v1/models"))
                    self.assertEqual(set(call.kwargs["headers"]), {"X-Alzeo-Warmup"})
                    self.assertNotIn("dummy-bearer", repr(call))
                    self.assertNotIn("private text", repr(call))
                self.assertEqual(conn.close.call_count, 2)
        with self.assertRaises(ValueError):
            warm.Local(30040, "bad\nkey")

    def test_handshake_stays_on_the_verified_connection(self):
        spec = importlib.util.spec_from_file_location(
            "auth", SRC.with_name("vllm_engine_auth.py")
        )
        auth = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(auth)
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "key"
            key.write_text("test-only-key\n")
            with patch.dict(
                os.environ, QWEN38_NANO_WARMUP="1", QWEN38_KEY_FILE=str(key)
            ):
                middleware = auth.RequireKey(None)
        received = []

        class Endpoint(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            close_early = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                headers = [
                    (k.lower().encode(), v.encode()) for k, v in self.headers.items()
                ]
                received.append(
                    (self.client_address, self.headers.get("Authorization"))
                )
                scope = {
                    "client": self.client_address,
                    "method": "GET",
                    "headers": headers,
                }
                if middleware.authorized(scope):
                    self.send_response(200)
                    body = json.dumps({"data": [{"id": warm.MODEL}]}).encode()
                else:
                    self.send_response(401)
                    for k, v in middleware.warm_proof(scope, self.path):
                        self.send_header(k.decode(), v.decode())
                    if self.close_early:
                        self.send_header("Connection", "close")
                    body = b"{}"
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            worker = threading.Thread(
                target=server.serve_forever, args=(0.05,), daemon=True
            )
            worker.start()
            try:
                local = warm.Local(server.server_port, "test-only-key")
                self.assertTrue(local.ready())
                self.assertEqual(
                    received,
                    [(received[0][0], None), (received[0][0], "Bearer test-only-key")],
                )
                self.assertFalse(warm.Local(server.server_port, "another-key").ready())
                Endpoint.close_early = True
                self.assertFalse(local.ready())
                self.assertEqual([auth for _, auth in received[2:]], [None, None])
            finally:
                server.shutdown()
                worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
