#!/usr/bin/env python3
"""The two TensorFold lanes (v1.65.0) behind this proxy (v6.71): TensorFold is not SGLang, and the proxy took it for
SGLang, since it names itself "tensorfold" on /v1/models. Each test here is one difference, read in TensorFold's source
at the commit the lanes' image is built from (MiaAI-Lab's recipe, its TensorFold/zig/src/server), and the fake engine
below answers as that source says it does:
  - no /server_info and no /get_server_info (404): its window is the max_model_len of /v1/models, its pool the page pool
    its /metrics publishes with the key (tensorfold:kv_pool_capacity_tokens{pool="main"}), never less than one window,
    or a window for each of its lanes (tensorfold:lanes) when it publishes none; unmeasured, every prompt past 262,144
    tokens was held as "not measured yet";
  - a prompt is counted by its /tokenize, vLLM's shape (messages and tools, or a prompt), which answers {"count": n};
  - a request whose connection closes is cancelled (chat_generation.zig), and there is no /abort_request: closing is
    the abort, where the proxy drained it as on SGLang;
  - a reasoning_effort outside none, minimal, low, medium, high, xhigh and max is refused (fields.zig, a 400), the
    top-level one read before the copy in chat_template_kwargs, and its template (Qwen's for Qwen4) refuses a level beside
    enable_thinking false: the box's Qwen4 mapping reaches it in its words, on both lanes;
  - its sampling is its engine's for a request that sets none, as its unit sets it: this proxy writes none there;
  - System One is not measured there, and the Anthropic thinking.display is not read there;
  - the pair reads the lane's unit as it reads the others': TensorFold's --name and --parallel after its serve, never
    docker's --name, and the revision of the folder it serves.
"""
import http.server
import io
import json
import os
import select
import socket
import sys
import threading
import time
import unittest
from unittest import mock
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_proxy_vllm_lane import KEY, _keep_env, load_proxy  # noqa: E402

QWEN4_FP8 = "qwen4-35b-a3b-fp8"
CYBER = "cyber-frost-35b-fp8"
CHAT = "/v1/chat/completions"
WINDOW = 524288


class FakeTensorFold(http.server.BaseHTTPRequestHandler):
    """tensorfold-native serve, as far as this proxy meets it: /health open, every other route asks the key."""
    protocol_version = "HTTP/1.1"
    served = QWEN4_FP8
    pool = 3485952          # 13,617 pages of 256 rows, the start line of the reference box's run; None: not published
    lanes = 16
    info_hits = []
    counted = []
    bodies = []
    aborts = []
    closed_at = {}
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def refused(self, path):
        if path == "/health":
            return False
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return False
        self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
        return True

    def do_GET(self):
        path = self.path.split("?")[0]
        if self.refused(path):
            return
        if path == "/metrics":
            lines = [f"tensorfold:lanes {FakeTensorFold.lanes}", "tensorfold:requests_running 0"]
            if FakeTensorFold.pool is not None:
                lines += ["# TYPE tensorfold:kv_pool_capacity_tokens gauge",
                          f'tensorfold:kv_pool_capacity_tokens{{pool="main"}} {FakeTensorFold.pool}',
                          'tensorfold:kv_pool_available_tokens{pool="main"} 1000']
            out = ("\n".join(lines) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        elif path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": FakeTensorFold.served, "object": "model",
                                                        "owned_by": "tensorfold", "context_length": WINDOW,
                                                        "max_model_len": WINDOW}]})
        elif path in ("/server_info", "/get_server_info"):
            with FakeTensorFold.lock:
                FakeTensorFold.info_hits.append(path)
            self._json(404, {"error": {"message": "not found"}})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0]
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.refused(path):
            return
        if path == "/abort_request":
            with FakeTensorFold.lock:
                FakeTensorFold.aborts.append(raw)
            self._json(404, {"error": {"message": "not found"}})
            return
        body = json.loads(raw)
        if path == "/tokenize":
            # vLLM's /tokenize: the messages rendered (here a word a token), or a prompt
            text = " ".join(m.get("content") for m in body.get("messages") or () if isinstance(m.get("content"), str))
            n = len((text or body.get("prompt") or "").split())
            with FakeTensorFold.lock:
                FakeTensorFold.counted.append(("messages" in body, n))
            self._json(200, {"count": n, "max_model_len": WINDOW, "tokens": []})
            return
        with FakeTensorFold.lock:
            FakeTensorFold.bodies.append(body)
        first = body["messages"][0]["content"]
        prompt = first if isinstance(first, str) else ""     # a list of parts: images, v6.74
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()
        n = 200 if prompt.startswith("slow") else 2
        try:
            for i in range(n):
                ev = {"id": "chatcmpl-0123456789abcdef", "object": "chat.completion.chunk",
                      "model": FakeTensorFold.served, "choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                self.wfile.flush()
                if n > 2:
                    r, _, _ = select.select([self.connection], [], [], 0.05)
                    if r and not self.connection.recv(1, socket.MSG_PEEK):
                        raise OSError("the client is gone")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            with FakeTensorFold.lock:
                FakeTensorFold.closed_at[prompt] = time.time()


class ThePureParts(unittest.TestCase):
    """What needs no engine: its pool read off its page, its effort, its sampling, System One, the pair's readers."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        cls.mod = load_proxy("kproxy_tensorfold_pure")

    def setUp(self):
        self.mod._SERVED.update(names=(QWEN4_FP8,), engine="tensorfold", ts=time.time())

    def rows(self, window=WINDOW):
        return [{"id": QWEN4_FP8, "owned_by": "tensorfold", "max_model_len": window}]

    def test_its_pool_is_its_page_pool_and_never_less_than_one_window(self):
        page = 'tensorfold:lanes 16\ntensorfold:kv_pool_capacity_tokens{pool="main"} 3485952\n'
        self.assertEqual(self.mod.tensorfold_pool_facts(page, self.rows()), (3485952, WINDOW))
        small = 'tensorfold:kv_pool_capacity_tokens{pool="main"} 4096\n'
        self.assertEqual(self.mod.tensorfold_pool_facts(small, self.rows()), (WINDOW, WINDOW))

    def test_without_a_pool_published_a_window_for_each_lane(self):
        self.assertEqual(self.mod.tensorfold_pool_facts("tensorfold:lanes 16\n", self.rows()), (16 * WINDOW, WINDOW))
        self.assertEqual(self.mod.tensorfold_pool_facts("", self.rows()), (WINDOW, WINDOW))
        # another pool's label, a zero pool, and lanes past reason are no measure
        self.assertEqual(self.mod.tensorfold_pool_facts('tensorfold:kv_pool_capacity_tokens{pool="draft"} 9\n'
                                                        'tensorfold:lanes 999999\n', self.rows()), (WINDOW, WINDOW))

    def test_closing_is_its_abort(self):
        self.assertIn("tensorfold", self.mod.CLOSE_ABORTS)

    def effort(self, body, names=(QWEN4_FP8,)):
        self.mod._SERVED.update(names=names, engine="tensorfold")
        raw = json.dumps(body).encode()
        out, level = self.mod.qwen4_effort(raw, CHAT)
        if level is None:
            return (json.loads(out) if out != raw else None), None
        return json.loads(out), level           # a level already in its place comes back as it was: that is a body too

    def test_every_level_reaches_tensorfold_as_one_it_and_the_template_take(self):
        # TensorFold's own levels (fields.zig): none, minimal, low, medium, high, xhigh, max; the template's: xhigh, high,
        # low and off. The box's mapping, written at the top, where TensorFold reads first.
        want = {"none": "none", "off": "none", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh"}
        for names in ((QWEN4_FP8,), (CYBER,)):
            for level, said in want.items():
                for where in ("top", "kwargs"):
                    with self.subTest(names=names, level=level, where=where):
                        body = {"model": names[0], "messages": []}
                        if where == "top":
                            body["reasoning_effort"] = level
                        else:
                            body["chat_template_kwargs"] = {"reasoning_effort": level}
                        out, got = self.effort(body, names)
                        self.assertEqual(got, level)
                        self.assertEqual(out["reasoning_effort"], said)
                        self.assertNotIn("reasoning_effort", out.get("chat_template_kwargs") or {})
                        if said == "none":
                            self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)
                        elif where == "top":
                            self.assertNotIn("chat_template_kwargs", out)

    def test_the_top_level_wins_there_as_tensorfold_reads_it(self):
        out, level = self.effort({"messages": [], "reasoning_effort": "low",
                                  "chat_template_kwargs": {"reasoning_effort": "ultra"}})
        self.assertEqual((level, out["reasoning_effort"], out["chat_template_kwargs"]), ("low", "low", {}))

    def test_a_level_beside_enable_thinking_false_goes_since_the_template_refuses_the_two(self):
        for level in ("high", "medium", "xhigh"):
            with self.subTest(level=level):
                out, _ = self.effort({"messages": [], "reasoning_effort": level,
                                      "chat_template_kwargs": {"enable_thinking": False}})
                self.assertNotIn("reasoning_effort", out)
                self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})

    def test_an_off_level_wins_over_the_requests_enable_thinking(self):
        out, _ = self.effort({"messages": [], "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": True}})
        self.assertEqual((out["reasoning_effort"], out["chat_template_kwargs"]), ("none", {"enable_thinking": False}))

    def test_another_lane_route_or_shape_goes_as_it_came(self):
        body = {"messages": [], "reasoning_effort": "off"}
        self.assertEqual(self.effort(body, ("some-other-model",)), (None, None))
        self.mod._SERVED.update(names=(QWEN4_FP8,), engine="tensorfold")
        raw = json.dumps(body).encode()
        for path in ("/v1/completions", "/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                self.assertEqual(self.mod.qwen4_effort(raw, path), (raw, None))
        for odd in ({"messages": [], "reasoning_effort": "turbo"}, {"messages": [], "reasoning_effort": 3},
                    {"messages": [], "reasoning_effort": "off", "chat_template_kwargs": "x"}):
            with self.subTest(odd=odd):
                self.assertEqual(self.effort(odd), (None, None))

    def test_on_sglang_the_qwen4_lane_keeps_its_own_form(self):
        self.mod._SERVED.update(names=("qwen4-35b-a3b",), engine="sglang")
        out, _ = self.mod.qwen4_effort(json.dumps({"messages": [], "reasoning_effort": "off"}).encode(), CHAT)
        out = json.loads(out)
        self.assertNotIn("reasoning_effort", out)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})

    def test_what_the_journal_says_each_level_becomes_is_what_was_written(self):
        self.mod._SERVED.update(engine="tensorfold")
        self.assertEqual([self.mod.qwen4_written(x) for x in ("off", "none", "medium", "ultra")],
                         ["none", "none", "high", "xhigh"])
        self.mod._SERVED.update(engine="sglang")
        self.assertEqual([self.mod.qwen4_written(x) for x in ("off", "none")], ["off", "off"])

    def test_their_sampling_is_their_units_with_or_without_the_reasoning(self):
        for names in ((QWEN4_FP8,), (CYBER,)):
            with self.subTest(names=names):
                self.mod._SERVED.update(names=names, engine="tensorfold")
                raw = json.dumps({"messages": [], "chat_template_kwargs": {"enable_thinking": False}}).encode()
                self.assertEqual(self.mod.qwen4_sampling(raw, CHAT), (raw, False))
        # and the SGLang Qwen4 lane still gets the card's set
        self.mod._SERVED.update(names=("qwen4-35b-a3b",), engine="sglang")
        out, filled = self.mod.qwen4_sampling(
            json.dumps({"messages": [], "chat_template_kwargs": {"enable_thinking": False}}).encode(), CHAT)
        self.assertTrue(filled)

    def test_both_lanes_are_qwen4_lanes_and_lanes_of_the_pair(self):
        self.assertTrue(self.mod.qwen4_lane((QWEN4_FP8,)))
        self.assertTrue(self.mod.qwen4_lane((CYBER,)))
        self.assertFalse(self.mod.qwen4_lane(("cyber-frost-35b",)))
        self.assertLessEqual({QWEN4_FP8, CYBER}, self.mod.LANE_NAMES)

    def test_the_anthropic_thinking_display_goes_as_it_came(self):
        self.mod._SERVED.update(engine="tensorfold")
        raw = json.dumps({"model": QWEN4_FP8, "max_tokens": 9, "messages": [],
                          "thinking": {"type": "enabled", "budget_tokens": 4, "display": "updates"}}).encode()
        self.assertEqual(self.mod.thinking_display(raw, "/v1/messages"), (raw, False))

    def test_system_one_is_refused_on_both_lanes(self):
        saved = self.mod.served_models
        self.addCleanup(setattr, self.mod, "served_models", saved)
        for served in (QWEN4_FP8, CYBER):
            self.mod.served_models = lambda s=served: (s,)
            self.mod._SERVED.update(names=(served,), engine="tensorfold")
            for asked in ("jev-latest", served):
                with self.subTest(served=served, asked=asked):
                    with self.assertRaises(self.mod.SystemOneUsage) as e:
                        self.mod.systemone_model(asked)
                    self.assertIn(f"this box serves {served} on TensorFold now", str(e.exception))

    # the command a TensorFold lane's unit runs (systemd/qwen38-qwen4-35b-fp8.service.template), as /proc says it
    CMD = ("/usr/bin/docker run --rm --name qwen38-qwen4-35b-fp8 --gpus all --memory 110g --network host "
           "--mount type=bind,source=/h/.config/qwen38/qwen4-35b-fp8-view/model,"
           "target=/model/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c,readonly "
           "--entrypoint tensorfold-native ghcr.io/hasso5703/tensorfold-miaai@sha256:" + "0" * 64 + " "
           "serve /model/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c "
           "--name qwen4-35b-a3b-fp8 --host 127.0.0.1 --port 30000 --context 524288 --kv-cache fp8 --parallel 16 "
           "--drafter /drafter/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 "
           "--vision --vision-max-images 20 --api-key-file /run/alzeo/api-key")

    def test_the_pair_reads_its_name_slots_and_checkpoint_in_tensorfolds_words(self):
        texts = [self.CMD]
        self.assertEqual(self.mod.names_in(texts), frozenset({QWEN4_FP8}))   # docker's --name is the container's
        self.assertEqual(self.mod.slots_in(texts), 16)
        self.assertEqual(self.mod.revision_in(texts), "aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c")
        # without tensorfold-native, none of its words is read
        other = self.CMD.replace("--entrypoint tensorfold-native ", "")
        self.assertEqual((self.mod.names_in([other]), self.mod.slots_in([other]), self.mod.revision_in([other])),
                         (frozenset(), None, None))


    def test_the_pair_and_the_images_read_its_most_images_after_its_serve(self):
        self.assertEqual(self.mod.tensorfold_max_images([self.CMD]), 20)
        self.assertIsNone(self.mod.tensorfold_max_images([self.CMD.replace("--vision-max-images 20 ", "")]))
        self.assertIsNone(self.mod.tensorfold_max_images([self.CMD.replace("--entrypoint tensorfold-native ", "")]))
        self.assertIsNone(self.mod.tensorfold_max_images([self.CMD, self.CMD.replace("--vision-max-images 20", "--vision-max-images 4")]))


def chat_images(n, last=1, text="look"):
    """An OpenAI chat body of n images: one a turn, the person's message then the model's answer, and the last message,
    the current turn, holding `last` of them."""
    msgs = []
    for i in range(n - last):
        msgs += [{"role": "user", "content": [{"type": "text", "text": f"{text} {i}"},
                                              {"type": "image_url", "image_url": {"url": f"data:image/png;base64,AAA{i}"}}]},
                 {"role": "assistant", "content": f"seen {i}"}]
    msgs.append({"role": "user", "content": [{"type": "text", "text": "and these"}] + [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,BBB{k}"}} for k in range(last)]})
    return {"model": QWEN4_FP8, "messages": msgs}


def urls(j):
    return [b["image_url"]["url"] for m in j["messages"] for b in (m["content"] if isinstance(m["content"], list) else [])
            if isinstance(b, dict) and b.get("type") == "image_url"]


def turns(contents):
    """A conversation of one turn for each content: the person's message, then the model's answer but after the last."""
    msgs = []
    for i, c in enumerate(contents):
        msgs.append({"role": "user", "content": c})
        if i < len(contents) - 1:
            msgs.append({"role": "assistant", "content": f"seen {i}"})
    return msgs


class TheImagesPastItsMost(unittest.TestCase):
    """v6.74: TensorFold takes --vision-max-images images in one request (20 on these lanes), 10 MiB each and 20 MiB in all,
    and refuses past them, every turn after it, which a client that keeps its images (Claude Code, opencode 1, an SDK)
    never leaves. Past them, a conversation keeps its latest images, the current turn's no exception (decision of
    2026-12-23), and the earlier ones are said in words in their place."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        for k in ("PROXY_HOLD_UNITS", "QWEN38_CLIENT_KEYS_FILE"):
            os.environ.pop(k, None)
        cls.mod = load_proxy("kproxy_tensorfold_images")

    def setUp(self):
        self.mod._SERVED.update(names=(QWEN4_FP8,), engine="tensorfold", ts=time.time())

    def trim(self, body, most=20, path=CHAT):
        raw = json.dumps(body).encode()
        out, left = self.mod.tensorfold_images(raw, path, most)
        return raw, out, left

    def test_within_its_most_the_body_goes_as_it_came(self):
        for n in (1, 19, 20):
            raw, out, left = self.trim(chat_images(n))
            self.assertEqual((out, left), (raw, None), n)

    def test_past_its_most_the_latest_go_and_the_earlier_are_said_in_words(self):
        raw, out, left = self.trim(chat_images(24))
        j = json.loads(out)
        self.assertEqual(left, (4, 20))
        self.assertEqual(urls(j), [f"data:image/png;base64,AAA{i}" for i in range(4, 23)] + ["data:image/png;base64,BBB0"])
        person = [m for m in j["messages"] if m["role"] == "user"]
        said = [b["text"] for m in person[:4] for b in m["content"] if b.get("type") == "text" and "image" in b["text"]]
        self.assertEqual(len(said), 4)
        self.assertTrue(all("at most 20" in t for t in said), said)
        self.assertEqual([m["content"][0]["text"] for m in person[:4]], [f"look {i}" for i in range(4)])

    def test_the_latest_twenty_are_kept_as_the_conversation_grows(self):
        for n in range(21, 34):
            _, out, left = self.trim(chat_images(n))
            self.assertEqual((left[0], len(urls(json.loads(out)))), (n - 20, 20), n)

    def test_the_current_turn_keeps_its_latest_too(self):
        # the person's own, sent now, are no exception: a turn of 22 keeps its 20 latest, and the model is told in their
        # place that two are left out and why (decision of 2026-12-23: kept whole, such a turn was refused at every turn
        # in six shapes the reviews found)
        _, out, left = self.trim(chat_images(25, last=22))
        self.assertEqual(left, (5, 20))
        self.assertEqual(urls(json.loads(out)), [f"data:image/png;base64,BBB{k}" for k in range(2, 22)])
        _, out, left = self.trim(chat_images(25, last=18))
        self.assertEqual(left[0], 5)
        self.assertEqual(urls(json.loads(out))[-18:], [f"data:image/png;base64,BBB{k}" for k in range(18)])

    def test_anthropic_tool_results_lose_their_earliest_images_first(self):
        msgs = []
        for i in range(24):
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {}}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": f"CCC{i}"}}]}]})
        raw, out, left = self.trim({"model": QWEN4_FP8, "max_tokens": 8, "messages": msgs}, path="/v1/messages")
        j = json.loads(out)
        blocks = [b for m in j["messages"] if m["role"] == "user" for r in m["content"] for b in r["content"]]
        self.assertEqual(left, (4, 20))
        self.assertEqual([b["type"] for b in blocks], ["text"] * 4 + ["image"] * 20)
        self.assertEqual([b["source"]["data"] for b in blocks[4:]], [f"CCC{i}" for i in range(4, 24)])

    def test_opencode_2s_shape_tool_messages_then_its_attachments_counts_every_image(self):
        # opencode 2 sends a tool result's images in a user message after the tool messages (openai-chat.ts)
        msgs = [{"role": "user", "content": "read them"}]
        for i in range(22):
            msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function",
                      "function": {"name": "read", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": "Image read successfully"},
                     {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,DDD{i}"}}]}]
        raw, out, left = self.trim({"model": QWEN4_FP8, "messages": msgs})
        self.assertEqual(left, (2, 20))
        self.assertEqual(urls(json.loads(out)), [f"data:image/png;base64,DDD{i}" for i in range(2, 22)])
        # an image in a message of the tool role counts as TensorFold counts it (its messages.zig), each the answer to the
        # model's call of an earlier turn
        tool = []
        for i in range(21):
            tool += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function",
                      "function": {"name": "read", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": [
                         {"type": "image_url", "image_url": {"url": f"data:image/png;base64,EEE{i}"}}]}]
        tool.append({"role": "assistant", "content": "read"})
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": tool + [{"role": "user", "content": "go on"}]})
        self.assertEqual(left, (1, 20))

    def test_past_its_bytes_the_latest_that_fit_go_and_an_image_too_big_alone_is_said(self):
        # 20 MiB in all and 10 MiB each (its images.zig), here small: 300 bytes each, 1,000 in all
        with mock.patch.object(self.mod, "TF_IMAGES_BYTES", 1000), mock.patch.object(self.mod, "TF_IMAGE_BYTES", 500):
            img = lambda ch, n: [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + ch * n}}]
            contents = [img(chr(65 + i), 400) for i in range(6)]
            raw, out, left = self.trim({"model": QWEN4_FP8, "messages": turns(contents)})
            self.assertEqual(left, (3, 20))
            self.assertEqual([u[-1] for u in urls(json.loads(out))], ["D", "E", "F"])
            big = list(contents)
            big[3] = img("Z", 800)
            _, out, left = self.trim({"model": QWEN4_FP8, "messages": turns(big[2:])})      # C, Z (600 bytes), E, F
            self.assertEqual([u[-1] for u in urls(json.loads(out))], ["C", "E", "F"])
            self.assertEqual(left, (1, 20))
            # the current turn's own past the bytes, as any other: said in words, and the model told why
            _, out, left = self.trim({"model": QWEN4_FP8, "messages": turns([img("Y", 1600)])})
            self.assertEqual(left, (1, 20))
            self.assertEqual(json.loads(out)["messages"][0]["content"],
                             [{"type": "text", "text": self.mod.TF_IMAGE_SAID.format(most=20)}])

    SHAPES = ((CHAT, lambda d: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + d}}),
              ("/v1/messages", lambda d: {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                       "data": d}}))

    def test_an_earlier_image_past_10_mib_is_said_though_the_body_holds_less_than_20_mib(self):
        # its images.zig refuses an image past 10 MiB decoded, at every turn of a conversation that keeps it: one of
        # 11 MiB in an earlier message and a small one in the last, four "image in 15 MB of body: the earlier one is said
        # in words (found in review, 2026-12-23: within the most and 20 MiB of body, it went as it came)
        big = "A" * (4 * -(-(11 << 20) // 3) - 1) + "="
        for path, image in self.SHAPES:
            body = {"model": QWEN4_FP8, "max_tokens": 8, "messages": [
                {"role": "user", "content": [image(big)]}, {"role": "assistant", "content": "seen"},
                {"role": "user", "content": [{"type": "text", "text": "and this"}, image("BBB0")]}]}
            _, out, left = self.trim(body, path=path)
            self.assertEqual(left, (1, 20), path)
            j = json.loads(out)
            self.assertEqual(j["messages"][0]["content"], [{"type": "text", "text": self.mod.TF_IMAGE_SAID.format(most=20)}],
                             path)
            self.assertEqual(j["messages"][1:], body["messages"][1:], path)

    def test_images_of_10_mib_to_the_byte_and_20_mib_in_all_go_as_they_came(self):
        # its images.zig counts an image's bytes decoded (std.base64 calcSizeForSlice), its padding none of them, and
        # takes 10 MiB each and 20 MiB in all: an earlier image of 10 MiB to the byte with ten small ones in the last
        # message, then two of 10 MiB, go as they came in both shapes (found in review, 2026-12-23: each "==" counted as
        # two bytes, and such an image was said in words where the engine takes it)
        ten = "A" * (4 * -(-(10 << 20) // 3) - 2) + "=="
        self.assertEqual(len(ten) // 4 * 3 - 2, 10 << 20)
        for path, image in self.SHAPES:
            for earlier, last in (([ten], [image(f"BBB{k}") for k in range(10)]), ([ten, ten], [])):
                body = {"model": QWEN4_FP8, "max_tokens": 8,
                        "messages": turns([[image(d)] for d in earlier] + [[{"type": "text", "text": "and these"}] + last])}
                raw, out, left = self.trim(body, path=path)
                self.assertEqual((out == raw, left), (True, None), (path, len(earlier)))

    @staticmethod
    def img(i):
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,AAA{i}"}}

    def test_a_prefill_changes_nothing_the_latest_twenty_go(self):
        # a last message of the model's, its prefill (TensorFold's continue_final_message, Anthropic's prefill), holds no
        # image: the conversation's latest twenty go, wherever they are
        img = self.img
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": [
            {"role": "user", "content": [img(i) for i in range(22)]}, {"role": "assistant", "content": "Sure"}]})
        self.assertEqual(left, (2, 20))
        self.assertEqual(urls(json.loads(out)), [img(i)["image_url"]["url"] for i in range(2, 22)])
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": [
            {"role": "user", "content": [img(i) for i in range(5)]}, {"role": "assistant", "content": "seen"},
            {"role": "user", "content": [img(10 + i) for i in range(18)]}, {"role": "assistant", "content": "Sure"}]})
        self.assertEqual(left, (3, 20))
        self.assertEqual(urls(json.loads(out)), [img(i)["image_url"]["url"] for i in [3, 4] + list(range(10, 28))])

    def test_parallel_tool_results_keep_their_latest_twenty(self):
        # three parallel tool calls, then their three tool messages of 8 images: the latest twenty of the turn go, in the
        # chat shape as in the Anthropic one, and the model is told which four are left out
        img = self.img
        calls = lambda n: {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{k}", "type": "function", "function": {"name": "read", "arguments": "{}"}} for k in range(n)]}
        tools = lambda n, per: [{"role": "tool", "tool_call_id": f"c{k}", "content": [img(per * k + j) for j in range(per)]}
                                for k in range(n)]
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": [{"role": "user", "content": "read them"}, calls(3)]
                                  + tools(3, 8)})
        self.assertEqual(left, (4, 20))
        self.assertEqual(urls(json.loads(out)), [img(i)["image_url"]["url"] for i in range(4, 24)])
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": [
            {"role": "user", "content": [img(100 + i) for i in range(6)]}, {"role": "assistant", "content": "seen"},
            {"role": "user", "content": "now these"}, calls(2)] + tools(2, 8)})
        self.assertEqual(left, (2, 20))
        self.assertEqual(urls(json.loads(out)), [img(i)["image_url"]["url"] for i in list(range(102, 106)) + list(range(16))])

    def test_the_responses_route_loses_its_earliest_images_first(self):
        # the responses route (Codex, the OpenAI Agents SDK): TensorFold's responses_translate.zig makes the input_image
        # parts of a message or of a function_call_output chat images, and at 20 a request a longer conversation was
        # refused at every turn (found in review, 2026-12-23: the route went as it came)
        inp = []
        for i in range(23):
            inp += [{"role": "user", "content": [{"type": "input_text", "text": f"look {i}"},
                                                 {"type": "input_image", "image_url": f"data:image/png;base64,AAA{i}"}]},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"seen {i}"}]}]
        inp += [{"type": "function_call", "call_id": "c0", "name": "read", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c0",
                 "output": [{"type": "input_image", "image_url": "data:image/png;base64,BBB0"}]}]
        raw, out, left = self.trim({"model": QWEN4_FP8, "input": inp}, path="/v1/responses")
        self.assertEqual(left, (4, 20))
        j = json.loads(out)
        parts = [p for e in j["input"] for p in (e.get("content") or e.get("output") or []) if isinstance(p, dict)]
        self.assertEqual([p["image_url"] for p in parts if p["type"] == "input_image"],
                         [f"data:image/png;base64,AAA{i}" for i in range(4, 23)] + ["data:image/png;base64,BBB0"])
        said = [p for p in parts if p["type"] == "input_text" and p["text"] == self.mod.TF_IMAGE_SAID.format(most=20)]
        self.assertEqual(len(said), 4)
        # the current turn past the most, as any other: its latest twenty
        cur = [{"role": "user", "content": [{"type": "input_image", "image_url": f"data:image/png;base64,CCC{i}"}
                                            for i in range(21)]}]
        _, out, left = self.trim({"model": QWEN4_FP8, "input": cur}, path="/v1/responses")
        self.assertEqual(left, (1, 20))

    def test_an_image_is_counted_without_allocating(self):
        # the body is a client's, up to MAX_BODY_BYTES, and the proxy runs under MemoryMax=2G with no swap: a list of the
        # escapes of 30 MiB took 562 MiB (found in review, 2026-12-23). Each %XX is one byte, a % in the last two
        # characters is kept as it is, past 30 MiB the image is too big at once, as TensorFold refuses it unread, and a
        # base64 payload is not copied either
        import tracemalloc
        url = lambda head, d: {"type": "image_url", "image_url": {"url": f"data:image/png{head}," + d}}
        # a header of 64 MiB was copied three times (found in review, 2026-12-23): TensorFold takes 256 characters of it
        long_head = {"type": "image_url", "image_url": {"url": "data:" + "A" * (64 << 20) + ",x"}}
        for block, size in ((url("", "%41" * (10 << 20)), 10 << 20), (url(";base64", "A" * (40 << 20) + "=="), (30 << 20) - 1),
                            (long_head, 0)):
            tracemalloc.start()
            try:
                n = self.mod._tf_image_bytes(block)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual(n, size)
            self.assertLess(peak, 1 << 20, f"{peak} bytes allocated to count {size} bytes")
        self.assertEqual(self.mod._tf_image_bytes(url("", "A%41")), 2)
        self.assertEqual(self.mod._tf_image_bytes(url("", "AB%4")), 4)
        # a % without its two digits: never below a third of the characters, nor negative (found in review, 2026-12-23:
        # 1,000 of them made -996, which widened the budget of the older images)
        self.assertEqual(self.mod._tf_image_bytes(url("", "%" * 1000)), 334)
        self.assertEqual(self.mod._tf_image_bytes(url("", "%%%%%%")), 2)
        self.assertEqual(self.mod._tf_image_bytes(url("", "%41" * ((10 << 20) + 1))), 3 * ((10 << 20) + 1))

    def test_on_the_responses_route_a_prefill_changes_nothing(self):
        # the model's own entries at the end, a reasoning item and a message, hold no image: the latest twenty go
        ii = lambda i: {"type": "input_image", "image_url": f"data:image/png;base64,AAA{i}"}
        tail = [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thinking"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Sure"}]}]
        _, out, left = self.trim({"model": QWEN4_FP8, "input": [{"role": "user", "content": [ii(i) for i in range(22)]}]
                                  + tail}, path="/v1/responses")
        self.assertEqual(left, (2, 20))
        _, out, left = self.trim({"model": QWEN4_FP8, "input": [
            {"role": "user", "content": [ii(i) for i in range(5)]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "seen"}]},
            {"role": "user", "content": [ii(10 + i) for i in range(18)]}] + tail}, path="/v1/responses")
        self.assertEqual(left, (3, 20))

    def test_outputs_recorded_between_two_calls_keep_the_latest_twenty(self):
        # [call a, output a, call b, output b], as some clients record parallel calls: the latest twenty of them all go
        ii = lambda i: {"type": "input_image", "image_url": f"data:image/png;base64,AAA{i}"}
        call = lambda c: {"type": "function_call", "call_id": c, "name": "read", "arguments": "{}"}
        _, out, left = self.trim({"model": QWEN4_FP8, "input": [
            {"role": "user", "content": "read"}, call("a"),
            {"type": "function_call_output", "call_id": "a", "output": [ii(i) for i in range(15)]}, call("b"),
            {"type": "function_call_output", "call_id": "b", "output": [ii(100 + i) for i in range(8)]}]},
            path="/v1/responses")
        self.assertEqual(left, (3, 20))

    def test_a_turn_of_21_images_keeps_its_latest_twenty_however_it_is_written(self):
        # the shapes in which six reviews found a turn kept whole and then refused at every turn (2026-12-23): two texts
        # after it as Claude Code sends a refused turn written after, one text, a reminder, a new message after it, labels
        # between the images, a system message at the end; in each, the oldest image is said in words and the model is
        # told why
        head = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        text = lambda t: {"type": "text", "text": t}
        for path, image in self.SHAPES:
            imgs = [image(f"CCC{i}") for i in range(21)]
            labelled = [b for i, im in enumerate(imgs) for b in (text(f"Image {i}:"), im)] + [text("Which is best?")]
            for last in ([{"role": "user", "content": imgs + [text("look"), text("only the last ones please")]}],
                         [{"role": "user", "content": imgs + [text("look")]}],
                         [{"role": "user", "content": imgs + [text("<system-reminder>x</system-reminder>"), text("look")]}],
                         [{"role": "user", "content": imgs + [text("look")]}, {"role": "user", "content": "the last ones"}],
                         [{"role": "user", "content": labelled}]):
                _, out, left = self.trim({"model": QWEN4_FP8, "max_tokens": 8, "messages": head + last}, path=path)
                self.assertEqual(left, (1, 20), (path, last[-1]["content"] if isinstance(last[-1]["content"], str) else len(last)))
        img = self.img
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": [{"role": "user", "content": [img(i) for i in range(22)]},
                                                                  {"role": "system", "content": "be brief"}]})
        self.assertEqual(left, (2, 20))

    def test_a_payload_that_is_not_ascii_is_past_the_limit(self):
        # TensorFold counts a data URL's payload in UTF-8 bytes once its JSON is decoded: 6 Mi characters of U+00FF are
        # 12 MiB there, past its 10, and were counted 6 here (found in review, 2026-12-23); its string says at once
        # whether it is ASCII, so the payload is not read
        url = lambda d: {"type": "image_url", "image_url": {"url": "data:image/png," + d}}
        self.assertGreater(self.mod._tf_image_bytes(url("\u00ff" * (6 << 20))), self.mod.TF_IMAGE_BYTES)
        src = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA\u00ff"}}
        self.assertGreater(self.mod._tf_image_bytes(src), self.mod.TF_IMAGE_BYTES)
        _, out, left = self.trim({"model": QWEN4_FP8, "messages": turns([[url("\u00ff" * (6 << 20))], [self.img(1)]])})
        self.assertEqual(left, (1, 20))

    def test_a_body_of_8000_blocks_is_read_in_one_pass(self):
        # one image and 8,000 text blocks, one with a \u escape so the shortcuts do not hold: a check per block reading
        # the blocks after it took 4 s of the proxy's one Python thread (found in review, 2026-12-23)
        blocks = [self.img(0)] + [{"type": "text", "text": "x"} for _ in range(7999)] + [{"type": "text", "text": "\u00e9"}]
        raw = json.dumps({"model": QWEN4_FP8, "messages": [{"role": "user", "content": blocks}]}).encode()
        t = time.monotonic()
        self.assertEqual(self.mod.tensorfold_images(raw, CHAT, 20), (raw, None))
        self.assertLess(time.monotonic() - t, 0.5)

    def test_every_route_tensorfold_serves_is_trimmed(self):
        # its routes.zig takes any path ending in /chat/completions, its anthropic.zig and responses.zig /messages (its
        # count too) and /responses with or without /v1 (found in review, 2026-12-23: a client set without /v1 had no
        # trim, refused past 20 images where it took 50)
        for path in ("/chat/completions", "/openai/v1/chat/completions", "/v1/chat/completions/", "/v1/chat/completions/?x=1"):
            self.assertEqual(self.trim(chat_images(24), path=path)[2], (4, 20), path)
        anthropic = {"model": QWEN4_FP8, "max_tokens": 8, "messages": turns(
            [[{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": f"CCC{i}"}}] for i in range(24)])}
        for path in ("/messages", "/v1/messages/", "/v1/messages/count_tokens", "/messages/count_tokens"):
            self.assertEqual(self.trim(anthropic, path=path)[2], (4, 20), path)
        resp = {"model": QWEN4_FP8, "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": f"data:image/png;base64,AAA{i}"} for i in range(24)]}]}
        self.assertEqual(self.trim(resp, path="/responses")[2], (4, 20))
        self.assertEqual(self.trim(resp, path="/v1/responses/")[2], (4, 20))
        self.assertEqual(self.trim(chat_images(24), path="/v1/completions")[2], None)

    def test_an_anthropic_url_source_in_data_is_counted(self):
        # its anthropic_translate.zig takes a url source as an image URL, a data: one decoded and limited as any other
        # (found in review, 2026-12-23: counted as nothing, an earlier one of 11 MiB kept and refused at every turn)
        big = "data:image/png;base64," + "A" * (4 * -(-(11 << 20) // 3) - 1) + "="
        url = lambda u: [{"type": "image", "source": {"type": "url", "url": u}}]
        self.assertEqual(self.mod._tf_image_bytes(url(big)[0]), 11 << 20)
        self.assertEqual(self.mod._tf_image_bytes(url("https://example.com/a.png")[0]), 0)
        _, out, left = self.trim({"model": QWEN4_FP8, "max_tokens": 8, "messages": turns([url(big), url("data:image/png;base64,BBBB")])},
                                 path="/v1/messages")
        self.assertEqual(left, (1, 20))

    def test_every_trim_is_one_at_a_time(self):
        # a trim holds about twice its body more than the body's reservation counts: trims at once, of bodies within
        # that budget, could take the proxy past its MemoryMax=2G (found in review, 2026-12-23: past 32 MiB alone, then
        # every size); the lock is released after each, a refusal of the parse included
        held = []
        real = self.mod._tf_trim
        def trim(body, most, responses):
            held.append(self.mod._TF_ONE_TRIM.locked())
            return real(body, most, responses)
        with mock.patch.object(self.mod, "_tf_trim", trim):
            for body in (json.dumps(chat_images(24)).encode(), json.dumps(chat_images(24, text="x" * 500)).encode()):
                self.assertEqual(self.mod.tensorfold_images(body, CHAT, 20)[1], (4, 20))
            bad = b'{not json ' + b'"image' * 25
            self.assertEqual(self.mod.tensorfold_images(bad, CHAT, 20), (bad, None))
        self.assertEqual(held, [True, True, True])
        self.assertFalse(self.mod._TF_ONE_TRIM.locked())

    def test_a_key_written_with_an_escape_is_read(self):
        # "\u0069mage_url" decodes to image_url: the byte scans did not see it, the body went as it came and the engine
        # refused it at every turn (found in review, 2026-12-23)
        raw = json.dumps(chat_images(24)).encode().replace(b'"image_url"', b'"\\u0069mage_url"')
        self.assertNotIn(b'"image', raw)
        out, left = self.mod.tensorfold_images(raw, CHAT, 20)
        self.assertEqual(left, (4, 20))
        self.assertEqual(len(urls(json.loads(out))), 20)
        few = json.dumps(chat_images(3)).encode().replace(b'"image_url"', b'"\\u0069mage_url"')
        self.assertEqual(self.mod.tensorfold_images(few, CHAT, 20), (few, None))       # read, and within its most

    def test_a_percent_encoded_image_is_counted_as_tensorfold_decodes_it(self):
        # its images.zig decodes a data URL without base64 byte by byte, each %XX one byte (dataBytesOf): an earlier image
        # of 5 MiB written as %XX, 15 MiB of text, goes as it came; one of 11 MiB written as plain bytes is said in words,
        # and so is one of 10.5 MiB within the most and the bound of the fast path (found in review, 2026-12-23)
        def body(payload):
            return {"model": QWEN4_FP8, "messages": turns([
                [{"type": "image_url", "image_url": {"url": "data:image/png," + payload}}], [self.img("BBB")]])}
        raw, out, left = self.trim(body("%41" * (5 << 20)))
        self.assertEqual((out == raw, left), (True, None))
        for size in (11 << 20, (21 << 20) // 2):
            _, out, left = self.trim(body("A" * size))
            self.assertEqual(left, (1, 20), size)

    def test_another_engine_route_or_doubt_goes_as_it_came(self):
        body = chat_images(24)
        raw = json.dumps(body).encode()
        with mock.patch.object(self.mod, "unit_texts", lambda: []):
            self.assertEqual(self.mod.tensorfold_images(raw, CHAT, None), (raw, None))   # no unit says its most
        self.assertEqual(self.mod.tensorfold_images(raw, "/v1/completions", 20), (raw, None))
        self.assertEqual(self.mod.tensorfold_images(raw, CHAT, 0), (raw, None))              # no most
        bad = b'{not json ' + b'"image' * 25        # past its most, so read, and no JSON (found in review, 2026-12-23:
        self.assertEqual(self.mod.tensorfold_images(bad, CHAT, 20), (bad, None))   # most 0 had returned before reading)
        self.mod._SERVED.update(engine="sglang")
        self.assertEqual(self.mod.tensorfold_images(raw, CHAT, 20), (raw, None))

class TheLane(unittest.TestCase):
    """The proxy in front of the fake engine."""

    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        cls.engine = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeTensorFold)
        cls.engine.daemon_threads = True
        threading.Thread(target=cls.engine.serve_forever, daemon=True).start()
        os.environ["UPSTREAM"] = f"http://127.0.0.1:{cls.engine.server_port}"
        for k in ("QWEN38_CLIENT_KEYS_FILE", "QWEN38_UPSTREAM_API_KEY", "PROXY_HOLD_UNITS",
                  "PROMPT_CEILING_TOKENS", "FLASH_PROMPT_CEILING_TOKENS"):
            os.environ.pop(k, None)
        cls.mod = load_proxy("kproxy_tensorfold_lane")
        cls.mod._api_key = lambda: KEY
        cls.lines = []
        cls.mod.log = lambda msg: cls.lines.append(f"[proxy] {msg}")
        cls.err = redirect_stderr(io.StringIO())
        cls.err.__enter__()
        cls.proxy = cls.mod.Server(("127.0.0.1", 0), cls.mod.H)
        threading.Thread(target=cls.proxy.serve_forever, daemon=True).start()
        cls.port = cls.proxy.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.err.__exit__(None, None, None)
        cls.proxy.shutdown()
        cls.proxy.server_close()
        cls.engine.shutdown()
        cls.engine.server_close()

    def setUp(self):
        FakeTensorFold.served, FakeTensorFold.pool, FakeTensorFold.lanes = QWEN4_FP8, 3485952, 16
        with FakeTensorFold.lock:
            for x in (FakeTensorFold.info_hits, FakeTensorFold.counted, FakeTensorFold.bodies, FakeTensorFold.aborts):
                x.clear()
            FakeTensorFold.closed_at.clear()
        self.mod.FLASH_PROMPT_CEILING_TOKENS = 0
        self.mod.invalidate_pool()

    def post(self, body, read_all=True):
        raw = json.dumps(body).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        s.sendall(f"POST {CHAT} HTTP/1.1\r\nHost: p\r\nAuthorization: Bearer {KEY}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw)
        if not read_all:
            return s
        s.settimeout(30)
        got = b""
        while True:
            c = s.recv(65536)
            if not c:
                break
            got += c
        s.close()
        return got

    def test_its_pool_and_window_are_read_off_its_metrics_and_models_with_the_key(self):
        pool = self.mod.pool_tokens()
        self.assertEqual((pool, self.mod._POOL["window"]), (3485952, WINDOW))
        self.assertEqual((self.mod._SERVED["names"], self.mod._SERVED["engine"]), ((QWEN4_FP8,), "tensorfold"))
        self.assertFalse(self.mod.wedge_possible(pool))
        # SGLang's routes asked once, both 404, then never again for this engine
        self.mod._POOL.update(ts=0.0)
        self.mod.pool_tokens()
        self.assertEqual(FakeTensorFold.info_hits, ["/server_info", "/get_server_info"])

    def test_a_long_prompt_is_counted_by_its_tokenize_and_judged_by_that_count(self):
        # one lane, no pool published: the pool is one window, and a prompt the bytes' average nominates is counted
        FakeTensorFold.pool, FakeTensorFold.lanes = None, 1
        limit = int(WINDOW * (1.0 - self.mod.OVERSIZE_MARGIN_FRAC))
        # 2 MB of 400,000 words: past the limit by its bytes, under it by the engine's count, relayed
        got = self.post({"model": QWEN4_FP8, "stream": True, "messages": [{"role": "user", "content": "word " * 400000}]})
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:200])
        self.assertIn(b"[DONE]", got)
        self.assertEqual(FakeTensorFold.counted, [(True, 400000)])
        # 600,000 words: past it by the count, refused as a context overflow the clients recognise
        got = self.post({"model": QWEN4_FP8, "stream": True, "messages": [{"role": "user", "content": "word " * 600000}]})
        self.assertTrue(got.startswith(b"HTTP/1.1 400"), got[:200])
        self.assertIn(b"context_length_exceeded", got)
        self.assertIn(b"600000 prompt tokens (counted by the engine)", got)
        self.assertEqual(len(FakeTensorFold.bodies), 1)
        self.assertLess(limit, 600000)

    def test_a_client_that_leaves_ends_the_generation_by_closing_never_by_an_abort_route(self):
        s = self.post({"model": QWEN4_FP8, "stream": True, "messages": [{"role": "user", "content": "slow essay"}]},
                      read_all=False)
        s.settimeout(10)
        s.recv(4096)
        t0 = time.time()
        s.close()
        end = time.time() + 5
        while time.time() < end and "slow essay" not in FakeTensorFold.closed_at:
            time.sleep(0.05)
        self.assertIn("slow essay", FakeTensorFold.closed_at, "the engine never saw its connection close")
        self.assertLess(FakeTensorFold.closed_at["slow essay"] - t0, 2.0)
        self.assertEqual(FakeTensorFold.aborts, [])
        # the proxy logs that line from its own thread, after the engine saw the close: under load (CI runs
        # several suites side by side) it can land after the assert read self.lines, and the test failed at
        # random there (12/12, v1.66.2's CI) ; wait for it, like the engine's close above, not an immediate read
        end = time.time() + 5
        while time.time() < end and "closing the upstream: TensorFold stops what it generates" not in "\n".join(self.lines):
            time.sleep(0.05)
        self.assertIn("closing the upstream: TensorFold stops what it generates", "\n".join(self.lines))

    def test_an_off_level_reaches_it_as_none(self):
        FakeTensorFold.served = CYBER
        got = self.post({"model": CYBER, "stream": True, "reasoning_effort": "off",
                         "messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:200])
        sent = FakeTensorFold.bodies[-1]
        self.assertEqual((sent["reasoning_effort"], sent["chat_template_kwargs"]), ("none", {"enable_thinking": False}))
        for k in ("temperature", "top_p", "presence_penalty"):
            self.assertNotIn(k, sent)


    def test_a_conversation_past_its_most_images_reaches_it_with_its_latest(self):
        # the unit the proxy reads says 20, as the lanes' units do
        with mock.patch.object(self.mod, "unit_texts", lambda: [ThePureParts.CMD]):
            got = self.post(dict(chat_images(24), stream=False))
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:200])
        sent = FakeTensorFold.bodies[-1]
        self.assertEqual(len(urls(sent)), 20)
        self.assertEqual(urls(sent)[-1], "data:image/png;base64,BBB0")
        self.assertEqual(sum("left out" in line for line in self.lines), 1)

if __name__ == "__main__":
    unittest.main()
