"""Nano reasoning settings and exact prompt lengths at the proxy."""

import base64
import io
import json
import os
import struct
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_proxy_vllm_lane import _keep_env, load_proxy  # noqa: E402

NAME = "mistral-5-nano"
CHAT = "/v1/chat/completions"


def png(w, h, pad):
    """A PNG header of w x h, then pad bytes: the proxy reads the size from the header, the bytes are the body's."""
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sIIBBBBB", 13, b"IHDR", w, h, 8, 2, 0, 0, 0)
                            + b"\0" * pad).decode()


def opencode_turns(images, pad=0):
    """A conversation as OpenCode 2.5.1 sends it to a model whose id names mistral (its OpenAI Chat converter, read
    in its binary on 2026-12-23): a turn that only calls a tool has content null, a tool result is followed by the
    assistant's "Done.", and the image the tool read comes in a user message of its own."""
    msgs = [{"role": "system", "content": "You are opencode."}, {"role": "user", "content": "Read the maps."}]
    for i in range(images):
        cid = f"read{i:05d}"
        msgs += [{"role": "assistant", "content": None,
                  "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": cid, "content": "Image read successfully"},
                 {"role": "assistant", "content": "Done."},
                 {"role": "user", "content": [{"type": "image_url",
                                               "image_url": {"url": "data:image/png;base64," + png(64, 64, pad)}}]}]
    return msgs


def nano_tokenize(req, timeout=None):
    """The Nano engine's /tokenize as measured on the box (2026-12-23): an assistant turn of content null that calls
    tools is a 400 there ("tool_calls must be a list, got ValidatorIterator": that route skips the tool_calls
    conversion the chat route makes for a Mistral tokenizer), the same turn without the key is counted."""
    sent = json.loads(req.data)
    if any(m.get("role") == "assistant" and "content" in m and m["content"] is None and m.get("tool_calls")
           for m in sent.get("messages", ())):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error": {}}'))
    answer = Mock()
    answer.read.return_value = b'{"count": 77}'
    return answer


class NanoEffort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _keep_env(cls)
        os.environ["UPSTREAM"] = "http://127.0.0.1:9"
        cls.proxy = load_proxy("kproxy_nano_effort")

    def setUp(self):
        self.proxy._SERVED.update(names=(NAME,), engine="vllm")

    def convert(self, obj, path=CHAT):
        data = json.dumps(obj).encode()
        out, level = self.proxy.nano_effort(data, path)
        self.assertEqual(self.proxy.nano_effort(out, path), (out, None))
        if level is None:
            self.assertIs(data, out)
        return json.loads(out)

    def test_completion_ids_are_already_counted(self):
        p = self.proxy
        url = "/v1/completions?stream=true"
        ids = [0, 9969, 30046, 1046]
        data = json.dumps({"model": NAME, "prompt": ids, "add_special_tokens": False}).encode()
        with patch.object(p, "_api_key", return_value="unused"), patch.object(p.urllib.request, "urlopen") as send:
            self.assertEqual(p.tokenize_count(data, url), len(ids))
            body = json.dumps({"model": NAME, "prompt": ids * 131068, "max_tokens": 16}).encode()
            self.assertEqual(p.tokenize_count(body, "/v1/completions"), 524272)
            with patch.object(p, "COUNT_BODY_MAX_BYTES", 12), self.assertRaises(p.TooLongToCount):
                p.tokenize_count(data, url)
            send.assert_not_called()

    def test_completion_ids_still_enforce_the_pool_limit(self):
        p = self.proxy
        handler = Mock(path="/v1/completions", _pair_alt=None, _peer="test")
        handler._floor_refused.return_value = False
        # Stop exactly after the size guard. No generation leaves the test.
        handler._stopped_now.return_value = True
        pool = 20000
        with patch.object(p, "pool_tokens", return_value=pool), patch.object(p, "floor_refusal", return_value=None), \
                patch.object(p, "_api_key", return_value="unused"), patch.object(p, "log"), \
                patch.object(p, "lane_ceiling", return_value=0), patch.object(p.urllib.request, "urlopen") as send:
            limit = p.prompt_limit(pool)
            for n in (limit, limit + 1):
                body = json.dumps({"model": NAME, "prompt": [30046] * n}).encode()
                self.assertGreater(p.nomination_estimate(len(body), pool), limit)
                p.H._forward(handler, body, False)
                if n == limit:
                    handler._answer.assert_not_called()
                    handler._stopped_now.assert_called_once()
            send.assert_not_called()
            handler._answer.assert_called_once()
            code, _, data = handler._answer.call_args.args
            error = json.loads(data)["error"]
            self.assertEqual((code, error["code"]), (400, "context_length_exceeded"))
            self.assertIn(f"{limit + 1} prompt tokens", error["message"])
            self.assertNotIn("counted by the engine", error["message"])

    def test_other_prompts_still_use_tokenizer(self):
        p = self.proxy
        url = "/v1/completions"
        with patch.object(p, "_api_key", return_value="unused"), patch.object(p.urllib.request, "urlopen") as send:
            send.return_value.read.return_value = b'{"count": 61}'

            def upstream(path=url, **args):
                doc = {"model": NAME, "prompt": [0, 1], **args}
                self.assertEqual(p.tokenize_count(json.dumps(doc).encode(), path), 61)
                send.assert_called_once()
                send.reset_mock()

            for value in ([], "", "text", [True], [-1], [1.5], [2, "text"], [[1], [2]]):
                upstream(prompt=value)
            for key in ("messages", "suffix", "image_data", "video_data", "audio_data",
                        "prompt_embeds", "truncate_prompt_tokens", "mm_payload", "session_id"):
                upstream(**{key: [] if key == "messages" else 1})
            upstream(CHAT)
            upstream(model="another-model")
            p._SERVED.update(names=("another-model",))
            upstream()
            p._SERVED.update(names=(NAME,), engine="sglang")
            upstream()

    def test_ceiling_is_independent_of_completion_id_whitespace(self):
        p = self.proxy
        with patch.object(p, "pool_tokens", return_value=2000000), patch.dict(p._POOL, window=1048576), \
                patch.object(p, "floor_refusal", return_value=None), patch.object(p, "_api_key", return_value=""), \
                patch.object(p, "PROMPT_CEILING_TOKENS", 500), patch.object(p, "FLASH_PROMPT_CEILING_TOKENS", 0), \
                patch.object(p, "log"), patch.object(p.urllib.request, "urlopen") as send:
            self.assertFalse(p.wedge_possible(p.pool_tokens()))
            for n in (500, 501):
                for sep in ((",", ":"), (", ", ": ")):
                    with self.subTest(count=n, sep=sep):
                        body = json.dumps({"model": NAME, "prompt": [1] * n}, separators=sep).encode()
                        handler = Mock(path="/v1/completions", _pair_alt=None, _peer="test")
                        handler._floor_refused.return_value = False
                        handler._stopped_now.return_value = True
                        p.H._forward(handler, body, False)
                        if n == 500:
                            handler._answer.assert_not_called()
                            handler._stopped_now.assert_called_once()
                        else:
                            handler._answer.assert_called_once()
                            status, _, error = handler._answer.call_args.args
                            self.assertEqual(status, 400)
                            self.assertIn("501 prompt tokens", json.loads(error)["error"]["message"])
            send.assert_not_called()

    def test_guard_recounts_the_selected_effort_and_tools(self):
        p = self.proxy
        with patch.object(p, "_api_key", return_value="unused"), patch.object(p.urllib.request, "urlopen") as send:
            send.return_value.read.return_value = b'{"count": 51, "input_tokens": 62}'
            base = {"model": NAME, "messages": [{"role": "user", "content": "Hi"}], "tools": [{"name": "time"}]}
            for level in ("low", "high", "max"):
                for path, opts, expected in (
                    (CHAT, {"reasoning_effort": level, "add_generation_prompt": True}, 51),
                    ("/v1/messages", {"output_config": {"effort": level}}, 62),
                ):
                    request = {**base, **opts}
                    data = json.dumps({**request, "stream": True, "max_tokens": 64}).encode()
                    with self.subTest(path=path, effort=level):
                        self.assertEqual(p.tokenize_count(data, path), expected)
                        self.assertEqual(json.loads(send.call_args.args[0].data), request)
            p._SERVED.update(names=("other",))
            self.assertEqual(p.tokenize_count(data, path), 62)
            self.assertNotIn("output_config", json.loads(send.call_args.args[0].data))

    def test_a_turn_that_only_calls_tools_is_counted(self):
        # 2026-12-23, OpenCode 2.5.1 on the box: its 11.3 MB chat of images was refused as about 4.5 million tokens,
        # where it was some 400,000, because the engine could not count it and the size decided
        p = self.proxy
        msgs = opencode_turns(3)
        data = json.dumps({"model": NAME, "messages": msgs, "stream": True}).encode()
        with patch.object(p, "_api_key", return_value="unused"), \
                patch.object(p.urllib.request, "urlopen", side_effect=nano_tokenize) as send:
            self.assertEqual(p.tokenize_count(data, CHAT), 77 + 3 * p._image_tokens(64, 64))
        sent = json.loads(send.call_args.args[0].data)["messages"]
        calls = [m for m in sent if m.get("tool_calls")]
        self.assertEqual(len(calls), 3)
        self.assertEqual([m for m in calls if "content" in m], [])        # left out, the None the chat route reads
        self.assertEqual([m["tool_calls"] for m in calls], [m["tool_calls"] for m in msgs if m.get("tool_calls")])
        self.assertEqual([m["content"] for m in sent if m["role"] == "assistant" and not m.get("tool_calls")],
                         ["Done."] * 3)
        # only that shape: a null turn that calls nothing, or an empty list of calls, goes as it came (the engine
        # refuses both with or without the key, the chat route as its count does)
        for odd in ({"role": "assistant", "content": None}, {"role": "assistant", "content": None, "tool_calls": []}):
            with self.subTest(turn=odd), patch.object(p, "_api_key", return_value="unused"), \
                    patch.object(p.urllib.request, "urlopen", side_effect=nano_tokenize) as send:
                body = json.dumps({"model": NAME, "messages": [{"role": "user", "content": "Hi"}, odd,
                                                               {"role": "user", "content": "Go on"}]}).encode()
                p.tokenize_count(body, CHAT)
                self.assertEqual(json.loads(send.call_args.args[0].data)["messages"][1], odd)
        # another lane's engine counts the body as its client wrote it
        p._SERVED.update(names=("qwen3.8-27b",), engine="sglang")
        with patch.object(p, "_api_key", return_value="unused"), patch.object(p.urllib.request, "urlopen") as send:
            send.return_value.read.return_value = b'{"count": 77}'
            p.tokenize_count(data, CHAT)
        self.assertEqual([m["content"] for m in json.loads(send.call_args.args[0].data)["messages"]
                          if m.get("tool_calls")], [None] * 3)

    def guard(self, path, body, pool=100_000):
        """The size guard on this body while the engine cannot count it: the refusal's message, or None."""
        p = self.proxy
        handler = Mock(path=path, _pair_alt=None, _peer="test")
        handler._floor_refused.return_value = False
        handler._stopped_now.return_value = True          # stop right after the guard: no generation leaves the test
        failed = urllib.error.HTTPError("http://engine/tokenize", 400, "Bad Request", {}, io.BytesIO(b"{}"))
        with patch.object(p, "pool_tokens", return_value=pool), patch.object(p, "floor_refusal", return_value=None), \
                patch.object(p, "_api_key", return_value="unused"), patch.object(p, "log"), \
                patch.object(p, "lane_ceiling", return_value=0), \
                patch.object(p.urllib.request, "urlopen", side_effect=failed) as send:
            self.assertGreater(p.nomination_estimate(len(body), pool), p.prompt_limit(pool))
            p.H._forward(handler, body, False)
            send.assert_called_once()                       # asked to count, it could not
        if handler._answer.called:
            return json.loads(handler._answer.call_args.args[2])["error"]["message"]
        handler._stopped_now.assert_called_once()
        return None

    def test_a_count_that_fails_prices_images_as_images(self):
        # 4 images of 80 kB of base64: 128,000 tokens by size, against 92,000 usable, where they cost 48 and the
        # text some 800
        self.assertIsNone(self.guard(CHAT, json.dumps({"model": NAME, "messages": opencode_turns(4, pad=60_000),
                                                       "stream": True}).encode()))
        # Claude Code's, the images inside its tool results
        msgs = [{"role": "user", "content": "Read the maps."}]
        for i in range(4):
            msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "read", "input": {}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": [
                         {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                      "data": png(64, 64, 60_000)}}]}]}]
        self.assertIsNone(self.guard("/v1/messages", json.dumps({"model": NAME, "max_tokens": 64,
                                                                  "messages": msgs}).encode()))

    def test_a_count_that_fails_still_judges_text_by_its_size(self):
        message = self.guard(CHAT, json.dumps({"model": NAME, "messages": [
            {"role": "user", "content": "word " * 60_000}]}).encode())
        self.assertIn("by size", message)
        # an image by a link has no bytes in the body to price, one whose header is not read no known cost, and
        # another medium no bound: their bytes are judged as before
        link = {"type": "image_url", "image_url": {"url": "https://example.com/" + "a" * 300_000 + ".png"}}
        unread = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUFB" * 80_000}}
        pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                              "data": base64.b64encode(b"%PDF-1.7\n" + b"\0" * 240_000).decode()}}
        for path, part in ((CHAT, link), (CHAT, unread), ("/v1/messages", pdf)):
            with self.subTest(part=str(part)[:60]):
                self.assertIn("by size", self.guard(path, json.dumps({"model": NAME, "max_tokens": 64, "messages": [
                    {"role": "user", "content": [part]}]}).encode()))

    def test_nano_image_tokens_use_the_merged_grid_with_row_markers(self):
        p = self.proxy
        for width, height, tokens in ((1, 1, 2), (28, 29, 4), (29, 28, 3), (1920, 1080, 56*31),
                                      (1080, 1920, 32*55), (5000, 2, 56), (2000, 2000, 56*55)):
            with self.subTest(width=width, height=height):
                self.assertEqual(p._image_tokens(width, height), tokens)
        self.assertEqual(p._image_ceiling(), 56*55)
        self.assertIsNone(p._image_tokens(0, 33))

    def test_chat_and_counts(self):
        levels = {"none": "low", "minimal": "low", "low": "low", "medium": "high",
                  "high": "high", "xhigh": "max", "max": "max"}
        for path in (CHAT, CHAT + "?stream=1", "/tokenize", "/v1/tokenize"):
            for value, expected in levels.items():
                with self.subTest(path=path, level=value):
                    top = {"reasoning_effort": value}
                    for obj in (top, {"chat_template_kwargs": top}):
                        self.assertEqual(self.convert(obj, path), {"reasoning_effort": expected})

    def test_anthropic_keeps_schema(self):
        for path in ("/v1/messages", "/v1/messages/count_tokens?beta=true"):
            conf = {"format": {"type": "json_schema", "schema": {"type": "boolean"}}}
            self.assertEqual(self.convert({"output_config": dict(conf, effort="xhigh")}, path),
                             {"output_config": dict(conf, effort="max")})

    def test_messages_ignore_effort_in_content_and_non_object_output_config(self):
        for route in ("/v1/messages?beta=true", "/v1/messages/count_tokens"):
            message = {"role": "user", "content": "effort"}
            for extra in ({}, {"output_config": None}, {"output_config": ["effort"]},
                          {"output_config": {"effort": 42}}, {"output_config": {"effort": "future"}}):
                with self.subTest(route=route, extra=extra):
                    payload = {"model": NAME, "messages": [message], **extra}
                    self.assertEqual(self.convert(payload, route), payload)

    def test_idempotent_and_preserves_input(self):
        opts = {"enable_thinking": False, "reasoning_effort": "max"}
        msg = [{"role": "user", "content": "é • 2"}]
        data = {"messages": msg, "chat_template_kwargs": opts, "stream": True}
        self.assertEqual(self.convert(data), {"messages": msg, "reasoning_effort": "low", "stream": True})
        opts.pop("enable_thinking")
        data["reasoning_effort"] = "high"
        self.assertEqual(self.convert(data), {"messages": msg, "reasoning_effort": "high", "stream": True})

    def test_isolation(self):
        data = {"model": NAME, "reasoning_effort": "medium"}
        self.assertEqual(self.convert(data, "/v1/completions"), data)
        self.assertEqual(self.convert(data, CHAT + "/intro"), data)
        self.proxy._SERVED.update(names=("qwen3.8-flash-next",), engine="sglang")
        self.assertEqual(self.convert(data), data)
        self.proxy._SERVED.update(names=(), engine="")
        self.assertEqual(self.convert(data)["reasoning_effort"], "high")
        self.assertEqual(self.convert({"reasoning_effort": "medium"}), {"reasoning_effort": "medium"})

    def test_leave_unknown_options_to_server(self):
        for obj in ({"chat_template_kwargs": {"reasoning_effort": "minimal", "tools": []}},
                    {"reasoning_effort": ["low"]}, {"chat_template_kwargs": {"enable_thinking": "false"}},
                    {"chat_template_kwargs": 9}, {"reasoning_effort": "ultra"},
                    {"chat_template": "{{messages}}"}, {"messages": [{"text": "effort"}]}, [42]):
            self.assertEqual(self.convert(obj), obj)
        for raw in (b"{", b'{"chat_template_kwargs":', b'{"effort": "\xff"}'):
            self.assertEqual(self.proxy.nano_effort(raw, CHAT), (raw, None))


if __name__ == "__main__":
    unittest.main()
