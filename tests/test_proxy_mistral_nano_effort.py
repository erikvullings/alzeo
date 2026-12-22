"""Nano reasoning settings and exact prompt lengths at the proxy."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_proxy_vllm_lane import _keep_env, load_proxy  # noqa: E402

NAME = "mistral-5-nano"
CHAT = "/v1/chat/completions"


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
