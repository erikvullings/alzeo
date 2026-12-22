"""Translate only the reasoning switches supported by Nano's tokenizer."""

import json
import os
import sys
import unittest
from pathlib import Path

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
