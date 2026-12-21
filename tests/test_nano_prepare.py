"""Exercise the fixed task recipe offline, with invented examples only."""

import gzip
import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PREP = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "prepare-nano.py"))


class TestNanoPrepare(unittest.TestCase):
    def test_bad_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "data.bin"
            file.write_bytes(b"test")
            expected = hashlib.sha256(b"test").hexdigest()
            self.assertEqual(PREP["verified"](file, expected), b"test")
            file.write_bytes(b"Test")
            with self.assertRaises(ValueError):
                PREP["verified"](file, expected)

    def test_all_or_no_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "set"
            with self.assertRaises(ValueError):
                PREP["write"]({"a": b"data"}, out)
            self.assertFalse(out.exists())
            row = hashlib.sha256(b"data").hexdigest() + "  a\n"
            h = hashlib.sha256(row.encode()).hexdigest()
            with patch.dict(PREP["write"].__globals__, MANIFEST=h):
                PREP["write"]({"a": b"data"}, out)
                self.assertEqual((out / "manifest.sha256").read_text(), row)
                with self.assertRaises(FileExistsError):
                    PREP["write"]({"a": b"data"}, out)

    def test_keys_do_not_go_to_the_model(self):
        raw = b'{"task_id":"secret", "prompt":"def f():", "canonical_solution":"hidden"}\n'
        ((request, key),) = PREP["humaneval"](gzip.compress(raw))
        self.assertIn("def f():", json.dumps(request))
        self.assertNotIn("hidden", json.dumps(request))
        self.assertNotIn("secret", json.dumps(request))
        self.assertEqual(key["task"], "secret")
        self.assertEqual(request["temperature"], 1.0)
        self.assertEqual(request["seed"], 71000)
        self.assertEqual(request["max_tokens"], 4096)

    def test_gsm_excludes_calibration(self):
        raw = b'{"question":"Add two and two.", "answer":"#### 4"}\n' * 1319
        pairs = list(PREP["gsm"](raw))
        ids = {key["source"] for request, key in pairs}
        self.assertEqual(len(ids), 512)
        self.assertGreaterEqual(min(ids), 300)
        self.assertLess(max(ids), 1319)
        self.assertEqual(pairs[-1][0]["seed"], 71511)
        self.assertEqual(pairs[-1][1]["answer"], "4")

    def test_vision_has_balanced_choices_and_separate_answer_key(self):
        count = 0

        def image(rng, group, index, font):
            nonlocal count
            count += 1
            return str(count).encode(), "Which?", "one", ["two", "three", "four"]

        with patch.dict(PREP["vision"].__globals__, visual_case=image):
            pairs = list(PREP["vision"](b"font"))
        self.assertEqual(len(pairs), 128)
        for group in ("digits", "count", "color", "position"):
            choices = [key["answer"] for _, key in pairs if key["group"] == group]
            self.assertEqual(sorted(choices), sorted("ABCD" * 8))
        for i, (request, key) in enumerate(pairs):
            self.assertEqual(request["temperature"], 0.0)
            self.assertEqual(request["min_p"], 0.0)
            self.assertEqual(request["max_tokens"], 2048)
            self.assertEqual(request["seed"], 71000 + i)
            content = request["messages"][0]["content"]
            self.assertIn(key["answer"] + ". one", content[0]["text"].splitlines())
            self.assertEqual(content[1]["type"], "image_url")
            self.assertNotIn("answer", request)


if __name__ == "__main__":
    unittest.main()
