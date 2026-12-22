"""Nano archive recipe tests. No model or tokenizer installation required."""

import hashlib
import random
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CTX = runpy.run_path(str(ROOT / "bench/prepare-nano-context.py"))


class TestNanoArchive(unittest.TestCase):
    def test_tokenizer_matches_lane(self):
        manifest = (ROOT / "lanes/mistral-5-nano.sha256").read_text().splitlines()
        self.assertIn(f"{CTX['TOKENIZER']}  tekken.json", manifest)
        with tempfile.TemporaryDirectory() as work:
            bad = Path(work) / "tekken.json"
            bad.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Wrong tokenizer"):
                CTX["prepare"](bad)

    def test_record_order_and_draws(self):
        rng = random.Random(31005041)
        for _ in CTX["EVENTS"]:
            rng.randrange(10000000, 99999999)
        chunks = CTX["records"](rng)
        first = next(chunks)
        self.assertEqual(len(first.splitlines()), 2500)
        self.assertTrue(next(chunks).startswith("Record 2500. "))
        self.assertEqual(hashlib.sha256(first.encode()).hexdigest(),
                         "ed702745f71ef8eca19b06885961bcf681c77922e5b3283b717730ab31af00d9")

    def test_recall_capacity_overflow_and_shared_turns(self):
        ids = list(range(480))
        meta = {"cases": [{"window": n, "suffix": [87, 42], "expected": ["code"]}
                          for n in (100, 200, 300, 480)], "cap": 20}
        group = {"prefix": 120, "cap": 14, "branches": [
            {"i": i, "suffix": [400 + i], "expected": [str(i)]} for i in range(32)]}
        bodies = dict(CTX["requests"](ids, meta, group))
        self.assertEqual(len(bodies), 39)
        for row in bodies.values():
            self.assertNotIn("expected", row)
            self.assertEqual(row["temperature"], 0)
            self.assertEqual(row["model"], "mistral-5-nano")
            self.assertEqual(row["cache_salt"], "archivist-GB10-21")
            self.assertTrue(row["stream"] and row["return_token_ids"] and row["stream_options"]["include_usage"])
        for i, case in enumerate(meta["cases"]):
            body = bodies[f"{i}-recall"]
            self.assertEqual(body["prompt"], ids[:case["window"] - 22] + [87, 42])
            self.assertEqual(body["max_tokens"], 20)
        capacity = bodies["4-capacity"]
        self.assertTrue(capacity["ignore_eos"])
        self.assertEqual(len(capacity["prompt"]) + capacity["max_tokens"], len(ids))
        self.assertEqual(bodies["5-overflow"]["prompt"], ids)
        self.assertEqual(bodies["5-overflow"]["max_tokens"], 1)
        self.assertEqual(bodies["6-prime"]["prompt"], ids[:136])
        self.assertNotIn("skip_special_tokens", bodies["6-prime"])
        for i in range(32):
            body = bodies[f"7-parallel-{i:02}"]
            self.assertEqual(body["prompt"], ids[:120] + [400 + i])
            self.assertEqual(body["max_tokens"], 14)
            self.assertFalse(body["ignore_eos"])

    def test_separate_histories(self):
        ids = list(range(1408 * 77))
        branches = [{"i": i, "suffix": [i] * 11 + [12] * 41} for i in range(32)]
        count = 0
        for label, body in CTX["separate"](ids, {"branches": branches}, 76):
            phase, k = label.split("-")
            i = int(k)
            self.assertEqual(i, count % 32)
            self.assertEqual(body["cache_salt"], f"separate-GB10-21-{i}")
            self.assertEqual(body["max_tokens"], {"fill": 1, "replay": 512, "hold": 128}[phase])
            self.assertEqual(body["ignore_eos"], phase != "replay")
            self.assertEqual(len(body["prompt"]), 1408 * 76 + 52)
            self.assertEqual(body["prompt"][:45], ids[:33] + [i] * 11 + [33])
            self.assertEqual(body["prompt"][-53:], [1408 * 76 - 12] + branches[i]["suffix"])
            count += 1
        self.assertEqual(count, 96)
        for pages in (75, 113):
            with self.assertRaisesRegex(ValueError, "pages"):
                next(CTX["separate"](ids, {"branches": branches}, pages))
        branches[0]["suffix"] = branches[1]["suffix"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            next(CTX["separate"](ids, {"branches": branches}, 76))

    def test_invalid_fingerprint_or_existing_directory(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "output"
            with self.assertRaises(ValueError):
                CTX["write"]({"archive.bin": b"x"}, out)
            self.assertFalse(out.exists())
            pins = {"archive.bin": hashlib.sha256(b"x").hexdigest()}
            with patch.dict(CTX["write"].__globals__, PINS=pins):
                CTX["write"]({"archive.bin": b"x", "extra": b"ignored"}, out)
                self.assertEqual([p.name for p in out.iterdir()], ["archive.bin"])
                with self.assertRaises(FileExistsError):
                    CTX["write"]({"archive.bin": b"x"}, out)


if __name__ == "__main__":
    unittest.main()
