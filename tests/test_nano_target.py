"""Audit the immutable first study and two-panel replication without GPU or network."""

import hashlib
import importlib.util
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "check-nano-target.py"))


def panel(name, kl=0.0):
    size = 8 if name == "original" else 16
    return {
        "corpus": CHECK["CORPORA"][name],
        "target": {
            key: [
                [i // size, *[[value, -0.02, 0.1, 0.1, 1 / 161] for value in (0, 0, kl, kl)]]
                for i in range(10 * size)
            ]
            for key in ("all", "ragged")
        },
    }


def replication():
    return {
        "protocol": CHECK["RULE"],
        "initial_sha256": "9" * 64,
        "package": CHECK["MODEL"],
        "panels": {"b": panel("b"), "a": panel("a")},
    }


class TestTarget(unittest.TestCase):
    def read(self, obj, first="9" * 64, digest=None):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "target.json"
            raw = json.dumps(obj).encode()
            path.write_bytes(raw)
            return CHECK["load"](path, digest or hashlib.sha256(raw).hexdigest(), first)

    def test_hash_and_panel_order(self):
        obj = replication()
        self.assertEqual(list(self.read(obj)), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "digest"):
            self.read(obj, digest="1" * 64)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.read(obj, first="8" * 64)
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.read(obj, first=None)

    def test_missing_and_misaligned_data(self):
        for change in (
            lambda d: d["panels"].pop("b"),
            lambda d: d.update(package="b" * 64),
            lambda d: d["panels"]["a"].update(corpus=CHECK["CORPORA"]["b"]),
            lambda d: d["panels"]["a"]["target"]["all"].pop(),
            lambda d: d["panels"]["a"]["target"]["ragged"].reverse(),
            lambda d: d["panels"]["b"]["target"]["all"][0][2].__setitem__(2, -0.1),
        ):
            obj = replication()
            change(obj)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(obj)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required for bootstrap")
    def test_preserve_failure_and_weight_panels_by_excerpt_count(self):
        first = {"original": panel("original", kl=0.001)["target"]}
        later = self.read(replication())
        with patch.dict(CHECK["evaluate"].__globals__, {"DRAWS": 20}):
            report = CHECK["verify"](first, later)
        self.assertFalse(report["initial"]["passed"])
        self.assertTrue(report["independent"]["passed"])
        self.assertEqual(report["independent"]["bound"], "upper975")
        self.assertTrue(report["combined"]["passed"])
        self.assertAlmostEqual(report["combined"]["results"]["all"]["kl"]["upper95"], 0.0002)
        first["original"] = panel("original", kl=0.004)["target"]
        with patch.dict(CHECK["evaluate"].__globals__, {"DRAWS": 20}):
            self.assertFalse(CHECK["verify"](first, later)["combined"]["passed"])


if __name__ == "__main__":
    unittest.main()
