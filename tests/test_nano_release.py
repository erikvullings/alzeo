"""Check Nano download integrity, score pairing and separate confirmation outcomes."""

import contextlib
import hashlib
import io
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CHECK = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "bench/verify-nano.py")
)


class TestNanoRelease(unittest.TestCase):
    def test_require_the_exact_downloads(self):
        verify = CHECK["verify_files"]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            content = b"{}"
            digest = hashlib.sha256(content).hexdigest()
            files = sorted(CHECK["FILES"])
            self.assertEqual(len(files), 15)
            for name in files:
                (folder / name).write_bytes(content)
            for items in (files, files[:-1], files * 2, ["../other"]):
                with self.subTest(items=items[-1]):
                    manifest = "".join(f"{digest}  {name}\n" for name in items).encode()
                    path = folder / "nano-SHA256SUMS"
                    path.write_bytes(manifest)
                    with self.assertRaisesRegex(ValueError, "release tag"):
                        verify(folder)
                    with patch.dict(
                        verify.__globals__,
                        MANIFEST=hashlib.sha256(manifest).hexdigest(),
                    ):
                        if items != files:
                            with self.assertRaises(ValueError):
                                verify(folder)
                            continue
                        self.assertEqual(verify(folder), dict.fromkeys(files, digest))
                        item = folder / files[-1]
                        item.write_bytes(b"[]")
                        with self.assertRaisesRegex(ValueError, "Digest"):
                            verify(folder)
                        item.unlink()
                        item.symlink_to(folder / files[0])
                        with self.assertRaisesRegex(ValueError, "linked"):
                            verify(folder)
                        item.unlink()
                        item.write_bytes(content)

    def test_tool_scenario_order_and_warning_count(self):
        scenarios = {
            f"TC-{i:02}": {"points": i % 3, "warning": i == 11} for i in range(1, 110)
        }
        pts = [s["points"] for s in scenarios.values()]
        total = sum(pts)
        scores = {
            "mean": total / 218,
            "benchmark": {
                "scenarios": dict(sorted(scenarios.items())),
                "warnings": 1,
                "total_points": total,
            },
        }
        cases = {"tool": [[0, p, p, 0, 0] for p in pts]}
        details = {"tool": {"stock": scores, "alzeo": scores}}
        verify = CHECK["diagnostics"]
        self.assertEqual(verify(cases, details), [1, 1])
        scenarios["TC-11"]["warning"] = False
        with self.assertRaisesRegex(ValueError, "warnings"):
            verify(cases, details)
        scenarios["TC-11"]["warning"] = True
        ordered = scores["benchmark"]["scenarios"]
        ordered["TC-11"], ordered["TC-12"] = ordered["TC-12"], ordered["TC-11"]
        with self.assertRaisesRegex(ValueError, "points"):
            verify(cases, details)

    def test_initial_misses_and_follow_up_are_both_visible(self):
        kl = {"stock": 0.01, "alzeo": 0.01, "difference": 0, "upper95": 0.0001}
        tasks = CHECK["checker"]("-instructions")
        gates = {
            f"{s}.{name}": True
            for s in ("all", "ragged")
            for name in tasks["BASE"]["TARGET"]
        }
        numeric = {
            k: {
                "bound": "upper95",
                "checks": gates | {"all.kl": k != "initial"},
                "results": {s: {"kl": kl} for s in ("all", "ragged")},
                "passed": k != "initial",
            }
            for k in ("initial", "independent", "combined")
        }
        passed = dict.fromkeys(tasks["GATES"], True)
        caps = passed | {"ifeval": False}
        first = {"checks": numeric["initial"]["checks"] | caps}
        result = {
            "checks": caps,
            "totals": [1, 0],
            "attempts": 1,
            "ifeval": {"lower95": -1},
            "cuts": {"lower95": 0},
        }
        results = {k: result | {"checks": passed.copy()} for k in tasks["REQUIRED"]}
        follow = {"results": {"v1": result, **results}, "follow_up_passed": True}
        check = CHECK["decisions"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(check(numeric, first, follow, tasks))
            self.assertIn("missed all.kl", out.getvalue())
            self.assertIn("missed ifeval", out.getvalue())
            for key in ("combined", "independent"):
                with patch.dict(numeric[key], passed=False):
                    self.assertFalse(check(numeric, first, follow, tasks))
            with patch.dict(follow, follow_up_passed=False):
                self.assertFalse(check(numeric, first, follow, tasks))
            with patch.dict(results["a+b4"]["cuts"], lower95=0.001):
                self.assertFalse(check(numeric, first, follow, tasks))
            with patch.dict(results["a"]["checks"], ifeval=False):
                self.assertFalse(check(numeric, first, follow, tasks))
            with patch.dict(numeric["combined"]["checks"], {"all.kl": False}):
                self.assertFalse(check(numeric, first, follow, tasks))
            first["checks"]["ifeval"] = True
            with self.assertRaisesRegex(ValueError, "disagree"):
                check(numeric, first, follow, tasks)

    def test_verify_loader_fields_before_comparing(self):
        value = ["parameter", "torch.float32", [2, 4], [4, 1], 32, "0" * 64, "weight"]
        CHECK["tensor"](value)
        for missing in (None, [], value[:-1]):
            with (
                self.subTest(value=missing),
                self.assertRaisesRegex(ValueError, "tensor record"),
            ):
                CHECK["loaded"]([["loaded", "target", "weight", missing, missing]])
        for i, bad in enumerate(("scale", "bad", [-1, 4], [4], 64, "g" * 64, "")):
            item = value.copy()
            item[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                CHECK["tensor"](item)
        with self.assertRaisesRegex(ValueError, "alias"):
            CHECK["loaded"]([["loaded", "target", "other", value, value]])
        empty = [
            "parameter",
            "torch.float8_e4m3fn",
            [0],
            [1],
            0,
            hashlib.sha256(b"").hexdigest(),
            "weight",
        ]
        CHECK["tensor"](empty)

    def test_same_number_of_changed_tensors_in_the_wrong_family_fails(self):
        name = "language_model.model.layers.3.mlp.experts.routed_experts.w2_weight"
        stock = [
            "parameter",
            "torch.int32",
            [512, 256, 1536],
            [393216, 1536, 1],
            805306368,
            "1" * 64,
            name,
        ]
        prepared = [*stock[:5], "2" * 64, name]
        family = CHECK["family"]
        self.assertEqual(family(CHECK["TARGET"], name, stock, prepared), "W2")
        with self.assertRaisesRegex(ValueError, "family"):
            family(
                CHECK["TARGET"], name.replace("w2_weight", "w1_weight"), stock, prepared
            )
        with self.assertRaisesRegex(ValueError, "family"):
            family(CHECK["MTP"], name, stock, prepared)

    def test_duplicate_loader_entry_is_not_a_match(self):
        value = ["parameter", "torch.float32", [], [], 4, "0" * 64, "weight"]
        row = ["loaded", "target", "weight", value, value]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            CHECK["loaded"]([row, row])


if __name__ == "__main__":
    unittest.main()
