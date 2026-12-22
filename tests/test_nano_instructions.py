"""Exercise the follow-up independently of GPUs, benchmarks and model weights."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "check-nano-instructions.py"))


def record():
    return {
        "plan_sha256": CHECK["PLAN"],
        "initial_sha256": CHECK["INITIAL"],
        "requests_sha256": dict(CHECK["REQUESTS"]),
        "rows": {name: [[1, 1, 0, 0, 123, 123, 95, 95, 0, 0] for _ in range(541)] for name in ("v1", "a", "b")},
    }


class TestInstructionStudy(unittest.TestCase):
    def setUp(self):
        self.initial = [[0, 2, 2, 0, 0] for _ in range(541)]

    def test_bad_input_does_not_count_as_failed_statistics(self):
        script = Path(__file__).resolve().parents[1] / "bench" / "check-nano-instructions.py"
        with tempfile.TemporaryDirectory() as work:
            for filename in ("absent.json", "wrong.json"):
                with self.subTest(filename=filename):
                    bad = Path(work) / filename
                    if filename == "wrong.json":
                        bad.write_text("{}")
                    result = subprocess.run(
                        [sys.executable, "-IBS", str(script), str(bad), str(bad), "--sha256", "0" * 64],
                        capture_output=True, text=True, timeout=15, cwd=work, check=False,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertIn("Cannot verify", result.stderr)

    def test_exact_cap_is_inclusive_for_naturally_finished_answers(self):
        data = record()
        data["rows"]["b"][0][4:6] = [4096, 4097]
        CHECK["validate"](data, self.initial)
        censored = CHECK["censor"](data["rows"]["b"])
        self.assertEqual(censored[0], [1, 0, 0, 1])
        self.assertEqual(data["rows"]["b"][0][:4], [1, 1, 0, 0])
        self.assertEqual(censored[-1], [1, 1, 0, 0])

    def test_censor_does_not_promote_failures(self):
        row = [0, 0, 0, 1, 5000, 16384, 4122, 16383, 0, 1]
        self.assertEqual(CHECK["censor"]([row]), [[0, 0, 1, 1]])

    def test_all_prompts_and_original_pairs_are_required(self):
        for edit in (
            lambda d: d["rows"]["b"].pop(),
            lambda d: d["rows"]["a"][0].__setitem__(1, False),
            lambda d: d["rows"]["v1"][3].__setitem__(0, 0),
            lambda d: d["rows"]["a"][0].__setitem__(2, 1),
            lambda d: d["rows"]["a"][0].__setitem__(4, 4097),
            lambda d: d["rows"]["b"][0].__setitem__(9, 1),
            lambda d: d["rows"]["b"][0].__setitem__(7, 150),
            lambda d: d["rows"].__setitem__("extra", []),
            lambda d: d["requests_sha256"].__setitem__("a", "0" * 64),
            lambda d: d.__setitem__("plan_sha256", "9" * 64),
            lambda d: d.__setitem__("answers", []),
        ):
            data = record()
            edit(data)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                CHECK["validate"](data, self.initial)

    def test_margin_depends_on_number_of_draws_but_uses_integer_totals(self):
        self.assertTrue(CHECK["within_margin"](16, 1))
        self.assertFalse(CHECK["within_margin"](17, 1))
        self.assertTrue(CHECK["within_margin"](32, 2))
        self.assertFalse(CHECK["within_margin"](33, 2))
        self.assertTrue(CHECK["within_margin"](-42, 3))

    def test_one_native_failure_or_excessive_cuts_block_follow_up(self):
        passed = {view: {name: True for name in CHECK["GATES"]} for view in CHECK["REQUIRED"]}
        self.assertTrue(CHECK["passes"](passed, 0))
        self.assertFalse(CHECK["passes"](passed, 1e-10))
        for view in CHECK["REQUIRED"]:
            for name in CHECK["GATES"]:
                passed[view][name] = False
                self.assertFalse(CHECK["passes"](passed, -0.02))
                passed[view][name] = True
        del passed["b"]
        with self.assertRaises(ValueError):
            CHECK["passes"](passed, 0)


if __name__ == "__main__":
    unittest.main()
