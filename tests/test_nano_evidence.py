"""Verify the public Nano evidence schema and decision boundaries offline."""

import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench" / "check-nano.py"))


def example():
    return {
        "protocol": CHECK["PROTOCOL"],
        "target": {
            name: [[i // 8, *[[0.01, -0.01, 0.02, 0.01, 2 / 161] for _ in range(4)]] for i in range(80)]
            for name in CHECK["MODES"]
        },
        "tasks": {
            name: [[i // size, 2, 2, 0, 0] for i in range(n * size)] for name, (n, size) in CHECK["TASKS"].items()
        },
    }


class TestNanoEvidence(unittest.TestCase):
    def test_hash_before_scoring(self):
        data = example()
        data["tasks"]["tool"][0][2] = 1
        raw = json.dumps(data).encode()
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "measurements.json"
            path.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            self.assertEqual(CHECK["load"](path, sha), data)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "digest"):
                CHECK["load"](path, sha)

    def test_truncated_answers_cannot_score(self):
        for task in ("gsm", "humaneval", "ifeval"):
            for engine in (1, 2):
                data = example()
                row = data["tasks"][task][0]
                row[engine + 2] = 1
                with self.subTest(task=task, engine=engine), self.assertRaisesRegex(ValueError, "Truncated"):
                    CHECK["validate"](data)
                row[engine] = 0
                CHECK["validate"](data)

    def test_invalid_or_incomplete_pairs(self):
        for change in (
            lambda d: d["tasks"].pop("vision"),
            lambda d: d["target"]["all"][0].pop(),
            lambda d: d["target"]["ragged"].pop(),
            lambda d: d["target"]["ragged"][0][1].__setitem__(1, float("nan")),
            lambda d: d["target"]["all"][0][2].__setitem__(4, 0.5),
            lambda d: d["tasks"]["gsm"][0].__setitem__(1, 1),
            lambda d: d["tasks"]["vision"][10].__setitem__(0, 3),
            lambda d: d["tasks"]["mmlu"][9].__setitem__(3, 2),
        ):
            data = example()
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                CHECK["validate"](data)

    def test_equal_totals_can_hide_changed_answers(self):
        rows = [[0, 2, 0, 0, 1], [0, 0, 2, 0, 0], [0, 2, 2, 0, 0], [0, 0, 0, 1, 0]]
        summary = CHECK["paired_outcomes"](rows)
        self.assertEqual(summary["both_full"], 1)
        self.assertEqual(summary["stock_only_full"], 1)
        self.assertEqual(summary["alzeo_only_full"], 1)
        self.assertEqual(summary["neither_full"], 1)
        self.assertEqual(summary["fail_partial_pass"], [[1, 0, 1], [0, 0, 0], [1, 0, 1]])

    def test_tool_partial_scores_are_separate(self):
        rows = [[0, a, b, 0, 0] for a, b in ((2, 1), (2, 1), (1, 2), (1, 0), (0, 1))]
        result = CHECK["paired_outcomes"](rows)
        self.assertEqual(result["both_full"], 0)
        self.assertEqual(result["stock_only_full"], 2)
        self.assertEqual(result["alzeo_only_full"], 1)
        self.assertEqual(result["neither_full"], 2)
        self.assertEqual(result["fail_partial_pass"], [[0, 1, 0], [1, 0, 1], [0, 2, 0]])

    def test_discrete_margins_and_vision_floor(self):
        points = {k: (0, 0) for k in CHECK["TASKS"]}
        # 33/1140 lost answers pass the three-point limit, 35/1140 do not.
        points.update(vision=(206, 206), mmlu=(1000, 934))
        self.assertTrue(all(CHECK["point_gates"](points).values()))
        points.update(vision=(204, 204), mmlu=(1000, 930))
        gates = CHECK["point_gates"](points)
        self.assertTrue(gates["vision"])
        self.assertFalse(gates["vision_floor"])
        self.assertFalse(gates["mmlu"])


if __name__ == "__main__":
    unittest.main()
