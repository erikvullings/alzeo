"""Verify the offline service calculations with small, deterministic arithmetic cases."""

import runpy
import tempfile
import unittest
from pathlib import Path

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench/check-nano-service.py"))


def wave(elapsed, first):
    rows = [{"start_ns": 0, "end_ns": elapsed, "prompt": 32, "cached": 0, "tokens": 10,
                 "payload_ms": first + i, "decode": first + i} for i in range(32)]
    return {"rows": rows, "running_peak": 32, "elapsed_ns": elapsed, "output_tokens": 320,
                "mean_decode": first + 15.5, "aggregate": round(320e9 / elapsed, 2),
                "all_in_flight_s": elapsed / 1e9, "launch_span_ms": 0}


class TestNanoService(unittest.TestCase):
    def test_select_prefix_by_paired_first_turns(self):
        measurements = {}
        for scene, queries in (("web", 4759), ("project", 4749)):
            measurements[scene] = {}
            for mode in ("short", "clean", "both"):
                ttft = 1000 if mode == "clean" else 1050 if scene == "web" else 920
                measurements[scene][mode] = [{"queries": queries, "prefix": 1392 if mode == "short" else 1427,
                                                  "hits": 1344, "warm_ms": 2500 if mode == "both" else 1000,
                                                  "ttft": ttft, "worst_gap": 65, "end_ms": 1600, "output": 28}
                                              for _ in range(6)]
        check = CHECK["warmup"]
        medians, choice = check(measurements)
        self.assertEqual(choice, "short")
        self.assertEqual(len(medians), 6)
        for i in (0, 1):
            measurements["project"]["short"][i]["ttft"] = 1000
            self.assertEqual(check(measurements)[1], "both" if i else "short")
        measurements["web"]["both"][1]["hits"] = 0
        self.assertEqual(check(measurements)[1], "clean")
        measurements["web"]["both"][1]["hits"] = 1408
        for row in measurements["web"]["both"]:
            row["warm_ms"] = 2500.1
        self.assertEqual(check(measurements)[1], "clean")
        for row in measurements["web"]["both"]:
            row.update(warm_ms=2440, ttft=1050.1)
        self.assertEqual(check(measurements)[1], "clean")
        row = measurements["project"]["short"][1]
        for field in ("ttft", "hits", "queries", "prefix", "output", "warm_ms", "worst_gap"):
            previous = row[field]
            row[field] = -1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(measurements)
            row[field] = previous
        measurements["project"]["both"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            check(measurements)

    def test_equal_share_is_separate_from_individual_rates(self):
        waves = [wave(4_000_000_000, 1), wave(1_000_000_000, 33), wave(2_000_000_000, 65)]
        self.assertEqual(CHECK["simultaneous"](waves), {
            "median_total_tps": 160.0, "equal_share_tps": 5.0, "decode_p05_tps": 5,
            "decode_median_tps": 48.5, "decode_p95_tps": 92, "first_median_ms": 48.5, "first_p95_ms": 92})
        with self.assertRaises(ValueError):
            CHECK["simultaneous"](waves[:2])

    def test_invalid_or_incomplete_waves_fail(self):
        for bad in ({"running_peak": 31}, {"output_tokens": 0}, {"mean_decode": 0},
                    {"elapsed_ns": 10}, {"launch_span_ms": 1}, {"aggregate": 330}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CHECK["wave_stats"](wave(1_000_000_000, 1) | bad)
        for bad in ({"cached": 1}, {"cached": None}, {"cached": False}, {"end_ns": 1}, {"start_ns": 1_000_000_000}, {"payload_ms": 0}):
            case = wave(1_000_000_000, 1)
            case["rows"][0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CHECK["wave_stats"](case)
        case = wave(1_000_000_000, 1)
        case["rows"][0]["end_ns"] = 500_000_000
        case["rows"][1]["start_ns"] = 500_000_000
        with self.assertRaisesRegex(ValueError, "overlap"):
            CHECK["wave_stats"](case)

    def test_scored_completion_requires_room_before_the_cap(self):
        recall = [
            {"n": n, "cache": 0, "gen": 100, "complete": True, "exact_answer": False, "visible_exact": True}
            for n in (31744, 130048, 523264, 1047552)
        ] + [{"n": 1048448, "gen": 128, "cache": 0}]
        rows = [
            {"n": 196660, "cache": 196608, "own": True, "exact_answer": False, "gen": 70, "ttft": 5,
             "visible_exact": True, "foreign": 0} for _ in range(32)
        ]
        stats = {"requests": 32, "peak_running": 32, "prefix": 196608, "preemptions": 0, "cached": 196608*32,
                 "min_cached": 196608, "warm": 32, "receipt": 32, "strict": 0, "visible_exact": 32,
                 "visible_unknown": 0, "foreign": 0, "generated": 70*32, "ttft_p50": 5, "ttft_max": 5}
        archive = {"recall": recall, "fanout": {"requests": rows, "stats": stats}}
        self.assertEqual(CHECK["archive"](archive)["final_recall"], 4)
        for gen, complete in ((100, False), (1024, True), (1024, False), (1025, False)):
            recall[0].update(gen=gen, complete=complete)
            with self.subTest(gen=gen, complete=complete), self.assertRaises(ValueError):
                CHECK["archive"](archive)
        recall[0].update(gen=1024, complete=False, visible_exact=False)
        self.assertEqual(CHECK["archive"](archive)["final_recall"], 3)
        for gen in (512, 513, 0):
            rows[1].update(gen=gen)
            stats.update(generated=70*31+gen)
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                CHECK["archive"](archive)
        rows[1].update(gen=512, visible_exact=False)
        stats.update(generated=70*31+512, visible_exact=31)
        self.assertEqual(CHECK["archive"](archive)["final_shared"], 31)

    def test_turn_recalculates_all_medians(self):
        def generate():
            first = {}
            for series, (apps, modes, n) in CHECK["CLIENTS"].items():
                row = {"hits": 0, "queries": 32, "prefix": 0, "ttft": 16, "output": 64, "end_ms": 250, "warm_ms": 0, "worst_gap": 3}
                first[series] = {app: {m: {"samples": [row.copy() for i in range(n)], "medians": row.copy()}
                                      for m in modes} for app in apps}
            return first
        self.assertEqual(len(list(CHECK["turns"](generate()))), 15)
        for field in ("ttft", "queries", "worst_gap"):
            case = generate()
            case["browser-first"]["browser"]["after"]["medians"][field] = -1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "median"):
                list(CHECK["turns"](case))
        case = generate()
        case["first"]["claude"]["cold"]["samples"].pop()
        with self.assertRaises(ValueError):
            list(CHECK["turns"](case))

    def test_changed_release_file_fails_before_parse(self):
        with tempfile.TemporaryDirectory() as work:
            for name in CHECK["PINS"]:
                (Path(work) / name).write_bytes(b"malformed")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    CHECK["read"](Path(work), name)


if __name__ == "__main__":
    unittest.main()
