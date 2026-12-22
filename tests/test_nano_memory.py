"""Arithmetic checks for the Nano memory report. These fixtures contain no customer data."""

import runpy
import tempfile
import unittest
from pathlib import Path

CHECK = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "bench/check-nano-memory.py")
)


def point(n, target):
    return {
        "window": n,
        "memory_target": target,
        "pool_tokens": n,
        "blocks": 1024,
        "engine_ready_s": 50,
        "warm_done_s": 53,
        "prefix": {
            key: {"tokens": 1024, "seconds": 1.0} for key in ("claude", "opencode")
        },
        "tests": [
            {"prompt": n - 16, "output": 16, "wall_s": 2, "cached": x}
            for x in (0, n - 64)
        ],
        "rejected": 400,
        "guard": {
            "checks": 30,
            "peak_mdeg": 76000,
            "min_mib": 7168,
            "before_visit_mib": 8000,
        },
    }


def session(stage, width):
    name = f"fill-{stage}" if stage < 8 else "retrieval" if stage == 8 else "held"
    keys = list(range(4 * stage, 4 * stage + 4)) if stage < 8 else list(range(32))
    gen = 1 if stage < 8 else 80 if stage == 8 else 128
    cached = 0 if stage < 8 else width - 52
    rows = [
        {
            "n": width,
            "cache": cached,
            "i": k,
            "gen": gen,
            "ttft": k + 1,
            "total": 55,
            "offset": 0.1,
        }
        for k in keys
    ]
    info = {
        "phase": name,
        "tokens": len(keys) * width,
        "requests": len(keys),
        "gen": len(keys) * gen,
        "wall": 56,
        "errors": 0,
        "samples": 8,
        "running": len(keys),
        "usage": 0.4,
        "preemptions": 0,
        "cached": len(keys) * cached,
        "min_cached": cached,
        "warm": 32 if cached else 0,
        "p50": (keys[0] + keys[-1] + 2) / 2,
        "slowest": keys[-1] + 1,
    }
    if stage == 8:
        for record in rows:
            record.update(strict=False, receipt=True, visible_exact=True, foreign=0)
        info.update(
            strict=0, receipt=32, visible_exact=32, visible_unknown=0, foreign=0
        )
    return {"stats": info, "requests": rows}


class TestMemory(unittest.TestCase):
    def test_twelve_launches(self):
        launches = {}
        for label, (n, floor) in CHECK["WINDOWS"].items():
            launches[label] = {
                key: point(n, v)
                for key, v in (
                    ("compact", floor),
                    ("shared", 0.74),
                    ("dedicated", 0.82),
                )
            }
        agent = {
            "calls": 12,
            "compactions": 2,
            "max_input": 120000,
            "requests": [
                {
                    "status": 200,
                    "stop": True,
                    "tokens": 120000,
                    "cached": 768,
                    "out": 512,
                    "ttft": 22,
                    "worst_gap": 7,
                }
                for _ in range(12)
            ],
        }
        launches["128k"]["compact"]["agent"] = agent
        report = CHECK["profiles"]
        self.assertEqual(len(list(report(launches))), 14)
        request = agent["requests"][2]
        for field in ("tokens", "cached", "out", "ttft", "worst_gap", "stop"):
            saved = request.pop(field)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "Browser"),
            ):
                list(report(launches))
            request[field] = saved
        agent["max_input"] -= 1
        with self.assertRaisesRegex(ValueError, "Peak input"):
            list(report(launches))
        del launches["512k"]["dedicated"]
        with self.assertRaisesRegex(ValueError, "choices"):
            list(report(launches))

    def test_reject_invalid_measurements(self):
        for bad in (
            {"window": 10},
            {"memory_target": 0},
            {"pool_tokens": 100},
            {"rejected": 200},
            {"engine_ready_s": 60},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CHECK["profile"](point(131072, 0.615) | bad, 131072, 0.615)
        for key in ("cached", "output", "prompt"):
            case = point(131072, 0.615)
            case["tests"][1][key] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                CHECK["profile"](case, 131072, 0.615)

    def test_capacity_with_cpu_services(self):
        pair = point(1048576, 0.82)
        pair["pool_tokens"] = 1102000
        record = {
            "profiles": {"1m": {"dedicated": {"pool_tokens": 1160000}}},
            "services": {
                "paired": pair,
                "embed_width": 1024,
                "speech_bytes": 30000,
                "oom": 0,
                "swap_mib": 0,
                "words_matched": 5,
                "separate_peak_mib": {"embed": 1, "speech": 2, "clipstral": 3},
            },
        }
        self.assertIn("95.00% of solo", CHECK["services"](record))
        for field in (
            "swap_mib",
            "oom",
            "embed_width",
            "speech_bytes",
            "words_matched",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                CHECK["services"](
                    {**record, "services": {**record["services"], field: 1}}
                )
        pair["pool_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "95%"):
            CHECK["services"](record)

    def test_pressure(self):
        width = 85 * 1408 + 52
        record = {
            "config": {
                "util": "0.82",
                "blocks": 3476,
                "overhead": 20,
                "nominal": 3476 * 1048576 // 765,
                "prefix": width - 52,
            },
            "fresh_tokens": 32 * width,
            "min_free_gib": 12,
            "max_zone": 81000,
            "cold_seconds": 450,
            "sessions": [session(i, width) for i in range(10)],
        }
        report = CHECK["residency"]
        primary, timing = list(report("82", record))
        self.assertIn("32 hot again", primary)
        self.assertIn("73.14 tok/s aggregate", timing)
        self.assertIn("peak 32", timing)
        self.assertIn("0/80", timing)
        last = record["sessions"][-1]
        last["stats"].update(errors=9)
        self.assertIn("9/89", list(report("82", record))[1])
        last["stats"].update(errors=0)
        for i in (8, 9):
            wave = record["sessions"][i]
            wave["stats"].update(wall=1900)
            for k, row in enumerate(wave["requests"]):
                row.update(offset=k * 56)
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "overlap"):
                list(report("82", record))
            for row in wave["requests"]:
                row.update(offset=0.1)
            wave["stats"].update(wall=56)
        for field, value in (
            ("wall", 55),
            ("usage", 1.01),
            ("errors", -1),
            ("samples", 0),
            ("running", 31),
            ("usage", None),
            ("preemptions", -1),
        ):
            with self.subTest(damage=field), self.assertRaises(ValueError):
                list(
                    report(
                        "82",
                        {
                            **record,
                            "sessions": record["sessions"][:-1]
                            + [{**last, "stats": {**last["stats"], field: value}}],
                        },
                    )
                )
        with self.assertRaisesRegex(ValueError, "Cold duration"):
            list(report("82", {**record, "cold_seconds": 200}))
        replay = record["sessions"][8]
        for damage in ("i", "cache", "visible_exact", "foreign", "gen"):
            row = replay["requests"][2]
            old = row[damage]
            row[damage] = 123
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                list(report("82", record))
            row[damage] = old
        record["sessions"].pop()
        with self.assertRaisesRegex(ValueError, "schedule"):
            list(report("82", record))
        replay["stats"]["preemptions"] = 1
        self.assertIn("skipped", next(report("82", record)))

    def test_check_files_before_reading(self):
        with tempfile.TemporaryDirectory() as work:
            for name in CHECK["PINS"]:
                (Path(work) / name).write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    CHECK["read"](Path(work), name)


if __name__ == "__main__":
    unittest.main()
