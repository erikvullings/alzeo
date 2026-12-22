#!/usr/bin/env python3
"""Recompute the paired Nano quality gates from shared counts and per-excerpt means.

Python 3.11+ with NumPy. No remote calls. Only the statistical gates can be checked
from this artifact. Inspect the protocol and the functional results separately.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

PROTOCOL = "5a8d658259b1e6e4a14db3f8d62c68ccdf2442b1f32e6c6fd5e3277cf602eca8"
TARGET = {"kl": 0.00050, "delta_nll": 0.003, "tv": 0.0015, "post_tv": 0.0015, "disagree": 0.005}
TASKS = {
    # (number of strata, examples per stratum), in RNG order.
    "gsm": (1, 512),
    "ifeval": (1, 541),
    "humaneval": (1, 164),
    "mmlu": (57, 20),
    "tool": (1, 109),
    "vision": (4, 32),
}
MODES = ("all", "ragged")
DRAWS = 50000


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def groups(rows, n, size):
    check(len(rows) == n * size and all(type(r[0]) is int for r in rows), "Bad item count or stratum ID")
    check(Counter(row[0] for row in rows) == dict.fromkeys(range(n), size), "Unbalanced strata")


def validate_target(target, size):
    check(set(target) == set(MODES), "Missing or unexpected schedule")
    for mode in MODES:
        rows = target[mode]
        groups(rows, 10, size)
        for group, *runs in rows:
            check(len(runs) == 4, "Expected two stock and two Alzeo starts")
            for run in runs:
                check(len(run) == len(TARGET), "Missing target measure")
                for name, value in zip(TARGET, run, strict=True):
                    check(type(value) in (float, int) and math.isfinite(value), "Nonfinite measurement")
                    if name in ("tv", "post_tv", "disagree"):
                        check(0 <= value <= 1, "Invalid fraction")
                    if name == "disagree":
                        check(abs(value * 161 - round(value * 161)) < 1e-8, "Unexpected position count")
                    if name == "kl":
                        check(value >= -1e-10, "Invalid KL")
    check([r[0] for r in target["all"]] == [r[0] for r in target["ragged"]], "Misaligned excerpt groups")


def validate(data):
    check(data["protocol"] == PROTOCOL, "Wrong protocol")
    check(set(data["tasks"]) == set(TASKS), "Missing or unexpected set")
    validate_target(data["target"], 8)
    for name, shape in TASKS.items():
        rows = data["tasks"][name]
        groups(rows, *shape)
        for group, stock, alzeo, cut_stock, cut_alzeo in rows:
            possible = (0, 1, 2) if name == "tool" else (0, 2)
            check(all(type(x) is int and x in possible for x in (stock, alzeo)), "Bad score")
            check(all(type(x) is int and x in (0, 1) for x in (cut_stock, cut_alzeo)), "Bad truncation flag")
            if name in ("gsm", "humaneval", "ifeval"):
                check(not (stock and cut_stock or alzeo and cut_alzeo), "Truncated answer counted as a pass")


def load(path, sha256):
    with path.open("rb") as stream:
        raw = stream.read(2_000_001)
    check(len(raw) <= 2_000_000 and hashlib.sha256(raw).hexdigest() == sha256, "Check the evidence digest")
    data = json.loads(raw)
    validate(data)
    return data


def point_gates(points):
    # Integer half-points keep the boundary inclusive at exactly three points.
    gates = {name: 100 * (b - a) >= -6 * math.prod(TASKS[name]) for name, (a, b) in points.items()}
    gates["vision_floor"] = 5 * points["vision"][1] >= 8 * math.prod(TASKS["vision"])
    return gates


def paired_outcomes(rows):
    """Count complete successes on identical items. Keep partial credit visible."""
    matrix = [[0] * 3 for _ in range(3)]
    for _, stock, alzeo, _, _ in rows:
        matrix[stock][alzeo] += 1
    both = matrix[2][2]
    lost = matrix[2][0] + matrix[2][1]
    gained = matrix[0][2] + matrix[1][2]
    return {
        "both_full": both,
        "stock_only_full": lost,
        "alzeo_only_full": gained,
        "neither_full": len(rows) - both - lost - gained,
        "fail_partial_pass": matrix,
    }


def recompute(data):
    import numpy as np

    def paired(samples, labels, rng):
        # One draw selects the same examples on both sides. Rows are equally
        # weighted and strata keep their original sample sizes in every draw.
        boot = np.zeros((DRAWS, *samples.shape[1:]), dtype=np.float64)
        for label in sorted(set(labels)):
            block = samples[np.array(labels) == label]
            for offset in range(0, DRAWS, 1000):
                batch = boot[offset : offset + 1000]
                ids = rng.integers(len(block), size=(len(batch), len(block)))
                batch += block[ids].sum(axis=1) / len(samples)
        return samples.mean(axis=0), boot

    def interval(point, draws):
        low, lower, upper, high = np.quantile(
            draws[:, 1] - draws[:, 0], [0.025, 0.05, 0.95, 0.975], method="linear"
        )
        return {
            "stock": point[0],
            "alzeo": point[1],
            "difference": point[1] - point[0],
            "ci95": [low, high],
            "lower95": lower,
            "upper95": upper,
        }

    report = {}
    gates = {}
    for mode in MODES:
        rows = data["target"][mode]
        values = np.array([row[1:] for row in rows], dtype=np.float64).reshape(80, 2, 2, len(TARGET))
        point, draws = paired(
            values.mean(axis=2), [r[0] for r in rows], np.random.Generator(np.random.PCG64(128203))
        )
        report[mode] = {}
        for j, (key, limit) in enumerate(TARGET.items()):
            item = interval(point[:, j], draws[:, :, j])
            report[mode][key] = item
            gates[f"{mode}.{key}"] = bool(item["upper95"] < limit)

    rng = np.random.Generator(np.random.PCG64(281123))
    combined = np.zeros((DRAWS, 2), dtype=np.float64)
    center = np.zeros(2, dtype=np.float64)
    points = {}
    for name in TASKS:
        rows = data["tasks"][name]
        scores = np.array([r[1:3] for r in rows], dtype=np.int64)
        points[name] = scores.sum(axis=0).tolist()
        mean, boot = paired(scores / 2, [r[0] for r in rows], rng)
        report[name] = interval(mean, boot)
        report[name]["half_points"] = points[name]
        report[name]["paired_outcomes"] = paired_outcomes(rows)
        report[name]["truncated"] = [sum(r[i] for r in rows) for i in (3, 4)]
        center += mean / len(TASKS)
        combined += boot / len(TASKS)
    report["macro"] = interval(center, combined)
    gates.update(point_gates(points))
    gates["macro_lower95"] = bool(report["macro"]["lower95"] > -0.02)
    return {"results": report, "checks": gates, "statistical_gates_met": all(gates.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--sha256", required=True, help="SHA-256 published alongside the measurements")
    args = parser.parse_args()
    try:
        report = recompute(load(args.evidence, args.sha256))
    except ImportError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(f"Cannot verify evidence ({type(exc).__name__})")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["statistical_gates_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
