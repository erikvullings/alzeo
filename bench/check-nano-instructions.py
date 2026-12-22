#!/usr/bin/env python3
"""Verify the Nano instruction follow-up using row counts only. Requires NumPy."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

BASE = runpy.run_path(str(Path(__file__).with_name("check-nano.py")))
INITIAL = "a4bdc73c43f5d2c69c7034eee66065f8fd795e553e1d3d063d19fa2013947168"
PLAN = "d59b883eeaa48da4a1593b89010a275836aa8eed133cb7866e60caaa68e619a6"
REQUESTS = {
    "a": "667e8d453f44780f38a36978da740b4b36f6dd4ec75227d1643d6fafc8e9e968",
    "b": "4bf34a1450ab60354337a586bf8bf02cd6549e87a7a702b32652614600701b46",
}
CAPS = {"v1": 4096, "a": 4096, "b": 16384}
VIEWS = {"v1": ("v1",), "a": ("a",), "b": ("b",), "b4": ("b4",),
         "v1+a": ("v1", "a"), "a+b4": ("a", "b4"), "v1+a+b4": ("v1", "a", "b4")}
REQUIRED = ("a", "b", "v1+a", "a+b4", "v1+a+b4")
GATES = (*BASE["TASKS"], "vision_floor", "macro_lower95")
check = BASE["check"]
SIZE = 541


def validate(data, original):
    check(set(data) == {"plan_sha256", "initial_sha256", "requests_sha256", "rows"}, "Unexpected fields")
    check(data["initial_sha256"] == INITIAL and data["plan_sha256"] == PLAN, "Wrong study")
    check(data["requests_sha256"] == REQUESTS, "Wrong requests")
    check(set(data["rows"]) == set(CAPS) and len(original) == SIZE, "Incomplete panels")
    for name, cap in CAPS.items():
        rows = data["rows"][name]
        check(isinstance(rows, list) and len(rows) == SIZE, "Bad item count")
        for i, row in enumerate(rows):
            check(isinstance(row, list) and len(row) == 10 and all(type(x) is int for x in row), "Bad row")
            for side in range(2):
                score, cut, tokens, reasoning, empty = row[side::2]
                check(all(x in (0, 1) for x in (score, cut, empty)), "Bad flag")
                check(0 <= reasoning <= tokens <= cap and tokens > 0, "Bad generation length")
                check(not (cut or empty) or score == 0, "Truncated or empty pass")
                check(not cut or tokens == cap, "Cut before the output limit")
            if name == "v1":
                check([0, row[0]*2, row[1]*2, *row[2:4]] == original[i], "V1 pair mismatch")


def load(path, digest, initial):
    with path.open("rb") as f:
        raw = f.read(500001)
    check(len(raw) <= 500000 and hashlib.sha256(raw).hexdigest() == digest, "Bad follow-up digest")
    data = json.loads(raw)
    validate(data, initial["tasks"]["ifeval"])
    return data


def censor(rows):
    """Keep normal stops at exactly 4096. Never turn a miss into a pass."""
    result = []
    for row in rows:
        cut = [int(row[j + 2] or row[j + 4] > 4096) for j in (0, 1)]
        result.append([row[0] * (1 - cut[0]), row[1] * (1 - cut[1]), *cut])
    return result


def within_margin(deficit, repeats):
    return 100 * deficit <= 3 * SIZE * repeats


def passes(decisions, cut_lower95):
    check(set(decisions) == set(REQUIRED) and math.isfinite(cut_lower95), "Incomplete follow-up")
    for row in decisions.values():
        check(set(row) == set(GATES) and all(type(v) is bool for v in row.values()), "Missing decisions")
    return all(all(row.values()) for row in decisions.values()) and cut_lower95 <= 0


def verify(initial, data):
    import numpy as np

    validate(data, initial["tasks"]["ifeval"])
    panels = data["rows"].copy()
    panels["b4"] = censor(panels["b"])
    draws = BASE["DRAWS"]
    rng = np.random.Generator(np.random.PCG64(281123))

    def bootstrap_counts(matrix, labels):
        # Draw once per prompt across all engines, starts, budgets and flags.
        values = np.asarray(matrix, dtype=np.int64)
        samples = np.zeros((draws, values.shape[1]), dtype=np.int64)
        for label in sorted(set(labels)):
            block = values[np.array(labels) == label]
            for offset in range(0, draws, 1000):
                batch = samples[offset:offset+1000]
                ids = rng.integers(len(block), size=(len(batch), len(block)))
                batch += block[ids].sum(axis=1)
        return np.vstack((values.sum(axis=0), samples))

    def interval(pairs):
        delta = pairs[:, 1] - pairs[:, 0]
        lo, lower, hi = np.quantile(delta[1:], [0.025, 0.05, 0.975], method="linear")
        return {"stock": float(pairs[0, 0]), "alzeo": float(pairs[0, 1]), "difference": float(delta[0]),
                "ci95": [float(lo), float(hi)], "lower95": float(lower)}

    fixed = np.zeros((draws + 1, 2), dtype=np.float64)
    points = {}
    groups = {}
    for task in BASE["TASKS"]:
        rows = initial["tasks"][task]
        if task == "ifeval":
            block = np.concatenate([np.array(p)[:, :4] for p in panels.values()], axis=1)
            matrix = bootstrap_counts(block, [0] * SIZE)
            groups = {k: matrix[:, 4*j:4*j+4] for j, k in enumerate(panels)}
        else:
            scores = [r[1:3] for r in rows]
            points[task] = np.sum(scores, axis=0).tolist()
            fixed += bootstrap_counts(scores, [r[0] for r in rows]) / (2 * len(rows)) / len(BASE["TASKS"])

    unchanged = BASE["point_gates"](points)
    views = {}
    for view, names in VIEWS.items():
        study = sum(groups[k] for k in names) / (SIZE * len(names))
        summary = interval(study[:, :2])
        cuts = interval(study[:, 2:])
        overall = interval(fixed + study[:, :2] / len(BASE["TASKS"]))
        pairs = [row for k in names for row in panels[k]]
        totals = [sum(row[j] for row in pairs) for j in range(4)]
        checks = dict(unchanged, ifeval=within_margin(totals[0] - totals[1], len(names)),
                      macro_lower95=overall["lower95"] > -0.02)
        outcomes = BASE["paired_outcomes"]([[0, 2*r[0], 2*r[1], *r[2:4]] for r in pairs])
        views[view] = {"ifeval": summary, "macro": overall, "cuts": cuts, "totals": totals, "pairs": outcomes,
                       "attempts": len(pairs), "checks": checks}
    empty_cuts = {k: [sum(r[2+j] * r[8+j] for r in panels[k]) for j in (0, 1)] for k in CAPS}
    recovered = [sum(r[j] and r[j+4] > 4096 for r in panels["b"]) for j in (0, 1)]
    check(all(views["b"]["totals"][j] - views["b4"]["totals"][j] == recovered[j] for j in (0, 1)),
          "Censor changed an in-budget answer")
    decisions = {v: views[v]["checks"] for v in REQUIRED}
    result = passes(decisions, views["a+b4"]["cuts"]["lower95"])
    return {"results": views, "cut_before_text": empty_cuts, "finished_after_4096_and_passed": recovered,
            "initial_passed": all(views["v1"]["checks"].values()), "follow_up_passed": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("instructions", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        initial = BASE["load"](args.initial, INITIAL)
        report = verify(initial, load(args.instructions, args.sha256, initial))
    except ImportError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(f"Cannot verify evidence ({type(exc).__name__})")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["follow_up_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
