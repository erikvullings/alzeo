#!/usr/bin/env python3
"""Check Nano target scores offline with Python 3.11+ and NumPy.

The initial result stays in the output when checking an independent replication.
This program cannot certify the release or evaluate responses to user requests.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

BASE = runpy.run_path(str(Path(__file__).with_name("check-nano.py")))
check = BASE["check"]
RULE = "fb4cd27542bf6615856e94740fbe3c415ea72bc15510685d9d4ebad5f4a4a4ea"
MODEL = "0dda15b22bbdbfdefc7ce8cee96b8b2cc6b6a09584e755714fb01e09070f73bb"
CORPORA = {
    "original": "99bf00567629fcc4ee9113738520ef196621cd3e059b335e4a50d31696629fc1",
    "a": "6f16d060d769c9cfed28f94e13ce5760820971bbe6c3a00feb294366b74a0302",
    "b": "4609c62f14c60ed8aa84aaf6baf63ad9dbad20653c5c19e7de137b7e7df328b5",
}
DRAWS = 50_000


def load(path, digest, first=None):
    with path.open("rb") as stream:
        raw = stream.read(2_000_001)
    check(len(raw) <= 2_000_000 and hashlib.sha256(raw).hexdigest() == digest, "Check the file digest")
    data = json.loads(raw)
    check(data["package"] == MODEL, "Unexpected package")
    check(data["protocol"] == (BASE["PROTOCOL"] if first is None else RULE), "Wrong protocol")
    names = ("original",) if first is None else ("a", "b")
    if first is not None:
        check(first == data["initial_sha256"], "Original study mismatch")
    panels = data["panels"]
    check(set(panels) == set(names), "Missing or unexpected panel")
    for name in names:
        panel = panels[name]
        check(panel["corpus"] == CORPORA[name], "Unexpected corpus")
        BASE["validate_target"](panel["target"], 8 if name == "original" else 16)
    return {name: panels[name]["target"] for name in names}


def evaluate(panels, seed, upper):
    import numpy as np

    fields = BASE["TARGET"]
    results, gates = {}, {}
    for mode in BASE["MODES"]:
        random = np.random.Generator(np.random.PCG64(seed))
        n = sum(len(panel[mode]) for panel in panels.values())
        total = np.zeros((2, len(fields)), dtype=np.float64)
        samples = np.zeros((DRAWS, len(fields)), dtype=np.float64)
        for panel in panels.values():
            rows = panel[mode]
            raw = np.array([row[1:] for row in rows], dtype=np.float64)
            means = raw.reshape(len(rows), 2, 2, len(fields)).mean(axis=2)
            total += means.sum(axis=0)
            ids = np.array([row[0] for row in rows])
            for group in range(10):
                selected = means[ids == group]
                differences = selected[:, 1] - selected[:, 0]
                width = len(differences)
                for start in range(0, DRAWS, 1000):
                    batch = samples[start : start + 1000]
                    choices = random.integers(width, size=(len(batch), width))
                    batch += differences[choices].sum(axis=1)
        means = total / n
        lo, p95, hi = np.quantile(samples / n, (0.025, 0.95, 0.975), axis=0, method="linear")
        results[mode] = {}
        for j, (field, limit) in enumerate(fields.items()):
            item = {
                "stock": means[0, j],
                "alzeo": means[1, j],
                "difference": means[1, j] - means[0, j],
                "ci95": [lo[j], hi[j]],
                "upper95": p95[j],
                "upper975": hi[j],
            }
            results[mode][field] = item
            gates[f"{mode}.{field}"] = bool(item[upper] < limit)
    return {"results": results, "checks": gates, "bound": upper, "passed": all(gates.values())}


def verify(original, replication=None):
    initial = evaluate(original, 128203, "upper95")
    report = {"initial": initial}
    if replication is not None:
        report["independent"] = evaluate(replication, 512731, "upper975")
        report["combined"] = evaluate({**original, **replication}, 512732, "upper95")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--replication", type=Path)
    parser.add_argument("--replication-sha256")
    args = parser.parse_args()
    if bool(args.replication) != bool(args.replication_sha256):
        parser.error("Provide the replication file and its digest together")
    try:
        initial = load(args.initial, args.sha256)
        later = load(args.replication, args.replication_sha256, args.sha256) if args.replication else None
        report = verify(initial, later)
    except (ImportError, OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(f"Cannot verify measurements ({type(exc).__name__})")
    print(json.dumps(report, indent=2, allow_nan=False))
    # Preserve a nonzero status for any failed analysis, including the first one.
    return int(not all(part["passed"] for part in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
