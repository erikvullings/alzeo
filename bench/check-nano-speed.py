#!/usr/bin/env python3
"""Check the published Nano speed and latency measurements locally. No GPU or network needed."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE / "bench-nano.py"))
TASKS = tuple(json.loads((HERE / "nano-tasks.json").read_bytes()))
SHA256 = "f768bbc6a645f7a51d14583bf667e743a43eea532f1e4d88ece773e7ce9e1d26"
LEVELS = tuple(map(str, BENCH["LEVELS"]))
require = BENCH["require"]


def check_trial(phase, trial, jobs):
    rows = trial["rows"]
    for row, job in zip(rows, jobs, strict=True):
        require(row["task"] == TASKS[job[0]], "Unexpected task or request order")
        require(row["finish"] in ("stop", "length", "tool_calls"), "Request failed")
        require(row["tokens"] == (512 if phase == "speed" else 64), "Output size changed")
        if phase == "latency":
            elapsed = row["elapsed_s"] * 1000
            require(row["cached"] == 0 and row["prompt"] > 0, "Invalid cold request")
            require(0 < row["ttft_ms"] <= row["payload_ms"] <= elapsed + 1, "Invalid first token")
            require(0 <= row["gap_p95_ms"] <= row["gap_max_ms"] <= elapsed + 1, "Invalid gap")
    if phase == "speed":
        require(round(mean(r["decode"] for r in rows), 2) == trial["decode"], "Decode mean differs")
        # Times were rounded to tenths of a second and rates to hundredths of a token/s.
        seconds, rate = trial["elapsed_s"], trial["aggregate"]
        lo = (seconds - 0.05) * (rate - 0.005)
        hi = (seconds + 0.05) * (rate + 0.005)
        require(lo - 1e-8 <= sum(r["tokens"] for r in rows) <= hi + 1e-8, "Batch rate differs")


def recalculate(start):
    results = {}
    for phase in ("speed", "latency"):
        measurements = start[phase + "_trials"]
        require(set(measurements) == set(LEVELS), "Wrong concurrency levels")
        for width, record in measurements.items():
            n = int(width)
            trials = record["trials"]
            for trial, jobs in zip(trials, BENCH["batches"](phase, n), strict=True):
                check_trial(phase, trial, jobs)
            result = BENCH["summarize"](phase, trials, n)
            require(result == record["summary"], f"Summary differs for {phase} at {width}")
            results.setdefault(width, {}).update(result)
    return results


def groups(starts, chosen, scores):
    eligible = {name: s for name, s in starts.items() if s["eligible"]}
    sides = {side: [k for k, s in eligible.items() if s["engine"] == side] for side in ("stock", "alzeo")}
    for side, keys in sides.items():
        def rank(k):
            return scores[k]["1"]["decode"], scores[k]["1"]["aggregate"]

        require(keys and max(keys, key=rank) == chosen[side], f"Selection differs for {side}")
    package = starts[chosen["alzeo"]]["package"]
    repeats = [k for k in sides["alzeo"] if starts[k]["package"] == package]
    return (sides["stock"], sides["alzeo"], repeats)


def compare(starts, chosen, scores):
    columns = groups(starts, chosen, scores)
    package = starts[chosen["alzeo"]]["package"]

    def row(label, get, prefer=max):
        cells = []
        for keys in columns:
            best = prefer(keys, key=get)
            cells.append(f"{get(best):.2f} {best}")
        return f"{label:<24}" + "".join(f"{cell:>14}" for cell in cells)

    yield f"Selected starts  {chosen['stock']} / {chosen['alzeo']}    Package  {package}"
    yield "Excluded from rankings  " + ", ".join(sorted(set(starts).difference(*columns)))
    yield f"{'Best per row':<24}{'Stock':>14}{'Alzeo':>14}{package.split(':')[1][:8]:>14}"
    yield row("Solo tok/s", lambda k: scores[k]["1"]["decode"])
    labels = ("Code", "French prose", "English prose", "Summary", "Math", "Tool calling")
    for task, title in zip(TASKS, labels, strict=True):
        yield row("  " + title, lambda k, t=task: scores[k]["1"]["by_task"][t])
    for key, title, pick in (("aggregate", "Total tok/s", max), ("ttft_ms", "TTFT p50 ms", min),
                             ("ttft_p95_ms", "TTFT p95 ms", min), ("payload_ms", "Content p50 ms", min),
                             ("gap_p95_ms", "Median gap p95 ms", min)):
        for width in LEVELS:
            yield row(f"{title} N={width}", lambda k, w=width, m=key: scores[k][w][m], pick)
    yield "\nIndividual starts, including excluded runs"
    for name in sorted(starts):
        item = scores[name]
        yield (f"{name}  solo {item['1']['decode']:.2f}   total N=32 {item['32']['aggregate']:.2f}   "
               f"per stream N=32 {item['32']['decode']:.2f}   {starts[name]['engine']}")


def report(path):
    with path.open("rb") as stream:
        raw = stream.read(2_000_001)
    require(hashlib.sha256(raw).hexdigest() == SHA256, "Unexpected nano-performance.json digest")
    data = json.loads(raw)
    require(data["request_manifest"] == BENCH["PLAN"], "Workload differs")
    starts = data["starts"]
    scores = {k: recalculate(v) for k, v in starts.items()}
    return "\n".join(compare(starts, data["chosen"], scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("performance", type=Path, help="nano-performance.json from the Nano release")
    try:
        print(report(parser.parse_args().performance))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
