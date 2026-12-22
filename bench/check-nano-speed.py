#!/usr/bin/env python3
"""Check the published Nano speed and latency measurements locally. No GPU or network needed."""

import argparse
import hashlib
import json
import math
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
            require(type(row["cached"]) is int and row["cached"] == 0 and row["prompt"] > 0, "Invalid cold request")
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


def total_label(n):
    count = len(next(BENCH["batches"]("speed", int(n))))
    return f"Total tok/s N={n} ({count})"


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
            label = total_label(width) if key == "aggregate" else f"{title} N={width}"
            yield row(label, lambda k, w=width, m=key: scores[k][w][m], pick)
    yield "Totals include prompt processing. Parentheses show requests per pass."
    yield "\nIndividual starts, including excluded runs"
    for name in sorted(starts):
        item = scores[name]
        yield (f"{name}  solo {item['1']['decode']:.2f}   total N=32 {item['32']['aggregate']:.2f}   "
               f"per stream N=32 {item['32']['decode']:.2f}   {starts[name]['engine']}")


def local_trial(phase, trial, jobs, observe):
    """Check unrounded timestamps and counters from a fresh run, independent of the release digest."""
    rows, elapsed = trial["rows"], trial["elapsed_s"]
    require(0 < elapsed < math.inf and ("counters" in trial) is observe, "Missing duration or metrics mismatch")
    if observe:
        counters = trial["counters"]
        require(set(counters) == {"drafts", "accepted_tokens", "preemptions"}
                and all(type(v) is int and v >= 0 for v in counters.values()), "Invalid counter deltas")
    for row, (idx, prefix, rep) in zip(rows, jobs, strict=True):
        seed = 1000 + rep + 97 * prefix if phase == "speed" else 1111 + prefix
        require(row["seed"] == seed and row["task"] == TASKS[idx], "Unexpected request or seed")
        require(row["finish"] in ("stop", "length", "tool_calls"), "Request failed")
        require(type(row["tokens"]) is int and 1 < row["tokens"] <= (512 if phase == "speed" else 64),
                "Invalid output size")
        require(row["prompt"] > 0 and 0 < row["elapsed_s"] <= elapsed, "Inconsistent response time")
        first, last = row["first_ms"], row["last_ms"]
        require(0 < first < last <= row["elapsed_s"] * 1000 + 1e-6 and row["payload_ms"] == round(first, 3),
                "Inconsistent content times")
        if phase == "speed":
            rate = 1000 * (row["tokens"] - 1) / (last - first)
            require(row["decode"] == round(rate, 2), "Decode speed differs")
        else:
            require(type(row["cached"]) is int and row["cached"] == 0, "Missing or nonzero cached token count")
            require(0 < row["ttft_ms"] <= row["payload_ms"], "Invalid first token")
            require(0 <= row["gap_p95_ms"] <= row["gap_max_ms"] <= last - first + 0.001, "Invalid gap")
    if phase == "speed":
        require(trial["aggregate"] == round(sum(r["tokens"] for r in rows) / elapsed, 2), "Batch rate differs")
        require(trial["decode"] == round(mean(r["decode"] for r in rows), 2), "Decode mean differs")
        require(("tokens_per_cycle" in trial) is observe, "Unexpected cycle measurements")
        if observe:
            require(counters["drafts"] > 0 and
                    trial["tokens_per_cycle"] == round(1 + counters["accepted_tokens"] / counters["drafts"], 3),
                    "Speculative rate differs")


def local_report(path):
    with path.open("rb") as stream:
        raw = stream.read(4_000_001)
    require(len(raw) <= 4_000_000, "Local run too large")
    records = iter(json.loads(line) for line in raw.splitlines())
    header = next(records, {})
    require(header.get("measurements") == 2 and header["manifest"] == BENCH["PLAN"]
            and header["model"] == BENCH["MODEL"] and header["window"] == 1048576, "Unexpected run header")
    observe = header["metrics"]
    require(type(observe) is bool, "Unknown metrics setting")
    lines = ["Local measurement arithmetic only. No release fingerprint check."]
    short = 0
    for phase in ("speed", "latency"):
        for n in BENCH["LEVELS"]:
            trials = []
            for index, jobs in enumerate(BENCH["batches"](phase, n), 1):
                trial = next(records, {})
                require(trial.get("phase") == phase and trial.get("streams") == n
                        and trial.get("trial") == index, "Missing or reordered trial")
                local_trial(phase, trial, jobs, observe)
                trials.append(trial)
                short += sum(r["tokens"] < (512 if phase == "speed" else 64) for r in trial["rows"])
            summary = BENCH["summarize"](phase, trials, n)
            require(next(records, None) == {"phase": phase, "streams": n, "summary": summary},
                    "Missing or inconsistent summary")
            resets = sum(t["counters"]["preemptions"] for t in trials) if observe else "unknown"
            lines.append(f"{phase} N={n} preemptions {resets}  {json.dumps(summary, allow_nan=False)}")
    require(next(records, {}).get("complete") is True and not list(records), "Incomplete or trailing records")
    if short:
        lines.append(f"Different lengths: {short} requests not at the release cap. Compare with care.")
    return "\n".join(lines)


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
    parser.add_argument("performance", type=Path, help="Release nano-performance.json or a run with --local")
    parser.add_argument("--local", action="store_true", help="Recalculate one local JSONL run from bench-nano.py")
    args = parser.parse_args()
    try:
        print((local_report if args.local else report)(args.performance))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
