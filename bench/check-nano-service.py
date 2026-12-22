#!/usr/bin/env python3
"""Check Nano's first turns, 32 simultaneous requests and long-context measurements offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

PINS = {
    "nano-warmup.json": "eddd642d8b3eccc338fe5449f2ce6614d052dbb2765c1a41b88d0744b6f6b601",
    "nano-context.json": "6ef3e57530dcc5b9fec046daae75853a731ec01b112d6b0d5ad84159a30287c9",
    "nano-first.json": "94f8397a4b13f489cf7c96c72c05ad6d9c03e54a1a738ec58faa24cb30c8584f",
}
CLIENTS = {
    "first": (("opencode", "claude"), ("cold", "common", "project", "repeat"), 6),
    "git-first": (("opencode", "claude"), ("before", "after"), 4),
    "browser-first": (("browser",), ("cold", "before", "after"), 6),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(folder, name):
    with (folder / name).open("rb") as f:
        raw = f.read(2_000_001)
    require(hashlib.sha256(raw).hexdigest() == PINS[name], f"Wrong fingerprint for {name}")
    data = json.loads(raw)
    require(data["schema"] == 1, "Unknown schema")
    return data


def turns(first):
    for series, (apps, modes, count) in CLIENTS.items():
        for app in apps:
            sizes = set()
            for mode in modes:
                turn = first[series][app][mode]
                rows = turn["samples"]
                require(len(rows) == count, "Missing first turn")
                for row in rows:
                    sizes.add(row["queries"])
                    require(0 <= row["hits"] < row["queries"] and row["hits"] <= row["prefix"], "Bad hit count")
                    require(0 < row["ttft"] <= row["end_ms"] and 0 < row["output"] <= 64, "Bad first turn")
                    if mode == "cold":
                        require(row["warm_ms"] == row["hits"] == row["prefix"] == 0, "Warm first turn")
                med = {k: round(median(r[k] for r in rows), 2) for k in rows[0]}
                require(med == turn["medians"], "Wrong first-turn median")
                yield f"{series} {app} {mode}", med
            require(len(sizes) == 1, "Prompt size changed across prefix treatments")


def wave_stats(wave):
    rows = wave["rows"]
    require(len(rows) == wave["running_peak"] == 32, "Incomplete wave")
    for row in rows:
        ms = (row["end_ns"] - row["start_ns"]) / 1e6
        require(0 < row["payload_ms"] <= ms and 1 < row["tokens"] <= 512, "Bad response")
        require(type(row["cached"]) is int and row["cached"] == 0, "Missing cache count or reused prefix")
        require(row["prompt"] > 0 and row["decode"] > 0, "Bad decode or prompt")
    first = min(r["start_ns"] for r in rows)
    last = max(r["end_ns"] for r in rows)
    span = max(r["start_ns"] for r in rows)
    overlap = min(r["end_ns"] for r in rows) - span
    require(first == 0 and overlap > 0, "Requests did not overlap")
    output = sum(r["tokens"] for r in rows)
    total = output * 1e9 / last
    expected = {"all_in_flight_s": round(overlap / 1e9, 6), "launch_span_ms": round(span / 1e6, 3),
                    "elapsed_ns": last, "output_tokens": output, "aggregate": round(total, 2),
                    "mean_decode": round(mean(r["decode"] for r in rows), 2)}
    require(all(wave[key] == value for key, value in expected.items()), "Inconsistent wave summary")
    return total


def simultaneous(waves):
    require(len(waves) == 3, "Expected three waves")
    totals = [wave_stats(wave) for wave in waves]
    records = [row for wave in waves for row in wave["rows"]]
    first = sorted(row["payload_ms"] for row in records)
    decode = sorted(row["decode"] for row in records)
    return {
        "median_total_tps": round(median(totals), 2),
        "equal_share_tps": round(median(totals) / 32, 2),
        "decode_p05_tps": decode[math.ceil(0.05 * len(decode)) - 1],
        "decode_median_tps": median(decode),
        "decode_p95_tps": decode[math.ceil(0.95 * len(decode)) - 1],
        "first_median_ms": median(first),
        "first_p95_ms": first[math.ceil(0.95 * len(first)) - 1],
    }


def scored(row, cap, recall=False):
    require(type(row["gen"]) is int and 0 < row["gen"] <= cap, "Unexpected answer length")
    finished = row["gen"] < cap
    if recall:
        require(row["complete"] is finished, "Inconsistent completion flag")
    require(type(row["exact_answer"]) is bool, "Invalid raw score")
    require(row["visible_exact"] is None or type(row["visible_exact"]) is bool, "Invalid visible score")
    require(finished or not (row["exact_answer"] or row["visible_exact"]), "Answer at cap counted as correct")


def archive(data):
    cases = data["recall"]
    require(len(cases) == 5, "Incomplete archive")
    for row, n in zip(cases, (31744, 130048, 523264, 1047552, 1048448), strict=True):
        require(row["n"] == n and 0 <= row["cache"] < n, "Unexpected input or cache size")
    for row in cases[:-1]:
        scored(row, 1024, recall=True)
    require(cases[-1]["gen"] == 128, "Did not reach the 1M limit")
    group = data["fanout"]
    rows, stats = group["requests"], group["stats"]
    require(len(rows) == stats["requests"] == stats["peak_running"] == 32, "Incomplete shared-prefix trial")
    require(stats["prefix"] == 196608 and stats["preemptions"] == 0, "Changed shared-prefix trial")
    for row in rows:
        scored(row, 512)
        require(0 <= row["cache"] < row["n"], "Invalid shared cache count")
    counts = {"cached": sum(r["cache"] for r in rows), "min_cached": min(r["cache"] for r in rows),
                  "warm": sum(r["cache"] >= 192512 for r in rows), "receipt": sum(r["own"] for r in rows),
                  "strict": sum(r["exact_answer"] for r in rows), "visible_exact": sum(r["visible_exact"] is True for r in rows),
                  "visible_unknown": sum(r["visible_exact"] is None for r in rows),
                  "foreign": sum(bool(r["foreign"]) for r in rows), "generated": sum(r["gen"] for r in rows),
                  "ttft_p50": median(r["ttft"] for r in rows), "ttft_max": max(r["ttft"] for r in rows)}
    require(all(stats[k] == v for k, v in counts.items()), "Inconsistent shared-prefix summary")
    return {"raw_recall": sum(r["complete"] and r["exact_answer"] for r in cases[:-1]),
                "final_recall": sum(r["complete"] and r["visible_exact"] is True for r in cases[:-1]),
                "raw_shared": counts["strict"], "final_shared": counts["visible_exact"], "foreign": counts["foreign"]}


def warmup(data):
    """Check all six treatment orders and compare paired first-content times."""
    measurements = {}
    for scene, target in (("web", 4759), ("project", 4749)):
        for mode, prefix in (("clean", 1427), ("short", 1392), ("both", 1427)):
            rows = data[scene][mode]
            require(len(rows) == 6, "Missing warmup trial")
            for r in rows:
                require(r["queries"] == target and r["prefix"] == prefix, "Unexpected input or prefix length")
                require(0 <= r["hits"] <= prefix and 1 <= r["output"] <= 64, "Invalid token count")
                require(0 < r["ttft"] <= r["end_ms"] and 0 < r["warm_ms"] and
                        0 <= r["worst_gap"] <= r["end_ms"] + .1, "Invalid warmup timing")
            measurements[scene, mode] = {
                k: median(r[k] for r in rows) for k in ("hits", "warm_ms", "ttft")
            }
    selected = "clean"
    for mode in ("short", "both"):
        if any(not r["hits"] for scene in ("web", "project") for r in data[scene][mode]):
            continue
        lead = measurements["project", "clean"]["ttft"] - measurements["project", mode]["ttft"]
        pairs = zip(data["project"][mode], data["project"]["clean"])
        if round(lead, 2) < 80 or sum(a["ttft"] < b["ttft"] for a, b in pairs) < 5:
            continue
        if round(100 * measurements["web", mode]["ttft"] - 105 * measurements["web", "clean"]["ttft"], 2) > 0:
            continue
        if mode == "both" and any(round(measurements[s, mode]["warm_ms"] - measurements[s, "clean"]["warm_ms"], 2)
                                  > 1500 for s in ("web", "project")):
            continue
        selected = mode
        break
    return measurements, selected


def warmup_report(folder):
    record = read(folder, "nano-warmup.json")
    require(record["package"] == "0dda15b22bbdbfdefc7ce8cee96b8b2cc6b6a09584e755714fb01e09070f73bb",
            "Wrong package")
    lines = []
    for side in ("stock", "alzeo"):
        cells, selected = warmup(record[side])
        for (scene, mode), m in cells.items():
            lines.append(f"{side:<6} {scene:<7} {mode:<5} {m['hits']:>5,g} hits "
                         f"{m['warm_ms']:7.2f} ms preparation {m['ttft']:7.2f} ms first content")
        if side == "alzeo":
            lines.append(f"Selected Alzeo warmup: {selected}")
    return "\n".join(lines)


def report(folder):
    first = read(folder, "nano-first.json")
    context = read(folder, "nano-context.json")
    lines = []
    for side in ("stock", "alzeo"):
        lines.append(f"{side} · first content, cached tokens and separate preparation time")
        for label, m in turns(first[side]):
            lines.append(f"{label:<32} {m['ttft']:8.2f} ms  {m['hits']:>6,.0f} tokens  {m['warm_ms']:7.2f} ms")
        for k, v in simultaneous(first[side]["waves"]).items():
            precision = 3 if k == "decode_median_tps" else 2
            lines.append(f"32 simultaneous · {k:<22} {v:8.{precision}f}")
        for k, v in archive(context[side]).items():
            lines.append(f"Archive · {k:<16} {v:>2}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory holding nano-context.json and nano-first.json")
    parser.add_argument("--warmup", action="store_true", help="Check nano-warmup.json as well")
    args = parser.parse_args()
    try:
        print(report(args.folder))
        if args.warmup:
            print(warmup_report(args.folder))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
