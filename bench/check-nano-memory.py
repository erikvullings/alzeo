#!/usr/bin/env python3
"""Check window boundaries, reuse and 32 independent histories from the Nano release files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

PINS = {
    "nano-profiles.json": "8ccdb6e85e6d140016f550117fc3587adbbe95e1c4216f0b1ae233011d072b16",
    "nano-residency.json": "353bc46b5c50d9fd33e1a0888e549b4ce67bc2c20a6a009ac0c0aca4b6924c07",
}
PACKAGE = "0dda15b22bbdbfdefc7ce8cee96b8b2cc6b6a09584e755714fb01e09070f73bb"
LIMIT = 1048576
BLOCK = 1408
# Keep the release settings independent of subsequent changes to client defaults.
WINDOWS = {
    "128k": (131072, 0.615),
    "256k": (262144, 0.62),
    "512k": (524288, 0.635),
    "1m": (LIMIT, 0.66),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name):
    with (folder / name).open("rb") as f:
        content = f.read(1_000_001)
    require(
        hashlib.sha256(content).hexdigest() == PINS[name],
        f"Wrong fingerprint for {name}",
    )
    data = json.loads(content)
    require(
        data["schema"] == 1 and data["package"] == PACKAGE,
        f"Unexpected version in {name}",
    )
    return data


def profile(row, window, target):
    require(
        row["window"] == window and row["memory_target"] == target,
        "Wrong launch setting",
    )
    require(window <= row["pool_tokens"] <= BLOCK * row["blocks"], "Invalid pool")
    require(0 < row["engine_ready_s"] <= row["warm_done_s"], "Warmup time")
    for client in ("claude", "opencode"):
        prefix = row["prefix"][client]
        require(
            prefix["tokens"] >= 512 and prefix["seconds"] > 0, "Missing common prefix"
        )
    cold, repeat = row["tests"]
    for r in cold, repeat:
        require(
            r["output"] == 16 and r["prompt"] == window - 16 and r["wall_s"] > 0,
            "Boundary",
        )
    require(
        cold["cached"] == 0 and window - 4112 <= repeat["cached"] < window - 16,
        "Prefix reuse",
    )
    require(row["rejected"] in (400, 413), "Oversized request")
    guard = row["guard"]
    require(guard["checks"] > 10 and 0 < guard["peak_mdeg"] < 88500, "Thermal guard")
    require(guard["before_visit_mib"] >= guard["min_mib"] >= 6144, "Available memory")
    return (
        f"{row['pool_tokens']:>9,} nominal, {guard['min_mib'] / 1024:5.2f} GiB available, "
        f"{cold['wall_s']:7.2f} s then {repeat['wall_s']:5.2f} s, {repeat['cached']:>9,} cached"
    )


def profiles(data):
    require(data.keys() == WINDOWS.keys(), "Window list")
    ready, warm, peaks = [], [], []
    for key, (window, minimum) in WINDOWS.items():
        modes = {"compact": minimum, "shared": 0.74, "dedicated": 0.82}
        require(data[key].keys() == modes.keys(), "Memory choices")
        for mode, target in modes.items():
            r = data[key][mode]
            yield f"{key:>4} {mode:9} {profile(r, window, target)}"
            ready.append(r["engine_ready_s"])
            warm.append(r["warm_done_s"])
            peaks.append(r["guard"]["peak_mdeg"])
    yield f"Median start {median(ready):.1f} s, warm {median(warm):.1f} s, hottest sensor {max(peaks) / 1000:.1f} C"
    agent = data["128k"]["compact"]["agent"]
    rows = agent["requests"]
    require(
        agent["calls"] == len(rows) > 10 and agent["compactions"] == 2,
        "Browser journey",
    )
    for r in rows:
        require(
            r.get("status") == 200 and r.get("stop") is True,
            "Browser request incomplete",
        )
        require(
            all(type(r.get(k)) is int for k in ("cached", "tokens", "out")),
            "Browser counters missing",
        )
        require(
            0 <= r["cached"] <= r["tokens"] and 0 < r["out"] <= 131072 - r["tokens"],
            "Browser window",
        )
        require(
            0 < r.get("ttft", -1) < math.inf and 0 <= r.get("worst_gap", -1) < math.inf,
            "Browser timing",
        )
    peak = max(r["tokens"] for r in rows)
    require(peak == agent["max_input"] > 106000, "Peak input")
    yield f"Agent: {len(rows)} requests, {peak:,} maximum input, {agent['compactions']} summaries"


def services(data):
    extra = data["services"]
    combined = extra["paired"]
    profile(combined, LIMIT, 0.82)
    before = data["profiles"]["1m"]["dedicated"]["pool_tokens"]
    after = combined["pool_tokens"]
    require(after * 100 >= 95 * before, "Less than 95% of solo capacity")
    require(extra["oom"] == extra["swap_mib"] == 0, "Service memory events")
    require(
        extra["embed_width"] == 1024 and extra["speech_bytes"] > 25000, "CPU services"
    )
    require(3 <= extra["words_matched"] <= 5, "Speech transcription")
    peaks = extra["separate_peak_mib"]
    require(
        set(peaks) == {"embed", "speech", "clipstral"} and min(peaks.values()) > 0,
        "CPU test list",
    )
    return (
        f"1M with embeddings and speech: {after:,} nominal, {100 * after / before:.2f}% of solo, "
        f"{combined['guard']['min_mib']:,} MiB available, {extra['words_matched']}/5 words"
    )


def phase(index, item, size):
    stats = item["stats"]
    rows = item["requests"]
    fill = index < 8
    phase_id = f"fill-{index}" if fill else ("retrieval" if index == 8 else "held")
    ids = range(4 * index, 4 * index + 4) if fill else range(32)
    require(
        [r["i"] for r in rows] == list(ids) and stats["phase"] == phase_id,
        "History order",
    )
    for r in rows:
        require(r["n"] == size and 0 <= r["cache"] < size, "Input size")
        require(0 < r["ttft"] <= r["total"] and r["offset"] >= 0, "Response time")
        require(
            r["total"] + r["offset"] <= stats["wall"] + 0.001,
            "Wave ends before a response",
        )
        if fill:
            require(r["cache"] == 0 and r["gen"] == 1, "Fresh history")
        else:
            require(
                (0 < r["gen"] <= 512) if index == 8 else (r["gen"] == 128),
                "Output size",
            )
    expected = {
        "requests": len(rows),
        "warm": sum(size - r["cache"] <= 64 for r in rows),
        "tokens": size * len(rows),
        "cached": sum(r["cache"] for r in rows),
        "min_cached": min(r["cache"] for r in rows),
        "gen": sum(r["gen"] for r in rows),
        "p50": median(r["ttft"] for r in rows),
        "slowest": max(r["ttft"] for r in rows),
    }
    if index == 8:
        expected.update(
            strict=sum(r["strict"] for r in rows),
            receipt=sum(r["receipt"] for r in rows),
            visible_exact=sum(r["visible_exact"] is True for r in rows),
            visible_unknown=sum(r["visible_exact"] is None for r in rows),
            foreign=sum(r["foreign"] > 0 for r in rows),
        )
    require(
        all(stats[k] == v for k, v in expected.items()),
        f"Inconsistent totals in {phase_id}",
    )
    require(0 <= stats["preemptions"] < math.inf, "Preemption count")
    # samples counts successful probes only. Failed probes have a separate counter.
    require(
        type(stats["samples"]) is int and stats["samples"] > 0, "No successful probes"
    )
    require(type(stats["errors"]) is int and stats["errors"] >= 0, "Probe error count")
    require(stats["usage"] is not None and 0 <= stats["usage"] <= 1, "Cache usage")
    require(stats["running"] in range(1, len(rows) + 1), "Server peak")
    overlap = min(r["total"] + r["offset"] for r in rows) - max(
        r["offset"] for r in rows
    )
    if not fill:
        require(overlap > 0, f"No common overlap in {phase_id}")
        require(
            stats["running"] == 32,
            f"Server did not observe 32 running requests in {phase_id}",
        )
    return {**stats, "overlap": overlap}


def residency(key, data):
    c = data["config"]
    require(c["util"] == str(int(key) / 100) and key in ("82", "86"), "Memory fraction")
    span = (LIMIT + BLOCK - 1) // BLOCK + c["overhead"]
    require(c["blocks"] * LIMIT // span == c["nominal"], "Nominal capacity")
    pages = (c["blocks"] - 1) // 32 - c["overhead"] - 3
    require(76 <= pages <= 112 and c["prefix"] == pages * BLOCK, "Pages per history")
    size = c["prefix"] + 52
    require(data["fresh_tokens"] == size * 32, "Total input")
    require(9 <= len(data["sessions"]) <= 10, "Incomplete phases")
    stats = [phase(i, item, size) for i, item in enumerate(data["sessions"])]
    require(
        data["cold_seconds"] + 0.001 >= sum(x["wall"] for x in stats[:8]),
        "Cold duration",
    )
    replay = stats[8]
    held = replay["warm"] >= 30 and replay["preemptions"] == 0
    require((len(stats) == 10) == held, "Unexpected replay schedule")
    require(
        data["min_free_gib"] >= 8 and 0 < data["max_zone"] < 88500, "Telemetry limits"
    )
    hot = stats[9]["warm"] if held else "skipped"
    resets = sum(s["preemptions"] for s in stats)
    cached_pct = 100 * replay["cached"] / replay["tokens"]
    last = stats[-1]
    rate = (
        f"{last['gen']:,} tokens in {last['wall']:.4f} s, {last['gen'] / last['wall']:.2f} tok/s aggregate"
        if held
        else "skipped"
    )
    errors = sum(s["errors"] for s in stats)
    attempts = errors + sum(s["samples"] for s in stats)
    concurrent = ", ".join(
        f"{s['phase']} peak {s['running']:g}, {s['overlap']:.3f} s common overlap"
        for s in stats[8:]
    )
    yield (
        f"{key}%: {pages} pages, {size * 32:,} input, {replay['cached']:,} reused ({cached_pct:.2f}%), "
        f"{replay['warm']} hot, {hot} hot again, {resets:g} preemptions, {data['cold_seconds']:.3f} s to fill"
    )
    yield (
        f"Replay: {replay['p50']:.3f} s median first token, {replay['strict']} raw, "
        f"{replay['visible_exact']} exact final, {replay['visible_unknown']} unknown, "
        f"{replay['foreign']} with another receipt. Forced wave: {rate}. "
        f"{concurrent}. Probe errors {errors}/{attempts} ({100 * errors / attempts:.2f}%)."
    )


def report(folder):
    settings = read(folder, "nano-profiles.json")
    pressure = read(folder, "nano-residency.json")["measurements"]
    require(
        "82" in pressure and set(pressure) <= {"82", "86"}, "Expected 82% measurement"
    )
    lines = list(profiles(settings["profiles"]))
    lines.append(services(settings))
    for key in sorted(pressure):
        lines.extend(residency(key, pressure[key]))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="Directory holding nano-profiles.json and nano-residency.json",
    )
    try:
        print(report(parser.parse_args().folder))
    except (
        OSError,
        TypeError,
        KeyError,
        ValueError,
        IndexError,
        ZeroDivisionError,
    ) as exc:
        parser.error(str(exc))
