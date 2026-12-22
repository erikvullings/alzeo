#!/usr/bin/env python3
"""Replay Alzeo's Nano comparison on one local server. Default to input verification.

Python 3.11+. Only --fetch-article needs internet access. Generated tool calls are
measured as text and never executed. No response text or credentials in the report.
"""

import argparse
import hashlib
import http.client
import itertools
import json
import math
import re
import runpy
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from statistics import mean, median

MODEL = "mistral-5-nano"
LEVELS = (1, 2, 4, 8, 16, 32)
ARTICLE = "74ed60f5bad9abd4aabd1f7f9d849c063100377064acb3a66ac5c8ac00e7bbd1"
PLAN = "8e74fd12af6aacab5f0cb7518b43df0f494fa9f06c76af831e494036f9a05641"
BURST_PLAN = "a87034927b865d52c6edcc580e5084125274522cf7bd40435cbf41902e59c30c"
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia"
    "&config=20231101.en&split=train&offset=5078&length=1"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(path):
    if path:
        article = path.read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            row = json.loads(response.read(4 << 20))["rows"][0]["row"]
        require(str(row["id"]) == "4063376", "Wrong Wikipedia article")
        article = row["text"]
    require(digest(article[:6000].encode()) == ARTICLE, "Wikipedia sample changed")
    tasks = json.loads(Path(__file__).with_name("nano-tasks.json").read_bytes())
    tasks["resume"]["messages"][0]["content"] += article[:6000]
    return tasks


def batches(phase, n):
    if phase == "speed":
        for rep in range(3):
            yield [(i % 6, i + 1 if n > 1 else 0, rep) for i in range(math.ceil(n / 6) * 6)]
    else:
        for j in range(max(3, 24 // n)):
            yield [((j * n + i) % 6, n * 100 + j * 10000 + i, j) for i in range(n)]


def payload(tasks, phase, job):
    index, prefix, rep = job
    name = list(tasks)[index]
    task = dict(tasks[name])
    if prefix:
        msg = dict(task["messages"][0])
        msg["content"] = f"[Request {prefix}]\n" + msg["content"]
        task["messages"] = [msg]
    if phase == "speed":
        data = dict(
            task,
            model=MODEL,
            max_tokens=512,
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort="high",
            temperature=1.0,
            top_p=1.0,
            min_p=0.005,
            seed=1000 + rep + 97 * prefix,
        )
    else:
        data = dict(
            task,
            model=MODEL,
            max_tokens=64,
            reasoning_effort="high",
            stream=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
            temperature=1.0,
            top_p=1.0,
            min_p=0.005,
            seed=1111 + prefix,
        )
    return name, data


def verify(tasks):
    plan = {}
    for n in LEVELS:
        plan[str(n)] = {}
        for phase in ("speed", "latency"):
            rows = []
            for group in batches(phase, n):
                for job in group:
                    _, body = payload(tasks, phase, job)
                    rows.append([body["max_tokens"], body["seed"], digest(json.dumps(body).encode())])
            plan[str(n)][phase] = rows
    result = digest(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())
    require(result == PLAN, "Request fingerprint mismatch")
    return result


def percentile95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def response(rows, detailed):
    tokens, content = [], []
    usage = finish = None
    ids = 0
    done = False
    for ms, raw in rows:
        if not raw.startswith(b"data: "):
            continue
        if raw.strip() == b"data: [DONE]":
            done = True
            elapsed = ms / 1000
            break
        event = json.loads(raw[6:])
        require("error" not in event, "Stream error")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            d = choice.get("delta") or {}
            if d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls"):
                content.append(ms)
            chunk = choice.get("token_ids")
            if chunk:
                require(
                    isinstance(chunk, list) and all(type(i) is int and i >= 0 for i in chunk),
                    "Invalid token IDs",
                )
                ids += len(chunk)
                tokens.append(ms)
    require(done and usage and finish in ("length", "stop", "tool_calls"), "Incomplete SSE stream")
    total = usage["completion_tokens"]
    require(
        type(total) is int
        and 1 < total <= (64 if detailed else 512)
        and len(content) >= 2
        and content[-1] > content[0],
        "Insufficient output to measure",
    )
    require(type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] > 0, "Invalid prompt size")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    row = {
        "tokens": total,
        "prompt": usage["prompt_tokens"],
        "cached": cached,
        "finish": finish,
        "payload_ms": round(content[0], 3),
        "first_ms": content[0],
        "last_ms": content[-1],
        "elapsed_s": elapsed,
    }
    if detailed:
        require(tokens and ids == total, "Server must return all token IDs")
        require(
            type(cached) is int and cached == 0,
            "Expected zero cached prompt tokens. Check prompt details and use a fresh server",
        )
        row["ttft_ms"] = round(tokens[0], 3)
        gaps = [b - a for a, b in itertools.pairwise(content)]
        row["gap_p95_ms"] = round(percentile95(gaps), 3)
        row["gap_max_ms"] = round(max(gaps), 3)
    else:
        row["decode"] = round(1000 * (total - 1) / (content[-1] - content[0]), 2)
    return row


class Client:
    def __init__(self, port, key_file):
        require(1 <= port <= 65535, "Invalid port")
        self.port = port
        self.headers = {"Content-Type": "application/json"}
        self.listener = None
        if key_file:
            key = key_file.read_text(encoding="utf-8").strip()
            require(bool(key) and "\n" not in key and "\r" not in key, "Invalid local key")
            warmup = Path(__file__).resolve().parents[1] / "servers" / "nano-warmup.py"
            self.listener = runpy.run_path(str(warmup))["Local"](port, key)
            self.headers["Authorization"] = "Bearer " + key

    def request(self, path, body=None, detailed=False):
        # No proxy discovery or redirects. Keep credentials on loopback.
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800 if body else 15)
        start = time.perf_counter()
        try:
            if self.listener:
                self.listener.verify_listener(connection)
            connection.request("POST" if body else "GET", path, body=body, headers=self.headers)
            result = connection.getresponse()
            require(result.status == 200, f"{path} returned HTTP {result.status}")
            if body is None:
                return result.read(16 << 20)
            return response((((time.perf_counter() - start) * 1000, line) for line in result), detailed)
        finally:
            connection.close()

    def counters(self):
        raw = self.request("/metrics").decode()

        def total(name):
            values = re.findall(rf"^{name}(?:\{{[^}}]*\}})? ([0-9.e+]+)$", raw, re.MULTILINE)
            require(values, "Missing server counter " + name)
            count = sum(map(float, values))
            require(count >= 0 and count.is_integer(), "Invalid server counter " + name)
            return int(count)

        return {
            "drafts": total("vllm:spec_decode_num_drafts_total"),
            "accepted_tokens": total("vllm:spec_decode_num_accepted_tokens_total"),
            "preemptions": total("vllm:num_preemptions_total"),
        }


def measure(client, tasks, phase, n, jobs, observe):
    barrier = threading.Barrier(n + 1, timeout=30) if phase == "latency" else None

    def task(job):
        if barrier:
            barrier.wait()
        name, body = payload(tasks, phase, job)
        result = client.request("/v1/chat/completions", json.dumps(body).encode(), bool(barrier))
        return {"task": name, "seed": body["seed"], **result}

    before = client.counters() if observe else {}
    latest = before

    def observe_counters():
        nonlocal latest
        sample = client.counters()
        require(all(sample[k] >= latest[k] for k in before), "Server counters reset")
        latest = sample

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(task, job) for job in jobs]
        if barrier:
            barrier.wait()
            if observe:
                while True:
                    observe_counters()
                    if not wait(futures, timeout=0.5).not_done:
                        break
        rows = [f.result() for f in futures]
    elapsed = time.perf_counter() - start
    out = {"rows": rows, "elapsed_s": elapsed}
    if observe:
        observe_counters()
        out["counters"] = {k: latest[k] - before[k] for k in before}
    if phase == "speed":
        out["aggregate"] = round(sum(row["tokens"] for row in rows) / elapsed, 2)
        out["decode"] = round(mean(row["decode"] for row in rows), 2)
        if observe:
            drafts = out["counters"]["drafts"]
            require(drafts > 0, "No speculative cycles recorded")
            accepted = out["counters"]["accepted_tokens"]
            out["tokens_per_cycle"] = round(1 + accepted / drafts, 3)
    return out


def summarize(phase, trials, n):
    if phase == "speed":
        keys = ["decode", "aggregate"]
        if "tokens_per_cycle" in trials[0]:
            keys.append("tokens_per_cycle")
        summary = {key: median(t[key] for t in trials) for key in keys}
        if n == 1:
            summary["by_task"] = {
                row["task"]: median(trial["rows"][i]["decode"] for trial in trials)
                for i, row in enumerate(trials[0]["rows"])
            }
        return summary
    rows = [row for t in trials for row in t["rows"]]
    return {
        "ttft_ms": median(r["ttft_ms"] for r in rows),
        "ttft_p95_ms": percentile95([r["ttft_ms"] for r in rows]),
        "payload_ms": median(r["payload_ms"] for r in rows),
        "gap_p95_ms": median(r["gap_p95_ms"] for r in rows),
        "gap_max_ms": max(r["gap_max_ms"] for r in rows),
        "streams_paused_500ms": sum(r["gap_max_ms"] >= 500 for r in rows),
        "streams_paused_1s": sum(r["gap_max_ms"] >= 1000 for r in rows),
    }


def run(client, tasks, observe, dest):
    models = json.loads(client.request("/v1/models"))["data"]
    require(models and models[0]["id"] == MODEL, "Load Mistral 5 Nano first")
    require(models[0].get("max_model_len") == 1048576, "The comparison requires the 1M window")
    with dest.open("x", encoding="utf-8") as sink:

        def save(obj):
            print(json.dumps(obj, allow_nan=False), file=sink, flush=True)

        save(
            {
                "model": MODEL,
                "window": 1048576,
                "manifest": PLAN,
                "measurements": 2,
                "metrics": observe,
                "authenticated": bool(getattr(client, "listener", None)),
                "unix_s": time.time(),
            }
        )
        for phase in ("speed", "latency"):
            for n in LEVELS:
                trials = []
                for index, jobs in enumerate(batches(phase, n), start=1):
                    trial = measure(client, tasks, phase, n, jobs, observe)
                    save({"phase": phase, "streams": n, "trial": index, **trial})
                    trials.append(trial)
                summary = {"phase": phase, "streams": n, "summary": summarize(phase, trials, n)}
                print(json.dumps(summary), flush=True)
                save(summary)
        save({"complete": True, "unix_s": time.time()})


def burst_plan(tasks):
    """Three separate 32-request waves. Each of six tasks appears 16 times overall."""
    packets = []
    for i in range(96):
        name, body = payload(tasks, "speed", (i % 6, 32001 + i, i // 32))
        body["cache_salt"] = f"nano-burst-32-v1-{i}"
        raw = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        packets.append((name, body["seed"], raw))
    return packets


def verify_bursts(tasks):
    result = digest(b"\n".join(raw for _, _, raw in burst_plan(tasks)))
    require(result == BURST_PLAN, "Burst request fingerprint mismatch")
    return result


def occupancy(client):
    raw = client.request("/metrics").decode()

    def total(name):
        values = re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})? ([0-9.e+]+)$", raw, re.MULTILINE)
        require(values, "Missing server occupancy metric " + name)
        x = sum(float(v) for v in values)
        require(x >= 0 and x.is_integer(), "Invalid occupancy metric")
        return int(x)

    return total("num_requests_running"), total("num_preemptions_total")


def burst(client, packets):
    require(len(packets) == 32, "A wave needs exactly 32 requests")
    gate = threading.Barrier(33, timeout=30)

    def serve(entry):
        name, seed, raw = entry
        gate.wait()
        before = time.perf_counter_ns()
        row = client.request("/v1/chat/completions", raw)
        after = time.perf_counter_ns()
        require(type(row["cached"]) is int and row["cached"] == 0, "A prompt hit the cache or lacks an integer count. Use a fresh server")
        return {"task": name, "seed": seed, "start_ns": before, "end_ns": after, **row}

    active, baseline = occupancy(client)
    require(active == 0, "Use a dedicated idle server")
    peak = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(serve, packet) for packet in packets]
        gate.wait()
        while wait(futures, timeout=0.25).not_done:
            running, count = occupancy(client)
            peak = max(peak, running)
            require(count == baseline, "A request was preempted or the server restarted")
        rows = [future.result() for future in futures]
    remaining, count = occupancy(client)
    require(peak == 32 and remaining == 0 and count == baseline, "Could not verify a clean wave of 32")
    origin = min(r["start_ns"] for r in rows)
    for r in rows:
        r["start_ns"] -= origin
        r["end_ns"] -= origin
    last = max(r["end_ns"] for r in rows)
    span = max(r["start_ns"] for r in rows)
    common = min(r["end_ns"] for r in rows) - span
    require(0 < common <= last, "Requests did not overlap")
    output = sum(r["tokens"] for r in rows)
    return {
        "rows": rows,
        "running_peak": peak,
        "launch_span_ms": round(span / 1e6, 3),
        "all_in_flight_s": round(common / 1e9, 6),
        "elapsed_ns": last,
        "output_tokens": output,
        "aggregate": round(output * 1e9 / last, 2),
        "mean_decode": round(mean(r["decode"] for r in rows), 2),
    }


def run_bursts(client, tasks, dest):
    models = json.loads(client.request("/v1/models"))["data"]
    require(models and models[0]["id"] == MODEL, "Load Mistral 5 Nano first")
    require(models[0].get("max_model_len") == 1048576, "The comparison requires the 1M window")
    packets = burst_plan(tasks)
    with dest.open("x", encoding="utf-8") as sink:
        values = []
        for j in range(3):
            part = packets[32 * j : 32 * (j + 1)]
            record = burst(client, part)
            record["pass"] = j + 1
            record["requests_sha256"] = digest(b"\n".join(raw for _, _, raw in part))
            print(json.dumps(record, allow_nan=False), file=sink, flush=True)
            values.append(record["aggregate"])
            print("32-request wave", j + 1, record["aggregate"], "tok/s", flush=True)
        end = {"complete": True, "median": median(values)}
        print(json.dumps(end, allow_nan=False), file=sink, flush=True)
        return end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--article", type=Path, help="Local UTF-8 Wikipedia text, starting at character 1")
    source.add_argument(
        "--fetch-article", action="store_true", help="Fetch the pinned sample from Hugging Face"
    )
    parser.add_argument(
        "--run", type=Path, metavar="REPORT", help="Run the benchmark and create a new JSONL report"
    )
    parser.add_argument("--port", type=int, default=30000, help="Local endpoint port (default 30000)")
    parser.add_argument("--key-file", type=Path, help="Key for the authenticated Alzeo Nano engine port")
    parser.add_argument(
        "--metrics", action="store_true", help="Sample native vLLM metrics on a dedicated engine port"
    )
    parser.add_argument(
        "--burst-32",
        action="store_true",
        help="Run three waves of exactly 32 instead. Requires native metrics",
    )
    args = parser.parse_args()
    tasks = inputs(args.article)
    print("Request fingerprint", verify(tasks), flush=True)
    if args.burst_32:
        print("Burst fingerprint", verify_bursts(tasks), flush=True)
        if args.run:
            run_bursts(Client(args.port, args.key_file), tasks, args.run)
    elif args.run:
        run(Client(args.port, args.key_file), tasks, args.metrics, args.run)


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        http.client.HTTPException,
        threading.BrokenBarrierError,
    ) as error:
        sys.exit(
            f"Benchmark stopped ({type(error).__name__})" + (f" {error}" if type(error) is ValueError else "")
        )
