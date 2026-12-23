"""Offline checks for the public Nano measurement tool."""

import contextlib
import hashlib
import hmac
import io
import json
import runpy
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

BENCH_DIR = Path(__file__).resolve().parents[1] / "bench"
BENCH = runpy.run_path(str(BENCH_DIR / "bench-nano.py"))
TASKS = json.loads((BENCH_DIR / "nano-tasks.json").read_bytes())


def events(cached=0, ids=(22, 23), finish="stop"):
    def data(**obj):
        return b"data: " + json.dumps(obj).encode() + b"\n\n"

    yield 11, data(choices=[{"token_ids": [21], "delta": {}}])
    yield 13, data(choices=[{"token_ids": ids, "delta": {"reasoning": "first part"}}])
    yield (
        43,
        data(
            choices=[
                {"token_ids": [24], "delta": {"tool_calls": [{"id": "second part"}]}, "finish_reason": finish}
            ]
        ),
    )
    yield (
        46,
        data(
            usage={
                "prompt_tokens": 21,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
        ),
    )
    yield 47, b"data: [DONE]\n\n"


class NanoBench(unittest.TestCase):
    def test_published_speed_checks_decode_task_order_and_rounded_batch_time(self):
        checker = runpy.run_path(str(BENCH_DIR / "check-nano-speed.py"))
        self.assertEqual(checker["total_label"]("1"), "Total tok/s N=1 (6)")
        self.assertEqual(checker["total_label"]("32"), "Total tok/s N=32 (36)")
        # First one-stream pass on stock A.
        rates = [30.54, 27.84, 28.33, 28.78, 30.71, 30.72]
        rows = [{"task": t, "tokens": 512, "finish": "length", "decode": v} for t, v in zip(TASKS, rates)]
        trial = {"rows": rows, "aggregate": 28.50, "decode": 29.49, "elapsed_s": 107.8}
        jobs = next(BENCH["batches"]("speed", 1))
        check = checker["check_trial"]
        check("speed", trial, jobs)
        for override in ({"aggregate": 29}, {"elapsed_s": 107.4}, {"decode": 30},
                         {"rows": rows[::-1]}, {"rows": rows[1:]}):
            with self.subTest(field=next(iter(override))), self.assertRaises(ValueError):
                check("speed", {**trial, **override}, jobs)

    def test_published_latency_requires_a_cold_prompt_and_ordered_timestamps(self):
        check = runpy.run_path(str(BENCH_DIR / "check-nano-speed.py"))["check_trial"]
        row = {"task": "code", "tokens": 64, "prompt": 453, "finish": "length", "cached": 0, "ttft_ms": 593.505,
                   "payload_ms": 647.639, "gap_p95_ms": 60.69, "gap_max_ms": 61.702, "elapsed_s": 2.8222708250104915}
        jobs = next(BENCH["batches"]("latency", 1))
        check("latency", {"rows": [row]}, jobs)
        for change in ({"cached": 1}, {"payload_ms": 580}, {"tokens": 63}, {"gap_p95_ms": 70}):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                check("latency", {"rows": [row | change]}, jobs)

    def test_rankings_keep_restarts_of_the_selected_package_and_omit_the_exclusion(self):
        groups = runpy.run_path(str(BENCH_DIR / "check-nano-speed.py"))["groups"]
        starts, scores = {}, {}
        # X was excluded due to host activity. E is the older build.
        for name, value in zip("ABEFGX", (29.49, 29.35, 57.44, 60.68, 58.95, 59.30)):
            side = "stock" if name in "AB" else "alzeo"
            starts[name] = {"engine": side, "package": "older" if name == "E" else side, "eligible": name != "X"}
            scores[name] = {"1": {"decode": value, "aggregate": 0}}
        chosen = {"stock": "A", "alzeo": "F"}
        self.assertEqual(groups(starts, chosen, scores), (["A", "B"], ["E", "F", "G"], ["F", "G"]))
        with self.assertRaises(ValueError):
            groups(starts, {"stock": "B", "alzeo": "F"}, scores)

    def test_exact_waves_are_balanced_distinct_and_synchronized(self):
        waves = BENCH["burst_plan"](TASKS)
        self.assertEqual(len(waves), 3 * 32)
        self.assertEqual(len({json.loads(r)["cache_salt"] for _, _, r in waves}), 96)
        self.assertEqual(len({seed for _, seed, _ in waves}), 96)
        self.assertEqual({sum(label == key for label, _, _ in waves) for key in TASKS}, {16})
        self.assertTrue(all(json.loads(r)["max_tokens"] == 512 for _, _, r in waves))

        class Fake:
            def __init__(self):
                self.gate = threading.Barrier(33, timeout=5)
                self.busy = False

            def request(self, path, body=None, detailed=False):
                if path == "/v1/models":
                    return b'{"data":[{"id":"mistral-5-nano","max_model_len":1048576}]}'
                if path == "/metrics":
                    peak = 0
                    if self.busy and self.gate.n_waiting == 32:
                        self.gate.wait()
                        self.busy = False
                        peak = 32
                    return f"vllm:num_requests_running {peak}\nvllm:num_preemptions_total 0\n".encode()
                self.busy = True
                self.gate.wait()
                return {"tokens": 512, "cached": 0, "decode": 10}

        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            target = Path(work) / "waves.jsonl"
            end = BENCH["run_bursts"](Fake(), TASKS, target)
            *trials, last = map(json.loads, target.read_text().splitlines())
            self.assertEqual(last, end)
            self.assertEqual(end["median"], sorted(r["aggregate"] for r in trials)[1])
            self.assertEqual(len(trials), 3)
            for record in trials:
                self.assertEqual(record["running_peak"], 32)
                self.assertEqual(record["output_tokens"], 32 * 512)
                self.assertGreater(record["all_in_flight_s"], 0)
                self.assertEqual(len(record["rows"]), 32)
                self.assertEqual(record["aggregate"], round(16384e9 / record["elapsed_ns"], 2))
            with self.assertRaises(FileExistsError):
                BENCH["run_bursts"](Fake(), TASKS, target)

    def test_peak_or_cache_cannot_be_assumed(self):
        class Fake:
            def request(self, path, body=None, detailed=False):
                if path == "/metrics":
                    return b"vllm:num_requests_running 0\nvllm:num_preemptions_total 0\n"
                return {"tokens": 512, "cached": 0, "decode": 10}

        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            BENCH["verify_bursts"](TASKS)
        jobs = BENCH["burst_plan"](TASKS)
        with self.assertRaisesRegex(ValueError, "exactly 32"):
            BENCH["burst"](Fake(), jobs[:31])
        with self.assertRaisesRegex(ValueError, "verify a clean wave"):
            BENCH["burst"](Fake(), jobs[:32])

        class Cached(Fake):
            def request(self, path, body=None, detailed=False):
                if path == "/metrics":
                    return super().request(path)
                return {"tokens": 512, "cached": 1, "decode": 10}

        with self.assertRaisesRegex(ValueError, "hit the cache"):
            BENCH["burst"](Cached(), jobs[:32])

    def test_tokens_are_distinct_from_sse_events_and_text(self):
        parse = BENCH["response"]
        result = parse(events(), True)
        self.assertEqual((result["ttft_ms"], result["payload_ms"], result["gap_p95_ms"]), (11, 13, 30))
        self.assertEqual(result["gap_max_ms"], 30)
        self.assertEqual(parse(events(cached=16), False)["decode"], 100)
        self.assertNotIn("part", json.dumps(result))
        self.assertEqual(BENCH["percentile95"](list(range(20, 0, -1))), 19)

    def test_latency_counts_streams_with_long_pauses_at_thresholds(self):
        rows = [
            {"ttft_ms": 10, "payload_ms": 20, "gap_p95_ms": 55, "gap_max_ms": gap}
            for gap in (499.999, 500, 999.999, 1000, 1499)
        ]
        result = BENCH["summarize"]("latency", [{"rows": rows}], 5)
        self.assertEqual(result["gap_p95_ms"], 55)
        self.assertEqual(result["gap_max_ms"], 1499)
        self.assertEqual(result["streams_paused_500ms"], 4)
        self.assertEqual(result["streams_paused_1s"], 2)

    def test_refuse_incomplete_cached_or_malformed_latency(self):
        for rows in (
            list(events())[:-1],
            events(ids=[4]),
            events(ids="22"),
            events(cached=1),
            events(cached=None),
            events(cached=False),
            events(finish="abort"),
            [(0, b'data: {"error":"bad"}')],
            list(events())[1:],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                BENCH["response"](rows, True)

    def test_modified_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "article.txt"
            sample.write_text("test text", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample changed"):
                BENCH["inputs"](sample)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            BENCH["verify"](TASKS)

    def test_loopback_auth_redirect_and_sse(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            trusted = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                received.append((self.path, self.headers.get("Authorization")))
                challenge = self.headers.get("X-Alzeo-Warmup")
                if challenge:
                    key = hashlib.sha256(b"offline-example").digest()
                    proof = hmac.new(key, b"alzeo/nano/warmup/v1/" + challenge.encode(), "sha256")
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    if self.trusted:
                        self.send_header("X-Alzeo-Proof", proof.hexdigest())
                    self.end_headers()
                    return
                self.send_response(307)
                self.send_header("Content-Length", "0")
                self.send_header("Location", "/do-not-follow")
                self.end_headers()

            def do_POST(self):
                received.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _, line in events():
                    self.wfile.write(line)

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "local-key"
            key.write_text("offline-example\n", encoding="utf-8")
            client = BENCH["Client"](server.server_port, key)
            worker = threading.Thread(target=server.serve_forever, args=(0.02,))
            worker.start()
            try:
                with self.assertRaisesRegex(RuntimeError, "listener unverified"):
                    client.request("/v1/models")
                self.assertEqual(received, [("/v1/models", None)])
                Handler.trusted = True
                with self.assertRaisesRegex(ValueError, "HTTP 307"):
                    client.request("/v1/models")
                self.assertEqual(client.request("/v1/chat/completions", b"{}", True)["tokens"], 4)
            finally:
                server.shutdown()
                worker.join()
            self.assertEqual(
                received,
                [
                    ("/v1/models", None),
                    ("/v1/models", None),
                    ("/v1/models", "Bearer offline-example"),
                    ("/v1/models", None),
                    ("/v1/chat/completions", "Bearer offline-example"),
                ],
            )

    def test_report_and_all_concurrencies(self):
        class Fake:
            window = 1048576
            count = 0

            def request(self, path, body=None, detailed=False):
                if path == "/v1/models":
                    return json.dumps({"data": [{"id": BENCH["MODEL"], "max_model_len": self.window}]})
                data = json.loads(body)
                if data["max_tokens"] != (64 if detailed else 512):
                    raise AssertionError("wrong request length")
                return BENCH["response"](events(), detailed)

            def counters(self):
                self.count += 1
                return {"drafts": self.count * 2, "accepted_tokens": self.count * 3, "preemptions": 0}

        fake = Fake()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "run.jsonl"

            def run():
                with patch("time.perf_counter", side_effect=map(float, range(1000))):
                    BENCH["run"](fake, TASKS, True, path)

            fake.window = 32768
            with self.assertRaisesRegex(ValueError, "1M"):
                run()
            self.assertFalse(path.exists())
            fake.window = 1048576
            run()
            with self.assertRaises(FileExistsError):
                run()
            records = [json.loads(line) for line in path.read_bytes().splitlines()]
        self.assertTrue(records[-1]["complete"])
        self.assertEqual(records[0]["manifest"], BENCH["PLAN"])
        summaries = {(r["phase"], r["streams"]): r["summary"] for r in records if "summary" in r}
        self.assertEqual(len(summaries), 12)
        self.assertEqual(summaries["speed", 1]["by_task"], dict.fromkeys(TASKS, 100))
        self.assertEqual(summaries["speed", 32]["tokens_per_cycle"], 2.5)
        self.assertEqual(summaries["latency", 32]["ttft_p95_ms"], 11)
        self.assertEqual(summaries["latency", 32]["gap_max_ms"], 30)
        self.assertEqual(summaries["latency", 32]["streams_paused_500ms"], 0)
        for phase, n in (("speed", 252), ("latency", 240)):
            self.assertEqual(
                sum(len(r["rows"]) for r in records if r.get("phase") == phase and "rows" in r), n
            )

        checker = runpy.run_path(str(BENCH_DIR / "check-nano-speed.py"))
        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "local.jsonl"

            def recalc(items):
                data.write_text("".join(json.dumps(item) + "\n" for item in items))
                return checker["local_report"](data)

            self.assertIn("N=32", recalc(records))
            self.assertIn("preemptions 0", recalc(records))
            self.assertIn("not at the release cap", recalc(records))
            no_metrics = Path(work) / "plain.jsonl"
            with patch("time.perf_counter", side_effect=map(float, range(1000))):
                BENCH["run"](fake, TASKS, False, no_metrics)
            self.assertIn("preemptions unknown", checker["local_report"](no_metrics))
            self.assertEqual(records[1]["elapsed_s"], 1.0)
            self.assertEqual(records[1]["rows"][0]["elapsed_s"], 0.047)
            latency = next(x for x in records if x.get("phase") == "latency" and "trial" in x)
            self.assertEqual(latency["counters"]["preemptions"], 0)
            for record, field, bad in (
                (records[1], "elapsed_s", 1.02), (records[1], "aggregate", 999),
                (records[1]["rows"][0], "last_ms", 43.1), (records[1]["rows"][0], "seed", -1),
                (records[1]["counters"], "drafts", 0), (latency["counters"], "preemptions", -1),
                (latency["rows"][0], "elapsed_s", 0.012), (latency["rows"][0], "cached", False),
                (records[0], "metrics", False),
            ):
                with self.subTest(field=field), patch.dict(record, {field: bad}), self.assertRaises(ValueError):
                    recalc(records)
            with self.assertRaises(ValueError):
                recalc(records[:-1])
            with self.assertRaises(ValueError):
                recalc(records + records[-1:])
            with self.assertRaisesRegex(ValueError, "digest"):
                checker["report"](data)

    def test_scrape_metrics_handles_labels(self):
        client = BENCH["Client"](30001, None)
        raw = b'vllm:spec_decode_num_drafts_total{engine="0"} 2.0\nvllm:spec_decode_num_accepted_tokens_total 3\n'
        raw += b'vllm:num_preemptions_total{engine="0"} 2.0\n'
        with patch.object(client, "request", return_value=raw):
            self.assertEqual(client.counters(), {"drafts": 2, "accepted_tokens": 3, "preemptions": 2})
        with (
            patch.object(client, "request", return_value=b""),
            self.assertRaisesRegex(ValueError, "Missing server counter"),
        ):
            client.counters()


if __name__ == "__main__":
    unittest.main()
