# What speed and quality to expect

What the lanes measured on the reference box, how, and what the numbers mean for your own box. Every number this
repo publishes, with its method and the failed experiments, is in [BENCHMARKS.md](BENCHMARKS.md); each lane's page
gives its own.

## On the reference box

| Model | Measured on the reference box, an ASUS Ascent GX10 |
|---|---|
| [Mistral 5 Nano](mistral-5-nano-evidence.md), text and images | **60.68 tok/s** solo at temperature 1 across six tasks (58.95 after a restart). Peak median throughput of **325.58 tok/s** total at up to 32 streams on short prompts. Stock reached 29.49 and 223.93 respectively |
| Qwen4 35B-A3B · RadixArk NVFP4, with its DFlash2 draft | **118 tok/s** on one stream for code and reasoning, 220.1 in all at 16 requests, the whole 1M window, the GPU clock free (2026-12-04) |
| Qwen3.8 27B NVFP4 · RadixArk, with its DFlash2 draft | **74.1 and 77.4 tok/s** greedy median (two runs, the GPU clock capped at 2,000 MHz), 120.2 in all at 4 requests and 155.6 at 8 on 1,024-token prompts, on SGLang 1.0.0 (2026-12-02); 1M context |
| Qwen3.8 Flash-Next (176B), on **one** box | **47.9 tok/s** on code (`FLASH_TIER=context`), 262K context |
| Qwen-Image 2.1, 1024×1024 | **7.5 s** with its Turbo, 34 s without |

A second ASUS Ascent GX10, set up from scratch with that one command: [what it measured](asus-gx10.md).

## The 27B lane, over its releases

The 27B path is the fastest 27B configuration measured so far on GB10 (**SGLang + NVFP4 + DFlash2 speculative decoding with deterministic kernels, drafting from a calibrated NVFP4 head 16 deep**): **74.1 and 77.4 tok/s greedy median on `./bench/bench.sh`** on 2026-12-02, two runs on SGLang 1.0.0, the lane v1.61.0 serves, the GPU clock capped at 2,000 MHz (v0.5.22 made 64.4 and 67.7 that day under the same cap); before it, **65.2 and 68.5** on 2026-11-05, two runs on SGLang v0.5.22 without torch.compile, the lane v1.44.0 served (44.0 tok/s alone and 80.6 in all at 4 requests on SGLang's official benchmark, 8,192 tokens in and 1,024 out, GSM8K 99.2% on 250 questions; with torch.compile the same day, 71.0 and 67.4 on `./bench/bench.sh`, 42.9 and 77.0 on the official benchmark, see the CHANGELOG). Before: 71.4 measured 2026-09-17 on SGLang v0.5.19, when this lane moved to the official release image (on v0.5.21 since v1.23: the same 105 to 108 ms per drafter step; on v0.5.22 since v1.39, faster at 1 and 4 streams in the same night's A/B), against 69.8 on the image it replaced and 65.3 on the v1.9 campaign before it (per probe then: code 64.2-65.3, reasoning 65.3-66.2, math 56.6-71.3, prose 23.0-24.7). Free prose is the slow case on any drafter. **135-148 tok/s aggregate at 8 concurrent streams, 258 at 32** (carried over from the v1.2 battery; the draft only helps concurrency, re-measure on your box with `./bench/bench-matrix.sh`). Reproducible to the decimal across boots in the August study, once the kernels were made deterministic (BENCHMARKS.md, "The boot lottery"); on 2026-11-05, two runs on one boot of the lane v1.44.0 serves gave 65.2 and 68.5.

## Speed depends on what you generate

Speculative decoding accepts *predictable* tokens, so speed depends on **what the model generates**, not on one magic number.

Two instruments, both in the box, both reproducible. The headline, **74.1 and 77.4 tok/s greedy median** on 2026-12-02 (SGLang 1.0.0, the GPU clock capped at 2,000 MHz; v0.5.22 made 64.4 and 67.7 that day), is `./bench/bench.sh` (streaming decode rate net of TTFT, the repo's historical headline instrument: v1.0-v1.1 measured ~36-40 on it, v1.2 measured 41-57 per probe, v1.9 measured 64-71 per probe with the calibrated draft, the v1.14 move to the official release image measured 71.4 against 69.8 on the image it replaced, and the lane v1.44.0 served, without torch.compile, 65.2 and 68.5 on 2026-11-05 against 71.0 and 67.4 with it the same day, spreads that overlap). The table below is the harsher one: the frozen battery `./bench/bench-matrix.sh` (two-call wall-clock delta, comparable across engines and boxes):

| What you generate (thinking on, battery v1) | v1.9 (NVFP4 draft D16, this repo) | v1.2 (DFlash2, this repo) | v1.1 (DSpark) | Stable-MTP engines |
|---|---|---|---|---|
| Agentic coding (code, diffs, tool calls) | **40 / 34** | 32-40 | 28-36 | 24-28 |
| Math & structured reasoning | **49.5** | 41-44 | 38-42 | 24-33 |
| Technical explanations (FR) | **32** | 26 | 23-25 | ~22 |
| Free-form prose EN / FR / DE | **22 / 20 / 18** | 22 / 20 / 17 | 17 / 14 / 13 | 17-20 |
| **8 concurrent streams, aggregate** | **135-148 (v1.2 battery)** | 135-148 | 100-104 | ~92 |
| **32 concurrent streams, aggregate** | **258 (v1.2 battery)** | 258 | not measured | not measured |

v1.9 wins every row of the frozen battery against v1.2 except eval-style math (one skipped sample on the v1.9 run; `./bench/bench.sh` math peak 57-71) and holds prose, historically the weak spot of block drafters. Every number above is deterministic across boots (`--disable-flashinfer-autotune`, see BENCHMARKS.md "The boot lottery") and was re-verified after a full machine reboot, with output-quality canaries passing. This machine serves its own opencode sessions daily on this config (stretched to the 1M preset from the field report below): if something breaks, it breaks here first.

## Quality, measured

**Quality, measured (not claimed).** The 27B lane, same box, v1.2.1 (2026-08-20), thinking on:

| Quality check | Result |
|---|---|
| GSM8K, 200 problems | **94.0%** (188/200), exact parity with the DSpark profile |
| IFEval, 200 prompts | **81.4%** prompt-level / **87.4%** instruction-level |
| tool-eval-bench, 69 scenarios | **91/100** (Excellent), reproducible to the point across seeds |
| Independent users on this config | **92-94/100** tool-calling ([forum thread](https://forums.developer.nvidia.com/t/380257)) |
| Losslessness | token-identity study vs the pure model in BENCHMARKS.md ("The losslessness study") |

On the engine it runs today (SGLang 1.0.0 without torch.compile), SGLang's own GSM8K
(`sglang.test.run_eval`, 250 problems, the test set's 6th to 255th after the five it shows as examples, 8 at a time)
gives **99.2%** (250 problems, 2026-12-02; v0.5.22 gave 98.8% the same day, and 99.2% on 2026-11-05, BENCHMARKS.md). The table's GSM8K is the v1.2.1 study's, 200 problems on that release's
engine: the two scores are not a before and after.

And the flash lane (`flash`, the RadixArk export), measured on this box on 2026-09-18 at the
`context` tier, every eval run against the serving surface this repo installs:

| Quality check | Result |
|---|---|
| GSM8K, 1,314 questions (its 1,319 less the 5 shown as examples) | **97.41%** |
| MMLU, 500 questions | **90.8%** (STEM 95.6, other 94.2, social sciences 89.2, humanities 86.1) |
| HumanEval, 164 problems, pass@1 at temperature 0 | **95.73%** (157/164) |
| Tool calling, `./tools/tools-check.py`, 15 cases | **15/15** with reasoning off, **15/15** with reasoning on |
| Needle retrieval at 120K and 200K prompt tokens | **2/2 exact** |
| `conc-check.py`, serial and 4 concurrent | **40/40 and 80/80 exact**, no false or cross-contaminated answer |

The same battery ran against `flash-nvda`, NVIDIA's export of the same model, and the two tie
inside the sampling noise on every one of them. Their N-gram tables are the same bytes; the
difference that does hold up is the KV pool, in RadixArk's favour. Method and full table:
BENCHMARKS.md, "RadixArk against NVIDIA, head to head".

Full study (methodology, engine-vs-engine matrix, an independent reproduction, the physics of the GB10 ceiling, and a frozen benchmark battery you can run against **any** engine, `./bench/bench-matrix.sh`): in **[BENCHMARKS.md](BENCHMARKS.md)**.

How the repo is tested, and what the tests found in code that was already in production: in **[TESTING.md](TESTING.md)**. Measured branch coverage with a floor per module, property-based checks over generated inputs, a fuzzed and state-machine-simulated proxy, and a mutation score, because a suite written alongside its own code has to be asked whether it would notice the code being wrong (`lifecycle.py`: 74.8% of injected faults caught before that question was asked, 90.8% after). Everything else this repo documents is in [the documentation index](README.md).

[Back to the documentation index](README.md)
