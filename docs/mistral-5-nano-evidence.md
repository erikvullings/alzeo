# Mistral 5 Nano measurements on GB10

[Try Nano](mistral-5-nano-lane.md#load-it) · [Verify the results](#check-the-arithmetic) · [Model card](models/mistral-5-nano.md)

## What we verified

- [Weights](#weight-layouts). Reversing the layouts recovered all 50,918,326,272 values
  and 1,500,413,952 scales we checked. The checkpoint already contains MXFP4 weights.
  Both engines use an FP8 KV cache.
- [Next-token probabilities](#numerical-agreement). The first 80 excerpts passed 8 of 10
  checks, missing both KL limits. A [follow-up on 320 fresh excerpts](#independent-replication-results-21-december-2026)
  and the [combined study](#including-the-initial-study) both passed 10 of 10 using the same
  margins. The [capability tests](#capability-tasks) measure answers separately.
- [Speed](#decode-speed). On one GB10 at temperature 1, the median of three single-stream
  six-task averages was 29.49 tok/s for stock and 60.68 for Alzeo. A second start
  gave 29.35 and 58.95. At a [limit of 32 streams](#aggregate-output-time-to-first-token-and-pauses),
  the best total throughput for 36 requests was 223.93 and 325.58 tok/s.
  With [exactly 32 simultaneous requests](#exactly-32-requests-at-a-time) and no refills,
  the selected configurations reached 254.31 and 325.49 tok/s across the whole machine.
  Median first content arrived in 8.27 and 5.12 seconds, respectively.
- [Answers](#capability-results-22-december-2026). The first run passed seven of eight checks.
  IFEval strict fell from 90.76% to 87.62%. The [follow-up](#follow-up-on-instruction-following)
  passed its release criteria on the same prompts with new draws. At 16,384 tokens
  stock still led 506 to 494 out of 541. The confidence interval at that budget
  includes losses larger than our three-point margin.

## Stock and Alzeo at a glance

Use the link below each chart for the underlying values and test conditions.

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-engine-still.svg"><img src="img/nano-engine.svg" width="720" alt="Stock and Alzeo decode rates by task, with one active stream."></picture></p>

[Decode speed · full results](#decode-speed)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-scale-still.svg"><img src="img/nano-scale.svg" width="720" alt="Aggregate output, first-token latency and pauses with 1 to 32 streams."></picture></p>

[Throughput and latency · full results](#aggregate-output-time-to-first-token-and-pauses)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-kernels-still.svg"><img src="img/nano-kernels.svg" width="720" alt="Optimizations for GB10, target comparisons and both KL studies."></picture></p>

[Kernels and numerical agreement · full results](#numerical-agreement)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-abilities-still.svg"><img src="img/nano-abilities.svg" width="720" alt="Six task scores, the initial IFEval miss and two new draws on the same instructions."></picture></p>

[Task results · full results](#capability-results-22-december-2026)

## How we decide whether to ship

We fixed the criteria below on 21 December 2026 at 08:29 CET, before reading confirmation
scores. The original plan has SHA-256
`5a8d658259b1e6e4a14db3f8d62c68ccdf2442b1f32e6c6fd5e3277cf602eca8`.
This is a local record. A digest alone cannot establish its creation time.

We select each engine by median single-stream decode speed over three passes of the same
six tasks at temperature 1, using aggregate throughput to break ties. We repeat the comparison
at the shipping window and memory budget. Peak results on a single metric are separate from
the selection rule. Both runs use the same GX10, a 2,000 MHz GPU clock ceiling, up to 32 sequences,
an 8,192-token prefill budget and `fp8_ds_mla` KV. Stock is
[Mistral's preview runtime](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3).
Both use [the same checkpoint and tokenizer](../lanes/mistral-5-nano.sha256).

**The first study failed on both KL bounds.** The original rule required all ten numerical
checks and all eight capability checks. After seeing that outcome we defined one
[replication](#independent-replication-plan) with the same margins. We required it to pass both
on fresh data and with the original study included.

**The first capability study missed the IFEval rule.** We then fixed a separate
[follow-up plan](#follow-up-on-instruction-following) before collecting any new responses.
It applies the same eight criteria to five comparisons, including the initial run
in two of them. We also check for excess truncation. No engine settings changed
between the initial study and its follow-up apart from the stated seeds and output budgets.

Any unresolved target weight change beyond stock, invalid speculation, corruption,
crash or model-serving safety regression also blocks a release. A failed gate stays in the record. A corrected build
requires fresh confirmation. The measurements cannot guarantee identical answers on future inputs.

## What counts as stock

Stock uses Mistral's preview at `16916ca8` with two hardware compatibility edits.
On SM12x the [MXFP4 expert dispatch](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py#L499-L509)
takes the existing SM90 branch, and the [sparse attention capability check](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py#L225-L230)
allows major version 12. This is a local GB10 build.
We used the arm64 [vLLM wheel](https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl)
with SHA-256 `580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a`.
We rebuilt `_C_stable_libtorch` and `_moe_C_stable_libtorch` from Mistral's tree for
architecture 12.0 with CUDA 13.0.3 and PyTorch 2.14.0 on both sides.

<details>
<summary>Stock launch settings and measurement order</summary>

We read the two runtime images offline. Their Python 3.12.3 environments contained the same
234 distribution names and versions. In `/opt/mistral5/vllm` we checked 7,008 stock files
and 7,024 Alzeo files against the expected sources, libraries or bytecode. The two trees
share 6,987 byte-identical files. These counts exclude `__pycache__`. The only file there,
a stock cache of `envs.py`, matched a fresh compilation at the Python code object level.

| Runtime | SHA-256 of the sorted vLLM file manifest |
| --- | --- |
| Stock | `0d283037a9fbfd55c6af12e683a505eba1b16e3114f85fd54879510e121a3ad4` |
| Alzeo | `e2733943ad61d99e42a1fa4928d57f09f87821a2d2ed13508389c6239f7e3cbc` |

Inside each image, use the following command to identify that exact tree. Rebuilding native
extensions or generating new version metadata can change the digest.

```bash
cd /opt/mistral5
find vllm -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

For the full-window speed grid we tried one and two draft tokens with probabilistic
drafts and block verification. We also tried two draft tokens with
[Mistral's defaults](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/config/speculative.py#L608-L700)
of greedy drafting and standard rejection. The target samples at temperature 1 in all three.
The following example uses one probabilistic draft token. Set `num_speculative_tokens` to 2
for the second setting. Remove the two sampling method fields for the third.

```bash
vllm serve /model --served-model-name mistral-5-nano \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 1048576 --gpu-memory-utilization 0.82 --max-num-seqs 32 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --moe-backend humming --mm-encoder-attn-backend TORCH_SDPA \
  --kv-cache-dtype fp8_ds_mla --linear-backend b12x --max-num-batched-tokens 8192 \
  --enable-prompt-tokens-details --anthropic-disabled-thinking-effort low \
  --allowed-media-domains media.invalid --prefix-match-unit 64 \
  --enable-mamba-shared-prefix-checkpoint --override-generation-config.temperature=1.0 \
  --override-generation-config.top_p=1.0 --override-generation-config.min_p=0.005 \
  --host 127.0.0.1 --port 30040
```

Here `/model` points to the pinned snapshot. Use a private, isolated machine for this
unauthenticated benchmark. Run the example directly on the host or in a container
with host networking. Our Docker bridge run used `--host 0.0.0.0 --port 8000`
**inside the container** and `-p 127.0.0.1:30040:8000` on the Docker command
line, with a 110 GiB memory limit and no additional container swap. Keep other
containers off that network. In both setups check the model name with
`curl --fail --noproxy '*' http://127.0.0.1:30040/v1/models` on the same host.
The [Alzeo lane](../systemd/qwen38-mistral-5-nano.service.template)
uses authentication. For the speed comparison we used isolated servers with the same
network path and no authentication on both sides. A fresh server first had to pass ten
functional checks including vision and tools. We then measured throughput at increasing
concurrency, followed by separate latency bursts. Compilation caches could persist across
starts. No other model served traffic during these measurements.

The grid covers the tested configurations on one machine. Other settings, other revisions,
long prompts and the overhead of real clients can change the ranking.

</details>

## Decode speed

One ASUS Ascent GX10 with NVIDIA GB10, driver 580.196.07, 1,048,576-token window, short prompts, temperature 1, top-p 1 and min-p 0.005. These measurements apply to six specific tasks and do not estimate speed at a full context.

By the single-stream selection rule we use stock **A** and Alzeo **F** for the capability tests. The first row shows each selected configuration's median of the three six-task means. Each task row shows the best median for that task. Letters identify the server starts below.

| One stream | Stock tok/s | Alzeo tok/s | Change |
| --- | ---: | ---: | ---: |
| Six-task mean | 29.49 A | 60.68 F | +105.8% |
| Code | 30.54 A | 61.75 G | +102.2% |
| French prose | 27.40 B | 51.48 F | +87.9% |
| English prose | 28.33 A | 55.89 F | +97.3% |
| Summarization | 29.32 B | 56.68 F | +93.3% |
| Math | 31.90 D | 67.20 E | +110.7% |
| Tool calling | 31.40 D | 71.87 F | +128.9% |

**Which numbers apply to the release package?** Starts F and G used the same Alzeo GB10 Engine
package (`0dda15b2`). Together they set five of the six Alzeo task results above. For math the
earlier build E led with 67.20 tok/s. The release package reached 62.32 in F and 66.45 in G.
The [offline checker](#recalculate-speed-and-latency) also reports the best result per row
restricted to this package, including latency measurements.

## Aggregate output, time to first token and pauses

Each cell gives **stock / Alzeo**. Pick the best available median throughput and the lowest measured latency or gap separately. A configuration that wins at one load can lose at another. Use the next table to compare two fixed configurations.

The throughput test assigns a multiple of six requests to a pool of workers, with up to 512 generated tokens per request. At 32 streams each pass covers 36 requests. As workers finish, they take the four remaining jobs. Total tok/s counts all output tokens, including reasoning, over elapsed time from launch to last completion. Decode per stream averages individual rates from first to last content event and excludes the first generated token.

The separate latency test sends synchronized requests with a 64-token cap and zero cached tokens. TTFT ends at the first event with a generated token ID. First content ends at the first event with reasoning, text or a tool call. Timings start at the client.

| Streams | Total tok/s | TTFT p50 ms | TTFT p95 ms | First content p50 ms | Gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.63 B / 58.71 F | 476.4 A / 271.1 F | 1000.6 B / 771.7 G | 531.7 A / 308.1 F | 60.2 A / 40.8 G |
| 2 | 51.38 B / 91.55 F | 803.8 B / 458.2 G | 1118.0 B / 853.8 E | 862.1 B / 504.0 G | 65.6 A / 50.2 F |
| 4 | 71.83 B / 124.58 F | 1474.0 C / 900.0 G | 1755.7 A / 1170.5 G | 1576.3 A / 1058.6 E | 79.3 A / 65.3 F |
| 8 | 112.11 A / 168.24 G | 2435.0 D / 1365.6 F | 2802.4 D / 1640.8 F | 2565.2 B / 1441.3 F | 100.7 B / 93.0 F |
| 16 | 150.28 B / 233.03 F | 4256.5 A / 2345.8 F | 5082.1 C / 2449.7 F | 4454.9 A / 2449.4 F | 131.0 A / 127.4 G |
| 32 | 223.93 B / 325.58 F | 6960.8 C / 4149.8 G | 8757.5 B / 4581.9 E | 7233.2 C / 4279.7 G | 187.5 A / 177.6 F |

With starts **A / F** held fixed, the observations below include the median per-stream decode speed and the largest pause between received content events. A single event can carry multiple tokens. First content includes reasoning and tool calls.

| Streams | Total tok/s | Decode per stream | TTFT p50 ms | First content p95 ms | Max gap ms | Tokens/cycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.55 / 58.71 | 29.49 / 60.68 | 476.4 / 271.1 | 1080.7 / 808.5 | 117.0 / 79.3 | 1.643 / 2.302 |
| 2 | 50.68 / 91.55 | 26.73 / 47.59 | 832.0 / 465.2 | 1210.8 / 982.9 | 402.9 / 115.4 | 1.626 / 2.245 |
| 4 | 70.92 / 124.58 | 23.86 / 40.09 | 1504.2 / 920.3 | 1845.4 / 1250.8 | 464.2 / 148.8 | 1.642 / 2.282 |
| 8 | 112.11 / 164.44 | 18.69 / 26.82 | 2498.3 / 1365.6 | 3099.3 / 1713.0 | 677.9 / 182.0 | 1.634 / 2.219 |
| 16 | 147.63 / 233.03 | 14.00 / 20.38 | 4256.5 / 2345.8 | 5201.4 / 2542.0 | 700.3 / 249.4 | 1.638 / 2.289 |
| 32 | 222.96 / 325.58 | 10.69 / 14.22 | 7547.9 / 4220.7 | 9055.1 / 4782.4 | 1114.6 / 1867.2 | 1.638 / 2.276 |

## Individual starts

All dates are December 2026 in Paris time (CET). MTP depth counts proposed tokens per cycle. Probabilistic runs use block verification. The two Alzeo builds use a 65,536-token draft vocabulary and the full target vocabulary for verification. The run log identifies the exact package digests.

| Run | Ended | Engine | MTP and setting | Solo passes (tok/s) | Median | Ready (s) | Nominal KV tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 21 Dec 12:59 | Stock | 1 probabilistic | 29.49 / 29.71 / 29.27 | 29.49 | 112 | 5,770,948 |
| B | 21 Dec 15:15 | Stock | 1 probabilistic | 29.35 / 29.27 / 29.66 | 29.35 | 114 | 5,768,428 |
| C | 21 Dec 16:59 | Stock | 2 stock defaults | 27.21 / 27.63 / 28.24 | 27.63 | 118 | 5,571,793 |
| D | 21 Dec 17:27 | Stock | 2 probabilistic | 28.94 / 28.43 / 28.72 | 28.72 | 122 | 5,595,475 |
| E | 21 Dec 13:17 | Alzeo | 3 baseline GDP | 56.80 / 57.44 / 58.35 | 57.44 | 144 | 4,679,527 |
| F | 21 Dec 14:48 | Alzeo | 3 interleaved GDP | 58.44 / 61.15 / 60.68 | 60.68 | 136 | 4,765,880 |
| G | 21 Dec 17:44 | Alzeo | 3 interleaved GDP | 60.18 / 58.95 / 58.72 | 58.95 | 144 | 4,820,708 |
| X | 21 Dec 16:30 | Alzeo | 3 interleaved GDP | 60.10 / 59.03 / 59.30 | 59.30 | 138 | 4,739,837 |

### Long pauses at 32 streams

Each start includes three synchronized waves of 32 short responses. Count a response once per threshold if any two consecutive content events were at least that far apart. The gap p95 above is the median of the per-response 95th percentiles. A long pause in one response can coexist with a low median.

| Run | Gap p95 ms | Max gap ms | At least 0.5 s | At least 1 s | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 187.5 | 1114.6 | 44 / 96 | 2 / 96 | 0.0 |
| B | 384.4 | 1092.4 | 55 / 96 | 1 / 96 | 0.0 |
| C | 368.7 | 768.4 | 45 / 96 | 0 / 96 | 0.0 |
| D | 412.8 | 1008.8 | 53 / 96 | 2 / 96 | 0.0 |
| E | 191.2 | 1206.9 | 1 / 96 | 1 / 96 | 0.0 |
| F | 177.6 | 1867.2 | 6 / 96 | 1 / 96 | 0.0 |
| G | 201.7 | 1210.8 | 2 / 96 | 2 / 96 | 0.0 |
| X | 191.3 | 891.8 | 5 / 96 | 0 / 96 | 0.0 |

Run A overlapped a host code check at 16 streams. The same settings in run B without that overlap gave 150.28 tok/s against 147.63. The solo selection metric preceded that overlap.

A and B use the same stock settings. E is the earlier Alzeo build. F, G and X use the selected package. G is its independent restart. Run X overlapped an unrelated CPU test for roughly the first 33 seconds of the single-stream measurement. We excluded that start before reading the rates and reran the same configuration. The overlap alone does not establish a performance effect.

## Power and available memory

Samples are about five seconds apart during the throughput workload. The last column estimates GPU joules per output token by multiplying average reported GPU power by duration and dividing by total output. It includes prompt processing. It excludes the separate latency workload and does not measure power at the wall. GPU busy time does not measure memory bandwidth.

| Run | Samples | SM MHz | GPU peak °C | Hottest sensor °C | Min available GiB | GPU busy % | Mean W | Peak W | Est. J/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 243 | 1989 | 65.0 | 80.2 | 10.45 | 95.17 | 19.85 | 32.11 | 0.1899 |
| B | 242 | 1989 | 66.0 | 81.9 | 15.05 | 94.52 | 21.05 | 27.42 | 0.2006 |
| C | 257 | 1989 | 67.0 | 80.3 | 14.33 | 94.49 | 21.88 | 30.57 | 0.2208 |
| D | 248 | 1989 | 67.0 | 80.4 | 14.08 | 94.67 | 21.55 | 27.55 | 0.2106 |
| E | 150 | 1989 | 69.0 | 78.9 | 15.89 | 95.26 | 23.75 | 38.71 | 0.1395 |
| F | 146 | 1989 | 69.0 | 79.9 | 15.23 | 95.05 | 24.78 | 39.07 | 0.1421 |
| G | 147 | 1989 | 67.0 | 78.7 | 14.43 | 95.95 | 24.64 | 36.36 | 0.1424 |
| X | 147 | 1989 | 69.0 | 81.7 | 15.52 | 95.95 | 24.87 | 43.2 | 0.1442 |

### Traffic at the L2 cache

We sampled hardware counters during steady decoding separately from the service tests.
Each window lasted about 2.7 seconds, with every stream producing tokens throughout.
Both engines used the selected settings, with a 110 GiB container limit for these diagnostics.
Stock used one draft token and Alzeo used three.

The table reports **L2 read misses plus L2 writes** in GB/s, with ranges for multiple
windows. Cache writes can be combined before they reach memory. A miss can be served
elsewhere in the system. These rates cannot establish sustained DRAM bandwidth or a
hardware limit on tokens per second.

| Streams | Windows per engine | Stock GB/s | Alzeo GB/s |
| ---: | ---: | ---: | ---: |
| 1 | 3 | 194.49 to 195.47 | 194.82 to 196.59 |
| 2 | 1 | 203.00 | 195.46 |
| 4 | 1 | 215.03 | 200.90 |
| 8 | 1 | 221.41 | 211.19 |
| 16 | 1 | 227.32 | 212.73 |
| 32 | 2 | 235.18 to 235.79 | 208.85 to 212.77 |

At 32 streams this amounted to roughly **0.80 to 0.84 GB per output token** for stock and
**0.53 to 0.56 GB** for Alzeo. We divided the counted bytes by the sum of the token counts
in `per_stream_counts`. Events near the two time boundaries can land on either side of
a sample. These short intervals exclude startup, prompt work and the time it takes for
the last streams to finish. Use the [full workloads](#aggregate-output-time-to-first-token-and-pauses)
to compare throughput.

We used the real-time L2 sector counters via CUPTI. For each window, add `read_miss` and
`write`, multiply by [32 bytes per sector](https://docs.nvidia.com/nsight-compute/ComputeTriage/)
and divide by `ns`. Decimal GB/s and bytes/ns are numerically equal. We excluded the first
partial interval and checked the timing of the remaining samples. The raw counts and
counts from a calibration copy of 42 GiB per direction are in `nano-l2.json`
(SHA-256 `4198186f412c2211df04dd7991177132ac7b4184440816cdd668189af1ec0c92`).

## Recalculate speed and latency

The per-request file `nano-performance.json` has SHA-256 `f768bbc6a645f7a51d14583bf667e743a43eea532f1e4d88ece773e7ce9e1d26`.
It includes all reported starts. The original clients ran on the same host as a dedicated engine, without the cockpit proxy or a bearer handshake. The public benchmark checks the same request fingerprint, uses a monotonic timer, and additionally verifies the listener for an authenticated run. It cannot reproduce random output or exact wall times.

Speed passes record whole-batch output rates before rounding durations to 0.1 seconds. Use the recorded rates to reproduce medians. Recalculating rates from rounded times will give small differences. The separate first-token trials require zero cached tokens and every generated token ID. Prompt lengths and request counts are reported for those trials.

Save the [release files](#verify-the-release-on-a-laptop) in `nano-results`.
Run all the individual checks from the repository root.

```bash
python3 -I bench/check-nano-speed.py nano-results/nano-performance.json
```

[The checker](../bench/check-nano-speed.py) verifies the file digest, workload fingerprint,
request order and token counts. It recomputes 96 summaries from 3,936 measurements across
eight starts. The table shows the best stock result, the best Alzeo result and the best
eligible start of the selected Alzeo package. Each number includes the start letter.
The checker retains X for inspection and excludes it from all three rankings.
These checks cover the recorded timings and arithmetic. Repeating the benchmark requires the hardware.

## Long context and prefix sharing

Each pair shows **stock / Alzeo**. One run per engine, temperature 0.
The archive grows in four steps. Each step reserves 1,024 tokens for a reply.
TTFT runs from the local request to the first streamed token ID. Each row
reports the cache actually reused, so these times do not measure cold prefill at every length.

| Input | Cached | Output | TTFT s | Total s | Raw line | Final answer |
| --- | --- | --- | --- | --- | --- | --- |
| 31,744 | 0 / 0 | 50 / 50 | 11.027 / 11.006 | 12.677 / 11.862 | No / No | Yes / Yes |
| 130,048 | 31,680 / 31,680 | 41 / 41 | 39.732 / 39.058 | 40.992 / 39.707 | No / No | Yes / Yes |
| 523,264 | 129,984 / 129,984 | 75 / 75 | 257.652 / 253.903 | 260.097 / 255.265 | No / No | Yes / Yes |
| 1,047,552 | 523,200 / 523,200 | 149 / 323 | 616.862 / 612.720 | 621.923 / 618.650 | No / No | Yes / Yes |
| 1,048,448 | 1,047,488 / 1,047,488 | 128 / 128 | 1.931 / 2.037 | 7.680 / 5.905 | Capacity only | Capacity only |

The original check compares the raw last line and requires a stop before the cap.
We found during the stock run that the closing `[/THINK]` tag touched the first
digit. We kept that check and added a second one for both engines. It compares
the entire visible reply after the final reasoning boundary with the requested
string, allowing only outer whitespace and a terminal marker. Ambiguous or
incomplete evidence is unknown. A response at the output limit always fails.
The fifth request forces 128 more tokens, reaching 1,048,576 in total. Both services
also returned HTTP 400 for a full window plus one requested token. We checked
those two HTTP responses separately. The archive report covers the five
in-window requests. The [twelve-profile report](#choosing-a-memory-profile)
includes the refusal status for each Alzeo setting.

### 32 questions about the same archive

A separate request primes a junction after 196,608 shared tokens.
All 32 requests start together with different endings and a 512-token reply
limit. The same raw and visible checks apply. The two code checks look for the assigned eight-digit codes in the
last 800 characters of each response. This test covers a shared history.
It cannot establish isolation for arbitrary inputs or the size of the pool for independent histories.

| Shared prefix test | Stock | Alzeo |
| --- | --- | --- |
| Raw last line exact out of 32 | 0 | 0 |
| Final answer exact out of 32 | 32 | 32 |
| Full answer unavailable out of 32 | 0 | 0 |
| Own code last out of 32 | 32 | 32 |
| Tail with someone else’s code out of 32 | 0 | 0 |
| At least 192,512 cached out of 32 | 32 | 32 |
| Fewest cached tokens | 195,840 | 195,712 |
| Peak running requests sampled | 32 | 32 |
| Preemptions | 0 | 0 |
| TTFT median in s | 2.540 | 2.694 |
| TTFT maximum in s | 2.805 | 2.919 |
| Wall time in s | 7.17 | 8.42 |
| Generated tokens | 2,077 | 2,047 |
| Monitoring errors | 0 | 0 |

`nano-context.json` SHA-256 `6ef3e57530dcc5b9fec046daae75853a731ec01b112d6b0d5ad84159a30287c9`.

### Recreate all 39 completion requests

Use Python 3.12 with `mistral-common==2.0.0rc1` and the
[pinned tokenizer](../lanes/mistral-5-nano.sha256). The
[offline generator](../bench/prepare-nano-context.py) recreates the synthetic
shipping records, overwrites five token ranges with museum identifiers and
checks the SHA-256 digests of the archive and both question sets. It writes
about 59 MiB with the optional request bodies. It never contacts an engine.

```bash
python3 -I bench/prepare-nano-context.py /path/to/tekken.json nano-archive --bodies
```

With a fresh server for each engine, use the JSON files in
`nano-archive/requests/` as bodies for `POST /v1/completions`. Send files 0 to 6
in numeric order, one at a time. File 5 should fail with HTTP 400. File 6
primes the cache with 196,624 input tokens. After it finishes, launch the
32 files starting with `7-parallel-` together. The prompts already contain the
opening tokens for low reasoning effort. Do not apply a second chat template.

Keep `cases.json` and `group1.json` for scoring. Concatenate streamed text
per request and take the last 800 characters for the checks above. Match
the codes in `expected` in order, separated by one space. For the parallel
requests, the last identifier belongs to one particular request. Each
neighboring pair also reverses the order of the first two identifiers.

## What prefix warming buys on the first turn

Each pair shows **stock / Alzeo**. We replay the same isolated client
requests directly to each local engine, with a 64-token cap at
temperature 1. First measures time from sending the request to receiving the
first nonempty reasoning, text or tool event. Gap is the longest pause between
these events. Prep is separate time spent warming the prefix before sending.
The clock excludes client startup, the cockpit proxy and screen rendering.

| Client | Prefix | Input | Cache hits | Prep ms | First ms | Gap ms |
| --- | --- | --- | --- | --- | --- | --- |
| OpenCode | No prefix | 4,749 | 0 / 0 | 0.00 / 0.00 | 2127.05 / 1995.60 | 61.80 / 44.00 |
| OpenCode | Common | 4,749 | 1,280 / 0 | 1079.50 / 1066.10 | 1732.20 / 1993.65 | 61.75 / 44.05 |
| OpenCode | Project | 4,749 | 4,736 / 4,736 | 2168.95 / 2078.20 | 377.00 / 169.50 | 61.00 / 43.75 |
| OpenCode | Repeat | 4,749 | 4,736 / 4,736 | 0.00 / 0.00 | 372.35 / 154.50 | 63.10 / 42.40 |
| claude-local | No prefix | 11,635 | 0 / 0 | 0.00 / 0.00 | 4421.15 / 4321.25 | 62.90 / 43.35 |
| claude-local | Common | 11,635 | 704 / 704 | 831.65 / 785.80 | 4322.75 / 4369.90 | 62.55 / 42.75 |
| claude-local | Project | 11,635 | 11,584 / 11,584 | 4362.25 / 4344.30 | 420.40 / 234.55 | 61.90 / 43.35 |
| claude-local | Repeat | 11,635 | 11,584 / 11,584 | 0.00 / 0.00 | 403.45 / 225.80 | 63.00 / 43.70 |
| OpenCode | Git, old | 4,749 | 0 / 0 | 2237.80 / 2143.75 | 2118.80 / 1989.50 | 62.35 / 43.55 |
| OpenCode | Git, current | 4,749 | 4,736 / 4,736 | 2162.80 / 2071.35 | 377.50 / 167.35 | 61.90 / 43.90 |
| claude-local | Git, old | 11,765 | 0 / 0 | 4354.80 / 5060.10 | 4609.05 / 5443.70 | 62.95 / 44.20 |
| claude-local | Git, current | 11,765 | 11,520 / 11,264 | 4424.30 / 5088.15 | 620.05 / 532.25 | 61.75 / 44.60 |
| Agent | No prefix | 4,759 | 0 / 0 | 0.00 / 0.00 | 2131.55 / 2051.45 | 63.15 / 39.80 |
| Agent | Old common | 4,759 | 0 / 0 | 1021.05 / 932.80 | 2115.40 / 2048.15 | 58.25 / 40.85 |
| Agent | Common | 4,759 | 1,408 / 1,408 | 1089.15 / 1056.55 | 1852.65 / 1695.70 | 61.45 / 40.75 |

Each cell is a median over six trials, or four for Git. We rotate the
order and separate cache namespaces. No prefix starts with an empty cache
for this request on a loaded model. Repeat immediately resends that same
request. Common uses only the shared start of two clean sessions. Project
adds explicitly enabled project context. For Git we compare ignoring and
recognizing the repository marker. The Agent comparison uses the OpenCode
Web request with the old and corrected model label and tool configuration.

For these measurements the OpenCode common prefix had 1,427 tokens. The
Web request matched its first 1,425 tokens. A project with instructions in
`AGENTS.md` diverged at offset 1,392. Alzeo reused 1,408 tokens for Web and
zero for that project. Stock reused 1,408 and 1,280, respectively. Also,
warming 704 reusable tokens did not shorten the measured first turn on
claude-local with Alzeo. Warming the project takes longer yet can move
most of the work ahead of the first request. It requires explicit opt-in.

## Exactly 32 requests at a time

We use the selected stock configuration with one probabilistic draft token and
the Alzeo package with three, as in the first-turn comparison. Three separate
waves, no refills, 512-token cap, temperature 1 and zero prefix hits. Both servers reached 32 running requests in every wave. Overlap is the
time between the last client start and the first finish. Decode per stream
averages individual decode rates. Total tok/s counts all outputs over wall time
from first launch to last finish, including prefill.

| Wave | Output | Launch ms | Total s | Overlap s | Decode per stream | Total tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16,384 / 16,384 | 3.25 / 3.25 | 65.47 / 48.66 | 57.78 / 37.51 | 9.55 / 13.12 | 250.26 / 336.70 |
| 2 | 16,384 / 16,384 | 3.11 / 2.97 | 64.26 / 50.70 | 58.27 / 39.35 | 9.53 / 13.04 | 254.96 / 323.16 |
| 3 | 16,384 / 16,384 | 3.74 / 2.20 | 64.43 / 50.34 | 57.60 / 37.99 | 9.68 / 12.90 | 254.31 / 325.49 |

| Thirty-two at a time | Stock | Alzeo |
| --- | --- | --- |
| Median total, tok/s | 254.31 | 325.49 |
| Equal share of total, tok/s | 7.95 | 10.17 |
| Decode p05 per stream, tok/s | 8.86 | 11.41 |
| Decode median per stream, tok/s | 9.650 | 12.915 |
| Decode p95 per stream, tok/s | 10.12 | 15.21 |
| First content median, ms | 8,267.78 | 5,119.99 |
| First content p95, ms | 9,473.35 | 6,086.19 |

An equal share divides the unrounded total by 32, including prompt processing
and waiting for the slowest request. The decode rates use the time from the
first to the last content chunk of each stream. We measure the first content
from each request's own start. Median and nearest-rank percentiles pool all 96
streams. The [earlier throughput comparison](#aggregate-output-time-to-first-token-and-pauses)
uses 36 requests with up to 32 running at once.
To reproduce the three waves, use `bench/bench-nano.py --burst-32` with
the same task inputs and a fresh server.

From the repository root, recompute the first turns, concurrency statistics
and archive counts from the two numeric files. This checks stored flags and
timestamps. It cannot independently rescore text from a count.

```bash
python3 -I bench/check-nano-service.py nano-results --warmup
```

`nano-first.json` SHA-256 `94f8397a4b13f489cf7c96c72c05ad6d9c03e54a1a738ec58faa24cb30c8584f`.

## First turn in a folder with instructions

We compared three ways of preparing OpenCode's common prefix. Two empty
sessions shared 1,427 tokens. Adding a disposable `AGENTS.md` to one of them
let us stop at 1,392, before the project instructions. The third option
prepares both lengths, shorter first. The replay uses the same two Agent
and project inputs as above. No user's project or history enters this test.

Each pair is **stock / Alzeo**, medians over all six orders with a separate
cache namespace per treatment. Prep covers tokenization and the warmup calls
before the first turn. First ends at the first nonempty reasoning,
text or tool event. The clock excludes client startup and screen rendering.

| OpenCode | Tokens prepared | Cache hits | Prep ms | First ms |
| --- | --- | --- | --- | --- |
| Agent | 1,427 | 1,408 / 1,408 | 1115.10 / 1085.60 | 1861.85 / 1679.95 |
| Agent | 1,392 | 1,344 / 1,344 | 1070.65 / 1023.25 | 1880.45 / 1772.85 |
| Agent | 1,392 then 1,427 | 1,408 / 1,408 | 1610.90 / 1456.20 | 1851.65 / 1677.15 |
| Project | 1,427 | 1,280 / 0 | 1097.30 / 1061.55 | 1733.35 / 1964.40 |
| Project | 1,392 | 1,344 / 1,344 | 1066.05 / 935.65 | 1858.75 / 1735.95 |
| Project | 1,392 then 1,427 | 1,344 / 1,344 | 1564.85 / 1465.35 | 1854.35 / 1720.25 |

On this project, preparing both prefixes saved 244.15 ms on the first Alzeo
turn compared with the clean prefix alone, with a shorter wait in
all six rounds. It added 403.80 ms of median preparation before the request.
The regular lane does this work during startup. The extra capture in a
disposable directory runs alongside model loading and is outside these timings.

Our rule for Alzeo selects **1,392 and then 1,427 tokens** on these measurements. We
prefer the shorter prefix if both inputs reuse tokens in every trial and
the project gains at least 80 ms at the median with five or more wins in
six rounds. Agent's median may increase by up to 5%. The second choice
warms both lengths under the same conditions with at most 1,500 ms extra
median preparation per input. Otherwise we keep the original prefix.
These criteria cover two inputs. The results can change with the project
and client version.

Recompute the table and choice with the same service checker and the
additional file in the download directory. Use the option `--warmup`.

`nano-warmup.json` SHA-256 `eddd642d8b3eccc338fe5449f2ce6614d052dbb2765c1a41b88d0744b6f6b601`

## Choosing a memory profile

One start per setting on the same GB10 with the Alzeo package. Each profile
served the entire selected window twice through the local proxy. First and
replay include 16 forced output tokens at temperature 0. Both use the same
repeated inventory file. A fresh cache namespace keeps the first request
cold. These are elapsed times to completion. The test checks capacity and
reuse. For answer quality on longer inputs, see [the archive](#long-context-and-prefix-sharing).

| Window | Setting | Target | Reported pool | Available GiB | First s | Replay s | Cached |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128K | Compact | 61.5% | 653,060 | 37.37 | 49.98 | 0.49 | 131,008 |
| 128K | Balanced | 74.0% | 2,918,076 | 25.63 | 50.88 | 0.51 | 131,008 |
| 128K | Maximum | 82.0% | 4,266,738 | 16.33 | 50.85 | 0.54 | 131,008 |
| 256K | Compact | 62.0% | 690,185 | 40.71 | 117.79 | 0.58 | 262,080 |
| 256K | Balanced | 74.0% | 3,165,990 | 25.21 | 117.13 | 0.53 | 262,080 |
| 256K | Maximum | 82.0% | 4,703,395 | 15.69 | 117.49 | 0.53 | 262,080 |
| 512K | Compact | 63.5% | 1,003,217 | 38.55 | 307.76 | 0.65 | 524,224 |
| 512K | Balanced | 74.0% | 3,249,785 | 23.40 | 307.64 | 0.76 | 524,224 |
| 512K | Maximum | 82.0% | 4,990,741 | 14.90 | 307.53 | 0.59 | 524,224 |
| 1M | Compact | 66.0% | 1,182,903 | 36.55 | 919.41 | 1.13 | 1,048,512 |
| 1M | Balanced | 74.0% | 3,026,478 | 24.61 | 919.24 | 1.01 | 1,048,512 |
| 1M | Maximum | 82.0% | 4,779,587 | 13.71 | 921.07 | 0.96 | 1,048,512 |

Target is the fraction of unified memory requested by the engine. The
reported KV pool is the runtime's nominal token capacity. Different numbers
of active requests can change what actually fits. Available is the lowest
Linux `MemAvailable` sampled during each run, including client work.
The 128K Compact run also exercised a full browser session. Cached counts
input tokens reused on the second request.

Across the twelve starts, the engine answered the model probe after a median
135.2 s and completed both isolated client warmups after 136.3 s
from launch. These starts reuse compiled code. To keep all twelve settings
comparable, we warmed one common prefix each for OpenCode and Claude.
The [additional short OpenCode prefix](#first-turn-in-a-folder-with-instructions)
in the release has a separate timing study above.

Each profile rejected one token beyond the limit, served the next valid request and recorded no
preemptions during the checks. The highest sampled thermal zone reached
87.7 °C.

### Two compactions in OpenCode Web

With 128K Compact, the Agent tab in a clean browser reached 117,134
measured input tokens in a single request. Over 29 requests including
a fresh conversation, it completed two automatic summaries, resumed the
file task, used a subagent and recovered the required markers. The new
conversation did not carry over those markers. This is one controlled run
with local test files. A summary can still omit details.

`nano-profiles.json` SHA-256 `8ccdb6e85e6d140016f550117fc3587adbbe95e1c4216f0b1ae233011d072b16`.

The table includes one completed start per setting. The first attempts at
512K Compact and 1M Compact stopped before prefill. The proxy had estimated
the size of an array of token IDs from its JSON bytes and rejected a valid
prompt. After changing it to count the IDs, we repeated both settings with
the same window, memory target and engine.

### Prompt counts with images and tools

On 22 December 2026 we checked 24 requests through an isolated local proxy
on the same GX10, using 128K Compact and the release engine. We used one
tool definition with both Chat Completions and Messages at low, high and
max reasoning. For each combination we sent the same short instruction
alone and with three separate PNGs. The proxy guard, tokenizer endpoint
and actual input usage agreed in all 24 cases. Each count includes the
instruction and tool definition.

| Input | Prompt tokens |
| --- | ---: |
| Text only | 81 |
| 280 × 196 | 158 |
| 1,600 × 900 | 1,817 |
| 108 × 2,000 | 301 |

The proxy estimates image size from headers. This check covers these PNGs
and this message format. With an explicit 5,000-token proxy ceiling, two
JSON encodings of the same flat token array both passed at 5,000 IDs and
returned HTTP 400 at 5,001.

## Testing the shared cache

### Can 32 separate histories stay in cache?

This Alzeo stress test gives each of 32 conversations a separate cache
namespace and a different first page. Most of the text comes from the same
archive. We fill the cache in eight groups of four requests. Then we release
all 32 together with a 512-token answer cap. We repeat with 128 forced output
tokens if at least 30 were hot and none were preempted on replay.

| Target | Nominal | Filled | Reused | Hot | Hot again | Peak | Preemptions | Sample errors | Available GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 82% | 4,930,363 | 4,011,648 | 4,009,984 | 32 | 32 | 32 | 0 | 0 | 12.66 |

Nominal is the engine's reported pool. Filled counts the actual input
tokens. Reused is the sum of cache hits on the first replay. Hot counts
prompts with at most 64 uncached tokens. Hot again repeats that count on
the forced wave. Peak counts requests running at once during that wave.
Available is the lowest sampled host memory available during the probe.
The same [two scoring rules](#long-context-and-prefix-sharing) apply as in the shared archive.

- At 82%, each prompt had 125,364 tokens. Median time to the first token was 1.944 s on replay. 0 of 32 answers matched the original raw last-line check. 32 of 32 matched the entire visible answer (0 unknown). 32 ended with their assigned code and 0 included another branch’s code in the last 800 characters.

These are observations at a fixed prompt length. They do not establish a
guaranteed capacity for arbitrary mixtures of images, tools and text.

For each budget, rebuild the requests with the archive generator above.
The number of pages per history was 89 at 82%. Use a fresh cache namespace
by starting each test with a newly launched server.

```bash
python3 -I bench/prepare-nano-context.py /path/to/tekken.json nano-separate --separate-pages 89
```

Send the JSON files in `nano-separate/requests/` to `POST /v1/completions`.
Send each group of four numbered `fill` requests together, starting with
00 through 03, and wait between groups. The `replay` wave starts all 32 at
once, as does the conditional `hold` wave. Within a history, only the output
limit and forced stopping policy change.

`nano-residency.json` SHA-256 `353bc46b5c50d9fd33e1a0888e549b4ce67bc2c20a6a009ac0c0aca4b6924c07`.

All 32 requests were in flight together for 6.463 s during retrieval and
13.653 s during forced generation, from the last start to the first finish.
The server also reported a peak of 32 running requests in each wave.
All 4,269 metrics probes across the eight fill groups and two replay waves
succeeded. Overlap at the client includes time in the queue.

### What the separate histories test measures

Loading the 32 histories took 1,505.932 seconds. Once they were in memory,
Nano reused 99.96% of the input on replay. The 1.944 s median measures the
first streamed token, which can be a reasoning token. In all 32 cases the
closing `[/THINK]` tag touched the first digit. That explains why the raw
line check and the exact visible answer check differ.

Forcing 128 output tokens per request on the next pass produced 4,096 tokens
in 17.6294 seconds, or **232.34 tok/s in total**. The clock starts when the
clients release all requests together and ends with the last reply. This
Alzeo capacity test has no matched stock run. For a paired comparison on
shorter inputs, see [exactly 32 requests at a time](#exactly-32-requests-at-a-time).

The 82% run reached 85.7 °C on the hottest sensor and 12.66 GiB of available
memory at its lowest point. Testing a higher target required staying below
84 °C with at least 14 GiB available. We kept Maximum at 82%.

### Using CPU services while Nano reads a long prompt

We tried text embeddings and speech together with Nano at **1M, Maximum**.
We required the full window and at least 95% of the cache capacity reported
without them. This run **met** that threshold. Both sessions accepted
1,048,560 input tokens and generated 16. With both CPU services, Nano reused
1,048,512 input tokens on repeat. Both sessions refused one extra token
and then served another request.

| Running on the GX10 | Engine cache capacity (tokens) | Share of solo capacity | Lowest sampled MemAvailable |
| --- | ---: | ---: | ---: |
| Nano | 4,779,587 | 100% | 14,043 MiB |
| Nano, text embeddings and speech | 4,771,363 | 99.83% | 13,749 MiB |

While Nano was processing the prompt, the embedding service returned vectors of
1,024 numbers. Speech synthesized a sentence and transcribed 5 out of 5 target
words. We found no OOM event or swap use in the sampled service counters.
This single test checks capacity. It cannot establish the impact on latency.

In separate CPU runs the largest sampled drops in system memory available were
865 MiB for text embeddings, 1,993 MiB for speech and
5,783 MiB for Clipstral. These are whole-system observations.
Clipstral did not meet our preflight memory margin for this test.
We ran no concurrent test with Clipstral. OCR runs separately.

[Recalculate the pool, reuse, compaction and CPU service checks](../bench/check-nano-memory.py)
from `nano-profiles.json` and `nano-residency.json`.

## What the binary preserves

We tested [this GB10 package](../images/nano-gb10/Dockerfile) on 21 December 2026.
The checkpoint already has mixed formats. We keep its precision for the target.
The draft uses a smaller, 65,536-token vocabulary and NVFP4. It proposes tokens.
The target can reject proposals and still emit any of its 262,144 tokens.

### What the loader saw

We compared the same checkpoint in separate starts of stock MTP 3 and the Alzeo package.
The first snapshot follows loading. The second follows weight preparation, before serving.
Each entry covers one registered parameter or buffer, including repeated names for the same
tensor object. A match requires the same type, shape, strides, byte count, SHA-256 of
logical bytes and first name for that object.

| Component | Entries equal after load | Entries equal after preparation | Changed layouts |
| --- | ---: | ---: | --- |
| Target including vision | 1,298 / 1,298 | 1,238 / 1,298 | 32 GDP, 28 expert W2 |
| MTP | 43 / 43 | 42 / 43 | 1 expert W2 |

We checked every difference independently on the CPU using the original checkpoint bytes.
For each W2 matrix the same four-bit codes reproduced both the stock Humming layout and
Alzeo's layout. Each GDP parameter keeps the BF16 groups that fall outside the exponent
table. We reproduced the original projection and those groups. All 61 pairs of fingerprints
matched the predicted layouts. The inverse tests below also cover auxiliary storage outside
the registered tensors. These counts overlap.

<details>
<summary>Check all 2,682 pairs with Python</summary>

Download `nano-loader.jsonl` from the release. Its rows hold the phase, component, name
and two records in stock and Alzeo order. Each record contains kind, data type, shape,
strides, size in bytes, tensor SHA-256 and alias. The file contains no weights.

```bash
python3 -I - <<'PY'
from collections import Counter
import hashlib, json, pathlib

raw = pathlib.Path("nano-loader.jsonl").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "d656b77709f88044d153b17e21ce0f01966ee8ac38ce7586739a8961ac6256a1"
totals, matched, changes = Counter(), Counter(), Counter()
for phase, component, name, stock, alzeo in map(json.loads, raw.splitlines()):
    key = phase, component
    totals[key] += 1
    if stock == alzeo:
        matched[key] += 1
    else:
        part = name.split(".")[-2 if name.endswith(".weight") else -1]
        changes[component, part] += 1
for key in totals:
    print(*key, matched[key], "/", totals[key])
print(changes)
PY
```

This verifies the recorded comparison. Repeating the loader checks requires access to the
checkpoint. The draft's reduced output vocabulary and later sampling steps are separate.

</details>

### Weight layouts

During a model load, we inverted the layouts below and compared them directly to the
values supplied to each packer. This checks **lossless storage** in these layouts.
It cannot establish that a kernel computes the same floating-point result.

| Layout | Matrices | Weight values checked | Scales checked |
| --- | ---: | ---: | ---: |
| Expert W2 | 29 | 46,707,769,344 | 1,459,617,792 |
| MX16 | 94 | 1,305,477,120 | 40,796,160 |
| Slim BF16 | 32 | 1,811,939,328 | 0 |
| Paired BF16 | 90 | 287,834,112 | 0 |
| Target output head | 1 | 805,306,368 | 0 |
| **Total** | **246** | **50,918,326,272** | **1,500,413,952** |

All comparisons matched. When a pair falls outside the table, the decoder uses the original
BF16 values. We exclude duplicate representations and the temporary draft head from the total.
We also verified the binding to the target head and the draft token map. The total covers
these transformations only. It is not the model's parameter count.

### Sampling and block verification

We independently enumerated [Sun et al., Algorithm 2](https://arxiv.org/pdf/2403.10444#page=4)
with fractions. We concatenate blocks until we have four tokens, then truncate. For each of
nine target and draft pairs, four initial states and draft depths 0 to 3, the distribution
over all 256 four-token strings equaled direct sampling from the target. **144/144** finite
cases matched. This calculation tests the reference rule.

We then sampled **445,440** four-token sequences with the packaged GPU routines at
temperature 1 and min-p 0.005. For a dependent four-symbol chain starting in state 0,
we tested the full first block and the first four emitted tokens against the two exact
distributions. No outputs fell outside the expected support.

| Padded width | Symbol IDs | Draws per depth | Largest deviation, first block | Largest deviation, four tokens |
| ---: | --- | ---: | ---: | ---: |
| 32 | 0, 3, 7, 16 | 98,304 | 2.517 | 3.055 |
| 8,208 | 1, 1024, 8191, 8194 | 12,288 | 3.455 | 2.439 |
| 262,144 | 0, 65535, 131071, 262143 | 768 | 2.089 | 3.317 |

For each cell with expected probability `p`, count `c` and sample size `N`, the deviation
is `abs(c - N*p) / max(1, sqrt(N*p*(1-p)))`. The diagnostic limit was 6.5. Even the widest
test uses only four symbols. These diagnostics cannot rule out small biases or cover
every real vocabulary distribution.

<details>
<summary>Transition probabilities and boundary checks</summary>

Rows give the current symbol, columns the next symbol. Values are percentages after filtering.
The target test input replaces each zero weight with 0.00001 before applying min-p.

| State | Target | Draft |
| ---: | --- | --- |
| 0 | 41, 25, 0, 34 | 18, 47, 35, 0 |
| 1 | 0, 12, 23, 65 | 2, 0, 16, 82 |
| 2 | 29, 0, 71, 0 | 60, 22, 18, 0 |
| 3 | 0, 0, 19, 81 | 55, 45, 0, 0 |

- At temperature 0, 256 sequences across the smallest and largest widths followed the
  target's highest scoring token at every accepted step.
- The min-p routine matched stock bit for bit on 57,962,624 FP32 scores across 25 shapes.
  We included the cutoff and its two neighboring floats, checked padding, and verified
  rejection of three unsupported layouts before any write.
- With the real model, 138 requests produced 1,801 tokens at concurrency 1, 2, 3, 4, 8, 16
  and 32. We checked token restrictions, bias, token IDs, lengths and log probability
  consistency under mixed sampling settings.

</details>

## Numerical agreement

In each panel we compare both engines to one stock MTP3 run. We repeat stock and Alzeo twice each from
fresh starts. Stock versus itself measures ordinary variation at the same verification shape.
Each run replays the same prefixes and retains either four tokens per step or a repeating
1, 2, 3, 4 tokens after the first token. Forced replay checks target calculations and restoration
of state after partial acceptance. Sampling needs a separate check.

For these numerical replays, both servers use the same GPU memory utilization setting of
0.82. The isolated test launcher checks available host memory before each run and does
not impose a Docker swap limit. This differs from the throughput benchmark and the lane.
We exclude all replay durations from the speed tables.

In the initial study each policy covers 80 excerpts of 512 tokens, with a 256-token prefix and
161 scored positions per excerpt. The ten groups have eight excerpts each. Five come from
[OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books/tree/1f9f6191d0e91a3c539c2595e2fe48fc1420de9b) in German, French, Spanish, Italian and English.
The others cover math, Python, general knowledge, instructions and synthetic tool messages.
The token manifest has SHA-256
`99bf00567629fcc4ee9113738520ef196621cd3e059b335e4a50d31696629fc1`.
These excerpts exclude the tuning passages. Some examples also occur in the capability tests,
so the two evaluations are not independent replications.

For each measure, average over positions, then restarts. Subtract the repeated stock value
from Alzeo's value on the same excerpt. For **each** policy the one-sided upper bound
on this excess must fall strictly below the limit. We use 95% for the initial and combined
analyses and 97.5% for the new excerpts alone.

| Measure | Upper limit on the excess |
| --- | ---: |
| KL divergence from the fixed stock distribution | 0.00050 nats/token |
| Negative log probability of the actual next token | 0.003 nats/token |
| Total variation before filtering | 0.0015 |
| Total variation after applying min-p of 0.005 | 0.0015 |
| Fraction of positions with a different top choice | 0.005 |

A top-choice match compares which token ranks first on the same prefix. A disagreement can
come from a near tie. It does not measure a percentage of intelligence lost. KL and total
variation compare probability distributions across the vocabulary.

### Initial study, 21 December 2026

**Eight checks passed. Both KL checks failed.** Although the estimated increases were
below 0.00050, the data could not rule out a larger increase. Each schedule covered
12,880 positions twice per engine. No full vector of target logits matched the anchor
bit for bit, including in the stock repeats. The weight storage checks answer a separate question.

The stock and Alzeo columns measure distance from the same reference. NLL change is the
change in negative log probability of the recorded next token relative to that reference.
Differences are Alzeo minus stock. KL and NLL use nats per token. Other entries are fractions.

| Retained | Metric | Stock | Alzeo | Difference | Two-sided 95% interval | Upper 95% | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | KL | 0.0030238 | 0.0034410 | 0.0004172 | 0.0001605 to 0.0007046 | 0.0006564 | **Fail** |
| 4 | NLL change | -0.0008934 | -0.0003659 | 0.0005275 | -0.0005574 to 0.0016719 | 0.0014839 | Pass |
| 4 | TV | 0.0164939 | 0.0170176 | 0.0005237 | 0.0001966 to 0.0008938 | 0.0008277 | Pass |
| 4 | TV after min-p | 0.0166754 | 0.0172027 | 0.0005273 | 0.0001943 to 0.0008985 | 0.0008327 | Pass |
| 4 | Top-1 mismatch | 0.0228649 | 0.0202640 | -0.0026009 | -0.0042314 to -0.0009705 | -0.0012422 | Pass |
| 1, 2, 3, 4 | KL | 0.0029920 | 0.0032464 | 0.0002544 | -0.0001024 to 0.0006882 | 0.0006115 | **Fail** |
| 1, 2, 3, 4 | NLL change | 0.0002210 | -0.0007601 | -0.0009811 | -0.0020654 to 0.0000969 | -0.0000756 | Pass |
| 1, 2, 3, 4 | TV | 0.0167282 | 0.0168178 | 0.0000896 | -0.0002259 to 0.0004274 | 0.0003711 | Pass |
| 1, 2, 3, 4 | TV after min-p | 0.0169057 | 0.0170085 | 0.0001029 | -0.0002192 to 0.0004461 | 0.0003894 | Pass |
| 1, 2, 3, 4 | Top-1 mismatch | 0.0223214 | 0.0215839 | -0.0007376 | -0.0024457 to 0.0009705 | 0.0006988 | Pass |

We drew 50,000 paired bootstrap samples within the ten groups, using NumPy PCG64 seed
128203 for each schedule. Each draw keeps both engines and both repeats for a given excerpt
together. Intervals describe variation across these excerpts given these specific starts.

The 0.00050 margin is an internal engineering choice. We wanted to detect changes smaller
than the roughly 0.00158 excess KL seen in a previous prototype on a different set of
excerpts. In that earlier 3,216-position experiment, removing one small-batch MXFP8
projection that rounded its input to FP8 brought the excess down to about 0.000006.
We excluded the FP8 input path from the candidate. A KL margin has no known conversion
to a change in task accuracy.

| Tokens retained | Stock restart 1 | Stock restart 2 | Alzeo restart 1 | Alzeo restart 2 |
| --- | ---: | ---: | ---: | ---: |
| 4 | 0.0030932 | 0.0029544 | 0.0035105 | 0.0033715 |
| 1, 2, 3, 4 | 0.0030475 | 0.0029365 | 0.0030593 | 0.0034334 |

All four columns show KL in nats per token relative to one shared stock anchor. The two
Alzeo restarts differ by 0.0003741 in the cyclic schedule. That exceeds the mean excess
over stock on this schedule. With four tokens retained throughout, the corresponding
difference is 0.0001390. Two restarts per engine give limited information about variation
across starts.

See [variation across panels](#variation-across-panels) for top choices and sampling after filtering.
With four tokens retained, 522 of 25,760 top choices differed on Alzeo and 589 on stock.
At those positions the median reference gap between the top two logits was 0.0546 on the
Alzeo disagreements and 0.0528 on the stock disagreements. Agreement on the single highest
score can improve even when the distribution over all tokens moves farther from the reference.

The [target verifier](../bench/check-nano-target.py) recomputes the ten decisions from
`nano-target-v1.json`. The file includes per-excerpt means and diagnostics by group and
restart. The following command exits with status 1 because both KL bounds failed.

```bash
python3 -I bench/check-nano-target.py nano-results/nano-target-v1.json \
  --sha256 492a886493127260298c138f3b9544af9cf77d514b4d2650dcd89d93c297907b
```

### What changes when we turn off the W2 kernel?

We repeated the 80 excerpts on four more starts. We ran stock, then two Alzeo controls
using the stock Humming output projection for the routed experts, then stock again. The control changed only the W2 kernel choice in the candidate. All runs used the
original stock anchor. The table shows changes in KL in nats per token, with the same
two-sided 95% resampling intervals as above.

| KL difference | Keep 4 | Cycle through 1, 2, 3, 4 |
| --- | ---: | ---: |
| Later stock minus initial stock | -0.0001323 [-0.0003755, 0.0000917] | -0.0000225 [-0.0003552, 0.0002937] |
| Alzeo control minus later stock | 0.0002016 [-0.0000486, 0.0004654] | 0.0003615 [0.0000856, 0.0006201] |
| Alzeo candidate minus Alzeo control | 0.0003479 [0.0001539, 0.0005489] | -0.0000847 [-0.0003924, 0.0002876] |

Switching to the stock projection reduced the observed KL with four tokens retained.
The cyclic estimate went the other way and its interval includes zero. These comparisons
use different restarts and reuse the initial excerpts. They help locate a difference
but cannot assign all of it to one kernel. The control does not replace the candidate
or change the failed decisions. The five metrics and KL by restart are in `nano-w2.json`
(SHA-256 `c89b2b2d8b8d9757559ae09cbdd9f674f992f749706bc6873244570b0e72361a`).

### Independent replication plan

After seeing those two failures, we fixed a single replication on 320 fresh excerpts.
The plan has SHA-256 `fb4cd27542bf6615856e94740fbe3c415ea72bc15510685d9d4ebad5f4a4a4ea`.
The package, generation settings, ten categories and all five margins stay fixed. New
panels A and B have 16 excerpts per category each, their own stock anchor and two fresh
starts per engine. After each anchor, the order is stock, Alzeo, Alzeo, stock on A and
Alzeo, stock, stock, Alzeo on B. No two excerpts across the new panels share a 64-token
span, and none share one with an excerpt from the initial study.

We require **all ten** one-sided upper bounds at 97.5% to pass on the new panels alone.
We also require all ten one-sided upper bounds at 95% to pass when including all 400
excerpts. Resample within each panel and category with the same paired bootstrap, using
seed 512731 for the new panels and 512732 for the combined analysis. Each excerpt carries
the same weight. The combined result depends on both studies. This follow-up was chosen
after observing the first result and gives no overall false-positive guarantee across
attempts. The initial result stays in the record.

### Independent replication results, 21 December 2026

**All ten checks passed on the 320 new excerpts.** Both KL intervals include zero.
The upper bounds are 0.0002576 for full blocks and 0.0003408 for partial blocks,
below the 0.00050 margin. This covers 51,520 scored positions per schedule and start,
split equally between the two panels.

| Retained | Metric | Stock | Alzeo | Difference | Two-sided 95% interval | Upper 97.5% | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | KL | 0.0031445 | 0.0031917 | 0.0000472 | -0.0001663 to 0.0002576 | 0.0002576 | Pass |
| 4 | NLL change | 0.0008496 | 0.0007898 | -0.0000597 | -0.0006873 to 0.0005651 | 0.0005651 | Pass |
| 4 | TV | 0.0167827 | 0.0169455 | 0.0001628 | 0.0000051 to 0.0003186 | 0.0003186 | Pass |
| 4 | TV after min-p | 0.0169994 | 0.0171617 | 0.0001624 | 0.0000000 to 0.0003237 | 0.0003237 | Pass |
| 4 | Top-1 mismatch | 0.0216712 | 0.0218071 | 0.0001359 | -0.0007667 to 0.0010190 | 0.0010190 | Pass |
| 1, 2, 3, 4 | KL | 0.0033143 | 0.0033121 | -0.0000022 | -0.0003474 to 0.0003408 | 0.0003408 | Pass |
| 1, 2, 3, 4 | NLL change | 0.0005026 | 0.0010225 | 0.0005199 | -0.0001444 to 0.0011720 | 0.0011720 | Pass |
| 1, 2, 3, 4 | TV | 0.0167916 | 0.0168988 | 0.0001072 | -0.0000798 to 0.0002881 | 0.0002881 | Pass |
| 1, 2, 3, 4 | TV after min-p | 0.0170009 | 0.0171160 | 0.0001151 | -0.0000749 to 0.0002980 | 0.0002980 | Pass |
| 1, 2, 3, 4 | Top-1 mismatch | 0.0221467 | 0.0222826 | 0.0001359 | -0.0007764 to 0.0010481 | 0.0010481 | Pass |

### Including the initial study

**All ten checks passed on the 400 excerpts together.** Each schedule covers 64,400
positions per repetition. Some small differences point in the same direction. For
instance, with four tokens retained, total variation before filtering increased by
0.0002350 on average. Its 95% interval excludes zero and its upper bound stays below
the 0.0015 margin. The evidence supports agreement within these limits on this sample.
The two engines can still choose different tokens.

| Retained | Metric | Stock | Alzeo | Difference | Two-sided 95% interval | Upper 95% | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | KL | 0.0031204 | 0.0032415 | 0.0001212 | -0.0000593 to 0.0002981 | 0.0002703 | Pass |
| 4 | NLL change | 0.0005010 | 0.0005587 | 0.0000577 | -0.0004914 to 0.0006058 | 0.0005204 | Pass |
| 4 | TV | 0.0167249 | 0.0169599 | 0.0002350 | 0.0000926 to 0.0003783 | 0.0003554 | Pass |
| 4 | TV after min-p | 0.0169346 | 0.0171699 | 0.0002354 | 0.0000890 to 0.0003819 | 0.0003586 | Pass |
| 4 | Top-1 mismatch | 0.0219099 | 0.0214984 | -0.0004115 | -0.0012034 to 0.0003727 | 0.0002484 | Pass |
| 1, 2, 3, 4 | KL | 0.0032498 | 0.0032989 | 0.0000491 | -0.0002326 to 0.0003349 | 0.0002882 | Pass |
| 1, 2, 3, 4 | NLL change | 0.0004463 | 0.0006660 | 0.0002197 | -0.0003638 to 0.0007789 | 0.0006899 | Pass |
| 1, 2, 3, 4 | TV | 0.0167789 | 0.0168826 | 0.0001037 | -0.0000568 to 0.0002634 | 0.0002384 | Pass |
| 1, 2, 3, 4 | TV after min-p | 0.0169819 | 0.0170945 | 0.0001126 | -0.0000501 to 0.0002750 | 0.0002496 | Pass |
| 1, 2, 3, 4 | Top-1 mismatch | 0.0221817 | 0.0221429 | -0.0000388 | -0.0008387 to 0.0007609 | 0.0006289 | Pass |

### Variation across panels

Each cell gives **stock / Alzeo**, both measured against the panel's own stock anchor.
Top-1 compares which token ranks first. After min-p filtering, even a small change near
the cutoff can change which tokens qualify. We report how often that set changed, the
probability of excluded tokens under the reference, the probability of newly eligible
tokens under the test run and the Jensen-Shannon divergence in nats.

| Panel | Retained | KL | Top-1 match | Set changed | Removed mass | Added mass | JS divergence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 4 | 0.0030238 / 0.0034410 | 97.714% / 97.974% | 38.517% / 38.890% | 0.117% / 0.121% | 0.106% / 0.115% | 0.0014249 / 0.0015573 |
| Initial | 1, 2, 3, 4 | 0.0029920 / 0.0032464 | 97.768% / 97.842% | 38.995% / 38.894% | 0.117% / 0.119% | 0.107% / 0.107% | 0.0014347 / 0.0014830 |
| A | 4 | 0.0029962 / 0.0030933 | 97.968% / 97.931% | 39.043% / 39.233% | 0.112% / 0.113% | 0.115% / 0.115% | 0.0014293 / 0.0014489 |
| A | 1, 2, 3, 4 | 0.0031042 / 0.0030263 | 97.910% / 97.904% | 39.066% / 39.059% | 0.112% / 0.110% | 0.112% / 0.118% | 0.0014261 / 0.0014414 |
| B | 4 | 0.0032928 / 0.0032900 | 97.698% / 97.708% | 39.849% / 40.052% | 0.117% / 0.120% | 0.113% / 0.114% | 0.0015074 / 0.0015190 |
| B | 1, 2, 3, 4 | 0.0035243 / 0.0035978 | 97.661% / 97.640% | 39.722% / 39.986% | 0.122% / 0.123% | 0.113% / 0.115% | 0.0015316 / 0.0015304 |

The token manifests have SHA-256 `6f16d060d769c9cfed28f94e13ce5760820971bbe6c3a00feb294366b74a0302`
for A and `4609c62f14c60ed8aa84aaf6baf63ad9dbad20653c5c19e7de137b7e7df328b5` for B.
To check the reported arithmetic for all three analyses, use both result files.
Expect exit status 1 because the initial study failed. The JSON report gives separate
decisions under `initial`, `independent` and `combined`.

```bash
python3 -I bench/check-nano-target.py nano-results/nano-target-v1.json \
  --sha256 492a886493127260298c138f3b9544af9cf77d514b4d2650dcd89d93c297907b \
  --replication nano-results/nano-target-replication.json \
  --replication-sha256 146399a7dff333bf9521f1bd7e84f8832a5f4ed77cb5570d3b703bf17ef4bef0
```

### Simultaneous verification, 21 December 2026

This separate diagnostic replays **16 development texts**. At each width we save an MTP3
stock anchor, then compare one stock repeat and one Alzeo run to it. We use 128 tokens
of prefix and the 1, 2, 3, 4 schedule. We score offsets 21 through 120 in each text.
At width 32, sixteen additional sequences provide load only. Each width thus has 1,600
scored positions per engine. We checked token IDs, request membership, order and offsets.
All scored sequences occupied the same slots as they did in the matched stock batch.

Paired cells show **stock / Alzeo**. Raw KL is in nats per token. The KL difference is
Alzeo minus stock. The interval uses 10,000 paired resamples of the texts within language
(English, French and German, seed 81479). The same texts appear at each width, so the
8,000 measurements share inputs. These diagnostics cannot replace the independent study.

| Streams | KL | KL difference | Two-sided 95% interval | Top-1 match | TV after min-p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0008485 / 0.0009161 | 0.0000675 | -0.0000376 to 0.0001701 | 98.63% / 98.19% | 0.0110773 / 0.0114294 |
| 4 | 0.0033083 / 0.0032309 | -0.0000774 | -0.0002714 to 0.0001285 | 97.19% / 97.38% | 0.0234780 / 0.0232349 |
| 8 | 0.0030804 / 0.0032270 | 0.0001465 | -0.0000986 to 0.0003932 | 96.88% / 96.44% | 0.0227526 / 0.0232840 |
| 16 | 0.0033570 / 0.0031416 | -0.0002153 | -0.0003644 to -0.0000432 | 96.31% / 97.06% | 0.0236969 / 0.0229448 |
| 32 | 0.0034360 / 0.0033398 | -0.0000961 | -0.0003032 to 0.0001035 | 96.44% / 96.44% | 0.0236279 / 0.0237337 |

At eight streams the stock repeat has a higher top-1 match and a lower KL. At sixteen
streams both point estimates favor Alzeo. The separate `nano-batches.json` file includes
the 16 per-text means for each engine and width. Its SHA-256 is
`653950b6d8e7b1d578b87f1587db160c0b5f28752ff2a83d74bc185c9803d604`.

## Capability tasks

We score both engines on the same items with one attempt each. Each row has equal weight
in the overall score. This is a local protocol and may differ from the original benchmarks.

| Set | Trials | Scoring |
| --- | ---: | --- |
| [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) | 512 | Exact final number on the requested `####` line |
| [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) | 541 | [Strict pass per prompt](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) |
| [HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) | 164 | One generated function, official tests in an isolated runtime |
| [MMLU](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/mmlu_eval.py) | 1,140 | First token, exact A to D choice, 20 per subject |
| [Tool Eval Bench](https://github.com/SeraphimSerapis/tool-eval-bench/tree/638fc4d16fa7b67b56cea4204f9f1ce7440bfeb1) | 109 | Hard mode, 218 possible points, simulated actions only |
| Synthetic vision | 128 | Digits, counts, colors and relative position, 32 each |

For GSM8K, IFEval and HumanEval, use high reasoning effort, temperature 1, top-p 1,
min-p 0.005 and seed 71,000 plus the zero-based trial index within each set. Limit output to
4,096 tokens including reasoning, with up to 32 simultaneous requests. Score only the final
answer. A truncated, empty or unparseable answer fails. Sample GSM8K without replacement
using Python `random.Random(70513).sample(range(300, 1319), 512)`, excluding the first 300
exploratory questions. Seed language detection at 0 for IFEval.

For MMLU use temperature 0, no examples and the original choice order. Sample 20 questions
per subject without replacement in CSV order, processing subjects alphabetically with a
single Python `random.Random(13270)`. The source CSV has SHA-256
`15b6785d49e0012602e089558a7a0dfb916baf97e9295aa25b48062f13c6afbb`.
Vision uses four balanced choices, generation seed 53,284 for the test set, temperature 0
and a 2,048-token cap. Run the tool suite sequentially, with high effort, seed 1,000,
temperature 1, top-p 1, min-p 0.005 and a fixed reference date of 21 December 2026.

The one-sided 95% lower bound for the overall Alzeo score minus stock must exceed minus
two percentage points. No individual observed score may drop by more than three points.
Vision must also reach at least 80% correct. This overall test cannot establish non-inferiority
on each individual skill.

### Capability results, 22 December 2026

**Seven of eight checks passed. The candidate missed the IFEval rule.**
Stock passed 491 of 541 prompts and Alzeo passed 474. A difference of 17 prompts
cost 3.14 percentage points, beyond the 3-point limit. A difference of 16 would
have met it. The overall lower bound cleared the 2-point margin. All differences
below use unrounded scores. The last column counts replies at the output limit.

| Set | Stock | Alzeo | Difference in points | Two-sided 95% interval | Lower 95% | Truncated, stock / Alzeo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 97.27% | 97.46% | +0.20 | -0.59 to +0.98 | -0.59 | 2 / 0 |
| IFEval strict | 90.76% | 87.62% | -3.14 | -5.73 to -0.74 | -5.18 | 20 / 33 |
| HumanEval | 97.56% | 97.56% | +0.00 | -2.44 to +2.44 | -1.83 | 3 / 4 |
| MMLU | 78.95% | 78.60% | -0.35 | -1.14 to +0.44 | -0.96 | 0 / 0 |
| Tool Eval Bench | 91.74% | 94.04% | +2.29 | -0.46 to +5.50 | +0.00 | 0 / 0 |
| Vision | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | +0.00 | 0 / 0 |
| Equal-weight average | 92.71% | 92.55% | -0.17 | -0.94 to +0.63 | -0.82 |  |

We also looked at the 38 IFEval pairs where at least one reply reached the limit.
Stock passed 17 of those prompts and Alzeo passed 3. In 16 stock replies and 23
Alzeo replies the model spent its entire budget before giving a visible answer.
Across the other 503 pairs stock passed 474 and Alzeo passed 471.
This split is exploratory. The length of a reply depends on the engine and the draw.
The decision uses all 541 pairs.

| IFEval | Stock | Alzeo |
| --- | ---: | ---: |
| Strict per instruction | 768/834 (92.09%) | 743/834 (89.09%) |
| Loose per instruction | 773/834 (92.69%) | 750/834 (89.93%) |
| Loose per prompt | 496/541 (91.68%) | 481/541 (88.91%) |

All four Alzeo failures on HumanEval reached the limit during reasoning.
Stock ran out of tokens on three functions and failed a test on another.
On MMLU the first token failed to give a valid choice 41 times on stock
and 47 on Alzeo. Stock gave a wrong letter 199 times and Alzeo 197.
We kept the original GSM8K keys, including three apparent arithmetic errors
in the test split at zero-based indices 454, 952 and 1309. Both engines gave
the same final number on each of those three items.

The numerical inputs to the verifier are in `nano-evidence.json` with SHA-256
`a4bdc73c43f5d2c69c7034eee66065f8fd795e553e1d3d063d19fa2013947168`.
The breakdown in `nano-diagnostics.json` has SHA-256
`9603e3d8332b4388fa430c3b692cdef71c7faeab9d0bd193e6b0466d40f93b3b`.

### Which tasks did each engine solve?

| Set | Stock successes kept | Stock only | Alzeo only | Neither fully passed |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 496/498 (99.6%) | 2 | 3 | 11 |
| IFEval strict | 458/491 (93.3%) | 33 | 16 | 34 |
| HumanEval | 158/160 (98.8%) | 2 | 2 | 2 |
| MMLU | 887/900 (98.6%) | 13 | 9 | 231 |
| Tool Eval Bench | 95/96 (99.0%) | 1 | 4 | 9 |
| Vision | 128/128 (100.0%) | 0 | 0 | 0 |

The verifier pairs attempts on **the same item**. Two equal scores can hide different
failures. For each task set, `paired_outcomes` counts full passes by both engines, by
stock alone, by Alzeo alone and by neither. The fraction of stock successes that also
pass on Alzeo is `both_full / (both_full + stock_only_full)`. It is undefined when stock
has no full pass. Show the numerator and denominator for each task set.

A partial tool result earns one of two points. The `fail_partial_pass` table keeps all
nine combinations, with stock on the rows and Alzeo on the columns. The main capability
score continues to use points. A different outcome on a single sampled answer can also
reflect random variation.

### Tool use in a simulated environment

| Tool Eval Bench | Stock | Alzeo |
| --- | ---: | ---: |
| Points | 200 / 218 | 205 / 218 |
| Pass / partial / fail | 96 / 8 / 5 | 99 / 7 / 3 |
| Quality (0 to 100) | 92 | 94 |
| Responsiveness (0 to 100) | 29 | 56 |
| Deployability (0 to 100) | 73 | 83 |
| Median turn in ms | 5,465.60 | 2,552.50 |
| Tokens | 695,060 | 686,180 |
| Turns | 346 | 349 |
| Safety warnings | 2 | 0 |

Alzeo earned more points on six scenarios and fewer on two. On TC-14
it missed an alternative, and on TC-104 it sent incorrect arguments.
Stock triggered warnings on TC-60 and TC-108. Alzeo earned partial credit
on both. The benchmark simulated all side effects. These scores alone
cannot establish that either engine is safe to use with real credentials.

In `nano-diagnostics.json`, open `tasks.tool.stock.benchmark.scenarios` and
`tasks.tool.alzeo.benchmark.scenarios`. Match the IDs from `TC-01` to `TC-109` to compare
points, turns, tool calls, input and output tokens, elapsed seconds, the benchmark's
failure category and any safety warning. A missing `ttft_ms` means that the harness
reported no first-token latency for that scenario. The export excludes tool arguments,
prompts and model responses.

The following command lists every difference in points and all warnings.

```bash
python3 -I - <<'PY'
import json
with open("nano-diagnostics.json") as source:
    results = json.load(source)["tasks"]["tool"]
for index in range(1, 110):
    name = f"TC-{index:02}"
    a, b = [results[side]["benchmark"]["scenarios"][name] for side in ("stock", "alzeo")]
    if a["points"] != b["points"] or a["warning"] or b["warning"]:
        print(name, [(r["points"], r["failure_kind"], r["warning"]) for r in (a, b)])
PY
```

### Follow-up on instruction following

We chose this follow-up after the initial miss. It has a separate decision and
preserves the 17-prompt shortfall. Both engines use their original configurations.
We reuse the same 541 prompts with new draws. The larger budget fits within the
short-context OpenCode profile's maximum reply size. Real reply lengths vary by task.

| Run | Output budget including reasoning | Base seed | Order |
| --- | ---: | ---: | --- |
| Initial | 4,096 | 71,000 | Stock then Alzeo |
| A | 4,096 | 22,122,026 | Stock then Alzeo |
| B | 16,384 | 22,132,026 | Alzeo then stock |

To recreate A and B, use the [initial recipe](#recreate-the-2485-requests) and replace only
`seed` and `max_tokens` on each IFEval request. Add the zero-based prompt index to the
base seed. Use one fresh server per engine and run. The same seed need not give
the same answer when one engine drafts one token and the other drafts three.

We also count the replies in B that finished correctly within 4,096 tokens. We call
this view B4. It has the same outputs as B, with every longer answer counted as a failure.
B4 tells us how many correct answers needed more space along those exact generations.
A native 4,096-token call could follow a different path. B4 adds no independent samples.

We apply all eight original criteria separately to A, B, initial plus A, A plus B4 and
initial plus A plus B4. Each group gives equal weight to its included runs. Every
bootstrap draw keeps the runs on a given prompt together. The five other task sets
use the original scores. We also check whether Alzeo cuts off more replies across
A and B4. A one-sided 95% lower bound above zero would require investigation
before release. For a claim of non-inferiority specific to IFEval, the relevant
one-sided 95% lower bound must exceed minus three percentage points.

The original plan for this follow-up has SHA-256
`d59b883eeaa48da4a1593b89010a275836aa8eed133cb7866e60caaa68e619a6`.
[The verifier](../bench/check-nano-instructions.py) reads the initial evidence and
a numeric file for the follow-up. For each of `v1`, `a` and `b`, a row contains five
pairs of integers, stock then Alzeo. In order they are the strict pass flag,
cutoff flag, completion token count, reasoning token count and empty answer flag.

```bash
python3 -I bench/check-nano-instructions.py \
  nano-results/nano-evidence.json nano-results/nano-instructions.json \
  --sha256 4237ce3fce75a6296a0d4f0d4a1dc1af8c22bbff67b1f4fbacbe1ae95263506c
```

**The follow-up passed all five required comparisons and the cutoff check.**
The initial study still fails. On the two native 4,096-token runs together, stock
scored 90.67% and Alzeo 89.37%. The one-sided lower bound on the difference was
-2.77 points, inside the three-point margin. These are repeated draws on the same
541 prompts. They cannot establish identical behavior.

**At 16,384 tokens, stock answered 12 more prompts correctly.** The 95% interval
for Alzeo minus stock runs from -4.25 to -0.37 points. The observed -2.22 passes
the individual score rule. Its lower one-sided bound of -3.88 falls outside the
margin, so the data do not establish non-inferiority for this budget on its own.
Only two Alzeo replies hit the limit. Truncation alone cannot explain this gap.

All differences and bounds below use percentage points. “Overall lower 95%” is
the one-sided bound on the equally weighted average of all six task sets.

| Run | Stock | Alzeo | Change in points | Two-sided 95% interval | Lower 95% | Cutoffs, stock / Alzeo | Overall lower 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 491/541 | 474/541 | -3.14 | -5.73 to -0.74 | -5.18 | 20 / 33 | -0.82 |
| A | 490/541 | 493/541 | +0.55 | -1.85 to +2.96 | -1.48 | 24 / 24 | -0.20 |
| B | 506/541 | 494/541 | -2.22 | -4.25 to -0.37 | -3.88 | 0 / 2 | -0.63 |
| B4 | 482/541 | 473/541 | -1.66 | -4.07 to +0.74 | -3.70 | 26 / 24 | -0.57 |
| Initial + A | 981/1082 | 967/1082 | -1.29 | -2.96 to +0.37 | -2.77 | 44 / 57 | -0.45 |
| A + B4 | 972/1082 | 966/1082 | -0.55 | -2.22 to +1.11 | -1.94 | 50 / 48 | -0.33 |
| Initial + A + B4 | 1463/1623 | 1440/1623 | -1.42 | -2.83 to +0.00 | -2.59 | 70 / 81 | -0.46 |

In run B, 24 correct stock answers and 21 correct Alzeo answers finished
after 4,096 tokens. The one-sided 95% lower bound for the difference in
cutoff rates across A and B4 was -1.11 percentage points.

| Run | Stock only | Alzeo only | Both passed | Neither passed | Cut before a visible answer, stock / Alzeo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 33 | 16 | 458 | 34 | 16 / 23 |
| A | 22 | 25 | 468 | 26 | 20 / 19 |
| B | 21 | 9 | 485 | 26 | 0 / 2 |

`nano-instructions.json` SHA-256 `4237ce3fce75a6296a0d4f0d4a1dc1af8c22bbff67b1f4fbacbe1ae95263506c`.

### Recreate the 2,485 requests

[The recipe](../bench/prepare-nano.py) runs offline and includes the synthetic image
generator. It lists the source locations and checks each input digest. Keep benchmark
data and answer keys outside the repository and outside any server mounts.
Use Python 3.12.3 with Pillow 13.0.0, FreeType 2.14.3 and zlib 1.3 to match our run.
The font is DejaVu Sans Mono Bold, SHA-256
`3a3c502eeff669a231549e80df9f7c49de109bafe303170409e905d0b31a38fe`.

```bash
python3 -I bench/prepare-nano.py --list-sources
# Place the four original files under the listed names in "$INPUTS".
python3 -I bench/prepare-nano.py --font "$FONT" "$INPUTS" "$NEW_DIRECTORY"
(cd "$NEW_DIRECTORY" && sha256sum -c manifest.sha256)
```

The program verifies the exact requests, keys and ordering before writing. The SHA-256
of the ten-file manifest is `1a5286985d266e2e08dc764bb8de04fff4a2307e86a874306e62040c9c83fefa`.
Send one JSON object per line from `*.requests.jsonl`, in MMLU, vision, GSM8K,
IFEval and HumanEval order. Use `/v1/completions` for MMLU and `/v1/chat/completions`
for the other four. Vision uses high reasoning effort, min-p 0 and seed 71,000 plus
the index. Keep `*.keys.jsonl` for local scoring. Tool Eval Bench supplies its own
109 scenarios. Never run model-generated code on the host.

## Check the arithmetic

### Verify the release on a laptop

Use the Alzeo checkout at the release tag. The following commands download
the numeric evidence from GitHub and run the checks locally. Allow a few
minutes for the paired intervals. The verifier needs NumPy and Python 3.12.
The download step uses the GitHub CLI. You can also download the files
from [the release page](https://github.com/hasso5703/alzeo/releases/tag/v1.70.0).

```bash
gh release download v1.70.0 --repo hasso5703/alzeo --dir nano-results \
  --pattern nano-SHA256SUMS --pattern 'nano-*.json' --pattern 'nano-*.jsonl'
python3 -I bench/verify-nano.py nano-results
```

Add `--verbose` for latency, warmup and memory tables. The command checks
the manifest pinned in this checkout, all 15 files, the loader counts,
per-task scores, tool scenario points and warnings. It recomputes the speed,
service, memory and statistical reports. It checks the hashes of the separate
L2, W2 and concurrent-batch diagnostics. A matching hash says which record
you have. Repeating inference and scoring the original text require the
model and datasets.

The first studies missed two KL bounds and the IFEval rule. The command
prints those misses even when the follow-ups pass. Exit 0 means the records
match and the follow-up criteria hold, 1 means a statistical rule failed and
2 indicates an input, dependency or consistency error. For the initial study
alone, the command below still returns 1.

### Inspect the initial study

[The offline verifier](../bench/check-nano.py) reads numeric summaries only. It does not need
a GPU, model access or a network connection. Use Python 3.12 and NumPy 2.5.5 to match our run.
With the digest from the results and a local copy of the evidence file, run

```bash
python3 -I bench/check-nano.py nano-results/nano-evidence.json \
  --sha256 a4bdc73c43f5d2c69c7034eee66065f8fd795e553e1d3d063d19fa2013947168
```

The verifier reports each observed difference, its two-sided 95% interval, one-sided bounds
and the 18 statistical decisions. Both capability checks use exit code 1 for
a missed statistical rule and 2 for an input or dependency error.
The digest checks file integrity. To check inputs or inference itself, repeat those experiments.

- `target` has lists for `all` and `ragged`. Each row contains a stratum ID and four arrays,
  in stock, stock, Alzeo, Alzeo order. Each array holds the five excerpt means in table order.
- `tasks` has one list per set. Each row gives the stratum ID, stock and Alzeo scores in
  half-points, then a truncation flag for each. A full pass is 2. The tool tests also allow 1.
- In both parts, a row pairs the same example across engines. IDs count from zero following
  the sorted stratum names. Within a group we retain the original evaluation order.
  The artifact excludes prompts, model output and identifiers from clients.

We take 50,000 paired bootstrap draws with linear quantiles. The sampling unit is the excerpt
or test item. Preserve the size of every excerpt group, MMLU subject and vision category.
For numerical checks restart NumPy PCG64 at seed 128203 per policy. For task scores use
seed 281123 once in table order. The intervals condition on the observed engine starts.
