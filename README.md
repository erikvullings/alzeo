<a id="alzeo-one-command-turns-a-dgx-spark-into-a-private-ai-server"></a>

# Alzeo

One command turns a DGX Spark into a private AI server.

<p align="center"><a href="https://alzeo.ai">Website</a> · <a href="docs/README.md">Documentation</a> · <a href="https://github.com/hasso5703/alzeo/releases">Releases</a> · <a href="https://github.com/hasso5703/alzeo/discussions">Discussions</a></p>

<p align="center"><a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/pull%20requests-welcome-brightgreen?style=for-the-badge" alt="Pull requests welcome"></a></p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/tour-still.webp">
    <img src="docs/img/tour.webp" width="270" alt="The cockpit in ten seconds (a still for a reader who asks for less motion): a laptop and a phone driving the box, the live memory, a coding agent whose test passes, an image and a video made on the box, the rack of lanes">
  </picture>
</p>

<a id="see-it-in-49-seconds"></a>An older tour: [a 49-second video of the cockpit](https://github.com/user-attachments/assets/dce6294e-4fbd-4337-a0e6-360d552eaf29), filmed on 17 October 2026, when
the project had seven lanes and was named dgx-spark-qwen38. Everything in it ran on one DGX Spark: the agent wrote
its service and ran its test on the 27B, Qwen-Image 2.1 made the image and MiniMax-H3 the video with its sound. The
cockpit and the lanes have grown since.

<details>
<summary>What the tour shows, scene by scene</summary>

1. "Your own AI lab. In one box.": the title.
2. "One command.": a terminal runs the install command of the time, and the installer's lines scroll by: the pinned serving image, the 27B's checkpoint (22 files, 21.9 GB), the systemd service, the keepalive proxy on :30001, the engine serving RadixArk/Qwen3.8-27B-NVFP4, the cockpit, then the image, video, Kolibri, Nemotron and Nemotron Super lanes, and "Installed, verified, and enabled at boot."
3. "Drive it from any screen.": the cockpit's Now view, on a laptop and on a phone.
4. "Every gigabyte. Live.": the unified memory, read live from the box: about 103 of 121.6 GiB in use, the 27B's weights and KV pool holding 86.7 GiB of it, and about 18 GiB available, 15 above the 3 GiB floor.
5. "A coding agent. 100% local.": in the cockpit's Agent view, the agent on the 27B is asked for a small FastAPI service with a /health endpoint and a pytest test, and to run the test; it writes both files and the test passes, sped up as a pill in the corner says. Four clients are named: opencode, Claude Code, Hermes and pi.
6. "Images. On your box.": the Image view makes a picture in 40 steps, a neon sign reading LOCAL AI over a wet city street at night.
7. "Video too. No cloud.": the Video view makes a clip with its sound, sped up (a pill says 26 min of real time), a fox running through a snowy forest.
8. "7 AI lanes. One cockpit.": the seven lanes of the time, from Qwen3.8 27B to MiniMax-H3.
9. "dgx-spark-qwen38": the project's name then, open source, MIT, a one-line install, on an NVIDIA DGX Spark and an ASUS Ascent GX10.

</details>

## About

<a id="in-detail"></a><a id="the-cockpit-installed-by-default"></a>

Alzeo installs, pins and proves a private AI server on an NVIDIA DGX Spark, for whoever wants their models on their
own desk: a DGX Spark with 128 GB of unified memory, a 64 GB DGX Spark with the lanes that fit it, or another GB10
box such as the ASUS Ascent GX10, the box it is measured on.

- **Twenty-two lanes** of text, vision, images, video with sound, speech, OCR and embeddings. The engine lanes take
  turns on the GPU, one Load button moves between them, and the embeddings and OCR lanes serve beside them.
- **OpenAI- and Anthropic-compatible APIs** for every text lane, through a keepalive proxy built for agent clients:
  opencode, Claude Code, pi, Hermes, LiteLLM and the SDKs point at the box instead of a cloud.
- **A cockpit** in the browser, from a laptop or a phone: what holds the memory, the lanes, an Agent view, and views
  to make images and videos, transcribe speech and read documents.
- **Private.** The models run on the box: no prompt, image or video leaves it, unless you pick one of opencode's
  hosted models yourself in the Agent tab ([what an agent sends](docs/agents-and-network.md)).
- **Proven at each release.** Images by digest, checkpoints by revision, the lane that serves proved by a real
  generation before the install ends, and real clients run on real lanes before a release is published.

<a id="quickstart"></a>

## Quick start

```bash
curl -fsSL https://get.alzeo.ai | bash
```

- **The box**: a DGX Spark or another GB10 box on stock DGX OS, with its Docker CE and NVIDIA Container Toolkit.
- **The disk**: each lane checks its own room before it downloads; a new 128 GB box downloads about 64 GB to serve
  Qwen4 35B-A3B, and the whole box takes about 1424 GB ([the table](docs/install.md#free-disk)).
- **You, not root**: run it in a terminal on the box or over SSH, with no `sudo` in front; it asks for your password
  once, for its own `sudo` steps.

Its last lines give the cockpit's address, `http://<address>:30090` (`http://localhost:30090` on the box's own screen)
and a sign-in code of eight digits, valid once for 10 minutes; the API key in `~/.config/qwen38/api-key` signs in too,
and `~/dgx-spark-qwen38/dashboard/cockpit-code.py` gives another code. get.alzeo.ai is only a redirect to get.sh on
GitHub: to trust GitHub alone, run `curl -fsSL https://raw.githubusercontent.com/hasso5703/alzeo/main/get.sh | bash`.

<a id="on-a-64-gb-dgx-spark"></a>On a 64 GB DGX Spark the same command installs the lanes that fit it and serves Nemotron 3.5 Bolt: [On a 64 GB DGX Spark](docs/install.md#on-a-64-gb-dgx-spark).

<a id="️-the-gb10-unified-memory-trap-read-this-before-changing-anything"></a>The GB10 unified-memory trap: SGLang's accounting misses 25-40 GB of transient allocations, and a pool pushed to zero freezes the box until a power cycle. Read [the unified-memory trap](docs/gb10-memory.md) before changing anything.

<a id="your-choices-and-how-they-combine"></a>Every requirement, what a run installs, what an update does and every choice: [Install and update](docs/install.md).

## Now building

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/nano-engine-still.svg"><img src="docs/img/nano-engine.svg" width="720" alt="Mistral 5 Nano on one GB10 in December 2026 CET. Six tasks and matching seeds, temperature 1, high reasoning, 512-token cap. Stock then Alzeo in tok/s. Decode · six-task average. 29.12 (21 Dec 12:09, MTP 1, block, 82% GPU memory budget, 1989 MHz at pass end) vs 60.62 (21 Dec 07:43, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, draft scores reduced below a gap of two logits, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). End to end · see 1 stream below. 28.31 (21 Dec 12:09, MTP 1, block, 82% GPU memory budget, 1989 MHz at pass end) vs 58.29 (21 Dec 08:00, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, draft scores reduced below a gap of two logits, eight draft scores recomputed from BF16 weights, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). Code. Overall runs 29.14 vs 62.85. Task bests 30.30 (19 Dec 12:09, MTP 2, sequential, 70% GPU memory budget, 2190 MHz at pass end) vs 62.95 (21 Dec 09:41, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, GDP state replay select, GDP Tensor Core palette, W2 grouping enabled from 160 routes, revision dfc1002, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). French prose. Overall runs 26.74 vs 52.38. Task bests 27.25 (21 Dec 11:38, MTP 1, sequential, 82% GPU memory budget, 1989 MHz at pass end) vs 52.99 (21 Dec 06:01, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts include past outputs and KL articles plus the summary source, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). English prose. Overall runs 27.92 vs 56.97. Task bests 27.92 (21 Dec 12:09, MTP 1, block, 82% GPU memory budget, 1989 MHz at pass end) vs 58.21 (21 Dec 08:00, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, draft scores reduced below a gap of two logits, eight draft scores recomputed from BF16 weights, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). Summarization. Overall runs 29.12 vs 59.06. Task bests 29.12 (21 Dec 12:09, MTP 1, block, 82% GPU memory budget, 1989 MHz at pass end) vs 59.57 (21 Dec 08:00, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, draft scores reduced below a gap of two logits, eight draft scores recomputed from BF16 weights, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). Math. Overall runs 30.75 vs 66.52. Task bests 31.92 (21 Dec 10:30, MTP 2, block, 82% GPU memory budget, 1989 MHz at pass end) vs 68.15 (21 Dec 07:32, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, first IDs in numerical order, no token counts, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). Tool calling. Overall runs 30.81 vs 70.24. Task bests 31.73 (21 Dec 10:30, MTP 2, block, 82% GPU memory budget, 1989 MHz at pass end) vs 70.24 (21 Dec 07:43, MTP 3, block, NVFP4 draft, 65,536 draft IDs, draft T=1, counts exclude past outputs, the summary source and all KL texts, draft scores reduced below a gap of two logits, revision 8100f6f, MX16 BF16, GDP stream, pair-coded BF16, bounded head after grammar, 82% GPU memory budget, 1989 MHz at pass end). First streamed output p50 including reasoning. 398.5 ms (19 Dec 11:09, MTP off, 70% GPU memory budget, 2190 MHz at pass end) vs 178.5 ms (21 Dec 04:03, MTP 3, block, NVFP4 draft, 32,768 draft IDs, draft T=1, counts include past outputs and KL articles, revision bf28ec0, bounded head after grammar, 78% GPU memory budget, 1989 MHz at pass end). Bars and gains use each task’s best median across settings. Overall runs are the two decode winners above. Decode passes (tok/s)  ·  Stock 29.28 / 29.06 / 29.12  ·  Alzeo 59.30 / 60.62 / 61.48 Same tasks and seeds  ·  High reasoning  ·  512-token cap  ·  9,216 stock / 9,216 Alzeo tokens in the overall runs. Both decode winners use probabilistic MTP with block verification. Stock uses its full draft head. Decode winners  ·  Stock / Alzeo GPU memory budget and end-of-pass clock  ·  82% / 82%  ·  1989 / 1989 MHz First output  ·  MTP off / MTP 3  ·  70% / 78%  ·  2190 / 1989 MHz  ·  18 requests per run. Alzeo · Same decode setup, separate starts · Three-pass medians 59.68 / 60.62 / 58.36 tok/s. Decode winner · Draft counts exclude earlier outputs, the summary article and all 16 KL texts. * Earlier draft lists counted past outputs and KL texts. The earlier 64K list also counted the summary source. Alzeo  ·  NVFP4 draft head, 64K IDs, tail adjustment on draft only  ·  Target T=1  ·  Fidelity under test."></picture></p>

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/nano-kernels-still.svg"><img src="docs/img/nano-kernels.svg" width="720" alt="GB10 kernels and optimizations. GDP stream · BF16, MX16 · BF16 MMA, GB10 FP32 router, W2 lanes, CAKE GDP · SM121, BF16 pair GEMV, GDP prefill, screen_bits + exact_rows, NVFP4 draft · 64K · tail, Block rejection sampling. Tokens per cycle 1.619 stock vs 2.302 Alzeo. Original target weights. FP32 routing on both. Both passed 10/10 functional checks. Lossless validation pending. MTP 3 · Fixed tokens · 1 stream. 21 Dec 2026 · 04:33 CET  ·  2 runs × 3,216 positions per row. Stock then Alzeo for KL, top-1 and delta NLL. Full 0.000920 0.000988 98.60% 98.48% +0.00006 -0.00034. Rollback 0.000934 0.001011 98.43% 98.40% +0.00111 -0.00028. Same stock reference before filtering  ·  16 texts in 3 languages  ·  Stock repeat vs Alzeo dce9c2c  ·  T=1 Full keeps 4 tokens per step. Rollback cycles from 1 to 4. ΔNLL measures the change on the original text. After min-p, total variation  ·  Full 1.113% / 1.157%  ·  Rollback 1.133% / 1.170%  ·  Stock / Alzeo Both engines had zero identical full vectors. This BF16 check uses a separate build from the speed winner. This earlier draft list counted the 16 texts. Forced token IDs bypass draft acceptance in this test. Target only, speculation off on the earlier FP8 path 0256673. 16,368 positions per test. Stock then Alzeo for mean KL, top-1 and NLL. Decode · 1 stream 0.003528 0.003491 96.91% 96.79% 1.80778 1.80826. Prefill · 1 stream 0.003426 0.003531 96.89% 96.77% 1.80686 1.80850. Prefill · 8 streams 0.003499 0.003570 96.84% 96.80% 1.80819 1.80779. KL and top-1 compare each engine with the same original run. Stock is a repeat. KL and NLL are in nats. Top-1 is next-token agreement. Exact log-probability vectors matched at 0 of 16,368 positions for both. 1-stream prefill NLL  ·  Alzeo +0.00164 vs stock repeat, +0.00035 vs a fresh stock restart. GPU component checks through 21 Dec 2026, 05:48 CET. BF16 storage test  ·  All 2,836,660,224 values in 94 matrices matched the original bits. Speculative sampling  ·  1,187,840 synthetic five-token paths  ·  10/10 distribution checks passed. BF16 pair GEMV  ·  287,834,112 weights restored bit for bit. 5,031,936 outputs matched vLLM. MX16 dispatch and FP32 router  ·  38,989,824 and 3,073,536 outputs matched the respective stock kernels. Head screen  ·  846 single and 343 batched calls matched full Alzeo scores after masking and min-p."></picture></p>

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/nano-scale-still.svg"><img src="docs/img/nano-scale.svg" width="720" alt="Mistral 5 Nano on one GB10. Best measured result per cell, stock then Alzeo. Total output tok/s, then TTFT p50, TTFT p95 and SSE gap p95 in milliseconds. 1 stream, 28.31 (D) vs 58.29 (G), 408 (A) vs 178 (E), 933 (B) vs 652 (E), 60.1 (C) vs 41.3 (F). 2 streams, 51.58 (D) vs 87.99 (I), 674 (B) vs 322 (E), 1,018 (A) vs 795 (I), 65.9 (C) vs 50.7 (I). 4 streams, 71.53 (D) vs 120.37 (I), 1,235 (D) vs 611 (I), 1,728 (A) vs 929 (H), 78.2 (D) vs 67.5 (H). 8 streams, 109.72 (D) vs 167.62 (I), 2,384 (D) vs 1,108 (F), 2,741 (D) vs 1,397 (E), 98.7 (C) vs 92.8 (I). 16 streams, 148.71 (D) vs 237.29 (I), 3,636 (D) vs 1,972 (I), 4,843 (D) vs 2,311 (I), 136 (C) vs 125 (I). 32 streams, 220.64 (D) vs 288.24 (F), 6,019 (A) vs 3,500 (I), 8,377 (D) vs 4,453 (E), 193 (D) vs 194 (F). Output tok/s includes prompt time  ·  Median of 3 runs  ·  6 tasks  ·  Temperature 1  ·  512-token cap. Separate latency tests  ·  No prefix hits  ·  64-token cap  ·  24 / 24 / 24 / 24 / 48 / 96 requests. TTFT ends at the first token ID. SSE shows the median of each request’s p95 gap between output events. Runs compared (stock/Alzeo)  ·  Output, top to bottom  16/109 · 5/8 · 7/11 · 14/66 · 7/11 · 7/10  ·  Latency  5/7. Winning configurations in December 2026, CET. GPU memory budget and end-of-pass clock. A Stock, 21 Dec 00:21, MTP 2, 82%, 1989 MHz. B Stock, 21 Dec 11:00, MTP 3 · probabilistic draft · block, 82%, 1989 MHz. C Stock, 21 Dec 11:38, MTP 1, 82%, 1989 MHz. D Stock, 21 Dec 12:09, MTP 1 · probabilistic draft · block, 82%, 1989 MHz. E Alzeo, 21 Dec 02:16, MTP 3 · block · NVFP4 draft 32K · lexer cache, 82%, 1989 MHz. F Alzeo, 21 Dec 05:47, MTP 3 · block · NVFP4 draft 32K · BF16 · batch screen, 82%, 1989 MHz. G Alzeo, 21 Dec 08:00, MTP 3 · block · NVFP4 draft 64K · BF16 pairs · screen · tail, 82%, 1989 MHz. H Alzeo, 21 Dec 09:23, MTP 3 · block · NVFP4 draft 64K · BF16 · screen · GDP MMA, 82%, 1989 MHz. I Alzeo, 21 Dec 09:41, MTP 3 · block · NVFP4 draft 64K · BF16 · screen · GDP MMA, 82%, 1989 MHz. Small MXFP8 layers use FP8 activations in earlier Alzeo runs and BF16 where marked. Results are experimental. H, I · Pair-coded BF16 weights and batched screening of the output head. E, F · Draft counts include earlier outputs and KL articles. G, H, I · Draft counts exclude earlier outputs, KL articles and the summary source. Tail adjustment reduces draft scores more than 2 logits below the maximum. Both targets use T=1. G · The draft recomputes its top 8 scores with the original BF16 head. I · GDP reconstructs the accepted states before the next request step."></picture></p>

## Coming next

New models and features being brought to the box. Each model ships as a lane once it is measured on the reference
box, like every lane below.

**Pull requests are welcome**, for any line below or anything else that makes Alzeo better: [CONTRIBUTING.md](CONTRIBUTING.md) says how.

| Model | Status | What it will bring |
|---|---|---|
| **Mistral 5 Nano** (Mistral AI and NVIDIA, 95B with 7B active) | ![Status: in progress](https://img.shields.io/badge/status-in%20progress-orange?style=for-the-badge) | An engine built for DGX Spark with custom GB10 kernels, multi-token prediction and the original target weights. Fidelity testing is in progress. |
| **Muse Glimmer 1.5** (Meta Models, 30B NVFP4, text in) | ![Status: in progress](https://img.shields.io/badge/status-in%20progress-orange?style=for-the-badge) | The upstream NVFP4 target and matching DFlash-2 assistant serve text and tool calls under systemd on Spark-1. With a 1M engine window, one needle was retrieved at 998,061 prompt tokens directly on the backend; [proxy and OpenCode limits](docs/muse-glimmer-lane.md#engine-and-spark-configuration) are lower. Three short-prompt [one-slot 1M benchmark batches](docs/BENCHMARKS.md#muse-glimmer-15-30b-nvfp4-on-spark-1-2026-12-21) gave a median of 58.6 tok/s, with possible interference in one batch; the eight-slot default has not been benchmarked for throughput. |
| [**Nemotron-Labs Cascade 3**](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (NVIDIA, 30B MoE with 3B active) | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | A lane for coding and agents, built for its hybrid Mamba–MoE–attention architecture, with tool calling and a 1M-token context, measured on the reference box before it ships. |
| **Granite Docling V2** (IBM, 2B, documents) | ![Status: in progress](https://img.shields.io/badge/status-in%20progress-orange?style=for-the-badge) | A second engine for the OCR lane: each page read with its layout, tables, formulas and pictures, exported to Markdown, HTML or JSON. |
| **GLM-5.3-Flash** (Z.ai, 321B with 18B active) | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | Tested on one Spark in a 3-bit build, and in NVFP4 split across two Sparks. |
| **LFM3-Audio-2B** (Liquid AI, speech in and out) | ![Status: studying](https://img.shields.io/badge/status-studying-yellow?style=for-the-badge) | Spoken questions and spoken answers, once an engine serves its speech output on the Spark. |

And on the box itself:

| Feature | Status | What it will bring |
|---|---|---|
| **Better authentication** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | One key for each user, with roles and sessions, managed from the cockpit. |
| **What's new in each update** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | The cockpit shows what a new release changes, right where it says an update is out, before you update. |
| **Update in one click** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | Update the box from the cockpit, once its sudo step is safe enough to start from a web page. |
| **Start at boot, lane by lane** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | Choose which lane starts when the box boots, or none, from the cockpit. |
| **One model across two Sparks** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | One model split across two boxes over their ConnectX-7 link, a beta proven by owners of two Sparks. |
| **LoRA adapters** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | A supported way to add a LoRA adapter to a lane, which updates keep. |
| **Talk to the agent** | ![Status: studying](https://img.shields.io/badge/status-studying-yellow?style=for-the-badge) | Speak to the agent in the cockpit and hear its answers, through the speech lane. |
| **Podman and quadlet** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | The same pinned commands in Podman containers, for boxes without Docker. |
| **A GB10 optimizer** | ![Status: studying](https://img.shields.io/badge/status-studying-yellow?style=for-the-badge) | System settings for the GB10 chip, each one measured on the reference box and reversible. |
| **A complete contributor kit** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | Everything needed to develop Alzeo the way it is built: the project's rules for pull requests written with an AI agent, the setup, which tests to run for a change, and how to measure it on a box. |
| **A public roadmap kept current** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | One page that says what is being worked on and what comes next, updated with each release. |
| **A community GB10 matrix** | ![Status: planned](https://img.shields.io/badge/status-planned-blue?style=for-the-badge) | A table of GB10 machines (maker, OS, measurements) filled from owners' reports. |

## Lanes

<a id="what-speed-and-quality-to-expect"></a>

Twenty-two lanes, each a model pinned and measured on the reference box. A speed is one figure from the lane's page,
measured on one machine; [what speed and quality to expect](docs/performance.md) says how, and what moves it.

| Lane | Model | Engine | Speed | 64 GB | Page |
|---|---|---|---|---|---|
| <a id="qwen4-35b-a3b-qwens-first-qwen4-with-a-dflash2-draft-on-sglang"></a>Qwen4 35B-A3B | Qwen's Qwen4-35B-A3B in RadixArk's NVFP4, RadixArk's DFlash2 draft; text, images and video in, 1M window | SGLang | 118 tok/s, one stream (code and reasoning) | no | [The Qwen4 35B-A3B lane](docs/qwen4-35b-lane.md) |
| Qwen3.8 27B | six targets, RadixArk's NVFP4 by default, DFlash2 draft; 1M window | SGLang 1.0.0 | 74.1 and 77.4 tok/s, greedy median | yes, in NVFP4 | [The Qwen text lanes](docs/qwen38-lanes.md) |
| <a id="the-flash-lane-qwen38-flash-next-176b-on-one-spark"></a>Qwen3.8 Flash-Next | the 176B in NVFP4, three targets, its own draft head | SGLang | 47.9 tok/s on code | no | [The flash lane](docs/flash-lane.md) |
| <a id="qwen38-flash-next-fp4-local-nvidias-fp4-build-of-the-flash-model-on-vllm"></a>Qwen3.8 Flash-Next FP4-Local | NVIDIA's FP4-Local build of the 176B | vLLM | 47.4 tok/s alone | no | [The FP4-Local lane](docs/flash-local-lane.md) |
| <a id="qwen38-flash-next-unsloth-gguf-the-flash-model-on-llamacpp"></a>Qwen3.8 Flash-Next Unsloth GGUF | Unsloth's UD-IQ3_XXS GGUF of the 176B (or UD-Q4_K_XL), DFlash2 draft | llama.cpp | 69.4 tok/s on code | no | [The Unsloth GGUF lane](docs/flash-unsloth-lane.md) |
| <a id="kolibri-1-aleph-alphas-german-and-english-model-on-the-same-box"></a>Kolibri-1 | Aleph Alpha's 78B for German and English, in FP8 or NVFP4 (named Bienenelfe-1 on Hugging Face since December 2026) | vLLM | 48.0 tok/s, one stream | no | [The Kolibri lane](docs/kolibri-lane.md) |
| <a id="nemotron-35-bolt-nvidias-74b-that-reads-images-and-video-in-24-gb"></a>Nemotron 3.5 Bolt | NVIDIA's 74B in 24 GB; text, images and video in | vLLM | 140 tok/s rewriting code | yes | [The Nemotron lane](docs/nemotron-lane.md) |
| <a id="nemotron-35-super-vl-nvidias-120b-with-vision-and-a-1m-token-window"></a>Nemotron 3.5 Super VL | NVIDIA's 120B in NVFP4; text, images and video in, 1M window | vLLM | 69.5 tok/s rewriting code | no | [The Nemotron Super lane](docs/nemotron-super-lane.md) |
| <a id="ornith-15-122b-ornith-ais-122b-with-vision-and-a-1m-token-window"></a>Ornith 1.5 122B | Ornith AI's 122B in NVFP4; text, images and video in, 1M window | vLLM | 42.2 to 42.4 tok/s, greedy median | no | [The Ornith lane](docs/ornith-lane.md) |
| <a id="the-liquid-ai-lanes-lfm25-24b-a2b-on-sglang-and-lfm3-17b-on-vllm"></a>Liquid AI LFM2.5 24B-A2B | Liquid AI's FP8 with its DSpark draft | SGLang 1.0.0 | 102.2 tok/s, one request | no | [The LFM2.5 lane](docs/lfm25-lane.md) |
| Liquid AI LFM3 | Liquid AI's LFM3 1.7B in NVFP4 | vLLM | 90.7 tok/s, one stream | no | [The LFM3 lane](docs/lfm3-lane.md) |
| <a id="inkling-2-mini-a-looped-mixture-of-experts-and-its-1m-window-on-sglang"></a>Inkling 2 Mini | Thinking Machines' looped mixture of experts, its DSpark draft head; text and images in, 1M window | SGLang | 62.6 tok/s, greedy median | no | [The Inkling lane](docs/inkling-lane.md) |
| Qwen4 35B-A3B FP8 | Qwen's FP8 of Qwen4-35B-A3B, RadixArk's DFlash2 draft; text and images in, a window of 524,288 tokens for each of 16 requests (recipe by [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark)) | TensorFold | 135.2 tok/s, greedy median (study, 2026-12-07) | no | [The TensorFold lanes](docs/tensorfold-lanes.md) |
| Cyber-Frost 35B FP8 | Blackfrost AI's variant of Qwen4-35B-A3B for authorized security work, its refusals reduced (its card), never a default | TensorFold | 144.1 tok/s, greedy median (study, 2026-12-07) | no | [The TensorFold lanes](docs/tensorfold-lanes.md) |
| DeepSeek V4.1 Flash 1214 (beta) | DeepSeek's mixture of experts in Baekpica's hVQ pack, DeepSeek's own Engram tables read from the disk; text and images, reasoning and tool calls, a window of 524,288 tokens, the box its own, never a default | ds4-dfm-rs | 32.2 tok/s, one request, under a 2,000 MHz clock cap | no | [The DeepSeek V4.1 Flash 1214 lane](docs/deepseek-v41-lane.md) |
| <a id="images-qwen-image-21-on-the-same-box"></a>Qwen-Image 2.1 | Qwen's image model, and its Turbo | SGLang Diffusion | 1024×1024 in 34.3 s, 7.5 s with its Turbo | no | [The image lane](docs/image-lane.md) |
| MiniMax-H3-Image | MiniMax's image model, up to 16.9 megapixels | SGLang Diffusion | 2048×2048 in 15.6 s | no | [The MiniMax-H3-Image lane](docs/image-h3-lane.md) |
| <a id="videos-minimax-h3-on-the-same-box"></a>MiniMax-H3 | MiniMax's video model, video and sound made together | SGLang Diffusion | 4 s of 480P video in 623 s, 127 s with its Turbo | no | [The video lane](docs/video-lane.md) |
| NVIDIA Nemotron Transcribe | NVIDIA's speech recognizer in GGUF | llama.cpp | about ten times faster than real time | no | [The Transcribe lane](docs/transcribe-lane.md) |
| pplx-embed v1 0.6B | Perplexity's text embeddings, on the CPU | this repo's server | 736 to 741 tokens/s, 16 texts at once | no | [The embeddings lane](docs/embed-lane.md) |
| Mistral Multimodal Embed 1B | Mistral's embeddings of texts and images, on the CPU | this repo's server | 960 tokens/s indexing short texts | no | [The Clipstral lane](docs/clipstral-lane.md) |
| OvisOCR3 | ATH-MaaS's OCR model, PDFs, scans and photos read | SGLang 1.0.0 | 1.10 pages a second, 32 at a time | no | [The OCR lane](docs/ocr-lane.md) |

<a id="speech-qwen3-asr-and-kokoro-on-the-cpu-beside-any-lane"></a>Beside them, the speech lane runs on the CPU on
every box, 64 GB ones included: Qwen3-ASR hears 30 languages and Kokoro speaks seven ([the speech lane](docs/speech-lane.md)).
<a id="typed-decisions-a-system-one-endpoint"></a>The Qwen3.8 lanes also answer typed decisions with calibrated
probabilities instead of text ([System One](docs/systemone.md)). Which model to run: [one page per model](docs/models/README.md).

## Documentation

<a id="where-everything-is"></a><a id="the-whole-stack-at-a-glance"></a><a id="the-nine-targets-of-the-qwen-lanes-and-switching-between-them"></a><a id="opencode-integration"></a><a id="the-1m-context-mode"></a><a id="four-tools-worth-knowing-about"></a><a id="operations"></a>

[The documentation index](docs/README.md) lists every page. The main ones:

- **Install and update**: [install and update](docs/install.md), [a 64 GB DGX Spark](docs/install.md#on-a-64-gb-dgx-spark),
  [models on an external disk](docs/external-disk.md), [the ASUS Ascent GX10](docs/asus-gx10.md)
- **Lanes**: [which model to run](docs/models/README.md), [what speed and quality to expect](docs/performance.md),
  [the Qwen text lanes and their nine targets](docs/qwen38-lanes.md), [the 1M context mode](docs/context-1m.md),
  [the licence of everything a box installs](docs/licenses.md)
- **Clients**: [Claude Code, VS Code Copilot, Open WebUI, Cursor](docs/clients.md), [opencode integration](docs/opencode.md),
  [pi and omp](docs/pi.md), [typed decisions](docs/systemone.md), [two boxes behind one endpoint](docs/pair.md),
  [what an agent runs and sends](docs/agents-and-network.md)
- **Cockpit**: [the cockpit, view by view](docs/cockpit.md)
- **Operations**: [day-to-day commands, four tools worth knowing, upgrades](docs/operations.md),
  [the stack at a glance](docs/architecture.md), [every number and its method](docs/BENCHMARKS.md), [what changed in each release](CHANGELOG.md)
- **Troubleshooting**: [when an engine stops](docs/engine-restarts.md), [the GB10 unified-memory trap](docs/gb10-memory.md)
- **Accessibility**: [what the cockpit and these pages do for a screen reader and the keyboard](docs/accessibility.md)

## Contributing

Questions and ideas go to [the discussions](https://github.com/hasso5703/alzeo/discussions), a bug or a measurement
from your own box to [an issue](https://github.com/hasso5703/alzeo/issues/new/choose), with the template that fits it.
How to propose a change: [CONTRIBUTING.md](CONTRIBUTING.md). A security problem goes to the private channel of
[SECURITY.md](SECURITY.md), never to an issue. An accessibility barrier, in the cockpit or in these pages, is a bug:
open an issue with the Accessibility template, or a discussion, and say the page or view, the screen reader, the
browser and the system ([accessibility](docs/accessibility.md)).

<a id="credits"></a><a id="license"></a>

## Credits and license

Alzeo packages the work of others: SGLang, vLLM and llama.cpp, and the makers of every model and draft it serves.
Who did what: [credits](docs/credits.md); the licence of each model, engine and package a box installs: [licenses](docs/licenses.md).

MIT, see [LICENSE](LICENSE). Performance numbers are point-in-time measurements on one machine; your acceptance lengths (and therefore tok/s) vary with workload and language, see [BENCHMARKS.md](docs/BENCHMARKS.md).
