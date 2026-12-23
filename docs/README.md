# Alzeo documentation

The [README](../README.md) is the entry point. Everything longer lives here, one subject per file. Every page of this
folder is listed below, grouped by what you came to do.

## Install and update

| If you want | Read |
|---|---|
| The one command, what a box needs, what a run installs, what an update does, and every choice the installer takes | [Install and update](install.md) |
| What a 64 GB DGX Spark serves, and what it refuses | [On a 64 GB DGX Spark](install.md#on-a-64-gb-dgx-spark) |
| A second ASUS Ascent GX10, set up from scratch with the one command, and what it measured | [The ASUS Ascent GX10](asus-gx10.md) |
| Models on an external disk: what can live there, what stays on the internal one | [External disk](external-disk.md) |
| Why `--mem-fraction-static` decides whether this box stays alive | [The GB10 unified-memory trap](gb10-memory.md) |
| The license of every model, drafter, adapter, engine and package this repo installs, read at the source | [Licenses](licenses.md) |

## Lanes

| If you want | Read |
|---|---|
| Which model to run, one page per model with its command and its measured numbers | [Which model to run](models/README.md) |
| What speed and quality to expect, and how it was measured | [Performance](performance.md) |
| The nine targets of the two Qwen text lanes, their checkpoints, and switching between them | [The Qwen text lanes](qwen38-lanes.md) |
| The 1M context mode: what it serves, what it costs, how limits are fitted to your boot | [The 1M context mode](context-1m.md) |
| Where the two Qwen text lanes stand against upstream SGLang, re-checked in the images | [Against upstream](upstream.md) |

Each lane, its own page (every number, the builds tried and why this one) and its model page:

| Lane | Its page | Its model page |
|---|---|---|
| Qwen4 35B-A3B | [The Qwen4 35B-A3B lane](qwen4-35b-lane.md) | [Qwen4 35B-A3B](models/qwen4-35b.md) |
| Qwen3.8 27B | [The Qwen text lanes](qwen38-lanes.md), [the 1M context mode](context-1m.md) | [Qwen3.8-27B](models/qwen38-27b.md) |
| Qwen3.8 Flash-Next, how a 176B fits, the three tiers, what each one measured | [The flash lane](flash-lane.md) | [Qwen3.8 Flash-Next](models/qwen38-flash-next.md) |
| Qwen3.8 Flash-Next FP4-Local, NVIDIA's FP4 build of the flash model: every number and the recipe | [The FP4-Local lane](flash-local-lane.md) | [Qwen3.8 Flash-Next FP4-Local](models/qwen38-flash-next-fp4-local.md) |
| Qwen3.8 Flash-Next Unsloth GGUF, Unsloth's GGUF of the flash model on llama.cpp: every number, the draft and the settings measured | [The Unsloth GGUF lane](flash-unsloth-lane.md) | [Qwen3.8 Flash-Next Unsloth GGUF](models/qwen38-flash-next-unsloth-gguf.md) |
| Kolibri-1: every number, the builds tried and why this one | [The Kolibri lane](kolibri-lane.md) | [Kolibri-1](models/kolibri-1.md) |
| Nemotron 3.5 Bolt: every number, the settings tried and why these | [The Nemotron lane](nemotron-lane.md) | [Nemotron 3.5 Bolt](models/nemotron-35-bolt.md) |
| Nemotron 3.5 Super VL: every number, the builds tried and why this one | [The Nemotron Super lane](nemotron-super-lane.md) | [Nemotron 3.5 Super VL](models/nemotron-35-super-vl.md) |
| Ornith 1.5 122B: every number, the engines tried and why this one | [The Ornith lane](ornith-lane.md) | [Ornith 1.5 122B](models/ornith-122b.md) |
| Liquid AI LFM2.5 24B-A2B | [The LFM2.5 lane](lfm25-lane.md) | [Liquid AI LFM2.5 24B-A2B](models/lfm25.md) |
| Liquid AI LFM3 | [The LFM3 lane](lfm3-lane.md) | [Liquid AI LFM3 1.7B](models/lfm3.md) |
| Inkling 2 Mini | [The Inkling lane](inkling-lane.md) | [Inkling 2 Mini](models/inkling.md) |
| Muse Glimmer 1.5 30B | [The Muse Glimmer lane](muse-glimmer-lane.md) | [Muse Glimmer 1.5 30B](models/muse-glimmer.md) |
| Qwen4 35B-A3B FP8 and Cyber-Frost 35B FP8 on TensorFold, recipe by MiaAI-Lab: the engine, how to build its image, what the units run | [The TensorFold lanes](tensorfold-lanes.md) | [Qwen4 35B-A3B FP8](models/qwen4-35b-fp8.md), [Cyber-Frost 35B FP8](models/cyber-frost-35b.md) |
| Mistral 5 Nano (preview), text and images on a 128 GB Spark | [Load, warm up and manage Nano](mistral-5-nano-lane.md) · [how it was built](mistral-5-nano-building.md) | [Mistral 5 Nano](models/mistral-5-nano.md) |
| DeepSeek V4.1 Flash 1214 (beta), Baekpica's hVQ pack on ds4-dfm-rs: its files and the Engram on a fast disk, its window of 524,288 tokens and why, the memory it leaves, its reasoning, tool calls and images | [The DeepSeek V4.1 Flash 1214 lane](deepseek-v41-lane.md) | [DeepSeek V4.1 Flash 1214](models/deepseek-v41.md) |
| Qwen-Image 2.1: every number, every refusal and how the runtime is pinned | [The image lane](image-lane.md) | [Qwen-Image 2.1](models/qwen-image-21.md) |
| MiniMax-H3-Image | [The MiniMax-H3-Image lane](image-h3-lane.md) | [MiniMax-H3-Image](models/minimax-h3-image.md) |
| MiniMax-H3, video with sound: every number, every refusal and how the runtime is pinned | [The video lane](video-lane.md) | [MiniMax-H3](models/minimax-h3.md) |
| NVIDIA Nemotron Transcribe: speech to text on the GPU, its port, its memory, its measures | [The Transcribe lane](transcribe-lane.md) | [NVIDIA Nemotron Transcribe](models/nemotron-transcribe.md) |
| pplx-embed v1 0.6B on the CPU, its port, its cgroup cap, why no key reaches its engine | [The embeddings lane](embed-lane.md) | [pplx-embed v1 0.6B](models/pplx-embed-v1-0.6b.md) |
| Mistral Multimodal Embed 1B (Clipstral): texts and images in one space, on the CPU, its requests, its server, how its vectors are proved | [The Clipstral lane](clipstral-lane.md) | [Mistral Multimodal Embed 1B](models/mistral-multimodal-embed-1b.md) |
| OvisOCR3: PDFs, scans and photos read on the GPU beside the lane that serves, the OCR view, Mistral's `/v1/ocr`, how a document's pages are drawn apart | [The OCR lane](ocr-lane.md) | [OvisOCR3](models/ovisocr3.md) |
| The speech lane: install, use, the languages, the long recordings, what it was measured with | [The speech lane](speech-lane.md) | none: it serves two models, Qwen3-ASR and Kokoro |

## Clients

| If you want | Read |
|---|---|
| Clients: Claude Code, VS Code Copilot, Open WebUI, Cursor, TLS, per-client identity | [Clients](clients.md) |
| What the installer writes for opencode, and how to opt out | [opencode integration](opencode.md) |
| pi and omp: the same configs in their own formats, generated from the same artifact | [pi and omp](pi.md) |
| Typed decisions in full: the contract, the four levers, the refusals, the load | [Typed decisions: System One](systemone.md) |
| Two boxes behind one endpoint: each request to the box that serves its model | [Two boxes as one](pair.md) |
| What an agent runs without asking, and what this box denies it (Cohere's report on Qwen3.8-Flash-Next) | [Agents and the network](agents-and-network.md) |

## Cockpit

| If you want | Read |
|---|---|
| The cockpit, view by view, including the Agent view and how it behaves on a phone | [The cockpit](cockpit.md) |
| What the cockpit and these pages do for a screen reader and the keyboard, what does not work yet, and how to report a barrier | [Accessibility](accessibility.md) |
| Every capability mapped to a panel or an action, audited at v1.5 | [dashboard/CAPABILITIES.md](../dashboard/CAPABILITIES.md) |
| The cockpit's design foundations | [dashboard/DESIGN.md](../dashboard/DESIGN.md) |
| The cockpit as it stood at its v1.6 review, kept as history | [dashboard/REVIEW.md](../dashboard/REVIEW.md) |

## Operations

| If you want | Read |
|---|---|
| Day-to-day commands, four tools worth knowing, the opt-in extras, upgrading from an earlier version | [Operations](operations.md) |
| The stack at a glance: its parts, how they talk, and why it is built this way | [The stack at a glance](architecture.md) |
| The layout, the state files, the invariants CI holds | [repo-map.md](repo-map.md) |
| Running a GGUF model on this box instead | [tools/extras/gguf/README.md](../tools/extras/gguf/README.md) |
| Mitigating CVE-2026-98432 on the box's kernel | [tools/extras/cve-2026-98432/README.md](../tools/extras/cve-2026-98432/README.md) |
| A plan for mirroring the pins, against a revision deleted upstream (no installer reads a mirror yet) | [MIRROR.md](MIRROR.md) |

## Troubleshooting

| If you want | Read |
|---|---|
| When an engine stops: the timeline of a crash, the start guard, requests held through a restart | [Engine restarts](engine-restarts.md) |
| Why the box can freeze, and the memory rule that keeps it alive | [The GB10 unified-memory trap](gb10-memory.md) |
| Chromium / gstack browse dies with "No usable sandbox!" on Ubuntu 24.04 | [tools/extras/chromium-sandbox/README.md](../tools/extras/chromium-sandbox/README.md) |
| A bug to report, or a measurement from your own box | [the issue templates](https://github.com/hasso5703/alzeo/issues/new/choose) |

## Measurements, history and the project

| If you want | Read |
|---|---|
| Every number this repo publishes, how it was measured, and the failed experiments | [BENCHMARKS.md](BENCHMARKS.md) |
| The `lean` reasoning level: method, numbers, negative results | [LEAN.md](LEAN.md) |
| Reproducing the MMLU and HumanEval numbers, and the two image quirks in the way | [bench/evals/README.md](../bench/evals/README.md) |
| How this repo is tested, and what the tests found in code already in production | [TESTING.md](TESTING.md) |
| What changed in every release, with the measurement behind each change | [CHANGELOG.md](../CHANGELOG.md) |
| Where this is going | [ROADMAP.md](ROADMAP.md) |
| Trust model and private reporting | [SECURITY.md](../SECURITY.md) |
| To contribute | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| How people treat each other here | [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) |
| Provenance and licenses of the retired flash overlay | [images/flash-sglang/ATTRIBUTION.md](../images/flash-sglang/ATTRIBUTION.md) |
| Whose work this repo packages, and who builds on it | [Credits](credits.md) |
