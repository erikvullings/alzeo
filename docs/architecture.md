# The stack at a glance

What one command puts on a DGX Spark, how its parts talk to each other, and why it is built this way. The layout of
the repository, its state files and the invariants CI holds are in [repo-map.md](repo-map.md).

## Why this rather than a recipe

**Why this rather than a recipe.** A recipe starts one model. On a Spark the hard part comes
after: eighteen lanes take turns in one 128 GB pool, SGLang's memory accounting misses 25-40 GB of
transient allocations in it, and a pool pushed to zero freezes the box until a power cycle
([the unified-memory trap](gb10-memory.md)). This repo is what lets them live on one box:

- **Pinned and proved.** Images by digest, checkpoints by revision; the lane that serves
  proves it serves before the install ends (`--all-weights` proves every lane it builds), and an
  update is the same command.
- **One pool, lanes that take turns.** The cockpit shows what holds the memory and loads a lane
  with one button, from a laptop or a phone.
- **Clients that work out of the box.** OpenAI- and Anthropic-compatible APIs, opencode wired to
  the local model, Claude Code, VS Code Copilot, Open WebUI and Cursor in [clients.md](clients.md).
- **Measured, not claimed.** GSM8K 99.2% on the 27B and 97.41% on the flash, tool calling
  91/100, every number with its method in [BENCHMARKS.md](BENCHMARKS.md).

## What the box serves

Alzeo runs on a single DGX Spark. On a 128 GB box the cockpit lists 23 lanes. Twenty take turns on
the GPU. The two embedding services and [OvisOCR3](ocr-lane.md) can run beside compatible lanes.
[Mistral 5 Nano](mistral-5-nano-lane.md#load-it) always takes turns with OCR, even at 128K.
The installer normally prepares and checks the selected model first. Choosing **Load** in the cockpit
prepares other lanes on demand. Use `--all-weights` to prepare and test the full set during installation.

Each lane supplies its own serving engine.

- **SGLang** serves the nine Qwen3.8 targets, including the 27B and Flash-Next. It also serves
  Liquid AI's LFM2.5 24B-A2B (v1.51), Thinking Machines' Inkling 2 Mini (v1.59) and Qwen4 35B-A3B (v1.62).
- **vLLM** serves Kolibri-1 (v1.29), Nemotron 3.5 Bolt (v1.34), Super VL (v1.35), Flash-Next FP4-Local
  (v1.37), Ornith 1.5 122B (v1.38) and LFM3 1.7B (v1.51).
- **Alzeo GB10 Engine** serves [Mistral 5 Nano](mistral-5-nano-lane.md). It builds on Mistral's vLLM fork
  with custom kernels for GB10 and a three-token draft verified against the full target vocabulary.
  The installer combines the pinned binary package with upstream dependencies and verifies the weights separately.
- [TensorFold](tensorfold-lanes.md) serves the FP8 versions of Qwen4 35B-A3B and Cyber-Frost 35B
  using MiaAI-Lab's recipe (v1.65). [DeepSeek V4.1 Flash](deepseek-v41-lane.md) uses ds4-dfm-rs.
- The [lane list](../README.md#lanes) covers the GGUF, media and transcription engines too.

For example, Alzeo runs the **Qwen3.8 27B** at 74.1 to 77.4 tok/s on SGLang 1.0.0 on the reference
box and fits **Qwen3.8 Flash-Next** (176B) on one machine. It also offers **Qwen-Image 2.1** for
image generation and **System One** for typed decisions through TypeSafe's Jev contract.

Also on the box: Aleph Alpha's **Kolibri-1** for German and English (48 tok/s, 166 at 8
streams), NVIDIA's **Nemotron 3.5 Bolt**, which reads images and video (140 tok/s alone on code,
about 200 at 16 streams), its big sibling **Nemotron 3.5 Super VL** with a 1M-token window (70 tok/s
alone on code, 82 at 4 streams), NVIDIA's **FP4-Local** build of the Flash-Next on vLLM (the
flash lane's quality in about half its disk, with twice its KV cache), Ornith AI's **Ornith 1.5 122B**,
a mixture of experts with vision and a 1M-token window (42 tok/s alone, 90 in all at 8 streams),
**MiniMax-H3** video with sound, Liquid AI's **LFM2.5 24B-A2B** with its own draft and its small **LFM3 1.7B**
(87.7 tok/s alone and 3,912 in all at 128 requests, measured before its memory share was set), Thinking
Machines' **Inkling 2 Mini** (a looped mixture of experts, its KV cache holding its whole 1M-token window, images in), Qwen's
**Qwen4 35B-A3B** (a mixture of experts with 3B active and a DFlash2 draft, its KV cache holding its whole 1M-token window, text, images and video in),
ATH-MaaS's **OvisOCR3**, which reads PDFs, scans and photos on the GPU, **speech** on
the CPU (Qwen3-ASR hears 30 languages, Kokoro speaks seven), and a **System One** endpoint that answers with calibrated
probabilities instead of text.

The keepalive proxy exposes both the OpenAI and Anthropic interfaces for text models on port 30001.
The engine itself normally listens on the box at `127.0.0.1:30000`. The installer prepares a provider
configuration for [OpenCode](opencode.md). It defaults to OpenCode 2 (2.5.1 since v1.67.0).
Use `./install.sh --opencode 1` for version 1.19.6.

## The parts, and how they talk

In words, what the diagram below draws:

- **Agent CLIs and SDKs** (opencode, Claude Code) talk to the **keepalive proxy** on port 30001, which adds keepalives,
  aborts and guards and forwards each request.
- The proxy forwards to the **text engine** on `127.0.0.1:30000`, which serves one lane at a time (the 27B, the flash,
  FP4-Local, Kolibri, Bolt, Super VL, Mistral 5 Nano or Ornith, among the text lanes), in the OpenAI and Anthropic dialects.
- **You, from a browser** on a desk or a phone, reach the **Alzeo cockpit** on port 30090 and its Agent view (opencode's
  own web interface): health that is real, actions, jobs, the registry, recipes and logs.

```
                         +-----------------------------+
  agent CLIs / SDKs ---> | keepalive proxy :30001      |  keepalives, aborts, guards
  (opencode, Claude)     +-------------+---------------+
                                       | forwards
                         +-------------v---------------+
                         | text engine :30000          |  Nano, 27B, Flash-Next and other lanes
                         | (one lane at a time)        |  OpenAI + Anthropic
                         +-----------------------------+
  you, from a browser -->| Alzeo cockpit :30090        |  health that is real, actions,
  (desk or phone)        | + Agent view (opencode web) |  jobs, registry, recipes, logs
                         +-----------------------------+
```

The engine answers `/health` even when it is wedged, so the cockpit runs a real generation canary and reports `ready`, `loading`, `wedged` or `stopped` from that. Everything privileged the cockpit can do (unit start/stop/restart, lane switch, GPU clock cap) goes through an exact-argv sudoers allowlist, flush and abort are calls with the box's key, and every action is audited. The Agent view frames opencode's own web interface behind the cockpit login, so sessions on the box run from a laptop or a phone with no terminal. Full tour: [cockpit.md](cockpit.md). Since v1.12 it is **installed by the one-liner like everything else**: when the installer finishes it prints the URL, and that page is where this box is meant to be driven from. `--no-cockpit` opts out, and the choice sticks.

[Back to the documentation index](README.md)
