# Install and update

One command installs Alzeo on a DGX Spark or another GB10 box, and the same command updates it. This page holds the
whole of it: the command and its sources, what a box needs, what a run installs, what an update does, the 64 GB DGX
Spark, and every choice the installer takes.

## The one command

```bash
curl -fsSL https://get.alzeo.ai | bash
```

For a screen reader or a log, in plain text (no color, no drawn mark, no progress drawn again in place):

```bash
curl -fsSL https://get.alzeo.ai | NO_COLOR=1 bash
```

Prefer to read it before it runs? Clone the repo into `~/dgx-spark-qwen38`, the folder the one-liner
uses, and run `./install.sh` there: the one-liner does that, on the latest published release (a fresh
clone is on main, which can be ahead of it: [Quickstart](#quickstart)).
get.alzeo.ai is only a redirect to get.sh on GitHub: to trust GitHub alone, run the same file from
there with `curl -fsSL https://raw.githubusercontent.com/hasso5703/alzeo/main/get.sh | bash`.

The same command installs and updates, on the **stable channel**: the latest published release,
nothing newer. To follow main instead, say so once and the box keeps the choice:
`curl -fsSL https://get.alzeo.ai | bash -s -- --edge` (back with `--stable`).

Alzeo was named dgx-spark-qwen38 until 2026-11-01. A box installed before updates as it always did,
its folder and services keep their names, and every old address of the repository leads here.

## Quickstart

Requirements: DGX Spark or other GB10 machine (128 GB unified, or a 64 GB DGX Spark with the lanes that fit it, [below](#on-a-64-gb-dgx-spark)), stock DGX OS (its Docker CE and NVIDIA Container Toolkit: Docker from the Snap package cannot start a GPU container beside that toolkit, and the installer stops on it before it pulls any image). What a new box lacks, the installer puts in itself: DGX OS's first-boot setup leaves the account it creates out of the `docker` group, and leaves out Python's headers and ffmpeg, which the image and video lanes build and run with. The installer adds the account to the group, saying so and why before it runs `sudo`, and goes on in the same terminal, with no need to log out. It installs `python3-dev` and `ffmpeg` (and `python3-venv` where it is missing), naming them as it does.

### Free disk

Free disk for the whole box: about **2057 GB** (2090 with the cache on another disk; GB of 10^9 bytes, rounded up), as `./install.sh --help` counts it; each lane on its own, including its stated build allowance (GB of 10^9 bytes):

| Lane | Disk | Shares with |
|---|---|---|
| the 27B lane | 63 GB (22 checkpoint, 2 draft, 39 image) | its own image, which the LFM2.5, embeddings, Clipstral and OvisOCR3 lanes run on |
| the flash lane | 223 (136 checkpoint, 35 image, 52 for the PLE table it rewrites at every boot) | nothing |
| the image lane | 46 (34 checkpoint, 12 runtime and its build) | nothing |
| the video lane | 174 (145 checkpoint and its Turbo adapter, 12 runtime and its build, 17 for the runtime's own caches) | its text encoder, with the MiniMax-H3-Image lane |
| the Kolibri lane | 102 (79 checkpoint, 23 image) | nothing |
| the Nemotron lane | 51 (26 checkpoint and drafter, 25 image) | its image, with the Nemotron Super lane |
| the Nemotron Super lane | 77 (its checkpoint and drafter) | it runs the Nemotron lane's image, 102 without it |
| the Qwen3.8 Flash-Next FP4-Local lane | 121 (102.3 checkpoint, 18.2 image), and 33 more for the copy of its n-gram table when the cache is on another disk than the home directory's ([external-disk.md](external-disk.md)) | its image, with the Ornith 122B lane |
| the Ornith 122B lane | 78 (its checkpoint) | it runs the Qwen3.8 Flash-Next FP4-Local lane's image, 96 without it |
| the Qwen3.8 Flash-Next Unsloth GGUF lane | 90 (85 for its GGUF files and their draft, 4.5 image), 83 more for UD-Q4_K_XL's ([flash-unsloth-lane.md](flash-unsloth-lane.md)) | its image (llama.cpp's), with the NVIDIA Nemotron Transcribe lane |
| the MiniMax-H3-Image lane | 84 (69 checkpoint, 15 runtime and its build) | its text encoder is the video lane's, 67 more without it ([image-h3-lane.md](image-h3-lane.md)) |
| the NVIDIA Nemotron Transcribe lane | 45 (37 for its GGUF files, 8 image) ([transcribe-lane.md](transcribe-lane.md)) | its image, with the Unsloth GGUF lane |
| the Liquid AI LFM2.5 24B-A2B lane | 26 (its checkpoint and its draft) ([lfm25-lane.md](lfm25-lane.md)) | it runs in the 27B lane's image, 80 without it |
| the Liquid AI LFM3 lane | 41 (2 checkpoint, 39 for its image while it is pulled) ([lfm3-lane.md](lfm3-lane.md)) | nothing |
| the Inkling 2 Mini lane | 75 (21 checkpoint, 54 for its image while it is pulled) ([inkling-lane.md](inkling-lane.md)) | nothing |
| the Muse Glimmer 1.5 30B lane | 86 (about 85.9 decimal GB: 20 GiB for the NVFP4 target and DFlash-2 assistant, plus a 60 GiB image budget; planning estimates, not measured requirements) ([muse-glimmer-lane.md](muse-glimmer-lane.md)) | nothing |
| the Qwen4 35B-A3B lane | 101 (48 checkpoint and draft, 53 for its image while it is pulled) ([qwen4-35b-lane.md](qwen4-35b-lane.md)) | nothing |
| the Qwen4 35B-A3B FP8 lane | 69 (61 checkpoint and draft, 8 counted for its image, whose size is measured once it is published) ([tensorfold-lanes.md](tensorfold-lanes.md)) | its image, with the Cyber-Frost 35B FP8 lane |
| the Cyber-Frost 35B FP8 lane | 62 (its checkpoint, its draft and Qwen's tokenizer) ([tensorfold-lanes.md](tensorfold-lanes.md)) | it runs the Qwen4 35B-A3B FP8 lane's image, 70 without it |
| the DeepSeek V4.1 Flash 1214 lane | 322 (in beta: 317.6 for its files, the model 113.6 and DeepSeek's two Engram tables 203.1 among them, 3.7 for its image), and one part of the model more (2.8) while its install assembles it ([deepseek-v41-lane.md](deepseek-v41-lane.md)) | nothing |
| the Mistral 5 Nano lane | 99 (64 for the checkpoint and 32 GiB of Docker space for the first build), about 79 once built (63.3 checkpoint, 15.7 image) | nothing (its engine package holds no weights) |
| the embeddings lane | 3 (its model) ([embed-lane.md](embed-lane.md)) | it runs on the 27B lane's image, 57 without it |
| the Mistral Multimodal Embed 1B lane | 3 (its model) ([clipstral-lane.md](clipstral-lane.md)) | it runs on the 27B lane's image, 57 without it |
| the OvisOCR3 lane | 2 (its model and its PDF reader in the Hugging Face cache) ([ocr-lane.md](ocr-lane.md)) | it runs on the 27B lane's image, 56 without it |
| the speech lane | 2 (llama.cpp built for the CPU, a venv, 1.4 GB of models) ([speech-lane.md](speech-lane.md)) | nothing |

Each lane checks its own room before it downloads anything (a lane on demand, at its first Load), and a lane installed whole that does not fit is left out and named at the end, with the command that adds it later, while the rest installs.

What the text lanes check, in detail: for a 27B target, **49 GB** on the disk of `HF_CACHE` (`~/.cache/huggingface` by default) for the checkpoints and caches, and **58 GB** on the disk of Docker's images (`/var/lib/docker` on a stock box) for its 39 GB image (a pull's peak: Docker's containerd image store keeps the download beside the image); for a flash target, **248 GB** on the disk of `HF_CACHE` (194 for the checkpoint and its caches, 54 for the 52 GB PLE table the lane rewrites at every boot, counted on the disk of `PLE_DIR` instead when that is another one) and **53 GB** there for its 35 GB image. When both are one disk, as on a stock box, the installer asks for the sum there: **107 GB** for a 27B target, **301 GB** for a flash one. What the cache already holds of a checkpoint comes off its share (a checkpoint that is all there needs 11 GB of working room instead), and an image already pulled needs 6 GB instead of its own size. Caching the other 27B targets adds ~22 GB per NVFP4 target and ~31 GB per FP8 one.

### What a run installs

One command, first install and updates alike. It clones or updates `~/dgx-spark-qwen38`, then runs the pinned installer, which installs the lane the box serves (on a new 128 GB box the Qwen4 35B-A3B lane since v1.63.0, whose first start builds its kernels, which the installer gives up to 25 minutes, the 27B a Load away; on a box installed before, the lane it serves; on a 64 GB box the 27B, then Bolt, [below](#on-a-64-gb-dgx-spark)), the keepalive proxy with its typed-decision endpoint, the opencode wiring, the cockpit and its Agent view, and every other lane but the speech lane (below) **on demand**: their units now, and each one prepared at its first Load from the cockpit, as you, with no sudo, then its weights (Flash-Next 176B beside the 27B: 223 GB; images 46, video 174, Kolibri 102, Nemotron 51, Nemotron Super 77 beside it, 102 alone, Qwen3.8 Flash-Next FP4-Local 121, Ornith 122B 78 beside it, 96 alone, Qwen3.8 Flash-Next Unsloth GGUF 90, MiniMax-H3-Image 84 beside the video lane, 151 alone, the NVIDIA Nemotron Transcribe lane 45, Liquid AI LFM2.5 24B-A2B 26 beside the 27B, 74 alone, Liquid AI LFM3 41, Inkling 2 Mini 75, Qwen4 35B-A3B 101, pplx-embed v1 0.6B 3 beside the 27B, 51 alone, Mistral Multimodal Embed 1B 3 beside the 27B, 51 alone, OvisOCR3 2 beside the 27B, 56 alone). On a new box the lane it serves proves it before the run ends, with one real generation; each other lane is built and started by its first Load. A new 128 GB box downloads about 64 GB for the Qwen4 35B-A3B lane, its image (16.3 GB) and its weights (47.7 GB), about 11 minutes at 100 MB/s; `MODEL_CHOICE=stock` serves the 27B instead, about 41 GB (about 7 minutes). `--all-weights` installs the whole box now instead, as every run did before: about an hour and a half of work (92 minutes measured at v1.29.0, before the two Nemotron lanes, the weights cached), plus about 961 GB of downloads (about 160 minutes at 100 MB/s). It ends by printing the cockpit URL, and there is nothing left to run by hand.

Muse Glimmer 1.5 30B is another on-demand lane on eligible 128 GB systems. Its first Load fetches the pinned NVFP4
target and DFlash-2 assistant and prepares its model-specific SGLang image; the estimated 86 GB budget is not a measured requirement.
See [the Muse Glimmer lane page](muse-glimmer-lane.md).

### What an update does

Muse Glimmer 1.5 30B is also installed on demand on eligible 128 GB systems. Its first Load checks the disk budget,
fetches the pinned NVFP4 target and DFlash-2 assistant and prepares the SGLang image. `--with-muse-glimmer` installs
it whole now and normally proves it, but a side-boot or starts-none update skips that proof. To verify separately,
load Muse from the cockpit (which switches the serving lane), then send a text request through a client or run
`./bench/bench.sh`. `--no-muse-glimmer` leaves it out of that installer run. Its disk figures are planning estimates,
not measured requirements; see [the Muse Glimmer lane page](muse-glimmer-lane.md).

**Updating a box adds the lanes it does not have yet, on demand.** A lane a box never had (the flash beside the 27B, images, video, Kolibri, the two Nemotron lanes, Qwen3.8 Flash-Next FP4-Local, Ornith 122B, Qwen3.8 Flash-Next Unsloth GGUF, MiniMax-H3-Image, the NVIDIA Nemotron Transcribe lane, the two Liquid AI lanes, the Inkling 2 Mini lane, Muse Glimmer 1.5 30B, the Qwen4 35B-A3B lane, pplx-embed v1 0.6B, Mistral Multimodal Embed 1B, OvisOCR3) gets its units, and its first Load from the cockpit prepares it; a lane already on the box (installed whole, from any version, or begun by a first Load) is updated, and **an update downloads nothing large** (v1.52.0): when a lane's new release needs an image, a checkpoint, a draft or a runtime the box does not have, its new unit waits beside the one in place, the lane keeps serving the release it served (at its next boot too), its card in the cockpit says what its Load downloads, and that Load downloads it, puts the new unit in place and restarts the lane. A new box downloads its default lane, so that it serves at the end of the install. **A box with no lane at boot keeps none** (v1.59.1): its update starts nothing, gives the boot to no lane and fetches no weights, and so does an update where a lane serves that is not the box's boot lane, which goes on serving; `MODEL_CHOICE=<target>` makes that lane the boot lane and starts it. **A boot lane stopped by hand stays stopped** (v1.60.0): its update starts nothing, the lane still starts with the box, and its Load starts it meanwhile. `--all-weights` downloads and builds everything now and proves the new lanes, and `--with-<lane>` does it for one lane. To leave a lane out, pass its flag on each run that should leave it out (a `--no-<lane>` counts for the run that passes it only): `--no-kolibri`, `--no-nemotron`, `--no-nemotron-super`, `--no-flash-local`, `--no-ornith-122b`, `--no-flash-unsloth`, `--no-lfm25`, `--no-lfm3`, `--no-inkling`, `--no-muse-glimmer`, `--no-image-h3`, `--no-transcribe`, `--no-embeddings`, `--no-clipstral`, `--no-ocr`, `--no-flash` (or `--no-27b` on a flash box), `--no-image`, `--no-video`, `--no-speech`, after `bash -s --` on the one-liner. The speech lane is the one lane a run installs whole, since v1.58.0: it runs on the CPU, has no Load to build it at, and is small (llama.cpp built for the CPU, a venv, 1.4 GB of models, about 3 minutes), so the first update of a box without it brings it, stopped; a box that has it downloads nothing.

What an upgrade from an earlier version does, release by release, and the command the cockpit gives for it: [operations.md](operations.md#upgrading-from-an-earlier-version).

### Running it

```bash
curl -fsSL https://get.alzeo.ai | bash
```

Run it in a terminal on the box, or over SSH. It asks for your password once, at its start, for its `sudo` steps, and its last lines give the cockpit's address. To check that the box answers, run this on the box; it names the model that serves:

```bash
printf 'Authorization: Bearer %s\n' "$(cat ~/.config/qwen38/api-key)" | curl -s -H @- http://127.0.0.1:30001/v1/models
```

On a 64 GB DGX Spark the same command installs [the lanes that fit it](#on-a-64-gb-dgx-spark).

**No `sudo` in front of it, ever.** The installer calls `sudo` itself, for the privileged steps and for nothing else. Under `sudo`, `$HOME` is `/root`: the clone, the API key, the chat template and the compile cache all land in `/root`, the units are rendered pointing there, and the engine then installs, starts and serves perfectly well with a key nobody has, so every client reading `~/.config/qwen38/api-key` gets 401. Both entry points refuse root before writing anything (`tests/test_install_root_refusal.py`).

Options ride on the **bash side** of the pipe (an env prefix on `curl` would not reach the installer):

```bash
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=flash bash
curl -fsSL https://get.alzeo.ai | CONTEXT_MODE=native bash
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=uncensored bash
```

Or the explicit way:

```bash
git clone https://github.com/hasso5703/alzeo.git ~/dgx-spark-qwen38   # the box's folder keeps this name
cd ~/dgx-spark-qwen38
./install.sh            # image + checkpoints + systemd service, starts at every boot
./bench/bench.sh              # verify your tok/s
```

First boot takes **~7-9 minutes** for a 27B target (CUDA graph capture and kernel compilation; later boots 3.5 to 6.5 minutes on the reference box for the default NVFP4 · RadixArk, a median of 3 min 43 s over its last twelve, and about 7 to 8 minutes for its abliterated and FP8 versions, as the cockpit's Lanes view counts them) and **~12-15 minutes** for a flash target, every boot: the server writes the whole 47.7 GiB N-gram table into its file each time (measured here: 12 min 21 s to `/health` on a fresh table). The Qwen3.8 Flash-Next FP4-Local lane writes no table: 17 minutes at its first boot, while b12x tunes its kernels for this GPU, then about 5 and a half. With `--all-weights` the install then proves each other lane it built, one after the other while the served one waits, and brings it back; a plain install leaves each to its first Load. Then:

- **opencode**: ready config at `~/.config/qwen38/opencode.json`, see [opencode integration](opencode.md)
- **The address to copy**: the cockpit's Now view gives it, with the model that serves and where the key is ("Connect a client")
- **Any OpenAI client**: `http://<host>:30001/v1/chat/completions`, model `qwen3.8-27b` (flash: `qwen3.8-flash-next`, Qwen3.8 Flash-Next FP4-Local: `qwen3.8-flash-next-fp4`, Qwen3.8 Flash-Next Unsloth GGUF: `qwen3.8-flash-next-unsloth`, Kolibri: `kolibri-1`, Bolt: `nemotron-3.5-bolt`, Super VL: `nemotron-3.5-super-vl`, Ornith: `ornith-1.5-122b`, Liquid AI LFM2.5 24B-A2B: `lfm2.5-24b-a2b`, Liquid AI LFM3: `lfm3-1.7b`, Inkling 2 Mini: `inkling-2-mini`, Qwen4 35B-A3B: `qwen4-35b-a3b`), Bearer key from `~/.config/qwen38/api-key`
- **Anthropic protocol**: `http://<host>:30001/v1/messages` (the key as `Authorization: Bearer` or `x-api-key`)
- **Claude Code**: `claude-local` (installed beside `oc`) runs it on the lane that serves, with that lane's context and answer budget: [clients.md](clients.md)
- Both are the **keepalive proxy**, not the engine: it relays every route the engine serves and adds the guards for the requests SGLang dies on rather than refuses. Since v1.17 the engine itself binds `127.0.0.1` and `:30000` answers on the box only ([clients.md](clients.md), [SECURITY.md](../SECURITY.md))
- **Don't want a systemd service?** `./install.sh --no-service && ./lanes/run.sh`: the native unit's pins and flags, foreground, no sudo, Ctrl+C and it's gone (27B targets; flash is service-only in this release; a 128 GB DGX Spark: a 64 GB one refuses both, as `./lanes/run.sh` runs a 128 GB box's memory settings). That path has no proxy: clients talk to the engine on `:30000`, without the guards, and `run.sh` serves it on `127.0.0.1` like the units (`ENGINE_BIND=0.0.0.0 ./lanes/run.sh` puts it on every interface).
- Everything is **pinned twice** (base image digest + checkpoint revisions at download, and the same `--revision` passed to the server itself, so an upstream push to a checkpoint repo can never change what you serve; the files of the retired flash overlay keep their sha256 manifest, checked in CI, as the record of what upstream replaced, `images/flash-sglang/ATTRIBUTION.md`). It still works months from now; the installer is idempotent and every failure path says how to fix itself. `MODEL_REV=main ./install.sh` overrides the pins; `git checkout v1.1 && ./install.sh` returns to the DSpark config.
- Since 2026-08-21 this same combination (DFLASH2, draft depth 16 since v1.9) is the **official recipe in the
  [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)**, and since v1.14 both Qwen text lanes
  serve an image this repo did not build. Where these two lanes stand against upstream, re-checked inside the images
  rather than against dates, and re-measured before every conclusion: **[upstream.md](upstream.md)**.

## On a 64 GB DGX Spark

The installer reads the box's class from its MemTotal (`boxmem.py`): a 128 GB box from 110 GiB, a
64 GB DGX Spark from 48 GiB, and below that it stops at step 1 and says how many GiB the box has. On
a 64 GB box it installs what fits it, nothing else, and ends its first install on Bolt:

| Lane | On a 64 GB DGX Spark |
|---|---|
| Nemotron 3.5 Bolt | the lane it serves, with a memory share of its own: 667,874 tokens of KV (2.55 times its 262,144-token window), 110.8 tok/s greedy median on `bench.sh` |
| Qwen3.8-27B in NVFP4 | a Load away, its native window in a unit sized for 64 GB: two requests at a time, 59,625 tokens of KV, 67.2 tok/s greedy median |
| Speech | as on any box, on the CPU |
| the flash lane, `CONTEXT_MODE=1m`, the FP8 targets, images (Qwen-Image 2.1 and MiniMax-H3-Image), video, Kolibri-1, Nemotron 3.5 Super VL, Qwen3.8 Flash-Next FP4-Local, Ornith 1.5 122B, the Qwen3.8 Flash-Next Unsloth GGUF lane, the NVIDIA Nemotron Transcribe lane, the two Liquid AI lanes, the Inkling 2 Mini lane, Muse Glimmer 1.5 30B, the Qwen4 35B-A3B lane, the embeddings lane, the Mistral Multimodal Embed 1B lane, the OvisOCR3 lane | refused, as they need a 128 GB DGX Spark (no run of the Liquid AI lanes, of the Inkling 2 Mini lane, of Muse Glimmer, of the Qwen4 35B-A3B lane, of the two embeddings lanes or of the OvisOCR3 lane was measured on a 64 GB one) |

Muse Glimmer is also refused on a 64 GB DGX Spark before its checkpoint or image is fetched; this lane currently
requires a 128 GB system.

Each refusal comes before a byte is fetched or pulled: in `install.sh`, in each lane's installer, in
`switch-model.sh`, and so in the cockpit's Load, where a lane a 64 GB box cannot hold says it needs
a 128 GB DGX Spark. `--no-service` is refused there too, as `./lanes/run.sh` serves a 128 GB box's
settings: the service's unit is the one sized for 64 GB. opencode's limits are fitted to the pool
the 27B boots to, by the installer and at each Load, as on the 1M window. That pool holds an agent's turns, not
its largest step: one as large as the largest measured here (43,863 tokens, over 2,156 opencode steps) can reach
past what the proxy takes from a pool under 87,000 tokens, which refuses it as too long, and opencode and Claude
Code compact on that refusal and carry on. Bolt's pool holds such a step many times over. The cockpit names the box over its pool,
from its DMI ("ASUS Ascent GX10, 64 GB"). Measured on the reference box at the memory a 64 GB box gives
each engine (2026-10-24), how and every setting tried in the [CHANGELOG](../CHANGELOG.md) (v1.40.0).

## Your choices, and how they combine

Everything below is optional and combinable. Variables ride on the `bash` side of the one-liner, flags go after `bash -s --`; with a clone, they go straight on `./install.sh`.

| Choice | How | Default | Notes |
|---|---|---|---|
| Model | `MODEL_CHOICE=stock`, `uncensored`, `fp8`, `uncensored-fp8`, `arete`, `daisyrose`, `flash`, `flash-uncensored`, `flash-nvda` | `stock` | Qwen3.8 27B in NVFP4 (RadixArk's build, or edp1096's abliterated one), the same pair in FP8 (Qwen's own, or edp1096's abliterated one), Nous Research's fine-tune Arete 27B in atakans's NVFP4, RadixArk's RL-only fine-tune DaisyRose 27B in RadixArk's own NVFP4, or Qwen3.8 Flash-Next in one of three NVFP4 builds (RadixArk, dealignai's abliterated one, NVIDIA) (see [the nine targets](qwen38-lanes.md)); a new 128 GB box serves the Qwen4 35B-A3B lane instead unless one is named (since v1.63.0) |
| Reduced draft vocabulary | `SPEC_TOKEN_MAP_SIZE=65536`, or `0` to serve without it | `65536` | flash only: hands the speculative draft the target's `lm_head` sliced to that many rows, which is 14 to 25% of decode and cannot change what the model may say |
| Flash serving tier | `FLASH_TIER=context`, `concurrency`, `throughput` | **`concurrency`** since 2026-09-30 | flash only: 8 concurrent requests with 2 states per path (default; pool measured 477,056 tokens, so a full 262K prompt fits at 8 too, and opencode gets 205,000 tokens of context and 32,000 of output on it as on `context`), 4 requests so that long sessions queue less, or 24 without speculation |
| Reasoning effort | `lean` (default), `xhigh`, `medium`, `low` | **`lean`** | the level this repo adds and defaults to: 74 words in the chat template that cost 0.71x the thinking tokens of `medium` on 364 public problems and 0.436x on 58 underspecified requests, with no measured quality cost. Qwen's three levels are left byte-identical. `LEAN_DEFAULT=0 ./install.sh` installs it without taking the default (the 27B and flash lanes; the Qwen3.8 Flash-Next FP4-Local lane's is its own installer's, `FLASH_LOCAL_EFFORT=xhigh ./lanes/install-flash-local.sh --units-only`, [flash-local-lane.md](flash-local-lane.md)). Numbers, method and negative results in [LEAN.md](LEAN.md) |
| Context mode (27B) | `CONTEXT_MODE=native` or `1m` | **`1m`** since v1.12.1 | 1,010,000 window via YaRN, mem-fraction 0.76, proxy required, limits fitted to the real pool at the end of the install (see [the 1M context mode](context-1m.md)). The flash lane and `--no-service` are native either way, with no refusal, except `--no-service` on a box whose installed unit serves 1m: that is refused with both ways out, since it would leave the unit on configs it cannot start from (and a 64 GB DGX Spark refuses `--no-service` whatever the mode). A re-run keeps whatever is already installed, both directions |
| systemd service | default, or `--no-service` | service | `--no-service`: foreground with `./lanes/run.sh`, no sudo, 27B native only; refused on a 64 GB DGX Spark, as `./lanes/run.sh` is |
| Start now | default, or `--no-start` | starts | install and enable the engine and the proxy without starting them (`sudo systemctl start` later, as the installer prints); that path installs the other text lane too, and skips the smoke test, the fit of the 1M limits, the cockpit with its Agent view, and the image, video, Kolibri, both Nemotron, Qwen3.8 Flash-Next FP4-Local, Ornith, the Qwen3.8 Flash-Next Unsloth GGUF, MiniMax-H3-Image, the NVIDIA Nemotron Transcribe, Liquid AI, Inkling 2 Mini, Qwen4 35B-A3B, embeddings, Mistral Multimodal Embed 1B, OvisOCR3 and speech lanes |
| The other text lane | default, or `--no-flash` (on a 27B box), `--no-27b` (on a flash box) | beside the serving one, on demand: its units, built at its first Load | since v1.20: the same installer, started again for that lane, with its own target kept across updates; since v1.33 its image, checkpoint and draft (or vocabulary) come with its first Load. `--with-flash` / `--with-27b` install it whole now and prove it |
| Image lane | default, or `--no-image` | on demand: its units, built at its first Load | Qwen-Image 2.1, 46 GB; `--with-image` installs it whole now and proves it |
| Video lane | default, or `--no-video` | on demand: its units, built at its first Load | MiniMax-H3, about 174 GB of headroom; `--with-video` installs it whole now and proves it (about 23 min) |
| Kolibri lane | default, or `--no-kolibri` | on demand: its units, built at its first Load | Aleph Alpha's Kolibri-1 on vLLM, 102 GB (79 checkpoint, 23 image); `--with-kolibri` installs it whole now and proves it (about 10 min) |
| Nemotron lane | default, or `--no-nemotron` | on demand: its units, built at its first Load | NVIDIA's Nemotron 3.5 Bolt on vLLM, 51 GB (26 checkpoint and drafter, 25 image); `--with-nemotron` installs it whole now and proves it |
| Nemotron Super lane | default, or `--no-nemotron-super` | on demand: its units, built at its first Load | NVIDIA's Nemotron 3.5 Super VL on vLLM, in the Nemotron lane's image: 77 GB of checkpoint and drafter, 102 with the image when the Nemotron lane is not there; `--with-nemotron-super` installs it whole now and proves it |
| Qwen3.8 Flash-Next FP4-Local lane | default, or `--no-flash-local` | on demand: its units, built at its first Load | NVIDIA's FP4-Local build of Qwen3.8-Flash-Next on vLLM, 121 GB (102.3 checkpoint, 18.2 image, rounded up), 33 more for the copy of its n-gram table when the cache is on another disk. `--with-flash-local` installs it whole now and proves it |
| Ornith 122B lane | default, or `--no-ornith-122b` | on demand: its units, built at its first Load | Ornith AI's Ornith 1.5 122B on vLLM, in the Qwen3.8 Flash-Next FP4-Local lane's image: 78 GB of checkpoint, 96 with the image when the Qwen3.8 Flash-Next FP4-Local lane is not there; `--with-ornith-122b` installs it whole now and proves it |
| Qwen3.8 Flash-Next Unsloth GGUF lane | default, or `--no-flash-unsloth` | on demand: its units, built at its first Load | Unsloth's UD-IQ3_XXS GGUF of Qwen3.8-Flash-Next on llama.cpp, with an n-gram lookup and ggml-org's DFlash2 draft: 90 GB (85 GGUF files and draft, 4.5 image, rounded up), and 83 more for its UD-Q4_K_XL when it is loaded; `--with-flash-unsloth` installs it whole now and proves it |
| MiniMax-H3-Image lane | default, or `--no-image-h3` | on demand: its units, built at its first Load | MiniMax's image model on SGLang Diffusion (SGLang's main), up to 16.9 megapixels: 84 GB beside the video lane, whose text encoder it shares, 151 without it; `--with-image-h3` installs it whole now and proves it. Its licence, the MiniMax-H3-Image Community License, is not granted in the European Union, the United Kingdom, South Korea or the United States (its Excluded Territories: definition 5 and clause V.4 of its LICENSE). [image-h3-lane.md](image-h3-lane.md) |
| Liquid AI LFM2.5 24B-A2B lane | default, or `--no-lfm25` | on demand: its units, built at its first Load | Liquid AI's mixture of experts (24B, about 2B active) in its FP8 with its DSpark draft, on SGLang in the 27B lane's image: 26 GB beside the 27B lane, 80 without its image. `--with-lfm25` installs it whole now and proves it. [lfm25-lane.md](lfm25-lane.md) |
| Liquid AI LFM3 lane | default, or `--no-lfm3` | on demand: its units, built at its first Load | Liquid AI's LFM3 1.7B in its NVFP4, on vLLM's own nightly image: 41 GB (2 checkpoint, 39 for the image while it is pulled). `--with-lfm3` installs it whole now and proves it. [lfm3-lane.md](lfm3-lane.md) |
| Inkling 2 Mini lane | default, or `--no-inkling` | on demand: its units, built at its first Load | Thinking Machines' Inkling 2 Mini (26.4B, 3.4B active, its middle layers run three times) with the DSpark draft head of its checkpoint, on SGLang in the image its cookbook gives it: 75 GB (21 checkpoint, 54 for the image while it is pulled). `--with-inkling` installs it whole now and proves it. [inkling-lane.md](inkling-lane.md) |
| Muse Glimmer 1.5 30B lane | default, or `--no-muse-glimmer` | on demand: its units, built at its first Load | Meta Models' upstream NVFP4 target with matching DFlash-2 assistant on the Muse-enabled SGLang ARM64 image; the preflight budgets 20 GiB for weights plus 60 GiB for the image (80 GiB total, about 85.9 decimal GB), not a measured requirement. Text-only; `--with-muse-glimmer` installs it whole now and normally proves it, except on side-boot or starts-none updates. Load it in the cockpit and send a text request to verify separately. Spark throughput is measured; switching back is not yet verified. [muse-glimmer-lane.md](muse-glimmer-lane.md) |
| Qwen4 35B-A3B lane | default, or `--no-qwen4-35b` | on a new 128 GB box, installed whole and served (since v1.63.0); on a box installed before, on demand: its units, built at its first Load | Qwen's Qwen4 35B-A3B (35B, 3B active, a window of 1,048,576 tokens) in RadixArk's NVFP4 with RadixArk's DFlash2 draft, on SGLang in the image its cookbook gives it: 101 GB (48 checkpoint and draft, 53 for the image while it is pulled; 102 with dealignai's version, `QWEN4_35B_TARGET=qwen4-35b-uncensored`). `--with-qwen4-35b` installs it whole now and proves it. [qwen4-35b-lane.md](qwen4-35b-lane.md) |
| Qwen4 35B-A3B FP8 lane | default, or `--no-qwen4-35b-fp8` | on demand: its units, built at its first Load | Qwen's FP8 of Qwen4-35B-A3B with RadixArk's DFlash2 draft, on TensorFold as MiaAI-Lab's recipe builds it (recipe by MiaAI-Lab): 61 GB of checkpoint and draft, and the TensorFold image. `--with-qwen4-35b-fp8` installs it whole now and proves it. A 128 GB box only. [tensorfold-lanes.md](tensorfold-lanes.md) |
| Cyber-Frost 35B FP8 lane | default, or `--no-cyber-frost-35b` | on demand: its units, built at its first Load | Blackfrost AI's variant of Qwen4-35B-A3B, its refusals reduced (its card), never a box's default, on the same image: 62 GB of checkpoint, draft and Qwen's tokenizer. `--with-cyber-frost-35b` installs it whole now and proves it. A 128 GB box only. [tensorfold-lanes.md](tensorfold-lanes.md) |
| DeepSeek V4.1 Flash 1214 lane (beta) | default, or `--no-deepseek-v41` | on demand: its units, prepared at its first Load | DeepSeek's mixture of experts in Baekpica's hVQ pack on ds4-dfm-rs, DeepSeek's own Engram tables read from a fast internal disk, a window of 524,288 tokens, images read, never a box's default, the box its own while it serves: 322 GB. `--with-deepseek-v41` installs it whole now and proves it. A 128 GB box only. [deepseek-v41-lane.md](deepseek-v41-lane.md) |
| [Mistral 5 Nano lane](mistral-5-nano-lane.md) (preview) | default, or `--no-mistral-5-nano` | on demand, or `--with-mistral-5-nano` for immediate setup | Text and images on a 128 GB Spark. Alzeo builds the runtime locally from a pinned GB10 binary and fetches the Mistral checkpoint separately. |
| Embeddings lane | default, or `--no-embeddings` | on demand: its units, its model fetched at its first Load | Perplexity's pplx-embed-v1-0.6b on the CPU, beside whichever lane serves, in the 27B lane's image: 2.4 GB beside the 27B lane, 57 without its image. `--with-embeddings` installs it whole now and proves it. [embed-lane.md](embed-lane.md) |
| Mistral Multimodal Embed 1B lane (Clipstral) | default, or `--no-clipstral` | on demand: its units, its model fetched at its first Load | Mistral's embeddings of texts and images in one space, on the CPU, beside most lanes, in the 27B lane's image: 2.5 GB beside the 27B lane, 57 without its image. `--with-clipstral` installs it whole now and proves it. [clipstral-lane.md](clipstral-lane.md) |
| OvisOCR3 lane | default, or `--no-ocr` | on demand: its units, its model and its PDF reader fetched at its first Load | ATH-MaaS's OvisOCR3 reading PDFs, scans and photos as text, tables and formulas, on the GPU beside the lane that serves when the box holds both, in its turn otherwise, with a share of the memory of its own, in SGLang's image: 2 GB beside the 27B lane, 56 without its image. `--with-ocr` installs it whole now and proves it. [ocr-lane.md](ocr-lane.md) |
| Speech lane | default, or `--no-speech` | installed whole, stopped | Qwen3-ASR and Kokoro on the CPU, behind OpenAI-style audio routes on `127.0.0.1:30024`: 2 GB, no GPU memory, beside whichever lane serves but the DeepSeek V4.1 Flash 1214 lane, which takes the box alone. Start it from the cockpit's Speech card or with `systemctl`; `--with-speech` proves it again. [speech-lane.md](speech-lane.md) |
| opencode integration | default, or `--no-opencode` | on | on = ready config + `oc` launcher + default model following every switch; off = the managed Agent stops and stays off at boot. Finish active turns before disabling. Saved sessions, your personal config and custom services stay in place. `--no-service` leaves systemd alone and defers Web shutdown to the next service install. `--with-opencode` turns it back on. OpenCode 2 since v1.56.0 (2.5.1 since v1.67.0), `--opencode 1` for the 1.x pin (remembered) |
| Ports | `PORT=`, `PROXY_PORT=` | 30000, 30001 | agent clients use the proxy port |
| Storage | `HF_CACHE=`, `PLE_DIR=`, `FLASH_LOCAL_PLE_DIR=` | `~/.cache/huggingface`, `~/flashnext-ple`, `~/flash-local-ple` when the cache is on another disk | checkpoints, the 52 GB flash PLE backing file, and the copies of the Qwen3.8 Flash-Next FP4-Local lane's n-gram table (32 GB, none with `none`, which reads it where the cache is), and each choice holds for the runs after |
| Clone location | `DIR=` (one-liner only) | `~/dgx-spark-qwen38` | must be a clone of this repo, on `stable` or `main` |
| Cockpit dashboard | default, or `--no-cockpit` | installed and enabled; on the tailnet address when the box has one, and on the box's own loopback | installed by `install.sh` since v1.12, and its URL is the last thing the installer prints. `DASH_PORT=`/`DASH_BIND=` on `dashboard/install-dashboard.sh` change port and bind; a re-run keeps them. Installs a sudoers allowlist, see [the cockpit tour](cockpit.md) |
| Agent view (opencode in the cockpit) | default (the installer puts the pinned opencode in place when there is none, 2.5.1 since v1.67.0, see [opencode.md](opencode.md)), or `--no-cockpit` | installed with the cockpit; relay on the tailnet address and the box's own loopback | skipped with a note when opencode is missing, which costs one view and never the install; `dashboard/install-agent.sh` with `AGENT_PORT=`, `AGENT_BIND=`, `OPENCODE_PORT=` to retune. opencode itself stays on loopback, see [the Agent view](cockpit.md) |

Combinations that make sense:

```bash
# one-liner forms (variables on the bash side, flags after "bash -s --")
curl -fsSL https://get.alzeo.ai | bash                                  # a new 128 GB box: Qwen4 35B-A3B serving, opencode, cockpit; every other lane prepared at its first Load (a box installed before keeps the lane it serves)
curl -fsSL https://get.alzeo.ai | bash -s -- --all-weights              # the whole box now, every lane built and proved (about 2057 GB of disk, as ./install.sh --help counts it)
curl -fsSL https://get.alzeo.ai | bash -s -- --no-flash --no-video --no-kolibri --no-nemotron --no-nemotron-super --no-flash-local --no-ornith-122b --no-flash-unsloth --no-image-h3 --no-transcribe --no-lfm25 --no-lfm3 --no-inkling --no-qwen4-35b --no-embeddings --no-clipstral --no-ocr   # a smaller disk: the 27B, images and the 2 GB speech lane, on each run that passes them
curl -fsSL https://get.alzeo.ai | CONTEXT_MODE=native bash              # the 262144 window instead
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=flash bash               # Qwen3.8 Flash-Next lane (service only)
curl -fsSL https://get.alzeo.ai | bash -s -- --no-opencode              # API only, no opencode files
curl -fsSL https://get.alzeo.ai | bash -s -- --no-cockpit               # engine and proxy only, no web UI
curl -fsSL https://get.alzeo.ai | MODEL_CHOICE=uncensored bash           # Qwen3.8 27B abliterated NVFP4, 1M context
# clone forms
./install.sh --no-service && ./lanes/run.sh                    # no systemd, foreground, Ctrl+C stops it (128 GB box)
CONTEXT_MODE=native ./install.sh                         # the 262144 window on a 1M box
./install.sh --with-opencode                             # turn the opencode integration back on
# change model later, no reinstall (then stop/start the units it prints; a lane installed on demand is built once first: ./lanes/prepare-lane.sh <lane>)
./switch-model.sh stock
./switch-model.sh uncensored
./switch-model.sh flash
```

Re-running the installer (upgrades included) remembers what you chose: the installed model, the context mode, the port, the HF cache, and the opencode and cockpit on/off choices, which every run says. Pass the variable or flag again only to change something. A lane left out with `--no-<lane>` is left out of that run only: pass the flag on every run to keep it out, since a lane left out and forgotten was left behind by every update after it. Since v1.36.0 a value that only an older release's default put on the box, and that nothing records as your choice (the engine on every interface before v1.17.0, the native window before v1.12.1, the flash lane's context tier before v1.19.0, the BF16 drafter before v1.9.0, OpenCode 1.x before v1.56.0), moves to today's default instead. Every run lists both, what moves and what stays, before its first step, `./install.sh --plan` prints that list and changes nothing, and the cockpit says in orange what the next update moves (your own choices are listed in Settings, with no alert). `./install.sh --recommended` gives the box what a new one gets instead, your choices included, its port, HF cache and PLE folder kept (`--plan --recommended` lists what it moves). It restarts the engine only when something the engine reads changed since it started (its unit, image, chat template, checkpoint config, API key): an update that touches only the cockpit, the proxy or opencode keeps it serving, and `RESTART_ENGINE=1 ./install.sh` forces a restart. The same holds for the services around it since v1.18.7: the proxy, the cockpit and opencode-web restart only when what they run or read changed (the proxy also follows an engine restart), so a run that changes nothing cuts no request in flight and no turn of the Agent view. `./uninstall.sh --list` shows everything the repo put on the box before removing anything.

[Back to the documentation index](README.md)
