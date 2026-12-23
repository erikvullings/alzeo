# The Qwen text lanes: nine targets, and switching between them

The 27B lane and the flash lane serve the Qwen3.8 family: six targets on the 27B, three on the flash, chosen at install with `MODEL_CHOICE` and switched later with `./switch-model.sh` or the cockpit's Load. This page holds every target, its checkpoint and revision, why each was chosen or left out, and how a switch works. The flash lane's own page is [flash-lane.md](flash-lane.md); how the two lanes stand against upstream SGLang is [upstream.md](upstream.md).

## The nine targets at a glance

The two Qwen text lanes come with **nine switchable targets**, and speculation costs **no quality** on any of them (NVFP4 is the quantization floor, Qwen's own FP8 is available above it; every speculative path is lossless by construction). Since v1.8 the flash lane serves an **official SGLang image** for this hardware with nothing added, serves **8 concurrent requests** by default where it used to serve one (since v1.19; opencode keeps a 205,000-token window on it since v1.20.3, and eight sessions that outgrow the pool queue rather than fail; `FLASH_TIER=context` keeps 4, so fewer sessions share the pool), and got **14 to 25% of its decode back from one flag** (`--speculative-token-map`, see below):

| target | model | engine | headline (measured here) |
|---|---|---|---|
| `stock` (default) | Qwen3.8 27B NVFP4 · RadixArk | SGLang 1.0.0 + DFlash2 | **74.1 and 77.4 tok/s** greedy median under a 2,000 MHz clock cap, where v0.5.22 made 64.4 and 67.7; 120.2 and 155.6 tok/s at 4 and 8 requests on 1,024-token prompts, 31 % and 23 % more than v0.5.22 (2026-12-02), 1M context by default |
| `uncensored` | Qwen3.8 27B abliterated NVFP4 · edp1096 | SGLang 1.0.0 + DFlash2 | same speed and serving path as `stock` |
| `fp8` | Qwen3.8 27B FP8 · Qwen, Qwen's own release | SGLang 1.0.0 + DFlash2 | the quantization reference: 108 tok/s aggregate at 8 streams, ~92K less KV pool |
| `uncensored-fp8` | Qwen3.8 27B abliterated FP8 · edp1096 | SGLang 1.0.0 + DFlash2 | same serving path and same cost as `fp8` |
| `arete` | Arete 27B NVFP4 · atakans, Nous Research's fine-tune of the 27B | SGLang 1.0.0 + DFlash2 | the serving path of `stock`: 69 to 72 tok/s alone, GSM8K 99.2% (2026-11-14) |
| `daisyrose` | DaisyRose 27B NVFP4 · RadixArk, RadixArk's RL-only fine-tune of the 27B | SGLang 1.0.0 + DFlash2 | the serving path of `stock`: 55.5 tok/s decode median against 60.6 for `stock` under the same 2,000 MHz clock cap, the 8 clients and the prefix cache proven (2026-11-20) |
| `flash` (default of its lane) | **Qwen3.8 Flash-Next NVFP4 · RadixArk**, a 176B hybrid MoE | SGLang nightly 53295c6 + NEXTN | **47.9 tok/s on code, 47.1 on math, 29-31 on prose, 27.0 ms/tok on an agent loop (all at the `context` tier), prefix caching, vision**, 262K on ONE box |
| `flash-uncensored` | Qwen3.8 Flash-Next abliterated NVFP4 · dealignai, the **abliterated** build of that same tree | SGLang nightly 53295c6 + NEXTN | 205 of 206 shards identical in size to `flash`, so the same flags: 45-46 on code, **0 refusals of 5** |
| `flash-nvda` | Qwen3.8 Flash-Next NVFP4 · NVIDIA, the same 176B from NVIDIA's mixed-precision export | SGLang nightly 53295c6 + NEXTN | same N-gram table byte for byte, its own expert calibration: ties `flash` on every quality probe, with a KV pool about 9% smaller |

## Their checkpoints, revisions and units

| choice | version, as the cockpit names it | checkpoint | revision | engine, unit |
|---|---|---|---|---|
| `stock` (default) | Qwen3.8 27B NVFP4 · RadixArk | `RadixArk/Qwen3.8-27B-NVFP4` | `52d1adc` | SGLang 1.0.0, `qwen38-sglang` |
| `uncensored` | Qwen3.8 27B abliterated NVFP4 · edp1096 | `edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4` | `21565d3` | SGLang 1.0.0, `qwen38-sglang` |
| `fp8` | Qwen3.8 27B FP8 · Qwen | `Qwen/Qwen3.8-27B-FP8` | `017b9c7` | SGLang 1.0.0, `qwen38-sglang` |
| `uncensored-fp8` | Qwen3.8 27B abliterated FP8 · edp1096 | `edp1096/Huihui-Qwen3.8-27B-abliterated-FP8` | `603028a` | SGLang 1.0.0, `qwen38-sglang` |
| `arete` | Arete 27B NVFP4 · atakans | `atakans/Arete-27B-NVFP4` | `50235ef` | SGLang 1.0.0, `qwen38-sglang` |
| `daisyrose` | DaisyRose 27B NVFP4 · RadixArk | `RadixArk/DaisyRose-27B-NVFP4` | `c4d85c5` | SGLang 1.0.0, `qwen38-sglang` |
| `flash` | Qwen3.8 Flash-Next NVFP4 · RadixArk | `RadixArk/Qwen3.8-Flash-Next-NVFP4` | `7b71922` | SGLang nightly 53295c6, `qwen38-flash` |
| `flash-uncensored` | Qwen3.8 Flash-Next abliterated NVFP4 · dealignai | `dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` | `be794b9` | SGLang nightly 53295c6, `qwen38-flash` |
| `flash-nvda` | Qwen3.8 Flash-Next NVFP4 · NVIDIA | `nvidia/Qwen3.8-Flash-Next-NVFP4` | `fc694b5` | SGLang nightly 53295c6, `qwen38-flash` |

The ids in the first column are what `MODEL_CHOICE`, `./switch-model.sh` and the cockpit's API take; they did not change
when the cockpit took the official names (v1.45.0).

`./switch-model.sh` also takes `image`, `image-turbo`, `video`, `kolibri`, `kolibri-nvfp4`, `nemotron`, `nemotron-super`, `flash-local`, `ornith-122b`, `flash-unsloth`, `flash-unsloth-iq3`, `image-h3`, `transcribe`, `lfm25`, `lfm3`, `inkling`, `qwen4-35b` and `qwen4-35b-uncensored`: each lane's page says what it serves ([the documentation index](README.md) lists them).

### `flash-uncensored`: the abliterated build of the flash tree

`flash-uncensored` is the abliterated build of the tree this lane already
serves, and it was chosen on evidence rather than on downloads: of the
abliterated Flash-Next exports published for this architecture, this one has
**206 shards with the same names as RadixArk's export and 205 of them
byte-identical in size**, the same index, the same `hf_quant_config` and the same
chat template. It is an abliteration OF what this lane serves, so every serving
flag transfers unchanged, MTP and the vision tower included. Validated here:
boot 10 min 40 s, KV pool 473,664 tokens, decode 45.4-46.4 tok/s on code,
canaries 4/4, needle 1/1 exact at 120K, prefix caching x5.9, and **0 refusals out
of 5** deliberately blunt probes, which is the point of the variant. Safety
refusals are removed, which moves the guardrails onto you: filtering, human
review and access control are yours to supply, and the proxy in front of the
lane listens on every interface by default, with the API key as its only gate
(`PROXY_BIND=127.0.0.1` keeps it on the box).
Two alternatives were rejected for stated reasons, both worth knowing if you go
looking: `orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4` is a different
packaging (18 shards, 170.9 GiB, no `hf_quant_config`, a separate
`model-mtp.safetensors`), and the Mia/Keys splice cannot be served here at all,
because it is built on the vLLM tree
(`Qwen3_8FlashNextForConditionalGeneration`, `model_type qwen3_8_flash_next`)
while SGLang registers only `Qwen4ExpForConditionalGeneration`, with zero
mentions of the other name anywhere in the image.

### `flash-nvda`: NVIDIA's mixed-precision export

`flash-nvda` is NVIDIA's own ModelOpt **MIXED_PRECISION** export of the same
176B model: NVFP4 routed experts, an FP8 N-gram table and FP8 block-scaled MTP
experts, ~124 GiB. Same lane, same tiers, one difference that matters and two
flags that carry it: its MTP draft is fp8 rather than BF16, which leaves a much
larger KV pool at identical pins (upstream measured 174K tokens against 93K on
the cookbook's 8-request cell). It is served with **no `--quantization`**, because
it resolves to `modelopt_mixed` on its own, and with **`--moe-runner-backend
flashinfer_cutlass`** pinned, because the mixed-precision auto-default picks
`flashinfer_trtllm` on GB10 and the NVFP4 MoE method rejects it at autotune.
`./switch-model.sh flash-nvda` rewrites the model path, the revision and that
flag pair together. The two exports were measured against each other probe for
probe on 2026-09-18 (BENCHMARKS.md, "RadixArk against NVIDIA, head to head"):
their N-gram tables are the same bytes, their expert calibrations are not, and
they tie on GSM8K, MMLU, HumanEval and tool calling inside the sampling noise.
The lane keeps `flash` as its default on the one measurement that is outside
that noise, and it is the one the sentence above would not predict: a KV pool
9.6% larger on the means of eleven boots that day, non-overlapping ranges. The
174K against 93K that upstream credits to the fp8 draft was measured on a lane
without `--speculative-token-map`; this one has it, and it removes the very
disadvantage that comparison rewards. It needs the mixed-precision loader of
[SGLang pull request #38121](https://github.com/sgl-project/sglang/pull/38121), which is in the
image this repo pins.

It is also the one target whose download needs an exception. Its N-gram table
ships as a **single 53.7 GB file**, over the 50 GB ceiling the Hub's classic CDN
enforces (`MAX_HTTP_DOWNLOAD_SIZE`), and this repo pins itself to that CDN
because the Xet backend stalled at 0-8 MB/s during the release campaign where
the CDN moved 89 MB/s. Until v1.14.1 the two facts met badly: this target could
not be fetched at all. The CDN refused the file, the resume loop retried it four
times, and the run stopped on a failure naming four causes that were all the
wrong one, over a traceback that did name `hf_xet` (seen 2026-09-18, cache left
holding 74 GB of the 124). Both downloaders now answer that one refusal by
retrying the repo that hit it with Xet, then turning Xet back off, so this
target installs with the same command as the other eight.

### `uncensored`: the abliterated 27B

The `uncensored` target, Qwen3.8 27B abliterated NVFP4 · edp1096, is huihui-ai's abliteration of Qwen3.8 27B
re-quantized with the identical RadixArk modelopt NVFP4 recipe (verified: same
`text_config`, same mixed 8-bit attention / 4-bit MLP quant groups, same
chat template, MTP + vision intact, ~22 GB). It refuses the least while keeping
the serving path of RadixArk's NVFP4 build.

### `arete`: Nous Research's fine-tune

The `arete` target, Arete 27B NVFP4 · atakans, is
[Arete 27B](https://huggingface.co/NousResearch/Arete-27B), Nous Research's fine-tune of
Qwen3.8 27B (Apache-2.0), in [atakans's NVFP4](https://huggingface.co/atakans/Arete-27B-NVFP4)
(ModelOpt 0.48.0 with NVIDIA's recipe for the 27B: NVFP4 MLP, FP8 attention, 21.1 GB, no MTP
layer). The architecture and the chat template are the 27B's, so it takes the lane's unit, image
and DFlash2 draft as they are. Its checkpoint declares no KV cache, and SGLang would give it a
bf16 one and about half the pool: its switch (and `MODEL_CHOICE=arete ./install.sh`) writes the
declaration RadixArk's NVFP4 carries into its cached config with `patch-kv.py`, after the YaRN
step, rather than pass `--kv-cache-dtype fp8_e4m3`, which would put the draft's cache in fp8 too.
Measured on the reference box on 2026-11-14 under the lane's own unit, against Nous's BF16 and
veladan's NVFP4 of the same model: a KL divergence of 0.030 to the BF16 over 30 texts, GSM8K
99.2% on 250 questions, MMLU 88.0% on 500, HumanEval 96.3%, 69 to 72 tok/s alone on `bench.sh`'s
code and reasoning prompts, the needle exact at 120,000 and 300,000 tokens, and a pool of
905,941 and 902,974 tokens on its two boots, its target's cache in fp8 and its draft's in bf16,
as `stock` serves them.

### `daisyrose`: RadixArk's RL-only fine-tune

The `daisyrose` target, DaisyRose 27B NVFP4 · RadixArk, is
[DaisyRose 27B](https://huggingface.co/RadixArk/DaisyRose-27B), RadixArk's
reinforcement-learning-only fine-tune of Qwen3.8 27B (Apache-2.0; no SFT, no
distillation), in [its own NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4):
RadixArk's recipe for the 27B, layer for layer the one of
`RadixArk/Qwen3.8-27B-NVFP4` (MIXED_PRECISION, 401 layers: 208 FP8 and 193 NVFP4,
21.95 GB), with the same architecture, its tokenizer files and chat template byte for
byte (its tokenizer_config marks nine more tokens special, none of the think or tool tags:
the same text encodes and decodes the same), and its config loads with the lane image's
transformers 5.19.0, so it
takes the lane's unit, image and DFlash2 draft as they are. Its checkpoint declares no
KV cache either: its switch (and `MODEL_CHOICE=daisyrose ./install.sh`) writes the
declaration RadixArk's NVFP4 carries into its cached config with `patch-kv.py`, after
the YaRN step, as for `arete`. Nothing is measured on the reference box yet. RadixArk
publishes, at xhigh reasoning and temperature 1.0: Terminal-Bench 2.1 at 75.5 against
73.0 for Qwen3.8-27B, Terminal-Bench 4.1 at 12.0 against 5.6, SWE Bench Pro v2 at 94.7
against 91.3, GPQA Diamond at 90.7 against 89.2; several of the Qwen3.8-27B scores come
from model cards or an article, not a paired run.

### NVIDIA's own 27B NVFP4 export, and why it is not a tenth target

**NVIDIA published its own 27B NVFP4 export on 2026-09-08**
([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)), and it
is not a new option here, for a reason worth writing down. Its quantization map is the
**same one this repo already serves**, layer for layer: 401 quantized layers, NVFP4
group-16 on the 64 MLP triplets and on `lm_head`, FP8 on all 48 linear-attention and 16
self-attention projections, `mtp*` excluded, and the three shards match the RadixArk
export **byte for byte in size** (9,965,652,544 / 9,985,757,064 / 1,970,287,672; the
weights themselves differ, as two calibrations do). One field differs and it is the one
that costs something: RadixArk declares `kv_cache_quant_algo: FP8`, NVIDIA's declares
`null`, so SGLang's `--kv-cache-dtype auto` gives it a **bf16 KV cache and about half the
pool** unless you pass `--kv-cache-dtype fp8_e4m3` yourself, which is what NVIDIA's own
card tells you to do (and what this repo already does for the FP8 pair). Two things on
that card are worth knowing: it says the checkpoint was produced with **modelopt v0.48.0**
while the checkpoint's own `hf_quant_config.json` names `0.47.0.dev80+g913f5e224`, and its
accuracy table, measured by NVIDIA on GB300 under vLLM, prices this recipe against BF16 at
**GPQA Diamond 88.01 against 88.92, Terminal-Bench 74.02 against 75.56, IFBench 78.93
against 80.07, MMMU-Pro 74.86 against 75.14**, with **AA-LCR 73.38 against 72.63** and
**SciCode 48.41 against 47.93** landing the other way. That is the size of the NVFP4
question on this model, from the people who quantized it. Adding a tenth target for a
recipe-identical export would cost 22 GB and a validation cycle for, at best, a tie: say
so in an issue if you want it, the switch surface has room.

### The FP8 pair

The FP8 pair is Qwen's own release and huihui-ai's abliteration of it in the
same format. SGLang reads the weight scheme from the checkpoint's config, but
one flag does change: **the FP8 targets are served with `--kv-cache-dtype
fp8_e4m3`**. The whole 27B lane runs an fp8 KV cache; the NVFP4 checkpoints
carry their own KV scales so SGLang picks it up on its own, while Qwen's FP8
release does not and would otherwise fall back to a bf16 KV cache costing about
half the pool (measured on the same 1m unit: 771,139 tokens with the flag,
382,706 without). `install.sh` and `run.sh` add it for these two targets only.
Arete's and DaisyRose's NVFP4 declare none either, and get RadixArk's declaration in
their config instead (above).

The [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)
states the mechanism directly: "Both NVFP4 checkpoints declare
`kv_cache_quant_algo: FP8`; SGLang's default `--kv-cache-dtype auto` honors it,
so the KV pool runs in fp8_e4m3 with the checkpoint's calibration scales
automatically." Qwen's FP8 release carries no such declaration, which is why it
is the one target that has to ask. The cookbook also prices the difference at
32.8 KB per token in fp8 against 65.5 KB in bf16, exactly the factor of two this
box measures between a flagged and an unflagged FP8 pool. Take it when you want the quantization question off the table, and know
what it costs: the weights are **30.9 GB against 21.9 GB** for NVFP4, SGLang takes
that out of the KV pool: the same 1m unit measures **863,398 tokens on NVFP4 and
771,139 on FP8**, about 92,000 fewer, and decode is bandwidth bound on GB10 so it
is also slower (**108 tok/s aggregate at
8 streams** against 135-148 for the NVFP4 default). The abliterated FP8 was
checked against Qwen's official FP8 file by file before pinning: 66 weight names
in common and not one shared hash, so the abliteration is real and not a rename,
and `lm_head` is left out of the quantization, which is what keeps an FP8
checkpoint loadable by SGLang.

Two honest gaps on the FP8 pair, still open: it does not yet carry a full
`./bench/bench-matrix.sh` run the way the other three targets do (the 108 tok/s figure
is a single aggregate probe), and **the memory ceiling of FP8 combined with
`CONTEXT_MODE=1m` is not measured**. The "27B lane measured flat at 100K, 200K
and 300K" result (BENCHMARKS.md, "Host memory vs prompt length on the flash lane") was measured on NVFP4, and FP8
puts about 10 GB more in residence. Until that curve exists, run the FP8 pair at
native context, or watch host `MemAvailable` if you run it at 1M.

## Switching between them

The flash target is Qwen3.8-Flash-Next (Qwen4-generation preview: 176B hybrid
MoE, 6B active, QSA sparse attention, multimodal) in RadixArk's NVFP4, served
by SGLang with the model's own NEXTN/MTP speculative head and a working radix
(prefix) cache. The seventeen text units publish the same port and are never enabled
together: switching targets flips which unit starts at boot, the API surface
and the keepalive proxy stay put.

- Fresh install: `MODEL_CHOICE=uncensored ./install.sh` or
  `MODEL_CHOICE=flash ./install.sh` (one-liner: `curl -fsSL https://get.alzeo.ai |
  MODEL_CHOICE=flash bash`). Upgrades keep the installed choice.
- Existing install, within the 27B lane (`stock`, `uncensored`, `fp8`,
  `uncensored-fp8`, `arete`, `daisyrose`, in any direction): `./switch-model.sh uncensored` (or
  `stock`, `fp8`, `uncensored-fp8`, `arete`, `daisyrose`), as many times as you like. It downloads the
  checkpoint (cached after the first time), applies the 1M YaRN config patch if
  the installed unit uses `--context-length 1010000` (and, for `arete` and `daisyrose`, the fp8 KV
  cache declaration their checkpoints lack), regenerates the patched
  chat template from the target's own snapshot, rewrites the `--model-path`,
  `--revision` and KV cache lines of `/etc/systemd/system/qwen38-sglang.service`
  and daemon-reloads.
- Existing install, across lanes (`flash` ↔ any 27B target): each stack is
  prepared once (a plain run installs the other text lane's units, and its first
  Load from the cockpit, or `./lanes/prepare-lane.sh flash` / `27b`, downloads its
  image and checkpoint); after that `./switch-model.sh flash` /
  `./switch-model.sh stock` is surgical too: it re-verifies the checkpoint,
  regenerates the target's template, flips which unit is enabled at boot, and
  points the opencode default model at the target.
- `switch-model.sh` never starts, stops or restarts an engine: every switch takes
  effect on the next restart or reboot, and the script prints the exact stop/start
  commands for the engine pair it just queued. It restarts opencode-web when the
  limits it reads change (across lanes), and nothing else: the proxy's one-prompt
  ceiling follows the lane that serves by itself since v1.18.7 (until then the
  switch moved it, with a proxy restart, while the old lane still served).
- Speculation stays lossless with every target (DFlash2 drafts and MTP drafts
  are verified against the target model); only acceptance rates vary.

[Back to the documentation index](README.md)
