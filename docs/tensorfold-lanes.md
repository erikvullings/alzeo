# The TensorFold lanes (beta): Qwen4 35B-A3B FP8 and Cyber-Frost 35B FP8

Both lanes are in beta: optional, never a box's default, measured for their speed, their prefix cache, their memory and
the real clients, not for their quality.

<p><img src="https://avatars.githubusercontent.com/u/83042094?v=4" width="48" height="48" alt="MiaAI-Lab" align="left"> <b>Recipe by MiaAI-Lab.</b>
Both lanes run TensorFold as <a href="https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark">MiaAI-Lab's Qwen4-35B-FP8-DGX-Spark</a>
builds it, with all but two of that recipe's engine settings, which Alzeo changed (said below; <a href="https://mia-ai.net">mia-ai.net</a>,
Apache-2.0). The work of measuring, tuning and writing the kernels these lanes serve with is theirs; Alzeo packages it as
a lane like the others.</p>

Two optional text lanes since v1.65.0, on one engine image, each installed at its first **Load** from the cockpit (or
`./switch-model.sh <lane>`, or `./install.sh --with-<lane>`), on the same port and behind the same proxy and key as the
other text lanes. Neither is the lane of a new box, and a 64 GB DGX Spark is not offered them (their memory was measured
on a 128 GB box only).

| Lane | Model it serves (`model` in a request) | Checkpoint, at its pinned revision | Draft |
|---|---|---|---|
| `qwen4-35b-fp8` | `qwen4-35b-a3b-fp8` | Qwen's own FP8 of Qwen4-35B-A3B, [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `aeea6b31` | RadixArk's DFlash2, [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b21` |
| `cyber-frost-35b` | `cyber-frost-35b-fp8` | Blackfrost AI's [Cyber-Frost-35B-FP8](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) @ `dd99f578`, a modification of Qwen4-35B-A3B, with Qwen's tokenizer and chat template of Qwen4-35B-A3B-FP8 | its own DFlash2, [Blackfrost-AI/Cyber-Frost-35B-DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) @ `25e32e51` |

Qwen4-35B-A3B is a mixture of experts of 35B parameters with 3B active per token: text and images in, text out. The
Qwen4 35B-A3B lane on SGLang ([qwen4-35b-lane.md](qwen4-35b-lane.md)) serves RadixArk's NVFP4 of the same model; these
two serve FP8 weights on another engine.

## Cyber-Frost 35B FP8: what its card says

A variant, never a box's default, listed last everywhere. In its card's words (Release Scope and Safety Disclosure, at the
pinned revision), it is published "for authorized cybersecurity research, defensive engineering, vulnerability analysis,
and red/purple-team workflows". Its refusals were reduced on purpose: of the card's 443 prompts it refused 109 (24.60 %),
where stock Qwen4-35B-A3B refused 352, and the card gives a refusal of about 28 to 38 % on AdvBench and StrongREJECT. Its
release red-line holdout "was explicitly waived by the operator for this open community release", and the card asks to
"Deploy with appropriate application-level policy controls where strict organizational guardrails are required." The
cockpit's note on its card says the same.

## TensorFold, and MiaAI-Lab's recipe

[TensorFold](https://github.com/ashhart/TensorFold) is an inference engine written in Zig and CUDA (Apache-2.0). MiaAI-Lab's
repository carries TensorFold's source with their changes for this model on the DGX Spark (their README: custom kernels
for `sm_121`, DFlash2 drafting, a window of 524,288 tokens for each of 16 requests with the KV cache in FP8) and builds
it into an image from `TensorFold/Dockerfile.source`. The engine says version 1.3.8 (its `build.zig.zon`).

The lanes run that image, built at the recipe's commit `9d5ad0d9143afea23876a37e557eddc2b4670fc4` and published unchanged
as `ghcr.io/hasso5703/tensorfold-miaai`, pinned by its digest in one place, `lanes/tensorfold-lane.sh`
(`TENSORFOLD_IMAGE`). Until that digest is set, the installers stop before they pull anything and say why.

### Build the image yourself

From MiaAI-Lab's source, at the commit the lanes pin, as their `scripts/rebuild.sh` builds it on a clean box:

```bash
git clone https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark
cd Qwen4-35B-FP8-DGX-Spark
git checkout 9d5ad0d9143afea23876a37e557eddc2b4670fc4
docker build -t tensorfold-miaai:9d5ad0d -f TensorFold/Dockerfile.source TensorFold
```

The build compiles TensorFold in `nvidia/cuda:13.0.2-devel-ubuntu24.04` and puts it in `nvidia/cuda:13.0.2-base-ubuntu24.04`
with cuBLAS and NCCL. The lanes pull their image by its digest: to serve your own build, push it to a registry you control
and set `TENSORFOLD_IMAGE` in `lanes/tensorfold-lane.sh` to its `name@sha256:` digest.

## What the unit runs

Our unit, the recipe's engine settings, none of the recipe's `start.sh`: `systemd/qwen38-qwen4-35b-fp8.service.template`
and `systemd/qwen38-cyber-frost-35b.service.template`, each line said in its comments.

- `tensorfold-native serve <model> --name <served> --context 524288 --kv-cache fp8 --parallel 16 --drafter <draft>
  --prompt-cache-gib 16 --thinking --vision --vision-max-images 20 --max-tokens 8192`, with
  `--instruct-sampling temperature=0.7,top_p=0.8,top_k=20` on the Qwen4 35B-A3B FP8 lane, and the recipe's `TF_FLASHNEXT_*` values, `TENSORFOLD_PREFILL_SHARE=0.68` and
  `TENSORFOLD_MEMORY_RESERVE_GIB=2` (its `scripts/config.sh`). `--max-tokens` is the length of an answer whose request
  names none: a client that asks for more gets it, up to the window.
- On `127.0.0.1:30000` behind the proxy, under a memory cap of 110 GB (`--memory 110g`), as the box's user.
- The key from `~/.config/qwen38/api-key`, mounted read-only and named with `--api-key-file`: in no command line and in no
  environment. TensorFold asks it on every API route (its `/health` answers without it).
- `engine-preflight.sh` before the start, as for every engine; `tensorfold-files.sh` at the head of the start checks the
  lane's files, and a unit that lacks them stays failed (exit 78) with what is missing and the command that brings it back.

### Where the units depart from the recipe

Two settings depart from the recipe's, on both lanes:
- **The sampling** of a request that sets none is the model's own in each mode, not the recipe's temperature 0.6
  (issue #98). With the reasoning: the checkpoint's `generation_config.json`, temperature 1.0, top_p 0.95, top_k 20 (the
  thinking set of Qwen4's card and Cyber-Frost's), which TensorFold applies when the unit gives no `--temperature`,
  `--top-p` or `--top-k` (such a flag sets both modes). Without it, on the Qwen4 35B-A3B FP8 lane: Qwen's card's set,
  temperature 0.7, top_p 0.8, top_k 20, by `--instruct-sampling`, but its presence_penalty 1.5, which TensorFold does not
  apply. Cyber-Frost's card gives no set without the reasoning, so its one set serves both modes. On the public
  reproduction of a thinking loop (Qwen/Qwen4-35B-A3B discussion 132), 400 completions an arm, six repeats in a row fell
  from 190 at 0.6 to 86 at 1.0. It costs some speed on one stream, where the draft is accepted a little less often:
  with the reasoning on, the GPU clock capped at 2,000 MHz, the median of five runs went from 56.3 to 52.5 tok/s on
  prose (6.7 % less), 6.0 % less on code and 11.0 % less on arithmetic (121.3 to 107.9 tok/s), and from 203.0 to
  201.9 tok/s in all at 16 streams. The greedy measurements below are not affected.
- **At most 20 images in a request**, not 50: the most at which every image fits its share (issue #102). TensorFold
  shares 4,096 visual tokens between a request's images, and its CUDA path takes no more. Qwen's processor grows a small
  image to at least 65,536 pixels (64 to 128 tokens) and makes no side shorter than 32 pixels, so a strip up to 200
  times as long as high takes more than a share under 198 tokens, and the request is then refused as "the image
  processor exceeded the per-image visual-token budget", which no client takes for a limit on images: a conversation
  that keeps its images stays refused. At 20 a share is 204 tokens and every image fits. Past 20, TensorFold refuses
  the request as "a request may hold at most 20 images", and the proxy (v6.74) acts first, on the chat, messages and
  responses routes, with or without /v1: a conversation keeps its latest images, from the newest back, within the 20 and
  the 20 MiB TensorFold takes in one request, and from the first that does not fit, its earlier images are said in words
  in their place; an image past 10 MiB, which TensorFold refuses alone, is said in words alone, and the older ones that
  fit stay. The current turn's images are no exception: a turn of more than 20 keeps its 20 latest, and the model is
  told in each place what was left out and why, so that it can say so. OpenCode 2 would trim its own on that refusal;
  Claude Code, OpenCode 1 and an SDK keep theirs, and stayed refused at every turn without the proxy. A responses
  conversation chained by `previous_response_id` keeps its earlier turns on the engine, where the proxy does not see
  them: past 20 images in all, it is refused at every turn until it starts anew or sends its history itself. Ordinary
  screenshots fitted up to 50 before (a share of 81 tokens each): such a conversation now reads its 20 latest images,
  each with more tokens.
  TensorFold shares its visual tokens between a request's images, so a turn that brings another image computes its
  prompt again from its first image, with the proxy or without it.

### The files, and nothing written in the cache

The installer fetches every file the engine reads, each pinned by its digest in the installer (`gguf-fetch.py`: the image
has no Python), into the Hugging Face cache. It then makes the lane's view, `~/.config/qwen38/<lane>-view/`: a folder of
links for the model and one for the draft, each link to its file's real path in the cache, with Qwen's
`tokenizer-compat/tokenizer.json` and `chat_template.jinja` at the names TensorFold reads. The unit mounts the view, the
folders the links point into and the cache, all read-only: the engine writes nothing in the cache.

## How the proxy and the clients meet it

- The proxy knows TensorFold by its `/v1/models` (`owned_by: "tensorfold"`). It reads the page pool from its `/metrics`
  (`tensorfold:kv_pool_capacity_tokens`), counts a long prompt with its `/tokenize`, and stops a request a client leaves
  by closing the stream, which TensorFold cancels. It asks no `/server_info`, which TensorFold does not have.
- Reasoning: Qwen's chat template for Qwen4 takes `xhigh`, `high`, `low` or off. TensorFold takes a `reasoning_effort` of
  `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` and refuses any other, `off` among them. The proxy sends
  each client's level as one TensorFold takes, off as `none` with the reasoning turned off, for both lanes. The sampling
  is the unit's (the models' own) for a request that sets none.
- System One is not offered on these lanes: it writes Qwen3.8's chat format.
- opencode: a provider for each lane with four variants (`high` first, `off` sent as `none`, `low`, `xhigh`), images
  attached, and limits of 368,000 tokens of context and 131,072 of output, which fit a window of 524,288
  (`clients/oc-limits.sh` says how). pi sends its off as `none`.
- The cockpit's Lanes view shows each lane with its note and the recipe's credit, loads it, and follows its start in the
  engine's log. It does not offer to empty the prompt cache (TensorFold keeps it within its 16 GiB and evicts it
  itself) or opencode's fit on these lanes (their window decides their limits, not their pool).

## Measured

On the reference box on 2026-12-07, before the lanes had a unit, a study ran the same image with the recipe's settings
(127.0.0.1, a key file, the cache read-only, the GPU clock capped at 2,000 MHz, so its speeds are lower bounds), on Qwen's
checkpoint as it was before its update of the MTP weights that day, and on Cyber-Frost at the pinned revision:

| Measure | Qwen4 35B-A3B FP8 | Cyber-Frost 35B FP8 |
|---|---|---|
| Ready (its name on `/v1/models`) | 110 s | 85 s |
| An agent's turns of about 44,500 tokens | read back from the prompt cache whole, 56 to 69 tokens computed again | whole, 63 to 70 again |
| One stream of prose (greedy, 512 tokens, median of 3) | 54.4 tok/s | 73.1 tok/s |
| 16 streams, in all (greedy) | 533.9 tok/s | 533.7 tok/s |
| The box's memory left at the lowest | 61.2 to 68.6 GiB | 60.5 to 68.6 GiB |

Under the lanes' units, on the pinned revisions, in the published image (1.50 GB unpacked, 0.93 GB to download): their
speed, their prefix cache, the memory they leave and the real clients, measured before the release, are in v1.65.0's
notes (CHANGELOG.md). Their quality, a long session and the window of 524,288 tokens full were not measured: the lanes
are in beta.

## Disk

The Qwen4 35B-A3B FP8 lane: 61 GB of checkpoint and draft, and the image (8 GB counted until its size is measured). The
Cyber-Frost 35B FP8 lane: 62 GB of checkpoint, draft and Qwen's tokenizer, and the same image. `--uninstall` on either
installer removes its units, its view and its tag on the image, which goes with the next prune unless the other lane
still names it; the checkpoints stay in the cache, and it says where.

## Licenses

Qwen4-35B-A3B-FP8 and both Cyber-Frost repositories: Apache-2.0 (their cards and LICENSE files). RadixArk's DFlash2 draft:
its card states no license and its repository carries no LICENSE file. TensorFold and MiaAI-Lab's recipe: Apache-2.0.
[licenses.md](licenses.md) has the rows.

[Back to the documentation index](README.md)
