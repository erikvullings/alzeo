# Mistral 5 Nano on GB10

Use **Mistral 5 Nano** for text, images and tools on a 128 GB DGX Spark. The lane serves
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
through the local OpenAI and Anthropic interfaces. It accepts images as input and generates text.
The API model name is `mistral-5-nano`.

## Load it

On an [installed box](install.md), open **Lanes**, choose **Mistral 5 Nano** and review the **Load**
steps. The first Load assembles the arm64 runtime and checks the checkpoint. If the steps include
**Point the boot**, confirming them also selects the lane for the next boot. **Stop** ends active requests.
Use the terminal procedure below to keep your boot choice.

Nano and [OvisOCR3](ocr-lane.md) take turns on the GPU. Nano left as little as
[14.43 GiB available](mistral-5-nano-evidence.md#power-and-available-memory)
during a test. OCR needs 16 GiB to start. The cockpit shows which lane it will stop
before you confirm. Let any active requests finish first. For a terminal start,
stop OCR with `sudo systemctl stop qwen38-ocr` if it is running.

Allow 99 GB of free space for the first build, including 32 GiB on Docker's disk. The runtime
and checkpoint take about 80 GB before caches. When the disks differ, check each one.
The installer uses the Hugging Face cache. Set `MISTRAL_5_NANO_HF_CACHE` to an absolute directory
on a larger drive **before installation** to choose a separate cache for Nano.

```bash
# From the Alzeo checkout, prepare the runtime and verify the eight pinned files.
./lanes/prepare-lane.sh mistral-5-nano
./switch-model.sh mistral-5-nano --fetch

# Once the previous engine has stopped, start Nano for this session.
sudo systemctl start qwen38-mistral-5-nano
journalctl -fu qwen38-mistral-5-nano
```

Leave the log with Ctrl+C. Wait for the model to answer through the proxy, then run
`./switch-model.sh mistral-5-nano --select` to point Alzeo-managed defaults at it.
Open a fresh [OpenCode or claude-local session](clients.md). OpenCode lists
`mistral-5-nano/mistral-5-nano` with low, high and max reasoning effort.
The selector preserves defaults belonging to other providers. A running OpenCode web service
may restart to read its new settings. `claude-local` discovers the model through the proxy.

For a **persistent switch**, `./switch-model.sh mistral-5-nano` verifies the checkpoint, selects
the lane for boot and prints the commands to change the running model. To refresh client limits
while keeping both the default model and the boot choice, use `--clients`.

## First turn and cache

The first startup compiles GPU kernels. Keep the lane's build cache between starts.
While the service starts, the optional warmup makes two clean first turns per available client
inside an isolated local environment, tokenizes them and warms their common prefix with a short
generation. It uses no chat history or project files. If the client or Bubblewrap is unavailable,
that client is skipped. Read the recorded prefix sizes with
`journalctl -u qwen38-mistral-5-nano -g 'Nano .*prefix|Nano .*warmup|Nano .*capture'`.
A different client version, tool list, path or template can shorten the actual cache hit.

**Optional, one project at a time.** For a faster first turn in a trusted project, warm just
the client you use. This sends the project path and its top-level instructions to the local
engine. The prefix stays in memory until eviction or shutdown. Use the engine port
(default 30000). The command checks that Nano is ready before reading the project.

```bash
# OpenCode, including the Agent tab. Read AGENTS.md only.
python3 -IB ~/.config/qwen38/nano-warmup.py 30000 --client opencode --project "$PWD"

# claude-local. Read CLAUDE.md only.
python3 -IB ~/.config/qwen38/nano-warmup.py 30000 --client claude --project "$PWD"
```

Run from the project root. Omit `--client` to warm both clients. Both clients mention Git in their system prompts. If
`.git` is a directory or a regular file, the isolated copy gets an empty repository.
The probe never reads your Git metadata, branch name, history or working tree changes.

For a project outside your home, Claude can miss much of the cache because it includes
a memory path before listing its tools. Add `--include-home-path` to the project command
to include your `/home/USER` path in that local prompt. The probe creates an empty home
with that name. It never mounts your actual home. This flag requires `--project`.

The service allows **1,048,576 tokens per request** including the reply. The runtime shares a
memory pool among up to 32 active sequences. Available memory at launch determines the pool size.
A long session, images, agent calls and pending replies compete for space. The setting does not
reserve a million tokens for each agent. Leave room for the reply, tools and template.
[Client budgets](../clients/oc-limits.sh) also leave space for compaction.

## What runs locally

Alzeo installs a [binary engine package](https://github.com/hasso5703/alzeo/pkgs/container/nano-gb10)
by digest. The [runtime recipe](../images/nano-gb10/Dockerfile) combines it with the NVIDIA
arm64 base and pinned inputs from [Mistral's engine](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3).
The [installer](../lanes/install-mistral-5-nano.sh) fetches
[the checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)
separately and verifies its [SHA-256 manifest](../lanes/mistral-5-nano.sha256).
The service mounts it read-only and runs offline. Send image bytes through the client.
Remote image downloads are restricted.

The original Alzeo components in the binary package are MIT licensed. Third-party notices
and terms travel with the package. Please credit Alzeo if you use it in your work.
The weights have their own [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
Read sections 2 and 3 before offering a model service or deploying at an organization above the
license's group revenue threshold.

## Repeat the speed and latency measurements

See the [quality protocol](mistral-5-nano-evidence.md) for the numerical and task checks.

[The benchmark client](../bench/bench-nano.py) uses Python 3.11 or newer and the standard
library. It checks all 492 request bodies before starting. The summary task uses the first
6,000 characters of *C.D. Vista Hermosa*, article 4063376 from
[English Wikipedia, November 2023](https://huggingface.co/datasets/wikimedia/wikipedia).
Use `--article article.txt` for a local UTF-8 copy or `--fetch-article` for a verified download.
Running without `--run` only checks the inputs.

Use a freshly loaded, idle Nano engine on the box for each comparison. Wait for warmup to
finish, close other clients and use the same power and clock settings for both runs.
From the repository root, with the default engine port and the key of the installing user, run

```bash
python3 -I bench/bench-nano.py --fetch-article
python3 -I bench/bench-nano.py --fetch-article --run nano.jsonl --metrics \
  --port 30000 --key-file "$HOME/.config/qwen38/api-key"
```

The client only connects to an engine on loopback. With a key, it verifies the Alzeo listener
on each connection before sending the key. This handshake is part of the client timings.
For an isolated reference server without Alzeo authentication, omit `--key-file`.
Use a native vLLM metrics endpoint with `--metrics`. Tool calls stay inert. The new JSONL
file contains timings and counts. Keep only runs that end with `"complete": true`.

- At 1, 2, 4, 8, 16 and 32 streams, three speed passes cover all six tasks with a 512-token cap.
  Decode speed divides output tokens after the first by time between the first and last
  content chunks, including reasoning and tool calls. Aggregate speed counts all output tokens
  over elapsed batch time, including prompt processing. Compare the median of three passes.
- Separate bursts with a 64-token cap measure time to first token ID, time to first content
  and gaps between content chunks. A cached prompt or missing token IDs invalidates this phase.
  The reported gap is the median across requests of each request's 95th percentile.

For exactly 32 simultaneous requests, run the additional test on a dedicated, freshly
started server. Use the same key and port rules as above.

```bash
python3 -I bench/bench-nano.py --fetch-article --burst-32 --run nano-32.jsonl \
  --port 30000 --key-file "$HOME/.config/qwen38/api-key"
```

This mode checks a separate fingerprint for 96 requests. It sends three waves of 32 with a
512-token cap. Each wave drains fully before the next one starts. Every task appears 16 times
in total. The client checks that all 32 requests overlap, that the server reports 32 running
and that no prompt hit the cache or triggered preemption. The median throughput includes prompt
processing and the time it takes for the last response to finish. It covers the whole group.

## Maintenance

- To install the service on demand, use the normal [installer](install.md). Pass
  `--with-mistral-5-nano` for immediate setup and checks or `--no-mistral-5-nano` to skip this run.
- For a failed load, check `systemctl status qwen38-mistral-5-nano` and
  `journalctl -u qwen38-mistral-5-nano -b`. Check free memory and both disks before retrying.
  Rerun the prepare and fetch steps after an interrupted download.
- To stop the service now, use `sudo systemctl stop qwen38-mistral-5-nano`.
  Move clients to the next model before resuming work.
- To remove this lane, switch away first and run
  `./lanes/install-mistral-5-nano.sh --uninstall`. The checkpoint stays in the cache.
