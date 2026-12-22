# Mistral 5 Nano on GB10

Use **Mistral 5 Nano** for text, images and tools on a 128 GB DGX Spark. The lane serves
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
through the local OpenAI and Anthropic interfaces. It accepts images as input and generates text.
The API model name is `mistral-5-nano`.

## Load it

On an [installed box](install.md), open **Lanes**, choose **Mistral 5 Nano** and review the **Load**
steps. Select the [context and memory](#context-and-memory) you need. The first Load assembles
the arm64 runtime and checks the checkpoint. Leave **Make Nano the model that starts at boot**
unchecked to keep the current boot selection. **Stop** ends active requests.

Nano and [OvisOCR3](ocr-lane.md) take turns on the GPU. Nano left as little as
[12.66 GiB available](mistral-5-nano-evidence.md#can-32-separate-histories-stay-in-cache)
with 32 long histories on Maximum. OCR needs 16 GiB to start. The cockpit shows which lane it will stop
before you confirm. Let any active requests finish first. For a terminal start,
stop an active OCR or Clipstral service first with `sudo systemctl stop qwen38-ocr`
or `sudo systemctl stop qwen38-clipstral`. If both are enabled at boot, Nano
gets priority. Merely choosing Nano for the next boot leaves either available now.

If you updated Nano separately, the startup check names any outdated service.
Run `./lanes/install-ocr.sh --units-only` or `./lanes/install-clipstral.sh --units-only`
for the service it names. This keeps its model and image. A box without either
needs no extra step.
Nano also checks the local engine build before warmup. If its image is missing,
use **Load** in the cockpit or run `./lanes/prepare-lane.sh mistral-5-nano`.

[Text embeddings](embed-lane.md) and [speech](speech-lane.md) can stay on the
CPU. On the [1M Maximum test](mistral-5-nano-evidence.md#using-cpu-services-while-nano-reads-a-long-prompt)
Nano kept 99.83% of its solo cache capacity with both services active.
A temporary **Load** preserves your boot choice. If Qwen4 35B-A3B is enabled
at boot, text embeddings cannot start. A DeepSeek V4.1 Flash boot choice
prevents both text embeddings and speech from starting.
[Clipstral](clipstral-lane.md) needed more memory than our test allowed.
It runs separately from Nano at every window size. Making Nano the model that starts at boot takes OvisOCR3 and
Clipstral off the boot. Once another lane has the boot, Load them again to start them at boot.

Allow 99 GB of free space for the first build, including 32 GiB on Docker's disk. Once built, the
runtime image and the checkpoint take about 79 GB before caches (15.7 GB and 63.3 GB, measured on
the reference box). When the disks differ, check each one.
The installer uses the Hugging Face cache. Set `MISTRAL_5_NANO_HF_CACHE` to an absolute directory
on a larger drive **before installation** to choose a separate cache for Nano.
Use letters from the English alphabet, digits, slashes, dots, underscores, plus signs and
hyphens. Avoid spaces and template fields such as `__REV__` in the cache and home paths.
Leave room for each missing file in full, even on a resumed download. The space check
includes a 5% reserve for missing files, up to 1 GB. If a length or digest check fails,
check the named file. You can point Nano at a fresh cache without deleting a shared blob.

```bash
# In the Alzeo checkout, prepare the runtime while the current model runs.
./lanes/prepare-lane.sh mistral-5-nano

# Still while the current model runs: choose the window and budget. On first use this
# downloads about 63 GB and verifies all eight files; it applies any pending update and
# keeps the boot choice.
./switch-model.sh mistral-5-nano --nano-load 1m dedicated
# Then stop OCR and Clipstral if they run. Starting Nano stops the current model itself.
sudo systemctl start qwen38-mistral-5-nano
journalctl -fu qwen38-mistral-5-nano
```

Leave the log with Ctrl+C and wait for the model to answer through the proxy.
`--nano-load` updates the managed defaults. Replace `1m dedicated` with your
[preferred settings](#context-and-memory) to keep them on an upgrade.
`--fetch` alone fetches what is missing and checks the files. `--select` alone points clients at the installed model.
Neither command applies a pending service update.
Open a fresh [OpenCode or claude-local session](clients.md). OpenCode lists
`mistral-5-nano/mistral-5-nano` with low, high and max reasoning effort.
The selector preserves personal defaults and their compaction settings in your
global OpenCode files. It checks `opencode.json`, `opencode.jsonc` and, on OpenCode 1,
the legacy `config.json` for provider exclusions and custom providers using the Nano ID.
The [Agent tab and the oc launcher](opencode.md) load the box's own defaults over the global files.
A running OpenCode web service may restart to read its new settings.
`claude-local` discovers the model through the proxy.

For a **persistent switch**, `./switch-model.sh mistral-5-nano` verifies the checkpoint, selects
the lane for boot and prints the commands to change the running model. To refresh client limits
while keeping both the default model and the boot choice, use `--clients`.

## Try a screenshot

With Nano ready, run this from the Alzeo checkout on the Spark. It sends a
[screenshot included in the repository](img/cockpit-phone.png) to the default local proxy.
It works with Python 3 alone, including on an installation without OpenCode.

```bash
python3 -I - <<'PY'
import base64, json
from http.client import HTTPConnection
from pathlib import Path

key = (Path.home() / ".config/qwen38/api-key").read_text().strip()
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
proxy = HTTPConnection("127.0.0.1", 30001, timeout=180)
proxy.request("GET", "/v1/models", headers=headers)
catalog = proxy.getresponse()
model = "mistral-5-nano"
if catalog.status != 200 or not any(m["id"] == model for m in json.load(catalog)["data"]):
    raise SystemExit("Load Nano first and check your local proxy settings.")

png = base64.b64encode(Path("docs/img/cockpit-phone.png").read_bytes()).decode()
content = [
    {"type": "text", "text": "List the four menu items under Operate in order. Only the labels."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
]
request = {"model": model, "messages": [{"role": "user", "content": content}],
           "reasoning_effort": "low", "max_tokens": 2048}
proxy.request("POST", "/v1/chat/completions", json.dumps(request), headers)
response = proxy.getresponse()
if response.status != 200:
    raise SystemExit(f"Chat request failed with HTTP {response.status}")
choice = json.load(response)["choices"][0]
print(choice["message"]["content"] or f"Generation ended with {choice['finish_reason']}")
proxy.close()
PY
```

Look for **Now**, **Lanes**, **Traffic** and **Machine**, in that order. For text alone,
replace `content` with a string. Even the [low reasoning setting](clients.md#the-surface)
can use part of the output budget before the visible reply.

## First turn and cache

The first startup compiles GPU kernels. Keep the lane's build cache between starts.
While the service starts, the optional warmup captures two clean first turns per available
client in separate local sandboxes. It tokenizes them and warms their common prefix with a
short generation. For OpenCode, a third sandbox creates a disposable `AGENTS.md` containing
one fixed sentence. If the shared prefix ends earlier with that file, Nano warms the shorter
prefix first. On our [OpenCode project request](mistral-5-nano-evidence.md#first-turn-in-a-folder-with-instructions),
this changed the cache hit from zero to 1,344 tokens and cut the median wait by 244 ms.
Preparing the extra prefix took another 404 ms during startup, excluding client capture.

Automatic warmup reads no chat history or files from your projects. If the extra capture
fails, the two clean sessions still work. Missing clients or Bubblewrap skip the corresponding
warmup. With `./install.sh --no-opencode`, Nano skips OpenCode even if
you have your own copy installed. It also skips the OpenCode project instructions.
Use `./install.sh --with-opencode` to opt back in. An explicit `--recommended` reset can also
re-enable OpenCode. Include `--no-opencode` in that command to keep it off.
Read the recorded prefix sizes with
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

Use a project folder under `/home`, `/mnt`, `/media`, `/tmp`, `/work`, `/workspace`
or `/srv`. The home directory itself is excluded. Instructions are optional.
An existing file must be a regular UTF-8 file of at most 128 KiB with no
symbolic or hard links. Omit `--client` to warm both enabled clients.
The manual command exits with an error if any requested warmup fails.
Automatic warmup still lets the model start if a client is unavailable.

Both clients mention Git in their system prompts. If
`.git` is a directory or a regular file, the isolated copy gets an empty repository.
The probe never reads your Git metadata, branch name, history or working tree changes.

For a project outside your home, Claude can miss much of the cache because it includes
a memory path before listing its tools. Add `--include-home-path` to the project command
to include your `/home/USER` path in that local prompt. The probe creates an empty home
with that name. It never mounts your actual home. This flag requires `--project`.

## Context and memory

In **Now** or **Lanes**, choose **Load** and check **Context & memory**.
While Nano serves, use **Lanes → Change context & memory** to change its profile.
The active card in **Now** opens **Agent** when OpenCode Web is available.
Otherwise **Details** takes you to **Lanes**.

* **Per request** includes instructions, history, images, tool results and the answer.
  A new installation starts at **1M**. Choose a smaller limit to bound individual conversations.
* **Shared memory** sets the engine's target across all requests. Choose **Compact** to
  leave room for other apps, **Balanced** for several agents or **Maximum** (the default)
  to dedicate the Spark to Nano. The operating system uses some of the memory outside
  the target. Actual cache capacity depends on memory available at startup.

**GX10 reference** shows the pool reported in a test on a 128 GB ASUS GX10
with that window and memory target. **Current shared KV pool** shows the
live value when Nano is ready and the selected settings match.

The following client limits assume the default global `PROMPT_CEILING_TOKENS=0`.
An explicit global limit also applies to Nano, including API-only installations.
OpenCode 1 and 2, pi/omp and claude-local size history for the selected window.
The proxy can reject a prompt before compaction if that window exceeds the
site limit. The picker and switch command warn about this. At a site limit of
250,000 choose **128K**. Below 131,072 no full Nano window fits.
`FLASH_PROMPT_CEILING_TOKENS` has no effect on Nano.

The service shares one cache across up to 32 running requests. Selecting 1M lets one
request reach that size. Several long requests can compete for space or wait in the queue.
Changing the memory setting keeps the per-request window you chose. Finish active work
before reloading the service. A reload clears the GPU cache.

[Compare the twelve memory profiles](mistral-5-nano-evidence.md#choosing-a-memory-profile)
and see [how much stays cached with 32 long histories](mistral-5-nano-evidence.md#can-32-separate-histories-stay-in-cache).

From a terminal, prepare the lane as above, stop the running model and set both choices.
This example preserves the boot selection and updates managed clients.

```bash
./switch-model.sh mistral-5-nano --nano-load 256k shared
sudo systemctl start qwen38-mistral-5-nano
```

The window argument accepts `128k`, `256k`, `512k` or `1m`. The memory argument accepts
`compact`, `shared` (Balanced) or `dedicated` (Maximum). Use `--nano-profile` in place
of `--nano-load` to also select Nano at boot. The installed service remembers both choices.

The proxy checks long requests against its usable pool and any operator limit.
A plain array of token IDs sent to `/v1/completions` is counted by length.
For images it estimates the tokens from the size in the image header. Nano
fits the long edge to 1,540 pixels when necessary, then uses a 28-pixel grid
with one separator per row. An unreadable header gets the full 3,080-token
allowance. The engine's reported prompt usage is authoritative.

### When OpenCode compacts

These are the defaults with Alzeo-managed **OpenCode 2.5.1**. OpenCode counts the
last measured turn plus an estimate of new content. It can start preparing a summary
in the background well before it replaces older messages. The reply budget shrinks
as a conversation fills up, then expands again after a summary.

| Per request | Engine limit | OpenCode context | Automatic compaction near | Reply cap on a short prompt |
| --- | ---: | ---: | ---: | ---: |
| 128K | 131,072 | 129,000 | 119,808 | 32,000 |
| 256K | 262,144 | 259,000 | 247,808 | 64,000 |
| 512K | 524,288 | 519,000 | 505,808 | 64,000 |
| 1M | 1,048,576 | 1,038,000 | 1,019,808 | 64,000 |

A large paste, image or tool result can trigger compaction sooner. OpenCode
[shortens long tool results](https://github.com/anomalyco/opencode/blob/d98c6c183c72d0f9aa66108721b2a27c04936df2/packages/core/src/session/recent-text.ts)
in the recent history included with a summary. The agent may need to read a file
again. A summary can omit details. Store important project decisions in a file.

OpenCode applies its buffer across a running instance. Use the cockpit to change
lanes and reopen any running terminal client to pick up the settings. A manual
provider change inside OpenCode can keep the previous buffer. Alzeo respects an
existing custom buffer and `auto: false`. Those settings can change these thresholds.

When Nano is the managed default, `--clients` also adjusts how much recent history
OpenCode keeps alongside the summary. For example, changing from 1M to 128K reduces
that budget from 234,000 to 13,000 tokens. The 128K compaction threshold stays near
119,808 tokens. See [two compactions in OpenCode Web](mistral-5-nano-evidence.md#two-compactions-in-opencode-web)
with a subagent and file tools on the 128K Compact setting.

**Still on OpenCode 1?** With the managed defaults, [OpenCode 1.19.6](https://github.com/anomalyco/opencode/blob/f4e363c8295fa90a03dddc451882fffe8fbce357/packages/opencode/src/session/overflow.ts#L6-L31)
starts compaction near **54,000 / 153,000 / 415,000 / 939,000** tokens for
128K / 256K / 512K / 1M. It can ask for the entire reply even on a long prompt.
Alzeo leaves room for that reply and another tool step. To use more of the window
before a summary, choose `--opencode 2` at install time.

### Using claude-local without OpenCode

Start a new `claude-local` session after changing the window. With `--no-opencode`,
the launcher gets Nano's window from the local proxy. It leaves at least 25,000
tokens for an extra step on top of the prompt and the full answer.

| Window | Prompt budget | Answer cap |
| --- | ---: | ---: |
| 128K | 74,000 | 32,000 |
| 256K | 173,000 | 64,000 |
| 512K | 435,000 | 64,000 |
| 1M | 959,000 | 64,000 |

These are launcher budgets. Claude Code chooses when to summarize. Your own
context and answer settings take precedence. With OpenCode enabled, the launcher
uses the [managed limits](clients.md) when available.

## What runs locally

The lane runs [Alzeo GB10 Engine](https://github.com/hasso5703/alzeo/pkgs/container/nano-gb10).
It changes speculative decoding and uses custom GPU kernels for the Nano model, including
the expert output projection. The installer pins the package by digest. For a running Nano service,
the cockpit checks that the container uses the local image ID and that its full build
label matches the package digest and runtime recipe. This checks local consistency.
It cannot attest to the contents of an image built outside Alzeo. The API’s
`/version` endpoint reports the underlying vLLM build, which the stock engine also uses.

The [runtime recipe](../images/nano-gb10/Dockerfile) combines the Alzeo binaries with the NVIDIA
arm64 base and pinned Python dependencies from [Mistral’s vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3).
The first build reaches GHCR and Docker Hub (the engine package and the CUDA base, by digest),
the Ubuntu mirrors for its compilers, PyPI, codeload.github.com and wheels.vllm.ai, and checks
each download it pins.
The [installer](../lanes/install-mistral-5-nano.sh) fetches
[the checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)
separately and verifies its [SHA-256 manifest](../lanes/mistral-5-nano.sha256).
The service mounts it read-only and loads the model without Hugging Face access. Send image bytes through the client.
Remote image downloads are restricted.

The original Alzeo components in the binary package are MIT licensed. Third-party notices
and terms travel with the package. Please credit Alzeo if you use it in your work.
The weights have their own [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md).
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
file records batch durations, request times through the last stream marker, and the
first and last content timestamps relative to each request. With metrics enabled,
each trial also includes changes in draft, acceptance and preemption counters.
Keep only runs that end with `"complete": true`.

Run `python3 -I bench/check-nano-speed.py --local nano.jsonl` to recalculate
the rates and all twelve summaries. Read the warnings about shorter outputs
before comparing a local run with the release. Without `--local`, the checker
requires the published file with its pinned digest.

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
  `--with-mistral-5-nano` to prepare the engine and checkpoint immediately or
  `--no-mistral-5-nano` to skip the lane on this run. Keeping another model in
  service or preserving a stopped box defers the response and tool tests.
  The installer reports the deferral. To run the checks separately, stop OCR
  and Clipstral and run `./lanes/install-mistral-5-nano.sh` during a quiet period.
  This temporarily interrupts generation.
  An explicit request returns an error if preparation or an attempted test fails.
  When OpenCode is enabled the installer adds Nano to the managed clients
  after the unit is installed, keeping the selected model.
- For a failed load, check `systemctl status qwen38-mistral-5-nano` and
  `journalctl -u qwen38-mistral-5-nano -b`. Check free memory and both disks before retrying.
  Rerun the prepare and fetch steps after an interrupted download.
- To stop the service now, use `sudo systemctl stop qwen38-mistral-5-nano`.
  Move clients to the next model before resuming work.
- To remove this lane, switch away first and run
  `./lanes/install-mistral-5-nano.sh --uninstall`. The checkpoint stays in the cache.
