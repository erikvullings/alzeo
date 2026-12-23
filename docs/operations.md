# Operations, extras and upgrades

Day-to-day commands, the opt-in extras, and what an upgrade from an earlier version does.

## Day to day

```bash
systemctl status qwen38-sglang          # 27B server state (the 27B lane, whichever of its six targets serves)
systemctl status qwen38-flash           # Flash-Next server state (target flash)
systemctl status qwen38-lfm25           # Liquid AI LFM2.5 24B-A2B server state (SGLang)
systemctl status qwen38-inkling         # Inkling 2 Mini server state (SGLang)
systemctl status qwen38-muse-glimmer    # Muse Glimmer 1.5 30B server state (SGLang)
systemctl status qwen38-qwen4-35b       # Qwen4 35B-A3B server state (SGLang)
systemctl status qwen38-qwen4-35b-fp8 qwen38-cyber-frost-35b   # the TensorFold lanes (Qwen4 35B-A3B FP8, Cyber-Frost 35B FP8), when installed
systemctl status qwen38-kolibri qwen38-nemotron qwen38-nemotron-super qwen38-flash-local qwen38-ornith-122b qwen38-lfm3   # the vLLM text lanes
systemctl status qwen38-flash-unsloth qwen38-transcribe                 # the llama.cpp lanes, when installed
systemctl status qwen38-deepseek-v41    # the DeepSeek V4.1 Flash 1214 lane (ds4-dfm-rs, beta, the box its own), when installed
systemctl status qwen38-mistral-5-nano # Mistral 5 Nano on Alzeo's GB10 engine, when installed
systemctl status qwen38-embed           # the embeddings lane (pplx-embed on the CPU, beside whichever lane serves), when installed
systemctl status qwen38-clipstral       # the Mistral Multimodal Embed 1B lane (texts and images, on the CPU beside them), when installed
systemctl status qwen38-ocr             # the OvisOCR3 lane (documents read on the GPU beside them), when installed
systemctl status qwen38-image qwen38-image-h3 qwen38-video qwen38-speech   # images, video, speech, when installed
systemctl status qwen38-keepalive       # keepalive proxy state
systemctl status qwen38-dashboard       # cockpit state, if you installed it
python3 bench/conc-check.py             # does this lane still answer correctly at concurrency 8
python3 tools/systemone-check.py        # /v1/systemone: every shape, every refusal, mixed with ordinary chat
# restart the lane that serves; start another one, which stops it (systemd refuses to restart a lane while another is active)
sudo systemctl restart qwen38-sglang    # 27B: ~3.5-6.5 min boot (7-8 for its FP8 and abliterated versions); the radix (prefix) cache starts empty
sudo systemctl restart qwen38-flash     # flash: ~12-15 min boot (weight load, and the PLE table written from scratch)
journalctl -u qwen38-sglang -f          # server logs (or the unit of the lane that serves)
journalctl -u qwen38-keepalive -f       # one line per proxied request (bytes, first/last event, outcome)
./bench/bench.sh                              # re-measure this config
./bench/bench-matrix.sh                       # per-workload profile, works on any engine
./uninstall.sh --list                   # inventory: everything any version of this repo left here, with sizes
# one model, engine image, runtime, table or cache, the rest kept: its Delete in the cockpit's Library view
./uninstall.sh                          # removes services + config; prints reclaim commands for data it found
./uninstall.sh --yes                    # same, and deletes ~/.config/qwen38 (API key) without asking; opencode's config loses this box's providers
# the images the installer pulls by digest are tagged qwen38-pinned:<lane>-<digest>, so a docker image prune leaves them alone
```

What the box does when an engine dies or restarts (the start guard, requests held through
the boot, a server left without its scheduler) is in [engine-restarts.md](engine-restarts.md).

**Killing an abandoned generation.** If a client dies mid-generation the server keeps
decoding for nothing (symptom: power draw and GPU busy with no active session). Behind
the keepalive proxy this heals itself: the proxy aborts the upstream the moment the
client disconnects. To stop everything in flight yourself, ask the proxy (the cockpit's
Abort all does the same, since v1.40.3):

```bash
printf 'Authorization: Bearer %s\n' "$(cat ~/.config/qwen38/api-key)" | curl -X POST -H @- \
  -H 'Content-Type: application/json' -d '{"kind": "operator"}' http://127.0.0.1:30001/proxy/stop
```

Each client of the proxy then sees its connection cut and retries. An abort sent to the engine
itself (`{"abort_all": true}` to `http://127.0.0.1:30000/abort_request`) also stops direct
connections (`./lanes/run.sh`, custom clients), but SGLang ends every aborted answer as a finished one
(`end_turn` on `/v1/messages`), so a client takes the part it got for the whole answer. Either
way the server keeps running; use it only when you know the in-flight work is abandoned,
because it stops EVERY request currently decoding, yours included.

`HF_HUB_OFFLINE=1` is fine **once every pinned checkpoint is cached**: the 1m unit sets it on
purpose (it protects the YaRN-patched configs from any Hub re-resolution) and the reference
box serves that way across reboots; the LongCat metadata probe
(`srt/utils/hf_transformers/config.py`) reads from the cache, verified in the pinned image.
Do **not** set it on a first install or over an incomplete cache: the probe's harmless online
miss then becomes a hard `LocalEntryNotFoundError` at startup
([reported by helge](https://forums.developer.nvidia.com/t/380257/10)). With the pinned
revisions cached, that metadata probe is the only network call.

Notes: the server's own `watchdog_timeout=300` is a *hang* detector (kills a genuinely stuck forward so systemd restarts it); it does not limit generation length. Two concurrent generations share the memory bus (~half speed each): the GB10 is a batch-1-per-moment machine.

**Idle power**: without `--sleep-on-idle`, SGLang's scheduler busy-spins a full CPU core while doing nothing (reported as +10-12 W at the wall by [alef204 and emX0r](https://forums.developer.nvidia.com/t/380257/56), diagnosed in [MiaAI-Lab issue #4](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark/issues/4)). Every serving lane ships the flag, and a CI gate requires it: the 27B units and `run.sh` since v1.2.6, the flash launcher since v1.8.5, where the lane was measured holding a core at 101 % for 12 h 21 min of idle because the launcher had been written without it. A/B on the reference box: scheduler CPU 101 % -> 1.7 % at idle, module power 12.1 -> 10.5 W, and wake-up TTFT unchanged (0.234-0.240 s before, 0.234-0.239 s after, measured after 60 s and 300 s of idle), throughput in family (41.5 tok/s code, 52.8 math).

**Metrics**: the SGLang text lanes pass `--enable-metrics` (vLLM serves `/metrics` by itself) (the image and video lanes export
none), so Prometheus scrapes `/metrics` (request rates, KV usage, acceptance
lengths under speculative decoding, queue depth). Since v1.17 the engine port is
on loopback, so a scraper on another machine reads `http://<box>:30001/metrics`,
which the proxy relays like every route; one on the box can read
`http://127.0.0.1:30000/metrics` directly. The endpoint needs no key on either
port (with the proxy's per-client identity file set, it needs a listed key like
every route but `/health`), the same trust model the proxy port's whole surface
already assumes (trusted network: loopback, tailnet; see SECURITY.md), and it
arrives at your next `./install.sh` re-run and engine start.

## Four tools worth knowing about

```bash
./bench/bench-agent.py                  # the agent-loop shape: ms/tok on a growing conversation
./bench/bench-agent.py --turns 6 --prefix-tokens 30000
./tools/tools-check.py                  # can an agent execute what this checkpoint emits? 15 cases
./lanes/build-token-map.py --help       # the reduced draft vocabulary (install.sh runs it for you)
./tools/check-pins.sh                   # does every pinned revision and digest still resolve?
```

`bench-agent.py` measures the shape an agent client actually has, which none of
the tok/s numbers above capture: it resends a growing conversation and asks for a
short answer, with the work pinned so ms/tok compares engines and not answer
lengths. The number to read is **TTFT per 1,000 added prompt tokens**: near zero
means the prefix cache is being reused, and a figure that tracks the whole prompt
means it is not, which is what to check before blaming decode. That distinction
is not academic. On vLLM a third party measured the drafter ranking *invert*
between the two shapes: MTP had the best decode on their box and the worst agent
loop, worse than no speculation at all, because their scheduler drops a cacheable
block per request when a drafter is configured. This lane does not pay that, and
`bench-agent.py` is how you check yours.

`tools-check.py` asks the question a speed number cannot: can a client execute
what comes back? Fifteen cases through this repo's own serving surface (chat
template, reasoning parser, `qwen3_coder` tool parser), scored in four buckets
that fail for different reasons. **called** and **well formed** are not the same
failure: a model that emits nothing is inert, while a model whose call the
parser cannot turn into `tool_calls` looks to a client like a plain answer full
of JSON, which it pastes back to the user. **arguments** checks the values the
request names, including the places a re-export degrades first (an escaped
newline, an apostrophe inside SQL, a date normalized to the schema's format, an
enum spelled the schema's way). **restraint** is the other direction: three
questions no tool answers, which a lane that over-triggers will call on anyway.
Run it after any switch, and with `--min` in a script to fail a run on it.

`check-pins.sh` is deliberately not in CI: a green build must not depend on
Hugging Face being up. Run it before a release, or when an install fails on a
fresh box.

## Extras (opt-in)

Five field-tested pieces from the reference box, deliberately not part of the default
install because they touch things beyond the serving stack:

**`tools/extras/opencode/auto-continue.js`**: an opencode plugin that automatically resumes a
session interrupted by a transient technical error (tool-call delta without id, timeout,
network reset) or left stuck right after a context compaction, so a one-off incident no
longer freezes an overnight run. It never resumes after a deliberate abort, a permission
prompt, or an auth/quota problem, and stops after 25 relaunches without progress, or sooner when
the request is refused as sent: an API error opencode itself does not retry (a 400) that comes
back the same a third time in a row. A retryable one (an engine restarting, a timeout) keeps the
25. Install:

```bash
mkdir -p ~/.config/opencode/plugins && cp tools/extras/opencode/auto-continue.js ~/.config/opencode/plugins/
```

Plugins load when opencode starts (a running session never picks it up). Log at
`~/.config/qwen38/auto-continue.log`; tune with `AC_THROTTLE_MS`, `AC_IDLE_DELAY_MS`,
`AC_MAX_CONSECUTIVE`, `AC_SAME_REFUSAL_MAX` (3), `AC_LOG`.

On a box that chose OpenCode 2 (`./install.sh --opencode 2`) copy the v2 port instead and
take the v1 file out of the plugins directory (OpenCode 2 does not run v1 plugin
implementations; it wants a default export of `{ id, setup }`):

```bash
mkdir -p ~/.config/opencode/plugins
cp tools/extras/opencode/auto-continue-v2.js ~/.config/opencode/plugins/
rm -f ~/.config/opencode/plugins/auto-continue.js
```

`tools/extras/opencode/auto-continue-v2.js` keeps the same policy on the v2 event set: it relaunches
after `session.execution.failed` (the runner's own retries are exhausted by then) unless the
error is one of the exclusions, or the same 4xx refusal (not 429) comes back a third time;
after a manual `/compact` (`session.compaction.ended` with reason `manual`), which ends idle
without resuming. An automatic compaction needs no relaunch in v2: the runner compacts inside
the running turn and continues, and `compaction.background` (on by default since 2.3.1) has
the summary precomputed from the cached prefix, so the swap is immediate.

**`tools/extras/gguf/`**: a note, not a lane. What llama.cpp measured on this box against the
SGLang path (25.6 tok/s on code against 32-40, prose 17.7-18.2 against 17-22, prefill
about a third), the four traps that make a GGUF benchmark on GB10 lie to you, and what
evidence would make a GGUF target worth adding. Written for
[issue #12](https://github.com/hasso5703/alzeo/issues/12).

**`tools/extras/cake-ingress/`**: ingress anti-bufferbloat. While a model download saturates
your link, the queue builds up inside the ISP box and everything else drowns (measured on
the reference box: 1 ms ping became a 4797 ms average and the tunnel in front of the API
answered 502). The fix shapes RECEIVED traffic just under your real link capacity with
CAKE, so the queue forms on the Spark where it is scheduled fairly; SSH and the API stay
at a few milliseconds while the download still runs at ~97 % speed. You must pass your
own measured downlink (never the NIC speed; the interface is auto-detected):

```bash
BANDWIDTH=950Mbit  tools/extras/cake-ingress/setup.sh    # 1 Gb/s link (the reference box)
BANDWIDTH=475Mbit  tools/extras/cake-ingress/setup.sh    # 500 Mb/s link
BANDWIDTH=2350Mbit tools/extras/cake-ingress/setup.sh    # 2.5 Gb/s link
tools/extras/cake-ingress/setup.sh --uninstall           # back to stock networking
```

Boot-persistent (`cake-ingress.service`). Verify with a `ping 1.1.1.1` kept running
during a big download. The full bandwidth sweep and the reasoning are in the script's
header; setting BANDWIDTH too high is the one mistake that silently does nothing.

**`tools/extras/chromium-sandbox/`**: makes Chromium launchable at all on Ubuntu 24.04, which
the Spark ships. Ubuntu restricts unprivileged user namespaces, Chromium's sandbox needs
them, so every Playwright/Chromium tool (gstack `/browse` among them) dies at launch with
`No usable sandbox!`. One persistent sysctl (`99-chromium-userns.conf`) is the whole fix;
app-level `--no-sandbox` patches were tried on the reference box and are the wrong lever
(they drop the sandbox per-page, and uncompiled source patches protect nothing). It
loosens that AppArmor restriction for all unprivileged userns on the machine, so it is
opt-in; `./setup.sh --uninstall` restores the stock value. Details and the honest
trade-off in [tools/extras/chromium-sandbox/README.md](../tools/extras/chromium-sandbox/README.md).

```bash
tools/extras/chromium-sandbox/setup.sh              # sudo; applies now, persists on reboot
tools/extras/chromium-sandbox/setup.sh --uninstall  # back to Ubuntu's stock restriction
```

**`tools/extras/cve-2026-98432/`**: mitigates CVE-2026-98432, a race in the kernel's IPv4 TCP
handshake reachable over the network with no login, which Ubuntu rates Critical (CVSS 9.8). On
2026-11-04 Ubuntu's tracker listed `linux-nvidia-6.17` as "Ignored (end of life)", so no fix will
come for it, and `linux-nvidia-7.0` as "Vulnerable". It installs an nftables table of its own that
drops IPv4 TCP packets carrying IP options, the trigger, loaded before the network by its own unit
and never through `nftables.service` (whose stock config would flush Docker's rules; a drop-in on it
loads the table again after it flushes), and turns MPTCP off. Nothing restarts; on the reference box Docker's rules were unchanged, the API and the cockpit
answered, and a connect carrying an IP option was dropped. Remove it once a fixed kernel runs.
Details in [tools/extras/cve-2026-98432/README.md](../tools/extras/cve-2026-98432/README.md).

```bash
tools/extras/cve-2026-98432/setup.sh --dry-run    # what it would install; changes nothing
tools/extras/cve-2026-98432/setup.sh              # sudo; applies now, persists on reboot, then checks
tools/extras/cve-2026-98432/setup.sh --uninstall  # once a fixed kernel runs
```

## Upgrading from an earlier version

```bash
cd ~/dgx-spark-qwen38 && curl -fsSL https://raw.githubusercontent.com/hasso5703/alzeo/main/get.sh | bash
```

The command the cockpit gives when a newer release is out. The README's `curl -fsSL
https://get.alzeo.ai | bash` runs the same file. It installs the **stable channel**: the latest
published release, found from GitHub's release API, then the remote's tags, then the tags the
update itself fetched. The fallback that reads the remote's tags compares `vX.Y.Z` numbers
only: the project tags `vX.Y.Z` and nothing else, so a tag with a suffix (`-rc1`, `+build`) is
not a candidate there, and a hypothetical `v1.54` would tie with `v1.54.0` and win by the order
the remote lists them. To follow main instead, `bash -s -- --edge` once (back with `--stable`);
the choice is kept in `~/.config/qwen38/channel`. Before it touches the clone, get.sh checks that the
folder is a clone of this repository, on `main` or `stable` (its channel's branch, reset to the
release on each update), with no modified tracked file and no local commit,
and says how to go on when one is not. It fetches main and the release tags, then runs install.sh.
A `git pull` skips those checks.

**v1.19 -> v1.20 installs the lanes a box does not have yet**: since v1.20 a plain run installs
every lane, so the first update of a box with one text lane brings the other one (the flash lane
is 223 GB, the 27B 58), the image lane (46) and the video lane (about 174 of headroom). Since
v1.33 they come on demand: that update gives each its units, and each is built at its first Load
from the cockpit; `--all-weights` builds them all on that run and proves each, the served lane
stopped meanwhile and proved again after. To keep a box as it is,
say so on every run, as a `--no-<lane>` counts for the run that passes it only: `./install.sh --no-flash --no-image --no-video --no-kolibri --no-nemotron --no-nemotron-super --no-flash-local --no-ornith-122b --no-flash-unsloth --no-image-h3 --no-transcribe --no-lfm25 --no-lfm3 --no-inkling --no-muse-glimmer --no-qwen4-35b --no-qwen4-35b-fp8 --no-cyber-frost-35b --no-deepseek-v41 --no-mistral-5-nano --no-embeddings --no-clipstral --no-ocr --no-speech`
(or `--no-27b` on a flash box). A lane already installed is updated and not proved again.
On a box that boots a side lane (images, video, Kolibri, a Nemotron lane, Qwen3.8 Flash-Next FP4-Local, Ornith, Qwen3.8 Flash-Next Unsloth GGUF, MiniMax-H3-Image, the NVIDIA Nemotron Transcribe lane, a Liquid AI lane, a TensorFold lane), a run
brings up to date the text lane the box served last; left out by its flag, or not prepared, that lane gets its units only, at
the release's pins, none of its downloads, and the box keeps its port, cache and binds, while the
other text lane follows its own rule (since v1.37.7). Its way back is a Load from the cockpit;
`./install.sh --with-<lane>` prepares it whole instead, and that run fetches it all at once. The uninstall of a side lane gives the boot back only to a text lane that can start, its
image and its checkpoint on the box.

**A box with no lane at boot stays so** (since v1.59.1): somebody ran `sudo systemctl disable` on the lane that had
the boot, or a side lane at boot was uninstalled with no text lane that can start, and the cockpit says "no lane starts
at boot; load one from Lanes". A plain run brings its units, proxy, cockpit and lanes up to date, starts no lane, gives
the boot to none and fetches no lane's weights, and its end says how to load one: a Load from the cockpit (or
`./switch-model.sh <target>`), which makes it the boot lane, or `sudo systemctl start <its unit>`, which leaves the boot
as it is. opencode's default stays on the lane it names. The same run on a box where a lane serves that is not its boot
lane (started with `systemctl start`, or still loading) neither stops it nor starts another, and leaves the boot as it
was. `MODEL_CHOICE=<target> ./install.sh` and `--recommended` make their lane the boot lane and start it;
`--with-<lane>` and `--all-weights` install their lanes whole now and start none, as on a box that boots a side lane.
What tells such a box from an install cut before its end is `~/.config/qwen38/text-lane`, the text lane the box had at
boot last, written once its unit is enabled; `./uninstall.sh` removes it with the units.

**A boot lane stopped by hand stays stopped** (since v1.60.0): the 27B or the flash lane, enabled at boot and stopped from
the cockpit or a terminal, is left so by an update, which brings the rest up to date, starts no lane and says so, first and
last, with the way to start it; it still starts with the box. systemd says that it was stopped: inactive after a run that
ended well, or failed by a signal's hand while its start waited for the GPU's memory. A lane that failed, one the boot has
not reached, and one the update itself stopped and was cut before it answered again (a mark it leaves in
`~/.config/qwen38/install-starts`) are started as before, and so is the lane `MODEL_CHOICE=`, `--recommended` or
`RESTART_ENGINE=1` ask for.

Since v1.36.0 a run lists, before its first step, what it keeps and what it moves against what
the release recommends (`./install.sh --plan` prints the list alone and changes nothing), and
writes down in `~/.config/qwen38/installed.json` the release it installed and the choices it
recorded. A value that only an older release's default put on the box, and that nothing records
as chosen, moves to today's default; the list gives the variable that keeps it.
`./install.sh --recommended` gives the box what a new one gets: every setting of the list but the
port, the HF cache and the PLE folder moves to the recommended value, your choices too, and the
lanes, opencode and the cockpit an earlier `--no-*` left out come back (`--plan --recommended`
lists what it moves and changes nothing). A new 128 GB box serves the Qwen4 35B-A3B lane since
v1.63.0, so on a 128 GB box the run makes the 27B the boot lane where a lane beside it booted,
updates and proves it, then loads the Qwen4 lane at its end as the cockpit's Load does it
(`prepare-lane.sh`, `switch-model.sh`), the 27B its fallback when the Qwen4 lane does not come
up; a box that boots the Qwen4 lane keeps it. A 64 GB box ends on Bolt, as a new one does.
`MODEL_CHOICE=`, `--no-qwen4-35b`, `--no-service` and `--no-start` keep the 27B.

Your choices survive the upgrade: the API key, the patched template, your own systemd drop-ins
under `/etc/systemd/system/qwen38-sglang.service.d/`, the opencode on/off choice (v1.5.9), and (since v1.3) the installed target
model, port and HF cache location, which are read from the installed unit (v1.4: units; a box
serving the flash target keeps it, exactly like a 27B choice). The unit itself is
rewritten on the repo's current flags (the previous one is backed up to
`~/.config/qwen38/<unit>.bak-preupdate`) and the service restarts on the new
config when something it reads changed. Since v1.52.0 an update downloads nothing large: a new unit
that needs an image, a checkpoint, a draft or a runtime the box does not have waits beside the one in place,
the lane keeps serving what it served, and its next Load downloads what it lacks and puts the new unit in
place ([install.md](install.md#what-an-update-does)). v1.3 -> v1.4 changes nothing by itself for a 27B box: the flash stack is only
downloaded and installed when you ask for it (`MODEL_CHOICE=flash`), and the regenerated
`opencode.json` gains an `xhigh` reasoning-effort variant. v1.4 -> v1.5 moves the flash
lane from vLLM to SGLang (working prefix caching; the upgrade keeps your port, cache and
model choices and regenerates the launch script on the new engine; the first boot writes
the 52 GB PLE backing file). **v1.7 -> v1.8 moves the flash lane onto the official image
and off this repo's overlay**: the upgrade pulls one 15 GB image, builds nothing, deletes
the previous N-gram table file so the next boot writes a fresh one (~12 min), and serves 4
concurrent requests instead of 1. It also raises that lane's one-prompt ceiling from 128,000
to 200,000 tokens and its opencode limits with it, so an agent client will start sending
longer conversations: that is measured, not assumed (needle 3/3 at 120K and 1/1 at 200K, host
memory floor 12.6 GiB). The rollback was `OVERLAY_FLASH=1 ./install.sh` until v1.18.7, which
retired it (the launcher of v1.8 does not fit the v1.7 image); the v1.7 path shipped whole in
v1.7.2. **27B boxes were untouched by
v1.8**, on purpose at the time; v1.14 moved that lane to the official image too, after
measuring both reasons it had stayed behind. Upgrading from v1.2.x also removes the deprecated Claude Code warmup drop-in if you had
installed it, and no longer writes `claude-code.env`: an existing copy keeps working and will
never be overwritten again (earlier versions regenerated it on every install, losing any
customization), but it is unmaintained; the supported client config is `opencode.json`. v1.1 → v1.2 downloads the ~4 GB
DFlash2 draft (up to v1.13 it also built a local serving image; v1.14 serves the official
one instead). Going back to the locally built image of v1.13 and earlier means going back to v1.13:
`SERVE_IMAGE=qwen38-dflash2:v1.2.3 ./install.sh` serves that tag if it is still on the box
(`docker images qwen38-dflash2`), but this version deletes the files that build it, so
`git checkout v1.13.0 && ./install.sh` is the path that works whether or not the image
survived. Nothing measured on this hardware argues for going back. To return to the DSpark config: `git checkout v1.1 && ./install.sh`.
Change history: [CHANGELOG.md](../CHANGELOG.md).

[Back to the README](../README.md)
