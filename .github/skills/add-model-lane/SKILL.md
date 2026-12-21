---
name: add-model-lane
description: Use when adding a model lane to Alzeo or adding a checkpoint alternative to an existing lane, from source review through integration and verification.
---

# Add an Alzeo model lane

## 1. Verify the model and serving path

Read `CONTRIBUTING.md`, `docs/repo-map.md`, and the closest lane installer,
unit, documentation and tests. Establish whether the request adds a lane or
an alternative target, and preserve the existing default unless the request
changes it.

Verify each model and draft from its publisher's model card and immutable
revision. Record the license, access requirements, architecture, modality,
tokenizer, quantization and checkpoint size. Verify that the chosen engine
and pinned image support that exact checkpoint and hardware. Treat a guide,
draft pull request, or model-card claim as a starting point, not proof that
the pinned engine serves it. If the required support or source cannot be
verified, state the blocker and keep the lane unshipped.

Screen the model's stated behavior and intended use before connecting it to
Alzeo's agent clients. Choose a model with ordinary safeguards intact; do not
integrate checkpoints explicitly modified to remove safety refusals for
operational cyber assistance or abuse.

## 2. Integrate the complete lane path

Trace the nearest lane through install, on-demand preparation, checkpoint
fetch, switch, run, client setup, cockpit, resource accounting and uninstall.
Reuse existing engine helpers. Update every relevant registry, target list,
unit conflict list, memory-fit rule, client limit, dashboard selector and
documentation in the same change; read the drift tests to find the full set.

Pin the checkpoint and engine image. Make fetch and serve use the same
revision, check disk and memory before downloading or loading, keep secrets
out of command arguments, and preserve the one-engine-at-a-time contract.

For an alternative checkpoint, follow an existing multi-target installer such
as `lanes/install-qwen4-35b.sh` and its `switch-model.sh` path. Pin each
target and any compatible draft separately, preserve the selected checkpoint
on updates, and keep the original default unless requested otherwise. Register
the target in preparation, fetch, switch, client and cockpit paths as needed.
`--fetch` must not change the served target or boot state; where supported,
`--clients` must follow the installed unit without changing the boot state.
Switching back must restore the original target without disturbing another
lane.

## 3. Test and prove the change

Add focused offline tests for rendered units, pinned targets, selection,
resource guards and failure paths, following the nearest lane's test pattern.
Run those tests and the applicable CI gates in `docs/TESTING.md`; report
skipped gates explicitly. Run `tools/check-pins.sh` when network access is
available.

Before testing on shared hardware, inspect its current workloads and available
resources; get authorization before disrupting them. On the reference box,
prove every target starts and generates through the exposed API, exercise
requested modalities and tool use, and verify switching and returning. Where
the hardware and test window permit, run `bench/bench.sh` and
`bench/bench-matrix.sh` using the served model and the methodology in
`docs/BENCHMARKS.md`. Record the model and draft revisions, image and engine
revisions, flags, hardware, sample protocol and measured results in the lane
documentation and benchmark record; distinguish throughput from quality and
report incomplete runs. Do not describe an unmeasured lane as shipped or
claim an untested capability.
