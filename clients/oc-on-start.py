#!/usr/bin/env python3
"""Follow a temporary Nano selection back to a managed text engine on startup."""

import contextlib
import os
from pathlib import Path
import runpy
import subprocess
import sys

CLIENTS = Path(__file__).absolute().parent
CFG = Path.home() / ".config/qwen38"
MARK = CFG / "nano-client-on-start"
BOX = CFG / "opencode.json"
WEB = CFG / ".nano-web-restart"
NANO = "mistral-5-nano"


def run(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, timeout=25, **kwargs)


def restore(path, lane, point, fit):
    ocm = point["ocm"]
    cfg = ocm.load(ocm.read(str(path)))
    if not isinstance(cfg, dict):
        return
    previous = NANO + "/" + NANO
    if cfg.get("model") != previous or not ocm.manages_selection(str(path), cfg):
        return
    if not ocm.nano_available(str(path), cfg):
        return
    point["point"](str(path), lane, "", "", False)
    doc = ocm.load(ocm.read(str(path)))
    selected = doc.get("model")
    if not selected or selected == previous:
        return
    provider, _, model = selected.partition("/")
    bounds = ocm._dig(doc, "provider", provider, "models", model, "limit") or {}
    ctx, inp, out = (bounds.get(k) for k in ("context", "input", "output"))
    if not isinstance(ctx, int) or ctx < 1:
        return
    if isinstance(out, int) and fit["v2_shape"](ctx, inp):
        ctx = fit["safe_prompt"](ctx, inp, out)
    keep = run(str(CLIENTS / "oc-limits.sh"), "--preserve", str(ctx), capture_output=True)
    merge = ocm.merge_compaction_v2 if os.environ["OC_MAJOR"] == "2" else ocm.merge_compaction
    if merge(str(path), int(keep.stdout), expected=selected):
        raise RuntimeError("could not restore compaction")


def synchronize(unit):
    if (CFG / "opencode.off").exists() or not MARK.is_file() or MARK.is_symlink():
        return
    receipt = MARK.read_bytes()
    repo, boot = receipt.decode().splitlines()
    if Path(repo) != CLIENTS.parent or boot not in ("0", "1"):
        raise ValueError("invalid Nano startup marker")
    if unit == "qwen38-mistral-5-nano.service":
        if boot == "1":
            run("/bin/bash", str(CLIENTS.parent / "switch-model.sh"), NANO, "--select")
        return
    point = runpy.run_path(str(CLIENTS / "oc-point-default.py"))
    ocm = point["ocm"]
    # Auxiliary, image and video services never select a chat provider.
    targets = {"qwen38-" + x + ".service": x for x in ocm.OURS if x not in ("qwen38", "flashnext", NANO)}
    targets.update({"qwen38-sglang.service": "27b", "qwen38-flash.service": "flash"})
    if unit not in targets:
        return
    major = CFG / "opencode.major"
    os.environ["OC_MAJOR"] = major.read_text().strip() if major.is_file() else "1"
    fit = runpy.run_path(str(CLIENTS / "oc-fit-limits.py"))
    folder = Path.home() / ".config/opencode"
    paths = [p for p in (BOX, folder / "opencode.json", folder / "opencode.jsonc") if p.is_file()]
    for path in paths:
        before = path.read_bytes()
        try:
            restore(path, targets[unit], point, fit)
        finally:
            if path.read_bytes() != before:
                WEB.touch(mode=0o600)
    if WEB.exists():
        if BOX.is_file() and any((CFG / d).is_dir() for d in ("pi", "omp")):
            run(sys.executable, "-IB", str(CLIENTS / "pi-gen.py"), "--config", str(BOX), "--out", str(CFG))
        if not subprocess.run(["systemctl", "is-active", "--quiet", "opencode-web.service"], timeout=5).returncode:
            run("sudo", "-n", "systemctl", "restart", "opencode-web.service")
        WEB.unlink(missing_ok=True)
    if boot == "0" and MARK.is_file() and MARK.read_bytes() == receipt:
        MARK.unlink()


if __name__ == "__main__":
    # Keep provider details and client paths out of the system journal.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        synchronize(sys.argv[1])
