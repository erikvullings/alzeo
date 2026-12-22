#!/usr/bin/env python3
"""Build a Nano provider with the context limit for the installed OpenCode.

Usage: oc-mistral-5-nano.py BASE_URL KEY_PATH INPUT OUTPUT LABEL
       oc-mistral-5-nano.py --limits INPUT OUTPUT
       oc-mistral-5-nano.py --check-ceiling UNIT    (keepalive environment on stdin)
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

# Mistral's tokenizer reads the top-level effort, with high as its default.
LEVELS = ("high", "low", "max")
MODEL = "mistral-5-nano"


# The two dimensions are independent. Changing a shared budget never extends
# the per-request window. Only allow these exact values into the service.
# Each row holds the window, the OpenCode 1 prompt, the answer, and the
# smallest memory budget. OpenCode 2 derives limits from the same window.
WINDOWS = {
    "128k": (131_072, 74_000, 32_000, "0.615"),
    "256k": (262_144, 173_000, 64_000, "0.62"),
    "512k": (524_288, 435_000, 64_000, "0.635"),
    "1m": (1_048_576, 959_000, 64_000, "0.66"),
}
BUDGETS = {"compact": None, "shared": "0.74", "dedicated": "0.82"}
DEFAULT = ("1m", "dedicated")


def window_key(selector):
    for key, (window, *_) in WINDOWS.items():
        if selector in (key, str(window)):
            return key
    raise ValueError("choose a Nano window of 128k, 256k, 512k or 1m")


def service_values(key, budget):
    if key not in WINDOWS or budget not in BUDGETS:
        raise ValueError("invalid Nano window or memory profile")
    window, _, _, minimum = WINDOWS[key]
    return window, BUDGETS[budget] or minimum


def installed(path):
    """Read back the unit on refresh. Never execute it or copy arbitrary flags."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return DEFAULT
    return from_service(text)


def from_service(text):
    lines = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(("#", ";")))
    flags = [re.findall(rf"(?<!\S)--{flag}(?:=|[ \t]+)(\S+)", lines)
             for flag in ("max-model-len", "gpu-memory-utilization")]
    if not any(flags) and "--max-model-len" not in lines and "--gpu-memory-utilization" not in lines:
        return DEFAULT
    if all(len(values) == 1 for values in flags):
        key = window_key(flags[0][0])
        for budget in BUDGETS:
            if service_values(key, budget)[1] == flags[1][0]:
                return key, budget
    raise ValueError("unknown or conflicting Nano service flags, choose a profile explicitly")


def v2_input(context):
    """Keep the per-turn answer adaptive and distinguish the v2 shape."""
    return context - 1_000


def buffer_for(bounds):
    # OpenCode 2.5.1 caps the answer at 99% of limit.context minus the
    # measured history and padded new input. Keep about 8 Ki tokens of
    # answer space there. Its compaction.buffer is counted from limit.input.
    context = bounds.get("context")
    if context not in (129_000, 259_000, 519_000, 1_038_000):
        return None
    if bounds.get("input") != v2_input(context):
        return None
    answer_room = round(context * 0.99 / 1000) * 1000
    return bounds["input"] - answer_room + 8_192


def window_options():
    """The same profiles for the cockpit, the installer and the clients."""
    windows = {}
    reserve = _module("oc_fit_limits", "oc-fit-limits.py").COMPACTION_RESERVE
    for name, (window, ctx, out, _) in WINDOWS.items():
        bounds = limits(ctx, out, "2")
        windows[name] = {"tokens": window, "output": out, "compaction": bounds["input"] - buffer_for(bounds),
                         "compaction_v1": ctx - min(reserve, out),
                         "memory": {mode: float(service_values(name, mode)[1]) for mode in BUDGETS}}
    return windows


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def limits(ctx, out, major):
    """Reserve output and compaction margins for the installed OpenCode version."""
    if major != "2":
        return {"context": ctx, "input": ctx, "output": out}
    fit = _module("oc_fit_limits", "oc-fit-limits.py")
    for window, prompt, answer, _ in WINDOWS.values():
        if (ctx, out) == (prompt, answer):
            context = fit.v2_context(window)
            return {"context": context, "input": v2_input(context), "output": out}
    raise ValueError("unknown Nano prompt and output limits")


def provider(base_url, key_file, ctx, out, name, major=None):
    """The provider block. The model reads images, so opencode may attach one."""
    major = major if major is not None else os.environ.get("OC_MAJOR", "1")
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Mistral 5 Nano (DGX Spark)",
        "options": {"baseURL": base_url, "apiKey": f"{{file:{key_file}}}"},
        "models": {MODEL: {
            "name": name,
            "limit": limits(ctx, out, major),
            "variants": {lvl: {"reasoning_effort": lvl} for lvl in LEVELS},
            "attachment": True,
            "tool_call": True,
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        }},
    }


def _counts(*args):
    try:
        got = [int(a) for a in args]
    except ValueError:
        print("ctx and out are token counts", file=sys.stderr)
        sys.exit(2)
    if any(v <= 0 for v in got):
        print("ctx and out are token counts", file=sys.stderr)
        sys.exit(2)
    return got


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--pair":
        key = window_key(sys.argv[2])
        _, ctx, out, _ = WINDOWS[key]
        print(ctx, out, "local,", key.upper())
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--check-ceiling":
        # Never pass the unit environment through argv or echo it. A Flash
        # limit belongs to the old lane, even when it still serves.
        cap = _module("oc_fit_limits", "oc-fit-limits.py").ceiling_from_env(sys.stdin.read(), MODEL)
        if cap > 0:
            tokens, _ = service_values(*installed(sys.argv[2]))
            if cap < tokens:
                fits = [k.upper() for k, row in WINDOWS.items() if row[0] <= cap]
                action = f"Choose {fits[-1]} or smaller." if fits else "No Nano window fits this ceiling."
                print(f"Warning: PROMPT_CEILING_TOKENS={cap} limits requests through this proxy. "
                      f"OpenCode, pi/omp and claude-local can exceed it before compaction. {action}",
                      file=sys.stderr)
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--installed":
        print(*service_values(*installed(sys.argv[2])))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--profile":
        print(*service_values(*sys.argv[2:4]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--limits":
        ctx, out = _counts(*sys.argv[2:4])
        lim = limits(ctx, out, os.environ.get("OC_MAJOR", "1"))
        print(lim["context"], lim["input"], lim["output"])
        return
    if len(sys.argv) != 6:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
    base_url, key_file, ctx, out, name = sys.argv[1:6]
    ctx, out = _counts(ctx, out)
    print(json.dumps({"provider": {MODEL: provider(base_url, key_file, ctx, out, name)}}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"Nano settings error: {exc}")
