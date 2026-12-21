#!/usr/bin/env python3
"""Build a Nano provider with the context limit for the installed OpenCode.

Usage: oc-mistral-5-nano.py BASE_URL KEY_PATH INPUT OUTPUT LABEL
       oc-mistral-5-nano.py --limits INPUT OUTPUT
"""

import importlib.util
import json
import os
import sys

# Mistral's tokenizer reads the top-level effort, with high as its default.
LEVELS = ("high", "low", "max")
MODEL = "mistral-5-nano"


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
    return fit.v2_limits(MODEL, ctx, out)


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
    main()
