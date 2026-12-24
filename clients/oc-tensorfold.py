#!/usr/bin/env python3
"""The TensorFold lanes' opencode providers, in one place.

install.sh's generator writes each into the opencode config once its lane is installed, and
switch-model.sh adds it to a config written before that, so both take it from here and the two
cannot drift. One provider per lane (qwen4-35b-fp8 for Qwen4 35B-A3B FP8, cyber-frost-35b for
Cyber-Frost 35B FP8): each lane serves its own model, with the same window.

Usage: oc-tensorfold.py <base_url> <api-key file> <ctx> <out> <name> [qwen4-35b-fp8|cyber-frost-35b]
prints {"provider": {"<lane>": ...}}, the shape oc-merge-limits.py --add-providers reads.

<ctx> <out> is the lane's pair (oc-limits.sh <lane>), its window deciding: the limits for opencode 1.x and 2 alike.
"""
import json
import sys

# Both lanes render Qwen's chat template for Qwen4 (Qwen4-35B-A3B-FP8's tokenizer-compat/chat_template.jinja, read at
# the pinned revision), which takes reasoning_effort xhigh, high, low or off and reasons at high unasked; TensorFold takes
# a reasoning_effort of none, minimal, low, medium, high, xhigh or max and refuses any other, off among them (its
# fields.zig), none turning the reasoning off. Four variants, the template's four levels, each by the name TensorFold
# takes, in chat_template_kwargs as on the other lanes (TensorFold reads the level there when the request has none at its
# top): high, the default, first as a picker lists it, then the others from the lowest, the template's off sent as none.
# The proxy maps the levels other clients send onto the same four (keepalive-proxy.py, qwen4_effort).
LEVELS = {"high": "high", "off": "none", "low": "low", "xhigh": "xhigh"}

# Each lane's provider title and served model. Cyber-Frost 35B FP8 last, as everywhere: a variant whose refusals its
# authors reduced (its card), never a box's default.
LANES = {"qwen4-35b-fp8": ("Qwen4 35B-A3B FP8 (DGX Spark)", "qwen4-35b-a3b-fp8"),
         "cyber-frost-35b": ("Cyber-Frost 35B FP8 (DGX Spark)", "cyber-frost-35b-fp8")}


def provider(base_url, key_file, ctx, out, name, lane="qwen4-35b-fp8"):
    """The provider block. The model reads images (the unit's --vision, 20 a request at most), so opencode may attach
    one."""
    title, served = LANES[lane]
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": title,
        "options": {"baseURL": base_url, "apiKey": f"{{file:{key_file}}}"},
        "models": {served: {
            "name": name,
            "limit": {"context": ctx, "input": ctx, "output": out},
            "variants": {lvl: {"chat_template_kwargs": {"reasoning_effort": sent}} for lvl, sent in LEVELS.items()},
            "attachment": True,
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        }},
    }


def main():
    if len(sys.argv) not in (6, 7) or (len(sys.argv) == 7 and sys.argv[6] not in LANES):
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
    base_url, key_file, ctx, out, name = sys.argv[1:6]
    lane = sys.argv[6] if len(sys.argv) == 7 else "qwen4-35b-fp8"
    try:
        ctx, out = int(ctx), int(out)
    except ValueError:
        print("ctx and out are token counts", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"provider": {lane: provider(base_url, key_file, ctx, out, name, lane)}}, indent=2))


if __name__ == "__main__":
    main()
