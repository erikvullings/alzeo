#!/usr/bin/env python3
"""Check this release's Nano measurements offline with Python 3.12 and NumPy.

The input directory contains the numeric files from the release. All Python
code comes from this checkout. This verifies records and arithmetic, without
rerunning inference or rescoring the original answers.
"""

import argparse
import hashlib
import json
import math
import re
import runpy
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "4358ff5d4f71ae597a98263263e676c117416d35ddf920fe27188c143cdf9248"
FILES = frozenset(
    "nano-" + name + ".json"
    for name in (
        "batches",
        "context",
        "diagnostics",
        "evidence",
        "first",
        "instructions",
        "l2",
        "performance",
        "profiles",
        "residency",
        "target-replication",
        "target-v1",
        "w2",
        "warmup",
    )
) | {"nano-loader.jsonl"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, size=4_000_000):
    require(
        path.is_file() and not path.is_symlink(), f"Missing or linked file {path.name}"
    )
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    require(0 < len(raw) <= size, f"Unexpected size for {path.name}")
    return raw


def verify_files(root):
    manifest = read(root / "nano-SHA256SUMS", 4096)
    require(
        hashlib.sha256(manifest).hexdigest() == MANIFEST,
        "Check the release tag and nano-SHA256SUMS",
    )
    pins = {}
    for line in manifest.decode("ascii").splitlines():
        digest, name = line.split("  ")
        require(name in FILES and name not in pins, "Unexpected file list")
        require(
            hashlib.sha256(read(root / name)).hexdigest() == digest,
            f"Digest mismatch for {name}",
        )
        pins[name] = digest
    require(pins.keys() == FILES, "Incomplete manifest")
    return pins


def checker(name):
    return runpy.run_path(str(HERE / f"check-nano{name}.py"))


TARGET = "MistralLarge5ForConditionalGeneration"
MTP = "MistralLarge5MTP"
WIDTHS = {
    "torch.bfloat16": 2,
    "torch.float32": 4,
    "torch.int32": 4,
    "torch.uint8": 1,
    "torch.float8_e4m3fn": 1,
    "torch.float8_e8m0fnu": 1,
}


def tensor(value):
    require(type(value) is list and len(value) == 7, "Invalid tensor record")
    kind, dtype, shape, strides, size, digest, first = value
    require(kind in ("parameter", "buffer") and dtype in WIDTHS, "Unknown tensor type")
    require(
        type(shape) is type(strides) is list and len(shape) == len(strides) <= 4,
        "Invalid tensor rank",
    )
    require(
        all(type(d) is int and d >= 0 for d in shape)
        and all(type(d) is int and d > 0 for d in strides),
        "Invalid dimensions or strides",
    )
    require(
        type(size) is int and size == math.prod(shape) * WIDTHS[dtype],
        "Invalid tensor byte count",
    )
    require(
        isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
        "Invalid tensor hash",
    )
    if size == 0:
        require(
            shape == [0] and digest == hashlib.sha256(b"").hexdigest(),
            "Invalid empty tensor",
        )
    require(
        isinstance(first, str) and re.fullmatch(r"[a-zA-Z0-9_.]+", first),
        "Invalid tensor alias",
    )


def family(component, name, stock, alzeo):
    require(
        stock[:2] == alzeo[:2] and stock[6] == alzeo[6] and stock[5] != alzeo[5],
        "Unexpected layout change",
    )
    if component == TARGET and re.fullmatch(
        r"language_model\.model\.layers\.\d+\.self_attn\.wqkv_gate\.weight", name
    ):
        require(
            stock[:3] == ["parameter", "torch.bfloat16", [18432, 3072]]
            and len(alzeo[2]) == 2
            and alzeo[2][1] == 16
            and alzeo[2][0] > 0,
            "Invalid GDP layout",
        )
        return "GDP"
    prefix = "language_model." if component == TARGET else ""
    require(
        re.fullmatch(
            re.escape(prefix)
            + r"model\.layers\.\d+\.mlp\.experts\.routed_experts\.w2_weight",
            name,
        )
        and stock[:3] == ["parameter", "torch.int32", [512, 256, 1536]]
        and stock[:5] == alzeo[:5],
        "Unexpected W2 layout or family",
    )
    return "W2"


def loaded(rows):
    counts, matches, changes = Counter(), Counter(), Counter()
    seen = {}
    for phase, component, name, stock, alzeo in rows:
        key = phase, component
        require((*key, name) not in seen, "Duplicate loader record")
        require(
            isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_.]+", name),
            "Invalid tensor name",
        )
        tensor(stock)
        tensor(alzeo)
        seen[phase, component, name] = stock, alzeo
        counts[key] += 1
        matches[key] += stock == alzeo
        if stock != alzeo:
            require(phase == "ready", "Different tensors at load")
            changes[component, family(component, name, stock, alzeo)] += 1
    for (phase, component, name), pair in seen.items():
        for i, record in enumerate(pair):
            alias = phase, component, record[6]
            require(alias in seen and seen[alias][i] == record, "Inconsistent alias")
        require(
            ("loaded", component, name) in seen, "Tensor missing before preparation"
        )
    for component, size, same in ((TARGET, 1298, 1238), (MTP, 43, 42)):
        for phase, expected in (("loaded", size), ("ready", same)):
            key = phase, component
            require(
                counts[key] == size and matches[key] == expected,
                f"Unexpected layout counts {key}",
            )
    require(len(counts) == 4, "Unknown loader component")
    require(
        changes == {(TARGET, "GDP"): 32, (TARGET, "W2"): 28, (MTP, "W2"): 1},
        "Layout families differ",
    )
    return sum(matches[k] for k in counts if k[0] == "loaded")


def diagnostics(tasks, scores):
    warnings = []
    for side, index in (("stock", 1), ("alzeo", 2)):
        for name, rows in tasks.items():
            value = sum(r[index] for r in rows) / (2 * len(rows))
            require(
                math.isclose(
                    scores[name][side]["mean"], value, rel_tol=0, abs_tol=1e-12
                ),
                f"Score mismatch for {name}",
            )
        tool = scores["tool"][side]["benchmark"]
        cases = tool["scenarios"]
        ids = [f"TC-{i:02}" for i in range(1, 110)]
        require(set(ids) == set(cases), "Tool scenario list")
        points = [cases[k]["points"] for k in ids]
        require(
            points == [r[index] for r in tasks["tool"]]
            and sum(points) == tool["total_points"],
            "Tool scenario points",
        )
        count = sum(cases[k]["warning"] for k in ids)
        require(count == tool["warnings"], "Tool warnings")
        warnings.append(count)
    return warnings


def decisions(numeric, original, follow, tasks):
    first = numeric["initial"]["checks"]
    require(
        len(first) == 10
        and all(
            numeric[k]["checks"].keys() == first.keys()
            for k in ("combined", "independent")
        ),
        "Incomplete numeric gates",
    )
    require(
        all(original["checks"][k] == v for k, v in first.items()),
        "Initial numeric decisions disagree",
    )
    caps = {k: v for k, v in original["checks"].items() if k not in first}
    require(set(caps) == set(tasks["GATES"]), "Incomplete task gates")
    require(
        follow["results"]["v1"]["checks"] == caps, "Initial task decisions disagree"
    )
    for title, checks in (
        ("Initial numeric", first),
        ("Initial tasks", caps),
        ("Fresh excerpts", numeric["independent"]["checks"]),
        ("All excerpts", numeric["combined"]["checks"]),
    ):
        missed = [k for k, passed in checks.items() if not passed]
        print(
            f"{title:<18} {sum(checks.values())}/{len(checks)}"
            + ("   missed " + ", ".join(missed) if missed else "")
        )
    print(
        "KL to the same reference, nats per token. Upper bounds apply to Alzeo minus stock."
    )
    for key in ("initial", "independent", "combined"):
        bound = numeric[key]["bound"]
        level = "97.5%" if bound == "upper975" else "95%"
        for policy in ("all", "ragged"):
            kl = numeric[key]["results"][policy]["kl"]
            print(
                f"KL {key:<12} {policy:6}  {kl['stock']:.7f} / {kl['alzeo']:.7f}  "
                f"delta {kl['difference']:+.7f}  upper {level} {kl[bound]:+.7f}"
            )
    print(
        "IFEval strict. B4 censors run B at 4,096 tokens. Counts include repeated prompts in pooled rows."
    )
    for name, view in follow["results"].items():
        a, b = view["totals"][:2]
        print(
            f"IFEval {name:<9} {a:>5} / {b:<5} out of {view['attempts']:<5}"
            f"   one-sided lower bound {view['ifeval']['lower95']:+.2%}"
        )
    print(
        f"Excess cutoffs for A+B4, lower 95% bound   {follow['results']['a+b4']['cuts']['lower95']:+.2%}"
    )
    gates = {key: follow["results"][key]["checks"] for key in tasks["REQUIRED"]}
    repeated = tasks["passes"](gates, follow["results"]["a+b4"]["cuts"]["lower95"])
    fresh = all(
        all(numeric[k]["checks"].values()) and numeric[k]["passed"]
        for k in ("combined", "independent")
    )
    return (
        fresh
        and repeated
        and follow["follow_up_passed"]
        and all(v for k, v in caps.items() if k != "ifeval")
    )


def verify(root, verbose):
    pins = verify_files(root)
    print(f"Matched {len(pins)} files. Paired values show stock / Alzeo.")
    count = loaded(map(json.loads, read(root / "nano-loader.jsonl").splitlines()))
    print(f"Loader entries equal before layout changes   {count}")
    numeric, tasks = checker("-target"), checker("-instructions")
    base = tasks["BASE"]
    require(pins["nano-evidence.json"] == tasks["INITIAL"], "Mixed study versions")
    data = base["load"](root / "nano-evidence.json", tasks["INITIAL"])
    warnings = diagnostics(
        data["tasks"], json.loads(read(root / "nano-diagnostics.json"))["tasks"]
    )
    print(f"Tool Eval Bench warnings   {warnings[0]} / {warnings[1]}")
    for name, rows in data["tasks"].items():
        a, b = (sum(r[j] for r in rows) / (2 * len(rows)) for j in (1, 2))
        print(f"{name:<18} {a:6.2%} / {b:6.2%}   {len(rows)} items")
    speed = checker("-speed")["report"](root / "nano-performance.json")
    service = checker("-service")
    other = (
        service["report"](root),
        service["warmup_report"](root),
        checker("-memory")["report"](root),
    )
    if verbose:
        print(speed, *other, sep="\n")
    else:
        print(
            "\n".join(
                line
                for line in speed.splitlines()
                if line.startswith(
                    ("Selected starts", "Best per row", "Solo ", "Total ", "Totals ")
                )
            )
        )
    print("Recomputing paired intervals and decision rules...", flush=True)
    first = pins["nano-target-v1.json"]
    v1 = numeric["load"](root / "nano-target-v1.json", first)
    require(data["target"] == v1["original"], "Original numeric inputs disagree")
    later = numeric["load"](
        root / "nano-target-replication.json",
        pins["nano-target-replication.json"],
        first,
    )
    instructions = tasks["load"](
        root / "nano-instructions.json", pins["nano-instructions.json"], data
    )
    return decisions(
        numeric["verify"](v1, later),
        base["recompute"](data),
        tasks["verify"](data, instructions),
        tasks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="Directory holding nano-SHA256SUMS and the measurements",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include speed, first turn and memory tables",
    )
    args = parser.parse_args()
    try:
        ok = verify(args.folder, args.verbose)
    except (
        ImportError,
        OSError,
        TypeError,
        KeyError,
        ValueError,
        IndexError,
        ZeroDivisionError,
    ) as exc:
        parser.error(str(exc))
    print("Follow-up criteria met." if ok else "Follow-up criteria missed.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
