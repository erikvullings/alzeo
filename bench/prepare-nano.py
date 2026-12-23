#!/usr/bin/env python3
"""Recreate the five fixed Nano task sets offline with Python 3.12 and Pillow 13.

Bring your own upstream data and font. No API calls or generated code execution.
Only the requests go to a model. Keep the keys separate.
"""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import random
from pathlib import Path

MODEL = "mistral-5-nano"
LETTERS = "ABCD"
SIZES = {"mmlu": 1140, "vision": 128, "gsm": 512, "ifeval": 541, "humaneval": 164}
MANIFEST = "1a5286985d266e2e08dc764bb8de04fff4a2307e86a874306e62040c9c83fefa"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
FONT_SHA = "3a3c502eeff669a231549e80df9f7c49de109bafe303170409e905d0b31a38fe"
SOURCES = {
    "HumanEval.jsonl.gz": (
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
    ),
    "gsm8k-test.jsonl": (
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    ),
    "mmlu.csv": (
        "15b6785d49e0012602e089558a7a0dfb916baf97e9295aa25b48062f13c6afbb",
        "https://openaipublic.blob.core.windows.net/simple-evals/mmlu.csv",
    ),
    "ifeval_input_data.jsonl": (
        "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
        "https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
    ),
}


def verified(path, digest):
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024)
        if stream.read(1) or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Check the size and SHA-256 of {path.name}")
    return raw


def lines(raw):
    return [json.loads(row) for row in raw.splitlines()]


def chat(content, i, vision=False):
    return {
        "model": MODEL,
        "seed": 71000 + i,
        "temperature": 0.0 if vision else 1.0,
        "max_tokens": 2048 if vision else 4096,
        "top_p": 1.0,
        "min_p": 0.0 if vision else 0.005,
        "reasoning_effort": "high",
        "stream": False,
        "messages": [{"role": "user", "content": content}],
    }


def choices(options):
    return "\n".join(f"{letter}. {item}" for letter, item in zip(LETTERS, options, strict=True))


def mmlu(raw):
    rng = random.Random(13270)
    items = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    for subject in sorted({t["Subject"] for t in items}):
        for idx in rng.sample([i for i, x in enumerate(items) if x["Subject"] == subject], 20):
            item = items[idx]
            prompt = (
                f"Choose the correct answer to this question about {subject.replace('_', ' ')}. Respond with A, B, C or D.\n\n"
                + item["Question"]
                + "\n"
                + choices([item[k] for k in LETTERS])
                + "\nAnswer:"
            )
            yield (
                {
                    "model": MODEL,
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "stream": False,
                    "prompt": prompt,
                },
                {"source": idx, "group": subject, "answer": item["Answer"]},
            )


def gsm(raw):
    items = lines(raw)
    for i, idx in enumerate(random.Random(70513).sample(range(300, 1319), 512)):
        item = items[idx]
        prompt = (
            item["question"]
            + "\n\nGive the final numerical answer on the last line in the form #### 123, with the correct number in place of 123. Do not include units on that line."
        )
        yield (
            chat(prompt, i),
            {
                "source": idx,
                "group": "gsm",
                "answer": item["answer"].rsplit("#### ", 1)[1],
            },
        )


def ifeval(raw):
    for i, item in enumerate(lines(raw)):
        yield (
            chat(item["prompt"], i),
            {"source": i, "group": "ifeval", "key": item["key"]},
        )


def humaneval(raw):
    for i, item in enumerate(lines(gzip.decompress(raw))):
        prompt = (
            "Write a complete Python solution satisfying this function specification. Include any necessary imports and the whole function. Give only a single Python code block, without examples or tests.\n\n```python\n"
            + item["prompt"]
            + "\n```"
        )
        yield (
            chat(prompt, i),
            {"source": i, "group": "humaneval", "task": item["task_id"]},
        )


def visual_case(rng, group, j, font_bytes):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (512, 384), "white")
    d = ImageDraw.Draw(im)
    palette = {
        "red": "#e21e21",
        "green": "#108e3a",
        "blue": "#004ee0",
        "yellow": "#ffd304",
    }

    def circle(x, y, r, color):
        d.ellipse((x - r, y - r, x + r, y + r), fill=palette.get(color, color))

    if group == "digits":
        truth = "".join(map(str, rng.choices(range(10), k=5)))
        font = ImageFont.truetype(
            io.BytesIO(font_bytes),
            rng.randrange(85, 125),
        )
        d.text(
            (256 + rng.randrange(-34, 35), 192 + rng.randrange(-80, 81)),
            truth,
            anchor="mm",
            font=font,
            fill="#1b1b25",
        )
        distract = []
        for pos in rng.sample(range(5), 3):
            digit = rng.choice([n for n in "0123456789" if n != truth[pos]])
            distract.append(truth[:pos] + digit + truth[pos + 1 :])
        prompt = "What sequence of digits is printed in the image?"
    elif group == "count":
        n = 3 + j % 8
        truth = str(n)
        distract = rng.sample([str(m) for m in range(max(n - 3, 1), n + 4) if m != n], 3)
        for pos in rng.sample(range(12), n):
            circle(
                64 + 128 * (pos % 4) + rng.randint(-18, 18),
                64 + 128 * (pos // 4) + rng.randint(-18, 18),
                rng.randint(21, 37),
                "#161633",
            )
        prompt = "How many dark circles are in the image?"
    elif group == "color":
        names = list(palette)
        truth = names.pop(j % 4)
        distract = names
        circle(rng.randint(140, 370), rng.randint(135, 246), rng.randint(70, 124), truth)
        prompt = "What color is the filled circle?"
    elif group == "position":
        names = ["to the left", "to the right", "above", "below"]
        truth = names.pop(j % 4)
        distract = names
        dx, dy = [(-1, 0), (1, 0), (0, -1), (0, 1)][j % 4]
        sep = rng.randint(75, 115)
        x, y = 256 + rng.randint(-51, 51), 192 + rng.randint(-21, 21)
        x0, y0 = x - sep * dx, y - sep * dy
        d.rectangle((x0 - 39, y0 - 39, x0 + 39, y0 + 39), fill=palette["blue"])
        circle(x + sep * dx, y + sep * dy, 40, "red")
        prompt = "Where is the red circle relative to the blue square?"
    else:
        raise ValueError(group)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png = buf.getvalue()
    if Image.open(io.BytesIO(png)).info:
        raise ValueError("Unexpected PNG metadata")
    return png, prompt, truth, distract


def vision(font_bytes):
    rng = random.Random(53284)
    seen = set()
    for g, group in enumerate(("digits", "count", "color", "position")):
        destinations = list(range(4)) * 8
        rng.shuffle(destinations)
        order = list(range(32))
        rng.shuffle(order)
        for k, pos in enumerate(destinations):
            png, prompt, truth, options = visual_case(rng, group, order[k], font_bytes)
            sha = hashlib.sha256(png).hexdigest()
            if sha in seen:
                raise ValueError("Repeated image")
            seen.add(sha)
            rng.shuffle(options)
            options.insert(pos, truth)
            if len(set(options)) != 4:
                raise ValueError("Duplicate choice")
            i = 32 * g + k
            msg = (
                prompt
                + "\n"
                + choices(options)
                + "\nReturn only the letter of the correct option (A, B, C or D)."
            )
            data = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            content = [
                {"type": "text", "text": msg},
                {"type": "image_url", "image_url": {"url": data}},
            ]
            yield (
                chat(content, i, True),
                {"source": i, "group": group, "answer": LETTERS[pos], "png": sha},
            )


def dump(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def build(directory, font):
    sources = {name: verified(directory / name, sig) for name, (sig, _) in SOURCES.items()}
    tasks = {
        "mmlu": mmlu(sources["mmlu.csv"]),
        "vision": vision(verified(font, FONT_SHA)),
        "gsm": gsm(sources["gsm8k-test.jsonl"]),
        "ifeval": ifeval(sources["ifeval_input_data.jsonl"]),
        "humaneval": humaneval(sources["HumanEval.jsonl.gz"]),
    }
    files = {}
    for name, rows in tasks.items():
        items = list(rows)
        if len(items) != SIZES[name] or len({key["source"] for _, key in items}) != len(items):
            raise ValueError(f"Check order and source identifiers for {name}")
        for column, kind in enumerate(("requests", "keys")):
            files[f"{name}.{kind}.jsonl"] = b"".join(dump(item[column]) for item in items)
    return files


def write(files, out):
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Request set mismatch. Check Python, Pillow, FreeType and PNG compression versions.")
    out.mkdir(mode=0o700)
    for name, data in {**files, "manifest.sha256": manifest}.items():
        with (out / name).open("xb") as f:
            f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-sources", action="store_true", help="List local names, SHA-256 and source URLs"
    )
    parser.add_argument("--font", type=Path, default=FONT)
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.list_sources:
        for name, (digest, url) in SOURCES.items():
            print(name, digest, url)
        return
    if not args.inputs or not args.output:
        parser.error("Provide the source directory and a fresh output directory")
    try:
        write(build(args.inputs, args.font), args.output)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(MANIFEST, args.output / "manifest.sha256")


if __name__ == "__main__":
    main()
