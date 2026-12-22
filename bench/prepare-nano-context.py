#!/usr/bin/env python3
"""Rebuild Nano's synthetic archive and the 39 completion requests offline.

Python 3.12 and mistral-common 2.0.0rc1. Supply the original tekken.json.
No inference, service connection, user content or API key is needed.
"""

import argparse
import array
import hashlib
import json
import random
import sys
from pathlib import Path

TOKENIZER = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
PINS = {
    "archive.bin": "758cea02a41b5633ad7284c5bb6b4d2d6d7346a6c950ad583ddf93cbb43e79ae",
    "cases.json": "df7ab947dfe636db98f3de2139a106940cc645b136aefbc61a533dbdb2f3691b",
    "group1.json": "486c3f705511f50e994429c1ecab06cc599cc756329f5ca5de75de32fcdb1ef7",
}
SIZE = 1 << 20
EVENTS = {13107: "Oslo", 104858: "Bergen", 262144: "Tromso", 524288: "Molde", 943718: "Vardo"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(rng):
    cities = "Leeds Dijon Metz Riga Vigo Bern Graz Split Genoa Cairo Kyoto Nice Porto Cork Delft Gent Aarau Pisa Troy Turin".split()
    actions = "stored packed shipped ordered moved inspected counted reported checked received".split()
    colours = "violet black silver yellow blue gold grey pink green red white".split()
    items = "crates boxes parcels bags envelopes booklets marbles cases cables chairs desks mirrors".split()
    # Tokenize batches separately. A token at a batch boundary can change if they are joined.
    for batch in range(32):
        yield "".join(
            f"Record {i}. {rng.choice(cities)} {rng.choice(actions)} {rng.randrange(1, 997)} "
            f"{rng.choice(colours)} {rng.choice(items)} in bay {rng.randrange(1, 75)}.\n"
            for i in range(batch * 2500, (batch + 1) * 2500)
        )


def prepare(source):
    require(hashlib.sha256(source.read_bytes()).hexdigest() == TOKENIZER, "Wrong tokenizer")
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_file(str(source))

    def encode(text):
        return tokenizer.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)

    probe = "Archive:\n\nReturn the value."
    req = ChatCompletionRequest(messages=[{"role": "user", "content": probe}], reasoning_effort="low")
    full = tokenizer.encode_chat_completion(req).tokens
    part = encode(probe)
    start = full.index(part[0])
    require(full[start:start + len(part)] == part, "Template mismatch")
    end = full[start + len(part):]
    rng = random.Random(31005041)
    codes = {city: str(rng.randrange(10000000, 99999999)) for city in EVENTS.values()}
    archive = full[:start] + encode(
        "The following archive lists shipping records and a few special museum labels. Keep their exact eight-digit identifiers.\n\n")
    for chunk in records(rng):
        archive.extend(encode(chunk))
        if len(archive) >= SIZE:
            break
    archive = archive[:SIZE]
    for pos, city in EVENTS.items():
        label = encode(f"\n\nSpecial museum label. The eight-digit identifier for the museum in {city} is {codes[city]}.\n\n")
        archive[pos:pos + len(label)] = label

    tokens = array.array("I", archive)
    require(tokens.itemsize == 4 and len(tokens) == SIZE, "Expected 32-bit token IDs")
    if sys.byteorder != "little":
        tokens.byteswap()
    data = tokens.tobytes()
    digest = hashlib.sha256(data).hexdigest()
    cases, cap = [], 1024
    for window in (32768, 131072, 524288, SIZE):
        positions = [pos for pos in EVENTS if pos + 1024 < window - cap]
        names = [EVENTS[pos] for pos in positions]
        suffix = encode("\n\nWhat are the eight-digit museum identifiers for the following cities in order? "
                        f"{', '.join(names)}. Answer with only the numbers separated by spaces, on a single line.")
        cases.append({"window": window, "suffix": suffix + end, "positions": positions,
                      "expected": [codes[city] for city in names]})
    meta = {"sha": digest, "probe": full, "probe_text": probe, "cases": cases, "cap": cap}
    branches = []
    for i, receipt in enumerate(random.Random(7871007).sample(range(10000000, 100000000), 32)):
        a, b = ("Bergen", "Oslo") if i % 2 else ("Oslo", "Bergen")
        suffix = encode(f"\n\nYour personal receipt number is {receipt}. What are the eight-digit museum identifiers "
                        f"for {a} and {b} in that order? Add your personal receipt number as a third number. "
                        "Answer with only these three numbers separated by spaces, on a single line.")
        branches.append({"i": i, "suffix": suffix + end, "expected": [codes[a], codes[b], str(receipt)]})
    group = {"sha": digest, "prefix": 196608, "cap": 512, "branches": branches}
    return {"archive.bin": data, "cases.json": json.dumps(meta, sort_keys=True, indent=2).encode(),
            "group1.json": (json.dumps(group, sort_keys=True, indent=2) + "\n").encode()}


def requests(archive, meta, group):
    """Send only the returned bodies to /v1/completions. Keep the answer keys offline."""
    common = dict(model="mistral-5-nano", temperature=0, stream=True, return_token_ids=True,
                  stream_options={"include_usage": True}, cache_salt="archivist-GB10-21")
    opts = dict(common, skip_special_tokens=False)
    for i, case in enumerate(meta["cases"]):
        n = case["window"] - meta["cap"]
        suffix = case["suffix"]
        yield f"{i}-recall", dict(opts, prompt=archive[:n - len(suffix)] + suffix, max_tokens=meta["cap"])
    yield "4-capacity", dict(opts, prompt=archive[:-128], max_tokens=128, ignore_eos=True)
    yield "5-overflow", dict(opts, prompt=archive, max_tokens=1)
    n = group["prefix"]
    yield "6-prime", dict(common, prompt=archive[:n + 16], max_tokens=1, ignore_eos=True)
    for case in group["branches"]:
        yield f"7-parallel-{case['i']:02}", dict(opts, prompt=archive[:n] + case["suffix"],
                                                  max_tokens=group["cap"], ignore_eos=False)


def separate(archive, group, pages):
    """Fill and replay 32 independent histories. Put each receipt on its first page."""
    n = pages * 1408
    require(76 <= pages <= 112 and n <= len(archive), "Expected 76 to 112 pages")
    branches = group["branches"]
    require([b["i"] for b in branches] == list(range(32)), "Incomplete branch list")
    require(len({tuple(b["suffix"][:11]) for b in branches}) == 32, "Duplicate receipt")
    for step, cap in (("fill", 1), ("replay", 512), ("hold", 128)):
        for branch in branches:
            i, suffix = branch["i"], branch["suffix"]
            require(len(suffix) == 52, "Unexpected question length")
            prompt = archive[:33] + suffix[:11] + archive[33:n - 11] + suffix
            yield f"{step}-{i:02}", dict(
                model="mistral-5-nano", temperature=0, max_tokens=cap, ignore_eos=step != "replay",
                stream=True, return_token_ids=True, skip_special_tokens=False, cache_salt=f"separate-GB10-21-{i}",
                stream_options={"include_usage": True}, prompt=prompt,
            )


def write(files, dest, bodies=False, pages=None):
    for name, pin in PINS.items():
        require(name in files and hashlib.sha256(files[name]).hexdigest() == pin, f"Mismatch in {name}")
    dest.mkdir(mode=0o700)
    for name in PINS:
        with (dest / name).open("xb") as f:
            f.write(files[name])
    if bodies or pages is not None:
        archive = array.array("I", files["archive.bin"])
        if sys.byteorder != "little":
            archive.byteswap()
        out = dest / "requests"
        out.mkdir(mode=0o700)
        ids, group = archive.tolist(), json.loads(files["group1.json"])
        rows = (requests(ids, json.loads(files["cases.json"]), group) if pages is None
                else separate(ids, group, pages))
        for label, payload in rows:
            with (out / (label + ".json")).open("x", encoding="ascii") as f:
                json.dump(payload, f, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, help="Local tekken.json from the Nano checkpoint")
    parser.add_argument("dest", type=Path, help="New directory for the three checked files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--separate-pages", type=int, metavar="N",
                      help="Write 32 separate histories for N prefix pages of 1,408 tokens each (76 to 112)")
    mode.add_argument("--bodies", action="store_true", help="Write completion requests separately under requests/")
    args = parser.parse_args()
    if args.separate_pages is not None and not 76 <= args.separate_pages <= 112:
        parser.error("--separate-pages requires 76 to 112 pages")
    write(prepare(args.tokenizer), args.dest, args.bodies, args.separate_pages)
    for name, digest in PINS.items():
        print(f"{digest}  {name}")
