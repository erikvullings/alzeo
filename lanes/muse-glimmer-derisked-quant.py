#!/usr/bin/env python3
"""Build the Muse Glimmer DERISKED NVFP4 checkpoint on this box, in the Muse lane's pinned SGLang image.

Blackfrost publishes Muse-Glimmer-1.5-30B-DERISKED in BF16 only. This packs it into the exact layout of Meta's
Muse-Glimmer-1.5-30B-NVFP4 (ModelOpt MIXED_PRECISION), so SGLang and the DFlash-2 drafter load it as they load
Meta's:
  - every text linear (attention, MLP, embed_tokens, lm_head) in NVFP4 with ModelOpt's own NVFP4QTensor, block 16,
    one per-tensor scale shared across the fused [q, k, v, gate] and [gate, up] groups, as Meta's checkpoint does;
  - the MLP activation scales (input_scale) and the whole vision encoder taken from Meta's checkpoint: Blackfrost's
    edit leaves every vision, norm and embedding tensor byte-identical to the base model, and a 512-sample max
    calibration of the DERISKED model came out below Meta's scale in every one of its 156 MLP inputs;
  - Meta's config.json, hf_quant_config.json, processor_config.json and shard index, and Blackfrost's tokenizer,
    chat template, generation config and LICENSE.
The output is deterministic: it is written to <out>.partial, checked against the pinned manifest
(lanes/muse-glimmer-derisked.sha256), and only then renamed into place. delete-source then removes the BF16
revision from the Hugging Face cache, and nothing else, once the output verifies again.

  muse-glimmer-derisked-quant.py build  --source DIR --reference DIR --out DIR --manifest FILE
  muse-glimmer-derisked-quant.py verify --out DIR --manifest FILE
  muse-glimmer-derisked-quant.py delete-source --hf-cache DIR --repo REPO --revision REV --out DIR --manifest FILE
"""
import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import time

MODELOPT_VERSION = "0.49.0"
GROUPS = {"self_attn": ("q_proj", "k_proj", "v_proj", "gate_proj"), "mlp": ("gate_proj", "up_proj")}
FROM_REFERENCE = ("config.json", "hf_quant_config.json", "processor_config.json", "model.safetensors.index.json")
FROM_SOURCE = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE")
RECEIPT = "alzeo-quant-receipt.json"


def read_manifest(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                digest, name = line.split()
                out[name] = digest
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(out, manifest):
    """The list of files that are missing or differ from the manifest: empty when the checkpoint is whole."""
    bad = []
    for name, digest in read_manifest(manifest).items():
        p = os.path.join(out, name)
        if not os.path.isfile(p) or sha256(p) != digest:
            bad.append(name)
    return bad


class Shards:
    def __init__(self, d):
        from safetensors import safe_open
        self.d, self.open = d, safe_open
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            self.map = json.load(f)["weight_map"]
        self.handles = {}

    def handle(self, key):
        name = self.map[key]
        if name not in self.handles:
            self.handles[name] = self.open(os.path.join(self.d, name), "pt")
        return self.handles[name]

    def __call__(self, key):
        return self.handle(key).get_tensor(key)

    def meta(self, key):
        """(dtype, shape) from the shard's header, the tensor itself left unread."""
        s = self.handle(key).get_slice(key)
        return s.get_dtype(), list(s.get_shape())


def build(a):
    import torch
    import modelopt
    from safetensors.torch import save_file
    from modelopt.torch.quantization.qtensor import NVFP4QTensor

    if modelopt.__version__ != MODELOPT_VERSION:
        sys.exit(f"ModelOpt {modelopt.__version__} here, and the pinned output was packed by {MODELOPT_VERSION}")
    if not torch.cuda.is_available():
        sys.exit("no CUDA device in the container: run it with --gpus all")
    t0 = time.time()
    ref, src = Shards(a.reference), Shards(a.source)
    scales = (".weight_scale", ".weight_scale_2", ".weight_scale_inv", ".input_scale")
    if set(src.map) != {k for k in ref.map if not k.endswith(scales)}:
        sys.exit("the source and the reference checkpoint do not name the same tensors")
    refkeys = set(ref.map)
    amax = {}

    def group_amax(module):
        for group, members in GROUPS.items():
            for m in members:
                if module.endswith(f".{group}.{m}"):
                    prefix = module[: -len(m)]
                    if prefix not in amax:
                        amax[prefix] = max(src(prefix + x + ".weight").float().abs().max().item() for x in members)
                    return amax[prefix]
        return src(module + ".weight").float().abs().max().item()

    def quant(w, a_max):
        w = w.cuda()
        ws2 = torch.tensor(a_max / 2688.0, device="cuda", dtype=torch.float32)  # amax / (6 * 448)
        ws, _ = NVFP4QTensor.get_weights_scaling_factor(w, 16, ws2)
        return NVFP4QTensor.quantize(w, 16, ws, ws2)[0]._quantized_data.cpu(), ws.cpu(), ws2.item()

    st_dtype = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8",
                torch.float8_e4m3fn: "F8_E4M3"}

    def pack(key):
        """The tensors the reference holds under one key's name, built from the source."""
        if key.startswith("model.vision") or key.endswith(".input_scale"):
            return {key: ref(key)}
        if key.endswith(".weight") and key[:-7] + ".weight_scale" in refkeys:
            module = key[:-7]
            packed, ws, ws2 = quant(src(key), group_amax(module))
            if list(packed.shape) != ref.meta(key)[1] or list(ws.shape) != ref.meta(module + ".weight_scale")[1]:
                sys.exit(f"{module}: the packed shape differs from the reference's")
            return {key: packed, module + ".weight_scale": ws,
                    module + ".weight_scale_2": torch.tensor(ws2, dtype=torch.float32).reshape(
                        ref.meta(module + ".weight_scale_2")[1])}
        if key.endswith((".weight_scale", ".weight_scale_2")):
            return {}
        t = src(key)
        if (st_dtype.get(t.dtype), list(t.shape)) != ref.meta(key):
            sys.exit(f"{key}: dtype or shape differs from the reference's")
        return {key: t}

    # One shard at a time, written as soon as it is whole: the box keeps serving its lane meanwhile, and the 17 GB
    # checkpoint held at once beside it ran a 128 GB Spark out of memory.
    part = a.out.rstrip("/") + ".partial"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    written = 0
    for name in sorted(set(ref.map.values())):
        tensors = {}
        for key in sorted(k for k, v in ref.map.items() if v == name):
            tensors.update(pack(key))
        if set(tensors) != {k for k, v in ref.map.items() if v == name}:
            sys.exit(f"{name}: the packed shard does not hold the reference's tensors")
        save_file(tensors, os.path.join(part, name), metadata={"format": "pt"})
        written += len(tensors)
        del tensors
        torch.cuda.empty_cache()
        print(f"{name} written ({round(time.time() - t0)} s)", flush=True)
    if written != len(refkeys):
        sys.exit("the packed checkpoint does not hold every tensor of the reference")
    for name in FROM_REFERENCE:
        shutil.copyfile(os.path.join(a.reference, name), os.path.join(part, name))
    for name in FROM_SOURCE:
        shutil.copyfile(os.path.join(a.source, name), os.path.join(part, name))
    bad = verify(part, a.manifest)
    if bad:
        sys.exit("the packed checkpoint differs from the pinned manifest in: " + ", ".join(bad))
    with open(os.path.join(part, RECEIPT), "w") as f:
        json.dump({"source": a.source, "reference": a.reference, "modelopt": modelopt.__version__,
                   "torch": torch.__version__, "seconds": round(time.time() - t0),
                   "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}, f, indent=1)
    os.chmod(part, 0o755)
    for name in os.listdir(part):
        os.chmod(os.path.join(part, name), 0o644)
    shutil.rmtree(a.out, ignore_errors=True)
    os.rename(part, a.out)
    print(f"packed and verified in {round(time.time() - t0)} s: {a.out}")


def delete_source(a):
    # never without the packed checkpoint whole beside it: the source is what a re-run packs from
    bad = verify(a.out, a.manifest) if os.path.isfile(os.path.join(a.out, RECEIPT)) else [RECEIPT]
    if bad:
        sys.exit(f"the packed checkpoint in {a.out} is not whole ({', '.join(bad)}); its source is kept")
    from huggingface_hub import scan_cache_dir
    hub = os.path.join(a.hf_cache, "hub")
    for repo in scan_cache_dir(hub).repos:
        if repo.repo_id == a.repo and repo.repo_type == "model":
            revs = [r.commit_hash for r in repo.revisions if r.commit_hash == a.revision]
            if revs:
                strategy = scan_cache_dir(hub).delete_revisions(*revs)
                strategy.execute()
                print(f"removed {a.repo} @ {a.revision[:12]} from the cache ({strategy.expected_freed_size_str})")
            # a repository folder left with no revision is removed whole, its refs and lock files with it
            left = os.path.join(hub, "models--" + a.repo.replace("/", "--"))
            snaps = os.path.join(left, "snapshots")
            if os.path.isdir(left) and (not os.path.isdir(snaps) or not os.listdir(snaps)):
                shutil.rmtree(left)
            return
    print(f"{a.repo} @ {a.revision[:12]} is not in the cache")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for arg in ("--source", "--reference", "--out", "--manifest"):
        b.add_argument(arg, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--out", required=True)
    v.add_argument("--manifest", required=True)
    d = sub.add_parser("delete-source")
    for arg in ("--hf-cache", "--repo", "--revision", "--out", "--manifest"):
        d.add_argument(arg, required=True)
    a = p.parse_args()
    if a.cmd == "build":
        build(a)
    elif a.cmd == "verify":
        bad = verify(a.out, a.manifest)
        if bad:
            sys.exit("not whole: " + ", ".join(bad))
        print("whole")
    else:
        delete_source(a)


if __name__ == "__main__":
    main()
