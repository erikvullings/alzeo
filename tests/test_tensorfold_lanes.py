#!/usr/bin/env python3
"""The two TensorFold lanes (v1.65.0): Qwen4 35B-A3B FP8 (install-qwen4-35b-fp8.sh) and Cyber-Frost 35B FP8
(install-cyber-frost-35b.sh), on TensorFold as MiaAI-Lab's recipe builds and sets it, all but two settings
(tensorfold-lane.sh). What their
--stage writes for a switch (the unit and the view of the files the engine reads), the refusal to pull an image this
release pins no digest of, the check of the view at the unit's start (tensorfold-files.sh), and what the proxy and the
other lists read of them.

--stage runs each installer as written, in a throwaway home and a throwaway Hugging Face cache whose files are sparse
files of the pinned sizes (nothing is downloaded, docker is never run): the cache's repository folders are links to
another disk, as on the reference box, and nothing may be written under the cache."""
import importlib.util
import io
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
LIB = (REPO / "lanes/tensorfold-lane.sh").read_text()
IMAGE = re.search(r'^TENSORFOLD_IMAGE="([^"]+)"$', LIB, re.M).group(1)
# The engine settings of MiaAI-Lab's recipe (its scripts/config.sh and start.sh at 9d5ad0d, which the study's own
# launcher reproduced for the bench of 2026-12-07): the units run these, and no others
RECIPE_ENV = {"TENSORFOLD_MEMORY_RESERVE_GIB": "2", "TF_FLASHNEXT_KV_PAGES": "256", "TF_FLASHNEXT_KV_PAGES_ALL": "0",
              "TF_FLASHNEXT_CONFIDENCE": "-0.35", "TF_FLASHNEXT_DRAFTS": "6", "TF_FLASHNEXT_DRAFTS_GREEDY": "8",
              "TF_FLASHNEXT_GRAPH_TAIL": "1", "TF_FLASHNEXT_DECODE_GRAPH": "0", "TF_FLASHNEXT_WINDOW_GRAPH_PARITY": "1",
              "TF_FLASHNEXT_GATHER_EARLY": "1", "TF_FLASHNEXT_PREFILL_MTP_LEAN": "1", "TF_FLASHNEXT_GDN_CHAIN_TPR": "0",
              "TF_FLASHNEXT_WARM_AHEAD": "1", "TF_FLASHNEXT_FUSED_SPLIT": "1", "TF_FLASHNEXT_ATTN_LANES": "1",
              "TF_FLASHNEXT_DENSE_FP8": "1", "TF_FLASHNEXT_HC_FP8": "1", "TF_FLASHNEXT_HEAD_FP8": "1",
              "TF_FLASHNEXT_POOLED_FP8": "1", "TF_FLASHNEXT_MOE_DECODE_FP8": "1", "TF_QMMF_HALF_BN": "1",
              "TF_FLASHNEXT_CHUNK": "4352", "TENSORFOLD_PREFILL_SHARE": "0.68", "TF_FLASHNEXT_TAP": "6"}
RECIPE_ARGS = ("--context 524288 --kv-cache fp8 --parallel 16", "--max-tokens 8192", "--prompt-cache-gib 16 --thinking --vision")
# Where the units depart from the recipe, each for a reason proved: the sampling of the models' own generation_config.json and
# cards (thinking mode), not the recipe's temperature 0.6 (issue #98); and the most images a request holds (issue #102).
# The sampling of a request that sets none is the model's own in each mode: with the reasoning, the checkpoint's
# generation_config.json, which TensorFold reads when the unit gives no --temperature, --top-p nor --top-k (such a flag
# sets both modes, its docs/api.md); its pin, read on 2026-12-23 (temperature 1.0, top_p 0.95, top_k 20, both cards'
# thinking set), is the same blob in both installers: a new one is read before the pin moves
GENERATION_CONFIG = "generation_config.json=8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04:201"
SAMPLING_FLAGS = ("--temperature", "--top-p", "--top-k", "--min-p")
# TensorFold shares --vision-image-tokens between a request's images (server/images.zig, --vision-image-share request),
# 4,096 at most, all its CUDA path loads (vision/qwen_cuda_media.zig)
VISION_TOKENS = 4096
# The fewest tokens a share keeps for every image Qwen's processor takes (TensorFold's core/picture/patches.zig, worked
# out over every size it takes): it grows a small image to at least 65,536 pixels (64 to 128 tokens) and makes no side
# shorter than 32 pixels, so a strip up to 200 times as long as high, the most it takes, passes a share under 198 tokens
# (a strip of 6,369 x 32 takes 198 of a share of 197)
SHARE_FLOOR = 198


def arrays(text):
    """{NAME: [PATH=DIGEST:SIZE, ...]} of an installer's pinned arrays."""
    return {name: re.findall(r'"([^"]+=[0-9a-f]{40,64}:\d+)"', body)
            for name, body in re.findall(r"^([A-Z0-9_]+_FILES)=\((.*?)^\)", text, re.M | re.S)}


def assigned(text, var):
    m = re.search(rf'^{var}="([^"]*)"', text, re.M)
    return m.group(1) if m else None


def exec_command(unit: str) -> str:
    """The ExecStart command as bash runs it: systemd joins the lines a backslash ends, and hands bash a $ for each $$."""
    line = unit[unit.index("ExecStart=/bin/bash -c '") + len("ExecStart=/bin/bash -c '"):]
    line = line[:line.index("'\nExecStop=")]
    return line.replace("\\\n", " ").replace("$$", "$")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PROXY = {}


def proxy():
    """keepalive-proxy.py as a module, once, in a throwaway home with no engine and no pair."""
    if "m" not in _PROXY:
        tmp = tempfile.mkdtemp(prefix="tf-proxy-")
        saved, saved_argv = dict(os.environ), sys.argv
        os.environ.update({"HOME": tmp, "QWEN38_PAIR_FILE": os.path.join(tmp, "pair.json"),
                           "UPSTREAM": "http://127.0.0.1:9", "PROXY_BIND": "127.0.0.1"})
        sys.argv = ["keepalive-proxy.py"]
        err, sys.stderr = sys.stderr, io.StringIO()
        try:
            _PROXY["m"] = load(f"kp_for_tensorfold_{time.time_ns()}", REPO / "servers/keepalive-proxy.py")
        finally:
            sys.stderr, sys.argv = err, saved_argv
            os.environ.clear()
            os.environ.update(saved)
            shutil.rmtree(tmp, ignore_errors=True)
    return _PROXY["m"]


class Lane:
    """One lane's installer and what it pins."""

    def __init__(self, installer, lane, unit, served, model, draft, tokenizer):
        self.installer, self.lane, self.unit, self.served = installer, lane, unit, served
        self.text = (REPO / "lanes" / installer).read_text()
        files = arrays(self.text)
        self.model = (assigned(self.text, f"{model}_REPO"), assigned(self.text, f"{model}_REV"), files[f"{model}_FILES"])
        self.draft = (assigned(self.text, f"{draft}_REPO"), assigned(self.text, f"{draft}_REV"), files[f"{draft}_FILES"])
        if tokenizer:
            self.tokenizer = (assigned(self.text, f"{tokenizer}_REPO"), assigned(self.text, f"{tokenizer}_REV"),
                              [assigned(self.text, f"{tokenizer}_JSON"), assigned(self.text, f"{tokenizer}_TEMPLATE")])
        else:
            self.tokenizer = (self.model[0], self.model[1],
                              [f for f in self.model[2] if f.split("=")[0] in ("tokenizer-compat/tokenizer.json",
                                                                               "tokenizer-compat/chat_template.jinja")])


QWEN4_FP8 = Lane("install-qwen4-35b-fp8.sh", "qwen4-35b-fp8", "qwen38-qwen4-35b-fp8.service", "qwen4-35b-a3b-fp8",
                 "QWEN4_35B_FP8", "QWEN4_35B_FP8_DRAFT", None)
CYBER = Lane("install-cyber-frost-35b.sh", "cyber-frost-35b", "qwen38-cyber-frost-35b.service", "cyber-frost-35b-fp8",
             "CYBER_FROST_35B", "CYBER_FROST_35B_DRAFT", "CYBER_FROST_35B_TOKENIZER")


class Box:
    """A throwaway home and Hugging Face cache: each repository's folder a link to another disk, its snapshot's files
    relative links to sparse blobs of the pinned sizes, as huggingface_hub and gguf-fetch.py write them."""

    def __init__(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="tensorfold-lane-"))
        self.home = self.t / "home"
        self.cfg = self.home / ".config" / "qwen38"
        self.cfg.mkdir(parents=True)
        (self.cfg / "api-key").write_text("test-key\n")
        (self.cfg / "api-key").chmod(0o600)
        self.units = self.t / "units"
        self.units.mkdir()
        self.hf = self.t / "hf"
        (self.hf / "hub").mkdir(parents=True)
        self.disk = self.t / "other-disk"
        self.disk.mkdir()
        self.out = self.t / "stage.service"
        # a docker that answers what a rootful daemon says of itself (docker info's security options, as lanes.sh's
        # ckpt_fetch_user asks it) and nothing else: no stage asks the box's own docker anything
        self.bin = self.t / "bin"
        self.bin.mkdir()
        self.daemon('["name=apparmor","name=seccomp,profile=builtin"]')

    def daemon(self, options):
        (self.bin / "docker").write_text(f"#!/bin/sh\n[ \"$1\" = info ] && {{ printf '%s' '{options}'; exit 0; }}\nexit 1\n")
        (self.bin / "docker").chmod(0o755)

    def put(self, repo, rev, files, skip=()):
        folder = "models--" + repo.replace("/", "--")
        real = self.disk / folder
        if not (self.hf / "hub" / folder).exists():
            (real / "blobs").mkdir(parents=True)
            (self.hf / "hub" / folder).symlink_to(real)
        snap = real / "snapshots" / rev
        for f in files:
            path, _, rest = f.rpartition("=")
            digest, size = rest.split(":")
            if path in skip:
                continue
            blob = real / "blobs" / digest
            if not blob.exists():
                with open(blob, "wb") as fh:
                    fh.truncate(int(size))
            link = snap / path
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(blob, link.parent))

    def fill(self, lane, skip=()):
        for repo, rev, files in (lane.model, lane.draft, lane.tokenizer):
            self.put(repo, rev, files, skip)

    def listing(self):
        """Every path under the cache and its disk, with its link's target or its size and mtime: what a stage may not change."""
        out = {}
        for root in (self.hf, self.disk):
            for p in sorted(root.rglob("*")):
                out[str(p)] = os.readlink(p) if p.is_symlink() else (p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else "dir"
        return out

    def run(self, lane, *args, **env):
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home), "HF_CACHE": str(self.hf),
             "LANES_UNIT_DIR": str(self.units), **env}
        r = subprocess.run(["bash", str(REPO / "lanes" / lane.installer), *args], capture_output=True, text=True,
                           env=e, timeout=180)
        return r.returncode, r.stdout + r.stderr

    def done(self):
        shutil.rmtree(self.t, ignore_errors=True)


class TheStagedUnit(unittest.TestCase):
    LANE = QWEN4_FP8

    def setUp(self):
        self.box = Box()
        self.addCleanup(self.box.done)
        self.box.fill(self.LANE)

    def stage(self):
        rc, out = self.box.run(self.LANE, "--stage", str(self.box.out))
        self.assertEqual(rc, 0, out)
        return self.box.out.read_text()

    def test_it_runs_the_recipes_engine_settings_on_the_pinned_image(self):
        unit = self.stage()
        self.assertNotRegex(unit, r"__[A-Z][A-Z0-9_]*__", "a placeholder left")
        cmd = " ".join(exec_command(unit).split())
        self.assertIn(f"--entrypoint tensorfold-native {IMAGE} serve ", cmd)
        for args in RECIPE_ARGS:
            self.assertIn(args, cmd)
        env = dict(re.findall(r"-e ([A-Z][A-Z0-9_]*)=(\S+)", cmd))
        self.assertEqual({k: env.get(k) for k in RECIPE_ENV}, RECIPE_ENV)
        self.assertIn(f"--name {self.LANE.served} ", cmd)
        repo, rev, _ = self.LANE.model
        drepo, drev, _ = self.LANE.draft
        model_dir = f"/model/models--{repo.replace('/', '--')}/snapshots/{rev}"
        draft_dir = f"/drafter/models--{drepo.replace('/', '--')}/snapshots/{drev}"
        self.assertIn(f"serve {model_dir} ", cmd)
        self.assertIn(f"--drafter {draft_dir} ", cmd)
        # the bind of the other text lanes, behind the proxy, never beyond this box
        self.assertIn("--host 127.0.0.1 --port 30000'", unit)
        self.assertNotIn("0.0.0.0", cmd)
        # its own start's check of the view, its main process's head, and the memory guard before it
        self.assertIn(f"ExecStartPre=/bin/bash {self.box.home}/.config/qwen38/engine-preflight.sh {self.LANE.unit}", unit)
        self.assertIn(f'bash "$check" {self.LANE.unit} {self.LANE.lane} {self.box.cfg}/{self.LANE.lane}-view || exit $?;', cmd)
        self.assertIn("RestartPreventExitStatus=78", unit)
        self.assertIn("--memory 110g --memory-swap 110g", cmd)
        r = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.box.cfg / "tensorfold-files.sh").is_file())

    # without the reasoning: the card's set but the presence_penalty this engine does not apply (Qwen4's), or none when
    # the card gives none, its one set serving both modes (Cyber-Frost's)
    INSTRUCT = "temperature=0.7,top_p=0.8,top_k=20"

    def test_it_samples_as_the_models_card_says(self):
        cmd = " ".join(exec_command(self.stage()).split())
        serve = cmd.split(" serve ", 1)[1]
        self.assertFalse([f for f in SAMPLING_FLAGS if re.search(rf"(?<![\w-]){f}(?![\w-])", serve)], serve)
        self.assertIn(GENERATION_CONFIG, self.LANE.model[2])
        found = re.findall(r"--instruct-sampling (\S+)", serve)
        self.assertEqual(found, [self.INSTRUCT] if self.INSTRUCT else [], serve)
        self.assertNotIn("presence_penalty", serve)

    def test_the_share_floor_is_the_processors_own_arithmetic(self):
        # TensorFold's smartResizeWith and bounds (core/picture/patches.zig), Qwen's geometry (a factor of 32, 65,536 pixels
        # at least, a side at most 200 times the other), on the strips that pass a share: a share of 197 tokens is passed
        # (a strip of 32 x 6,369 takes 198), and one of SHARE_FLOOR is passed by none
        def tokens(h, w, cap):
            unit, maximum = 32.0, float(min(16777216, cap * 1024))
            minimum = float(min(65536, maximum))

            def even(v):
                lower = math.floor(v)
                return lower + (1 if v - lower > 0.5 or (v - lower == 0.5 and lower % 2) else 0)
            rows, cols = even(h / unit) * unit, even(w / unit) * unit
            if rows * cols > maximum:
                d = math.sqrt(h * w / maximum)
                rows, cols = math.floor(h / d / unit) * unit, math.floor(w / d / unit) * unit
            elif rows * cols < minimum:
                m = math.sqrt(minimum / (h * w))
                rows, cols = math.ceil(h * m / unit) * unit, math.ceil(w * m / unit) * unit
            return max(unit, rows) * max(unit, cols) / 1024

        def worst(cap):
            return max(tokens(t, L, cap) for t in range(20, 45) for L in range(6000, min(8192, 200 * t) + 1))
        self.assertEqual(tokens(32, 6369, SHARE_FLOOR - 1), SHARE_FLOOR)
        self.assertGreater(worst(SHARE_FLOOR - 1), SHARE_FLOOR - 1)
        self.assertLessEqual(worst(SHARE_FLOOR), SHARE_FLOOR)

    def test_a_request_holds_the_most_images_at_which_every_image_fits_its_share(self):
        cmd = " ".join(exec_command(self.stage()).split())
        found = re.findall(r"--vision-max-images (\d+)", cmd)
        self.assertEqual(len(found), 1, cmd)
        most = int(found[0])
        self.assertGreaterEqual(VISION_TOKENS // most, SHARE_FLOOR, most)     # every image fits its share
        self.assertLess(VISION_TOKENS // (most + 1), SHARE_FLOOR, most)       # and with one image more, not every one
        self.assertNotIn("--vision-image-tokens", cmd)

    def test_the_key_goes_by_a_file_read_only_never_on_a_command_line_nor_in_the_environment(self):
        unit = self.stage()
        cmd = exec_command(unit)
        self.assertIn("--api-key-file /run/alzeo/api-key", cmd)
        self.assertIn(f"--mount type=bind,source={self.box.cfg}/api-key,target=/run/alzeo/api-key,readonly", cmd)
        self.assertNotRegex(cmd, r"--api-key\s+(?!-file)")
        self.assertNotRegex(cmd, r"-e \S*(KEY|TOKEN)\S*=")
        self.assertNotIn("test-key", unit)
        # the engine runs as the box's user, the key file's owner, which its 0600 asks: its own ids under a rootful
        # daemon, root inside under a rootless one, which is this user (lanes.sh's ckpt_fetch_user)
        self.assertIn(f"--user {os.getuid()}:{os.getgid()} ", cmd)
        self.box.daemon('["name=seccomp,profile=builtin","name=rootless","name=cgroupns"]')
        self.assertIn("--user 0:0 ", exec_command(self.stage()))

    def test_the_cache_is_read_only_and_nothing_is_written_under_it(self):
        before = self.box.listing()
        unit = self.stage()
        self.assertEqual(self.box.listing(), before, "the stage wrote under the Hugging Face cache")
        cmd = exec_command(unit)
        self.assertIn(f"-v {self.box.hf}:/root/.cache/huggingface:ro", cmd)
        mounts = re.findall(r"--mount type=bind,source=([^,]+),target=([^,]+),(\S+)", cmd)
        self.assertTrue(all(how == "readonly" for _, _, how in mounts), mounts)
        # every folder of blobs the view's links point into, at its own path, read-only: the real one, on the other disk
        blobs = {src for src, dst, _ in mounts if src == dst}
        want = {str(self.box.disk / ("models--" + r.replace("/", "--")) / "blobs")
                for r in {self.LANE.model[0], self.LANE.draft[0], self.LANE.tokenizer[0]}}
        self.assertEqual(blobs, want)
        self.assertNotRegex(cmd, r"HF_HOME=/(root|huggingface)")
        self.assertIn("-e HF_HUB_OFFLINE=1", cmd)

    def test_the_view_links_each_file_to_its_blobs_real_path_with_qwens_tokenizer_at_the_root(self):
        self.stage()
        view = self.box.cfg / f"{self.LANE.lane}-view"
        model, draft = view / "model", view / "drafter"
        for path in [f.rpartition("=")[0] for f in self.LANE.model[2]]:
            link = model / path
            self.assertTrue(link.is_symlink(), path)
            target = os.readlink(link)
            self.assertTrue(os.path.isabs(target) and target == os.path.realpath(target), target)
            self.assertTrue(target.startswith(str(self.box.disk)), target)
        for name, path in (("tokenizer.json", "tokenizer-compat/tokenizer.json"),
                           ("chat_template.jinja", "tokenizer-compat/chat_template.jinja")):
            digest = next(f for f in self.LANE.tokenizer[2] if f.startswith(path + "=")).rpartition("=")[2].split(":")[0]
            repo = self.LANE.tokenizer[0]
            self.assertEqual(os.readlink(model / name),
                             str(self.box.disk / ("models--" + repo.replace("/", "--")) / "blobs" / digest))
        self.assertEqual(sorted(p.name for p in draft.iterdir()), ["config.json", "model.safetensors"])
        # made whole again at the next stage, its old folder gone
        self.stage()
        self.assertFalse((self.box.cfg / f"{self.LANE.lane}-view.old").exists())
        self.assertFalse((self.box.cfg / f"{self.LANE.lane}-view.new").exists())

    def test_a_file_not_whole_in_the_cache_is_refused_not_linked(self):
        self.box.done()
        self.box = Box()
        self.addCleanup(self.box.done)
        missing = self.LANE.model[2][5].rpartition("=")[0]
        self.box.fill(self.LANE, skip=(missing,))
        rc, out = self.box.run(self.LANE, "--stage", str(self.box.out))
        self.assertNotEqual(rc, 0, out)
        self.assertIn(f"{missing} of {self.LANE.model[0]}", out)
        self.assertIn(f"./switch-model.sh {self.LANE.lane} fetches it", out)
        self.assertFalse(self.box.out.exists())

    def test_the_proxy_reads_its_name_its_slots_and_its_checkpoint_in_the_unit(self):
        cmd = exec_command(self.stage()).replace('"', " ")
        kp = proxy()
        self.assertEqual(kp.names_in([cmd]), frozenset({self.LANE.served}))
        self.assertEqual(kp.slots_in([cmd]), 16)
        self.assertEqual(kp.revision_in([cmd]), self.LANE.model[1])
        self.assertIn(self.LANE.served, kp.LANE_NAMES)


    def test_an_update_sees_a_view_whose_file_is_gone(self):
        """lanes.sh's unit_needs, which an update and a switch read before they put a unit in place: a link of the view
        whose file is gone is a path the unit lacks, as its start would find it (tensorfold-files.sh); a dangling link in
        any other folder a unit mounts is not read."""
        unit = self.stage()
        bin_ = self.box.t / "bin-update"
        bin_.mkdir()
        # a docker that has every image: the image is not what this reads
        (bin_ / "docker").write_text("#!/bin/sh\nexit 0\n")
        (bin_ / "docker").chmod(0o755)

        def needs(text):
            f = self.box.t / "rendered"
            f.write_text(text)
            r = subprocess.run(["bash", "-c", f'set -euo pipefail\nCONFIG_DIR="{self.box.cfg}"; . "{REPO}/lanes/lanes.sh"\n'
                                f'unit_needs "{f}"'], capture_output=True, text=True, timeout=60,
                               env={"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(self.box.home)})
            self.assertEqual(r.returncode, 0, r.stderr)
            return [ln for ln in r.stdout.splitlines() if ln.startswith("path ")]
        self.assertEqual(needs(unit), [])
        path = self.LANE.model[2][7].rpartition("=")[0]
        link = self.box.cfg / f"{self.LANE.lane}-view" / "model" / path
        os.unlink(os.readlink(link))
        self.assertEqual(needs(unit), [f"path {link}"])
        # another folder a unit mounts, with a link to nothing in it: not this check's
        other = self.box.t / "other-folder"
        other.mkdir()
        (other / "gone").symlink_to(self.box.t / "nothing")
        self.assertEqual(needs(f"ExecStart=/bin/bash -c 'exec docker run --mount type=bind,source={other},target=/x,readonly img'\n"), [])


class TheStagedCyberFrostUnit(TheStagedUnit):
    LANE = CYBER

    # the staged unit's tests, run for this lane too: declared here, so that what runs is what the CI counts
    # (tests/declared.py counts the test methods a file defines)
    def test_it_runs_the_recipes_engine_settings_on_the_pinned_image(self):
        super().test_it_runs_the_recipes_engine_settings_on_the_pinned_image()

    def test_the_key_goes_by_a_file_read_only_never_on_a_command_line_nor_in_the_environment(self):
        super().test_the_key_goes_by_a_file_read_only_never_on_a_command_line_nor_in_the_environment()

    def test_the_cache_is_read_only_and_nothing_is_written_under_it(self):
        super().test_the_cache_is_read_only_and_nothing_is_written_under_it()

    def test_the_view_links_each_file_to_its_blobs_real_path_with_qwens_tokenizer_at_the_root(self):
        super().test_the_view_links_each_file_to_its_blobs_real_path_with_qwens_tokenizer_at_the_root()

    def test_a_file_not_whole_in_the_cache_is_refused_not_linked(self):
        super().test_a_file_not_whole_in_the_cache_is_refused_not_linked()

    def test_the_proxy_reads_its_name_its_slots_and_its_checkpoint_in_the_unit(self):
        super().test_the_proxy_reads_its_name_its_slots_and_its_checkpoint_in_the_unit()

    def test_an_update_sees_a_view_whose_file_is_gone(self):
        super().test_an_update_sees_a_view_whose_file_is_gone()

    INSTRUCT = None

    def test_it_samples_as_the_models_card_says(self):
        super().test_it_samples_as_the_models_card_says()

    def test_a_request_holds_the_most_images_at_which_every_image_fits_its_share(self):
        super().test_a_request_holds_the_most_images_at_which_every_image_fits_its_share()

    def test_the_share_floor_is_the_processors_own_arithmetic(self):
        super().test_the_share_floor_is_the_processors_own_arithmetic()


    def test_it_takes_qwens_tokenizer_from_qwen4_fp8_and_none_of_its_own_extras(self):
        self.assertEqual(self.LANE.tokenizer[:2], QWEN4_FP8.model[:2])
        paths = [f.rpartition("=")[0] for f in self.LANE.model[2]]
        self.assertFalse([p for p in paths if p.startswith(("dflash2/", "evidence/", "ASSETS/", "DWM_RECIPE/"))], paths)
        self.assertIn("model.safetensors.index.json", paths)
        self.assertEqual(len([p for p in paths if re.fullmatch(r"model-\d{5}-of-00033\.safetensors", p)]), 33)


class TheImageBeforeItIsPublished(unittest.TestCase):
    """One place pins it (tensorfold-lane.sh): a full digest of ghcr.io/hasso5703/tensorfold-miaai, or until it is
    published the placeholder, which the installers refuse to pull, saying why, before docker is asked anything."""

    def test_it_is_a_digest_or_the_placeholder_in_one_place(self):
        self.assertRegex(IMAGE, r"^ghcr\.io/hasso5703/tensorfold-miaai@sha256:(?:[0-9a-f]{64}|unpublished)$")
        for f in sorted((REPO / "lanes").glob("*.sh")) + [REPO / "switch-model.sh", REPO / "install.sh"]:
            with self.subTest(f.name):
                if f.name == "tensorfold-lane.sh":
                    continue
                self.assertNotIn("tensorfold-miaai@", f.read_text(), f"{f.name} pins the image a second time")


class TheStartCheck(unittest.TestCase):
    """tensorfold-files.sh: the view whole, or 78 with what is missing and what brings it back."""

    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="tf-files-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.view = self.t / "view"
        for part in ("model", "drafter"):
            (self.view / part).mkdir(parents=True)
            for name in ("config.json", "weights.safetensors"):
                blob = self.t / f"{part}-{name}"
                blob.write_text("x")
                (self.view / part / name).symlink_to(blob)

    def check(self):
        r = subprocess.run(["bash", str(REPO / "lanes/tensorfold-files.sh"), "qwen38-qwen4-35b-fp8.service", "qwen4-35b-fp8",
                            str(self.view)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin",
                                                                                   "TENSORFOLD_FILES_TRIES": "0"}, timeout=30)
        return r.returncode, r.stdout + r.stderr

    def test_a_whole_view_starts(self):
        self.assertEqual(self.check(), (0, ""))

    def test_a_link_whose_blob_is_gone_or_empty_is_refused_with_its_way_back(self):
        for spoil in ("gone", "empty"):
            with self.subTest(spoil):
                blob = self.t / "model-weights.safetensors"
                if spoil == "gone":
                    blob.unlink()
                else:
                    blob.write_text("")
                rc, out = self.check()
                self.assertEqual(rc, 78, out)
                self.assertIn("preflight: qwen38-qwen4-35b-fp8.service lacks its files: ", out)
                self.assertIn(str(self.view / "model" / "weights.safetensors"), out)
                self.assertIn("./switch-model.sh qwen4-35b-fp8", out)
                blob.write_text("x")

    def test_no_view_or_no_config_is_refused(self):
        shutil.rmtree(self.view / "drafter")
        rc, out = self.check()
        self.assertEqual(rc, 78, out)
        self.assertIn(str(self.view / "drafter"), out)

    def test_it_is_no_input_of_the_engine(self):
        ei = load("engine_inputs_for_tensorfold", REPO / "lanes/engine-inputs.py")
        self.assertIn("tensorfold-files.sh", ei.NOT_INPUTS)


class NeverTheDefault(unittest.TestCase):
    """Cyber-Frost 35B FP8 is a variant: no install, update or recommendation makes it a box's lane, and it is named
    last of the text lanes, but for the DeepSeek V4.1 Flash 1214 lane, in beta, named after it."""

    def test_no_default_names_it(self):
        install = (REPO / "install.sh").read_text()
        self.assertRegex(install, r'MODEL_CHOICE="\$\{MODEL_CHOICE:-[a-z0-9-]+\}"')
        self.assertNotIn("cyber-frost", re.search(r'MODEL_CHOICE="\$\{MODEL_CHOICE:-([a-z0-9-]+)\}"', install).group(1))
        conformity = (REPO / "lanes/conformity.py").read_text()
        self.assertNotIn("cyber-frost", conformity)
        point = (REPO / "clients/oc-point-default.py").read_text()
        self.assertIn('.get(lane, "qwen38/qwen3.8-27b")', point)

    def test_it_precedes_deepseek_in_the_registry_and_follows_it_on_the_page(self):
        reg = load("lane_registry_for_tensorfold", REPO / "lanes/lane_registry.py")
        text = [lane for lane, f in reg.LANES.items() if f["kind"] == "text"]
        self.assertEqual(text[-3:], ["cyber-frost-35b", "deepseek-v41", "mistral-5-nano"])
        # the cockpit shows it at the top, beside the two Qwen4 lanes after the DeepSeek lane (2026-12-17,
        # test_cockpit_top_of_rack), however the registry names it
        js = (REPO / "dashboard/static/js/base.js").read_text()
        units = re.search(r"^const LANE_UNITS = \[([^\]]*)\]", js, re.M).group(1).split(", ")
        self.assertEqual(units[3:5], ["DEEPSEEK_V41_UNIT", "CYBER_FROST_35B_UNIT"])
        oc = load("oc_tensorfold_for_test", REPO / "clients/oc-tensorfold.py")
        self.assertEqual(list(oc.LANES)[-1], "cyber-frost-35b")

    def test_its_note_carries_its_cards_warning(self):
        js = (REPO / "dashboard/static/js/base.js").read_text()
        notes = re.search(r"^const TARGET_NOTE = \{\n(.*?)\};$", js, re.M | re.S).group(1)
        note = re.search(r"^  'cyber-frost-35b': '([^\n]*)',?$", notes, re.M).group(1)
        for said in ("Warning, from its card", "authorized cybersecurity research", "refusals were reduced on purpose",
                     "24.6 %", "79.5 %", "red-line holdout was waived", "application-level policy controls",
                     "Never a box’s default"):
            self.assertIn(said, note)

    def test_the_cockpit_credits_the_recipe(self):
        js = (REPO / "dashboard/static/js/base.js").read_text()
        self.assertIn("avatar: '/static/img/credits/miaai-lab.jpg', site: 'https://mia-ai.net'", js)
        self.assertIn("repo: 'https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark'", js)
        self.assertIn("recipe by ${c.who}", js)
        self.assertTrue((REPO / "dashboard/static/img/credits/miaai-lab.jpg").is_file())
        self.assertIn("const credit = creditLine(unit); if (credit) left.append(credit);",
                      (REPO / "dashboard/static/js/lanes.js").read_text())


class TheRoomItAsks(unittest.TestCase):
    def test_the_tokenizer_is_counted_once_when_the_checkpoint_carries_it(self):
        """tlane_missing_all_gb asks for what tlane_fetch_all fetches: the FP8 lane's tokenizer files are its
        checkpoint's own, fetched with it, and were counted a second time, a GB more once rounded up (review of
        v1.65.0)."""
        sh = (REPO / "lanes/tensorfold-lane.sh").read_text()
        start = sh.index("tlane_missing_all_gb(){")
        fn = sh[start:sh.index("\n}\n", start) + 3]
        for tok, want in (("m", "2"), ("q", "3")):
            r = subprocess.run(["bash", "-c", 'tlane_missing_gb(){ echo 1; }\nMODEL=m; DRAFT=d; TOKENIZER=' + tok
                                + '\nMODEL_FILES=(a); DRAFT_FILES=(b)\n' + fn + "\ntlane_missing_all_gb\n"],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(r.stdout.strip(), want, (tok, r.stderr))


if __name__ == "__main__":
    unittest.main()
