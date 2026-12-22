#!/usr/bin/env python3
"""The DeepSeek V4.1 Flash 1214 lane on ds4-dfm-rs (install-deepseek-v41.sh, beta): the pack's files it fetches, checks
and assembles, the unit its --stage writes with its memory gate, what its --uninstall takes away and what it keeps, its
proof with its reasoning asked, its clients at their window of 524,288 tokens, and what the proxy does for its engine.

Everything runs in throwaway folders: the installer as written, in a clone of the repository whose list of files may be
the test's (forty ranges of a few bytes, the model their concatenation) and whose fetch copies from a folder of the
test's, with a home, a units' folder and a memory of its own, and tools of the test's on PATH (docker, sudo, systemctl
and curl that write what they are asked in a log and change nothing; findmnt and lsblk that say what disk a path is on
when a test asks, and nothing otherwise; df that says 900 GiB free unless a test says less). No real docker, no network,
no GPU, no systemd, no sudo, and neither the kind nor the room of the machine's disk read."""
import base64
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_proxy_unread_media import KEY, PNG, Base as UnreadBase, read as tool_read  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = REPO / "lanes/install-deepseek-v41.sh"
TEXT = INSTALLER.read_text()
PINS = dict(re.findall(r'^(DEEPSEEK_V41_[A-Z0-9_]+)="([^"]*)"', TEXT, re.M))
SERVED = "deepseek-v4.1-flash"
BASE = "DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"
VISION = "DeepSeek-V4.1-Flash.vision.gguf"
ENGRAM = ("deepseek-engram/model-00047-of-00048.safetensors", "deepseek-engram/model-00048-of-00048.safetensors")


def sha_size(content):
    return f"{hashlib.sha256(content).hexdigest()}:{len(content)}"


def gguf(window, filler):
    """A GGUF of the test's: version 3, no tensor, its architecture and its window (deepseek4.context_length, a u64),
    then the filler's bytes, as the model's tensors would follow its header."""
    def kv(key, kind, value):
        return struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value
    arch = kv(b"general.architecture", 8, struct.pack("<Q", 9) + b"deepseek4")
    return (b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + arch
            + kv(b"deepseek4.context_length", 10, struct.pack("<Q", window)) + filler)


# The test's fetch, in place of gguf-fetch.py: each file asked copied from FAKE_REMOTE into the cache it is given, blob and
# snapshot link as the Hub's cache lays them out, its name in FETCH_LOG.
FETCH = r"""
import os, shutil, sys
cache, repo, rev, specs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
root = os.path.join(cache, "hub", "models--" + repo.replace("/", "--"))
with open(os.environ["FETCH_LOG"], "a") as log:
    for spec in specs:
        path, _, rest = spec.rpartition("=")
        sha = rest.partition(":")[0]
        src = os.path.join(os.environ["FAKE_REMOTE"], path.replace("/", "_"))
        if not os.path.exists(src):
            sys.exit(f"the test's remote has no {path}")
        blob = os.path.join(root, "blobs", sha)
        os.makedirs(os.path.dirname(blob), exist_ok=True)
        shutil.copyfile(src, blob)
        link = os.path.join(root, "snapshots", rev, path)
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.relpath(blob, os.path.dirname(link)), link)
        log.write(path + "\n")
"""
LOGGED = '#!/bin/bash\nprintf "{tool} %s\\n" "$*" >> "$DOCKER_LOG"\n'
# a profile that allows io_uring, as the installer writes it (its seccomp_ok reads these fields)
SECCOMP_OK = {"defaultAction": "SCMP_ACT_ERRNO",
              "syscalls": [{"names": ["io_uring_setup", "io_uring_enter", "io_uring_register"], "action": "SCMP_ACT_ALLOW"}]}


class Sandbox:
    """A home with the box's key, a units' folder, a 128 GB box's memory, the test's tools, and a clone of the repository.
    small=True: the clone's list of files is the test's, forty ranges of a few bytes whose concatenation is the model, a
    vision tower and two Engram tables of a few bytes, all in FAKE_REMOTE, which the clone's gguf-fetch.py copies from."""

    def __init__(self, test, small=False, mem_gib=121.6, seccomp=True):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="deepseek-lane-"))
        test.addCleanup(shutil.rmtree, self.t, True)
        self.home = self.t / "home"
        self.cfg = self.home / ".config" / "qwen38"
        self.cfg.mkdir(parents=True)
        (self.cfg / "api-key").write_text("k3y-of-this-test\n")
        if seccomp:
            (self.cfg / "seccomp-deepseek-v41.json").write_text(json.dumps(SECCOMP_OK))
        self.units = self.t / "units"
        self.units.mkdir()
        self.ds = self.home / ".local" / "share" / "qwen38-deepseek-v41"
        self.bin = self.t / "bin"
        self.bin.mkdir()
        (self.bin / "docker").write_text(LOGGED.format(tool="docker") + 'case "$1" in info) echo "$HOME" ;; esac\nexit 0\n')
        # nothing privileged is ever asked, and nothing comes from the network: each says so in the log and fails
        for tool in ("sudo", "systemctl", "curl"):
            (self.bin / tool).write_text(LOGGED.format(tool=tool) + "exit 1\n")
        for tool in ("docker", "sudo", "systemctl", "curl"):
            (self.bin / tool).chmod(0o755)
        # what disk a path is on, and its room, are the test's to say, never the machine's: on a runner whose /tmp reads
        # rotational (GitHub's), every fetch was refused (found by its CI on the pull request, 2026-12-17), and under a
        # /tmp of less than 19 GiB free (a tmpfs) every fetch was refused for its room (found in review, the same day).
        # findmnt and lsblk saying nothing is a disk the installer cannot tell, which it takes as fast; df says 900 GiB
        # free. A test of a slow disk or of too little room writes its own
        for tool in ("findmnt", "lsblk"):
            (self.bin / tool).write_text("#!/bin/bash\nexit 1\n")
        (self.bin / "df").write_text('#!/bin/bash\necho Avail\necho "  900G"\n')
        for tool in ("findmnt", "lsblk", "df"):
            (self.bin / tool).chmod(0o755)
        (self.t / "meminfo").write_text(f"MemTotal:       {int(mem_gib * 1048576)} kB\n"
                                        f"MemAvailable:   {int(mem_gib * 1048576) - 4000000} kB\n")
        self.clone = self.t / "repo"
        (self.clone / "lanes").mkdir(parents=True)
        own = {INSTALLER.name, "deepseek-v41-files.txt", "gguf-fetch.py"} if small else {INSTALLER.name}
        for f in (REPO / "lanes").iterdir():
            if f.name not in own:
                (self.clone / "lanes" / f.name).symlink_to(f)
        for d in ("systemd", "clients", "servers"):
            (self.clone / d).symlink_to(REPO / d)
        (self.clone / "lanes" / INSTALLER.name).write_text(TEXT)
        self.remote = self.t / "remote"
        self.remote.mkdir()
        if small:
            # the model a GGUF of the test's at the pack's window, cut in 40 ranges; served, its window is the lane's
            filler = b"".join(f"range {i:02d} of the model of this test\n".encode() * (i + 1) for i in range(1, 41))
            self.model = gguf(1048576, filler)
            self.served = gguf(524288, filler)
            cut = [len(self.model) * i // 40 for i in range(41)]
            self.parts = [(f"{BASE}.part{i:02d}-of-40", self.model[cut[i - 1]:cut[i]]) for i in range(1, 41)]
            (self.clone / "lanes" / INSTALLER.name).write_text(TEXT.replace(
                PINS["DEEPSEEK_V41_SERVED_SHA"], hashlib.sha256(self.served).hexdigest()))
            self.others = {VISION: b"the vision tower of this test\n", ENGRAM[0]: b"the Engram table 47 of this test\n",
                           ENGRAM[1]: b"the Engram table 48 of this test\n"}
            lines = [f"part {n}={sha_size(c)}" for n, c in self.parts]
            lines += [f"vision {VISION}={sha_size(self.others[VISION])}"]
            lines += [f"engram {n}={sha_size(self.others[n])}" for n in ENGRAM]
            lines += [f"assembled {BASE}={sha_size(self.model)}"]
            (self.clone / "lanes" / "deepseek-v41-files.txt").write_text("# the test's files\n" + "\n".join(lines) + "\n")
            (self.clone / "lanes" / "gguf-fetch.py").write_text(FETCH)
            for n, c in self.parts + list(self.others.items()):
                (self.remote / n.replace("/", "_")).write_bytes(c)
        self.log = self.t / "calls.log"
        self.fetch_log = self.t / "fetched.log"

    def run(self, *args, **env):
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units),
             "QWEN38_MEMINFO": str(self.t / "meminfo"), "DOCKER_LOG": str(self.log), "FETCH_LOG": str(self.fetch_log),
             "FAKE_REMOTE": str(self.remote), "HF_HUB_OFFLINE": "1", **env}
        r = subprocess.run(["bash", str(self.clone / "lanes" / INSTALLER.name), *args], capture_output=True, text=True,
                           env=e, timeout=300)
        return r.returncode, r.stdout + r.stderr

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def fetched(self):
        return self.fetch_log.read_text().splitlines() if self.fetch_log.exists() else []

    def changes(self):
        """The calls that would change the box or reach the network: any sudo, any curl, any systemctl but its questions,
        any docker but its questions (info, images, image inspect)."""
        return [c for c in self.calls() if c.startswith(("sudo", "curl"))
                or (c.startswith("systemctl") and c.split()[1:2] not in (["is-active"], ["is-enabled"], ["show"]))
                or (c.startswith("docker") and c.split()[1:2] not in (["info"], ["images"])
                    and c.split()[1:3] != ["image", "inspect"])]

    def fetch_blobs(self):
        root = self.ds / ".fetch" / "hub" / ("models--" + PINS["DEEPSEEK_V41_REPO"].replace("/", "--")) / "blobs"
        return sorted(p.name for p in root.iterdir()) if root.is_dir() else []


class TheFiles(unittest.TestCase):
    """--fetch, as switch-model.sh runs it before --stage: what is missing fetched, the model assembled from its ranges,
    each file checked against its pin once, the Engram kept off a slow disk; no sudo, no docker, no network of its own."""

    def test_the_model_is_assembled_from_its_ranges_and_each_range_goes_once_appended(self):
        box = Sandbox(self, small=True)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        # the model assembled, then its window set to the lane's in its header: 8 bytes, the file of the same size
        self.assertEqual((box.ds / BASE).read_bytes(), box.served)
        self.assertIn("the model's window: 524,288 tokens, written in its header (it held 1,048,576)", out)
        self.assertIn("checking the model as the lane serves it against its pin", out)
        self.assertFalse((box.ds / f"{BASE}.assembling").exists())
        for name, content in box.others.items():
            self.assertEqual((box.ds / name).read_bytes(), content, name)
        # every file came once, and no range is left in the folder's cache once appended
        self.assertEqual(sorted(box.fetched()), sorted([n for n, _ in box.parts] + list(box.others)))
        self.assertEqual(box.fetch_blobs(), [])
        # each file's check recorded, so that the next run does not read 318 GB again
        self.assertEqual(len(list((box.ds / ".checked").iterdir())), 4)
        self.assertEqual(box.changes(), [])
        # the next run fetches nothing, assembles nothing and checks nothing again
        box.fetch_log.unlink()
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertIn("the pack's files: all downloaded", out)
        self.assertNotIn("checking", out)
        self.assertEqual(box.fetched(), [])

    def test_a_folder_reached_through_a_link_holds_no_link_of_the_model(self):
        """The home's share reached through a link (another disk mounted there): the model fetched in its folder is no
        link, and its install said it was one, the resolved path compared with the one as written (found in review,
        2026-12-17)."""
        box = Sandbox(self, small=True)
        real = box.t / "real-share"
        real.mkdir()
        (box.home / ".local").mkdir(parents=True)
        (box.home / ".local" / "share").symlink_to(real)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertEqual((real / "qwen38-deepseek-v41" / BASE).read_bytes(), box.served)
        self.assertNotIn("the model is a link", out)

    def test_a_run_cut_short_resumes_where_it_stopped_and_fetches_no_range_again(self):
        box = Sandbox(self, small=True)
        k = 7
        box.ds.mkdir(parents=True)
        # the first k ranges appended, then half of the next one when the run stopped; the ranges after it in the cache
        with open(box.ds / f"{BASE}.assembling", "wb") as f:
            f.write(b"".join(c for _, c in box.parts[:k]) + box.parts[k][1][:len(box.parts[k][1]) // 2])
        for n, _ in box.parts[:k]:
            (box.remote / n).unlink()             # gone upstream: a fetch of one of them fails the run
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"resuming the assembly of the model after its range {k} of 40", out)
        self.assertEqual((box.ds / BASE).read_bytes(), box.served)
        self.assertFalse(set(box.fetched()) & {n for n, _ in box.parts[:k]})

    def test_a_model_that_is_not_the_pinned_one_is_removed(self):
        box = Sandbox(self, small=True)
        n, c = box.parts[3]
        (box.remote / n).write_bytes(c[:-1] + b"?")
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("the assembled model is not the pinned one", out)
        self.assertFalse((box.ds / BASE).exists())
        self.assertFalse((box.ds / f"{BASE}.assembling").exists())

    def test_files_already_on_another_disk_are_used_where_they_are_and_checked_once(self):
        box = Sandbox(self, small=True)
        other = box.t / "other-disk"
        for name, content in [(BASE, box.model)] + list(box.others.items()):
            (other / name).parent.mkdir(parents=True, exist_ok=True)
            (other / name).write_bytes(content)
            (box.ds / name).parent.mkdir(parents=True, exist_ok=True)
            (box.ds / name).symlink_to(other / name)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertEqual(box.fetched(), [])
        self.assertEqual(out.count("against its pin, once"), 4)
        # the model's window written where the link leads, its link kept, and said (the docs said "used as it is")
        self.assertEqual((other / BASE).read_bytes(), box.served)
        self.assertTrue((box.ds / BASE).is_symlink())
        self.assertIn(f"the model is a link to {other / BASE}: its window is written there", out)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("against its pin, once", out)
        self.assertNotIn("window", out)
        # the unit mounts each file where its link leads
        stage = box.t / "stage.service"
        rc, out = box.run("--stage", str(stage))
        self.assertEqual(rc, 0, out)
        unit = stage.read_text()
        self.assertIn(f"source={other / BASE},target=/models/{BASE},readonly", unit)
        self.assertIn(f"source={other / ENGRAM[0]},target=/engram/model-00047-of-00048.safetensors,readonly", unit)

    def test_a_file_that_is_not_the_pinned_one_is_refused(self):
        box = Sandbox(self, small=True)
        (box.ds).mkdir(parents=True)
        good = box.others[VISION]
        (box.ds / VISION).write_bytes(b"x" * len(good))   # its pinned size, not its bytes
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn(f"{VISION} ({box.ds / VISION}) is not the pinned file", out)

    def test_the_room_it_asks_counts_the_kv_checkpoints_its_engine_keeps(self):
        """The engine writes up to 16 GiB of KV checkpoints in the lane's folder as it serves (--kv-disk-space), which the
        room asked before a download did not count (found in review, 2026-12-17)."""
        box = Sandbox(self, small=True)
        for free, ok in ((18, False), (19, True)):
            (box.bin / "df").write_text(f'#!/bin/bash\necho Avail\necho "  {free}G"\n')
            (box.bin / "df").chmod(0o755)
            rc, out = box.run("--fetch")
            if ok:
                self.assertEqual(rc, 0, out)
            else:
                self.assertNotEqual(rc, 0)
                self.assertIn(f"18 GiB free under {box.ds}, the pack's files and the 16 GiB of KV checkpoints its engine keeps "
                              "there need about 19 GiB more", out)
                self.assertEqual(box.fetched(), [])

    def test_the_engram_on_a_usb_disk_is_refused_before_a_byte_comes(self):
        box = Sandbox(self, small=True)
        (box.bin / "findmnt").write_text("#!/bin/bash\necho /dev/sdz1\n")
        (box.bin / "lsblk").write_text('#!/bin/bash\ncase "$*" in\n  "-no PKNAME /dev/sdz1") echo sdz ;;\n'
                                       '  "-dno TRAN /dev/sdz") echo usb ;;\n  "-dno ROTA /dev/sdz") echo 0 ;;\nesac\n')
        for tool in ("findmnt", "lsblk"):
            (box.bin / tool).chmod(0o755)
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("the Engram tables are (or would be written) on a usb disk", out)
        self.assertEqual(box.fetched(), [])
        rc, out = box.run("--fetch", DEEPSEEK_V41_SLOW_DISK="1")
        self.assertEqual(rc, 0, out)
        self.assertEqual((box.ds / BASE).read_bytes(), box.served)
        # kept for the runs after: a Load from the cockpit runs --fetch with none of the user's environment, and refused the
        # tables on that disk again (found in review, 2026-12-17)
        self.assertEqual((box.cfg / "deepseek-v41-slow-disk").read_text(), "1\n")
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        # and forgotten once given as anything else, the run refused at once
        rc, out = box.run("--fetch", DEEPSEEK_V41_SLOW_DISK="0")
        self.assertNotEqual(rc, 0)
        self.assertIn("the Engram tables are (or would be written) on a usb disk", out)
        self.assertFalse((box.cfg / "deepseek-v41-slow-disk").exists())
        self.assertNotEqual(box.run("--fetch")[0], 0)

    def test_the_engram_on_an_internal_disk_is_taken_and_on_a_rotational_one_refused(self):
        """What disk the tables go to is read from its transport and whether it spins: an internal NVMe disk, the box's,
        takes them, and a rotational one is refused as a USB one is. Each branch is played by a test of its own: they were
        played before by whatever disk the suite ran on, the box's NVMe here and a rotational one on GitHub's runners
        (found in review, 2026-12-17)."""
        for tran, rota, refused in (("nvme", "0", ""), ("sata", "1", "rotational")):
            with self.subTest(tran=tran, rota=rota):
                box = Sandbox(self, small=True)
                (box.bin / "findmnt").write_text("#!/bin/bash\necho /dev/nvme0n1p2\n")
                (box.bin / "lsblk").write_text('#!/bin/bash\ncase "$*" in\n  "-no PKNAME /dev/nvme0n1p2") echo nvme0n1 ;;\n'
                                               f'  "-dno TRAN /dev/nvme0n1") echo {tran} ;;\n'
                                               f'  "-dno ROTA /dev/nvme0n1") echo {rota} ;;\nesac\n')
                rc, out = box.run("--fetch")
                if refused:
                    self.assertNotEqual(rc, 0)
                    self.assertIn(f"the Engram tables are (or would be written) on a {refused} disk", out)
                    self.assertEqual(box.fetched(), [])
                else:
                    self.assertEqual(rc, 0, out)
                    self.assertEqual((box.ds / BASE).read_bytes(), box.served)

    def test_a_seccomp_profile_that_does_not_come_as_pinned_is_not_used(self):
        box = Sandbox(self, small=True, seccomp=False)
        (box.bin / "curl").write_text(LOGGED.format(tool="curl") + 'while [ $# -gt 0 ]; do [ "$1" = -o ] && '
                                      'printf "{}" > "$2"; shift; done\nexit 0\n')
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("Docker's seccomp profile came with sha256", out)
        self.assertFalse((box.cfg / "seccomp-deepseek-v41.json").exists())
        self.assertTrue(any(PINS["DEEPSEEK_V41_SECCOMP_URL"] in c for c in box.calls() if c.startswith("curl")))

    def place_model(self, box, content):
        """The pack's other files where they belong, checked; the model given, never checked."""
        for name, c in box.others.items():
            (box.ds / name).parent.mkdir(parents=True, exist_ok=True)
            (box.ds / name).write_bytes(c)
        (box.ds / BASE).write_bytes(content)

    def test_a_model_its_lane_served_before_is_checked_once_and_not_written(self):
        box = Sandbox(self, small=True)
        self.place_model(box, box.served)
        before = (box.ds / BASE).stat().st_mtime_ns
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"checking {BASE} against its pin, once", out)
        self.assertNotIn("written in its header", out)
        self.assertEqual(((box.ds / BASE).read_bytes(), (box.ds / BASE).stat().st_mtime_ns), (box.served, before))
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("checking", out)

    def test_a_model_that_is_neither_pin_is_refused_and_not_written(self):
        box = Sandbox(self, small=True)
        other = gguf(1048576, b"another model of the same size" + b"." * (len(box.model) - 1 - 30 - len(gguf(0, b""))) + b"!")
        self.assertEqual(len(other), len(box.model))
        self.place_model(box, other)
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn(f"{BASE} ({box.ds / BASE}) is not the pinned file", out)
        self.assertIn("(as the pack publishes it) or", out)
        self.assertEqual((box.ds / BASE).read_bytes(), other)

    def test_a_model_it_may_not_write_is_refused_with_the_way_out(self):
        box = Sandbox(self, small=True)
        self.place_model(box, box.model)
        (box.ds / BASE).chmod(0o444)
        if os.access(box.ds / BASE, os.W_OK):
            self.skipTest("run as root: every file is writable")
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("the lane writes the model's window in its header", out)
        self.assertIn("is not writable by", out)
        self.assertEqual((box.ds / BASE).read_bytes(), box.model)

    def test_a_window_written_that_is_not_the_lane_s_pin_is_written_back(self):
        box = Sandbox(self, small=True)
        installer = box.clone / "lanes" / INSTALLER.name
        installer.write_text(installer.read_text().replace(hashlib.sha256(box.served).hexdigest(), "0" * 64))
        self.place_model(box, box.model)
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("the model with its window written is not the lane's pin", out)
        self.assertEqual((box.ds / BASE).read_bytes(), box.model)

    def test_a_64_gb_box_refuses_it_before_anything(self):
        box = Sandbox(self, mem_gib=60.0)
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("needs a 128 GB DGX Spark", out)
        self.assertEqual(box.calls(), [])


def exec_command(unit):
    """The ExecStart command as bash runs it: systemd joins the lines a backslash ends, and hands bash a $ for each $$."""
    line = unit[unit.index("ExecStart=/bin/bash -c '") + len("ExecStart=/bin/bash -c '"):]
    line = line[:line.index("'\nExecStop=")]
    return line.replace("\\\n", " ").replace("$$", "$")


class TheStagedUnit(unittest.TestCase):
    def stage(self, box, **env):
        out = box.t / "stage.service"
        rc, said = box.run("--stage", str(out), **env)
        self.assertEqual(rc, 0, said)
        return out.read_text(), said

    def test_the_unit_serves_the_model_whole_from_its_files_where_they_are(self):
        box = Sandbox(self)
        unit, _ = self.stage(box)
        self.assertNotRegex(unit, r"__[A-Z][A-Z0-9_]*__", "a placeholder left")
        cmd = exec_command(unit)
        self.assertIn(f" {PINS['DEEPSEEK_V41_IMAGE']} ", cmd)
        self.assertIn(f"--mount type=bind,source={box.ds / BASE},target=/models/{BASE},readonly", cmd)
        self.assertIn(f"--mount type=bind,source={box.ds / VISION},target=/models/{VISION},readonly", cmd)
        for name in ENGRAM:
            self.assertIn(f"--mount type=bind,source={box.ds / name},target=/engram/{name.split('/')[1]},readonly", cmd)
        self.assertIn(f"--mount type=bind,source={box.ds / 'kv'},target=/kv ", cmd)
        self.assertIn(f"--security-opt seccomp={box.cfg / 'seccomp-deepseek-v41.json'} ", cmd)
        for flags in (f"--cuda -m /models/{BASE}", f"--engram-dir /engram --vision-gguf /models/{VISION}",
                      f"--model-id {SERVED}", "--mem-budget-mb 110000 --mem-floor-gb 4", "--kv-disk-dir /kv --kv-disk-space 16G",
                      "--host 127.0.0.1 --port 30000", "--ipc host --ulimit memlock=-1"):
            self.assertIn(flags, cmd)
        # the window is the model's own (ds4-dfm-rs refuses --ctx for V4.1), and the engine asks no key: no flag says one
        self.assertNotIn("--ctx", cmd)
        self.assertNotIn("api-key", cmd)
        self.assertNotIn("k3y-of-this-test", unit)
        # its start checks the model, its vision tower, the two Engram tables and the seccomp profile
        files = re.search(r'bash "\$check" qwen38-deepseek-v41\.service deepseek-v41 (.+?) \|\| exit', cmd).group(1).split()
        self.assertEqual(files, [str(box.ds / BASE), str(box.ds / VISION)] + [str(box.ds / n) for n in ENGRAM]
                         + [str(box.cfg / "seccomp-deepseek-v41.json")])
        r = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((box.cfg / "llamacpp-files.sh").is_file())
        self.assertIn("RestartPreventExitStatus=78", unit)

    def test_its_engine_listens_on_the_loopback_alone(self):
        box = Sandbox(self)
        unit, said = self.stage(box, ENGINE_BIND="0.0.0.0")
        self.assertIn("--host 127.0.0.1 --port 30000", exec_command(unit))
        self.assertNotIn("0.0.0.0", exec_command(unit))
        self.assertIn("has no key of its own: it listens on 127.0.0.1, not on 0.0.0.0", said)

    def gate(self, unit, avail_gib):
        """The memory gate of the unit's start, run against a memory of the test's: (its exit code, what it said)."""
        cmd = exec_command(unit)
        gate = cmd[cmd.index("avail=0;"):cmd.index("exec /usr/bin/docker")]
        meminfo = pathlib.Path(tempfile.mkdtemp(prefix="deepseek-gate-")) / "meminfo"
        self.addCleanup(shutil.rmtree, meminfo.parent, True)
        meminfo.write_text(f"MemTotal:       127535444 kB\nMemFree:         2000000 kB\n"
                           f"MemAvailable:   {int(avail_gib * 1048576)} kB\nBuffers:            1000 kB\n")
        self.assertEqual(gate.count("/proc/meminfo"), 1)
        r = subprocess.run(["bash", "-c", gate.replace("/proc/meminfo", str(meminfo)) + " echo GATE-PASSED"],
                           capture_output=True, text=True, timeout=30)
        return r.returncode, r.stdout + r.stderr

    def test_its_start_stops_before_the_model_without_the_memory_it_needs(self):
        box = Sandbox(self)
        unit, _ = self.stage(box)
        rc, out = self.gate(unit, 115.9)
        self.assertEqual(rc, 78, out)
        self.assertIn("memory gate: qwen38-deepseek-v41.service needs 116 GiB of memory available", out)
        self.assertIn("this box has 115 GiB available now", out)
        self.assertNotIn("GATE-PASSED", out)
        rc, out = self.gate(unit, 116.0)
        self.assertEqual((rc, out.strip()), (0, "GATE-PASSED"))
        # the operator's own gate, a number of GiB only, kept for the runs after: a Load from the cockpit renders the unit
        # with none of the user's environment, and put the gate back at 116 (found in review, 2026-12-17)
        record = box.cfg / "deepseek-v41-mem-gate"
        unit, _ = self.stage(box, DEEPSEEK_V41_MEM_GATE_GIB="100")
        self.assertEqual(self.gate(unit, 100.5)[0], 0)
        self.assertEqual(self.gate(unit, 99.9)[0], 78)
        self.assertEqual(record.read_text(), "100\n")
        unit, _ = self.stage(box)
        self.assertEqual(self.gate(unit, 100.5)[0], 0)
        rc, out = box.run("--stage", str(box.t / "x.service"), DEEPSEEK_V41_MEM_GATE_GIB="lots")
        self.assertNotEqual(rc, 0)
        self.assertIn("DEEPSEEK_V41_MEM_GATE_GIB is a number of GiB, got: lots", out)
        rc, out = box.run("--fetch", DEEPSEEK_V41_MEM_GATE_GIB="lots")
        self.assertIn("DEEPSEEK_V41_MEM_GATE_GIB is a number of GiB, got: lots", out)
        self.assertEqual(record.read_text(), "100\n", "a gate refused is never kept")
        unit, _ = self.stage(box, DEEPSEEK_V41_MEM_GATE_GIB="116")
        self.assertEqual(self.gate(unit, 115.9)[0], 78)
        self.assertFalse(record.exists())
        # a record that holds no number stops every run but an --uninstall, and names itself
        record.write_text("lots\n")
        rc, out = box.run("--stage", str(box.t / "x.service"))
        self.assertNotEqual(rc, 0)
        self.assertIn(f"{record} holds no number of GiB (it holds: lots)", out)
        self.assertEqual(box.run("--uninstall")[0], 0)

    def test_its_kv_folder_is_made_once_the_model_is_there(self):
        """A box that never fetched the lane holds no folder of it: every update rendered its unit and made an empty kv/,
        which uninstall.sh then listed as the lane's weights (found in review, 2026-12-17)."""
        box = Sandbox(self)
        unit, _ = self.stage(box)
        self.assertIn(f"--mount type=bind,source={box.ds / 'kv'},target=/kv ", exec_command(unit))
        self.assertFalse(box.ds.exists(), "no folder of a lane never fetched")
        box.ds.mkdir(parents=True)
        (box.ds / BASE).write_bytes(gguf(524288, b"the model"))
        self.stage(box)
        self.assertTrue((box.ds / "kv").is_dir())

    def test_its_folder_is_kept_for_the_runs_after_and_said_plainly_when_wrong(self):
        box = Sandbox(self)
        other = box.t / "nvme" / "deepseek"
        unit, _ = self.stage(box, DEEPSEEK_V41_DIR=str(other))
        self.assertIn(f"source={other / BASE},target=/models/{BASE}", unit)
        self.assertEqual((box.cfg / "deepseek-v41-dir").read_text().strip(), str(other))
        unit, _ = self.stage(box)                      # a Load stages with none of the user's environment
        self.assertIn(f"source={other / BASE},target=/models/{BASE}", unit)
        unit, _ = self.stage(box, DEEPSEEK_V41_DIR=str(box.ds))
        self.assertFalse((box.cfg / "deepseek-v41-dir").exists())
        for bad, said in ((str(box.t / "a b"), "may hold no space, comma or |"), ("relative/dir", "must be an absolute path")):
            rc, out = box.run("--stage", str(box.t / "x.service"), DEEPSEEK_V41_DIR=bad)
            self.assertNotEqual(rc, 0, bad)
            self.assertIn(said, out)

    def test_engram_tables_under_other_names_are_refused(self):
        box = Sandbox(self)
        (box.ds / "deepseek-engram").mkdir(parents=True)
        (box.ds / ENGRAM[0]).symlink_to(box.t / "elsewhere" / "engram-47.safetensors")
        rc, out = box.run("--stage", str(box.t / "x.service"))
        self.assertNotEqual(rc, 0)
        self.assertIn("the engine reads them by their names", out)


def lanes(box, script, *args):
    """lanes.sh's functions run in the test's home with its tools, as an update runs them: (exit code, what they said)."""
    r = subprocess.run(["bash", "-c", f'set -euo pipefail\n. "{REPO}/lanes/lanes.sh"\n{script}', "lanes", *map(str, args)],
                       capture_output=True, text=True, timeout=120,
                       env={"PATH": f"{box.bin}:/usr/bin:/bin", "HOME": str(box.home), "DOCKER_LOG": str(box.log)})
    return r.returncode, r.stdout + r.stderr


class AnUpdateOfIt(unittest.TestCase):
    """What an update reads of its unit (lanes.sh's unit_needs, which install.sh's side_install and unit_put ask): nothing
    while the box has all it reads, and the mark of a moved pin's files once a version moves one."""

    def staged(self, box, name):
        out = box.t / name
        rc, said = box.run("--stage", str(out))
        self.assertEqual(rc, 0, said)
        return out

    def test_a_unit_whose_files_are_all_there_lacks_nothing(self):
        """Its --model-id is the name it serves under: read as a repository, its checkpoint was never there, every update
        took the lane for one that lacked it and skipped the rest of its update, and a new unit of it never waited for
        its Load (found in review, 2026-12-17)."""
        box = Sandbox(self, small=True)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        unit = self.staged(box, "unit.service")
        self.assertIn(f"--model-id {SERVED}", unit.read_text())
        self.assertEqual(lanes(box, 'unit_needs "$1"', unit), (0, ""))

    def test_a_moved_pin_is_what_its_new_unit_lacks_until_its_load(self):
        """The pack's files keep their names whatever the pins: a version that moved one rendered the same unit, and an
        update took the lane for whole and fetched or hashed 113.6 GB in the update itself. The unit names the mark of
        its pins, made once its files are checked against them (found in review, 2026-12-17)."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        old = self.staged(box, "old.service")
        marks = sorted(m.name for m in (box.ds / ".checked").glob("pins-*"))
        self.assertEqual(len(marks), 1)
        self.assertIn(f'[ -f "{box.ds / ".checked" / marks[0]}" ]', old.read_text())
        # the next version pins another vision tower
        tower = b"the vision tower of the next version, a larger one\n"
        (box.remote / VISION.replace("/", "_")).write_bytes(tower)
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        listing.write_text(re.sub(rf"(?m)^vision {re.escape(VISION)}=.*$", f"vision {VISION}={sha_size(tower)}",
                                  listing.read_text()))
        new = self.staged(box, "new.service")
        mark = re.search(r'\[ -f "([^"$]+/pins-[0-9a-f]{16})" \] \|\| \{ echo "preflight:', new.read_text()).group(1)
        self.assertNotEqual(pathlib.Path(mark).name, marks[0])
        self.assertEqual(lanes(box, 'unit_needs "$1"', new), (0, f"path {mark}\n"))
        self.assertEqual(lanes(box, 'unit_needs "$1"', old), (0, ""), "the unit in place keeps serving what it served")
        self.assertEqual(lanes(box, 'unit_put_waits "$1" "$2"', new, old)[0], 0, "its new unit waits for the Load")
        # the Load: what moved fetched and checked, the mark of the new pins made, the old one gone
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertEqual(box.fetched()[before:], [VISION])
        self.assertEqual(list((box.ds / ".checked").glob("pins-*")), [], "no mark while its files change")
        self.staged(box, "after.service")
        self.assertEqual(sorted(m.name for m in (box.ds / ".checked").glob("pins-*")), [pathlib.Path(mark).name])
        self.assertEqual(lanes(box, 'unit_needs "$1"', new), (0, ""))

    def test_the_mark_of_the_unit_in_place_stays_until_a_file_changes(self):
        """A version whose list of files changes in its words alone, its files the same: its unit names another mark,
        made as it is rendered. The mark of the unit in place stays: taken away there, that unit read as lacking its
        files, an update put the new unit in its place without waiting, its image there or not, and the unit in place no
        longer started (found in review, 2026-12-17)."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        old = self.staged(box, "old.service")
        (first,) = (box.ds / ".checked").glob("pins-*")
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        listing.write_text(listing.read_text().replace("# the test's files\n", "# the test's files, said again\n"))
        new = self.staged(box, "new.service")
        self.assertEqual(sorted(m.name for m in (box.ds / ".checked").glob("pins-*")),
                         sorted({first.name, re.search(r'/(pins-[0-9a-f]{16})" \] \|\|', new.read_text()).group(1)}))
        self.assertEqual(len(list((box.ds / ".checked").glob("pins-*"))), 2)
        self.assertEqual(lanes(box, 'unit_needs "$1"', old), (0, ""), "the unit in place keeps serving what it served")
        self.assertEqual(lanes(box, 'unit_needs "$1"', new), (0, ""))
        # once a file changes, every mark goes: a mark left says what it says
        tower = b"the vision tower of the next version, a larger one\n"
        (box.remote / VISION.replace("/", "_")).write_bytes(tower)
        listing.write_text(re.sub(rf"(?m)^vision {re.escape(VISION)}=.*$", f"vision {VISION}={sha_size(tower)}",
                                  listing.read_text()))
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertEqual(list((box.ds / ".checked").glob("pins-*")), [])

    def test_a_pin_moved_at_the_same_size_is_fetched_again(self):
        """The next version pins another vision tower, or another table, of the same size: taken for whole by its size,
        it was hashed and refused at the Load, to be removed by hand (found in review, 2026-12-17). Its record says the file
        there is the one checked against the pin before: it is fetched again, as a file of another size is."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        self.staged(box, "old.service")
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        moved = {VISION: b"the vision tower of next test\n", ENGRAM[1]: b"the Engram table 48 of next test\n"}
        for name, data in moved.items():
            self.assertEqual(len(data), len(box.others[name]))
            (box.remote / name.replace("/", "_")).write_bytes(data)
            kind = "vision" if name == VISION else "engram"
            listing.write_text(re.sub(rf"(?m)^{kind} {re.escape(name)}=.*$", f"{kind} {name}={sha_size(data)}",
                                      listing.read_text()))
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("is not the pinned file", out)
        self.assertEqual(sorted(box.fetched()[before:]), sorted(moved))
        for name, data in moved.items():
            self.assertEqual((box.ds / name).read_bytes(), data, name)
        self.assertEqual((box.ds / ENGRAM[0]).read_bytes(), box.others[ENGRAM[0]], "what did not move stays")
        unit = self.staged(box, "new.service")
        self.assertEqual(lanes(box, 'unit_needs "$1"', unit), (0, ""))
        # the model, as the lane serves it, is no move: nothing of it fetched again, then or at the next Load
        rc, out = box.run("--fetch")
        self.assertEqual((rc, len(box.fetched())), (0, before + len(moved)), out)

    def test_a_model_moved_at_the_same_size_is_fetched_again_from_its_ranges(self):
        """The next version pins another model of the same size, its ranges and the sha it is served at with it: the model
        there, its record at the lane's sha of the version before, is fetched again from its ranges and assembled, its
        window written, once (found in review, 2026-12-17: neither path of the model was tested)."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        self.staged(box, "old.service")
        filler = box.model[len(gguf(1048576, b"")):].replace(b"range", b"Range")
        model, served = gguf(1048576, filler), gguf(524288, filler)
        self.assertEqual((len(model), len(served)), (len(box.model), len(box.served)))
        cut = [len(model) * i // 40 for i in range(41)]
        parts = [(f"{BASE}.part{i:02d}-of-40", model[cut[i - 1]:cut[i]]) for i in range(1, 41)]
        for name, data in parts:
            (box.remote / name).write_bytes(data)
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        text = listing.read_text()
        for name, data in parts:
            text = re.sub(rf"(?m)^part {re.escape(name)}=.*$", f"part {name}={sha_size(data)}", text)
        listing.write_text(re.sub(rf"(?m)^assembled {re.escape(BASE)}=.*$", f"assembled {BASE}={sha_size(model)}", text))
        installer = box.clone / "lanes" / INSTALLER.name
        installer.write_text(installer.read_text().replace(hashlib.sha256(box.served).hexdigest(),
                                                           hashlib.sha256(served).hexdigest()))
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("is not the pinned file", out)
        self.assertEqual(box.fetched()[before:], [name for name, _ in parts])
        self.assertEqual((box.ds / BASE).read_bytes(), served)
        unit = self.staged(box, "new.service")
        self.assertEqual(lanes(box, 'unit_needs "$1"', unit), (0, ""))
        rc, out = box.run("--fetch")
        self.assertEqual((rc, len(box.fetched())), (0, before + 40), out)

    def test_a_file_put_there_by_hand_at_a_moved_pin_is_checked_not_fetched(self):
        """The next version pins another vision tower of the same size, and its file is put there by hand before the Load
        (another date than its record's): nothing says it is the one checked before, and it is hashed against the new
        pin, once, never fetched again over it."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        tower = b"the vision tower of next test\n"
        self.assertEqual(len(tower), len(box.others[VISION]))
        (box.remote / VISION.replace("/", "_")).write_bytes(tower)
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        listing.write_text(re.sub(rf"(?m)^vision {re.escape(VISION)}=.*$", f"vision {VISION}={sha_size(tower)}",
                                  listing.read_text()))
        (box.ds / VISION).write_bytes(tower)
        os.utime(box.ds / VISION, (1_600_000_000, 1_600_000_000))
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(box.fetched()), before)
        self.assertIn(f"checking {VISION} against its pin, once", out)
        self.assertEqual((box.ds / VISION).read_bytes(), tower)

    def test_a_file_whose_record_says_another_file_is_still_refused(self):
        """A file put there by hand since its record (another date): nothing says it is the one checked before, and it is
        hashed and refused as before, never replaced unasked."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        tower = box.ds / VISION
        tower.write_bytes(b"the vision tower of this tesT\n")
        os.utime(tower, (1_700_000_000, 1_700_000_000))
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0)
        self.assertIn("is not the pinned file", out)
        self.assertEqual(len(box.fetched()), before)

    def test_the_mark_of_the_unit_in_place_stays_through_a_fetch_that_fails(self):
        """The marks went before the download began, not when a file in place changed: through a long fetch, and after one
        that failed, the unit in place, its files untouched, no longer started, a crash of its engine or a reboot with it
        as the boot lane left the box with no lane (found in review, 2026-12-17). A moved tower that cannot be fetched,
        then a model whose assembly is refused: the mark stays, the files in place as they were."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        self.staged(box, "old.service")
        (mark,) = (box.ds / ".checked").glob("pins-*")
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        first = listing.read_text()
        tower = b"the vision tower of a next version the remote lacks\n"
        (box.remote / VISION.replace("/", "_")).unlink()
        listing.write_text(re.sub(rf"(?m)^vision {re.escape(VISION)}=.*$", f"vision {VISION}={sha_size(tower)}", first))
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the test's remote has no", out)
        self.assertTrue(mark.exists(), "the unit in place still starts: its files are the ones it was checked with")
        self.assertEqual((box.ds / VISION).read_bytes(), box.others[VISION])
        # a next model, of the same size: its ranges fetched, its assembly refused at its sha (the pin of the model as the
        # pack publishes it, wrong here): the model in place, and the mark, as they were
        filler = box.model[len(gguf(1048576, b"")):].replace(b"range", b"Range")
        model, served = gguf(1048576, filler), gguf(524288, filler)
        cut = [len(model) * i // 40 for i in range(41)]
        parts = [(f"{BASE}.part{i:02d}-of-40", model[cut[i - 1]:cut[i]]) for i in range(1, 41)]
        text = first
        for name, data in parts:
            (box.remote / name).write_bytes(data)
            text = re.sub(rf"(?m)^part {re.escape(name)}=.*$", f"part {name}={sha_size(data)}", text)
        listing.write_text(re.sub(rf"(?m)^assembled {re.escape(BASE)}=.*$",
                                  f"assembled {BASE}={'0' * 64}:{len(model)}", text))
        installer = box.clone / "lanes" / INSTALLER.name
        installer.write_text(installer.read_text().replace(hashlib.sha256(box.served).hexdigest(),
                                                           hashlib.sha256(served).hexdigest()))
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the assembled model is not the pinned one", out)
        self.assertTrue(mark.exists())
        self.assertEqual((box.ds / BASE).read_bytes(), box.served)

    def test_a_file_in_place_that_changed_since_its_check_takes_the_marks_away_before_its_fetch(self):
        """Kept through the fetch, the mark let the unit in place start on a file that was no longer the one it was
        checked with (a copy cut short, a disk's error): during the download, and after one that failed (found in review,
        2026-12-17). A file whose size or date is not its record's takes the marks away before anything is fetched; a
        file its record says keeps them (test_the_mark_of_the_unit_in_place_stays_through_a_fetch_that_fails)."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        self.staged(box, "old.service")
        (mark,) = (box.ds / ".checked").glob("pins-*")
        table = box.ds / ENGRAM[0]
        whole = table.read_bytes()
        table.write_bytes(whole[:-5])
        remote = box.remote / ENGRAM[0].replace("/", "_")
        kept = remote.read_bytes()
        remote.unlink()
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the test's remote has no", out)
        self.assertFalse(mark.exists(), "its unit no longer starts on a table cut short")
        # the table whole again by hand (its date another than its record's): checked against its pin, nothing fetched,
        # and its unit rendered makes the mark again
        table.write_bytes(whole)
        os.utime(table, (1_700_000_000, 1_700_000_000))     # the record keeps its date to the second
        before = len(box.fetched())
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"checking {ENGRAM[0]} against its pin, once", out)
        self.assertEqual(len(box.fetched()), before)
        self.staged(box, "new.service")
        self.assertTrue(mark.exists())
        # a file whose size and date are its record's keeps the marks through a fetch (the remote's tower gone, the fetch
        # of a moved tower fails): see test_the_mark_of_the_unit_in_place_stays_through_a_fetch_that_fails
        del kept

    def test_a_linked_file_cut_short_takes_the_marks_away_though_its_link_is_refused(self):
        """The marks went after linked_away, which refuses a link whose file is not this version's: a file kept on another
        disk and cut short there kept them, and the unit in place started on it (found in review, 2026-12-17)."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        other = box.t / "other-disk"
        other.mkdir()
        (box.ds / VISION).rename(other / VISION)
        (box.ds / VISION).symlink_to(other / VISION)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)                    # the link's file checked where it lies
        self.staged(box, "old.service")
        (mark,) = (box.ds / ".checked").glob("pins-*")
        (other / VISION).write_bytes((other / VISION).read_bytes()[:-4])
        rc, out = box.run("--fetch")
        self.assertNotEqual(rc, 0, out)
        self.assertIn(f"{VISION} is a link to {other / VISION}, which does not hold this version's file there", out)
        self.assertFalse(mark.exists(), "its unit no longer starts on a file cut short")

    def test_a_file_to_fetch_whose_place_is_a_link_is_refused_not_replaced(self):
        """A box that keeps the pack on another disk, by a link in the folder: a file to fetch again (its pin moved, at the
        same size or not, or the link's file gone) took the link's place in the folder, the old file left on the other
        disk, and Engram tables linked from a fast disk landed on the folder's, the run refused at its end for a slow
        disk once they had come (found in review, 2026-12-17). Refused before anything is fetched, the link as it was."""
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        other = box.t / "other-disk"
        other.mkdir()
        (box.ds / VISION).rename(other / VISION)
        (box.ds / VISION).symlink_to(other / VISION)
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        listing = box.clone / "lanes" / "deepseek-v41-files.txt"
        tower = b"the vision tower of next test\n"
        self.assertEqual(len(tower), len(box.others[VISION]))
        (box.remote / VISION.replace("/", "_")).write_bytes(tower)
        listing.write_text(re.sub(rf"(?m)^vision {re.escape(VISION)}=.*$", f"vision {VISION}={sha_size(tower)}",
                                  listing.read_text()))
        before = len(box.fetched())
        for gone in (False, True):
            if gone:
                (other / VISION).unlink()
            rc, out = box.run("--fetch")
            self.assertNotEqual(rc, 0, out)
            self.assertIn(f"{VISION} is a link to {other / VISION}, which does not hold this version's file there", out)
            self.assertIn("put that file there yourself, or remove the link", out)
            self.assertTrue((box.ds / VISION).is_symlink())
            self.assertEqual(pathlib.Path(os.readlink(box.ds / VISION)), other / VISION)
            self.assertEqual(len(box.fetched()), before, "nothing fetched")
            if not gone:
                self.assertEqual((other / VISION).read_bytes(), box.others[VISION])
        # the file of this version's pin put there by hand: checked, and served from where it lies
        (other / VISION).write_bytes(tower)
        os.utime(other / VISION, (1_700_000_000, 1_700_000_000))   # another date than its record's, to the second
        rc, out = box.run("--fetch")
        self.assertEqual(rc, 0, out)
        self.assertTrue((box.ds / VISION).is_symlink())
        self.assertEqual(len(box.fetched()), before)

    def test_its_start_stops_without_the_mark_of_its_pins(self):
        box = Sandbox(self, small=True)
        self.assertEqual(box.run("--fetch")[0], 0)
        unit = self.staged(box, "unit.service").read_text()
        cmd = exec_command(unit)
        mark = re.search(r'\[ -f "([^"$]+/pins-[0-9a-f]{16})" \] \|\| \{ echo "preflight:', unit).group(1)
        head = cmd[cmd.index(f'[ -f "{mark}" ]'):cmd.index("avail=0;")]
        r = subprocess.run(["bash", "-c", head + " echo MARK-FOUND"], capture_output=True, text=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "MARK-FOUND"), r.stderr)
        pathlib.Path(mark).unlink()
        r = subprocess.run(["bash", "-c", head + " echo MARK-FOUND"], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 78)
        self.assertNotIn("MARK-FOUND", r.stdout)
        # said as the cockpit reads a start that lacks its files (dashboard/lifecycle.py, PREFLIGHT_RE)
        self.assertIn("preflight: qwen38-deepseek-v41.service lacks its files: they were not checked against the pins of "
                      "this version", r.stdout)


class ItsUninstall(unittest.TestCase):
    def test_it_takes_away_what_it_wrote_and_keeps_the_pack_said(self):
        box = Sandbox(self)
        box.ds.mkdir(parents=True)
        (box.ds / BASE).write_bytes(gguf(524288, b"the model"))
        (box.ds / ".checked").mkdir()
        (box.ds / ".checked" / BASE).write_text("its record\n")
        (box.ds / ".checked" / "pins-0123456789abcdef").write_text("")
        rc, out = box.run("--uninstall")
        self.assertEqual(rc, 0, out)
        self.assertFalse((box.cfg / "seccomp-deepseek-v41.json").exists())
        # the model kept as the pack publishes it, its window written back, and checked again by the next install, the
        # mark of the pins it was checked against gone with its record
        self.assertEqual((box.ds / BASE).read_bytes(), gguf(1048576, b"the model"))
        self.assertFalse((box.ds / ".checked" / BASE).exists())
        self.assertEqual(list((box.ds / ".checked").glob("pins-*")), [])
        self.assertIn(f"the pack's files are kept in {box.ds} (about 317 GB): delete them yourself for the space: "
                      f"rm -rf {box.ds}\n", out)
        self.assertNotIn("settings are kept", out)
        # no unit was installed: its container goes (a start that failed leaves one), nothing else changes
        self.assertEqual(box.changes(), ["docker rm -f qwen38-deepseek-v41"])


    def test_in_a_folder_of_ones_own_it_names_the_lanes_files_alone_and_keeps_its_settings(self):
        """A folder of the user's choosing may hold more than the lane's files (a disk's own mount point): the command it
        printed was rm -rf of the whole folder; and the record of that folder went with the lane, so that a reinstall
        fetched the 318 GB again into the default one (found in review, 2026-12-17)."""
        box = Sandbox(self)
        other = box.t / "nvme"
        (other / "deepseek-engram").mkdir(parents=True)
        (other / BASE).write_bytes(gguf(524288, b"the model"))
        (other / "photos").mkdir()
        records = [box.cfg / "deepseek-v41-dir", box.cfg / "deepseek-v41-mem-gate", box.cfg / "deepseek-v41-slow-disk"]
        for r, v in zip(records, (other, 100, 1)):
            r.write_text(f"{v}\n")
        rc, out = box.run("--uninstall")
        self.assertEqual(rc, 0, out)
        self.assertFalse((box.cfg / "seccomp-deepseek-v41.json").exists())
        self.assertEqual((other / BASE).read_bytes(), gguf(1048576, b"the model"))
        self.assertIn(f"the pack's files are kept in {other} (about 317 GB): delete them yourself for the space: "
                      f"rm -rf {other / BASE} {other / 'deepseek-engram'}\n", out)
        self.assertNotIn("photos", out)
        self.assertEqual([r.exists() for r in records], [True] * 3)
        self.assertIn("the lane's settings are kept for a next install: " + " ".join(map(str, records)), out)
        self.assertFalse(box.ds.exists())

    def test_in_a_folder_of_ones_own_with_none_of_its_files_it_prints_no_command(self):
        """A folder named for a run that fetched nothing (--units-only): it printed rm -rf and nothing after (found in
        review, 2026-12-17)."""
        box = Sandbox(self)
        other = box.t / "nvme"
        (other / "photos").mkdir(parents=True)
        (box.cfg / "deepseek-v41-dir").write_text(f"{other}\n")
        rc, out = box.run("--uninstall")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("rm -rf", out)
        self.assertNotIn("the pack's files are kept", out)
        self.assertTrue((other / "photos").is_dir())


class ItsProof(unittest.TestCase):
    """vlane_prove as written (lanes/vllm-lane.sh), against a systemctl, a sudo and a curl of this test's: what it asks the
    engine for. V4.1 reasons only when asked, and ds4-dfm-rs reads the level at the request's top alone: the lane's
    proof asks for it there, with room for the reasoning (a reply of 4,096 tokens at most, a tool call of 8,192)."""

    def prove(self, settings, fault=None):
        vl = (REPO / "lanes/vllm-lane.sh").read_text()
        funcs = "\n".join(re.search(rf"^{name}\(\)\{{.*?^\}}$", vl, re.M | re.S).group(0)
                          for name in ("vlane_prove", "vlane_restore_lane", "vlane_ask"))
        t = pathlib.Path(tempfile.mkdtemp(prefix="deepseek-proof-"))
        self.addCleanup(shutil.rmtree, t, True)
        (t / "api-key").write_text("k3y-of-this-test\n")
        # Record the contract with the same Local interface the warmup uses.
        (t / "nano-warmup.py").write_text(r'''
import json, os
from pathlib import Path
here = Path(__file__).parent
fault = os.environ.get("TEST_FAULT")

class Local:
    def __init__(self, port, key):
        assert port == 30000 and key == "k3y-of-this-test"

    def ready(self):
        return fault != "wrong-listener"

    def request(self, path, payload, timeout):
        assert path == "/v1/chat/completions"
        with (here / "asked").open("a") as out:
            print(timeout, json.dumps(payload), sep="\t", file=out)
        if "tools" in payload:
            args = {"city": "Berlin", "unit": "celsius"}
            if fault == "empty": args = []
            if fault == "missing": args.pop("city")
            if fault == "city": args["city"] = "Madrid"
            if fault == "unit": args["unit"] = "fahrenheit"
            call = {"name":"get_weather","arguments":json.dumps(args)}
            m = {"tool_calls":[{"type":"function", "function":call}]}
            end = "length" if fault == "tool-cut" else "tool_calls"
        else:
            m = {"content":"NOT READY" if fault == "negative" else " READY\n"}
            end = "length" if fault == "cut" else "stop"
        return {"choices":[{"message":m, "finish_reason":end}]}
''')
        stubs = f"""
die(){{ echo "DIE: $*"; exit 1; }}
systemctl(){{ case "$1" in show) echo 0 ;; is-active) [ "$3" = "$UNIT" ] && [ "$2" = --quiet ] && [ -f "{t}/ready" ] ;; *) return 3 ;; esac; }}
sudo(){{ case "$1" in journalctl) return 0 ;; *) return 0 ;; esac; }}
sleep(){{ :; }}
curl(){{
  local out="" m="" d="" url="" a
  while [ $# -gt 0 ]; do
    case "$1" in -o) out="$2"; shift ;; -m) m="$2"; shift ;; -d) d="$2"; shift ;; http*) url="$1" ;; esac; shift
  done
  case "$d" in "") echo "$url" >> {t}/ready; return 0 ;; esac
  printf '%s\\t%s\\n' "$m" "$d" >> {t}/asked
  case "$d" in
    *'"tools"'*) echo '{{"choices":[{{"message":{{"reasoning_content":"r","tool_calls":[{{"function":{{"name":"get_weather","arguments":"{{\\"city\\":\\"Berlin\\"}}"}}}}]}}}}]}}' > "$out" ;;
    *) echo '{{"choices":[{{"message":{{"reasoning_content":"r","content":"READY"}}}}]}}' > "$out" ;;
  esac
  printf 200
}}
"""
        script = (f"set -euo pipefail\nUNIT=qwen38-deepseek-v41.service; CONFIG_DIR={t}; PORT=30000; SMOKE=1\n"
                  f"LANE_FILES=(x); VLANE_SHORT=x\n{stubs}\n{funcs}\n{settings}\nvlane_prove\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "TEST_FAULT": fault or ""})
        if fault:
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            if fault == "wrong-listener":
                self.assertFalse((t / "asked").exists())
            else:
                self.assertIn("DIE:", r.stdout)
            self.assertNotIn("k3y-of-this-test", r.stdout + r.stderr)
            return
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        asked = [(m, json.loads(d)) for m, d in (line.split("\t", 1) for line in (t / "asked").read_text().splitlines())]
        return asked, (t / "ready").read_text().split()

    def test_nano_rejects_an_unverified_listener_truncations_and_false_positives(self):
        installer = (REPO / "lanes/install-mistral-5-nano.sh").read_text()
        settings = installer[installer.index("VLANE_SERVED="):installer.index("\n}", installer.index("VLANE_SERVED="))]
        for fault in ("wrong-listener", "negative", "cut", "tool-cut", "empty", "missing", "city", "unit"):
            with self.subTest(fault=fault):
                self.prove(settings, fault)

    def test_nano_proves_both_requests_without_template_kwargs(self):
        # The direct Mistral tokenizer rejects even an empty chat_template_kwargs.
        installer = (REPO / "lanes/install-mistral-5-nano.sh").read_text()
        settings = installer[installer.index("VLANE_SERVED="):installer.index("\n}", installer.index("VLANE_SERVED="))]
        asked, ready = self.prove(settings)
        self.assertEqual(set(ready), {"http://127.0.0.1:30000/health"})
        self.assertEqual([(m, b["max_tokens"]) for m, b in asked], [("240", 1024), ("240", 4096)])
        for _, body in asked:
            self.assertNotIn("chat_template_kwargs", body)
            self.assertEqual(body["model"], "mistral-5-nano")
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertEqual((body["temperature"], body["top_p"], body["min_p"]), (1, 1, 0.005))
        self.assertEqual(asked[1][1]["tools"][0]["function"]["name"], "get_weather")
        self.assertEqual(asked[1][1]["tools"][0]["function"]["parameters"]["required"], ["city", "unit"])

    def test_the_lane_proves_itself_with_its_reasoning_asked_and_the_room_for_it(self):
        settings = "\n".join(re.findall(r"^VLANE_[A-Z_]+=.*$", TEXT, re.M))
        asked, ready = self.prove(settings)
        self.assertEqual(len(asked), 2)
        (m1, reply), (m2, tool) = asked
        self.assertEqual((reply["max_tokens"], tool["max_tokens"]), (4096, 8192))
        self.assertEqual((m1, m2), ("900", "900"))
        for body in (reply, tool):
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["model"], SERVED)
        self.assertEqual(tool["tools"][0]["function"]["name"], "get_weather")
        # ds4-dfm-rs has no /health: its /v1/models answers once the model is loaded
        self.assertEqual(set(ready), {"http://127.0.0.1:30000/v1/models"})

    def test_another_lane_s_proof_asks_what_it_asked(self):
        asked, ready = self.prove("VLANE_SERVED=m; VLANE_KWARGS='{\"enable_thinking\":false}'; VLANE_PARSERS=p; VLANE_BOOT=b; "
                                  "VLANE_WAIT_MIN=1")
        self.assertEqual([(m, b["max_tokens"]) for m, b in asked], [("300", 64), ("300", 2048)])
        self.assertFalse(any("reasoning_effort" in b for _, b in asked))
        self.assertEqual(asked[0][1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(set(ready), {"http://127.0.0.1:30000/health"})


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class ItsClients(unittest.TestCase):
    def test_opencode_gets_the_engine_s_levels_its_images_and_sends_its_reasoning_back(self):
        oc = load("oc_deepseek_v41", REPO / "clients/oc-deepseek-v41.py")
        model = oc.provider("http://127.0.0.1:30001/v1", "/k", 435000, 64000, "n", major="1")["models"][SERVED]
        # with a tool declared, DeepSeek's encoding keeps the reasoning of the turns before: opencode sends it back there
        self.assertEqual(model["interleaved"], {"field": "reasoning_content"})
        # no "reasoning": true, under which opencode 1.19.6 adds variants of its own
        self.assertNotIn("reasoning", model)
        self.assertEqual(list(model["variants"]), ["high", "max", "low", "none"])
        self.assertEqual(model["variants"]["none"], {"chat_template_kwargs": {"reasoning_effort": "none"}})
        self.assertEqual(model["limit"], {"context": 435000, "input": 435000, "output": 64000})
        self.assertTrue(model["attachment"])
        self.assertEqual(model["modalities"], {"input": ["text", "image"], "output": ["text"]})

    def test_on_opencode_2_its_limits_are_those_of_its_window(self):
        oc = load("oc_deepseek_v41_2", REPO / "clients/oc-deepseek-v41.py")
        fit = load("oc_fit_for_deepseek", REPO / "clients/oc-fit-limits.py")
        lim = oc.provider("u", "/k", 435000, 64000, "n", major="2")["models"][SERVED]["limit"]
        context = fit.v2_context(524288)
        self.assertEqual(lim, {"context": context, "input": fit.v2_input(context, 64000), "output": 64000})
        self.assertEqual(oc.provider("u", "/k", 435000, 64000, "n", major="1")["models"][SERVED]["limit"],
                         {"context": 435000, "input": 435000, "output": 64000})
        r = subprocess.run([sys.executable, "-I", str(REPO / "clients/oc-deepseek-v41.py"), "--limits", "435000", "64000"],
                           capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "OC_MAJOR": "2"})
        self.assertEqual((r.returncode, r.stdout.split()), (0, [str(context), str(lim["input"]), "64000"]))
        for bad in (["0", "64000"], ["435000", "64000", "524288"]):
            r = subprocess.run([sys.executable, "-I", str(REPO / "clients/oc-deepseek-v41.py"), "--limits", *bad],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, bad)

    def test_its_window_stays_below_the_engine_s_admission_step(self):
        # ds4-dfm-rs's index draft doubles past 524,288 tokens and its admission then asks 552 MiB more of the box's
        # memory: the window its clients are given, and every prompt opencode sends within it, stay at or below that
        oc = load("oc_deepseek_v41_w", REPO / "clients/oc-deepseek-v41.py")
        fit = load("oc_fit_for_deepseek_w", REPO / "clients/oc-fit-limits.py")
        self.assertEqual(oc.WINDOW, 524288)
        self.assertLessEqual(fit.v2_context(oc.WINDOW), 524288)

    def test_its_pair_fits_its_window_and_names_no_other(self):
        cfg = pathlib.Path(tempfile.mkdtemp(prefix="deepseek-pair-"))
        self.addCleanup(shutil.rmtree, cfg, True)

        def pair(*a):
            r = subprocess.run(["bash", str(REPO / "clients/oc-limits.sh"), "deepseek-v41", *a], capture_output=True, text=True,
                               env={"PATH": "/usr/bin:/bin", "HOME": str(cfg), "QWEN38_CONFIG_DIR": str(cfg)})
            return r.returncode, r.stdout.split()

        rc, (ctx, out, *label) = pair()
        self.assertEqual((rc, " ".join(label)), (0, "local, 524K"))
        ctx, out = int(ctx), int(out)
        # opencode 1.x: the compaction's reserve and its summary beside the answer, within the window
        self.assertLessEqual(ctx - 20000 + 43863 + out, 524288)
        self.assertLessEqual(ctx + 25000 + out, 524288)
        self.assertEqual(pair("512k")[1], pair()[1])
        # a file an older build of this lane kept is not read, and no other window is offered
        (cfg / "deepseek-v41-window").write_text("1m\n")
        self.assertEqual(pair()[1], pair("512k")[1])
        for other in ("1m", "256k"):
            self.assertEqual(pair(other)[0], 2, other)

    def test_pi_sends_its_levels_as_the_engine_reads_them(self):
        pg = load("pi_gen_for_deepseek", REPO / "clients/pi-gen.py")
        self.assertIn("deepseek-v41", pg.OURS)
        self.assertEqual(pg.EFFORT_FIELD["deepseek-v41"], ({"off": "none"}, "high"))


class TheProxyForItsEngine(UnreadBase):
    """keepalive-proxy.py v6.73 on the ds4-dfm-rs lane: its images go to it, its reasoning goes as it came, the level a
    client puts in chat_template_kwargs reaches the request's top, where its engine reads it, and a count is answered."""

    def setUp(self):
        super().setUp()
        self.serve(SERVED, "ds4.c")

    def test_its_name_is_one_of_this_box_s_lanes_and_it_reads_images(self):
        self.assertIn(SERVED, self.mod.LANE_NAMES)
        self.assertNotIn(SERVED, self.mod.TEXT_ONLY_NAMES)
        raw, _ = self.ask(tool_read(PNG))
        self.assertIn(">image", self.kinds(raw))

    def test_the_reasoning_of_a_conversation_goes_as_it_came(self):
        thinking = {"type": "thinking", "thinking": "the file is short, I read it", "signature": "s"}
        convo = tool_read({"type": "text", "text": "7351"})
        convo[1]["content"].insert(0, thinking)
        raw, _ = self.ask(convo)
        self.assertEqual(json.loads(raw)["messages"][1]["content"][0], thinking)
        turns = [{"role": "user", "content": "read x"},
                 {"role": "assistant", "content": "", "reasoning_content": "I should read x first",
                  "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"x\"}"}}]},
                 {"role": "tool", "tool_call_id": "c1", "content": "7351"}]
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
        raw, _ = self.ask(turns, path="/v1/chat/completions", tools=tools)
        self.assertEqual(json.loads(raw)["messages"], turns)

    def test_a_level_in_chat_template_kwargs_reaches_the_top(self):
        hi = [{"role": "user", "content": "hi"}]
        raw, _ = self.ask(hi, path="/v1/chat/completions", chat_template_kwargs={"reasoning_effort": "max", "x": 1})
        sent = json.loads(raw)
        self.assertEqual(sent["reasoning_effort"], "max")
        self.assertEqual(sent["chat_template_kwargs"], {"x": 1})
        self.assertTrue(any("relayed at the top of the request" in line for line in self.journal))

    def test_after_a_switch_its_first_request_is_rewritten_for_ds4_too(self):
        """The facts a switch or a restart dropped (invalidate_pool) are read before the proxy's ds4 rewrites: they were
        read after them, and the first request after a Load of this lane reached ds4-dfm-rs as it came, Claude Code's
        adaptive thinking with it, which ds4 reads as no reasoning (found in review, 2026-12-17)."""
        class Listing(type(self).engine.RequestHandlerClass):
            def do_GET(self):
                out = json.dumps({"object": "list", "data": [{"id": SERVED, "object": "model", "owned_by": "ds4.c",
                                                              "context_length": 524288}]}).encode()
                self.send_response(200 if self.path == "/v1/models" else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        self.addCleanup(setattr, self.engine, "RequestHandlerClass", self.engine.RequestHandlerClass)
        self.engine.RequestHandlerClass = Listing
        # the proxy signs its own reads of the engine with the box's key file (_api_key): the test's own, as the CI runs
        # every step in a HOME of its own, without one (the read failed there, and the request went as it came)
        home = pathlib.Path(tempfile.mkdtemp(prefix="ds4-proxy-home-"))
        self.addCleanup(shutil.rmtree, home, True)
        (home / ".config" / "qwen38").mkdir(parents=True)
        (home / ".config" / "qwen38" / "api-key").write_text(KEY + "\n")
        own = unittest.mock.patch.dict(os.environ, {"HOME": str(home)})
        own.start()
        self.addCleanup(own.stop)
        self.mod.invalidate_pool()
        raw, _ = self.ask([{"role": "user", "content": "hi"}], thinking={"type": "adaptive", "display": "omitted"},
                          output_config={"effort": "high"})
        sent = json.loads(raw)
        self.assertEqual(("thinking" in sent, sent.get("output_config")), (False, {"effort": "high"}))
        self.assertEqual(self.mod._SERVED["engine"], "ds4.c")

    def test_ds4_effort_by_each_shape_it_takes(self):
        def moved(body, path="/v1/chat/completions"):
            raw = json.dumps({"model": SERVED, "messages": [], **body}).encode()
            out, level = self.mod.ds4_effort(raw, path)
            return (json.loads(out) if out is not raw else None), level

        sent, level = moved({"chat_template_kwargs": {"reasoning_effort": "low"}})
        self.assertEqual((sent["reasoning_effort"], sent["chat_template_kwargs"], level), ("low", {}, "low"))
        # the top's own level stays, which ds4 reads first, and the copy goes
        sent, level = moved({"reasoning_effort": 40, "chat_template_kwargs": {"reasoning_effort": "max"}})
        self.assertEqual((sent["reasoning_effort"], sent["chat_template_kwargs"]), (40, {}))
        # the switch with no level: off as none, on as the switch ds4 reads at the top
        sent, level = moved({"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual((sent["reasoning_effort"], level), ("none", "none"))
        sent, level = moved({"chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual((sent["enable_thinking"], "reasoning_effort" in sent), (True, False))
        # DeepSeek's own switch there, as its template reads it on vLLM and SGLang: false was taken for no switch, and
        # the reasoning turned on (found in review, 2026-12-17); enable_thinking, Qwen's, decides when both are there
        sent, level = moved({"chat_template_kwargs": {"thinking": False}})
        self.assertEqual((sent["reasoning_effort"], level), ("none", "none"))
        sent, level = moved({"chat_template_kwargs": {"thinking": True}})
        self.assertEqual((sent["enable_thinking"], "reasoning_effort" in sent), (True, False))
        sent, level = moved({"chat_template_kwargs": {"enable_thinking": True, "thinking": False}})
        self.assertEqual((sent["enable_thinking"], "reasoning_effort" in sent), (True, False))
        # nothing to move, or the top says it already: the body as it came
        for body in ({}, {"chat_template_kwargs": {"x": 1}}, {"reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False}},
                     {"thinking": {"type": "enabled"}, "chat_template_kwargs": {"enable_thinking": True}}):
            self.assertEqual(moved(body), (None, None), body)
        # another route, another engine: the body as it came
        self.assertEqual(moved({"chat_template_kwargs": {"reasoning_effort": "low"}}, "/v1/messages"), (None, None))
        self.serve(SERVED, "llamacpp")
        self.assertEqual(moved({"chat_template_kwargs": {"reasoning_effort": "low"}}), (None, None))

    def test_ds4_reasoning_by_each_shape_it_takes(self):
        def asked(body, path="/v1/chat/completions"):
            raw = json.dumps({"model": SERVED, "messages": [], **body}).encode()
            out, done = self.mod.ds4_reasoning(raw, path)
            return (json.loads(out) if out is not raw else None), done

        # the chat route, no level and no switch (opencode without a variant, Hermes, pi, the SDKs): on, at high
        sent, done = asked({})
        self.assertEqual(sent["reasoning_effort"], "high")
        self.assertTrue(done)
        # a level or a switch of the client's own: the body as it came
        for body in ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}, {"reasoning_effort": 40},
                     {"enable_thinking": False}, {"think": False}, {"thinking": {"type": "disabled"}},
                     {"thinking": {"type": "enabled"}}, {"thinking": None}):
            self.assertEqual(asked(body), (None, None), body)
        # adaptive, which ds4 reads as no switch: the level the request names decides, or high
        sent, _ = asked({"thinking": {"type": "adaptive"}, "reasoning_effort": "low"})
        self.assertEqual(("thinking" in sent, sent["reasoning_effort"]), (False, "low"))
        sent, _ = asked({"thinking": {"type": "adaptive"}})
        self.assertEqual(("thinking" in sent, sent["reasoning_effort"]), (False, "high"))
        m = "/v1/messages"
        # Claude Code with its thinking on (2.1.345): adaptive, then an effort, which the thinking field kept from turning
        # the reasoning on. The field goes: the effort decides
        sent, done = asked({"thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "xhigh"}}, m)
        self.assertEqual(("thinking" in sent, sent["output_config"]), (False, {"effort": "xhigh"}))
        self.assertTrue(done)
        sent, _ = asked({"thinking": {"type": "adaptive"}, "reasoning_effort": "none"}, m)
        self.assertEqual(("thinking" in sent, sent["reasoning_effort"]), (False, "none"))
        # adaptive and no effort: on, at the engine's high level
        sent, _ = asked({"thinking": {"type": "adaptive"}}, m)
        self.assertEqual(sent["thinking"], {"type": "enabled"})
        # Claude Code with its thinking off (MAX_THINKING_TOKENS=0): no thinking field and an effort still, which ds4
        # took as a request to think: off, as the Messages API means it
        sent, done = asked({"output_config": {"effort": "xhigh"}}, m)
        self.assertEqual((sent["thinking"], sent["output_config"]), ({"type": "disabled"}, {"effort": "xhigh"}))
        # a switch of the client's own, or nothing asked of the reasoning: the body as it came
        for body in ({}, {"thinking": {"type": "enabled", "budget_tokens": 2048}, "output_config": {"effort": "low"}},
                     {"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}},
                     {"output_config": {"format": {"type": "json_schema", "schema": {}}}}, {"output_config": {"effort": None}}):
            self.assertEqual(asked(body, m), (None, None), body)
        # the count, a body that is no request, another engine: as it came
        self.assertEqual(asked({"thinking": {"type": "adaptive"}}, "/v1/messages/count_tokens"), (None, None))
        self.assertEqual(self.mod.ds4_reasoning(b"[1]", m), (b"[1]", None))
        self.serve(SERVED, "llamacpp")
        self.assertEqual(asked({}), (None, None))
        self.assertEqual(asked({"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}}, m), (None, None))

    def test_a_session_that_asks_to_think_reasons_and_one_that_does_not_does_not(self):
        hi = [{"role": "user", "content": "hi"}]
        for _ in range(2):
            raw, _ = self.ask(hi, thinking={"type": "adaptive", "display": "omitted"}, output_config={"effort": "xhigh"})
            sent = json.loads(raw)
            self.assertEqual(("thinking" in sent, sent["output_config"]), (False, {"effort": "xhigh"}))
        raw, _ = self.ask(hi, output_config={"effort": "xhigh"})
        self.assertEqual(json.loads(raw)["thinking"], {"type": "disabled"})
        raw, _ = self.ask(hi, path="/v1/chat/completions")
        self.assertEqual(json.loads(raw)["reasoning_effort"], "high")
        # said once per kind in the journal, not once per request
        self.assertEqual(sum("adaptive" in line for line in self.journal), 1, self.journal)
        self.assertEqual(sum("names no level" in line for line in self.journal), 1, self.journal)

    def post(self, path, body):
        s = socket.create_connection(("127.0.0.1", self.proxy.server_address[1]), timeout=8)
        data = b""
        try:
            s.sendall(f"POST {path} HTTP/1.1\r\nHost: p\r\nContent-Type: application/json\r\nAuthorization: Bearer {KEY}\r\n"
                      f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            s.close()
        head, _, rest = data.partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(rest[rest.index(b"{"):rest.rindex(b"}") + 1])

    def test_a_count_is_answered_here_since_its_engine_has_no_count_route(self):
        body = json.dumps({"model": SERVED, "messages": [{"role": "user", "content": "x" * 3000}]}).encode()
        code, answer = self.post("/v1/messages/count_tokens", body)
        self.assertEqual(code, 200)
        self.assertEqual(answer, {"input_tokens": self.mod.ds4_count_tokens(body)})
        self.assertGreaterEqual(answer["input_tokens"], 1000)
        self.assertTrue(any("count estimated here" in line for line in self.journal))
        code, answer = self.post("/v1/messages/count_tokens", b'{"model": "m"}')
        self.assertEqual((code, answer["error"]["type"]), (400, "invalid_request_error"))


class HeldThroughItsBoot(unittest.TestCase):
    """A request held while the lane boots (its unit in PROXY_HOLD_UNITS, a boot of about 3 min) is rewritten for
    ds4-dfm-rs once its engine answers: the rewrites ran once, before the hold, with no engine known, and the request
    reached ds4 as it came, Claude Code's adaptive thinking with it (no reasoning), and a count went to it, which has no
    count route (its 404; found in review, 2026-12-17). The real proxy, an engine that comes up during the hold."""

    def test_its_rewrites_and_its_count_are_done_for_the_engine_that_came(self):
        import http.client
        import http.server
        import threading
        import test_proxy_hold as hold
        import localports
        seen = []

        class Ds4(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                out = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):               # ds4-server: /v1/models, and no /health (its 404 says it is there)
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [{"id": SERVED, "object": "model",
                                                                        "owned_by": "ds4.c", "context_length": 524288}]})
                self._json(404, {"error": "not found"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.path, json.loads(body or b"{}")))
                if self.path != "/v1/messages":
                    return self._json(404, {"error": "not found"})
                self._json(200, {"id": "m1", "type": "message", "role": "assistant", "model": SERVED, "stop_reason":
                                 "end_turn", "content": [{"type": "text", "text": "155"}],
                                 "usage": {"input_tokens": 30, "output_tokens": 3}})

        box = hold.Box(self, units="qwen38-deepseek-v41.service", inproc=True)

        def send(path, body):
            conn = http.client.HTTPConnection("127.0.0.1", box.port, timeout=60)
            conn.request("POST", path, body=json.dumps(body).encode(),
                         headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"})
            return hold.Reply(conn)

        ask = [{"role": "user", "content": "How long is a trip from 14:35 to 17:10, in minutes?"}]
        gen = send("/v1/messages", {"model": SERVED, "max_tokens": 64, "messages": ask, "output_config": {"effort": "high"},
                                    "thinking": {"type": "adaptive", "display": "omitted"}})
        count = send("/v1/messages/count_tokens", {"model": SERVED, "messages": ask})
        time.sleep(1.5)
        self.assertEqual((gen.status, count.status), (None, None), "both are held while the lane boots")
        box.srv = localports.serve(box.engine_port, http.server.ThreadingHTTPServer, Ds4)
        threading.Thread(target=box.srv.serve_forever, daemon=True).start()
        box.state("active")
        self.assertTrue(gen.done.wait(20) and count.done.wait(20), box.journal())
        self.assertEqual((gen.status, count.status), (200, 200), box.journal())
        self.assertEqual([p for p, _ in seen], ["/v1/messages"], "the count is answered by the proxy, never sent on")
        sent = seen[0][1]
        self.assertEqual(("thinking" in sent, sent.get("output_config")), (False, {"effort": "high"}))
        self.assertEqual(json.loads(count.raw)["input_tokens"],
                         box.mod.ds4_count_tokens(json.dumps({"model": SERVED, "messages": ask}).encode()))


def png(w, h, size=64, depth=8):
    """The first bytes of a PNG of w x h pixels (its IHDR: depth bits a channel, RGBA), padded to size bytes."""
    head = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)
    return head + b"\0" * max(0, size - len(head))


def jpeg(w, h, size=64):
    """The first bytes of a JPEG of w x h pixels (its APP0, then its SOF0), padded to size bytes."""
    head = (b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0\1\1\0\0\1\0\1\0\0"
            + b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + b"\1\x22\0\2\x11\1\3\x11\1")
    return head + b"\0" * max(0, size - len(head))


WEBP = b"RIFF\x24\0\0\0WEBPVP8X" + b"\0" * 32


def image(raw, declared, dialect="anthropic"):
    data = base64.b64encode(raw).decode()
    if dialect == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": declared, "data": data}}
    return {"type": "image_url", "image_url": {"url": f"data:{declared};base64,{data}"}}


def tool_turns(*blocks, prompt="what does it show?"):
    """A conversation where a tool gave back each block in turn, then the person asks."""
    msgs = [{"role": "user", "content": "read the files"}]
    for n, b in enumerate(blocks):
        msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}", "name": "Read", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": [b]}]}]
    return msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": prompt}]


def images_in(body):
    """Every image block of a body, a tool_result's own included, in order."""
    out = []
    for m in json.loads(body)["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else ():
            for x in [b] + (b["content"] if isinstance(b.get("content"), list) else []):
                if x.get("type") in ("image", "image_url"):
                    out.append(x)
    return out


def said_in(body):
    """Every text said in an image's place in a body, in order."""
    out = []
    for m in json.loads(body)["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else ():
            for x in [b] + (b["content"] if isinstance(b.get("content"), list) else []):
                if x.get("type") == "text" and x["text"].startswith("[An image ("):
                    out.append(x["text"])
    return out


# The refusals ds4-dfm-rs gave on the reference box (2026-12-17), as it wrote them, each form its own: Anthropic and
# OpenAI, streamed (an event once its stream began) or not (a 500), and its 400 for images it cannot read.
REFUSED = "ds4 bridge error 1: prefill needs {peak} MB peak (admission 2x), only {avail} MB available"
FORMS = {
    "anthropic stream": 'event: error\ndata: {{"type": "error", "error": {{"type": "api_error", "message": "{m}"}}}}\n\n',
    "anthropic whole": '{{"type":"error","error":{{"type":"api_error","message":"{m}"}}}}',
    "openai stream": 'data: {{"error": {{"message": "{m}", "type": "server_error"}}}}\n\n',
    "openai whole": '{{"error":{{"message":"{m}","type":"server_error"}}}}'}
UNREAD = ('{"type":"error","error":{"type":"invalid_request_error","message":"invalid V4.1 images or expanded image '
          'request exceeds context/memory budget"}}')


class ItsImages(UnreadBase):
    """keepalive-proxy.py v6.73 on the ds4-dfm-rs lane: each image its engine would refuse, which would end the
    conversation (a request refused once is refused at every turn after), said to the model in words in its place."""

    def setUp(self):
        super().setUp()
        self.serve(SERVED, "ds4.c")
        self.mod._DS4_LEFT_OUT.clear()
        self.mod._ds4_image_logged = self.mod._LoggedOnce()
        self.addCleanup(setattr, self.engine, "RequestHandlerClass", self.engine.RequestHandlerClass)

        class Metered(self.engine.RequestHandlerClass):
            """ds4-dfm-rs's /metrics (metrics.rs): the requests it holds among its other lines; None: no such page."""
            inflight = 0

            def do_GET(self):
                out = (f"# TYPE ds4_requests_inflight gauge\nds4_requests_inflight {self.inflight}\n"
                       "# TYPE ds4_inflight_body_bytes gauge\nds4_inflight_body_bytes 0\n"
                       '# TYPE ds4_requests_total counter\nds4_requests_total{outcome="canceled"} 0\n').encode()
                missing = self.path != "/metrics" or self.inflight is None
                self.send_response(404 if missing else 200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", "0" if missing else str(len(out)))
                self.end_headers()
                if not missing:
                    self.wfile.write(out)
        self.engine.RequestHandlerClass = Metered

    def images(self, messages, path="/v1/messages", mem_mib=10 ** 6, window=524288):
        """(the body ds4_images forwards, what it did, what goes) for these messages, at this memory available."""
        self.mod._POOL.update(window=window)
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": messages}).encode()
        return self.mod.ds4_images(body, path, mem_mib)

    def test_the_engine_s_own_account_of_an_image_and_of_its_peak(self):
        # its plan: the tokens of an image in the prompt, as the engine sized the campaign's images
        for (w, h), span in {(1600, 1000): 962, (3840, 2160): 968, (1400, 900): 772, (900, 600): 347}.items():
            self.assertEqual(self.mod.ds4_plan(w, h)[2], span, (w, h))
        for w, h in ((64, 64), (8000, 6000), (16384, 1), (1, 16384)):
            self.assertLessEqual(self.mod.ds4_plan(w, h)[2], 1024, (w, h))
        self.assertEqual(self.mod.ds4_plan(0, 5), None)
        self.assertEqual(self.mod.ds4_plan(672, 672), (48 * 48, 16 * 16, 16 * 17 + 2))   # its own test's
        # what the engine said it needed, in its refusals: a prompt of 64,000 tokens at the pack's window and the
        # lane's, the same with the campaign's image (its 962 tokens over 2^16), at 200,000 tokens and at 400,000
        code = self.mod.ds4_plan(1600, 1000)
        for tokens, window, plans, peak in ((64000, 1 << 20, [], 2692), (64000, 1 << 19, [], 2240),
                                            (65000, 1 << 20, [code], 3790), (65000, 1 << 19, [code], 3338),
                                            (200000, 1 << 20, [code], 3859), (200000, 1 << 19, [code], 3407),
                                            (400000, 1 << 19, [code], 3545)):
            self.assertEqual(self.mod.ds4_asks_mib(tokens, plans, window), 2 * peak, (tokens, window, plans))
        # an image whose size is not known is counted at the most one can take
        most = self.mod.DS4_PLAN_MOST
        for w in range(14, 20000, 97):
            for h in (14, 300, 1000, 5000, 16384):
                plan = self.mod.ds4_plan(w, h)
                if plan:
                    self.assertTrue(all(a <= b for a, b in zip(plan, most)), (w, h, plan))
                    self.assertLessEqual(self.mod.ds4_images_bytes([plan]), self.mod.ds4_images_bytes([most]))

    def test_an_image_in_a_format_it_does_not_read_is_said_unless_the_person_sends_it_now(self):
        webp = image(WEBP, "image/webp")
        body, done, _ = self.images(tool_turns(webp))
        self.assertEqual(done, {"format": 1})
        self.assertEqual(images_in(body), [])
        self.assertEqual(said_in(body), [self.mod.DS4_IMAGE_SAID["format"].format(type="image/webp")])
        # the person's own, sent now: the engine's 400 tells them; once they ask again, it is said
        now = [{"role": "user", "content": [{"type": "text", "text": "and this?"}, webp]}]
        body, done, _ = self.images(now)
        self.assertEqual(done, {})
        later = now + [{"role": "assistant", "content": "?"}, {"role": "user", "content": "this then"}]
        body, done, _ = self.images(later)
        self.assertEqual(done, {"format": 1})
        # in OpenAI's dialect too
        body, done, _ = self.images(tool_turns(image(WEBP, "image/webp", "openai")), path="/v1/chat/completions")
        self.assertEqual((done, images_in(body)), ({"format": 1}, []))

    def test_an_image_goes_with_the_type_its_bytes_say(self):
        for dialect, path in (("anthropic", "/v1/messages"), ("openai", "/v1/chat/completions")):
            body, done, going = self.images(tool_turns(image(png(800, 600), "image/jpeg", dialect)), path=path)
            self.assertEqual(done, {"type": 1}, dialect)
            [img] = images_in(body)
            declared = img["source"]["media_type"] if dialect == "anthropic" else img["image_url"]["url"][:22]
            self.assertEqual(declared, "image/png" if dialect == "anthropic" else "data:image/png;base64,")
            self.assertEqual(len(going[1]), 1)
        # one declared as it is goes as it came
        raw = json.dumps({"model": SERVED, "messages": tool_turns(image(jpeg(800, 600), "image/jpeg"))}).encode()
        self.assertIs(self.mod.ds4_images(raw, "/v1/messages", 10 ** 6)[0], raw)

    def test_an_image_past_what_its_engine_reads_is_said(self):
        cases = {"10 MiB and a byte": (png(800, 600, size=(10 << 20) + 1), "size"),
                 "16,385 pixels a side": (png(16385, 10), "size"),
                 "6,000 x 6,000 at 8 bits": (png(6000, 6000), "size"),
                 "5,000 x 5,000 at 16 bits": (png(5000, 5000, depth=16), "size"),
                 "5,000 x 5,000 at 8 bits": (png(5000, 5000), None),
                 "a JPEG of 5,000 x 5,000": (jpeg(5000, 5000), None),
                 "10 MiB": (png(800, 600, size=10 << 20), None)}
        for name, (raw, why) in cases.items():
            body, done, _ = self.images(tool_turns(image(raw, "image/png" if raw[1:4] == b"PNG" else "image/jpeg")))
            self.assertEqual(done, {why: 1} if why else {}, name)
            if why:
                self.assertIn("To show it, make it smaller.", said_in(body)[0], name)

    def test_past_20_mib_in_a_request_the_oldest_are_said(self):
        old, mid, new = (image(png(800, 600, size=8 << 20) + bytes([n]), "image/png") for n in range(3))
        body, done, going = self.images(tool_turns(old, mid, new))
        self.assertEqual(done, {"size": 1})
        self.assertEqual(images_in(body), [mid, new])

    def test_the_images_its_admission_would_refuse_are_said_from_the_oldest_and_stay_said(self):
        shots = [image(png(1600, 1000) + bytes([n]), "image/png") for n in range(3)]
        convo = tool_turns(*shots)
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": convo}).encode()
        tokens = self.mod.ds4_images(body, "/v1/messages", 10 ** 6)[2][0]
        code = self.mod.ds4_plan(1600, 1000)
        room = self.mod.ds4_asks_mib(tokens, [code], 524288)       # the text and one image
        body, done, going = self.images(convo, mem_mib=room)
        self.assertEqual(done, {"memory": 2})
        self.assertEqual(images_in(body), [shots[2]])
        self.assertEqual(said_in(body), [self.mod.DS4_IMAGE_SAID["memory"].format(type="image/png")] * 2)
        # the conversation grown, with memory for all three now: the two stay said, its prompt the same at every turn
        grown = convo + [{"role": "assistant", "content": "a red circle"}, {"role": "user", "content": "and then?"}]
        body, done, _ = self.images(grown)
        self.assertEqual((done, images_in(body)), ({"memory": 2}, [shots[2]]))
        # a new conversation, shorter, asks again
        body, done, _ = self.images(tool_turns(shots[0]))
        self.assertEqual((done, images_in(body)), ({}, [shots[0]]))
        # at the pack's window of 1,048,576, which asks 904 MiB more, not one fits there
        body, done, _ = self.images(tool_turns(*[image(png(1600, 1000) + bytes([n]), "image/png") for n in (7, 8)]),
                                    mem_mib=room, window=1 << 20)
        self.assertEqual(done, {"memory": 2})

    def test_a_prompt_its_admission_refuses_for_its_text_keeps_its_images(self):
        convo = tool_turns(image(png(1600, 1000), "image/png"))
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": convo}).encode()
        tokens = self.mod.ds4_images(body, "/v1/messages", 10 ** 6)[2][0]
        body, done, going = self.images(convo, mem_mib=self.mod.ds4_asks_mib(tokens, [], 524288) - 1)
        self.assertEqual((done, len(images_in(body))), ({}, 1))
        self.assertEqual(len(going[1]), 1)

    def test_with_no_pool_read_yet_the_window_is_the_one_its_engine_says(self):
        """The first request after a start or a restart of the lane reads no pool before it is relayed: the model's
        1,048,576 asked 904 MiB more than the engine does at its 524,288, and an image that fits was left out of its
        whole conversation (found in review, 2026-12-17)."""
        shot = image(png(1600, 1000), "image/png")
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": tool_turns(shot)}).encode()
        tokens = self.mod.ds4_images(body, "/v1/messages", 10 ** 6)[2][0]
        plan = self.mod.ds4_plan(1600, 1000)
        room = self.mod.ds4_asks_mib(tokens, [plan], 524288)
        self.assertLess(room, self.mod.ds4_asks_mib(tokens, [plan], 1 << 20))
        self.mod._POOL.update(window=None)
        self.mod._SERVED.update(window=524288)
        out, done, going = self.mod.ds4_images(body, "/v1/messages", room)
        self.assertEqual((done, images_in(out)), ({}, [shot]))
        self.assertIsNone(self.mod._DS4_LEFT_OUT.holds(going[1][0][0], tokens))

    def test_with_another_request_on_its_engine_no_image_is_left_out_for_memory(self):
        """The engine reads MemAvailable as it starts each request, one at a time: read while another request's prefill
        held its peak, the memory was short of what the engine would read, and a subagent's image was left out of its
        whole conversation (found in review, 2026-12-17). With another request on the engine, the image is relayed as the
        client wrote it."""
        shot = image(png(1600, 1000), "image/png")
        convo = tool_turns(shot)
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": convo}).encode()
        tokens = self.mod.ds4_images(body, "/v1/messages", 10 ** 6)[2][0]
        plan = self.mod.ds4_plan(1600, 1000)
        # memory for the text, not for the image beside it (each about 2.2 GiB apart from the other)
        short = (self.mod.ds4_asks_mib(tokens, [], 524288) + self.mod.ds4_asks_mib(tokens, [plan], 524288)) // 2
        key = self.mod._ds4_image(shot)[4]
        # through the proxy, the memory read short of the image: with a request of this box's on the engine, it is relayed
        self.addCleanup(setattr, self.mod, "mem_available_gib", self.mod.mem_available_gib)
        self.mod.mem_available_gib = lambda *a, **k: short / 1024
        busy = object()
        self.addCleanup(self.mod._GENERATIONS.discard, busy)
        self.mod._GENERATIONS.add(busy)
        self.mod._POOL.update(window=524288)
        raw, _ = self.ask(convo)
        self.assertEqual(images_in(raw), [shot])
        self.assertIsNone(self.mod._DS4_LEFT_OUT.holds(key, 10 ** 6))
        # alone on the engine, the same memory leaves it out, in the conversation's later turns too
        self.mod._GENERATIONS.discard(busy)
        raw, _ = self.ask(convo)
        self.assertEqual(images_in(raw), [])
        self.assertEqual(self.mod._DS4_LEFT_OUT.holds(key, 10 ** 6), "memory")
        # who is on the engine or on its way there: the generations the proxy relays, the requests a pair's sharing kept
        # here, the handler's own aside
        me, other = object(), object()
        self.assertTrue(self.mod.ds4_alone(me))
        for live in (self.mod._GENERATIONS, self.mod._PAIR_HERE):
            live.add(me)
            self.assertTrue(self.mod.ds4_alone(me))
            live.add(other)
            self.assertFalse(self.mod.ds4_alone(me))
            live.difference_update({me, other})

    def test_with_a_request_its_engine_still_holds_no_image_is_left_out_for_memory(self):
        """A request whose client left is no longer the proxy's, and its engine holds it until its next prefill chunk,
        2,048 tokens on, sees the client gone: read then, the memory left an image out of its whole conversation (found
        in review, 2026-12-17). The engine says what it holds on its /metrics: with a request there, or no answer, the
        image is relayed as the client wrote it."""
        shot = image(png(1600, 1000), "image/png")
        convo = tool_turns(shot)
        body = json.dumps({"model": SERVED, "max_tokens": 5, "messages": convo}).encode()
        tokens = self.mod.ds4_images(body, "/v1/messages", 10 ** 6)[2][0]
        plan = self.mod.ds4_plan(1600, 1000)
        short = (self.mod.ds4_asks_mib(tokens, [], 524288) + self.mod.ds4_asks_mib(tokens, [plan], 524288)) // 2
        key = self.mod._ds4_image(shot)[4]
        self.addCleanup(setattr, self.mod, "mem_available_gib", self.mod.mem_available_gib)
        self.mod.mem_available_gib = lambda *a, **k: short / 1024
        self.mod._POOL.update(window=524288)
        metered = self.engine.RequestHandlerClass
        for inflight in (1, None):
            metered.inflight = inflight
            raw, _ = self.ask(convo)
            self.assertEqual(images_in(raw), [shot], inflight)
            self.assertIsNone(self.mod._DS4_LEFT_OUT.holds(key, 10 ** 6), inflight)
        # the engine free by its own account, the same memory leaves it out
        metered.inflight = 0
        raw, _ = self.ask(convo)
        self.assertEqual(images_in(raw), [])
        self.assertEqual(self.mod._DS4_LEFT_OUT.holds(key, 10 ** 6), "memory")
        # what it reads: that line alone, and nothing it cannot read for a 0
        idle = self.mod.ds4_engine_idle
        self.assertTrue(idle())
        metered.inflight = 2
        self.assertFalse(idle())
        metered.inflight = "0 extra"
        self.assertFalse(idle())

    def test_its_refusals_are_read_in_each_of_their_forms(self):
        code = self.mod.ds4_plan(1600, 1000)
        going = (65000, ((b"k" * 16, code),))
        for form, shape in FORMS.items():
            self.mod._DS4_LEFT_OUT.clear()
            chunk = shape.format(m=REFUSED.format(peak=3338, avail=6637)).encode()
            self.assertEqual(self.mod.ds4_refused(chunk, going), "memory", form)
            self.assertEqual(self.mod._DS4_LEFT_OUT.holds(b"k" * 16, 65000), "memory", form)
            self.assertEqual(self.mod._DS4_LEFT_OUT.holds(b"k" * 16, 64999), None, form)
            # its text alone past the memory: the image would have changed nothing
            self.mod._DS4_LEFT_OUT.clear()
            chunk = shape.format(m=REFUSED.format(peak=3338, avail=4000)).encode()
            self.assertEqual(self.mod.ds4_refused(chunk, going), None, form)
            self.assertEqual(self.mod._DS4_LEFT_OUT.holds(b"k" * 16, 65000), None, form)
        self.assertEqual(self.mod.ds4_refused(UNREAD.encode(), going), "unread")
        self.assertEqual(self.mod._DS4_LEFT_OUT.holds(b"k" * 16, 70000), "unread")
        for chunk in (b'data: {"choices": [{"delta": {"content": "admission"}}]}\n\n', b""):
            self.assertEqual(self.mod.ds4_refused(chunk, going), None)
        # the model quoting a refusal, in its words or a tool call's arguments, streamed or whole: no refusal, its images
        # read (found in review, 2026-12-17: the substring was enough, and the images went for the whole conversation)
        unread = json.loads(UNREAD)["error"]["message"]
        refused = REFUSED.format(peak=3338, avail=6637)
        self.mod._DS4_LEFT_OUT.clear()
        for chunk in ("data: " + json.dumps({"choices": [{"delta": {"content": f"ds4 said: {unread}"}}]}) + "\n\n",
                      "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                          "arguments": json.dumps({"error": {"message": refused}})}}]}}]}) + "\n\n",
                      "event: content_block_delta\ndata: " + json.dumps({"type": "content_block_delta", "index": 0,
                          "delta": {"type": "text_delta", "text": refused}}) + "\n\n",
                      json.dumps({"type": "message", "content": [{"type": "text", "text": unread}]}),
                      json.dumps({"choices": [{"message": {"content": f'{{"error": {{"message": "{refused}"}}}}'}}]})):
            self.assertEqual(self.mod.ds4_refused(chunk.encode(), going), None, chunk[:60])
        self.assertEqual(self.mod._DS4_LEFT_OUT.holds(b"k" * 16, 70000), None)
        self.assertEqual(self.mod.ds4_refused(FORMS["openai whole"].format(m=REFUSED.format(peak=1, avail=1)).encode(),
                                              None), None)

    def test_a_refusal_for_memory_leaves_out_the_oldest_images_the_rest_need(self):
        """The engine refused a request whose images did not fit beside its prompt in the memory it read: every image of
        it went from the conversation, the one the person had just sent too, which leaving out the older one made room
        for (found in review, 2026-12-17). From the oldest, as many as the rest need, by the engine's own account of its
        peak (rounded down to its MB) and of the memory it read."""
        old, new = self.mod.ds4_plan(1600, 1000), self.mod.ds4_plan(1400, 900)
        tokens = 65000
        text = self.mod.ds4_text_peak(tokens + old[2] + new[2], 1 << 19)
        peak = lambda plans: (text + self.mod.ds4_images_bytes(plans)) >> 20  # noqa: E731
        going = (tokens, ((b"o" * 16, old), (b"n" * 16, new)))
        for avail, out in ((2 * peak([new]) + 2, [b"o" * 16]),                # the newest fits alone: the oldest goes
                           (2 * peak([new]) - 1, [b"o" * 16, b"n" * 16]),     # it does not: both go
                           (2 * peak([]) - 1, []),                            # nor does the text: the refusal stands
                           # numbers that would admit them all (an engine that rounds otherwise): a refusal is one, the
                           # oldest goes, and the next turn is not the same request
                           (2 * peak([old, new]), [b"o" * 16])):
            for form, shape in FORMS.items():
                self.mod._DS4_LEFT_OUT.clear()
                chunk = shape.format(m=REFUSED.format(peak=peak([old, new]), avail=avail)).encode()
                self.assertEqual(self.mod.ds4_refused(chunk, going), "memory" if out else None, (avail, form))
                self.assertEqual([k for k in (b"o" * 16, b"n" * 16) if self.mod._DS4_LEFT_OUT.holds(k, tokens)], out,
                                 (avail, form))
        # what it cannot read: every image of the request, which one it was not being said
        self.mod._DS4_LEFT_OUT.clear()
        self.assertEqual(self.mod.ds4_refused(UNREAD.encode(), going), "unread")
        self.assertEqual([self.mod._DS4_LEFT_OUT.holds(k, tokens) for k in (b"o" * 16, b"n" * 16)], ["unread"] * 2)

    def test_its_image_token_written_as_text_is_escaped(self):
        token = "<｜deepseek_image｜>"
        for raw in (json.dumps({"messages": [{"role": "user", "content": f"grep {token} src"}]}).encode(),
                    json.dumps({"messages": [{"role": "user", "content": f"grep {token} src"}]},
                               ensure_ascii=False).encode(),
                    b'{"messages": [{"role": "user", "content": "grep \\u003c\\uFF5Cdeepseek_image\\uff5c\\u003E src"}]}'):
            body, n = self.mod.ds4_image_token(raw, "/v1/chat/completions")
            self.assertEqual(n, 1)
            self.assertEqual(json.loads(body)["messages"][0]["content"], "grep <​｜deepseek_image｜> src")
            self.assertEqual(self.mod.ds4_image_token(raw, "/v1/embeddings"), (raw, 0))
        self.serve("qwen3.8-27b")
        self.assertEqual(self.mod.ds4_image_token(raw, "/v1/chat/completions"), (raw, 0))

    def test_an_image_is_counted_as_its_engine_sizes_it(self):
        self.assertEqual(self.mod._media_tokens(image(png(1600, 1000), "image/png")), 962)
        self.assertEqual(self.mod._media_tokens(image(b"\x89PNG\r\n\x1a\n", "image/png")), 1024)
        self.serve("qwen3.8-27b")
        self.assertEqual(self.mod._media_tokens(image(png(1600, 1000), "image/png")), self.mod._image_tokens(1600, 1000))

    def test_on_another_engine_its_images_go_as_they_came(self):
        self.serve("qwen3.8-27b")
        raw = json.dumps({"model": "m", "messages": tool_turns(image(WEBP, "image/png"))}).encode()
        self.assertEqual(self.mod.ds4_images(raw, "/v1/messages", 1), (raw, {}, None))

    def test_through_the_proxy_a_refusal_keeps_its_image_out_of_the_next_turns_said_once(self):
        class Refusing(type(self).engine.RequestHandlerClass):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.seen.append((self.path, raw))
                out = (FORMS["anthropic stream"].format(m=REFUSED.format(peak=3338, avail=6600)).encode() if images_in(raw)
                       else b'event: message_stop\ndata: {"type": "message_stop"}\n\n')
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        self.engine.RequestHandlerClass = Refusing
        shot = image(png(1600, 1000), "image/png")
        convo = tool_turns(shot)
        raw, _ = self.ask(convo, stream=True)
        self.assertEqual(images_in(raw), [shot])
        self.assertTrue(any("refused a request for its images (the memory they ask" in line for line in self.journal))
        # the client's retry, then the conversation's next turn: the image said in its place
        for messages in (convo, convo + [{"role": "assistant", "content": "?"}, {"role": "user", "content": "go on"}]):
            raw, _ = self.ask(messages, stream=True)
            self.assertEqual(images_in(raw), [])
            self.assertEqual(said_in(raw), [self.mod.DS4_IMAGE_SAID["memory"].format(type="image/png")])
        self.assertEqual(sum("images on ds4-dfm-rs: one its admission would refuse" in line for line in self.journal), 1)

    def test_through_the_proxy_a_refusal_by_its_status_keeps_its_image_out_too(self):
        """A request that is not streamed is refused with a status, a 500 for the memory and a 400 for images it cannot
        read: read as a stream's event is (found in review, 2026-12-17: relayed and never read, its image stayed in
        every later turn, each refused again)."""
        def refusing(status, refusal):
            class Refusing(type(self).engine.RequestHandlerClass):
                def do_POST(self):
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    self.seen.append((self.path, raw))
                    out = refusal.encode() if images_in(raw) else b'{"type": "message", "content": []}'
                    self.send_response(status if images_in(raw) else 200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
            return Refusing
        for status, refusal, why in ((500, FORMS["anthropic whole"].format(m=REFUSED.format(peak=3338, avail=6600)), "memory"),
                                     (500, FORMS["openai whole"].format(m=REFUSED.format(peak=3338, avail=6600)), "memory"),
                                     (400, UNREAD, "unread")):
            with self.subTest(status=status, refusal=refusal[:40]):
                self.mod._DS4_LEFT_OUT.clear()
                self.engine.RequestHandlerClass = refusing(status, refusal)
                shot = image(png(1600, 1000), "image/png")
                convo = tool_turns(shot)
                raw, _ = self.ask(convo)
                self.assertEqual(images_in(raw), [shot])
                raw, _ = self.ask(convo)
                self.assertEqual(images_in(raw), [])
                self.assertEqual(said_in(raw), [self.mod.DS4_IMAGE_SAID[why].format(type="image/png")])

    def test_through_the_proxy_a_webp_a_tool_gave_back_reaches_the_engine_in_words(self):
        raw, _ = self.ask(tool_turns(image(WEBP, "image/webp")))
        self.assertEqual(images_in(raw), [])
        self.assertEqual(len(said_in(raw)), 1)
        self.assertTrue(any("one in a format it does not read" in line for line in self.journal))


class ItsWindowTool(unittest.TestCase):
    """lanes/gguf-window.py: the model's window set in its header, those 8 bytes alone, or nothing written."""

    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="gguf-window-"))
        self.addCleanup(shutil.rmtree, self.t, True)

    def run_tool(self, *args):
        r = subprocess.run([sys.executable, "-I", str(REPO / "lanes/gguf-window.py"), *map(str, args)],
                           capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def file(self, content):
        f = self.t / "model.gguf"
        f.write_bytes(content)
        return f

    def test_it_writes_its_window_and_nothing_else(self):
        # keys before it of each kind a model's header holds: a string, an array of strings, an array of numbers
        def kv(key, kind, value):
            return struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value
        strings = struct.pack("<IQ", 8, 2) + struct.pack("<Q", 1) + b"a" + struct.pack("<Q", 2) + b"bc"
        head = (b"GGUF" + struct.pack("<IQQ", 3, 0, 5) + kv(b"general.name", 8, struct.pack("<Q", 3) + b"ds4")
                + kv(b"tokenizer.tokens", 9, strings) + kv(b"some.ints", 9, struct.pack("<IQ", 4, 3) + b"\1" * 12)
                + kv(b"some.bool", 7, b"\1"))
        before = head + kv(b"deepseek4.context_length", 10, struct.pack("<Q", 1048576)) + b"tensors" * 100
        f = self.file(before)
        rc, out = self.run_tool(f, "1048576", "524288")
        self.assertEqual(rc, 0, out)
        self.assertIn("the model's window: 524,288 tokens, written in its header (it held 1,048,576)", out)
        after = f.read_bytes()
        self.assertEqual(len(after), len(before))
        self.assertEqual([i for i in range(len(before)) if before[i] != after[i]],
                         [len(head) + 8 + 24 + 4 + 2])    # 1,048,576 to 524,288: one byte of its eight differs
        self.assertEqual(after, head + kv(b"deepseek4.context_length", 10, struct.pack("<Q", 524288)) + b"tensors" * 100)
        # again: nothing written
        mtime = f.stat().st_mtime_ns
        rc, out = self.run_tool(f, "1048576", "524288")
        self.assertEqual((rc, f.stat().st_mtime_ns), (0, mtime), out)
        self.assertIn("524,288 tokens already", out)
        # and back
        rc, out = self.run_tool(f, "524288", "1048576")
        self.assertEqual((rc, f.read_bytes()), (0, before), out)

    def test_a_write_that_did_not_take_is_said(self):
        spec = importlib.util.spec_from_file_location("gguf_window", REPO / "lanes/gguf-window.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        f = self.file(gguf(1048576, b"x"))
        real = os.pwrite
        with unittest.mock.patch.object(tool.os, "pwrite", lambda fd, data, at: real(fd, b"\1" * 8, at)), \
                unittest.mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(tool.main([str(f), "1048576", "524288"]), 1)
        self.assertIn("its window reads 72340172838076673 back, not 524288", err.getvalue())

    def test_it_writes_nothing_where_it_is_not_sure(self):
        def kv(key, kind, value):
            return struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value
        cases = {"another value": (gguf(777, b"x"), "holds 777, neither 1,048,576 nor 524,288"),
                 "no GGUF": (b"PK\3\4" + b"\0" * 64, "not a GGUF file"),
                 "another version": (b"GGUF" + struct.pack("<IQQ", 2, 0, 0), "GGUF version 2"),
                 "no such key": (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv(b"a.b", 4, b"\0" * 4),
                                 "no deepseek4.context_length in its header"),
                 "a u32": (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv(b"deepseek4.context_length", 4, b"\0\0\x10\0"),
                           "is of type 4, not a u64"),
                 "cut short": (gguf(1048576, b"")[:-4], "the header ends before its keys do")}
        for name, (content, said) in cases.items():
            f = self.file(content)
            rc, out = self.run_tool(f, "1048576", "524288")
            self.assertEqual(rc, 1, name)
            self.assertIn(said, out, name)
            self.assertEqual(f.read_bytes(), content, name)
        f = self.t / "none.gguf"
        for args in ((), (f,), (f, "1048576"), (f, "x", "524288"), (f, "1048576", "-1"), (f, "1048576", "524288", "9")):
            rc, out = self.run_tool(*args)
            self.assertEqual(rc, 2, (args, out))
            self.assertIn("usage: gguf-window.py FILE FROM TO", out)
        rc, out = self.run_tool(f, "1048576", "524288")
        self.assertEqual(rc, 1, out)


class InstallShKnowsItBegun(unittest.TestCase):
    """install.sh's side_ds4_begun: the lane begun once its image is on the box and the model its unit mounts is there."""

    def begun(self, image_here, model_there):
        text = (REPO / "install.sh").read_text()
        fn = re.search(r"^side_ds4_begun\(\)\{.*?^\}$", text, re.M | re.S).group(0)
        t = pathlib.Path(tempfile.mkdtemp(prefix="deepseek-begun-"))
        self.addCleanup(shutil.rmtree, t, True)
        model = t / "ds" / BASE
        if model_there:
            model.parent.mkdir()
            model.write_bytes(b"the model")
        unit = t / "qwen38-deepseek-v41.service"
        unit.write_text("ExecStart=/bin/bash -c '... \\\n  --mount type=bind,source=" + str(model) + ",target=/models/" + BASE
                        + ",readonly \\\n  --mount type=bind,source=/v.gguf,target=/models/" + VISION + ",readonly \\\n  "
                        + PINS["DEEPSEEK_V41_IMAGE"] + " \\\n'\n")
        docker = f"docker(){{ [ \"$1 $2\" = 'image inspect' ] && return {0 if image_here else 1}; return 1; }}"
        r = subprocess.run(["bash", "-c", f"set -euo pipefail\n{docker}\n{fn}\nside_ds4_begun {unit}"],
                           capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin"})
        return r.returncode == 0

    def test_its_image_and_its_model_both(self):
        self.assertTrue(self.begun(True, True))
        self.assertFalse(self.begun(True, False))
        self.assertFalse(self.begun(False, True))


class InstallShProvesItAlone(unittest.TestCase):
    """install.sh proves the lane with the lanes beside every other lane stopped, and starts them again after its proof:
    left running, they made it refuse (it takes the box alone), and ./install.sh --with-deepseek-v41 run again did the
    same (found in review, 2026-12-17). Its block, as install.sh runs it, with a systemctl that reads a file."""
    BESIDE = ["qwen38-embed.service", "qwen38-clipstral.service", "qwen38-ocr.service", "qwen38-speech.service"]

    def prove(self, active, proof_rc=0, proof="", rc=0, stop_kills="", start_fails="", stopping=0, out_to=None):
        """(what it said, the lanes active during its proof, after it, the systemctl calls). proof: what the installer
        of the lane does before it ends with proof_rc; rc: how install.sh ends; stop_kills: the unit whose stop the run
        is cut short in (a SIGTERM, the stop done); start_fails: a unit that does not run after its start; stopping: how
        many reads of the DeepSeek unit's state say it is stopping, a start meanwhile marked EARLY; out_to: its output
        gone, to a full device ("full") or to a pipe nobody reads ("pipe"). With install.sh's EXIT trap, its own line,
        and the functions that start the lanes it stopped again (the run's other cleanups as nothing), and a sleep that
        does not wait."""
        import shlex
        text = (REPO / "install.sh").read_text()
        start = text.index('      if [ "$PROVE_DEEPSEEK_V41" -eq 1 ]; then\n')
        end = text.index("\n      fi\n", start) + len("\n      fi\n")
        held = re.search(r"^DSV_HELD=\"\"\n.*?^start_held\(\)\{\n.*?^\}\n", text, re.M | re.S).group(0)
        (trap,) = re.findall(r"^trap '[^']*start_held[^']*' EXIT$", text, re.M)
        t = pathlib.Path(tempfile.mkdtemp(prefix="ds4-prove-"))
        self.addCleanup(shutil.rmtree, t, True)
        (t / "bin").mkdir()
        (t / "repo/lanes").mkdir(parents=True)
        state, seen, calls = t / "active", t / "seen", t / "calls"
        state.write_text("".join(u + "\n" for u in active))
        calls.write_text("")
        (t / "stopping").write_text(str(stopping))
        (t / "bin/systemctl").write_text(
            "#!/bin/bash\n"
            f'case "$1" in\n'
            f'  is-active) grep -qx "$3" "{state}";;\n'
            f'  stop) grep -vx "$2" "{state}" > "{state}.n"; mv "{state}.n" "{state}"; echo "stop $2" >> "{calls}"\n'
            f'        [ "$2" != "{stop_kills}" ] || kill -TERM $PPID;;\n'
            f'  start) [ "$2" = "{start_fails}" ] || echo "$2" >> "{state}"\n'
            f'         [ "$(cat "{t}/stopping")" = 0 ] && echo "start $2" >> "{calls}" || echo "start $2 EARLY" >> "{calls}";;\n'
            f'  show) n="$(cat "{t}/stopping")"\n'
            f'        if [ "$5" = qwen38-deepseek-v41.service ] && [ "$n" -gt 0 ]; then echo $((n - 1)) > "{t}/stopping"; echo deactivating\n'
            f'        elif grep -qx "$5" "{state}"; then echo active; else echo inactive; fi;;\n'
            "  *) exit 3;;\nesac\n")
        (t / "bin/sudo").write_text('#!/bin/bash\nexec "$@"\n')
        (t / "bin/sleep").write_text("#!/bin/bash\nexit 0\n")
        (t / "repo/lanes/install-deepseek-v41.sh").write_text(
            f'#!/bin/bash\ncp "{state}" "{seen}"\n{proof}\nexit {proof_rc}\n')
        for f in ("bin/systemctl", "bin/sudo", "bin/sleep", "repo/lanes/install-deepseek-v41.sh"):
            (t / f).chmod(0o755)
        script = (f"set -euo pipefail\nPROVE_DEEPSEEK_V41=1\nREPO_DIR={shlex.quote(str(t / 'repo'))}\n"
                  "forget_rendered(){ :; }\nforget_run_mark(){ :; }\nforget_sudo_keeper(){ :; }\n"
                  + held + trap + "\n" + text[start:end] + 'echo "STATE=$DEEPSEEK_V41_STATE"\n')
        env = dict(os.environ, PATH=f"{t / 'bin'}:{os.environ['PATH']}")
        if out_to is None:
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env)
        else:
            if out_to == "full":
                fd = os.open("/dev/full", os.O_WRONLY)
            else:
                gone, fd = os.pipe()
                os.close(gone)
            try:
                r = subprocess.run(["bash", "-c", script], stdout=fd, stderr=subprocess.PIPE, text=True, timeout=60,
                                   env=env)
            finally:
                os.close(fd)
        self.assertEqual(r.returncode, rc, (r.stdout or "") + r.stderr)
        return (r.stdout, seen.read_text().split() if seen.exists() else [], sorted(state.read_text().split()),
                calls.read_text().splitlines())

    def test_the_lanes_beside_stop_for_its_proof_and_start_again(self):
        out, during, after, calls = self.prove(["qwen38-sglang.service", *self.BESIDE[::2], self.BESIDE[3]])
        self.assertEqual(during, ["qwen38-sglang.service"])
        self.assertEqual(after, sorted(["qwen38-sglang.service", *self.BESIDE[::2], self.BESIDE[3]]))
        self.assertIn("stopped for the DeepSeek V4.1 Flash 1214 lane's proof, which takes the box alone: "
                      "qwen38-embed.service qwen38-ocr.service qwen38-speech.service\n", out)
        self.assertEqual(calls, ["stop qwen38-embed.service", "stop qwen38-ocr.service", "stop qwen38-speech.service",
                                 "start qwen38-embed.service", "start qwen38-ocr.service", "start qwen38-speech.service"])
        self.assertIn("STATE=proved", out)

    def test_a_failed_proof_starts_them_again_too(self):
        out, during, after, calls = self.prove(self.BESIDE[:1], proof_rc=1)
        self.assertEqual((during, after), ([], self.BESIDE[:1]))
        self.assertIn("STATE=unproved", out)

    def test_a_run_cut_short_during_its_proof_starts_them_again(self):
        """A run cut short during its proof (a closed terminal: the shell's SIGHUP; a Ctrl-C, a kill) left the lanes it
        stopped stopped (found in review, 2026-12-17): install.sh's EXIT trap starts them again, once."""
        for sig, rc in (("HUP", -1), ("TERM", -15)):        # the shell dies of the signal, after its trap
            beside = [*self.BESIDE[1:3]]
            out, during, after, calls = self.prove(["qwen38-sglang.service", *beside], proof=f"kill -{sig} $PPID", rc=rc)
            self.assertEqual(during, ["qwen38-sglang.service"], sig)
            self.assertEqual(after, sorted(["qwen38-sglang.service", *beside]), sig)
            self.assertEqual(calls, [f"stop {u}" for u in beside] + [f"start {u}" for u in beside], sig)
            self.assertNotIn("STATE=", out, sig)

    def test_a_run_cut_short_in_a_stop_starts_that_lane_again(self):
        """Held after its stop returned: a run cut short during the stop (systemd finishes it) left that lane stopped and
        not held (found in review, 2026-12-17)."""
        beside = [*self.BESIDE[:2]]
        out, during, after, calls = self.prove(["qwen38-sglang.service", *beside], stop_kills=beside[0], rc=-15)
        self.assertEqual(after, sorted(["qwen38-sglang.service", *beside]))
        self.assertEqual(calls, [f"stop {beside[0]}", f"start {beside[0]}"])
        self.assertEqual(during, [], "no proof ran")

    def test_its_proof_cut_short_with_its_lane_still_running_says_the_command(self):
        """Cut short by a signal, install.sh does not wait for its proof: the lanes it started again refused beside the
        DeepSeek lane that its proof still ran, their units failed and nothing said (found in review, 2026-12-17). It
        waits a minute for that lane to stop, then says the command that starts them."""
        beside = [*self.BESIDE[1:3]]
        out, during, after, calls = self.prove(
            ["qwen38-sglang.service", *beside], rc=-15,
            proof="systemctl stop qwen38-sglang.service; echo qwen38-deepseek-v41.service >> \"$(dirname \"$0\")/../../active\"; kill -TERM $PPID")
        self.assertEqual(calls, [f"stop {u}" for u in beside] + ["stop qwen38-sglang.service"])
        self.assertIn("NOTE: the DeepSeek V4.1 Flash 1214 lane still runs, and the lanes its proof stopped refuse to start "
                      f"beside it. Once it is stopped: sudo systemctl start {beside[0]} {beside[1]}\n", out)
        self.assertEqual(after, ["qwen38-deepseek-v41.service"])

    def test_they_start_once_its_lane_has_stopped_not_while_it_stops(self):
        """is-active is false while a unit stops: the wait ended as the DeepSeek lane's stop began (its docker stop, 30 s at
        most, its memory still held), and the lanes started beside it (found in review, 2026-12-17)."""
        beside = [*self.BESIDE[:2]]
        out, during, after, calls = self.prove(["qwen38-sglang.service", *beside], stopping=5)
        self.assertEqual(calls, [f"stop {u}" for u in beside] + [f"start {u}" for u in beside])
        self.assertEqual(after, sorted(["qwen38-sglang.service", *beside]))
        self.assertIn(f"started again the lanes the DeepSeek V4.1 Flash 1214 lane's proof stopped: {beside[0]} {beside[1]}\n",
                      out)

    def test_a_run_whose_output_is_gone_starts_them_again_all_the_same(self):
        """Its EXIT trap said what it did before doing it: under set -e, its echo to a closed terminal (its write fails)
        or to a pipe whose reader went with the run (SIGPIPE) ended it before any start, the lanes left stopped (found
        in review, 2026-12-17). The run's output to a full device, and to a pipe nobody reads."""
        beside = [*self.BESIDE[:2]]
        for gone, rc in (("full", 1), ("pipe", -13)):
            with self.subTest(gone=gone):
                out, during, after, calls = self.prove(["qwen38-sglang.service", *beside], rc=rc, out_to=gone)
                self.assertEqual(calls, [f"stop {u}" for u in beside] + [f"start {u}" for u in beside])
                self.assertEqual(after, sorted(["qwen38-sglang.service", *beside]))

    def test_a_lane_that_does_not_run_after_its_start_is_said(self):
        """systemctl start returns 0 for a unit whose head refuses (exit 78, not restarted): said, with its command."""
        out, during, after, calls = self.prove(["qwen38-sglang.service", self.BESIDE[2]], start_fails=self.BESIDE[2])
        self.assertIn(f"NOTE: {self.BESIDE[2]} did not start again after the DeepSeek V4.1 Flash 1214 lane's proof "
                      f"(journalctl -u {self.BESIDE[2]} says why): sudo systemctl start {self.BESIDE[2]}\n", out)
        self.assertIn("STATE=proved", out)

    def test_none_running_none_stopped(self):
        out, during, after, calls = self.prove(["qwen38-sglang.service"])
        self.assertEqual((during, calls), (["qwen38-sglang.service"], []))
        self.assertNotIn("stopped for", out)


class ItIsNeverADefault(unittest.TestCase):
    def test_it_is_never_a_default(self):
        install = (REPO / "install.sh").read_text()
        # the boot lane only when the operator made it so: its unit enabled before this run, as for every lane beside the 27B
        sets = [m.start() for m in re.finditer(r"^\s*DEEPSEEK_V41_BOOT=1$", install, re.M)]
        self.assertEqual(len(sets), 1)
        block = install[install.rindex("\nDEEPSEEK_V41_BOOT=0\n", 0, sets[0]):sets[0]]
        self.assertIn("systemctl is-enabled --quiet qwen38-deepseek-v41.service", block)
        # a new 128 GB box serves the Qwen4 35B-A3B lane, a box booting this one is not a new box
        new_box = re.search(r"^NEW_BOX_QWEN4=0$.*?^fi$", install, re.M | re.S).group(0)
        self.assertIn("NEW_BOX_QWEN4=1; QWEN4_35B_BOOT=1; WITH_QWEN4_35B=1", new_box)
        self.assertIn("+ DEEPSEEK_V41_BOOT + MISTRAL_5_NANO_BOOT))\" -eq 0 ]", new_box)


class TheBoxItsOwn(unittest.TestCase):
    """Every place that names the lanes to stop before this one names the same four: the lanes beside every lane and the
    speech lane, which ran beside it with its host memory (found in review, 2026-12-17)."""

    BESIDE = ["qwen38-embed.service", "qwen38-clipstral.service", "qwen38-ocr.service", "qwen38-speech.service"]

    def test_its_proof_and_its_switch_name_the_same_lanes(self):
        loops = {"its proof": (TEXT, "BESIDE_UP"), "its switch": ((REPO / "switch-model.sh").read_text(), "DSV_BESIDE")}
        for who, (text, var) in loops.items():
            with self.subTest(who):
                loop = re.search(rf"for u in ([^;]+); do\n\s+systemctl is-active --quiet \"\$u\" 2>/dev/null && {var}=", text)
                self.assertIsNotNone(loop, who)
                self.assertEqual(loop.group(1).split(), self.BESIDE)

    def test_the_lanes_that_refuse_it_name_it(self):
        for unit in ("qwen38-embed.service", "qwen38-clipstral.service", "qwen38-ocr.service"):
            with self.subTest(unit):
                head = (REPO / "systemd" / f"{unit}.template").read_text()
                if unit == "qwen38-ocr.service":
                    self.assertRegex(head, r'others="[^"]*\bqwen38-deepseek-v41\b[^"]*"')
                    # Nano by its own check, which reads a pending start too (fa6b0063); the others in the loop
                    self.assertIn("qwen38-mistral-5-nano.service 2>/dev/null)\" in inactive|failed) ;; *)", head)
                    self.assertIn("for u in $others; do", head)
                    continue
                self.assertRegex(head, r"for u in [^;]*\bqwen38-deepseek-v41\b[^;]*; do")
        launcher = (REPO / "systemd" / "qwen38-speech-launch.sh.template").read_text()
        self.assertIn("for u in qwen38-deepseek-v41; do", launcher)


if __name__ == "__main__":
    unittest.main()
