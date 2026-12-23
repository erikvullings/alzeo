#!/usr/bin/env python3
"""The Muse Glimmer Start check includes its DFlash assistant in the unit's mounted HF cache."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]
UNIT = "qwen38-muse-glimmer.service"
INSTALLER = REPO / "lanes/install-muse-glimmer.sh"
PINS = {key: value.strip('"') for key, value in
        (line.split("=", 1) for line in INSTALLER.read_text().splitlines()
         if line.startswith("MUSE_") and "=" in line)}
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


class MuseGlimmerStartable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-muse-glimmer-"))
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(cls.box), COCKPIT_REPO_DIR=str(REPO),
                          COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0",
                          COCKPIT_ENGINE="http://127.0.0.1:1", COCKPIT_PROXY="http://127.0.0.1:1")
        (cls.box / "api-key").write_text("test-key\n")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_muse_glimmer_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        cls.hf = cls.box / "host-hf-cache"
        cls.unit_path = cls.box / UNIT
        home = cls.box / "home"
        (home / ".config" / "qwen38").mkdir(parents=True)
        result = subprocess.run(
            ["bash", str(INSTALLER), "--stage", str(cls.unit_path)], capture_output=True, text=True,
            env={"PATH": "/usr/bin:/bin", "HOME": str(home), "HF_CACHE": str(cls.hf),
                 "LANES_UNIT_DIR": str(cls.box / "units"), "QWEN38_MEMORY_CLASS": "128"},
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        cls.ck.MUSE_GLIMMER_UNIT_PATH = cls.unit_path
        cls.ck.UNIT_PATHS[UNIT] = cls.unit_path

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.box, ignore_errors=True)

    def setUp(self):
        self.ck.UNIT_TARGET_CACHE.clear()
        self.ck.lane_prepared = lambda lane: lane == "muse-glimmer"
        self.cache = self.hf / "hub"
        shutil.rmtree(self.cache, ignore_errors=True)

    def snapshot(self, repo, revision, complete=True):
        snap = self.cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
        (snap / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "model.safetensors"}}))
        if complete:
            (snap / "model.safetensors").write_bytes(b"weights")
        return snap

    def test_start_requires_the_complete_dflash_assistant_in_the_units_host_cache(self):
        self.snapshot(PINS["MUSE_REPO"], PINS["MUSE_REV"])
        draft = self.snapshot(PINS["MUSE_DRAFT_REPO"], PINS["MUSE_DRAFT_REV"])

        self.assertTrue(self.ck.lane_startable("muse-glimmer"))
        (draft / "model.safetensors").unlink()
        self.assertFalse(self.ck.lane_startable("muse-glimmer"))
        (draft / "model.safetensors").write_bytes(b"weights")
        self.assertTrue(self.ck.lane_startable("muse-glimmer"))

    def test_start_fails_closed_when_the_unit_has_no_dflash_draft_path(self):
        self.snapshot(PINS["MUSE_REPO"], PINS["MUSE_REV"])
        self.snapshot(PINS["MUSE_DRAFT_REPO"], PINS["MUSE_DRAFT_REV"])
        text = self.unit_path.read_text()
        draft_arg = (f"--speculative-draft-model-path /root/.cache/huggingface/hub/"
                     f"models--{PINS['MUSE_DRAFT_REPO'].replace('/', '--')}/snapshots/{PINS['MUSE_DRAFT_REV']}")
        self.assertIn(draft_arg, text)
        self.addCleanup(self.unit_path.write_text, text)
        text = text.replace(draft_arg, "")
        self.assertNotIn("--speculative-draft-model-path", text)
        self.unit_path.write_text(text)

        self.assertFalse(self.ck.lane_startable("muse-glimmer"))


if __name__ == "__main__":
    unittest.main()
