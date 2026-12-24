#!/usr/bin/env python3
"""Muse Glimmer's staged SGLang unit, memory guard, provider definition and client limits."""
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = REPO / "lanes/install-muse-glimmer.sh"
TEXT = INSTALLER.read_text()
PINS = {key: value.strip('"') for key, value in
        (line.split("=", 1) for line in TEXT.splitlines() if line.startswith("MUSE_") and "=" in line)}

spec = importlib.util.spec_from_file_location("oc_muse_glimmer", REPO / "clients/oc-muse-glimmer.py")
oc_muse_glimmer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc_muse_glimmer)
fit_spec = importlib.util.spec_from_file_location("oc_fit_limits", REPO / "clients/oc-fit-limits.py")
oc_fit_limits = importlib.util.module_from_spec(fit_spec)
fit_spec.loader.exec_module(oc_fit_limits)


def exec_command(unit):
    line = unit[unit.index("ExecStart=/bin/bash -c '") + len("ExecStart=/bin/bash -c '"):]
    return line[:line.index("'\nExecStop=")].replace("\\\n", " ")


class TheStagedUnit(unittest.TestCase):
    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="muse-glimmer-stage-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.home = self.t / "home"
        self.home.mkdir()
        self.units = self.t / "units"
        self.units.mkdir()
        self.output = self.t / "muse-glimmer.service"

    def stage(self, memory_class="128", target=None):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "HF_CACHE": str(self.t / "hf"),
               "LANES_UNIT_DIR": str(self.units), "QWEN38_MEMORY_CLASS": memory_class}
        if target is not None:
            env["MUSE_GLIMMER_TARGET"] = target
        return subprocess.run(["bash", str(INSTALLER), "--stage", str(self.output)], capture_output=True,
                              text=True, env=env, timeout=120)

    def test_selecting_the_base_target_explicitly_keeps_the_default_unit(self):
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        default = self.output.read_bytes()
        result = self.stage(target="muse-glimmer")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.output.read_bytes(), default)

    def test_an_unknown_target_is_refused_without_overwriting_the_unit(self):
        self.output.write_text("existing unit")
        result = self.stage(target="unverified-finetune")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MUSE_GLIMMER_TARGET takes muse-glimmer", result.stderr)
        self.assertEqual(self.output.read_text(), "existing unit")

    def test_it_stages_the_pinned_nvfp4_target_and_dflash_assistant(self):
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        unit = self.output.read_text()
        command = re.sub(r"\s+", " ", exec_command(unit))
        self.assertNotRegex(unit, r"__[A-Z][A-Z0-9_]*__", "an unresolved unit placeholder")
        self.assertEqual(PINS["MUSE_REPO"], "meta-models/Muse-Glimmer-1.5-30B-NVFP4")
        self.assertEqual(PINS["MUSE_REV"], "10be8b0abc62ea899ac715f7d9ad29517b203604")
        self.assertEqual(PINS["MUSE_DRAFT_REPO"], "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant")
        self.assertEqual(PINS["MUSE_DRAFT_REV"], "29586efd3008f8df8f0c6fd573ec283e3cd85e43")
        self.assertIn("lmsysorg/sglang@sha256:cb274be032b4430ab38383ef7ae80b16ef3e9db783088dc5e64b0aef79ff6b7c", command)
        self.assertIn(f"--model-path {PINS['MUSE_REPO']} --revision {PINS['MUSE_REV']}", command)
        draft_path = f"/root/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/{PINS['MUSE_DRAFT_REV']}"
        self.assertIn(f"--speculative-draft-model-path {draft_path}", command)
        self.assertIn("--served-model-name muse-glimmer-1.5-30b", command)
        self.assertIn("--context-length 1048576", command)
        self.assertIn("--mem-fraction-static 0.54", command)
        self.assertIn("--swa-full-tokens-ratio 0.1", command)
        self.assertIn("--max-total-tokens 1064960", command)
        self.assertRegex(command, r"--max-running-requests 8(?:\s|$)")
        self.assertIn("--language-model-only", command)
        self.assertIn("--kv-cache-dtype bf16", command)
        self.assertIn("--reasoning-parser muse", command)
        self.assertIn("--tool-call-parser muse", command)
        self.assertIn("--speculative-algorithm DFLASH", command)
        self.assertIn("--speculative-draft-model-quantization modelopt_fp4", command)
        self.assertIn("--speculative-draft-kv-cache-dtype bf16", command)
        self.assertIn("--speculative-num-draft-tokens 16", command)
        self.assertNotIn("--enable-multimodal", command)

    def test_the_derisked_target_serves_its_packed_folder_with_the_same_flags(self):
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        default = exec_command(self.output.read_text())
        result = self.stage(target="muse-glimmer-derisked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        unit = self.output.read_text()
        self.assertNotRegex(unit, r"__[A-Z][A-Z0-9_]*__", "an unresolved unit placeholder")
        packed = f"/root/.cache/huggingface/{PINS['MUSE_DERISKED_DIR']}"
        self.assertEqual(exec_command(unit),
                         default.replace(f"--model-path {PINS['MUSE_REPO']} --revision {PINS['MUSE_REV']}",
                                         f"--model-path {packed}"))
        self.assertEqual(PINS["MUSE_DERISKED_REPO"], "Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED")
        self.assertRegex(PINS["MUSE_DERISKED_REV"], r"^[0-9a-f]{40}$")
        self.assertTrue(PINS["MUSE_DERISKED_DIR"].endswith(PINS["MUSE_DERISKED_REV"][:12]))

    def test_an_update_keeps_the_target_the_installed_unit_serves(self):
        result = self.stage(target="muse-glimmer-derisked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        derisked = self.output.read_text()
        (self.units / "qwen38-muse-glimmer.service").write_text(derisked)
        read = lambda: subprocess.run(
            ["bash", "-c", f'. "{REPO}/lanes/lanes.sh"; muse_glimmer_target "$1" "$2"', "test",
             str(self.units / "qwen38-muse-glimmer.service"), str(INSTALLER)],
            capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(self.home)}, timeout=30)
        self.assertEqual(read().stdout.strip(), "muse-glimmer-derisked")
        self.stage(target="muse-glimmer")
        (self.units / "qwen38-muse-glimmer.service").write_text(self.output.read_text())
        self.assertEqual(read().stdout.strip(), "muse-glimmer")

    def test_the_packed_folder_counts_as_present_only_with_its_receipt(self):
        packed = self.t / "hf" / PINS["MUSE_DERISKED_DIR"]
        packed.mkdir(parents=True)

        def needs():
            return subprocess.run(
                ["bash", "-c", f'. "{REPO}/lanes/lanes.sh"; unit_path_needs "$1" "$2"', "test",
                 f"/root/.cache/huggingface/{PINS['MUSE_DERISKED_DIR']}", str(self.t / "hf")],
                capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(self.home)}, timeout=30,
            ).stdout.strip()

        self.assertTrue(needs().startswith("path "), "a folder whose packing did not finish is not whole")
        (packed / "alzeo-quant-receipt.json").write_text("{}")
        self.assertEqual(needs(), "")

    def test_a_host_cache_under_a_folder_named_alzeo_reads_snapshots_as_snapshots(self):
        """Only the container's own alzeo folder is a packed checkpoint: a host cache at /srv/alzeo/hf made every
        snapshot ask for a receipt (review of #110)."""
        hf = self.t / "alzeo" / "hf"
        snap = hf / "hub" / f"models--{PINS['MUSE_DRAFT_REPO'].replace('/', '--')}" / "snapshots" / PINS["MUSE_DRAFT_REV"]
        snap.mkdir(parents=True)
        (snap / "model.safetensors.index.json").write_text('{"weight_map": {"weight": "model.safetensors"}}')
        (snap / "model.safetensors").write_bytes(b"weights")
        r = subprocess.run(
            ["bash", "-c", f'. "{REPO}/lanes/lanes.sh"; ckpt_served(){{ :; }}; unit_path_needs "$1" "$2"', "test",
             f"/root/.cache/huggingface/hub/models--{PINS['MUSE_DRAFT_REPO'].replace('/', '--')}/snapshots/"
             f"{PINS['MUSE_DRAFT_REV']}", str(hf)],
            capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(self.home)}, timeout=30)
        self.assertEqual(r.stdout.strip(), "", r.stdout + r.stderr)

    def test_the_unit_cache_reader_resolves_its_absolute_dflash_snapshot(self):
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        snap = (self.t / "hf" / "hub" /
                f"models--{PINS['MUSE_DRAFT_REPO'].replace('/', '--')}" / "snapshots" / PINS["MUSE_DRAFT_REV"])
        snap.mkdir(parents=True)
        (snap / "model.safetensors.index.json").write_text(
            '{"weight_map": {"weight": "model.safetensors"}}')
        (snap / "model.safetensors").write_bytes(b"weights")

        def cached():
            return subprocess.run(
                ["bash", "-c", f'. "{REPO}/lanes/lanes.sh"; draft_in_cache "$1"', "test", str(self.output)],
                capture_output=True, text=True,
                env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "HF_CACHE": str(self.t / "hf")},
                timeout=30,
            )

        self.assertEqual(cached().returncode, 0, "the host path mounted into the unit must be checked")
        (snap / "model.safetensors").unlink()
        self.assertNotEqual(cached().returncode, 0, "an incomplete snapshot must not count as cached")

    def test_it_refuses_a_64_gb_box_before_staging_a_unit(self):
        result = self.stage(memory_class="64")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("needs a 128 GB DGX Spark", result.stderr)
        self.assertFalse(self.output.exists())

    def test_the_unit_conflicts_with_every_other_gpu_lane(self):
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        head = self.output.read_text().split("[Service]")[0]
        conflicts = set(re.search(r"^Conflicts=(.*)$", head, re.M).group(1).split())
        after = set(re.search(r"^After=(.*)$", head, re.M).group(1).split())
        others = {path.name.removesuffix(".template") for path in (REPO / "systemd").glob("qwen38-*.service.template")
                  if re.search(r"^Conflicts=", path.read_text(), re.M)} - {
                      "qwen38-muse-glimmer.service", "qwen38-sglang-1m.service", "qwen38-sglang-64.service"}
        self.assertEqual(conflicts, others)
        self.assertLessEqual(conflicts, after)


class ThePackedCheckpoint(unittest.TestCase):
    def setUp(self):
        quant_spec = importlib.util.spec_from_file_location("mg_quant", REPO / "lanes/muse-glimmer-derisked-quant.py")
        self.quant = importlib.util.module_from_spec(quant_spec)
        quant_spec.loader.exec_module(self.quant)
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="muse-glimmer-packed-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.out = self.t / "out"
        self.out.mkdir()
        (self.out / "config.json").write_text("{}")
        self.manifest = self.t / "manifest.sha256"
        self.manifest.write_text(f"{self.quant.sha256(self.out / 'config.json')}  config.json\n")
        self.source = self.t / "hf/hub/models--Blackfrost-Research--Muse-Glimmer-1.5-30B-DERISKED/snapshots/rev"
        self.source.mkdir(parents=True)

    def delete(self):
        return subprocess.run(
            ["python3", str(REPO / "lanes/muse-glimmer-derisked-quant.py"), "delete-source", "--hf-cache",
             str(self.t / "hf"), "--repo", "Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED", "--revision", "rev",
             "--out", str(self.out), "--manifest", str(self.manifest)],
            capture_output=True, text=True, timeout=60)

    def test_the_pinned_manifest_names_each_file_of_the_layout_once(self):
        manifest = self.quant.read_manifest(REPO / "lanes/muse-glimmer-derisked.sha256")
        lines = (REPO / "lanes/muse-glimmer-derisked.sha256").read_text().splitlines()
        self.assertEqual(len(lines), len(manifest))
        self.assertEqual(set(manifest), set(self.quant.FROM_REFERENCE) | set(self.quant.FROM_SOURCE)
                         | {f"model-0000{i}-of-00005.safetensors" for i in range(1, 6)})
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", d) for d in manifest.values()))

    def test_verify_names_a_file_that_differs_or_is_missing(self):
        self.assertEqual(self.quant.verify(self.out, self.manifest), [])
        (self.out / "config.json").write_text('{"changed": 1}')
        self.assertEqual(self.quant.verify(self.out, self.manifest), ["config.json"])
        (self.out / "config.json").unlink()
        self.assertEqual(self.quant.verify(self.out, self.manifest), ["config.json"])

    def test_the_source_is_kept_unless_the_packed_checkpoint_verifies(self):
        result = self.delete()
        self.assertNotEqual(result.returncode, 0, "no receipt: the packing did not finish")
        self.assertIn("its source is kept", result.stderr)
        (self.out / self.quant.RECEIPT).write_text("{}")
        (self.out / "config.json").write_text('{"changed": 1}')
        result = self.delete()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config.json", result.stderr)
        self.assertTrue(self.source.is_dir())


class TheServiceInstaller(unittest.TestCase):
    def test_main_installer_refuses_an_unknown_target_before_any_install_step(self):
        install = (REPO / "install.sh").read_text()
        start = install.index('case "$_ENV_MUSE_GLIMMER_TARGET" in')
        block = install[start:install.index("\nesac\n", start) + len("\nesac\n")]
        self.assertLess(start, install.index('\nstep "'))
        for target, accepted in (("", True), ("muse-glimmer", True), ("muse-glimmer-derisked", True),
                                 ("unverified-finetune", False)):
            with self.subTest(target=target):
                result = subprocess.run(
                    ["bash", "-c", 'die(){ echo "$*" >&2; exit 1; }\n' + block],
                    env={"PATH": "/usr/bin:/bin", "_ENV_MUSE_GLIMMER_TARGET": target},
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode == 0, accepted, result.stderr)
                if not accepted:
                    self.assertIn("MUSE_GLIMMER_TARGET takes muse-glimmer", result.stderr)

    def test_an_unknown_selector_does_not_prevent_uninstall(self):
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-uninstall-") as directory:
            root = pathlib.Path(directory)
            home, units, hf, bin_ = (root / name for name in ("home", "units", "hf", "bin"))
            for path in (home / ".config/qwen38", units, hf, bin_):
                path.mkdir(parents=True)
            for tool in ("docker", "systemctl", "sudo"):
                executable = bin_ / tool
                executable.write_text(
                    '#!/bin/bash\n[ "$1" = is-enabled ] || [ "$1" = is-active ] && exit 1\n'
                    + ('exec "$@"\n' if tool == "sudo" else "exit 0\n")
                )
                executable.chmod(0o755)
            result = subprocess.run(
                ["bash", str(INSTALLER), "--uninstall"], capture_output=True, text=True, timeout=120,
                env={"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(home), "HF_CACHE": str(hf),
                     "LANES_UNIT_DIR": str(units), "QWEN38_MEMORY_CLASS": "128",
                     "MUSE_GLIMMER_TARGET": "unverified-finetune", "NO_COLOR": "1"},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("──", result.stdout + result.stderr)

    def test_uninstall_removes_the_packed_checkpoint_and_a_left_source_only(self):
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-uninstall-") as directory:
            root = pathlib.Path(directory)
            home, units, hf, bin_ = (root / name for name in ("home", "units", "hf", "bin"))
            for path in (home / ".config/qwen38", units, bin_):
                path.mkdir(parents=True)
            packed = hf / "alzeo/muse-glimmer-derisked-nvfp4-6161a64cebc7"
            source = hf / "hub/models--Blackfrost-Research--Muse-Glimmer-1.5-30B-DERISKED"
            other = hf / "hub/models--Qwen--Qwen4-35B-A3B-FP8"
            for path in (packed, source, other):
                path.mkdir(parents=True)
                (path / "f").write_text("x")
            for tool in ("docker", "systemctl", "sudo"):
                executable = bin_ / tool
                executable.write_text(
                    '#!/bin/bash\n[ "$1" = is-enabled ] || [ "$1" = is-active ] && exit 1\n'
                    + ('exec "$@"\n' if tool == "sudo" else "exit 0\n")
                )
                executable.chmod(0o755)
            result = subprocess.run(
                ["bash", str(INSTALLER), "--uninstall"], capture_output=True, text=True, timeout=120,
                env={"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(home), "HF_CACHE": str(hf),
                     "LANES_UNIT_DIR": str(units), "QWEN38_MEMORY_CLASS": "128", "NO_COLOR": "1"},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(packed.exists())
            self.assertFalse(source.exists())
            self.assertFalse((hf / "alzeo").exists())
            self.assertTrue((other / "f").exists())

    def test_temporary_unit_is_removed_after_install_success_or_failure(self):
        function = "install_service(){\n" + TEXT.split("install_service(){\n", 1)[1].split("\nfetch_files(){", 1)[0]
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-install-") as directory:
            for status in (0, 29):
                with self.subTest(status=status):
                    script = "\n".join((
                        "set -euo pipefail",
                        "step(){ :; }",
                        "slane_service_files(){ :; }",
                        'render_unit(){ echo unit > "$1"; }',
                        f"vlane_put_unit(){{ return {status}; }}",
                        "MUSE_CACHES=(cache)",
                        function,
                        "install_service",
                    ))
                    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                            env={"PATH": "/usr/bin:/bin", "TMPDIR": directory}, timeout=30)
                    self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                    self.assertEqual(list(pathlib.Path(directory).iterdir()), [])


class TheClientConfiguration(unittest.TestCase):
    def test_managed_selection_recognizes_muse_but_not_a_custom_model(self):
        merge_spec = importlib.util.spec_from_file_location("oc_merge_limits", REPO / "clients/oc-merge-limits.py")
        merge = importlib.util.module_from_spec(merge_spec)
        merge_spec.loader.exec_module(merge)
        provider = oc_muse_glimmer.provider("http://127.0.0.1:30001/v1", "/tmp/key", 877000, 4096, "Muse")
        doc = {"model": "muse-glimmer/muse-glimmer-1.5-30b", "provider": {"muse-glimmer": provider}}
        self.assertTrue(merge.manages_selection("/tmp/muse-opencode.json", doc))
        doc["model"] = "muse-glimmer/custom"
        self.assertFalse(merge.manages_selection("/tmp/muse-opencode.json", doc))

    def test_switch_updates_existing_managed_jsonc_limits(self):
        switch = (REPO / "switch-model.sh").read_text()
        start = switch.index("muse_update_clients(){")
        end = switch.index("\nmuse_wait_for_client_reconcile(){", start)
        function = switch[start:end]
        with tempfile.TemporaryDirectory(prefix="muse-switch-clients-") as directory:
            root = pathlib.Path(directory)
            config = root / ".config/qwen38"
            user = root / ".config/opencode"
            config.mkdir(parents=True)
            user.mkdir(parents=True)
            (config / "api-key").write_text("test-key")
            model = "muse-glimmer-1.5-30b"
            provider = oc_muse_glimmer.provider("http://127.0.0.1:30001/v1", str(config / "api-key"), 24000, 4096, "Muse")
            data = {"model": f"muse-glimmer/{model}", "provider": {"muse-glimmer": provider}}
            (config / "opencode.json").write_text(json.dumps(data))
            user_file = user / "opencode.jsonc"
            user_file.write_text("// keep this comment\n" + json.dumps(data))
            # the unit in place names the packed DERISKED checkpoint, so the entry is named for it
            unit = root / "qwen38-muse-glimmer.service"
            unit.write_text("ExecStart=docker run x sglang serve \\\n"
                            "    --model-path /root/.cache/huggingface/alzeo/muse-glimmer-derisked-nvfp4-6161a64cebc7 --tp 1\n")
            function = '. "$REPO_DIR/lanes/lanes.sh"\n' + function
            script = "\n".join(("set -euo pipefail", "systemctl(){ return 1; }", function,
                                "muse_update_clients 1048576 1"))
            env = dict(os.environ, HOME=directory, CONFIG_DIR=str(config), REPO_DIR=str(REPO),
                       OC_USER_CFG=str(user_file), TMPDIR=directory, MUSE_GLIMMER_UNIT=str(unit))
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(user_file.read_text().startswith("// keep this comment"))
            for path in (config / "opencode.json", user_file):
                text = path.read_text().removeprefix("// keep this comment\n")
                limits = json.loads(text)["provider"]["muse-glimmer"]["models"][model]["limit"]
                self.assertEqual(limits, {"context": 877000, "input": 877000, "output": 4096})
                self.assertIn("DERISKED", json.loads(text)["provider"]["muse-glimmer"]["models"][model]["name"])

            # The post-start reconciliation updates limits only: it must not reset a
            # user's model choice or global compaction preference.
            user_doc = json.loads(user_file.read_text().split("\n", 1)[1])
            user_doc["model"] = "someone-elses/custom"
            user_doc["compaction"] = {"keep": {"tokens": 1234}}
            user_doc["provider"]["muse-glimmer"]["models"][model]["limit"] = {
                "context": 24000, "input": 24000, "output": 4096}
            user_file.write_text("// keep this comment\n" + json.dumps(user_doc))
            artifact_doc = json.loads((config / "opencode.json").read_text())
            artifact_doc["provider"]["muse-glimmer"]["models"][model]["limit"] = {
                "context": 24000, "input": 24000, "output": 4096}
            (config / "opencode.json").write_text(json.dumps(artifact_doc))
            result = subprocess.run(["bash", "-c", "\n".join(("set -euo pipefail", "systemctl(){ return 1; }",
                                                               function, "muse_update_clients 1048576 0"))],
                                    capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            user_doc = json.loads(user_file.read_text().split("\n", 1)[1])
            self.assertEqual(user_doc["model"], "someone-elses/custom")
            self.assertEqual(user_doc["compaction"], {"keep": {"tokens": 1234}})
            self.assertEqual(user_doc["provider"]["muse-glimmer"]["models"][model]["limit"],
                             {"context": 877000, "input": 877000, "output": 4096})

            artifact_doc = json.loads((config / "opencode.json").read_text())
            artifact_doc["provider"]["muse-glimmer"]["models"][model]["limit"] = {
                "context": 24000, "input": 24000, "output": 4096}
            (config / "opencode.json").write_text(json.dumps(artifact_doc))
            log = root / "sudo.log"
            active_systemctl = "systemctl(){ case \"$1\" in list-unit-files|is-active) return 0;; esac; return 1; }"
            no_restart = "\n".join(("set -euo pipefail", active_systemctl,
                                    f'sudo(){{ echo "$*" >> "{log}"; }}', function,
                                    "muse_update_clients 1048576 0 0"))
            result = subprocess.run(["bash", "-c", no_restart], capture_output=True, text=True,
                                    env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(log.exists(), "reconciliation must not sudo-restart OpenCode")
            self.assertIn("was not restarted", result.stdout)

    def test_opencode_exposes_the_context_and_only_verified_input_types(self):
        result = oc_muse_glimmer.provider("http://127.0.0.1:30001/v1", "/tmp/key", 877000, 4096, "Muse Glimmer")
        self.assertIn("NVFP4", result["name"])
        model = result["models"]["muse-glimmer-1.5-30b"]
        self.assertEqual(model["limit"], {"context": 877000, "input": 877000, "output": 4096})
        self.assertEqual(model["modalities"], {"input": ["text"], "output": ["text"]})
        self.assertEqual(set(model["variants"]), {"xhigh", "high", "medium", "low"})
        for variant in model["variants"].values():
            self.assertIn(variant["chat_template_kwargs"]["reasoning_effort"], {"xhigh", "high", "medium", "low"})

    def test_the_shared_limit_table_leaves_room_in_the_measured_pool(self):
        result = subprocess.run(["bash", str(REPO / "clients/oc-limits.sh"), "muse-glimmer"], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        context, output = map(int, result.stdout.split()[:2])
        self.assertEqual((context, output), (877000, 4096))
        self.assertLessEqual(context + output, int(1064960 * 0.92 * 0.90))
        self.assertLessEqual(context - output + 43863 + output, 1048576)

    def test_opencode_2_compacts_before_one_large_step_exhausts_the_pool_budget(self):
        result = subprocess.run(["bash", str(REPO / "clients/oc-limits.sh"), "muse-glimmer"], capture_output=True,
                                text=True, timeout=30, check=True)
        context, output = map(int, result.stdout.split()[:2])
        threshold = oc_fit_limits.v2_ceiling(context, context)
        self.assertEqual(threshold, 745450)
        self.assertLessEqual(threshold + oc_fit_limits.WORST_STEP + output, int(1064960 * 0.92 * 0.90))

    def test_the_restored_32k_unit_keeps_its_smaller_client_limit(self):
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-limits-") as directory:
            unit = pathlib.Path(directory) / "unit"
            unit.write_text("ExecStart=engine --context-length 32768\n")
            result = subprocess.run(["bash", str(REPO / "clients/oc-limits.sh"), "muse-glimmer",
                                     "--from", str(unit)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split()[:2], ["24000", "4096"])

    def test_auto_fit_keeps_muses_answer_cap_at_one_million(self):
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-fit-") as directory:
            unit = pathlib.Path(directory) / "unit"
            with mock.patch.object(oc_fit_limits, "MUSE_GLIMMER_UNIT", unit):
                unit.write_text("ExecStart=engine --context-length 1048576\n")
                cap = oc_fit_limits.cap_for("muse-glimmer-1.5-30b", 1048576)
                self.assertEqual(cap, (877000, 4096))
                context, output = oc_fit_limits.fit(1064960, window=1048576, cap=cap)
                self.assertEqual((context, output), (877000, 4000))
                unit.write_text("ExecStart=engine --context-length 32768\n")
                cap = oc_fit_limits.cap_for("muse-glimmer-1.5-30b", 32768)
                self.assertEqual(cap, (24000, 4096))
                small_context, small_output = oc_fit_limits.fit(1064960, window=32768, cap=cap)
        self.assertEqual((small_context, small_output), (24000, 4000))
        self.assertLessEqual(small_context + small_output, 32768)
        self.assertLess(32768, oc_fit_limits.WORST_STEP)
        self.assertGreater(oc_fit_limits.step_margin(4096) + 4096, 32768)
        self.assertFalse(oc_fit_limits.window_holds_measured_step(32768))
        self.assertTrue(oc_fit_limits.window_holds_measured_step(oc_fit_limits.WORST_STEP + 1))
        self.assertFalse(oc_fit_limits.window_holds_measured_step(oc_fit_limits.WORST_STEP))
        warning = oc_fit_limits.step_window_warning(32768)
        self.assertIn("32,768", warning)
        self.assertIn("43,863", warning)
        self.assertIn("cannot guarantee", warning)
        self.assertIn("WARNING:", oc_fit_limits.step_window_warning(oc_fit_limits.WORST_STEP))
        self.assertEqual(oc_fit_limits.step_window_warning(oc_fit_limits.WORST_STEP + 1), "")

        # A capped 32K lane with a 32K output cannot leave a positive prompt, even
        # under the direct-request fallback; other lanes must not inherit Muse's cap.
        inkling_cap = (959000, 32000)
        self.assertEqual(oc_fit_limits.fit(1064960, window=32768, cap=inkling_cap)[0], 0)
        # At a slightly wider but still sub-step window, the same general fallback
        # allows only the direct prompt+answer bound, not a worst-step guarantee.
        inkling_fit = oc_fit_limits.fit(1064960, window=40000, cap=inkling_cap)
        self.assertEqual(inkling_fit, (8000, 32000))
        self.assertLessEqual(sum(inkling_fit), 40000)
        self.assertGreater(oc_fit_limits.step_margin(32000) + 32000, 40000)
        self.assertEqual(oc_fit_limits.fit(1064960, window=32768)[0], 0)
        self.assertEqual(context, 877000)
        self.assertLessEqual(output, 4096)

    def test_switch_uses_the_running_window_before_raising_client_limits(self):
        switch = (REPO / "switch-model.sh").read_text()
        function = "muse_client_window(){\n" + switch.split("muse_client_window(){\n", 1)[1].split("\n}\n", 1)[0] + "\n}"
        with tempfile.TemporaryDirectory(prefix="muse-glimmer-window-") as directory:
            path = pathlib.Path(directory)
            (path / "api-key").write_text("test-key")
            unit = path / "unit"
            unit.write_text("ExecStart=engine --port 30000 --context-length 1048576\n")
            script = "\n".join(("set -euo pipefail", 'systemctl(){ return "$ACTIVE"; }',
                                'curl(){ printf "%s" "$RESPONSE"; }', function, "muse_client_window"))
            for active, response, expected, status, unit_context in (
                    ("0", '{"context_length":32768,"served_model_name":"muse-glimmer-1.5-30b"}',
                     "32768", 0, 1048576),
                    ("0", '{"context_length":1048576,"served_model_name":"muse-glimmer-1.5-30b"}',
                     "1048576", 0, 1048576),
                    ("0", "unavailable", "32768", 1, 1048576),
                    ("0", '{"context_length":1048576,"served_model_name":"qwen3.8-27b"}',
                     "32768", 1, 1048576),
                    ("1", "", "1048576", 0, 1048576),
                    ("1", "", "32768", 0, 32768)):
                with self.subTest(active=active, response=response):
                    unit.write_text(f"ExecStart=engine --port 30000 --context-length {unit_context}\n")
                    env = {"PATH": "/usr/bin:/bin", "CONFIG_DIR": directory,
                           "MUSE_GLIMMER_UNIT": str(unit), "MUSE_GLIMMER_UNIT_NAME": "muse.service",
                           "ACTIVE": active, "RESPONSE": response}
                    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                            env=env, timeout=30)
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_switch_reconciles_conservative_limits_after_muse_readiness(self):
        switch = (REPO / "switch-model.sh").read_text()
        self.assertIn('if MUSE_WINDOW="$(muse_client_window)"; then', switch)
        self.assertIn('MUSE_WINDOW=32768', switch)
        self.assertIn('muse_wait_for_client_reconcile', switch)
        self.assertNotIn('muse_schedule_client_reconcile', switch)
        self.assertNotIn('setsid bash -c', switch)
        self.assertIn('MUSE_WINDOW="$(muse_client_window ready)"', switch)
        reconcile = switch.split("muse_update_clients(){", 1)[1].split("\nmuse_wait_for_client_reconcile(){", 1)[0]
        self.assertIn('select_model="${2:-1}"', reconcile)
        self.assertIn('restart_agent="${3:-1}"', reconcile)
        self.assertIn('if [ "$restart_agent" -eq 1 ]; then', reconcile)

        start = switch.index("muse_wait_for_client_reconcile(){")
        end = switch.index('\nif [ "$CHOICE" = "muse-glimmer" ] || [ "$CHOICE" = "muse-glimmer-derisked" ]; then', start)
        wait_function = switch[start:end]
        with tempfile.TemporaryDirectory(prefix="muse-reconcile-") as directory:
            ready_flag = pathlib.Path(directory) / "ready"
            script = "\n".join((
                "set -euo pipefail",
                "updates=0",
                'MUSE_GLIMMER_UNIT_NAME="muse.service"',
                "systemctl(){ return 0; }",
                f'muse_client_window(){{ if [ -e "{ready_flag}" ]; then echo 1048576; else : > "{ready_flag}"; return 1; fi; }}',
                "muse_update_clients(){ updates=$((updates+1)); [ \"$1\" = 1048576 ] && [ \"$2\" = 0 ] && [ \"$3\" = 0 ]; }",
                "sleep(){ :; }",
                wait_function,
                "muse_wait_for_client_reconcile",
                'printf "updates:%s\\n" "$updates"',
            ))
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("updates:1", result.stdout)
            self.assertIn("selection and compaction preferences were left unchanged", result.stdout)

            timed_out = script.replace(
                f'muse_client_window(){{ if [ -e "{ready_flag}" ]; then echo 1048576; else : > "{ready_flag}"; return 1; fi; }}',
                'muse_client_window(){ return 1; }',
            )
            result = subprocess.run(["bash", "-c", timed_out], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ERROR: Muse did not become ready within five minutes", result.stderr)

            inactive = script.replace(
                "systemctl(){ return 0; }",
                'systemctl(){ service_checks=$((service_checks+1)); [ "$service_checks" -ge 2 ]; }',
            ).replace("updates=0", "updates=0; service_checks=0")
            result = subprocess.run(["bash", "-c", inactive], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("updates:1", result.stdout)

            stopped = script.replace("systemctl(){ return 0; }", "systemctl(){ return 1; }")
            result = subprocess.run(["bash", "-c", stopped], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ERROR: Muse did not become ready within five minutes", result.stderr)



class TheInstallClientsFollow(unittest.TestCase):
    """install.sh names the Muse entry after the checkpoint the unit serves, and muse_clients_follow renames it once
    the lane's installer put in the unit for the other one (review of #110: a re-run relabelled DERISKED as Meta's)."""

    def follow(self, derisked, choice, oc=1):
        d = pathlib.Path(tempfile.mkdtemp(prefix="muse-follow-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "lanes").mkdir()
        shutil.copy(INSTALLER, d / "lanes/install-muse-glimmer.sh")
        log = d / "switch.log"
        (d / "switch-model.sh").write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
        (d / "switch-model.sh").chmod(0o755)
        path = f"/root/.cache/huggingface/{PINS['MUSE_DERISKED_DIR']}" if derisked else PINS["MUSE_REPO"]
        unit = d / "qwen38-muse-glimmer.service"
        unit.write_text(f"ExecStart=/bin/bash -c 'exec docker run x --model-path {path} --port 30000'\n")
        sh = (REPO / "install.sh").read_text()
        start = sh.index("muse_clients_follow(){")
        fn = sh[start:sh.index("\n}\n", start) + 3]
        r = subprocess.run(["bash", "-c", f'set -eu\n. "{REPO}/lanes/lanes.sh"\nREPO_DIR="{d}"\n'
                            f'MUSE_GLIMMER_UNIT_PATH="{unit}"\nMUSE_GLIMMER_POINT_CHOICE={choice}\nOC_MUSE_GLIMMER={oc}\n'
                            + fn + '\nmuse_clients_follow\necho "NOW=$MUSE_GLIMMER_POINT_CHOICE"\n'],
                           capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout, log.read_text() if log.exists() else ""

    def test_the_entry_follows_a_unit_that_names_the_other_checkpoint(self):
        out, calls = self.follow(derisked=True, choice="muse-glimmer")
        self.assertEqual(calls, "muse-glimmer-derisked --clients\n")
        self.assertIn("NOW=muse-glimmer-derisked", out)
        out, calls = self.follow(derisked=False, choice="muse-glimmer-derisked")
        self.assertEqual(calls, "muse-glimmer --clients\n")

    def test_the_same_checkpoint_or_no_entry_runs_nothing(self):
        self.assertEqual(self.follow(derisked=True, choice="muse-glimmer-derisked")[1], "")
        out, calls = self.follow(derisked=True, choice="muse-glimmer", oc=0)
        self.assertEqual(calls, "")
        self.assertIn("NOW=muse-glimmer-derisked", out)

    def test_install_names_the_entry_by_the_unit_and_follows_after_each_install(self):
        sh = (REPO / "install.sh").read_text()
        self.assertIn('muse_glimmer_target "$MUSE_GLIMMER_UNIT_PATH"', sh)
        self.assertNotIn("--label muse-glimmer ", sh)
        self.assertNotIn("OC_POINT_CHOICE=muse-glimmer;", sh)
        self.assertIn('--label "$MUSE_GLIMMER_POINT_CHOICE"', sh)
        self.assertIn('OC_POINT_CHOICE="$MUSE_GLIMMER_POINT_CHOICE"', sh)
        for head in ('    side_install muse-glimmer "$(side_mode', '      if side_install muse-glimmer "$MUSE_GLIMMER_MODE"'):
            start = sh.index(head)
            near = [ln.strip() for ln in sh[start:start + 900].splitlines()]
            self.assertIn("muse_clients_follow", near, head)


if __name__ == "__main__":
    unittest.main()
