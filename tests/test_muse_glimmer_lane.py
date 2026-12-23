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
        self.assertNotIn("DERISKED", TEXT)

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


class TheServiceInstaller(unittest.TestCase):
    def test_main_installer_refuses_an_unknown_target_before_any_install_step(self):
        install = (REPO / "install.sh").read_text()
        start = install.index('case "$_ENV_MUSE_GLIMMER_TARGET" in')
        block = install[start:install.index("\nesac\n", start) + len("\nesac\n")]
        self.assertLess(start, install.index('\nstep "'))
        for target, accepted in (("", True), ("muse-glimmer", True), ("unverified-finetune", False)):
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
        start = switch.index('  if [ -f "$CONFIG_DIR/opencode.off" ]; then', switch.index('if [ "$CHOICE" = "muse-glimmer" ]; then'))
        end = switch.index('\n  echo "Clients reach it', start)
        block = switch[start:end]
        with tempfile.TemporaryDirectory(prefix="muse-switch-clients-") as directory:
            root = pathlib.Path(directory)
            config = root / ".config/qwen38"
            user = root / ".config/opencode"
            config.mkdir(parents=True)
            user.mkdir(parents=True)
            model = "muse-glimmer-1.5-30b"
            provider = oc_muse_glimmer.provider("http://127.0.0.1:30001/v1", str(config / "api-key"), 24000, 4096, "Muse")
            data = {"model": f"muse-glimmer/{model}", "provider": {"muse-glimmer": provider}}
            (config / "opencode.json").write_text(json.dumps(data))
            user_file = user / "opencode.jsonc"
            user_file.write_text("// keep this comment\n" + json.dumps(data))
            script = '\n'.join(("set -euo pipefail", "systemctl(){ return 1; }",
                                "muse_client_window(){ echo 1048576; }", block))
            env = dict(os.environ, HOME=directory, CONFIG_DIR=str(config), REPO_DIR=str(REPO),
                       OC_USER_CFG=str(user_file))
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(user_file.read_text().startswith("// keep this comment"))
            for path in (config / "opencode.json", user_file):
                text = path.read_text().removeprefix("// keep this comment\n")
                limits = json.loads(text)["provider"]["muse-glimmer"]["models"][model]["limit"]
                self.assertEqual(limits, {"context": 877000, "input": 877000, "output": 4096})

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
            unit.write_text("ExecStart=engine --context-length 1048576\n")
            with mock.patch.object(oc_fit_limits, "MUSE_GLIMMER_UNIT", unit):
                cap = oc_fit_limits.cap_for("muse-glimmer-1.5-30b", 1048576)
                self.assertEqual(cap, (877000, 4096))
                context, output = oc_fit_limits.fit(1064960, window=1048576, cap=cap)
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
            for active, response, expected in (("0", '{"context_length":32768}', "32768"),
                                               ("0", '{"context_length":1048576}', "1048576"),
                                               ("0", "unavailable", "32768"),
                                               ("1", "", "1048576")):
                with self.subTest(active=active, response=response):
                    env = {"PATH": "/usr/bin:/bin", "CONFIG_DIR": directory,
                           "MUSE_GLIMMER_UNIT": str(unit), "MUSE_GLIMMER_UNIT_NAME": "muse.service",
                           "ACTIVE": active, "RESPONSE": response}
                    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                            env=env, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)


if __name__ == "__main__":
    unittest.main()
