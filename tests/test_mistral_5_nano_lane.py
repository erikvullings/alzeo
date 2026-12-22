"""Nano's installer and switch against disposable units and clients. No live engine."""

import hashlib
import json
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME = "mistral-5-nano"
UNIT = "qwen38-mistral-5-nano.service"
INSTALL = "lanes/install-mistral-5-nano.sh"
DOCKER = r"""
printf 'docker %s\n' "$*" >>"$LOG"
case "$*" in
  info*) echo "$HOME";;
  image\ inspect*io.alzeo.nano.build*) printf '%s\n' "$BUILD";;
  build*)
    cmp -s - "$RECIPE" || exit 78
    ;;
  image\ inspect\ ghcr.io/*|image\ inspect\ qwen38-pinned:*) echo package;;
  image\ inspect*) [ "$IMAGE_PRESENT" = yes ];;
  run*) [ "$FETCH" = yes ];;
  *) exit 83;;
esac
"""


class NanoBox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="alzeo-nano-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "home"
        self.units = self.root / "units"
        self.units.mkdir()
        self.unit = self.units / UNIT
        self.config = self.home / ".config/qwen38"
        self.config.mkdir(parents=True)
        self.key = self.config / "api-key"
        self.key.write_text("test-only\n")
        self.bindir = self.root / "bin"
        self.bindir.mkdir()
        self.log = self.root / "calls"
        self.repo = self.root / "repo"
        self.repo.mkdir()
        for d in ("clients", "lanes", "images", "servers", "systemd"):
            (self.repo / d).symlink_to(REPO / d, target_is_directory=True)
        (self.repo / "install.sh").symlink_to(REPO / "install.sh")
        script = (REPO / "switch-model.sh").read_text()
        (self.repo / "switch-model.sh").write_text(script.replace("/etc/systemd/system", str(self.units)))
        package = re.search(r'^MISTRAL_5_NANO_IMAGE="([^"]+)"', (REPO / INSTALL).read_text(), re.MULTILINE)[1]
        recipe = (REPO / "images/nano-gb10/Dockerfile").read_bytes()
        self.build = hashlib.sha256((package + "\n").encode() + recipe).hexdigest()
        self.env = {
            "PATH": f"{self.bindir}:/usr/bin:/bin", "HOME": str(self.home),
            "LANES_UNIT_DIR": str(self.units), "LOG": str(self.log), "BUILD": self.build,
            "IMAGE_PRESENT": "yes", "FETCH": "yes", "ALLOW_ROOT": "1",
            "QWEN38_MEMORY_CLASS": "128",
            "RECIPE": str(REPO / "images/nano-gb10/Dockerfile"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.fake("sudo", 'echo "sudo $*" >>"$LOG"\nexit 89')
        self.fake("systemctl", 'echo "systemctl $*" >>"$LOG"\nexit 1')
        self.fake("nvidia-smi", "exit 83")
        self.fake("docker", DOCKER)
        self.fake("uname", "echo aarch64")
        self.fake("df", r'''case "$*" in
  *-B1*) printf 'Avail\n%s\n' "${DISK_FREE:-1099511627776}" ;;
  *) printf 'Avail\n1000G\n' ;;
esac''')
        self.fake("id", 'case "$1" in -Gn) echo "users docker";; *) exec /usr/bin/id "$@";; esac')
        self.render()

    def fake(self, name, program):
        item = self.bindir / name
        item.write_text("#!/bin/sh\n" + program + "\n")
        item.chmod(0o755)

    def invoke(self, *args, ok=True):
        self.log.write_text("")
        r = subprocess.run(["bash", *args], cwd=self.repo, env=self.env, text=True, check=False,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(ok, r.returncode == 0, (args, r.stdout[-1200:]))
        self.output = r.stdout
        self.assertNotIn("test-only", r.stdout)
        return self.log.read_text()

    def render(self):
        log = self.invoke(INSTALL, "--stage", str(self.unit))
        self.assertNotIn("sudo ", log)
        self.assertNotIn("docker run", log)

    def test_load_distinguishes_the_gpu_conflict_from_cpu_memory_advice(self):
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
[ "$*" = "systemctl daemon-reload" ]''')
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
case "$*" in
  "is-active --quiet qwen38-"*) case "$3" in
      qwen38-ocr.service|qwen38-speech.service|qwen38-embed.service|qwen38-clipstral.service) exit 0 ;;
  esac ;;
esac
exit 1''')
        (self.config / "opencode.off").touch()
        log = self.invoke("switch-model.sh", "mistral-5-nano", "--nano-load", "1m", "dedicated")
        self.assertIn("Stop OCR before starting Nano", self.output)
        self.assertIn("sudo systemctl stop qwen38-ocr.service", self.output)
        self.assertIn("Stop Clipstral before starting Nano", self.output)
        self.assertIn("sudo systemctl stop qwen38-clipstral.service", self.output)
        self.assertNotIn("qwen38-clipstral.service runs on the CPU", self.output)
        for service in ("speech", "embed"):
            self.assertIn(f"qwen38-{service}.service runs on the CPU and uses shared memory", self.output)
        self.assertNotIn("Stop the extra service first", self.output)
        self.assertNotRegex(log, r"sudo systemctl (?:enable|disable|start|stop) ")

    def test_nano_stops_before_pulling_on_an_unknown_or_small_machine(self):
        for size in ("64", "", "bogus"):
            with self.subTest(size=size):
                self.env["QWEN38_MEMORY_CLASS"] = size
                self.env["QWEN38_MEMINFO"] = str(self.root / "no-meminfo")
                log = self.invoke(INSTALL, "--fetch", ok=False)
                self.assertIn("not a memory class" if size == "bogus" else "128 GB", self.output)
                self.assertNotIn("docker run", log)
                self.assertNotIn("docker pull", log)

    def test_nano_client_selection_reports_a_global_prompt_limit_even_without_opencode(self):
        self.fake("systemctl", '''case "$*" in
  *"show"*"qwen38-keepalive.service"*"Environment"*)
    echo "Environment=QWEN38_UPSTREAM_API_KEY=test-only FLASH_PROMPT_CEILING_TOKENS=32000 PROMPT_CEILING_TOKENS=$GLOBAL" ;;
  *) exit 1 ;;
esac''')
        for disabled in (True, False):
            with self.subTest(disabled=disabled):
                off = self.config / "opencode.off"
                if disabled:
                    off.touch()
                else:
                    off.unlink()
                for cap, warn in ((0, False), (250000, True), (1048576, False)):
                    self.env["GLOBAL"] = str(cap)
                    self.invoke("switch-model.sh", NAME, "--clients")
                    self.assertEqual("PROMPT_CEILING_TOKENS=" in self.output, warn, self.output)
                    if warn:
                        for item in ("250000", "128K", "OpenCode", "pi", "claude-local"):
                            self.assertIn(item, self.output)

    def test_nano_endpoint_must_reach_the_installed_proxy(self):
        for addr in ("127.0.0.1", "0.0.0.0"):
            self.env["ENGINE_BIND"] = addr
            self.env["MISTRAL_5_NANO_PORT"] = "65535"
            self.render()
            self.assertIn(f"--host {addr} --port 65535 ", self.unit.read_text())
        self.env["ENGINE_BIND"] = "192.0.2.1"
        self.invoke(INSTALL, "--switch-stage", ok=False)
        self.env["ENGINE_BIND"] = "127.0.0.1"
        (self.units / "qwen38-keepalive.service").write_text("Environment=UPSTREAM=http://127.0.0.1:31000\n")
        log = self.invoke(INSTALL, "--fetch", ok=False)
        self.assertIn("31000", self.output)
        self.assertNotIn("docker run", log)
        self.env.pop("MISTRAL_5_NANO_PORT")
        self.render()
        self.assertIn("--port 31000 ", self.unit.read_text())

    def test_invalid_endpoint_or_cache_never_starts_preparation(self):
        for name, value in (("MISTRAL_5_NANO_HF_CACHE", "volume"), ("MISTRAL_5_NANO_HF_CACHE", "/x y"),
                            ("MISTRAL_5_NANO_HF_CACHE", "/__REV__"), ("ENGINE_BIND", "999.1.1.1"),
                            ("MISTRAL_5_NANO_PORT", "65536"), ("MISTRAL_5_NANO_PORT", "0")):
            with self.subTest(name=name, value=value):
                self.env[name] = value
                log = self.invoke(INSTALL, "--fetch", ok=False)
                self.env.pop(name)
                self.assertNotRegex(log, r"docker (build|pull|run)")

    def test_nano_counts_disk_room_in_bytes_including_the_reserve(self):
        for mode, image_present, limit in (("--prepare", "no", 32 * 2**30),
                                           ("--fetch", "yes", 63_329_287_345 + 10**9)):
            self.env["IMAGE_PRESENT"] = image_present
            self.env["DISK_FREE"] = str(limit - 1)
            log = self.invoke(INSTALL, mode, ok=False)
            self.assertIn("free", self.output)
            self.assertNotRegex(log, r"docker (build|pull|run)")
            self.env["DISK_FREE"] = str(limit)
            self.invoke(INSTALL, mode)

    def test_nano_cleanup_is_limited_to_replaced_builds(self):
        old = "qwen38-mistral-5-nano:" + "1" * 24
        pending = self.config / "pending" / UNIT
        pending.parent.mkdir()
        self.env["OLD"] = old
        self.fake("docker", DOCKER.replace('  info*)', r'''  images*--no-trunc*) exit 0 ;;
  images*) echo "$OLD"; echo "qwen38-mistral-5-nano:mine"; echo "qwen38-mistral-5-nano:$(printf %s "$BUILD" | cut -c1-24)" ;;
  image\ inspect*io.alzeo.nano.build*"$OLD") printf '%064d' 0 | tr 0 1 ;;
  ps*) echo "${CONTAINER_ID:-}" ;;
  rmi*) [ "$2" = "$OLD" ] ;;
  info*)'''))
        self.env["CONTAINER_ID"] = "in-use"
        self.assertNotIn("docker rmi", self.invoke(INSTALL, "--prepare"))
        self.env.pop("CONTAINER_ID")
        pending.write_text("ExecStart=docker run " + old + "\n")
        self.assertNotIn("docker rmi", self.invoke(INSTALL, "--prepare"))
        pending.unlink()
        (self.config / "library-keep").write_text(old + "\n")
        self.assertNotIn("docker rmi", self.invoke(INSTALL, "--prepare"))
        (self.config / "library-keep").unlink()
        log = self.invoke(INSTALL, "--prepare")
        self.assertEqual([x for x in log.splitlines() if x.startswith("docker rmi")], ["docker rmi " + old], log)
        self.unit.write_text("ExecStart=docker run " + old + "\n")
        self.assertNotIn("docker rmi", self.invoke(INSTALL, "--prepare"))

    def test_nano_uninstall_clears_its_own_staging_and_keeps_other_units(self):
        self.unit.unlink()
        (self.config / "opencode.off").touch()
        pending = self.config / "pending" / UNIT
        pending.parent.mkdir()
        other = pending.parent / "qwen38-sglang.service"
        other.write_text("keep")
        ours = [pending, Path(str(pending) + ".base"), Path(str(pending) + ".needs"),
                self.config / (UNIT + ".switch-stage"), self.config / "nano-client-on-start",
                self.config / ".nano-web-restart"]
        for p in ours:
            p.write_text("leftover")
        self.fake("docker", DOCKER.replace("  info*)", "  images*|rm*) exit 0 ;;\n  info*)"))
        for _ in range(2):
            self.invoke(INSTALL, "--uninstall")
            self.assertFalse(any(p.exists() for p in ours))
            self.assertEqual(other.read_text(), "keep")

    def test_assemble_only_sends_the_recipe_on_stdin(self):
        self.env["IMAGE_PRESENT"] = "no"
        log = self.invoke(INSTALL, "--prepare")
        self.assertIn("docker build --platform linux/arm64", log)
        self.assertIn(f"-t qwen38-mistral-5-nano:{self.build[:24]} -\n", log)
        self.assertNotIn("docker run", log)

    def test_cache_name_with_underscores_and_unsafe_template_fields(self):
        cache = self.home / "scratch___v" / "__my_data__"
        self.env["MISTRAL_5_NANO_HF_CACHE"] = str(cache)
        self.render()
        before = self.unit.read_bytes()
        self.assertIn(str(cache).encode(), before)
        for part in ("__REV__", "with%specifier", "cash$dollar", "bad&path", "line\nbreak", "a,b"):
            self.env["MISTRAL_5_NANO_HF_CACHE"] = str(cache / part)
            self.invoke(INSTALL, "--stage", str(self.unit), ok=False)
            self.assertEqual(self.unit.read_bytes(), before)

    def test_skip_nano_proof_before_stopping_generation_for_an_active_ocr(self):
        text = (REPO / "install.sh").read_text()
        start = text.index('    if [ "$PROVE_OCR" -eq 1 ]; then')
        tail = text.index("    if [ $((PROVE_SECOND +", start)
        self.assertIn('sudo systemctl stop "$UNIT_NAME"', text[tail:tail + 1200])
        script = ('set -euo pipefail\nPROVE_OCR=0\nPROVE_MISTRAL_5_NANO=1\nMISTRAL_5_NANO_STATE=installed\n'
                  + text[start:tail] + 'echo "$PROVE_MISTRAL_5_NANO $MISTRAL_5_NANO_STATE"')
        self.fake("systemctl", '''echo LoadState=loaded
echo "ActiveState=$STATE"
echo ExecStart=qwen38-mistral-5-nano''')
        for state, result in (("active", "0 unproved"), ("activating", "0 unproved"), ("inactive", "1 installed")):
            got = subprocess.run(["bash", "-c", script], env=dict(self.env, REPO_DIR=str(self.repo), STATE=state),
                                 text=True, capture_output=True, check=True, timeout=5)
            self.assertEqual(got.stdout.strip(), result)

    def test_refuse_an_active_ocr_lane_before_warmup_or_inference(self):
        unit = self.unit.read_text()
        start = unit.split("ExecStart=/bin/bash -c '", 1)[1]
        head = start.split('files="$$(', 1)[0].replace("\\\n", " ").replace("$$", "$")
        for other in ("ocr", "clipstral"):
            self.assertIn(f"Before=qwen38-{other}.service", unit.split("[Service]")[0])
        self.assertIn("Type=notify\nNotifyAccess=all", unit)
        self.assertLess(start.index("nano-preflight.sh --mounts"), start.index("systemd-notify --ready"))
        self.assertLess(start.index("systemd-notify --ready"), start.index("/usr/bin/docker run"))
        self.assertIn("RestartPreventExitStatus=78", unit)
        self.assertIn("docker run --pull=never ", start)
        self.assertIn(self.build, head)
        self.invoke(INSTALL, "--switch-stage")
        check = self.config / "nano-preflight.sh"
        self.assertEqual(check.read_bytes(), (REPO / "servers/nano-preflight.sh").read_bytes())
        self.fake("systemctl", '''[ "$1" = show ] || exit 1
case "$*" in *qwen38-clipstral.service)
  LOAD=$CLIP_LOAD STATE=$CLIP_STATE EXEC=$CLIP_EXEC ;;
esac
printf 'LoadState=%s\\nActiveState=%s\\nExecStart=%s\\n' "$LOAD" "$STATE" "$EXEC"
''')
        self.fake("docker", '''case "$*" in
  "image inspect "*io.alzeo.nano.build*" qwen38-mistral-5-nano:$SHORT") echo "$LABEL";;
  *) exit 88 ;;
esac''')
        current = (REPO / "systemd/qwen38-ocr.service.template").read_text().split("ExecStart=", 1)[1]
        current = current.replace("\\\n", " ").split("\n", 1)[0]  # systemctl show returns one line
        self.assertIn("qwen38-mistral-5-nano", current)
        older = current.replace("qwen38-mistral-5-nano", "other")
        clip = (REPO / "systemd/qwen38-clipstral.service.template").read_text().split("ExecStart=", 1)[1]
        clip = clip.replace("\\\n", " ").split("\n", 1)[0]
        self.assertIn("qwen38-mistral-5-nano", clip)
        env = dict(self.env, LOAD="loaded", STATE="inactive", EXEC=current, SHORT=self.build[:24], LABEL=self.build,
                   CLIP_LOAD="loaded", CLIP_STATE="inactive", CLIP_EXEC=clip)

        def run(expected, **settings):
            got = subprocess.run(["bash", "-c", head + "exit 0"], env={**env, **settings},
                                 capture_output=True, text=True, check=False, timeout=5)
            self.assertEqual(got.returncode, 78 if expected else 0, got.stderr)
            if expected:
                self.assertIn(expected, got.stderr)

        for state in ("active", "activating", "reloading", "deactivating", "", "failed", "inactive"):
            with self.subTest(state=state):
                run("" if state in ("failed", "inactive") else UNIT + " lacks room", STATE=state)
                run("" if state in ("failed", "inactive") else UNIT + " lacks room", CLIP_STATE=state)
        run("install-ocr.sh --units-only", EXEC=older)
        run("install-clipstral.sh --units-only", CLIP_EXEC=older)
        run("", CLIP_LOAD="not-found", CLIP_EXEC="")
        run("", CLIP_LOAD="masked", CLIP_EXEC="")
        run("", LOAD="not-found", EXEC="")
        run("", LOAD="masked", EXEC="")
        run("prepare-lane.sh mistral-5-nano", LABEL="")
        run("prepare-lane.sh mistral-5-nano", LABEL=self.build[:24] + "0" * 40)
        self.fake("systemctl", "exit 1")
        run("qwen38-ocr.service")

    def test_request_serialization_diagnostics_do_not_repeat_content(self):
        docker = self.unit.read_text().replace("\\\n", " ").split("/usr/bin/docker run ", 1)[1]
        args = shlex.split(docker.split("|| {", 1)[0])
        self.assertNotIn("--enable-log-requests", args)
        self.assertNotIn("--enable-log-outputs", args)
        policy, = [a for i, a in enumerate(args) if args[i - 1] == "-e" and a.startswith("PYTHONWARNINGS=")]
        self.assertEqual(policy, "PYTHONWARNINGS=ignore:Pydantic serializer warnings:UserWarning")
        source = ("import warnings\n"
                  "warnings.warn('Pydantic serializer warnings:\\n  input_value=TEST_MARKER', UserWarning)\n"
                  "warnings.warn('Other warning', UserWarning)\n")
        result = subprocess.run(["python3", "-BS", "-c", source], capture_output=True, check=True, timeout=5,
                                text=True, env={"PATH": "/usr/bin:/bin", "PYTHONWARNINGS": policy.split("=", 1)[1]})
        self.assertNotIn("TEST_MARKER", result.stderr)
        self.assertIn("Other warning", result.stderr)

    def test_isolated_warmup_and_auth(self):
        unit = self.unit.read_text()
        self.assertNotRegex(unit, r"__[A-Z_]+__")
        self.assertIn("nano-warmup.py", unit)
        self.assertIn("--middleware vllm_engine_auth.RequireKey", unit)
        self.assertIn("--allowed-media-domains media.invalid", unit)
        self.assertIn("nano-preflight.sh --mounts", unit)
        self.assertIn('"$${mounts[@]}"', unit)
        self.assertNotIn("target=/checkpoint,readonly", unit)
        self.assertIn("--max-model-len 1048576", unit)
        self.assertIn("--max-num-seqs 32", unit)
        self.assertIn("--override-generation-config.min_p=0.005", unit)
        self.assertIn("--override-generation-config.temperature=1.0", unit)
        self.assertIn("--override-generation-config.top_p=1.0", unit)
        self.assertIn("--prefix-match-unit 64", unit)
        self.assertIn("--enable-mamba-shared-prefix-checkpoint", unit)
        self.assertNotIn("test-only", unit)
        self.assertNotIn("--enable-scale-out", unit)
        self.assertNotIn("--trust-remote-code", unit)
        self.assertNotIn("--api-key ", unit)
        self.assertFalse((self.config / "nano-warmup.py").exists())
        self.invoke(INSTALL, "--switch-stage")
        self.assertEqual(unit, (self.config / (UNIT + ".switch-stage")).read_text())
        for dest, src in (("nano-warmup.py", "servers/nano-warmup.py"),
                          ("nano-prefix.py", "servers/nano-prefix.py"),
                          ("nano-claude-local.py", "clients/claude-local.py"),
                          ("vllm-auth/vllm_engine_auth.py", "servers/vllm_engine_auth.py")):
            self.assertEqual((self.config / dest).read_bytes(), (REPO / src).read_bytes())

    def test_waiting_cache_is_used_for_verification_and_switch_only_while_current(self):
        cache_a = self.home / "a"
        cache_b = self.home / "b"
        self.env["MISTRAL_5_NANO_HF_CACHE"] = str(cache_a)
        self.render()
        pending = self.config / "pending" / UNIT
        pending.parent.mkdir()
        pending.write_text(self.unit.read_text().replace(str(cache_a), str(cache_b)))
        (pending.parent / (UNIT + ".base")).write_text(hashlib.sha256(self.unit.read_bytes()).hexdigest() + "\n")
        self.env.pop("MISTRAL_5_NANO_HF_CACHE")
        for expected in (cache_b, cache_a):
            log = self.invoke(INSTALL, "--fetch")
            self.assertIn(f"{expected}:/hf", log)
            self.invoke(INSTALL, "--switch-stage")
            stage = self.config / (UNIT + ".switch-stage")
            self.assertIn(f"Environment=HF_HOME={expected}\n", stage.read_text())
            self.assertTrue(pending.exists())
            self.unit.write_text(self.unit.read_text() + "# a later switch\n")

    def test_nano_normalizes_the_mount_without_resolving_symlinks(self):
        root = self.home / "pinned"
        root.symlink_to(self.home)
        self.env["MISTRAL_5_NANO_HF_CACHE"] = f"{self.home}//pinned///"
        self.render()
        text = self.unit.read_text()
        self.assertIn(f"Environment=HF_HOME={root}\n", text)
        self.assertIn(f"--mounts {root} ", text)

    def test_snapshot_estimate_and_offline_verification(self):
        cache = self.home / "pinned"
        self.env["MISTRAL_5_NANO_HF_CACHE"] = str(cache)
        repo = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
        revision = re.search(r'^MISTRAL_5_NANO_REV="([a-f0-9]{40})"', (REPO / INSTALL).read_text(), re.MULTILINE)[1]
        snapshot = repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        blobs = repo / "blobs"
        blobs.mkdir()
        with (blobs / "unrelated").open("wb") as f:
            f.truncate(64_000_000_000)
        self.invoke(INSTALL, "--fetch")
        self.assertIn("checkpoint about 64 GB to download", self.output)
        files = {"LICENSE.md": 3010, "params.json": 3908, "tekken.json": 33_528_416,
                 "consolidated.safetensors.index.json": 5_169_469}
        sizes = (19_998_636_842, 19_978_548_978, 19_998_712_196, 3_314_684_526)
        files.update({f"consolidated-{i:05d}-of-00004.safetensors": size for i, size in enumerate(sizes, 1)})
        for name, size in files.items():
            with (blobs / name).open("wb") as f:
                f.truncate(size)
            (snapshot / name).symlink_to(blobs / name)
        log = self.invoke(INSTALL, "--fetch")
        self.assertIn("checkpoint already cached", self.output)
        self.assertEqual(log.count("--sha256 "), 8)
        # A Spark can share blobs between repositories, or use absolute file
        # symlinks. The download check and inference must see the same files.
        shared = cache / "hub/blobs/12/1234"
        shared.parent.mkdir(parents=True)
        (blobs / "params.json").rename(shared)
        (blobs / "params.json").symlink_to("../../blobs/12/1234")
        (snapshot / "params.json").unlink()
        (snapshot / "params.json").symlink_to("../../blobs/params.json")
        log = self.invoke(INSTALL, "--fetch")
        self.assertIn("--network none", log)
        self.assertIn("--pull=never", log)
        self.assertIn("--cached-only", log)
        self.assertIn("--init", log)
        self.assertNotIn(f"{cache}:/hf", log)
        self.assertEqual(log.count("--mount=type=bind"), 8)
        out = subprocess.run(["bash", "servers/nano-preflight.sh", "--mounts", str(cache), revision, "/checkpoint"],
                             env=self.env, cwd=self.repo, text=True, capture_output=True, check=True, timeout=5)
        mounts = out.stdout.split()
        self.assertEqual(len(mounts), 8)
        for name in files:
            source = (snapshot / name).resolve(strict=True)
            self.assertIn(f"--mount=type=bind,source={source},target=/checkpoint/snapshots/{revision}/{name},readonly",
                          mounts)
            self.assertIn(f"--mount=type=bind,source={source},target=/hf/hub/{repo.name}/snapshots/{revision}/{name},readonly", log)
        self.assertNotIn("unrelated", out.stdout)
        with shared.open("r+b") as f:
            f.truncate(3907)
        out = subprocess.run(["bash", "servers/nano-preflight.sh", "--mounts", str(cache), revision, "/checkpoint"],
                             env=self.env, cwd=self.repo, text=True, capture_output=True, timeout=5)
        self.assertEqual(out.returncode, 78)
        self.assertIn("params.json", out.stderr)
        self.invoke(INSTALL, "--fetch", ok=False)
        self.assertIn("params.json", self.output)
        self.assertEqual(shared.stat().st_size, 3907)
        with shared.open("r+b") as f:
            f.truncate(3908)
        # A valid-looking file outside the two blob roots must not be bound.
        outside = self.home / "outside"
        shared.rename(outside)
        shared.symlink_to(outside)
        log = self.invoke(INSTALL, "--fetch", ok=False)
        self.assertNotIn("docker run", log)
        shared.unlink()
        outside.rename(shared)
        (blobs / "consolidated-00004-of-00004.safetensors").unlink()
        self.invoke(INSTALL, "--fetch")
        self.assertIn("checkpoint about 4 GB to download", self.output)
        (blobs / "consolidated-00002-of-00004.safetensors").write_bytes(b"partial")
        log = self.invoke(INSTALL, "--fetch", ok=False)
        self.assertIn("checkpoint about 24 GB to download", self.output)
        self.assertIn("damaged Nano snapshot", self.output)
        self.assertNotIn("docker run", log)

    def test_windows_and_memory_are_independent_and_survive_rendering(self):
        for key, tokens, compact in (("128k", 131072, "0.615"), ("256k", 262144, "0.62"),
                                     ("512k", 524288, "0.635"), ("1m", 1048576, "0.66")):
            for profile, gmu in (("compact", compact), ("shared", "0.74"), ("dedicated", "0.82")):
                with self.subTest(key=key, budget=profile):
                    self.invoke(INSTALL, "--stage", str(self.unit), "--profile", key, profile)
                    text = self.unit.read_text()
                    self.assertIn(f"--max-model-len {tokens} --gpu-memory-utilization {gmu} ", text)
                    self.assertIn(f"Environment=ALZ_NANO_WINDOW={tokens}\n", text)
                    self.render()
                    self.assertEqual(self.unit.read_text(), text)

    def test_unknown_sizes_and_profiles_fail_before_fetch_or_privilege(self):
        for args in (("stock", "128k", "compact"), (NAME, "131072", "compact"), (NAME, "2m", "shared"),
                     (NAME, "128k", "0.8"), (NAME, "1m", "shared", "extra"), (NAME, "256k")):
            with self.subTest(args=args):
                log = self.invoke("switch-model.sh", args[0], "--nano-load", *args[1:], ok=False)
                self.assertNotIn("sudo ", log)
                self.assertNotIn("docker run", log)
        self.unit.write_text(self.unit.read_text() + "\n--max-model-len 999999999\n")
        before = self.unit.read_bytes()
        self.invoke(INSTALL, "--stage", str(self.unit), ok=False)
        self.assertEqual(self.unit.read_bytes(), before)

    def test_real_switch_script_updates_all_windows_and_resets_the_buffer(self):
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$1" in
  install) [ "$5" = "$LANES_UNIT_DIR/qwen38-mistral-5-nano.service" ] || exit 81
           shift; exec /usr/bin/install "$@" ;;
  systemctl) [ "$2" = daemon-reload ] || [ "$2" = restart ] || exit 82 ;;
  *) exit 83 ;;
esac''')
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
[ "$*" = "is-active --quiet opencode-web.service" ]''')
        config = self.config / "opencode.json"
        config.write_text(json.dumps({"provider": {"qwen38": {}}, "model": "qwen38/qwen3.8-27b"}))
        (self.config / "opencode.major").write_text("2\n")
        for size, ctx, threshold, answer in (("128k", 129000, 119808, 32000), ("256k", 259000, 247808, 64000),
                                             ("512k", 519000, 505808, 64000), ("1m", 1038000, 1019808, 64000),
                                             ("128k", 129000, 119808, 32000)):
            with self.subTest(size=size):
                log = self.invoke("switch-model.sh", NAME, "--nano-load", size, "shared")
                self.assertIn("sudo systemctl restart opencode-web.service", log)
                self.assertNotRegex(log, r"sudo systemctl (?:enable|disable|start|stop) ")
                doc = json.loads(config.read_text())
                self.assertEqual(doc["model"], f"{NAME}/{NAME}")
                item = doc["provider"][NAME]["models"][NAME]
                self.assertIn(f"(local, {size.upper()})", item["name"])
                lim = item["limit"]
                self.assertEqual(lim, {"context": ctx, "input": ctx - 1000, "output": answer})
                self.assertEqual(lim["input"] - doc["compaction"]["buffer"], threshold)
                self.assertGreaterEqual(int(ctx * .99) - threshold, 7800)
                self.assertTrue(doc["compaction"]["background"])
        subprocess.run(["python3", "-IB", "clients/oc-point-default.py", str(config), "27b", "stock", "262144"],
                       cwd=self.repo, env={**self.env, "OC_MAJOR": "2"}, check=True, stdout=subprocess.PIPE)
        self.assertNotIn("buffer", json.loads(config.read_text())["compaction"])
        self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_custom_buffer_and_other_defaults_are_not_taken_over(self):
        config = self.config / "opencode.json"
        (self.config / "opencode.major").write_text("2\n")
        for active, buffer in (("other/remote", None), ("qwen38/qwen3.8-27b", 8192), ("qwen38/qwen3.8-27b", "8%")):
            doc = {"model": active, "provider": {"qwen38": {}, "other": {}}, "compaction": {}}
            if buffer is not None:
                doc["compaction"]["buffer"] = buffer
            config.write_text(json.dumps(doc))
            self.invoke("switch-model.sh", NAME, "--select")
            saved = json.loads(config.read_text())
            self.assertEqual(saved["compaction"].get("buffer"), buffer)
            if active == "other/remote":
                self.assertEqual(saved["model"], active)
            self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_select_leaves_global_compaction_with_the_personal_default(self):
        target = self.home / ".config/opencode/opencode.json"
        target.parent.mkdir()
        for major, model, settings in (
            ("1", "other/remote", {"prune": True, "preserve_recent_tokens": 12288}),
            ("2", "other/remote", {"keep": {"tokens": 12288}, "background": False, "buffer": 7777}),
            ("2", {"providerID": "other", "model": "remote"}, {"auto": False, "background": False}),
            ("2", "other/remote", None),
        ):
            with self.subTest(major=major, model=model, settings=settings):
                (self.config / "opencode.major").write_text(major + "\n")
                doc = {"model": model, "provider": {"qwen38": {}, "other": {}}}
                if settings is not None:
                    doc["compaction"] = settings
                target.write_text(json.dumps(doc))
                self.invoke("switch-model.sh", NAME, "--select")
                saved = json.loads(target.read_text())
                self.assertIn(NAME, saved["provider"])
                del saved["provider"][NAME]
                self.assertEqual(saved, doc)
                self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_json_and_jsonc_share_one_compaction_block_and_default(self):
        (self.config / "opencode.major").write_text("2\n")
        path = self.home / ".config/opencode/opencode.json"
        path.parent.mkdir()
        peer = path.with_suffix(".jsonc")
        for owns_choice in (path, peer):
            with self.subTest(choice=owns_choice.name):
                original = {}
                for p in (path, peer):
                    doc = {"provider": {"qwen38": {}}, "compaction": {"background": False}}
                    if p == owns_choice:
                        doc.update(model="other/remote", provider={"other": {}, "qwen38": {}})
                    original[p] = doc
                    p.write_text(("// preferences\n" if p == peer else "") + json.dumps(doc))
                self.invoke("switch-model.sh", NAME, "--select")
                for p in (path, peer):
                    saved = json.loads(p.read_text().removeprefix("// preferences\n"))
                    self.assertIn(NAME, saved["provider"])
                    del saved["provider"][NAME]
                    self.assertEqual(saved, original[p])
                self.assertTrue(peer.read_text().startswith("// preferences\n"))
                self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_legacy_config_exclusions_apply_to_opencode_1_only(self):
        target = self.home / ".config/opencode/opencode.json"
        target.parent.mkdir()
        legacy = target.with_name("config.json")
        original = json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}})
        rules = json.dumps({"disabled_providers": [NAME], "model": "other/remote"})
        legacy.write_text(rules)
        for major in ("1", "2"):
            with self.subTest(major=major):
                (self.config / "opencode.major").write_text(major + "\n")
                target.write_text(original)
                self.invoke("switch-model.sh", NAME, "--select")
                if major == "1":
                    self.assertEqual(target.read_text(), original)
                else:
                    self.assertEqual(json.loads(target.read_text())["model"], f"{NAME}/{NAME}")
                self.assertEqual(legacy.read_text(), rules)

    def test_opencode_2_native_nano_provider_is_personal(self):
        (self.config / "opencode.major").write_text("2\n")
        target = self.home / ".config/opencode/opencode.json"
        target.parent.mkdir()
        native = {"providers": {NAME: {"name": "Mine", "package": "aisdk:@ai-sdk/openai-compatible",
                                      "settings": {"baseURL": "https://example.invalid/v1"}}}}
        for separate in (False, True):
            with self.subTest(separate=separate):
                doc = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}
                if not separate:
                    doc.update(native)
                target.write_text(json.dumps(doc))
                peer = target.with_suffix(".jsonc")
                side = "// overlay\n" + json.dumps(native if separate else {})
                peer.write_text(side)
                self.invoke("switch-model.sh", NAME, "--select")
                self.assertEqual(target.read_text(), json.dumps(doc))
                self.assertEqual(peer.read_text(), side)
                self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_fresh_install_registers_a_staged_nano_without_changing_the_default(self):
        install = (REPO / "install.sh").read_text()
        start = install.index('nano_clients_follow(){')
        body = install[start:install.index("\n}\n", start) + 3]
        config = self.config / "opencode.json"
        script = ('set -euo pipefail\n' + body + 'nano_clients_follow\n')
        env = dict(self.env, REPO_DIR=str(self.repo), MISTRAL_5_NANO_UNIT_PATH=str(self.unit), OC_MISTRAL_5_NANO="0")
        subprocess.run(["bash", "-c", script], env=dict(env, OPENCODE="0"), check=True, timeout=10)
        self.assertFalse(config.exists())
        for major in ("1", "2"):
            with self.subTest(major=major):
                (self.config / "opencode.major").write_text(major + "\n")
                other = {"options": {"baseURL": "http://127.0.0.1:30001/v1", "apiKey": "{file:" + str(self.key) + "}"}}
                state = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": other}}
                config.write_text(json.dumps(state))
                for installed in ("0", "1"):
                    subprocess.run(["bash", "-c", script], env=dict(env, OPENCODE="1", OC_MISTRAL_5_NANO=installed),
                                   check=True, timeout=10, capture_output=True)
                    data = json.loads(config.read_text())
                    self.assertEqual(data["model"], state["model"])
                    self.assertEqual(data["provider"]["qwen38"], other)
                    self.assertIn(NAME, data["provider"][NAME]["models"])
                    if installed == "0":
                        saved = config.read_bytes()
                    else:
                        self.assertEqual(config.read_bytes(), saved)

    def test_clients_only_resizes_history_when_nano_is_still_the_default(self):
        for major in ("1", "2"):
            with self.subTest(major=major):
                (self.config / "opencode.major").write_text(major + "\n")
                config = self.config / "opencode.json"
                state = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}},
                         "compaction": {"keep": {"tokens": 33000}, "background": False}
                         if major == "2" else {"preserve_recent_tokens": 33000, "prune": False}}
                config.write_text(json.dumps(state))
                self.invoke(INSTALL, "--stage", str(self.unit), "--profile", "1m", "dedicated")
                self.invoke("switch-model.sh", NAME, "--clients")
                self.assertEqual(json.loads(config.read_text())["compaction"], state["compaction"])
                self.invoke("switch-model.sh", NAME, "--select")
                self.invoke(INSTALL, "--stage", str(self.unit), "--profile", "128k", "compact")
                self.invoke("switch-model.sh", NAME, "--clients")
                saved = json.loads(config.read_text())
                self.assertEqual(saved["model"], f"{NAME}/{NAME}")
                settings = saved["compaction"]
                if major == "2":
                    self.assertEqual(settings["buffer"], 8192)
                    self.assertEqual(settings["keep"]["tokens"], 13000)
                else:
                    self.assertEqual(settings["preserve_recent_tokens"], 13000)

    def test_v1_rollback_cleans_owned_buffers_in_json_and_jsonc_only(self):
        (self.config / "opencode.major").write_text("2\n")
        main = self.home / ".config/opencode/opencode.json"
        main.parent.mkdir()
        beside = main.with_suffix(".jsonc")
        for path in (main, beside):
            path.write_text(json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}))
        self.invoke("switch-model.sh", NAME, "--select")
        for path in (main, beside):
            self.assertEqual(json.loads(path.read_text())["compaction"]["buffer"], 17192)
        subprocess.run(["python3", "-IB", "clients/oc-merge-limits.py", str(main), NAME, NAME,
                        "129000", "32000", "--input", "128000"],
                       cwd=self.repo, check=True, env={**self.env, "OC_MAJOR": "2"}, stdout=subprocess.PIPE)
        for path in (main, beside):
            lim = json.loads(path.read_text())["provider"][NAME]["models"][NAME]["limit"]
            self.assertEqual(lim, {"context": 129000, "input": 128000, "output": 32000})
        edited = json.loads(main.read_text())
        edited["compaction"]["buffer"] = "9%"
        main.write_text(json.dumps(edited))
        beside.write_text("// Personal settings\n" + beside.read_text())
        cmd = ["python3", "-IB", "clients/oc-merge-limits.py", str(main), "--remove-compaction-v2"]
        for _ in range(2):
            subprocess.run(cmd, check=True, cwd=self.repo, env={**self.env, "OC_MAJOR": "1"}, stdout=subprocess.PIPE)
        self.assertIn("// Personal settings", beside.read_text())
        self.assertEqual(json.loads(main.read_text())["compaction"], {"buffer": "9%"})
        self.assertEqual(json.loads(beside.read_text().split("\n", 1)[1])["compaction"], {})
        self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_rollback_of_only_managed_buffer(self):
        config = self.home / ".config/opencode/opencode.jsonc"
        config.parent.mkdir()
        (self.config / "opencode.major").write_text("2\n")
        config.write_text(json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}))
        self.invoke("switch-model.sh", NAME, "--select")
        saved = json.loads(config.read_text())
        self.assertEqual(saved["compaction"]["buffer"], 17192)
        saved["compaction"] = {"buffer": 17192, "auto": False}
        config.write_text(json.dumps(saved))
        subprocess.run(["python3", "-IB", "clients/oc-merge-limits.py", str(config.with_suffix(".json")), "--remove-compaction-v2"],
                       check=True, cwd=self.repo, env={**self.env, "OC_MAJOR": "1"}, stdout=subprocess.PIPE)
        self.assertEqual(json.loads(config.read_text())["compaction"], {"auto": False})
        self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_rendering_a_nano_unit_does_not_need_a_docker_session(self):
        self.fake("getent", 'echo "getent $*" >>"$LOG"\necho docker:x:987:tester')
        self.fake("id", 'case "$1" in -G) echo 1000;; -nG) echo "tester docker";; '
                        '-un) echo tester;; *) exec /usr/bin/id "$@";; esac')
        self.fake("sg", 'echo sg >>"$LOG"\nexit 1')
        for action, out in (("--stage", self.unit), ("--switch-stage", self.config / (UNIT + ".switch-stage"))):
            with self.subTest(action=action):
                args = [str(out)] if action == "--stage" else []
                log = self.invoke(INSTALL, action, *args, "--profile", "128k", "compact")
                self.assertIn("--max-model-len 131072", out.read_text())
                self.assertNotIn("getent group docker", log)
                self.assertNotIn("sg", log.splitlines())
                self.assertNotIn("sudo ", log)
                self.assertNotIn("docker ", log)

    def test_client_edits_do_not_require_a_new_docker_group_session(self):
        # The account joined Docker after this shell opened. An OpenCode-only
        # refresh must not fail or try to relaunch the shell through sg.
        self.fake("getent", 'echo "getent $*" >>"$LOG"\necho docker:x:987:tester')
        self.fake("id", 'case "$1" in -G) echo 1000;; -nG) echo "tester docker";; '
                        '-un) echo tester;; *) exec /usr/bin/id "$@";; esac')
        self.fake("sg", 'echo sg >>"$LOG"\nexit 1')
        (self.config / "opencode.off").touch()
        for option in ("--clients", "--select"):
            with self.subTest(option=option):
                log = self.invoke("switch-model.sh", NAME, option)
                self.assertNotIn("getent group docker", log)
                self.assertNotIn("sg", log.splitlines())
                self.assertNotIn("sudo ", log)

    def test_opencode_off_protects_personal_files_on_switch_and_lane_removal(self):
        (self.config / "opencode.off").touch()
        user = self.home / ".config/opencode"
        user.mkdir()
        (self.config / "pi").mkdir()
        personal = {"model": NAME + "/own-model", "small_model": NAME + "/own-model",
                    "provider": {NAME: {"name": "Personal", "models": {"own-model": {}}}}}
        (user / "opencode.json").write_text(json.dumps(personal))
        (user / "opencode.jsonc").write_text("// Personal\n" + json.dumps(personal))
        (self.config / "opencode.json").write_text(json.dumps(personal))
        marker = self.config / ".nano-buffer-opencode-json"
        marker.write_text("8192\n")

        def files():
            return {p: p.read_bytes() for root in (self.config, user) for p in root.rglob("*") if p.is_file()}

        before = files()
        for option in ("--clients", "--select"):
            with self.subTest(option=option):
                log = self.invoke("switch-model.sh", NAME, option)
                self.assertNotIn("opencode-web", log)
                self.assertEqual(files(), before)
        self.log.write_text("")
        cmd = """
            set -eu
            HERE="$PWD"
            VLANE=mistral-5-nano
            CONFIG_DIR="$HOME/.config/qwen38"
            text_lane_back(){ echo qwen38-vllm.service; }
            . "$HERE/lanes/vllm-lane.sh"
            vlane_uninstall_clients
        """
        subprocess.run(["bash", "-c", cmd], cwd=self.repo, env=self.env, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=True)
        self.assertEqual(files(), before)
        self.assertNotIn("opencode-web", self.log.read_text())

    def test_removing_nano_restores_the_default_in_the_only_jsonc(self):
        target = self.home / ".config/opencode/opencode.jsonc"
        target.parent.mkdir()
        (self.config / "opencode.major").write_text("2\n")
        original = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {"models": {
            "qwen3.8-27b": {"limit": {"context": 129000, "input": 128000, "output": 32000}}}}}}
        target.write_text("// Personal settings\n" + json.dumps(original))
        self.invoke("switch-model.sh", NAME, "--select")
        self.assertIn('"buffer"', target.read_text())
        cmd = """
            set -eu
            HERE="$PWD"
            VLANE=mistral-5-nano
            CONFIG_DIR="$HOME/.config/qwen38"
            text_lane_back(){ echo qwen38-vllm.service; }
            . "$HERE/lanes/vllm-lane.sh"
            vlane_uninstall_clients
        """
        subprocess.run(["bash", "-c", cmd], cwd=self.repo, env=self.env, stdout=subprocess.PIPE, check=True)
        text = target.read_text()
        self.assertIn("// Personal settings", text)
        saved = json.loads(text.replace("// Personal settings", ""))
        self.assertEqual(saved["model"], original["model"])
        self.assertEqual(saved["small_model"], original["model"])
        self.assertNotIn(NAME, saved["provider"])
        self.assertNotIn("buffer", saved["compaction"])
        self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_fetch_only(self):
        before = self.unit.read_bytes()
        log = self.invoke("switch-model.sh", NAME, "--fetch")
        self.assertIn("ckpt-fetch.py", log)
        self.assertIn("--offline-first", log)
        for pin in (REPO / "lanes/mistral-5-nano.sha256").read_text().splitlines():
            sha, filename = pin.split()
            self.assertIn(f"--sha256 {filename}={sha}", log)
        self.assertNotIn("sudo ", log)
        self.assertNotIn("docker build", log)
        self.assertEqual(before, self.unit.read_bytes())
        self.assertFalse((self.config / "nano-warmup.py").exists())

    def preflight(self, target):
        self.fake("nvidia-smi", "exit 0")
        mem = self.root / "meminfo"
        mem.write_text("MemTotal: 125829120 kB\nMemFree: 119537664 kB\n")
        self.env["QWEN38_PREFLIGHT_MEMINFO"] = str(mem)
        self.env["QWEN38_PREFLIGHT_WAIT_S"] = "0"
        self.env["QWEN38_PREFLIGHT_REGISTRY"] = str(REPO / "lanes/lane_registry.py")
        return self.invoke("lanes/engine-preflight.sh", f"qwen38-{target}.service")

    def test_preflight_restores_default_keep_pi_and_agent_after_temporary_nano(self):
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$*" in
  "systemctl daemon-reload"|"systemctl restart opencode-web.service"|"-n systemctl restart opencode-web.service") ;;
  *) exit 83 ;;
esac''')
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
[ "$*" = "is-active --quiet opencode-web.service" ]''')
        config = self.config / "opencode.json"
        global_cfg = self.home / ".config/opencode/opencode.jsonc"
        global_cfg.parent.mkdir()
        (self.config / "opencode.major").write_text("2\n")
        (self.config / "pi").mkdir()
        for lane, prov, model, ctx, inp, ans, keep in (
            ("sglang", "qwen38", "qwen3.8-27b", 259000, 200000, 32000, 45000),
            ("qwen4-35b", "qwen4-35b", "qwen4-35b-a3b", 1038000, 900000, 200000, 200000),
        ):
            with self.subTest(lane=lane):
                previous = prov + "/" + model
                bounds = {"context":ctx, "input":inp, "output":ans}
                provider = {"npm":"@ai-sdk/openai-compatible", "models":{model:{"name":model, "limit":bounds}},
                            "options":{"baseURL":"http://127.0.0.1:30001/v1", "apiKey":"{file:" + str(self.key) + "}"}}
                current = json.dumps({"provider":{prov:provider}, "model":previous, "small_model":previous})
                config.write_text(current)
                global_cfg.write_text("// retained\n" + current)
                self.invoke("switch-model.sh", NAME, "--nano-load", "1m", "dedicated")
                self.assertEqual(json.loads(config.read_text())["model"], f"{NAME}/{NAME}")
                self.assertIn("buffer", json.loads(config.read_text())["compaction"])
                self.preflight(NAME)
                self.assertIn("buffer", json.loads(config.read_text())["compaction"])
                # Starting OCR and an opt-out must not trigger the return.
                self.preflight("ocr")
                off = self.config / "opencode.off"
                off.touch()
                self.preflight(lane)
                self.assertEqual(json.loads(config.read_text())["model"], f"{NAME}/{NAME}")
                off.unlink()
                log = self.preflight(lane)
                self.assertIn("systemctl restart opencode-web.service", log, self.output)
                for path in (config, global_cfg):
                    doc = json.loads(path.read_text().removeprefix("// retained\n"))
                    self.assertEqual(doc["model"], previous)
                    self.assertEqual(doc["small_model"], previous)
                    self.assertEqual(doc["provider"][prov]["models"][model]["limit"], bounds)
                    self.assertNotIn("buffer", doc["compaction"])
                    self.assertEqual(doc["compaction"]["keep"]["tokens"], keep)
                self.assertIn("// retained", global_cfg.read_text())
                self.assertEqual(json.loads((self.config / "pi/settings.json").read_text())["defaultProvider"], prov)
                self.assertIn(previous, (self.config / "omp/config.yml").read_text())
                self.assertFalse((self.config / "nano-client-on-start").exists())
                self.assertNotIn("systemctl restart", self.preflight(lane))

    def test_the_client_refresh_fits_in_what_is_left_of_the_start_timeout(self):
        # code review of v1.70.0: after up to 60 s of waiting for the GPU, up to 60 s of client refresh could pass
        # systemd's 90 s and fail the start in a loop; the refresh gets what is left, and none under 5 s
        self.fake("timeout", '''echo "timeout $*" >>"$LOG"
while [ "${1#-}" != "$1" ]; do [ "$1" = -k ] && shift; shift; done
shift
case "$1" in python3) exit 0 ;; esac
exec "$@"''')
        mark = self.config / "nano-client-on-start"
        for limit, want in (("3", None), ("40", range(36, 41)), (None, range(60, 61))):
            with self.subTest(limit=limit):
                mark.write_text(f"{self.repo}\n0\n")
                if limit is None:
                    self.env.pop("QWEN38_PREFLIGHT_START_S", None)
                else:
                    self.env["QWEN38_PREFLIGHT_START_S"] = limit
                log = self.preflight("qwen4-35b")
                calls = [ln.split()[3] for ln in log.splitlines() if ln.startswith("timeout -k 2 ") and "oc-on-start.py" in ln]
                if want is None:
                    self.assertEqual(calls, [], log)
                    self.assertIn("no time left to refresh client defaults", self.output)
                else:
                    self.assertEqual(len(calls), 1, log)
                    self.assertIn(int(calls[0]), want, log)

    def test_nano_boot_only_defers_clients_and_web_until_the_next_start(self):
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$*" in
  "systemctl daemon-reload"|"systemctl enable qwen38-mistral-5-nano.service") ;;
  *) exit 83 ;;
esac''')
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
[ "$*" = "is-active --quiet opencode-web.service" ]''')
        config = self.config / "opencode.json"
        current = json.dumps({"provider": {"qwen38": {}}, "model": "qwen38/qwen3.8-27b"})
        config.write_text(current)
        before = self.unit.read_bytes()
        log = self.invoke("switch-model.sh", NAME, "--nano-boot-only")
        self.assertIn("sudo systemctl enable " + UNIT, log)
        self.assertNotRegex(log, r"sudo systemctl (?:restart|start|stop) ")
        self.assertEqual(config.read_text(), current)
        self.assertEqual(self.unit.read_bytes(), before)
        self.assertTrue((self.config / "nano-client-on-start").is_file())
        self.invoke("switch-model.sh", "stock", "--nano-boot-only", ok=False)
        self.invoke("switch-model.sh", NAME, "--nano-boot-only", "extra", ok=False)
        self.fake("sudo", 'echo "sudo $*" >>"$LOG"')
        self.preflight(NAME)
        self.assertEqual(json.loads(config.read_text())["model"], f"{NAME}/{NAME}", self.output)

    def test_boot_selection_rolls_back_after_any_failed_step(self):
        old = "qwen38-sglang.service"
        (self.config / "opencode.off").touch()
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
case "$1" in
  is-enabled) [ -e "$HOME/on-$3" ] ;;
  *) exit 1 ;;
esac''')
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$1" in
  install) [ "$5" = "$LANES_UNIT_DIR/qwen38-mistral-5-nano.service" ] || exit 81
           /usr/bin/install "$2" "$3" "$4" "$5" || exit 82
           step=install ;;
  systemctl)
    step=$2
    case "$2" in
      enable) touch "$HOME/on-$3" ;;
      disable) rm -f -- "$HOME/on-$3" ;;
      daemon-reload) : ;;
      *) exit 83 ;;
    esac ;;
  *) exit 84 ;;
esac
if [ "$step" = "$FAIL" ] && [ ! -e "$HOME/once-$FAIL" ]; then
  touch "$HOME/once-$FAIL"
  exit 85
fi''')
        (self.home / ("on-" + old)).touch()
        prior = self.unit.read_bytes()
        waiting = self.config / "pending" / UNIT
        waiting.parent.mkdir()
        waiting.write_bytes(prior)
        for step in ("install", "enable", "disable", "daemon-reload"):
            with self.subTest(step=step):
                self.env["FAIL"] = step
                log = self.invoke("switch-model.sh", NAME, "--nano-profile", "128k", "compact", ok=False)
                self.assertTrue((self.home / ("once-" + step)).exists(), log)
                self.assertEqual(self.unit.read_bytes(), prior)
                self.assertEqual(sorted(p.name for p in self.home.glob("on-*")), ["on-" + old])
                self.assertEqual(waiting.read_bytes(), prior)
                self.assertFalse((self.config / (UNIT + ".switch-stage")).exists())
        self.env["FAIL"] = ""
        self.invoke("switch-model.sh", NAME, "--nano-profile", "128k", "compact")
        self.assertEqual(sorted(p.name for p in self.home.glob("on-*")), ["on-" + UNIT])
        self.assertNotEqual(self.unit.read_bytes(), prior)
        self.assertFalse(waiting.exists())

    def test_nano_at_boot_takes_ocr_and_clipstral_off_the_boot_and_back_on_a_rollback(self):
        # code review of v1.70.0: left enabled, OvisOCR3 and Clipstral failed after Nano at every boot
        (self.config / "opencode.off").touch()
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
case "$1" in
  is-enabled) [ -e "$HOME/on-$3" ] ;;
  *) exit 1 ;;
esac''')
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$1" in
  install) /usr/bin/install "$2" "$3" "$4" "$5" || exit 82 ;;
  systemctl)
    case "$2" in
      enable) touch "$HOME/on-$3" ;;
      disable) rm -f -- "$HOME/on-$3" ;;
      daemon-reload) [ -z "$FAIL" ] || exit 85 ;;
      *) exit 83 ;;
    esac ;;
  *) exit 84 ;;
esac''')
        start = ["on-qwen38-sglang.service", "on-qwen38-ocr.service", "on-qwen38-clipstral.service", "on-qwen38-embed.service"]
        for fail in ("1", ""):
            with self.subTest(fail=fail):
                for f in self.home.glob("on-*"):
                    f.unlink()
                for name in start:
                    (self.home / name).touch()
                self.env["FAIL"] = fail
                log = self.invoke("switch-model.sh", NAME, "--nano-profile", "128k", "compact", ok=not fail)
                on = sorted(p.name for p in self.home.glob("on-*"))
                if fail:
                    self.assertIn("sudo systemctl enable qwen38-ocr.service", log)
                    self.assertEqual(on, sorted(start))
                else:
                    self.assertIn("sudo systemctl disable qwen38-ocr.service", log)
                    self.assertIn("sudo systemctl disable qwen38-clipstral.service", log)
                    self.assertIn("no longer starts at boot", self.output)
                    self.assertEqual(on, ["on-qwen38-embed.service", "on-" + UNIT])

    def test_the_start_marker_says_nano_boots_whenever_it_does(self):
        # code review of v1.70.0: a 0 written for a Load that gave Nano the boot, or on a box that boots it already,
        # let the start of another lane take the clients for good
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
case "$1" in
  is-enabled) [ -e "$HOME/on-$3" ] ;;
  *) exit 1 ;;
esac''')
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
case "$1" in
  install) /usr/bin/install "$2" "$3" "$4" "$5" ;;
  systemctl) case "$2" in enable) touch "$HOME/on-$3" ;; disable) rm -f -- "$HOME/on-$3" ;; esac ;;
esac''')
        (self.config / "opencode.json").write_text(json.dumps({"provider": {"qwen38": {}}, "model": "qwen38/qwen3.8-27b"}))
        mark = self.config / "nano-client-on-start"
        for boots, args, flag in ((False, ("--nano-load", "1m", "dedicated"), "0"),
                                  (True, ("--nano-load", "1m", "dedicated"), "1"),
                                  (False, ("--nano-profile", "1m", "dedicated"), "1")):
            with self.subTest(boots=boots, args=args):
                for f in self.home.glob("on-*"):
                    f.unlink()
                mark.unlink(missing_ok=True)
                (self.home / ("on-" + (UNIT if boots else "qwen38-sglang.service"))).touch()
                self.invoke("switch-model.sh", NAME, *args)
                self.assertEqual(mark.read_text().splitlines()[1], flag)

    def test_install_keeps_going_past_a_nano_unit_tuned_by_hand(self):
        # code review of v1.70.0: settings outside the profiles stopped the whole update at step 7
        install = (REPO / "install.sh").read_text()
        start = install.index('OC_MISTRAL_5_NANO_CTX=""; OC_MISTRAL_5_NANO_OUT=""')
        block = install[start:install.index("# The Qwen4 35B-A3B lane, its own provider", start)]
        for flags, keeps, boot in (("--max-model-len 1048576 --gpu-memory-utilization 0.78", True, 0),
                                   ("--max-model-len 131072 --gpu-memory-utilization 0.615", False, 0),
                                   ("--max-model-len 1048576 --gpu-memory-utilization 0.78", None, 1)):
            with self.subTest(flags=flags, boot=boot):
                self.unit.write_text(f"ExecStart=/bin/bash -c 'docker run x \\\n  {flags} \\\n  --port 30000'\n")
                script = ('set -euo pipefail\ndie(){ echo "DIED: $*"; exit 1; }\n'
                          f'REPO_DIR="{REPO}"; MISTRAL_5_NANO_UNIT_PATH="{self.unit}"; OC_MISTRAL_5_NANO=1; OC_KEEP_NANO=0\n'
                          f'MISTRAL_5_NANO_BOOT={boot}\n'
                          + block + '\necho "STATE $OC_MISTRAL_5_NANO $OC_KEEP_NANO $NANO_UNIT_OWN"\n')
                r = subprocess.run(["bash", "-c", script], env=self.env, text=True, capture_output=True, timeout=20)
                if keeps is None:
                    # Nano at boot: its clients cannot be set from a unit of the user's, and the update says what to do
                    self.assertIn("DIED: the Mistral 5 Nano unit, the boot lane, has settings of its own", r.stdout)
                    continue
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("DIED", r.stdout)
                self.assertIn("STATE 0 1 1" if keeps else "STATE 1 0 0", r.stdout)
                self.assertEqual("settings of its own" in r.stdout, keeps)

    def test_switch_stops_before_changing_clients_or_boot_on_failure(self):
        before = self.unit.read_bytes()
        for name, value in (("IMAGE_PRESENT", "no"), ("FETCH", "no"), ("BUILD", "untrusted")):
            with self.subTest(name=name):
                good = self.env[name]
                self.env[name] = value
                log = self.invoke("switch-model.sh", NAME, ok=False)
                self.env[name] = good
                self.assertNotIn("sudo ", log)
                self.assertNotIn("docker build", log)
                self.assertFalse((self.config / "opencode.json").exists())
                self.assertEqual(before, self.unit.read_bytes())

    def test_nano_client_writes_are_required_and_a_failed_agent_refresh_is_retried(self):
        config = self.config / "opencode.json"
        config.write_text('{"provider":')
        self.invoke("switch-model.sh", NAME, "--select", ok=False)
        self.assertNotIn("Checked managed", self.output)
        config.write_text(json.dumps({"provider": {"qwen38": {}}, "model":"qwen38/qwen3.8-27b"}))
        self.fake("systemctl", '''echo "systemctl $*" >>"$LOG"
[ "$*" = "is-active --quiet opencode-web.service" ]''')
        self.fake("sudo", '''echo "sudo $*" >>"$LOG"
[ "$*" = "systemctl restart opencode-web.service" ] || exit 81
if [ ! -e "$HOME/retried" ]; then touch "$HOME/retried"; exit 82; fi''')
        # A pi output that cannot be created is also an error.
        (self.config / "omp").mkdir()
        (self.config / "pi").write_text("obstruction")
        self.invoke("switch-model.sh", NAME, "--select", ok=False)
        self.assertFalse((self.home / "retried").exists())
        (self.config / "pi").unlink()
        log = self.invoke("switch-model.sh", NAME, "--select", ok=False)
        self.assertIn("sudo systemctl restart opencode-web.service", log)
        self.assertTrue((self.config / ".nano-web-restart").exists())
        before = config.read_bytes()
        log = self.invoke("switch-model.sh", NAME, "--select")
        self.assertEqual(config.read_bytes(), before)
        self.assertIn("sudo systemctl restart opencode-web.service", log)
        self.assertFalse((self.config / ".nano-web-restart").exists())
        self.assertNotIn("sudo systemctl restart", self.invoke("switch-model.sh", NAME, "--select"))

    def test_select_leaves_excluded_nano_providers_alone(self):
        (self.config / "opencode.major").write_text("2\n")
        target = self.home / ".config/opencode/opencode.json"
        target.parent.mkdir(exist_ok=True)
        other = target.with_suffix(".jsonc")
        for restriction in (
            {"disabled_providers": [NAME]}, {"enabled_providers": ["qwen38"]}, {"enabled_providers": []},
            {"policies": [{"action": "provider.use", "resource": "mistral-*", "effect": "deny"}]},
            {"experimental": {"policies": [{"action": "provider.use", "resource": NAME, "effect": "deny"}]}},
        ):
            for overlay in (False, True):
                with self.subTest(restriction=restriction, overlay=overlay):
                    doc = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}
                    if not overlay:
                        doc.update(restriction)
                    original = json.dumps(doc)
                    target.write_text(original)
                    comment = "// User preferences\n" + json.dumps(restriction if overlay else {})
                    other.write_text(comment)
                    self.invoke("switch-model.sh", NAME, "--select")
                    self.assertEqual(target.read_text(), original)
                    self.assertEqual(other.read_text(), comment)
                    self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_select_obeys_a_more_specific_allow_after_a_general_deny(self):
        (self.config / "opencode.major").write_text("2\n")
        path = self.config / "opencode.json"
        rules = [{"action": "provider.use", "resource": "*", "effect": "deny"},
                 {"action": "provider.use", "resource": NAME, "effect": "allow"}]
        path.write_text(json.dumps({"provider": {"qwen38": {}}, "policies": rules}))
        self.invoke("switch-model.sh", NAME, "--select")
        doc = json.loads(path.read_text())
        self.assertEqual(doc["model"], f"{NAME}/{NAME}")
        self.assertEqual(doc["policies"], rules)

    def test_personal_nano_collision_survives_refresh_selection_and_lane_removal(self):
        (self.config / "opencode.major").write_text("2\n")
        path = self.home / ".config/opencode/opencode.jsonc"
        path.parent.mkdir(exist_ok=True)
        for key in ("my-nano", NAME):
            with self.subTest(key=key):
                provider = {"name": "Mine", "options": {"baseURL": "https://example.invalid/v1", "apiKey": "{env:PERSONAL}"},
                            "models": {key: {"name": "Personal", "limit": {"context": 8192, "output": 2048}}}}
                original = "// Custom provider\n" + json.dumps({"model": NAME + "/" + key,
                            "provider": {NAME: provider, "qwen38": {}}})
                path.write_text(original)
                for option in ("--clients", "--select"):
                    self.invoke("switch-model.sh", NAME, option)
                    self.assertEqual(path.read_text(), original)
                command = """
                    set -eu
                    HERE=$PWD
                    CONFIG_DIR=$HOME/.config/qwen38
                    text_lane_back(){ echo qwen38-vllm.service; }
                    . "$HERE/lanes/vllm-lane.sh"
                    VLANE=mistral-5-nano
                    vlane_uninstall_clients
                """
                subprocess.run(["bash", "-c", command], cwd=self.repo, env=self.env, stdout=subprocess.PIPE, check=True)
                self.assertEqual(path.read_text(), original)

    def test_foreign_clients_are_left_alone(self):
        config = self.config / "opencode.json"
        original = json.dumps({"model": "other/active", "provider": {"other": {"name": "Mine"}}})
        config.write_text(original)
        self.invoke("switch-model.sh", NAME, "--clients")
        self.assertEqual(config.read_text(), original)

    def test_select_updates_managed_clients_without_changing_boot(self):
        config = self.config / "opencode.json"
        original = {"model": "deepseek-v41/deepseek-v4.1-flash", "provider": {"deepseek-v41": {}}}
        config.write_text(json.dumps(original))
        (self.config / "opencode.major").write_text("2\n")
        before = self.unit.read_bytes()
        for _ in range(2):
            log = self.invoke("switch-model.sh", NAME, "--select")
            self.assertNotIn("sudo ", log)
            self.assertNotIn("docker run", log)
            self.assertNotIn("systemctl enable", log)
            doc = json.loads(config.read_text())
            self.assertEqual(doc["model"], f"{NAME}/{NAME}")
            self.assertEqual(doc["small_model"], doc["model"])
            self.assertEqual(before, self.unit.read_bytes())
        self.assertFalse((self.config / "nano-warmup.py").exists())

    def test_select_updates_a_managed_jsonc_even_without_a_json_sibling(self):
        target = self.home / ".config/opencode/opencode.jsonc"
        target.parent.mkdir()
        original = {"model": "deepseek-v41/deepseek-v4.1-flash", "provider": {"deepseek-v41": {}}}
        target.write_text("// Personal settings\n" + json.dumps(original))
        (self.config / "opencode.major").write_text("2\n")
        before = self.unit.read_bytes()
        log = self.invoke("switch-model.sh", NAME, "--select")
        self.assertNotIn("systemctl enable", log)
        self.assertNotIn("sudo ", log)
        self.assertFalse(target.with_suffix(".json").exists())
        self.assertEqual(self.unit.read_bytes(), before)
        self.assertIn("// Personal settings", target.read_text())
        doc = json.loads(target.read_text().replace("// Personal settings", ""))
        self.assertEqual(doc["model"], f"{NAME}/{NAME}")
        self.assertEqual(doc["small_model"], doc["model"])
        self.assertIn(NAME, doc["provider"])

    def test_jsonc_alone_preserves_foreign_providers_and_client_only_choice(self):
        target = self.home / ".config/opencode/opencode.jsonc"
        target.parent.mkdir()
        foreign = '// keep\n{"provider":{"theirs":{}}, "model":"theirs/one"}'
        target.write_text(foreign)
        self.invoke("switch-model.sh", NAME, "--select")
        self.assertEqual(target.read_text(), foreign)
        original = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}
        target.write_text(json.dumps(original))
        self.invoke("switch-model.sh", NAME, "--clients")
        doc = json.loads(target.read_text())
        self.assertEqual(doc["model"], original["model"])
        self.assertIn(NAME, doc["provider"])
        self.assertFalse(target.with_suffix(".json").exists())

    def test_select_respects_unmanaged_defaults(self):
        original = {"model": "other/active", "provider": {"other": {"name": "Mine"}, "qwen38": {}}}
        config = self.config / "opencode.json"
        config.write_text(json.dumps(original))
        self.invoke("switch-model.sh", NAME, "--select")
        doc = json.loads(config.read_text())
        self.assertEqual(doc["model"], original["model"])
        self.assertNotIn("small_model", doc)
        self.assertEqual(doc["provider"]["other"], original["provider"]["other"])
        self.assertIn(NAME, doc["provider"])

    def test_select_rejects_other_targets_before_a_switch(self):
        log = self.invoke("switch-model.sh", "stock", "--select", ok=False)
        self.assertNotIn("sudo ", log)
        self.assertNotIn("docker run", log)

    def test_refresh_clients_keeps_selection(self):
        original = {"model": "other/active", "provider": {"other": {"name": "Mine"}, "qwen38": {}}}
        config = self.config / "opencode.json"
        config.write_text(json.dumps(original))
        (self.config / "opencode.major").write_text("2\n")
        for _ in range(2):
            log = self.invoke("switch-model.sh", NAME, "--clients")
            self.assertNotIn("sudo ", log)
            self.assertNotIn("docker run", log)
            doc = json.loads(config.read_text())
            self.assertEqual(doc["model"], original["model"])
            self.assertEqual(doc["provider"]["other"], original["provider"]["other"])
            model = doc["provider"][NAME]["models"][NAME]
            self.assertEqual(model["limit"], {"context": 1038000, "input": 1037000, "output": 64000})
            self.assertEqual(model["modalities"]["input"], ["text", "image"])
            self.assertEqual(model["variants"], {k: {"reasoning_effort": k} for k in ("low", "high", "max")})
        self.assertFalse((self.config / "nano-warmup.py").exists())


class GlobalFilesOwnership(unittest.TestCase):
    """The review of the Nano lane (R11 to R16, R34, R35): what the files OpenCode reads together say, and whose each key
    is, before any of them is written. Each case is one the review described, on the real switch and editors. The box
    is NanoBox's, its tests not run again here."""

    box_setup, fake, invoke, render = NanoBox.setUp, NanoBox.fake, NanoBox.invoke, NanoBox.render

    def setUp(self):
        self.box_setup()
        self.main = self.home / ".config/opencode/opencode.json"
        self.main.parent.mkdir()
        self.peer = self.main.with_suffix(".jsonc")
        (self.config / "opencode.major").write_text("2\n")

    def tool(self, *args, major="2", ok=(0,)):
        r = subprocess.run(["python3", "-IB", "clients/oc-merge-limits.py", *map(str, args)], cwd=self.repo, text=True,
                           env={**self.env, "OC_MAJOR": major}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertIn(r.returncode, ok, r.stdout)
        return r

    def read(self, path):
        return json.loads(re.sub(r"^\s*//.*$", "", path.read_text(), flags=re.M))

    def test_a_personal_reserve_in_either_file_keeps_the_nano_buffer_out_of_both(self):
        # R11: the buffer Alzeo put in the JSONC took over a reserve of the user's in the JSON, and auto: false counted in
        # its own file only. Both orders, a count and a share, automatic compaction off, a legacy reserve (R35).
        for owner in (self.main, self.peer):
            for setting in ({"buffer": 7777}, {"buffer": "9%"}, {"auto": False}, {"reserved": 5000}):
                with self.subTest(owner=owner.name, setting=setting):
                    for p in (self.main, self.peer):
                        doc = {"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}
                        if p == owner:
                            doc["compaction"] = dict(setting)
                        p.write_text(json.dumps(doc))
                    self.invoke("switch-model.sh", NAME, "--select")
                    for p in (self.main, self.peer):
                        saved = self.read(p)
                        self.assertEqual(saved["model"], f"{NAME}/{NAME}")
                        block = saved.get("compaction", {})
                        if p == owner:
                            self.assertEqual({k: block.get(k) for k in setting}, setting)
                        else:
                            self.assertNotIn("buffer", block)
                    self.assertFalse(list(self.config.glob(".nano-buffer-*")))

    def test_an_older_managed_buffer_beside_is_no_personal_reserve(self):
        # R11: the marker says the JSONC's buffer is Alzeo's own; it does not stop the JSON from getting the same one
        for p in (self.main, self.peer):
            p.write_text(json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}))
        self.invoke("switch-model.sh", NAME, "--select")
        self.assertEqual({self.read(p)["compaction"]["buffer"] for p in (self.main, self.peer)}, {17192})
        self.assertEqual(sorted(m.name for m in self.config.glob(".nano-buffer-*")),
                         [".nano-buffer-opencode-json", ".nano-buffer-opencode-jsonc"])

    def test_a_preferences_file_keeps_its_choice_and_its_compaction(self):
        # R12: a JSONC with no provider names the model OpenCode keeps; the retention of Nano written beside it would
        # compact that model. Each field on its own, and the uninstall of a lane such a file names.
        for key in ("model", "small_model"):
            with self.subTest(key=key):
                for leftover in self.config.glob(".nano-buffer-*"):
                    leftover.unlink()
                base = {"model": "qwen38/qwen3.8-27b", "small_model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}},
                        "compaction": {"keep": {"tokens": 33000}, "background": False}}
                self.main.write_text(json.dumps(base))
                self.peer.write_text("// mine\n" + json.dumps({key: "qwen38/qwen3.8-27b"}))
                self.invoke("switch-model.sh", NAME, "--select")
                saved = self.read(self.main)
                self.assertEqual(saved[key], "qwen38/qwen3.8-27b", self.output)
                self.assertIn(f"personal {key}", self.output)
                if key == "model":
                    self.assertEqual(saved["compaction"], base["compaction"])
                else:
                    self.assertEqual(saved["model"], f"{NAME}/{NAME}")
                self.assertEqual(self.peer.read_text(), "// mine\n" + json.dumps({key: "qwen38/qwen3.8-27b"}))
        self.peer.write_text(json.dumps({"model": f"{NAME}/{NAME}"}))
        self.assertEqual(self.tool(self.peer, "--names-default", NAME, ok=(4,)).returncode, 4)

    def test_the_way_back_to_opencode_1_keeps_the_keys_of_a_personal_default(self):
        # R13: a JSONC with this box's provider and a model of the user's, alone and beside a JSON of this box's
        personal = {"provider": {"qwen38": {}}, "model": "other/remote",
                    "compaction": {"keep": {"tokens": 4242}, "background": False}}
        for with_json in (False, True):
            with self.subTest(with_json=with_json):
                self.main.unlink(missing_ok=True)
                if with_json:
                    self.main.write_text(json.dumps({"provider": {"qwen38": {}}, "model": "qwen38/qwen3.8-27b"}))
                self.peer.write_text("// mine\n" + json.dumps(personal))
                r = self.tool(self.main, "--remove-compaction-v2", major="1")
                self.assertEqual(self.read(self.peer), personal, r.stdout)
                self.assertIn("kept", r.stdout)

    def test_an_unreadable_file_beside_keeps_the_v2_keys_on_the_way_back(self):
        # review of the v1.70.0 fix batch: a JSONC that does not parse read as no default anywhere, and the way back to
        # OpenCode 1 took keep and background out of the JSON beside it
        doc = {"provider": {"qwen38": {}}, "model": "other/remote", "compaction": {"keep": {"tokens": 4242}, "background": False}}
        self.main.write_text(json.dumps(doc))
        self.peer.write_text("{ not json")
        self.tool(self.main, "--remove-compaction-v2", major="1")
        self.assertEqual(self.read(self.main), doc)

    def test_a_private_homonym_or_a_name_in_a_comment_is_no_provider_of_this_box(self):
        # R14: the installer's grep took either for this box's, and wrote its permissions and retention in the file
        cases = {
            '{"provider": {"mistral-5-nano": {"options": {"baseURL": "https://example.invalid/v1"}}}}': 3,
            '{\n  // "qwen38": the box, one day\n  "provider": {"mine": {}}, "agent": {"a": {"model": "qwen38/x"}}\n}': 3,
            '{"provider": {"qwen38": {}}}': 0,
            '{"provider": ': 1,
        }
        for body, rc in cases.items():
            with self.subTest(body=body[:40]):
                self.main.write_text(body)
                self.tool(self.main, "--managed-file", ok=(rc,))
        # nor does --compaction write the box's retention into a file with no provider of its and no default
        self.main.write_text(json.dumps({"provider": {"mine": {}}}))
        self.tool(self.main, "--compaction", "12000")
        self.assertNotIn("compaction", self.read(self.main))

    def test_the_proxy_address_follows_the_port_and_leaves_a_homonym_alone(self):
        # R15: a provider already there was never written again, so a new proxy port never reached plain opencode
        def source(port):
            src = self.root / f"source-{port}.json"
            block = {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": f"http://127.0.0.1:{port}/v1",
                                                                     "apiKey": "{file:" + str(self.key) + "}"},
                     "models": {"qwen3.8-27b": {}}}
            src.write_text(json.dumps({"provider": {"qwen38": block}}))
            return src
        mine = {"options": {"baseURL": "https://elsewhere.invalid/v1"}, "models": {"qwen3.8-flash-next": {}}}
        for p in (self.main, self.peer):
            p.write_text(json.dumps({"provider": {"qwen38": json.loads(source(30001).read_text())["provider"]["qwen38"],
                                                  "flashnext": mine}}))
        for port in (30101, 30201):
            self.tool(self.main, "--add-providers", source(port))
            for p in (self.main, self.peer):
                saved = self.read(p)
                self.assertEqual(saved["provider"]["qwen38"]["options"]["baseURL"], f"http://127.0.0.1:{port}/v1")
                self.assertEqual(saved["provider"]["flashnext"], mine)

    def test_the_uninstall_reads_the_root_default_and_a_removal_that_happened(self):
        # R16: a grep of "model" matched an agent's model and a commented line, and a removal of nothing passed for one
        doc = ('{\n  // "model": "mistral-5-nano/mistral-5-nano",\n  "model": "qwen38/qwen3.8-27b",\n'
               '  "agent": {"a": {"model": "mistral-5-nano/mistral-5-nano"}},\n  "provider": {"qwen38": {}}\n}\n')
        self.peer.write_text(doc)
        self.tool(self.peer, "--names-default", NAME, ok=(3,))
        cmd = """
            set -eu
            HERE="$PWD"
            VLANE=mistral-5-nano
            CONFIG_DIR="$HOME/.config/qwen38"
            text_lane_back(){ echo qwen38-flash.service; }
            . "$HERE/lanes/vllm-lane.sh"
            vlane_uninstall_clients
        """
        subprocess.run(["bash", "-c", cmd], cwd=self.repo, env=self.env, stdout=subprocess.PIPE, check=True)
        self.assertEqual(self.peer.read_text(), doc)
        self.peer.write_text(json.dumps({"model": f"{NAME}/{NAME}", "provider": {"qwen38": {}, NAME: {}}}))
        self.tool(self.peer, "--names-default", NAME, ok=(0,))

    def test_a_model_of_the_users_under_a_known_id_is_never_moved(self):
        # R34: a qwen38 of the user's served elsewhere, then a model of the user's in this box's qwen38; each field alone
        remote = {"options": {"baseURL": "https://elsewhere.invalid/v1"}, "models": {"personal": {}}}
        local = {"options": {"baseURL": "http://127.0.0.1:30001/v1", "apiKey": "{file:" + str(self.key) + "}"},
                 "models": {"qwen3.8-27b": {}, "personal": {}}}
        for block in (remote, local):
            for key in ("model", "small_model"):
                with self.subTest(remote=block is remote, key=key):
                    doc = {key: "qwen38/personal", "provider": {"qwen38": block},
                           "compaction": {"keep": {"tokens": 21000}, "background": False}}
                    self.main.write_text(json.dumps(doc))
                    self.invoke("switch-model.sh", NAME, "--select")
                    saved = self.read(self.main)
                    self.assertEqual(saved[key], "qwen38/personal")
                    self.assertEqual(saved["provider"]["qwen38"], block)
                    if block is remote:
                        self.assertEqual(saved, doc)
                    if key == "model":
                        self.assertEqual(saved["compaction"], doc["compaction"])

    def test_the_last_file_read_decides_and_an_earlier_personal_choice_stays(self):
        # code review of v1.70.0: a JSON of the user's before a managed JSONC (OpenCode 2), or a config.json of the
        # user's before a managed JSON (OpenCode 1), kept the file opencode reads last from following a switch
        legacy = self.main.with_name("config.json")
        for major, early, late in (("2", self.main, self.peer), ("1", legacy, self.main)):
            with self.subTest(major=major):
                (self.config / "opencode.major").write_text(major + "\n")
                for f in (self.main, self.peer, legacy):
                    f.unlink(missing_ok=True)
                early.write_text(json.dumps({"model": "anthropic/x"}))
                late.write_text(json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}}}))
                self.invoke("switch-model.sh", NAME, "--select")
                self.assertEqual(self.read(late)["model"], f"{NAME}/{NAME}", self.output)
                self.assertEqual(self.read(early), {"model": "anthropic/x"})

    def test_a_personal_v1_reserve_survives_opencode_2_and_the_way_back(self):
        # R35: the move to OpenCode 2 took `reserved` out; a selection before it took it for a free buffer. Both orders,
        # with a `buffer` beside it, and with automatic compaction off.
        for first in ("migrate", "select"):
            for extra in ({}, {"buffer": "7%"}, {"auto": False}):
                with self.subTest(first=first, extra=extra):
                    for leftover in self.config.glob(".nano-buffer-*"):
                        leftover.unlink()
                    block = {"reserved": 6000, "preserve_recent_tokens": 9000, "prune": False, **extra}
                    self.main.write_text(json.dumps({"model": "qwen38/qwen3.8-27b", "provider": {"qwen38": {}},
                                                     "compaction": block}))
                    steps = [lambda: self.tool(self.main, "--compaction", "50000"),
                             lambda: self.invoke("switch-model.sh", NAME, "--select")]
                    for step in steps if first == "migrate" else steps[::-1]:
                        step()
                    got = self.read(self.main)["compaction"]
                    self.assertEqual(got["reserved"], 6000)
                    self.assertEqual({k: got.get(k) for k in extra}, extra)
                    self.assertNotIn("preserve_recent_tokens", got)
                    if "buffer" not in extra:
                        self.assertNotIn("buffer", got)
                    self.assertFalse(list(self.config.glob(".nano-buffer-*")))
                    self.tool(self.main, "--remove-compaction-v2", major="1")
                    self.assertEqual(self.read(self.main)["compaction"]["reserved"], 6000)


if __name__ == "__main__":
    unittest.main()
