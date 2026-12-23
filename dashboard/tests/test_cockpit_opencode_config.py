"""The Settings tab reads opencode's config the way opencode does.

collect_opencode() read it with json.loads: a config with a comment or a trailing comma,
which opencode reads (jsonc-parser), came out unreadable, and an unreadable one showed as
empty ("none", "not declared") on the page (found in review, 2026-09-24). This loads the
real cockpit with COCKPIT_DRY_RUN=1, a throwaway config dir and a throwaway HOME."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]

COMMENTED = """{
  // the lane the installer points at
  "model": "qwen38/qwen3.8-27b",
  "provider": {
    "qwen38": {"models": {"qwen3.8-27b": {"limit": {"context": 559000, "output": 186000},},},},
  },
}
"""


class TheConfigAsOpencodeReadsIt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env, path = dict(os.environ), list(sys.path)
        cls.addClassCleanup(lambda: (os.environ.clear(), os.environ.update(env), sys.path.__setitem__(slice(None), path)))
        cls.tmp = Path(tempfile.mkdtemp(prefix="cockpit-oc-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        (cls.tmp / "cfg").mkdir()
        (cls.tmp / "cfg" / "api-key").write_text("k\n")
        os.environ.update(HOME=str(cls.tmp), COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(cls.tmp / "cfg"),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_oc_config_under_test", DASH / "cockpit.py")
        cls.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cp)
        cls.real = cls.tmp / ".config" / "opencode" / "opencode.json"
        cls.real.parent.mkdir(parents=True)

    def collect(self, text):
        self.real.write_text(text)
        out = self.cp.collect_opencode()
        return out.get("data", out)["real"]

    def test_an_opted_out_agent_is_not_probed_or_started_even_with_a_saved_port(self):
        marker = self.tmp / "cfg/opencode.off"
        marker.touch()
        self.addCleanup(marker.unlink)
        with patch.object(self.cp, "AGENT_PORT", 30666), patch.object(self.cp, "run") as probe, \
                patch.object(self.cp, "agent_config") as settings:
            result = self.cp.collect_agent()
            data = result.get("data", result)
            self.assertFalse(data["enabled"])
            self.assertTrue(data["opted_out"])
            self.assertFalse(data["relay"]["listening"])
            probe.assert_not_called()
            settings.assert_not_called()
            for verb in ("start", "restart", "stop"):
                code, msg = self.cp.start_action("unit", {"unit": "opencode-web.service", "verb": verb})
                self.assertEqual(code, 409)
                self.assertIn("--with-opencode", msg["error"])

    def test_off_does_not_read_an_independent_client_or_run_the_fitter(self):
        marker = self.tmp / "cfg/opencode.off"
        marker.touch()
        self.addCleanup(marker.unlink)
        launcher = self.tmp / ".local/bin/oc"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.touch()
        self.real.write_text('{"model":"personal/test"}')
        other = self.real.with_name("config.json")
        other.write_text(COMMENTED)
        self.addCleanup(other.unlink)
        real_read = Path.read_text

        def read(path, *args, **kwargs):
            if path in {self.real.with_name("config.json"), self.real, self.real.with_suffix(".jsonc"), launcher}:
                raise AssertionError("independent OpenCode files must stay private")
            return real_read(path, *args, **kwargs)

        with patch.object(Path, "read_text", read), patch.object(self.cp, "maybe_autofit") as fit:
            result = self.cp.collect_opencode()
            out = result.get("data", result)
            self.assertFalse(out["enabled"])
            self.assertTrue(out["real"]["present"])
            self.assertIsNone(out["real"]["default"])
            self.assertEqual(out["real"]["limits"], {})
            self.assertIsNone(out["fit"])
            fit.assert_not_called()

    def test_fit_tracks_the_effective_compaction_reserve_and_disabled_automation(self):
        marker = self.tmp / "cfg/opencode.major"
        marker.write_text("2\n")
        peer = self.real.with_suffix(".jsonc")
        for path in (marker, peer, self.real):
            self.addCleanup(path.unlink, missing_ok=True)
        for key, option in self.cp._NANO_OPTIONS.items():
            win, ctx, threshold = option["tokens"], {"128k": 129000, "256k": 259000, "512k": 519000, "1m": 1038000}[key], option["compaction"]
            name = "mistral-5-nano"
            limits = {"input": ctx - 1000, "context": ctx, "output": option["output"]}
            doc = {"model": f"{name}/{name}", "provider": {name: {"models": {name: {"limit": limits}}}},
                   "compaction": {"buffer": "4%"}}
            self.real.write_text(json.dumps(doc))
            info = {"served_model_name": name, "context_length": win, "max_total_num_tokens": 2 * win}
            def check(opts, ceiling=0):
                peer.write_text(json.dumps({"compaction": opts}))
                sample = {"data": {"info": info, "prompt_ceiling_tokens": ceiling}}
                with patch.dict(self.cp.STATE, {"engine_info": sample}), patch.object(self.cp, "maybe_autofit", return_value=None):
                    res = self.cp.collect_opencode()
                return res.get("data", res)["fit"]

            with self.subTest(key=key):
                managed = {"buffer": ctx - 1000 - threshold}
                out = check(managed)
                self.assertEqual(out["compacts_at"], threshold)
                self.assertEqual((out["prompt"], out["request"]), (ctx, ctx))
                self.assertTrue(out["ok"])
                self.assertFalse(check(managed, ctx - 1000)["ok"])
                self.assertEqual(check({})["compacts_at"], round((ctx - 1000) * 0.96))
                self.assertEqual(check({"reserved": 9090})["compacts_at"], ctx - 1000 - 9090)
                self.assertEqual(check({"reserved": 9090, "buffer": "2%"})["compacts_at"], round((ctx - 1000) * 0.98))
                self.assertIsNone(check({"auto": False})["compacts_at"])
                self.assertEqual(check({"buffer": win})["compacts_at"], self.cp._oc_fit().v2_ceiling(ctx, ctx - 1000))
                if key == "1m":
                    info["max_total_num_tokens"] = int(1010000 / self.cp.USABLE_FRAC)
                    self.assertFalse(check(managed)["ok"])

    def test_version_controls_legacy_defaults_and_partial_overrides(self):
        marker = self.tmp / "cfg/opencode.major"
        legacy = self.real.with_name("config.json")
        last = self.real.with_suffix(".jsonc")
        for path in (marker, legacy, last, self.real):
            path.unlink(missing_ok=True)
            self.addCleanup(path.unlink, missing_ok=True)
        legacy.write_text(COMMENTED)
        key = "qwen38/qwen3.8-27b"
        for major in ("1", "2"):
            marker.write_text(major + "\n# chosen")
            result = self.cp.collect_opencode()
            out = result.get("data", result)
            self.assertEqual(out["major_choice"], major)
            self.assertEqual(out["real"]["present"], major == "1")
            self.assertEqual(out["real"]["default"], key if major == "1" else None)
        self.real.write_text('{"provider":{"qwen38":{"models":{"qwen3.8-27b":{"limit":{"input":170000}}}}}}')
        last.write_text('{"model":"other/m","provider":{"qwen38":{"models":{"qwen3.8-27b":{"limit":{"output":64000}}}}}}')
        marker.write_text("1")
        result = self.cp.collect_opencode()
        real = result.get("data", result)["real"]
        self.assertEqual(real["default"], "other/m")
        self.assertEqual(real["limits"][key], {"context": 559000, "input": 170000, "output": 64000})

    def test_limits_cover_every_managed_provider_and_skip_personal_ones(self):
        providers = set(self.cp.lc.LANE_PROVIDER.values())
        self.assertIn("mistral-5-nano", providers)
        data = {p: {"models": {"m": {"limit": {"context": 131072}}}} for p in providers}
        data["personal"] = {"models": {"m": {"limit": {"context": 4096}}}}
        data["other"] = {"models": []}
        real = self.collect(json.dumps({"provider": data}))
        self.assertNotIn("error", real)
        self.assertEqual(real["limits"], {p + "/m": {"context": 131072, "output": None} for p in providers})

    def test_invalid_provider_does_not_hide_the_client_state(self):
        for block in (1, ["no"], {"qwen38": {"models": []}}, {"qwen38": {"models": {"m": {"limit": 1}}}},
                      {"qwen38": {"models": {"m": {"limit": {"context": "wrong"}}}}}):
            with self.subTest(block=block):
                real = self.collect(json.dumps({"provider": block, "model": "other/m"}))
                self.assertIn("error", real)
                self.assertEqual(real["default"], "other/m")

    def test_only_a_jsonc_is_a_present_config(self):
        self.real.unlink(missing_ok=True)
        other = self.real.with_suffix(".jsonc")
        other.write_text('// Personal settings\n{"model":"other/m"}')
        self.addCleanup(other.unlink)
        result = self.cp.collect_opencode()
        out = result.get("data", result)
        self.assertTrue(out["real"]["present"])
        self.assertEqual(out["real"]["default"], "other/m")

    def test_the_launcher_is_read_as_the_opencode_it_starts(self):
        # OpenCode 2's launcher, the default since v1.56.0, lifts no cap: the page read "output cap ?" (found 2026-11-30)
        oc = self.tmp / ".local" / "bin" / "oc"
        oc.parent.mkdir(parents=True, exist_ok=True)
        for text, want in (("#!/bin/bash\n# oc launcher installed by dgx-spark-qwen38: ...\n# This one starts OpenCode 2 (...)\n", (True, None, 2)),
                           ("#!/bin/bash\n# oc launcher installed by dgx-spark-qwen38\nexport OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=200000\n", (True, 200000, 1))):
            oc.write_text(text)
            out = self.cp.collect_opencode()
            got = out.get("data", out)["launcher"]
            self.assertEqual((got["ours"], got["cap"], got["major"]), want)
        oc.unlink()

    def test_comments_and_trailing_commas_are_read(self):
        real = self.collect(COMMENTED)
        self.assertNotIn("error", real)
        self.assertEqual(real["default"], "qwen38/qwen3.8-27b")
        self.assertEqual(real["limits"]["qwen38/qwen3.8-27b"], {"context": 559000, "output": 186000})

    def test_the_jsonc_beside_it_wins_as_opencode_merges_them(self):
        # opencode 2.3.2 on a home of its own (2026-11-30): the limit and the default of the .jsonc, the rest of the .json
        beside = self.real.with_suffix(".jsonc")
        self.addCleanup(beside.unlink, True)
        beside.write_text('// mine\n{"provider": {"qwen38": {"models": {"qwen3.8-27b": {"limit": {"context": 111000, "output": 1111}}}}}}')
        real = self.collect(COMMENTED)
        self.assertEqual((real["limits"]["qwen38/qwen3.8-27b"], real["default"]), ({"context": 111000, "output": 1111}, "qwen38/qwen3.8-27b"))
        beside.write_text('{"model": "openai/gpt-5"}')
        self.assertEqual(self.collect(COMMENTED)["default"], "openai/gpt-5")

    def test_the_input_is_read_where_it_is_declared_alone(self):
        # OpenCode 2's limits of the Qwen4 lane declare limit.input (oc-fit-limits.py v2_limits): read it there,
        # and only there, so every other lane's limits keep their shape (CI of v1.63, 2026-12-07)
        real = self.collect('{"provider": {"qwen4-35b": {"models": {"qwen4-35b-a3b": {"limit": '
                            '{"context": 1038000, "input": 973000, "output": 200000}}}}, "qwen38": {"models": '
                            '{"qwen3.8-27b": {"limit": {"context": 559000, "output": 186000}}}}}}')
        self.assertEqual(real["limits"]["qwen4-35b/qwen4-35b-a3b"], {"context": 1038000, "input": 973000, "output": 200000})
        self.assertEqual(real["limits"]["qwen38/qwen3.8-27b"], {"context": 559000, "output": 186000})

    def test_a_config_that_does_not_parse_says_so(self):
        real = self.collect('{"model": ')
        self.assertIn("error", real)
        self.assertIsNone(real["default"])

    def test_a_config_that_is_not_an_object_says_so(self):
        real = self.collect("[1, 2]")
        self.assertIn("not a JSON object", real["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
