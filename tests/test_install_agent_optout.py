"""Run the real API-only installer branch with private units and no host service access."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AgentOptOut(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.home = Path(work.name)
        self.cfg = self.home / ".config/qwen38"
        self.cfg.mkdir(parents=True)
        self.off = self.cfg / "opencode.off"
        self.generated = self.cfg / "opencode.json"
        self.generated.write_text('{"provider":{}}\n')
        self.personal = self.home / ".config/opencode/opencode.jsonc"
        self.personal.parent.mkdir()
        self.personal.write_text('// my settings\n{"model":"mine/model"}\n')
        self.units = self.home / "units"
        self.units.mkdir()
        self.web = self.units / "opencode-web.service"
        template = (ROOT / "dashboard/opencode-web.service.template").read_text()
        self.web.write_text(template.replace("__HOME__", str(self.home)).replace("__USER__", "tester"))
        self.dashboard = self.units / "qwen38-dashboard.service"
        self.dashboard.write_text("ExecStart=/usr/bin/python3 /checkout/dashboard/cockpit.py\n"
                                  "Environment=COCKPIT_AGENT_PORT=30555\n")
        install = (ROOT / "install.sh").read_text()
        start = install.index('  step "7/10 opencode integration: off"')
        self.branch = install[start:install.index("\nelse\nrm -f \"$OC_OFF_MARK\"", start)].replace(
            "/etc/systemd/system", str(self.units))

    def disable(self, *, status="active", enabled="enabled", service=True, failure=False, custom=False):
        script = r'''
set -euo pipefail
step(){ echo "$*"; }
die(){ echo "$*"; exit 1; }
id(){ echo tester; }
cockpit_job_runs(){ return 1; }
systemctl(){
  case "$1" in
    show) printf 'FragmentPath=%s\nDropInPaths=%s\nActiveState=%s\nUnitFileState=%s\n' "$WEB" "$DROP" "$STATE" "$ENABLED" ;;
    is-active) [ "$STATE" = active ] ;;
    *) exit 44 ;;
  esac
}
sudo(){ echo "sudo $*"; [ "$FAIL" = 0 ]; }
CONFIG_DIR="$HOME/.config/qwen38"
OC_OFF_MARK="$CONFIG_DIR/opencode.off"
REPO_DIR=/checkout
NO_OPENCODE=1
''' + self.branch
        result = subprocess.run(["bash", "-c", script], timeout=5, capture_output=True, text=True,
                                env={"HOME": str(self.home), "PATH": "/usr/bin:/bin", "WEB": str(self.web),
                                     "STATE": status, "ENABLED": enabled, "NO_SERVICE": str(int(not service)),
                                     "FAIL": str(int(failure)), "DROP": "personal.conf" if custom else ""})
        self.assertEqual(self.personal.read_text(), '// my settings\n{"model":"mine/model"}\n')
        self.assertEqual(result.returncode, int(failure), result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_existing_web_stops_before_removing_config_and_does_not_return_on_update(self):
        first = self.disable()
        self.assertIn("sudo systemctl disable --now opencode-web.service", first)
        self.assertIn("sudo systemctl try-restart qwen38-dashboard.service", first)
        self.assertTrue(self.off.is_file())
        self.assertFalse(self.generated.exists())
        self.assertNotIn("sudo ", self.disable(status="inactive", enabled="disabled"))
        self.assertIn("ConditionPathExists=!" + str(self.off), self.web.read_text())
        self.assertIn("opencode.off", (ROOT / "dashboard/install-agent.sh").read_text())

    def test_a_failed_stop_preserves_the_configuration(self):
        self.disable(failure=True)
        self.assertTrue(self.generated.exists())
        self.assertFalse(self.off.exists())

    def test_inactive_enabled_unit_and_disabled_running_unit(self):
        for state, enabled in (("inactive", "enabled"), ("active", "disabled")):
            self.assertIn("disable --now opencode-web.service", self.disable(status=state, enabled=enabled))

    def test_personal_web_and_custom_dropins_stay_untouched(self):
        self.assertNotIn("disable --now", self.disable(custom=True))
        self.assertTrue(self.generated.exists())
        self.web.write_text("ExecStart=/personal/web serve\n")
        self.assertNotIn("disable --now", self.disable())
        self.assertEqual(self.web.read_text(), "ExecStart=/personal/web serve\n")

    def test_no_service_keeps_the_live_config_without_privileged_operations(self):
        self.assertNotIn("sudo ", self.disable(service=False))
        self.assertTrue(self.generated.exists())

    def test_clean_box(self):
        self.web.unlink()
        self.dashboard.unlink()
        self.assertNotIn("sudo ", self.disable())
        self.assertFalse(self.generated.exists())
        self.assertTrue(self.off.is_file())


if __name__ == "__main__":
    unittest.main()
