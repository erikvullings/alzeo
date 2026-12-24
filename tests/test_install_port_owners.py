#!/usr/bin/env python3
"""install.sh lets a run go on when port 30000 is held by one of OUR engines, and refuses when another program holds it
("Port 30000 is already in use by another program"). It tells them apart by one docker inspect per lane, written by
hand: the Mistral 5 Nano lane (v1.70.0) was never added, so on a box where Nano served, every update stopped at that
line (found on the reference box, 2026-12-23). Every lane whose unit serves on the main port must be in that list."""
import pathlib
import re
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lanes"))
import lane_registry  # noqa: E402


def port_check():
    """The part of install.sh that tells our engines on $PORT from another program's."""
    inst = (REPO / "install.sh").read_text(encoding="utf-8")
    i = inst.index("# The port may be held by either of OUR engines")
    j = inst.index('die "Port $PORT is already in use by another program', i)
    return inst[i:j]


def lanes_on_the_main_port():
    """{unit: container} for each lane of the registry whose unit's engine serves on __PORT__, the main port. A unit
    that runs a launcher (the flash lane's) is read with it."""
    out = {}
    for lane in lane_registry.LANES.values():
        unit = lane.get("unit")
        template = REPO / "systemd" / f"{unit}.template" if unit else None
        if not template or not template.exists():
            continue
        text = template.read_text(encoding="utf-8")
        launcher = REPO / "systemd" / f"{unit[: -len('.service')]}-launch.sh.template"
        if launcher.exists():
            text += launcher.read_text(encoding="utf-8")
        if re.search(r"--port[ =]+__PORT__\b", text):
            names = re.findall(r"--name (qwen38-[a-z0-9-]+)", text)
            out[unit] = names[0] if names else unit[: -len(".service")]
    return out


class EveryEngineOnTheMainPortIsKnown(unittest.TestCase):
    def test_each_lane_served_on_the_main_port_is_told_apart_from_another_program(self):
        known = set(re.findall(r"docker inspect (qwen38-[a-z0-9-]+)", port_check()))
        main = lanes_on_the_main_port()
        self.assertIn("qwen38-mistral-5-nano.service", main, "the lane this was found on")
        self.assertIn("qwen38-flash.service", main, "the lane whose port is in its launcher")
        missing = sorted(c for c in main.values() if c not in known)
        self.assertEqual(missing, [], "lanes served on the main port that install.sh takes for another program")

    def test_the_nano_note_says_it_serves_and_the_run_goes_on(self):
        block = port_check()
        self.assertIn("docker inspect qwen38-mistral-5-nano --format '{{join .Args \" \"}}'", block)
        self.assertIn('echo "Note: the Mistral 5 Nano lane is serving on :$PORT; this run updates the lanes beside it."',
                      block)


if __name__ == "__main__":
    unittest.main()
