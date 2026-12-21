"""Nano leads Now and Lanes. Check the order, badges and card art in the page sources."""
import hashlib
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "dashboard" / "static"
BASE = (STATIC / "js" / "base.js").read_text(encoding="utf-8")
NOW = (STATIC / "js" / "now.js").read_text(encoding="utf-8")
LANES = (STATIC / "js" / "lanes.js").read_text(encoding="utf-8")
CSS = (STATIC / "css" / "cockpit.css").read_text(encoding="utf-8")
LOGOS = STATIC / "img" / "logos"


def js_set(src, name):
    """The members of `const NAME = new Set([...]);`, or None when the page has no such set."""
    m = re.search(rf"^const {name} = new Set\(\[([^\]]*)\]\);", src, re.M)
    return {x.strip() for x in m.group(1).split(",") if x.strip()} if m else None


def soons():
    """The Now view's cards to come, as its SOONS table writes them."""
    m = re.search(r"^const SOONS = \[(.*?)^\];", NOW, re.M | re.S)
    return m.group(1) if m else ""


class TopOfTheRack(unittest.TestCase):
    def test_deepseek_and_cyber_frost_follow_the_two_qwen4_lanes(self):
        units = re.search(r"^const LANE_UNITS = \[([^\]]*)\]", BASE, re.M).group(1).split(", ")
        self.assertEqual(units[:5], ["MISTRAL_5_NANO_UNIT", "QWEN4_35B_UNIT", "QWEN4_35B_FP8_UNIT", "DEEPSEEK_V41_UNIT", "CYBER_FROST_35B_UNIT"])
        self.assertEqual(len(units), len(set(units)), "a lane listed twice")

    def test_nano_and_deepseek_say_new_and_beta(self):
        self.assertEqual(js_set(BASE, "NEW_LANES"), {"MISTRAL_5_NANO_UNIT", "DEEPSEEK_V41_UNIT"})
        self.assertEqual(js_set(BASE, "BETA_LANES"), {"MISTRAL_5_NANO_UNIT", "DEEPSEEK_V41_UNIT"})
        # both views draw a card's pills from one place, New before Beta
        self.assertIn("lanePills(unit)", NOW)
        self.assertIn("lanePills(unit)", LANES)
        body = BASE[BASE.index("function lanePills("):]
        body = body[:body.index("\n}\n")]
        self.assertLess(body.index("newPill()"), body.index("betaPill()"))

    def test_qwens_art_stays_behind_qwen4s_card_alone(self):
        self.assertEqual(js_set(BASE, "ART_LANES"), {"QWEN4_35B_UNIT"})
        for name, src in (("now.js", NOW), ("lanes.js", LANES)):
            self.assertNotRegex(src, r"NEW_LANES\.has\(unit\)[^\n]*fresh", name)
            self.assertRegex(src, r"ART_LANES\.has\(unit\)[^\n]*fresh", name)

    def test_deepseeks_mark_is_its_whale(self):
        svg = (LOGOS / "deepseek.svg").read_text(encoding="utf-8")
        self.assertNotIn("<text", svg)                 # the DS badge drawn for v1.69.0
        self.assertIn('fill="#4D6BFE"', svg)           # DeepSeek's blue
        head = svg[:svg.index(">")]
        for attr in ("width=", "height=", "style="):
            self.assertNotIn(attr, head, "the stylesheet sizes a mark, as it sizes the others")
        self.assertEqual(hashlib.sha256(svg.encode()).hexdigest(),
                         "969557225378828fd7e2cd67ec71380751597bb9520fab33c8f9f24eeebff099")
        # where it comes from, and the sha256 of the file as its set publishes it
        notice = (LOGOS / "NOTICE.md").read_text(encoding="utf-8")
        self.assertIn("icons/deepseek-color.svg", notice)
        self.assertIn("deba5f98a5c1796e20fcac3149bcd7eb8a32f0bdd04d048819400b1f28bd1439", notice)

    def test_nano_has_its_own_art_and_only_qwen4_27b_is_still_announced(self):
        block = soons()
        self.assertEqual(re.findall(r"title: '([^']+)'", block), ["Qwen4 27B"])
        for page in (NOW, LANES):
            self.assertRegex(page, r"MISTRAL_5_NANO_UNIT[^\n]*nano-art")
        self.assertRegex(block, r"maker: 'qwen', art: true, title: 'Qwen4 27B'")
        # each card follows the one before it, the first the rack's first bay
        self.assertRegex(NOW, r"SOON_BAYS\.forEach\(b => \{ if \(after\.nextSibling !== b\) rack\.insertBefore\(b, after\.nextSibling\); after = b; \}\)")

    def test_a_card_to_come_without_art_wears_none_of_qwens(self):
        # in every theme and at every width: the paper theme's rule outranks a plain .bay.soon.plain
        for sel in (r"\.bay\.soon\.plain, button\.bay\.soon\.plain:hover",
                    r":root\[data-theme=\"paper\"\] \.bay\.soon\.plain, :root\[data-theme=\"paper\"\] button\.bay\.soon\.plain:hover"):
            m = re.search(sel + r"\{([^}]*)\}", CSS)
            self.assertIsNotNone(m, sel)
            self.assertNotIn("qwen4-27b.webp", m.group(1))
            self.assertIn("background:var(--surface)", m.group(1).replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
