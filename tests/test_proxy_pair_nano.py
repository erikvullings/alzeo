"""Nano context compatibility on two isolated loopback proxies."""

import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pairbox import PairFixture, TEST_REV  # noqa: E402

NAME = "mistral-5-nano"
CHAT = "/v1/chat/completions"
WINDOW = "X-Alzeo-Pair-Window"


class NanoWindows(PairFixture, unittest.TestCase):
    MODELS = ((NAME,), (NAME,))
    INPROC = True

    def test_receiving_proxy_rechecks_the_serving_window(self):
        for requested, code in (("1048576", 409), ("131072", 409), ("?", 409), ("262144", 200)):
            marker = "window-" + requested
            with self.subTest(expected=requested):
                status, out = self.tls_call(
                    self.pport1, CHAT, self.chat(NAME, user=marker),
                    headers={"X-Alzeo-Pair-Checkpoint": TEST_REV, WINDOW: requested},
                )[:2]
                self.assertEqual(status, code, out[:150])
                if code == 409:
                    self.assertIn(b"model_not_served", out)
                    self.assertNotIn(marker, self.E1.users)

    def test_sharing_requires_compatible_windows_and_rechecks_after_reload(self):
        p = self.mod
        peer = p.pair_conf()["peers"][0]
        self.assertIn(NAME, p.served_models())
        self.assertIn(NAME, p.peer_models(peer, fresh=True))
        current = p._PAIR_MODELS[peer["name"]].copy()

        # With one request in flight here and none on the peer, a fresh conversation
        # would normally be sent there. Both fixture servers currently serve 256K.
        for here, there, target in ((262144, 131072, 1), (262144, 1048576, 1), (262144, None, 1),
                                    (1048576, 1048576, 1), (262144, 262144, 2)):
            marker = f"nano-{here}-{there}"
            advertised = {**current, "rows": [{"id": NAME, "max_model_len": there}], "running": 0}
            with self.subTest(local=here, peer=there), patch.dict(p._PAIR_MODELS, {peer["name"]: advertised}), \
                    patch.dict(p._SERVED, window=here), patch.object(p, "_peer_models_soon"), \
                    patch.object(p, "pair_load", side_effect=lambda box, conf: int(box == "spark1")):
                status, out = self.call(CHAT, self.chat(NAME, user=marker), headers={WINDOW: "1"})[:2]
                self.assertEqual(status, 200, out[:150])
                self.assertEqual((marker in self.E1.users, marker in self.E2.users), (target == 1, target == 2))


if __name__ == "__main__":
    unittest.main()
