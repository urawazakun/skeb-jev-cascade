import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from _bootstrap import ROOT  # noqa: F401
from hermes_responder import (
    HermesResponder,
    MockResponder,
    StrataDirectResponder,
    build_responder_prompt,
    make_responder,
)
from safety import UnsafeLaunchError, assert_safe_command

# A throwaway Hermes entry point so the tests do not depend on any host path.
_HERMES_DIR = Path(tempfile.mkdtemp(prefix="skeb-hermes-"))
HERMES = str(_HERMES_DIR / "hermes")
_HERMES_DIR.joinpath("hermes").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")


class FakeCls:
    severity = "risky"
    tag = "dm_pre_negotiation"
    leaf_id = "a_pre_negotiation"
    path = [{"node_id": "A2pre", "p_yes": 0.91}, {"node_id": "A2pre_negotiation", "p_yes": 0.88}]


class ResponderTests(unittest.TestCase):
    def test_prompt_contains_context(self):
        p = build_responder_prompt("予算の相談をDMでお願いします", FakeCls())
        self.assertIn("dm_pre_negotiation", p)
        self.assertIn("予算の相談", p)
        self.assertIn("Japanese", p)
        self.assertIn("Do not use tools", p)

    def test_mock_responder_ok(self):
        r = MockResponder().respond("p1", "text", FakeCls())
        self.assertTrue(r.ok)
        self.assertIn("dm_pre_negotiation", r.text)
        self.assertEqual(r.mode, "mock")

    def test_respond_many_preserves_order(self):
        class Ordered:
            mode = "test"

            def __init__(self):
                self.order = []

            def respond(self, post_id, text, cls):
                self.order.append(post_id)
                from hermes_responder import ResponderResult
                return ResponderResult(post_id=post_id, mode="test", ok=True, text=post_id)

            def respond_many(self, items, fail_fast=False):
                from hermes_responder import ResponderResult
                return [ResponderResult(post_id=pid, mode="test", ok=True, text=pid)
                        for pid, _, _ in items]

        base = MockResponder()
        items = [("a", "t", FakeCls()), ("b", "t", FakeCls()), ("c", "t", FakeCls())]
        out = base.respond_many(items)
        self.assertEqual([r.post_id for r in out], ["a", "b", "c"])

    def test_order_violation_detected(self):
        class Reverser(MockResponder):
            def respond(self, post_id, text, cls):
                from hermes_responder import ResponderResult
                return ResponderResult(post_id="wrong", mode="x", ok=True, text="")

        with self.assertRaises(RuntimeError):
            Reverser().respond_many([("a", "t", FakeCls())])

    def test_hermes_command_is_safe(self):
        resp = HermesResponder(HERMES)
        cmd = resp._command("hello")
        assert_safe_command(cmd)  # must not raise
        self.assertIn("--oneshot", cmd)
        self.assertIn("-Q", cmd)
        self.assertTrue(str(cmd[1]).lower().endswith("hermes"))
        joined = " ".join(cmd).lower()
        self.assertNotIn("strata", joined)
        self.assertNotIn("llama-server", joined)

    def test_hermes_rejects_foreign_launcher(self):
        with self.assertRaises(ValueError):
            HermesResponder(r"/opt/tool/llama-server.exe")

    def test_safe_command_blocks_servers_only_while_trainer_runs(self):
        with self.assertRaises(UnsafeLaunchError):
            assert_safe_command([r"/opt/tool/strata.exe", "serve"],
                                train_running=True)
        with self.assertRaises(UnsafeLaunchError):
            assert_safe_command([r"/opt/tool/llama-server.exe"], train_running=True)
        # trainer stopped: the same commands are allowed
        assert_safe_command([r"/opt/tool/llama-server.exe"], train_running=False)
        assert_safe_command([r"/opt/tool/strata.exe", "--serve"], train_running=False)

    def test_strata_direct_payload_and_reply(self):
        seen = {}

        def transport(url, payload, headers, timeout):
            seen["payload"] = payload
            seen["url"] = url
            return {"choices": [{"message": {"content": "  要確認です。  "}}]}

        r = StrataDirectResponder("http://127.0.0.1:8080", "m", transport=transport)
        out = r.respond("p1", "text", FakeCls())
        self.assertTrue(out.ok)
        self.assertEqual(out.text, "要確認です。")
        self.assertFalse(seen["payload"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(seen["payload"]["max_tokens"], 512)
        self.assertIn("/v1/chat/completions", seen["url"])

    def test_strata_direct_error_captured(self):
        def transport(url, payload, headers, timeout):
            raise RuntimeError("boom sk-secretvalue1234567890")

        out = StrataDirectResponder("http://x", transport=transport).respond("p1", "t", FakeCls())
        self.assertFalse(out.ok)
        self.assertNotIn("sk-secretvalue", out.error)
        self.assertIn("[REDACTED]", out.error)

    def test_factory(self):
        self.assertIsInstance(make_responder("mock"), MockResponder)
        self.assertIsInstance(make_responder("hermes", hermes_launcher=HERMES), HermesResponder)


if __name__ == "__main__":
    unittest.main()
