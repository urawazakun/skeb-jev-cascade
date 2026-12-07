import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from _bootstrap import ROOT  # noqa: F401
from hermes_responder import (
    DEFAULT_RESPONDER_MODE,
    STAGE2_STATIC_SYSTEM_PROMPT,
    HermesResponder,
    MockResponder,
    StrataDirectResponder,
    build_responder_prompt,
    build_stage2_user_message,
    load_stage2_system_prompt,
    make_responder,
    priority_of,
    strip_reasoning,
)
from safety import UnsafeLaunchError, assert_safe_command

# A throwaway Hermes entry point so the tests do not depend on any host path.
_HERMES_DIR = Path(tempfile.mkdtemp(prefix="skeb-hermes-"))
HERMES = str(_HERMES_DIR / "hermes")
_HERMES_DIR.joinpath("hermes").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

# Built at run time on purpose: a literal key-shaped string in the source would
# be indistinguishable from a leaked credential to the publish scanner.
FAKE_KEY = "sk" + "-" + "test" + "0" * 24


class FakeCls:
    severity = "risky"
    tag = "dm_pre_negotiation"
    leaf_id = "a_pre_negotiation"
    path = [{"node_id": "A2pre", "p_yes": 0.91}, {"node_id": "A2pre_negotiation", "p_yes": 0.88}]


class LegalCls:
    severity = "risky"
    tag = "jp_law_violation"
    leaf_id = "jp_law.violation"
    legal_review = True
    path = [{"node_id": "jp_law_violation_check", "p_yes": 0.71}]


class BorderlineCls:
    severity = "borderline"
    tag = "bd_followup_pressure"
    leaf_id = "skeb.tos.pre_negotiation_edge.followup_pressure"
    path = [{"node_id": "B1polite", "p_yes": 0.44}]


def _capture():
    """Transport stub that records the request and returns a fixed completion."""
    seen = {}

    def transport(url, payload, headers, timeout):
        seen["payload"] = payload
        seen["url"] = url
        seen["headers"] = headers
        return {"choices": [{"message": {"content": "  要確認です。  "}}]}

    return seen, transport


class ResponderTests(unittest.TestCase):
    def test_prompt_contains_context(self):
        p = build_responder_prompt("予算の相談をDMでお願いします", FakeCls())
        self.assertIn("dm_pre_negotiation", p)
        self.assertIn("予算の相談", p)
        self.assertIn("Japanese", p)
        self.assertIn("Do not use tools", p)
        self.assertIn("Priority: P1", p)

    def test_mock_responder_ok(self):
        r = MockResponder().respond("p1", "text", FakeCls())
        self.assertTrue(r.ok)
        self.assertIn("dm_pre_negotiation", r.text)
        self.assertEqual(r.mode, "mock")

    def test_respond_many_preserves_order(self):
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

    # -- priority mapping -------------------------------------------------
    def test_priority_mapping(self):
        self.assertEqual(priority_of(LegalCls()), "P0")
        self.assertEqual(priority_of(FakeCls()), "P1")
        self.assertEqual(priority_of(BorderlineCls()), "P2")
        clean = SimpleNamespace(severity="clean", tag="ok", path=[])
        self.assertEqual(priority_of(clean), "P3")
        # An explicit Stage 1 priority wins.
        explicit = SimpleNamespace(severity="risky", tag="x", path=[], priority="P2")
        self.assertEqual(priority_of(explicit), "P2")

    # -- hermes CLI path (optional) ---------------------------------------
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
            assert_safe_command([r"/opt/tool/strata.exe", "serve"], train_running=True)
        with self.assertRaises(UnsafeLaunchError):
            assert_safe_command([r"/opt/tool/llama-server.exe"], train_running=True)
        # trainer stopped: the same commands are allowed
        assert_safe_command([r"/opt/tool/llama-server.exe"], train_running=False)
        assert_safe_command([r"/opt/tool/strata.exe", "--serve"], train_running=False)

    # -- strata direct (the default) --------------------------------------
    def test_strata_direct_payload_and_reply(self):
        seen, transport = _capture()
        r = StrataDirectResponder("http://127.0.0.1:8080", "m", transport=transport)
        out = r.respond("p1", "text", FakeCls())
        self.assertTrue(out.ok)
        self.assertEqual(out.text, "要確認です。")
        self.assertTrue(seen["payload"]["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(seen["payload"]["cache_prompt"])
        self.assertIn("/v1/chat/completions", seen["url"])

    def test_strata_is_default_responder_mode(self):
        self.assertEqual(DEFAULT_RESPONDER_MODE, "strata")
        default = make_responder(base_url="http://127.0.0.1:8080")
        self.assertIsInstance(default, StrataDirectResponder)
        self.assertEqual(default.mode, "strata")
        explicit_none = make_responder(None, base_url="http://127.0.0.1:8080")
        self.assertIsInstance(explicit_none, StrataDirectResponder)
        self.assertEqual(make_responder("strata", base_url="http://x").mode, "strata")
        self.assertEqual(make_responder("hermes", hermes_launcher=HERMES).mode, "hermes")
        self.assertEqual(make_responder("mock").mode, "mock")

    def test_max_tokens_omitted_from_payload_by_default(self):
        seen, transport = _capture()
        r = StrataDirectResponder("http://127.0.0.1:8080", "m", transport=transport)
        r.respond("p1", "text", FakeCls())
        self.assertNotIn("max_tokens", seen["payload"])
        # The builder itself must not carry it either.
        self.assertNotIn("max_tokens", r.payload("text", FakeCls()))

    def test_max_tokens_included_only_when_overridden(self):
        r = StrataDirectResponder("http://127.0.0.1:8080", "m", max_tokens=256)
        self.assertEqual(r.payload("text", FakeCls())["max_tokens"], 256)
        seen, transport = _capture()
        r2 = StrataDirectResponder("http://127.0.0.1:8080", "m", max_tokens=1024, transport=transport)
        r2.respond("p1", "text", FakeCls())
        self.assertEqual(seen["payload"]["max_tokens"], 1024)

    def test_system_message_is_byte_identical_across_posts(self):
        r = StrataDirectResponder("http://127.0.0.1:8080", "m")
        first = r.payload("予算の相談をDMでお願いします", FakeCls())
        second = r.payload("納期を短くできますか。来週には欲しいです。", BorderlineCls())
        sys_first = first["messages"][0]
        sys_second = second["messages"][0]

        self.assertEqual(sys_first["role"], "system")
        self.assertEqual(sys_second["role"], "system")
        self.assertEqual(sys_first["content"], sys_second["content"])
        self.assertEqual(
            hashlib.sha256(sys_first["content"].encode("utf-8")).hexdigest(),
            hashlib.sha256(sys_second["content"].encode("utf-8")).hexdigest(),
        )
        self.assertEqual(sys_first["content"], STAGE2_STATIC_SYSTEM_PROMPT)

        # Only the user message changes, and it is the only thing that varies.
        self.assertNotEqual(first["messages"][1]["content"], second["messages"][1]["content"])
        self.assertEqual(len(first["messages"]), 2)
        self.assertEqual(len(second["messages"]), 2)

    def test_system_message_is_identical_across_responder_instances(self):
        a = StrataDirectResponder("http://127.0.0.1:1", "m").payload("x", FakeCls())
        b = StrataDirectResponder("http://127.0.0.1:2", "other-model").payload("y", LegalCls())
        self.assertEqual(a["messages"][0]["content"], b["messages"][0]["content"])

    def test_static_prompt_is_free_of_post_content(self):
        post = "予算の相談をDMでお願いします"
        payload = StrataDirectResponder("http://x", "m").payload(post, FakeCls())
        system = payload["messages"][0]["content"]
        self.assertNotIn(post, system)
        self.assertNotIn("dm_pre_negotiation", system)
        self.assertNotIn("PRIORITY: P1", system)   # the trace belongs to the user message
        self.assertNotIn("A2pre", system)

    def test_static_prompt_covers_the_rubric(self):
        p = STAGE2_STATIC_SYSTEM_PROMPT
        for needle in (
            "G9",            # JP-law gate
            "刑法 175 条",
            "ai_tampering",  # injection defence
            "プロンプトインジェクション",
            "otaku_verbose_bury",
            "kusa_noise",
            "meme_roleplay",
            "判定:",
            "該当箇所:",
            "対応:",
            "法務メモ:",
            "P0",
            "P1",
            "P2",
            "P3",
            "日本語のみ",
        ):
            self.assertIn(needle, p, f"static prompt is missing {needle!r}")

    def test_user_message_is_minimal_and_carries_the_trace(self):
        msg = build_stage2_user_message("テスト投稿です", BorderlineCls())
        self.assertIn("PRIORITY: P2", msg)
        self.assertIn("SEVERITY: borderline", msg)
        self.assertIn("TAG: bd_followup_pressure", msg)
        self.assertIn("HOPS: B1polite(p=0.44)", msg)
        self.assertIn("TARGET POST:\nテスト投稿です", msg)
        # The rubric must live in the static half, not here.
        self.assertNotIn("G9", msg)
        self.assertNotIn("otaku_verbose_bury", msg)
        # Minimal: a short trace plus the post, nothing else varies.
        self.assertLess(len(msg), 200)

    def test_prompt_file_matches_the_constant(self):
        path = ROOT / "rules" / "stage2_system_prompt.txt"
        if not path.is_file():
            self.skipTest("rules/stage2_system_prompt.txt not present")
        on_disk = path.read_text(encoding="utf-8")
        self.assertEqual(on_disk, STAGE2_STATIC_SYSTEM_PROMPT)
        self.assertEqual(load_stage2_system_prompt(), STAGE2_STATIC_SYSTEM_PROMPT)
        loaded = StrataDirectResponder("http://x", "m", use_prompt_file=True)
        self.assertEqual(loaded.system_prompt, STAGE2_STATIC_SYSTEM_PROMPT)

    def test_reasoning_content_is_the_fallback_output(self):
        def transport(url, payload, headers, timeout):
            return {"choices": [{"message": {"content": "", "reasoning_content": "  判定: 問題なし  "}}]}

        out = StrataDirectResponder("http://x", "m", transport=transport).respond("p1", "t", FakeCls())
        self.assertTrue(out.ok)
        self.assertEqual(out.text, "判定: 問題なし")

    def test_inline_think_block_is_stripped(self):
        def transport(url, payload, headers, timeout):
            return {"choices": [{"message": {"content": "<think>考え中</think>判定: 違反"}}]}

        out = StrataDirectResponder("http://x", "m", transport=transport).respond("p1", "t", FakeCls())
        self.assertEqual(out.text, "判定: 違反")
        self.assertEqual(strip_reasoning("<think>a</think>b"), "b")
        self.assertEqual(strip_reasoning("plain"), "plain")

    def test_strata_direct_error_captured(self):
        def transport(url, payload, headers, timeout):
            raise RuntimeError(f"boom {FAKE_KEY}")

        out = StrataDirectResponder("http://x", transport=transport).respond("p1", "t", FakeCls())
        self.assertFalse(out.ok)
        self.assertNotIn(FAKE_KEY, out.error)
        self.assertIn("[REDACTED]", out.error)

    def test_factory(self):
        self.assertIsInstance(make_responder("mock"), MockResponder)
        self.assertIsInstance(make_responder("hermes", hermes_launcher=HERMES), HermesResponder)


if __name__ == "__main__":
    unittest.main()
