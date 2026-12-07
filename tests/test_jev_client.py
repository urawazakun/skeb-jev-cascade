import math
import unittest

from _bootstrap import ROOT  # noqa: F401
from jev_client import (
    JevPrompt,
    LlamaServerJevBackend,
    MockJevBackend,
    StrataJevBackend,
    build_prefix,
    make_jev_backend,
    parse_candidates,
    score_from_payload,
)

RULES = "RULESET\n" + "rule line\n" * 40
POST = "オリキャラの立ち絵をお願いします。予算の相談をしたいです。"


def fake_response(p_yes=0.9, prompt_tokens=1234, cached=1000, include_logprobs=True):
    if not include_logprobs:
        return {"choices": [{"message": {"content": "Yes"}}], "usage": {"prompt_tokens": prompt_tokens}}
    lp_yes = math.log(p_yes)
    lp_no = math.log(1.0 - p_yes)
    return {
        "choices": [
            {
                "message": {"content": "Yes"},
                "logprobs": {
                    "content": [
                        {
                            "token": " Yes",
                            "logprob": lp_yes,
                            "top_logprobs": [
                                {"token": " Yes", "logprob": lp_yes},
                                {"token": " No", "logprob": lp_no},
                                {"token": " Maybe", "logprob": -9.0},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": prompt_tokens, "prompt_tokens_details": {"cached_tokens": cached}},
    }


class PromptTests(unittest.TestCase):
    def test_static_prefix_identical_across_hops(self):
        p1 = build_prefix(RULES, POST)
        p2 = build_prefix(RULES, POST)
        self.assertEqual(p1.static_hash(), p2.static_hash())
        m1 = p1.messages("Question A?")
        m2 = p2.messages("Question B?")
        self.assertEqual(m1[0], m2[0])
        self.assertTrue(m1[1]["content"].startswith(f"TARGET POST:\n{POST}"))
        common = m1[1]["content"].split("[QUESTION]")[0]
        self.assertIn(common, m2[1]["content"])

    def test_hash_changes_with_post_and_rules(self):
        a = build_prefix(RULES, POST).static_hash()
        b = build_prefix(RULES, POST + "追記").static_hash()
        c = build_prefix(RULES + "extra", POST).static_hash()
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)

    def test_completion_mode(self):
        p = build_prefix(RULES, POST, mode="completion")
        text = p.completion_prompt("Is it risky?")
        self.assertTrue(text.startswith(p.static_text()))
        self.assertIn("[QUESTION]", text)

    def test_bad_mode(self):
        with self.assertRaises(Exception):
            build_prefix(RULES, POST, mode="xml")


class PayloadTests(unittest.TestCase):
    def test_payload_flags(self):
        captured = {}

        def transport(url, payload, headers, timeout):
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = headers
            return fake_response()

        be = StrataJevBackend("http://127.0.0.1:8080", "test-model", transport=transport)
        prompt = build_prefix(RULES, POST)
        node = {"id": "n1", "question": "Is this risky?"}
        score = be.score(prompt, node)
        pl = captured["payload"]
        self.assertEqual(pl["max_tokens"], 1)
        self.assertEqual(pl["temperature"], 0.0)
        self.assertIs(pl["logprobs"], True)
        self.assertEqual(pl["top_logprobs"], 20)
        self.assertIs(pl["cache_prompt"], True)
        self.assertFalse(pl["stream"])
        self.assertEqual(pl["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(pl["model"], "test-model")
        self.assertTrue(captured["url"].endswith("/v1/chat/completions"))
        self.assertEqual(score.prompt_tokens, 1234)
        self.assertEqual(score.cached_tokens, 1000)

    def test_payload_has_no_credentials(self):
        captured = {}

        def transport(url, payload, headers, timeout):
            captured["payload"] = payload
            captured["headers"] = headers
            return fake_response()

        be = LlamaServerJevBackend(
            "http://127.0.0.1:8081", "m", api_key_env="SKEB_TEST_KEY", transport=transport
        )
        be.score(build_prefix(RULES, POST), {"id": "n", "question": "q?"})
        self.assertNotIn("Authorization", captured["headers"])
        self.assertNotIn("api_key", str(captured["payload"]).lower())
        self.assertNotIn("SKEB_TEST_KEY", repr(be))

    def test_endpoint_normalisation(self):
        self.assertEqual(
            StrataJevBackend("http://x:1/v1").endpoint(), "http://x:1/v1/chat/completions"
        )
        self.assertEqual(
            StrataJevBackend("http://x:1").endpoint(), "http://x:1/v1/chat/completions"
        )
        self.assertEqual(
            StrataJevBackend("http://x:1", mode="completion").endpoint(),
            "http://x:1/v1/completions",
        )


class ScoringTests(unittest.TestCase):
    def test_probability_math(self):
        s = score_from_payload("n", fake_response(p_yes=0.9))
        expected = math.exp(math.log(0.9)) / (math.exp(math.log(0.9)) + math.exp(math.log(0.1)))
        self.assertAlmostEqual(s.p_yes, expected, places=5)
        self.assertFalse(s.low_confidence)

    def test_missing_logprobs_is_low_confidence(self):
        s = score_from_payload("n", fake_response(include_logprobs=False))
        self.assertEqual(s.p_yes, 0.5)
        self.assertTrue(s.low_confidence)

    def test_token_variants_summed(self):
        payload = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "Yes",
                                "top_logprobs": [
                                    {"token": "Yes", "logprob": math.log(0.4)},
                                    {"token": "Y", "logprob": math.log(0.3)},
                                    {"token": "No", "logprob": math.log(0.2)},
                                    {"token": "N", "logprob": math.log(0.1)},
                                ],
                            }
                        ]
                    }
                }
            ]
        }
        s = score_from_payload("n", payload)
        self.assertAlmostEqual(s.p_yes, 0.7, places=6)
        self.assertGreater(s.confidence, 0.99)

    def test_malformed_response_raises(self):
        with self.assertRaises(Exception):
            parse_candidates({"nope": 1})


class MockTests(unittest.TestCase):
    def test_script_and_determinism(self):
        be = MockJevBackend(script={"n": 0.25})
        p = build_prefix(RULES, POST)
        a = be.score(p, {"id": "n", "question": "q?"})
        b = be.score(p, {"id": "n", "question": "q?"})
        self.assertEqual(a.p_yes, 0.25)
        self.assertEqual(a.p_yes, b.p_yes)
        self.assertEqual(be.calls, 2)

    def test_script_list_is_consumed(self):
        be = MockJevBackend(script={"n": [0.9, 0.1]})
        p = build_prefix(RULES, POST)
        self.assertEqual(be.score(p, {"id": "n", "question": "q?"}).p_yes, 0.9)
        self.assertEqual(be.score(p, {"id": "n", "question": "q?"}).p_yes, 0.1)

    def test_prefix_hash_constant_across_nodes(self):
        be = MockJevBackend()
        p = build_prefix(RULES, POST)
        for nid in ("a", "b", "c"):
            be.score(p, {"id": nid, "question": "q?"})
        self.assertEqual(len(be.seen_prefix_hashes), 1)

    def test_factory(self):
        self.assertIsInstance(make_jev_backend("mock"), MockJevBackend)
        self.assertIsInstance(
            make_jev_backend("strata", base_url="http://127.0.0.1:1"), StrataJevBackend
        )
        self.assertIsInstance(
            make_jev_backend("llama", base_url="http://127.0.0.1:1"), LlamaServerJevBackend
        )


if __name__ == "__main__":
    unittest.main()
