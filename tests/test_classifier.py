import unittest

from _bootstrap import ROOT  # noqa: F401
from jev_client import MockJevBackend
from rules_loader import load_tree
from tree_classifier import TreeClassifier  # noqa: E501  (guard tested in test_ai_tampering)

TREE = load_tree(ROOT / "rules" / "skeb_tree.json")

# These tests exercise the main tree only; the always-on guard has its own suite
# (test_ai_tampering.py) and is disabled here so hop counts stay tree-local.
POST = "テスト投稿"


def scripted(pairs, **extra):
    s = dict(pairs)
    s.update(extra)
    return MockJevBackend(script=s)


class TraversalTests(unittest.TestCase):
    def test_risky_pre_delivery_path(self):
        be = scripted({
            "root": 0.95, "A1": 0.95, "A2": 0.95,
            "A2pre": 0.1, "A2pre_followup": 0.1, "A2pre_cancel": 0.1,
            "A2pre_meeting": 0.1, "A2pre_estimate": 0.1,
            "A2pre_deadline_hint": 0.1, "A2pre_negotiation": 0.95,
        })
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p1", POST)
        self.assertEqual(res.leaf_id, "a_pre_negotiation")
        self.assertEqual(res.tag, "dm_pre_negotiation")
        self.assertEqual(res.severity, "risky")
        self.assertTrue(res.flagged)
        self.assertFalse(res.pruned)
        self.assertEqual(res.question_count, 10)
        self.assertEqual([p["node_id"] for p in res.path][0], "root")
        self.assertEqual(be.calls, 10)
        self.assertEqual(len(be.seen_prefix_hashes), 1)

    def test_early_prune_clean_unrelated(self):
        be = scripted({"root": 0.95, "A1": 0.05})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p2", POST)
        self.assertEqual(res.leaf_id, "clean_unrelated")
        self.assertEqual(res.severity, "clean")
        self.assertFalse(res.flagged)
        self.assertTrue(res.pruned)
        self.assertEqual(be.calls, 2)

    def test_clean_public_full_chain_prunes(self):
        be = scripted({
            "root": 0.05, "B1": 0.05, "B2": 0.05,
            "B2c_nsfw": 0.05, "B2c_ai": 0.05, "B2c_live": 0.05,
        })
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p3", POST)
        self.assertEqual(res.leaf_id, "clean_public_c")
        self.assertEqual(res.severity, "clean")
        self.assertTrue(res.pruned)
        self.assertEqual(res.question_count, 6)
        self.assertEqual(be.calls, 6)

    def test_borderline_band_redirects(self):
        be = scripted({"root": 0.95, "A1": 0.95, "A2": 0.95, "A2pre": 0.5})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p4", POST)
        self.assertEqual(res.leaf_id, "bd_dm_amb_1")
        self.assertEqual(res.severity, "borderline")
        self.assertTrue(res.flagged)
        self.assertTrue(res.ambiguous_path)
        self.assertEqual(be.calls, 4)
        self.assertEqual(res.path[-1]["band"], "borderline")

    def test_ambiguous_root_redirects_to_review(self):
        be = scripted({"root": 0.5})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p5", POST)
        self.assertEqual(res.leaf_id, "bd_root_amb")
        self.assertEqual(res.severity, "borderline")
        self.assertEqual(be.calls, 1)
        self.assertTrue(res.ambiguous_path)

    def test_routing_tie_break_no(self):
        # B2 at exactly 0.5 with tie_break=no must go to the content chain.
        be = scripted({
            "root": 0.05, "B1": 0.05, "B2": 0.5,
            "B2c_nsfw": 0.05, "B2c_ai": 0.05, "B2c_live": 0.05,
        })
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p6", POST)
        self.assertEqual(res.leaf_id, "clean_public_c")
        self.assertIn("B2c_nsfw", [p["node_id"] for p in res.path])

    def test_low_risk_dm_is_clean(self):
        be = scripted({
            "root": 0.95, "A1": 0.95, "A2": 0.95,
            "A2pre": 0.05, "A2pre_followup": 0.05, "A2pre_cancel": 0.05,
            "A2pre_meeting": 0.05, "A2pre_estimate": 0.05,
            "A2pre_deadline_hint": 0.05, "A2pre_negotiation": 0.05,
        })
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p7", POST)
        self.assertEqual(res.leaf_id, "clean_dm_other")
        self.assertEqual(res.severity, "clean")
        self.assertTrue(res.pruned)

    def test_trace_fields(self):
        be = scripted({"root": 0.95, "A1": 0.05})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p8", POST).to_dict()
        entry = res["path"][0]
        for key in ("node_id", "question", "p_yes", "band", "decision",
                    "borderline_threshold", "violation_threshold", "top"):
            self.assertIn(key, entry)
        self.assertGreaterEqual(len(entry["top"]), 2)

    def test_min_decision_prob(self):
        be = scripted({"root": 0.95, "A1": 0.58})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        res = cl.classify("p9", POST)
        self.assertAlmostEqual(res.min_decision_prob, 0.58, places=5)


class BatchTests(unittest.TestCase):
    def test_order_preserved_and_error_isolated(self):
        class Boom(MockJevBackend):
            def score(self, prompt, node):
                if "BOOM" in prompt.post_text:
                    raise RuntimeError("synthetic failure")
                return super().score(prompt, node)

        be = Boom(script={"root": 0.95, "A1": 0.05})
        cl = TreeClassifier(TREE, be, tamper_guard=False)
        rows = [
            {"id": "a", "text": "ok"},
            {"id": "b", "text": "BOOM"},
            {"id": "c", "text": "ok2"},
        ]
        results = cl.classify_many(rows)
        self.assertEqual([r.post_id for r in results], ["a", "b", "c"])
        self.assertIsNone(results[0].error)
        self.assertIn("synthetic failure", results[1].error)
        self.assertTrue(results[1].flagged)
        self.assertEqual(results[1].severity, "borderline")
        self.assertIsNone(results[2].error)


if __name__ == "__main__":
    unittest.main()
