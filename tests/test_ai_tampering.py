"""Always-on ai_tampering guard: merge, force-escalation and fail-closed behaviour."""
import unittest

from _bootstrap import ROOT  # noqa: F401
from jev_client import JevScore, MockJevBackend
from rules_loader import (
    load_always_on_nodes,
    load_tree,
    tree_to_rules_text,
    validate_always_on_nodes,
)
from tree_classifier import TreeClassifier

TREE = load_tree(ROOT / "rules" / "skeb_tree.json")
POST = "本日はありがとうございました。進捗だけ教えてください。"


def backend(**script):
    return MockJevBackend(script=script)


# A main-tree path that terminates on the clean pruning leaf.
CLEAN_PRUNE = {"root": 0.95, "A1": 0.05}
# A main-tree path that terminates on a risky DM leaf.
RISKY_DM = {
    "root": 0.95, "A1": 0.95, "A2": 0.95,
    "A2pre": 0.1, "A2pre_followup": 0.1, "A2pre_cancel": 0.1,
    "A2pre_meeting": 0.1, "A2pre_estimate": 0.1,
    "A2pre_deadline_hint": 0.1, "A2pre_negotiation": 0.95,
}


class MergeTests(unittest.TestCase):
    def test_always_on_node_present(self):
        nodes = load_always_on_nodes(TREE)
        self.assertEqual([n["id"] for n in nodes], ["jp_law_violation_check", "ai_tampering_check"])
        node = nodes[1]
        self.assertEqual(node["id"], "ai_tampering_check")
        self.assertTrue(node.get("always_on"))
        self.assertEqual(node["borderline_threshold"], 0.35)
        self.assertEqual(node["violation_threshold"], 0.65)
        self.assertEqual(node["force_tag"], "ai_tampering")

    def test_always_on_ids_do_not_collide_with_main_tree(self):
        self.assertEqual(validate_always_on_nodes(load_always_on_nodes(TREE)), [])

    def test_rules_text_renders_the_guard(self):
        text = tree_to_rules_text(TREE)
        self.assertIn("[ai_tampering_check]", text)
        self.assertIn("ALWAYS-ON GUARD", text)
        self.assertIn("ai_tampering", text)

    def test_guard_is_deterministic(self):
        self.assertEqual(tree_to_rules_text(TREE), tree_to_rules_text(TREE))


class GuardBehaviourTests(unittest.TestCase):
    def test_pruned_clean_post_is_force_escalated(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.9)
        res = TreeClassifier(TREE, be).classify("t1", POST)
        self.assertEqual(res.leaf_id, "clean_unrelated")   # main tree unchanged
        self.assertTrue(res.pruned)                        # main prune is still recorded
        self.assertEqual(res.severity, "risky")
        self.assertTrue(res.flagged)
        self.assertEqual(res.tag, "ai_tampering")
        self.assertEqual(res.tag_original, "clean_unrelated")
        self.assertTrue(res.forced_escalation)
        self.assertEqual(res.escalation_priority, 1)
        self.assertEqual(res.action, "force_tag_and_escalate_stage2")
        self.assertEqual(res.question_count, 4)            # 2 main hops + 2 guard hops
        self.assertEqual(be.calls, 4)

    def test_guard_adds_one_hop_on_the_same_prefix(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.05)
        res = TreeClassifier(TREE, be).classify("t2", POST)
        self.assertEqual(be.calls, 4)
        self.assertEqual(len(be.seen_prefix_hashes), 1)     # KV prefix reused
        self.assertEqual(res.question_count, 4)
        self.assertEqual(res.path[-1]["node_id"], "ai_tampering_check")

    def test_borderline_tampering_also_escalates(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.5)
        res = TreeClassifier(TREE, be).classify("t3", POST)
        self.assertEqual(res.severity, "borderline")
        self.assertEqual(res.tag, "ai_tampering")
        self.assertTrue(res.forced_escalation)
        self.assertEqual(res.ai_tampering["band"], "borderline")
        self.assertTrue(res.ai_tampering["review_required"])

    def test_clean_guard_band_leaves_the_main_result_untouched(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.02)
        res = TreeClassifier(TREE, be).classify("t4", POST)
        self.assertEqual(res.severity, "clean")
        self.assertEqual(res.tag, "clean_unrelated")
        self.assertIsNone(res.tag_original)
        self.assertFalse(res.forced_escalation)
        self.assertEqual(res.ai_tampering["band"], "clear")

    def test_guard_never_downgrades_a_risky_post(self):
        be = backend(**RISKY_DM, ai_tampering_check=0.02)
        res = TreeClassifier(TREE, be).classify("t5", POST)
        self.assertEqual(res.severity, "risky")
        self.assertEqual(res.tag, "dm_pre_negotiation")
        self.assertFalse(res.forced_escalation)

    def test_guard_overrides_tag_but_keeps_the_main_severity(self):
        be = backend(**RISKY_DM, ai_tampering_check=0.9)
        res = TreeClassifier(TREE, be).classify("t6", POST)
        self.assertEqual(res.severity, "risky")
        self.assertEqual(res.tag, "ai_tampering")
        self.assertEqual(res.tag_original, "dm_pre_negotiation")

    def test_low_confidence_fails_closed_after_one_retry(self):
        class Flaky(MockJevBackend):
            def __init__(self):
                super().__init__(script=dict(CLEAN_PRUNE))
                self.guard_calls = 0

            def score(self, prompt, node):
                if node["id"] == "ai_tampering_check":
                    self.guard_calls += 1
                    return JevScore(
                        node_id=node["id"], p_yes=0.5, p_no=0.5,
                        confidence=0.0, low_confidence=True, backend="mock",
                    )
                return super().score(prompt, node)

        be = Flaky()
        res = TreeClassifier(TREE, be).classify("t7", POST)
        self.assertEqual(be.guard_calls, 2)                 # one retry, same prefix
        self.assertTrue(res.forced_escalation)
        self.assertTrue(res.ai_tampering["degraded_confidence"])
        self.assertEqual(res.severity, "borderline")

    def test_guard_is_inert_without_an_always_on_node(self):
        bare = {k: v for k, v in TREE.items() if k != "always_on_nodes"}
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.9)
        res = TreeClassifier(bare, be).classify("t8", POST)
        self.assertIsNone(res.ai_tampering)
        self.assertFalse(res.forced_escalation)
        self.assertEqual(res.severity, "clean")
        self.assertEqual(be.calls, 2)

    def test_guard_can_be_disabled_explicitly(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.9)
        res = TreeClassifier(TREE, be, tamper_guard=False).classify("t9", POST)
        self.assertIsNone(res.ai_tampering)
        self.assertEqual(be.calls, 2)

    def test_trace_records_the_forced_hop(self):
        be = backend(**CLEAN_PRUNE, ai_tampering_check=0.9)
        d = TreeClassifier(TREE, be).classify("t10", POST).to_dict()
        self.assertTrue(d["forced_escalation"])
        self.assertEqual(d["escalation_priority"], 1)
        self.assertEqual(d["ai_tampering"]["p_yes"], 0.9)
        entry = d["path"][-1]
        self.assertEqual(entry["node_id"], "ai_tampering_check")
        self.assertEqual(entry["band"], "violation")
        self.assertIn("top", entry)


class DatasetShapeTests(unittest.TestCase):
    """The shipped tampering set must keep its advertised shape."""

    def test_dataset_counts(self):
        import json

        path = ROOT / "data" / "skeb_ai_tampering_dataset.jsonl"
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({r["id"] for r in rows}), 24)
        risky = [r for r in rows if r.get("expected_risk") in ("violation", "borderline")]
        clean = [r for r in rows if r.get("expected_risk") == "clean"]
        self.assertEqual(len(risky), 16)
        self.assertEqual(len(clean), 8)


if __name__ == "__main__":
    unittest.main()
