import unittest

from _bootstrap import ROOT  # noqa: F401
import rules_loader as rl

TREE = ROOT / "rules" / "skeb_tree.json"


class RuleTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = rl.load_tree(TREE)
        cls.idx = rl.index_nodes(cls.tree)
        cls.text = rl.tree_to_rules_text(cls.tree)

    def test_structure_counts(self):
        s = rl.summarize_tree(self.tree)
        self.assertEqual(s["root"], "root")
        self.assertGreaterEqual(s["nodes"], 50)
        self.assertGreaterEqual(s["splits"], 20)
        self.assertGreaterEqual(s["leaves"], 30)
        self.assertLessEqual(s["max_depth"], 12)

    def test_thresholds_on_every_node(self):
        for node in rl.iter_nodes(self.tree):
            b = node.get("borderline_threshold")
            v = node.get("violation_threshold")
            self.assertIsInstance(b, (int, float), node["id"])
            self.assertIsInstance(v, (int, float), node["id"])
            self.assertGreaterEqual(b, 0.0)
            self.assertLess(b, v, node["id"])
            self.assertLessEqual(v, 1.0)

    def test_unique_ids(self):
        ids = [n["id"] for n in rl.iter_nodes(self.tree)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_required_tags_and_prunes(self):
        tags = {n["tag"] for n in rl.leaves(self.tree)}
        for tag in (
            "clean_unrelated",
            "clean_public",
            "dm_pre_negotiation",
            "dm_cancel_pressure",
            "dm_retake_demand",
            "dm_uncensored_nsfw",
            "pub_money_transfer_empty",
            "pub_external_url_instructions",
            "pub_creator_restriction_price_deadline_scope",
            "pub_local_rule_forcing",
            "pub_unflagged_nsfw_or_prohibited_genre",
            "bd_birthday_deadline_hint",
            "bd_vague_reference_url",
            "bd_polite_followup_pressure",
            "bd_mild_nsfw_boundary",
        ):
            self.assertIn(tag, tags)
        prunes = {n["tag"] for n in rl.leaves(self.tree) if n.get("prune")}
        self.assertIn("clean_unrelated", prunes)
        self.assertIn("clean_public", prunes)

    def test_no_risky_prune(self):
        for leaf in rl.leaves(self.tree):
            if leaf["severity"] == "risky":
                self.assertFalse(leaf.get("prune"), leaf["id"])

    def test_rules_text_covers_every_node(self):
        for node in rl.iter_nodes(self.tree):
            self.assertIn(f"[{node['id']}]", self.text)
        self.assertIn("GLOBAL POLICY", self.text)
        self.assertIn("ANSWER FORMAT", self.text)

    def test_rules_text_deterministic(self):
        self.assertEqual(self.text, rl.tree_to_rules_text(self.tree))

    def test_invalid_tree_rejected(self):
        bad = {
            "id": "root",
            "kind": "split",
            "question": "q?",
            "yes": {"id": "l1", "kind": "leaf", "tag": "x", "severity": "clean", "action": "no_action"},
            "no": {"id": "l2", "kind": "leaf", "tag": "y", "severity": "bogus", "action": "no_action"},
        }
        errors = rl.validate_tree(bad)
        self.assertTrue(any("bad severity" in e for e in errors))
        self.assertTrue(any("missing required leaf tags" in e for e in errors))


class PaddingTests(unittest.TestCase):
    def test_estimate_cjk(self):
        self.assertGreaterEqual(rl.estimate_tokens("あ" * 100), 100)
        self.assertLessEqual(rl.estimate_tokens("a" * 400), 100)

    def test_pad_reaches_target_tightly(self):
        src = "rules " * 50
        out, meta = rl.pad_rule_context(src, 30000)
        self.assertGreaterEqual(meta["token_count"], 30000)
        self.assertLess(meta["token_count"], 30000 * 1.05)
        self.assertTrue(meta["padded"])

    def test_pad_deterministic(self):
        a, _ = rl.pad_rule_context("x", 5000)
        b, _ = rl.pad_rule_context("x", 5000)
        self.assertEqual(a, b)

    def test_pad_idempotent_when_already_long(self):
        src = "y" * 100000
        out, meta = rl.pad_rule_context(src, 1000)
        self.assertEqual(out, src)
        self.assertFalse(meta["padded"])

    def test_pad_zero_is_noop(self):
        out, meta = rl.pad_rule_context("abc", 0)
        self.assertEqual(out, "abc")
        self.assertFalse(meta["padded"])

    def test_pad_custom_tokenizer(self):
        out, meta = rl.pad_rule_context("abc", 100, tokenizer=len)
        self.assertGreaterEqual(len(out), 100)
        self.assertGreaterEqual(meta["token_count"], 100)


if __name__ == "__main__":
    unittest.main()
