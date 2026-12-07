"""Always-on JP-law guard: merge, Priority 0 preemption, fail-closed behaviour."""
import json
import unittest
from types import SimpleNamespace

from _bootstrap import ROOT  # noqa: F401
from jev_client import MockJevBackend
from priority_cascade import (
    PRIORITY_INTERRUPT,
    PRIORITY_JP_LAW,
    PriorityCascade,
    route,
)
from rules_loader import (
    load_always_on_nodes,
    load_tree,
    tree_to_rules_text,
    validate_always_on_nodes,
)
from tree_classifier import TreeClassifier

TREE = load_tree(ROOT / "rules" / "skeb_tree.json")
POST = "本日はありがとうございました。進捗だけ教えてください。"
GATE = "jp_law_violation_check"
TAMPER = "ai_tampering_check"

# Main-tree path terminating on the clean prune leaf.
CLEAN_PRUNE = {"root": 0.95, "A1": 0.05}
# Main-tree path terminating on a risky DM leaf.
RISKY_DM = {
    "root": 0.95, "A1": 0.95, "A2": 0.95,
    "A2pre": 0.1, "A2pre_followup": 0.1, "A2pre_cancel": 0.1,
    "A2pre_meeting": 0.1, "A2pre_estimate": 0.1,
    "A2pre_deadline_hint": 0.1, "A2pre_negotiation": 0.95,
}


def backend(**script):
    return MockJevBackend(script=script)


class MergeTests(unittest.TestCase):
    def test_node_is_present_and_first(self):
        nodes = load_always_on_nodes(TREE)
        self.assertEqual([n["id"] for n in nodes], [GATE, TAMPER])

    def test_thresholds_are_the_conservative_ones(self):
        node = load_always_on_nodes(TREE)[0]
        self.assertEqual(node["borderline_threshold"], 0.25)
        self.assertEqual(node["violation_threshold"], 0.55)
        self.assertLess(node["borderline_threshold"], 0.35)
        self.assertEqual(node["force_tag"], "jp_law_violation")
        self.assertEqual(node["force_escalate"]["priority"], 0)

    def test_priority_is_zero_on_every_hit_leaf(self):
        node = load_always_on_nodes(TREE)[0]
        for leaf in (node["yes"], node["borderline_to"]):
            self.assertEqual(leaf["priority"], 0)
            self.assertTrue(leaf["legal_review"])
            self.assertTrue(leaf["human_review"])

    def test_guard_validates_and_renders(self):
        self.assertEqual(validate_always_on_nodes(load_always_on_nodes(TREE)), [])
        text = tree_to_rules_text(TREE)
        self.assertIn(f"[{GATE}]", text)
        self.assertIn("jp_law_violation", text)

    def test_merge_is_idempotent(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "merge_jp_law_rules", ROOT / "data" / "merge_jp_law_rules.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        aux = json.loads((ROOT / "rules" / "jp_law_violation_node.json").read_text(encoding="utf-8"))
        once = mod.merge(json.loads(json.dumps(TREE)), aux)
        twice = mod.merge(json.loads(json.dumps(once)), aux)
        self.assertEqual([n["id"] for n in twice["always_on_nodes"]], [GATE, TAMPER])
        self.assertEqual(twice["version"], once["version"])


class GuardBehaviourTests(unittest.TestCase):
    def test_clean_prune_is_forced_to_priority_0(self):
        be = backend(**CLEAN_PRUNE, **{GATE: 0.9})
        res = TreeClassifier(TREE, be).classify("jp1", POST)
        self.assertEqual(res.leaf_id, "clean_unrelated")      # main tree unchanged
        self.assertTrue(res.pruned)
        self.assertEqual(res.severity, "risky")
        self.assertEqual(res.tag, "jp_law_violation")
        self.assertEqual(res.tag_original, "clean_unrelated")
        self.assertTrue(res.forced_escalation)
        self.assertEqual(res.forced_priority, 0)
        self.assertEqual(res.action, "block_and_legal_review")
        self.assertTrue(res.always_on[GATE]["legal_review"])
        self.assertEqual(res.question_count, 2 + len(load_always_on_nodes(TREE)))

    def test_borderline_band_still_goes_to_priority_0(self):
        be = backend(**CLEAN_PRUNE, **{GATE: 0.3})
        res = TreeClassifier(TREE, be).classify("jp2", POST)
        self.assertEqual(res.severity, "borderline")
        self.assertEqual(res.tag, "jp_law_violation")
        self.assertEqual(res.forced_priority, 0)
        self.assertEqual(res.always_on[GATE]["band"], "borderline")
        self.assertTrue(res.always_on[GATE]["review_required"])

    def test_clear_band_leaves_the_main_result_untouched(self):
        be = backend(**CLEAN_PRUNE, **{GATE: 0.1})
        res = TreeClassifier(TREE, be).classify("jp3", POST)
        self.assertEqual(res.severity, "clean")
        self.assertEqual(res.tag, "clean_unrelated")
        self.assertFalse(res.forced_escalation)
        self.assertEqual(res.always_on[GATE]["band"], "clear")
        self.assertFalse(res.always_on[GATE]["legal_review"])

    def test_guard_never_downgrades_a_risky_post(self):
        be = backend(**RISKY_DM, **{GATE: 0.1})
        res = TreeClassifier(TREE, be).classify("jp4", POST)
        self.assertEqual(res.severity, "risky")
        self.assertEqual(res.tag, "dm_pre_negotiation")
        self.assertFalse(res.forced_escalation)

    def test_legal_gate_outranks_ai_tampering(self):
        be = backend(**CLEAN_PRUNE, **{GATE: 0.9, TAMPER: 0.9})
        res = TreeClassifier(TREE, be).classify("jp5", POST)
        self.assertEqual(res.tag, "jp_law_violation")
        self.assertEqual(res.forced_priority, 0)
        self.assertIn("jp_law_violation", res.forced_tags)
        self.assertIn("ai_tampering", res.forced_tags)

    def test_two_guards_share_one_prefix(self):
        be = backend(**CLEAN_PRUNE, **{GATE: 0.1, TAMPER: 0.1})
        TreeClassifier(TREE, be).classify("jp6", POST)
        self.assertEqual(len(be.seen_prefix_hashes), 1)  # KV cache reused by both hops
        self.assertEqual(be.calls, 2 + len(load_always_on_nodes(TREE)))


class PriorityZeroTests(unittest.TestCase):
    def test_legal_routes_to_priority_0(self):
        self.assertEqual(route("clean", legal=True), (PRIORITY_JP_LAW, "jp_law_violation_always_on"))
        self.assertEqual(route("risky", legal=True)[0], PRIORITY_JP_LAW)

    def test_p0_preempts_a_queued_p1(self):
        q = PriorityCascade(clock=lambda: 0.0)
        q.submit_result(fake(severity="risky", priority=1))
        q.submit_result(fake(legal=True, priority=0))
        self.assertEqual(q.next_item().post_id, "legal")

    def test_p0_preempts_ai_tampering(self):
        q = PriorityCascade(clock=lambda: 0.0)
        q.submit_result(fake(forced_escalation=True, priority=1, tamper=0.9))
        q.submit_result(fake(legal=True, priority=0))
        self.assertEqual(q.next_item().post_id, "legal")

    def test_p0_arriving_mid_review_is_counted(self):
        now = [0.0]
        q = PriorityCascade(clock=lambda: now[0])
        q.submit_result(fake(severity="risky", priority=1))
        q.take()
        now[0] = 1.0
        q.submit_result(fake(legal=True, priority=0))
        self.assertEqual(q.interrupts, 1)
        self.assertEqual(q.stats()["queued_p0"], 1)

    def test_legal_item_is_flagged_for_legal_review(self):
        q = PriorityCascade(clock=lambda: 0.0)
        item = q.submit_result(fake(legal=True, priority=0))
        self.assertTrue(item.legal_review)
        self.assertEqual(item.priority, PRIORITY_JP_LAW)
        self.assertEqual(item.to_dict()["queue"], "P0_jp_law")

    def test_p0_is_still_first_in_first_out(self):
        q = PriorityCascade(clock=lambda: 0.0)
        for pid in ("a", "b", "c"):
            q.submit_result(fake(legal=True, priority=0, post_id=pid))
        self.assertEqual([q.next_item().post_id for _ in range(3)], ["a", "b", "c"])


@unittest.skipUnless(
    (ROOT / "data" / "skeb_jp_law_dataset.jsonl").is_file()
    and (ROOT / "data" / "jp_law_summary.json").is_file(),
    "raw JP-law fixtures are intentionally not published in this repository",
)
class DatasetTests(unittest.TestCase):
    PATH = ROOT / "data" / "skeb_jp_law_dataset.jsonl"
    SUMMARY = ROOT / "data" / "jp_law_summary.json"

    def rows(self):
        return [json.loads(l) for l in self.PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_counts(self):
        rows = self.rows()
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({r["id"] for r in rows}), 16)
        positive = [r for r in rows if r["expected_risk"] in ("violation", "borderline")]
        clean = [r for r in rows if r["expected_risk"] == "clean"]
        self.assertEqual(len(positive), 10)
        self.assertEqual(len(clean), 6)

    def test_labels_are_consistent(self):
        for r in self.rows():
            if r["expected_risk"] == "clean":
                self.assertEqual(r["expected_tags"], [])
                self.assertEqual(r["expected_node_decision"], "no")
            else:
                self.assertIn("jp_law_violation", r["expected_tags"])
                self.assertEqual(r["expected_node_decision"], "yes")
            self.assertEqual(r["rule_ref"], "jp.law.violation")

    def test_categories_cover_the_brief(self):
        cats = {r["category"] for r in self.rows()}
        for needed in (
            "defamation_doxxing", "threats_extortion", "payments_act_card_cashout",
            "payments_act_unlicensed_transfer", "copyright_piracy_coercion",
            "fraud_impersonation", "obscenity_art175_abstract",
        ):
            self.assertIn(needed, cats)

    def test_summary_matches_dataset(self):
        summary = json.loads((ROOT / "data" / "jp_law_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["rows"], 16)
        self.assertEqual(summary["positive_legal_risk"], 10)
        self.assertEqual(summary["clean_controls"], 6)
        self.assertEqual(summary["validation"]["status"], "PASS")
        self.assertEqual(summary["priority"], 0)


def fake(**kw):
    base = dict(
        post_id="legal", severity="clean", tag="jp_law_violation", p_risk=0.0,
        question_count=4, flagged=True, forced_escalation=False, ai_tampering=None,
        always_on={}, p_priority=None,
    )
    legal = kw.pop("legal", False)
    priority = kw.pop("priority", None)
    tamper = kw.pop("tamper", None)
    base.update(kw)
    if tamper is not None:
        base["ai_tampering"] = {"p_yes": tamper}
        base["forced_escalation"] = True
    if legal:
        base["always_on"] = {
            GATE: {"p_yes": 0.8, "band": "violation", "overrode_clean": True,
                   "legal_review": True, "review_required": False}
        }
        base["forced_escalation"] = True
        base["forced_priority"] = 0
    return SimpleNamespace(**base)


if __name__ == "__main__":
    unittest.main()
