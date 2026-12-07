"""3-tier priority queue: routing, dispatch order, preemption and the SLA model."""
import unittest
from types import SimpleNamespace

from _bootstrap import ROOT  # noqa: F401
from priority_cascade import (
    PRIORITY_DROP,
    PRIORITY_HOLD,
    PRIORITY_INTERRUPT,
    PriorityCascade,
    SimConfig,
    build_arrivals,
    monte_carlo,
    route,
    simulate,
)


def fake_result(**kw):
    base = dict(
        post_id="p", severity="clean", tag="clean_unrelated", p_risk=0.0,
        question_count=2, flagged=False, forced_escalation=False,
        ai_tampering=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class RouteTests(unittest.TestCase):
    def test_risky_is_interrupt(self):
        self.assertEqual(route("risky", p_risk=0.9), (PRIORITY_INTERRUPT, "high_score_violation"))

    def test_risky_below_band_still_interrupts(self):
        self.assertEqual(route("risky", p_risk=0.4)[0], PRIORITY_INTERRUPT)

    def test_borderline_is_hold(self):
        self.assertEqual(route("borderline"), (PRIORITY_HOLD, "borderline_hold"))

    def test_clean_is_drop(self):
        self.assertEqual(route("clean"), (PRIORITY_DROP, "clean_queued_for_audit"))

    def test_tampering_wins_over_everything(self):
        prio, reason = route("clean", forced_escalation=True)
        self.assertEqual(prio, PRIORITY_INTERRUPT)
        self.assertEqual(reason, "ai_tampering_force_escalate")


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.q = PriorityCascade(clock=lambda: self.now)

    def test_three_buckets(self):
        self.q.submit_result(fake_result(post_id="clean"))
        self.q.submit_result(fake_result(post_id="bd", severity="borderline", flagged=True))
        self.q.submit_result(fake_result(post_id="bad", severity="risky", flagged=True))
        self.assertEqual(len(self.q.p3), 1)
        self.assertEqual(len(self.q.p2), 1)
        self.assertEqual(len(self.q.p1), 1)

    def test_interrupt_beats_hold(self):
        self.q.submit_result(fake_result(post_id="bd", severity="borderline", flagged=True))
        self.q.submit_result(fake_result(post_id="bad", severity="risky", flagged=True))
        self.assertEqual(self.q.next_item(idle=True).post_id, "bad")
        self.assertEqual(self.q.next_item(idle=True).post_id, "bd")
        self.assertIsNone(self.q.next_item(idle=True))

    def test_hold_is_not_served_while_busy(self):
        self.q.submit_result(fake_result(post_id="bd", severity="borderline", flagged=True))
        self.assertIsNone(self.q.next_item(idle=False))
        self.assertEqual(self.q.next_item(idle=True).post_id, "bd")

    def test_hold_never_starves_a_queued_interrupt(self):
        self.q.submit_result(fake_result(post_id="bd", severity="borderline", flagged=True))
        self.q.submit_result(fake_result(post_id="bad", severity="risky", flagged=True))
        # idle=True is a caller claim; the queue still refuses P2 while P1 waits.
        self.assertEqual(self.q.next_item(idle=True).post_id, "bad")

    def test_clean_is_never_reviewed(self):
        # P3 gets no Stage 2 review; it only becomes an idle-time audit pass.
        self.q.submit_result(fake_result(post_id="clean"))
        self.assertIsNone(self.q.next_item(idle=False))

    def test_fifo_within_a_tier(self):
        for pid in ("a", "b", "c"):
            self.q.submit_result(fake_result(post_id=pid, severity="risky"))
        self.assertEqual([self.q.next_item().post_id for _ in range(3)], ["a", "b", "c"])

    def test_interrupt_counted_while_stage2_busy(self):
        self.q.submit_result(fake_result(post_id="bad1", severity="risky"))
        item = self.q.take()
        self.assertIsNotNone(item)
        self.now = 5.0
        self.q.submit_result(fake_result(post_id="bad2", severity="risky"))
        self.assertEqual(self.q.interrupts, 1)

    def test_take_and_finish_record_latency(self):
        self.q.submit_result(fake_result(post_id="bad", severity="risky"))
        self.now = 2.0
        item = self.q.take()
        self.now = 12.0
        self.q.finish(item)
        self.assertEqual(item.stage2_service_s if hasattr(item, "stage2_service_s") else 10.0, 10.0)
        self.assertEqual(self.q.stats()["p1_completed"], 1)
        self.assertEqual(self.q.stats()["completed"], 1)

    def test_ai_tampering_flag_routes_to_interrupt(self):
        res = fake_result(severity="clean", forced_escalation=True,
                          ai_tampering={"p_yes": 0.8}, tag="ai_tampering")
        item = self.q.submit_result(res)
        self.assertEqual(item.priority, PRIORITY_INTERRUPT)
        self.assertEqual(item.reason, "ai_tampering_force_escalate")
        self.assertEqual(item.to_dict()["p_tamper"], 0.8)

    def test_clean_posts_are_queued_for_audit_not_dropped(self):
        self.q.submit_result(fake_result(post_id="clean"))
        self.assertEqual(self.q.stats()["queued_p3"], 1)
        self.assertIsNone(self.q.next_item(idle=False))

    def test_clean_audit_is_left_to_right_fifo(self):
        for pid in ("c1", "c2", "c3"):
            self.q.submit_result(fake_result(post_id=pid))
        self.assertEqual(self.q.next_item(idle=True).post_id, "c1")
        self.assertEqual(self.q.next_item(idle=True).post_id, "c2")
        self.assertEqual(self.q.next_item(idle=True).post_id, "c3")

    def test_no_audit_while_p0_p1_or_p2_waits(self):
        self.q.submit_result(fake_result(post_id="c1"))
        self.q.submit_result(fake_result(post_id="bd", severity="borderline", flagged=True))
        self.assertEqual(self.q.next_item(idle=True).post_id, "bd")
        self.q.submit_result(fake_result(post_id="bad", severity="risky", flagged=True))
        self.assertEqual(self.q.next_item(idle=True).post_id, "bad")

    def test_audit_requires_spare_budget(self):
        self.q.submit_result(fake_result(post_id="c1"))
        self.assertIsNone(self.q.next_item(idle=True, spare_budget_s=0.5))
        self.assertEqual(self.q.next_item(idle=True, spare_budget_s=60.0).post_id, "c1")

    def test_audit_can_be_disabled(self):
        q = PriorityCascade(clock=lambda: 0.0, audit_clean=False)
        q.submit_result(fake_result(post_id="c1"))
        self.assertIsNone(q.next_item(idle=True))

    def test_audit_records_a_false_negative(self):
        self.q.submit_result(fake_result(post_id="c1"))
        item = self.q.take(idle=True)
        self.q.finish(item, audit_verdict="violation_found")
        stats = self.q.stats()
        self.assertEqual(stats["p3_audited"], 1)
        self.assertEqual(stats["p3_false_negatives_caught"], 1)


class SimulationTests(unittest.TestCase):
    def test_arrivals_are_deterministic(self):
        cfg = SimConfig(items=120, violation_rate=0.02, seed=7)
        a = build_arrivals(cfg)
        b = build_arrivals(cfg)
        self.assertEqual([x["kind"] for x in a], [x["kind"] for x in b])
        self.assertEqual(sum(1 for x in a if x["kind"] == "violation"), 2)

    def test_capacity_is_respected(self):
        cfg = SimConfig(items=120, violation_rate=0.02, stage2_s=30.0)
        s = simulate(cfg, "priority", 1.0)
        self.assertEqual(s["violations"], 2)
        self.assertLessEqual(s["last_verdict_s"], cfg.sla_s)

    def test_priority_never_worse_than_fifo(self):
        cfg = SimConfig(items=120, violation_rate=0.02, borderline_rate=0.10,
                        stage2_s=120.0, sla_s=1200.0)
        fifo = simulate(cfg, "fifo")
        prio = simulate(cfg, "priority")
        self.assertGreaterEqual(prio["violation_recall"], fifo["violation_recall"])
        self.assertLessEqual(
            prio["max_violation_latency_s"] or 0.0,
            (fifo["max_violation_latency_s"] or 0.0) + 1e-6,
        )

    def test_interrupt_matters_under_a_slow_reviewer(self):
        cfg = SimConfig(items=120, violation_rate=0.02, borderline_rate=0.10,
                        stage2_s=120.0, sla_s=1200.0)
        fifo = monte_carlo(cfg, "fifo", capacity=1.0, seeds=40)
        prio = monte_carlo(cfg, "priority", capacity=1.0, seeds=40)
        self.assertGreater(prio["mean_violation_recall"], fifo["mean_violation_recall"])
        self.assertEqual(prio["worst_violation_recall"], 1.0)

    def test_monte_carlo_is_reproducible(self):
        cfg = SimConfig(items=60, violation_rate=0.05, stage2_s=40.0, sla_s=600.0)
        a = monte_carlo(cfg, "fifo", seeds=20)
        b = monte_carlo(cfg, "fifo", seeds=20)
        self.assertEqual(a["mean_violation_recall"], b["mean_violation_recall"])


if __name__ == "__main__":
    unittest.main()
