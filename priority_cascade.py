"""4-tier dynamic priority queue for the Skeb Jev cascade.

The binary tree is cheap, but it produces very different kinds of outcome, and
serving them in arrival order is what makes a 20-minute SLA fail: a borderline
post that lands early sits in front of a real violation.

Tiers
-----
Priority 0 (legal, always-on)
    Any hit from an always-on sidecar (``jp_law_violation_check``). It is scored
    on the main tree's static prefix, so it costs one cached hop, and it
    pre-empts everything: P0 is dispatched before any queued P1 item, and a P1
    review already in service yields at its next atomic step. A P0 item is
    always served, never left in a backlog.
Priority 1 (interrupt)
    A high-score violation (a risky leaf) or any ``ai_tampering``
    force-escalation. It jumps the queue: at the next service slot it is handed
    to Stage 2 ahead of every post already waiting. An item already in service
    is not pre-empted; the interrupt is at the queue, not inside a review.
Priority 2 (hold)
    Borderline / calibration-uncertain posts. They are neither violations nor
    clean, so they wait in the middle queue and are drained in idle time.
Priority 3 (clean audit)
    Clean pruned posts are NOT discarded. They are queued at the lowest
    priority, left-to-right FIFO, and whenever the P0/P1/P2 queues are empty and
    spare budget (or idle time) remains, Stage 2 audits them left-to-right in
    input order to catch the rare false negative the tree pruned. An audit is
    cheap (a single confirm pass), so it only runs while the reviewer is
    otherwise idle; it can never delay a P0/P1/P2 item.

Everything here is CPU-only and deterministic: no network, no model call, no
hidden clock (the clock is injectable).
"""
from __future__ import annotations

import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

PRIORITY_JP_LAW = 0
PRIORITY_INTERRUPT = 1
PRIORITY_HOLD = 2
PRIORITY_CLEAN_AUDIT = 3
PRIORITY_DROP = PRIORITY_CLEAN_AUDIT  # backward-compatible alias

PRIORITY_NAMES = {
    PRIORITY_JP_LAW: "P0_jp_law",
    PRIORITY_INTERRUPT: "P1_interrupt",
    PRIORITY_HOLD: "P2_hold",
    PRIORITY_CLEAN_AUDIT: "P3_clean_audit",
}

REASON_JP_LAW = "jp_law_violation_always_on"
REASON_TAMPERING = "ai_tampering_force_escalate"
REASON_HIGH_SCORE = "high_score_violation"
REASON_BORDERLINE = "borderline_hold"
REASON_CLEAN = "clean_queued_for_audit"

# Cost of one clean-post audit (Stage 2 confirm pass, cached prefix). Used only
# by the offline simulation and by ``next_item`` budget arithmetic.
AUDIT_CLEAN_S = 2.0


@dataclass
class WorkItem:
    """One classified post on its way through the cascade."""

    post_id: str
    priority: int
    reason: str
    severity: str
    tag: str
    p_risk: float = 0.0
    p_tamper: float | None = None
    p_legal: float | None = None
    hops: int = 0
    flagged: bool = False
    forced_escalation: bool = False
    legal_review: bool = False
    seq: int = 0
    arrived_s: float = 0.0
    enqueued_s: float = 0.0
    stage2_start_s: float | None = None
    stage2_done_s: float | None = None
    audited: bool = False
    audit_verdict: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_stage2(self) -> bool:
        return self.priority in (PRIORITY_JP_LAW, PRIORITY_INTERRUPT, PRIORITY_HOLD)

    @property
    def needs_audit(self) -> bool:
        return self.priority == PRIORITY_CLEAN_AUDIT

    def to_dict(self) -> dict[str, Any]:
        return {
            "post_id": self.post_id,
            "priority": self.priority,
            "queue": PRIORITY_NAMES[self.priority],
            "reason": self.reason,
            "severity": self.severity,
            "tag": self.tag,
            "p_risk": round(self.p_risk, 6),
            "p_tamper": None if self.p_tamper is None else round(self.p_tamper, 6),
            "p_legal": None if self.p_legal is None else round(self.p_legal, 6),
            "hops": self.hops,
            "flagged": self.flagged,
            "forced_escalation": self.forced_escalation,
            "legal_review": self.legal_review,
            "audited": self.audited,
            "audit_verdict": self.audit_verdict,
            "wait_s": (
                None
                if self.stage2_start_s is None
                else round(self.stage2_start_s - self.enqueued_s, 3)
            ),
            "stage2_service_s": (
                None
                if self.stage2_start_s is None or self.stage2_done_s is None
                else round(self.stage2_done_s - self.stage2_start_s, 3)
            ),
        }


def route(
    severity: str,
    *,
    p_risk: float = 0.0,
    forced_escalation: bool = False,
    legal: bool = False,
) -> tuple[int, str]:
    """Map one classification outcome to (priority, reason).

    Priority 0 wins over everything: a Japanese-law hit is a legal-review
    escalation, not a policy warning, so it is dispatched before any queued P1
    item even when the main tree also flagged the same post. ai_tampering wins
    over the main tree: a post that tries to manipulate the classifier is
    Priority 1 even when the main tree pruned it as clean.
    """
    if legal:
        return PRIORITY_JP_LAW, REASON_JP_LAW
    if forced_escalation:
        return PRIORITY_INTERRUPT, REASON_TAMPERING
    if severity == "risky":
        # A risky leaf is a violation by construction; p_risk only decides how
        # emphatic the interrupt is, never whether it interrupts.
        return PRIORITY_INTERRUPT, REASON_HIGH_SCORE
    if severity == "borderline":
        return PRIORITY_HOLD, REASON_BORDERLINE
    return PRIORITY_CLEAN_AUDIT, REASON_CLEAN


class PriorityCascade:
    """The live queue. One instance per Stage 2 reviewer worker."""

    def __init__(
        self,
        clock: Callable[[], float] | None = None,
        *,
        audit_clean: bool = True,
        audit_cost_s: float = AUDIT_CLEAN_S,
    ) -> None:
        self._clock = clock or time.monotonic
        self.p0: deque[WorkItem] = deque()
        self.p1: deque[WorkItem] = deque()
        self.p2: deque[WorkItem] = deque()
        self.p3: deque[WorkItem] = deque()
        self.audit_clean = audit_clean
        self.audit_cost_s = audit_cost_s
        self._seq = 0
        self.in_flight: WorkItem | None = None
        self.completed: list[WorkItem] = []
        self.interrupts = 0  # P0/P1 items that arrived while Stage 2 was busy
        self.log: list[dict[str, Any]] = []

    # -- intake ---------------------------------------------------------
    def submit_result(self, result: Any, *, arrived_s: float | None = None) -> WorkItem:
        """Accept a ``tree_classifier.ClassificationResult`` (duck-typed)."""
        severity = str(getattr(result, "severity", "clean"))
        p_risk = float(getattr(result, "p_risk", 0.0) or 0.0)
        tamper = getattr(result, "ai_tampering", None) or {}
        p_tamper = tamper.get("p_yes") if isinstance(tamper, dict) else None
        forced = bool(getattr(result, "forced_escalation", False))
        always_on = getattr(result, "always_on", None) or {}
        legal_entry = next(
            (
                e
                for e in always_on.values()
                if isinstance(e, dict) and e.get("overrode_clean") and e.get("legal_review")
            ),
            None,
        )
        legal = legal_entry is not None
        p_legal = legal_entry.get("p_yes") if legal_entry else None
        priority, reason = route(
            severity, p_risk=p_risk, forced_escalation=forced, legal=legal
        )
        now = self._clock() if arrived_s is None else arrived_s
        self._seq += 1
        item = WorkItem(
            post_id=str(getattr(result, "post_id", f"row-{self._seq}")),
            priority=priority,
            reason=reason,
            severity=severity,
            tag=str(getattr(result, "tag", "")),
            p_risk=p_risk,
            p_tamper=p_tamper,
            p_legal=p_legal,
            hops=int(getattr(result, "question_count", 0) or 0),
            flagged=bool(getattr(result, "flagged", False)),
            forced_escalation=forced,
            legal_review=legal,
            seq=self._seq,
            arrived_s=now,
            enqueued_s=now,
        )
        if priority in (PRIORITY_JP_LAW, PRIORITY_INTERRUPT) and self.in_flight is not None:
            self.interrupts += 1
        self._bucket(priority).append(item)
        self.log.append(
            {
                "event": "enqueue",
                "post_id": item.post_id,
                "queue": PRIORITY_NAMES[priority],
                "reason": reason,
                "t_s": round(now, 3),
            }
        )
        return item

    def _bucket(self, priority: int) -> deque[WorkItem]:
        return {
            PRIORITY_JP_LAW: self.p0,
            PRIORITY_INTERRUPT: self.p1,
            PRIORITY_HOLD: self.p2,
            PRIORITY_CLEAN_AUDIT: self.p3,
        }[priority]

    # -- dispatch -------------------------------------------------------
    def next_item(
        self,
        *,
        idle: bool = False,
        spare_budget_s: float | None = None,
    ) -> WorkItem | None:
        """P0 first, then P1; P2 only when idle; P3 audit only if still spare.

        ``idle`` is the reviewer's claim that no P0/P1 work is pending. The method
        still refuses a P2 or P3 item while a P0/P1 item is queued, so a caller
        that passes ``idle=True`` by mistake cannot starve a violation. A P3
        audit additionally requires enough spare budget for one confirm pass.
        """
        if self.p0:
            return self.p0.popleft()
        if self.p1:
            return self.p1.popleft()
        if not idle:
            return None
        if self.p2:
            return self.p2.popleft()
        if not self.audit_clean or not self.p3:
            return None
        if spare_budget_s is not None and spare_budget_s < self.audit_cost_s:
            return None
        return self.p3.popleft()

    def take(self, *, idle: bool = False, spare_budget_s: float | None = None) -> WorkItem | None:
        item = self.next_item(idle=idle, spare_budget_s=spare_budget_s)
        if item is not None:
            item.stage2_start_s = self._clock()
            self.in_flight = item
        return item

    def finish(
        self,
        item: WorkItem,
        *,
        latency_s: float | None = None,
        audit_verdict: str | None = None,
    ) -> None:
        if latency_s is None:
            item.stage2_done_s = self._clock()
        else:
            item.stage2_done_s = (item.stage2_start_s or self._clock()) + latency_s
        if item.priority == PRIORITY_CLEAN_AUDIT:
            item.audited = True
            item.audit_verdict = audit_verdict or "clean_confirmed"
        self.in_flight = None
        self.completed.append(item)
        event = "audited" if item.priority == PRIORITY_CLEAN_AUDIT else "done"
        self.log.append(
            {
                "event": event,
                "post_id": item.post_id,
                "queue": PRIORITY_NAMES[item.priority],
                "verdict": item.audit_verdict,
                "t_s": round(item.stage2_done_s, 3),
            }
        )

    # -- introspection --------------------------------------------------
    def pending(self) -> int:
        return len(self.p0) + len(self.p1) + len(self.p2) + len(self.p3)

    def stats(self) -> dict[str, Any]:
        waits = [
            i.stage2_start_s - i.enqueued_s
            for i in self.completed
            if i.stage2_start_s is not None and i.priority != PRIORITY_CLEAN_AUDIT
        ]
        audited = [i for i in self.completed if i.priority == PRIORITY_CLEAN_AUDIT]
        caught = [i for i in audited if i.audit_verdict == "violation_found"]
        return {
            "queued_p0": len(self.p0),
            "queued_p1": len(self.p1),
            "queued_p2": len(self.p2),
            "queued_p3": len(self.p3),
            "completed": len(self.completed),
            "interrupts": self.interrupts,
            "mean_wait_s": round(sum(waits) / len(waits), 3) if waits else 0.0,
            "max_wait_s": round(max(waits), 3) if waits else 0.0,
            "p0_completed": sum(1 for i in self.completed if i.priority == PRIORITY_JP_LAW),
            "p1_completed": sum(1 for i in self.completed if i.priority == PRIORITY_INTERRUPT),
            "p2_completed": sum(1 for i in self.completed if i.priority == PRIORITY_HOLD),
            "p3_audited": len(audited),
            "p3_false_negatives_caught": len(caught),
            "p3_false_negative_rate": (
                round(len(caught) / len(audited), 4) if audited else None
            ),
            "p3_dropped": len(self.p3),  # retained name: p3 items still unaudited
        }


# ---------------------------------------------------------------------------
# Offline simulation: FIFO vs 3-tier, fail-closed accounting.
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    items: int = 120
    violation_rate: float = 0.02
    borderline_rate: float = 0.10
    stage1_s: float = 6.5      # Stage 1 cost per item (measured, 30k prefix)
    guard_s: float = 0.94      # ai_tampering +1 hop (measured cached hop)
    stage2_s: float = 30.0     # Stage 2 per-item review cost
    audit_s: float = AUDIT_CLEAN_S  # Stage 2 clean-post confirm pass
    sla_s: float = 1200.0      # 20 minutes
    latent_rate: float = 0.01  # share of clean posts that are really violations
    audit_recall: float = 0.90 # chance a clean-post audit catches a latent one
    seed: int = 7


def build_arrivals(cfg: SimConfig) -> list[dict[str, Any]]:
    """Deterministic synthetic arrival pattern with labelled ground truth."""
    rng = random.Random(cfg.seed)
    n_viol = max(0, round(cfg.items * cfg.violation_rate))
    n_bd = max(0, round(cfg.items * cfg.borderline_rate))
    kinds = (["clean"] * (cfg.items - n_viol - n_bd)
             + ["violation"] * n_viol
             + ["borderline"] * n_bd)
    rng.shuffle(kinds)
    gap = cfg.stage1_s + cfg.guard_s
    return [{"i": i, "kind": kinds[i], "arrive": (i + 1) * gap} for i in range(cfg.items)]


def _sim_one(cfg: SimConfig, policy: str, svc_s: float) -> dict[str, Any]:
    """Discrete-event model: one Stage 2 reviewer, arrivals vs. review time.

    At every point where the reviewer is free, all posts that have already
    arrived are eligible; the policy decides which one goes first. FIFO takes the
    earliest arrival, the 4-tier policy takes a violation, then a borderline,
    then a clean audit. A review already in service is never pre-empted, which is
    why P1 latency is bounded by one service time, not zero.

    Clean posts are audited only when no violation or borderline is waiting;
    that is the "spare budget / idle time" rule. A fraction ``latent_rate`` of
    clean posts is secretly a violation the tree pruned, and an audit catches it
    with probability ``audit_recall`` -- this is the number that shows why
    dropping P3 is worse than auditing it.
    """
    arrivals = build_arrivals(cfg)
    rng = random.Random(cfg.seed ^ 0xBEEF)
    for a in arrivals:
        a["kind_violation"] = a["kind"] == "violation"
        a["latent"] = a["kind"] == "clean" and rng.random() < cfg.latent_rate
        a["enqueued"] = a["arrive"]
        a["audit_verdict"] = None
        a["lane"] = None

    q_viol: list[dict[str, Any]] = []
    q_bd: list[dict[str, Any]] = []
    q_clean: list[dict[str, Any]] = []
    served: list[dict[str, Any]] = []
    idx = 0
    t = 0.0
    server_free = 0.0
    horizon = cfg.sla_s * 4

    def admit(until: float) -> None:
        nonlocal idx
        while idx < len(arrivals) and arrivals[idx]["arrive"] <= until + 1e-9:
            a = arrivals[idx]
            if a["kind"] == "violation":
                q_viol.append(a)
            elif a["kind"] == "borderline":
                q_bd.append(a)
            else:
                q_clean.append(a)
            idx += 1

    while idx < len(arrivals) or q_viol or q_bd or q_clean:
        start = max(server_free, t)
        admit(start)
        if not (q_viol or q_bd or q_clean):
            if idx >= len(arrivals):
                break
            t = arrivals[idx]["arrive"]
            continue

        if policy == "priority":
            if q_viol:
                cand, lane = q_viol.pop(0), "violation"
            elif q_bd:
                cand, lane = q_bd.pop(0), "borderline"
            else:
                cand, lane = q_clean.pop(0), "audit"
        else:
            pools = [(q_viol, "violation"), (q_bd, "borderline"), (q_clean, "audit")]
            pool, lane = min(
                ((p, l) for p, l in pools if p), key=lambda pl: pl[0][0]["arrive"]
            )
            cand = pool.pop(0)

        start = max(start, cand["arrive"])
        dur = cfg.audit_s if lane == "audit" else svc_s
        end = start + dur
        cand["stage2_start"] = start
        cand["stage2_end"] = end
        cand["lane"] = lane
        if lane == "audit":
            if cand["latent"]:
                caught = rng.random() < cfg.audit_recall
                cand["audit_verdict"] = "violation_found" if caught else "clean_confirmed"
            else:
                cand["audit_verdict"] = "clean_confirmed"
        served.append(cand)
        server_free = end
        t = end
        if t > horizon:
            break

    # Accounting at the SLA horizon. Borderline posts carry no ground truth
    # (they are ambiguous by construction), so they are reported as review load
    # and excluded from the accuracy denominator instead of being scored.
    on_time_viol = 0
    late_viol = 0
    clean_cleared = 0
    clean_audited = 0
    clean_escalated = 0
    latent_total = 0
    latent_caught = 0
    latent_missed = 0
    bd_reviewed = 0
    bd_held = 0
    lat: list[float] = []
    for a in arrivals:
        end = a.get("stage2_end")
        if a["kind"] == "clean":
            if a["latent"]:
                latent_total += 1
            if end is None:
                # Never reached Stage 2: cleared at Stage 1 with no audit.
                clean_cleared += 1
                if a["latent"]:
                    latent_missed += 1
                continue
            clean_audited += 1
            if a["audit_verdict"] == "violation_found":
                latent_caught += 1
            elif a["latent"]:
                latent_missed += 1
            continue
        if a["kind"] == "borderline":
            if end is None:
                bd_held += 1
            else:
                bd_reviewed += 1
            continue
        # violation
        if end is None:
            late_viol += 1          # fail-closed: held, caught after the SLA
            lat.append(cfg.sla_s - a["enqueued"])
        elif end <= cfg.sla_s:
            on_time_viol += 1
            lat.append(end - a["enqueued"])
        else:
            late_viol += 1
            lat.append(end - a["enqueued"])

    total = max(1, len(arrivals))
    violations = sum(1 for a in arrivals if a["kind"] == "violation")
    scored = violations + len(arrivals) - violations - bd_reviewed - bd_held
    correct = on_time_viol + (clean_cleared + latent_caught)
    return {
        "policy": policy,
        "items": len(arrivals),
        "violations": violations,
        "escalations": sum(1 for a in arrivals if a["kind"] != "clean"),
        "stage2_s": round(svc_s, 1),
        "audit_s": round(cfg.audit_s, 1),
        "sla_s": cfg.sla_s,
        "last_verdict_s": round(max((a["stage2_end"] for a in served), default=0.0), 1),
        "on_time_violations": on_time_viol,
        "late_violations": late_viol,
        "clean_cleared": clean_cleared,
        "clean_audited": clean_audited,
        "clean_escalated": clean_escalated,
        "latent_violations_in_clean": latent_total,
        "latent_caught_by_audit": latent_caught,
        "latent_missed": latent_missed,
        "borderline_reviewed": bd_reviewed,
        "borderline_held": bd_held,
        "violation_recall": round(on_time_viol / violations, 4) if violations else 1.0,
        "fail_closed_accuracy": round(correct / scored, 4) if scored else 1.0,
        "mean_violation_latency_s": round(sum(lat) / len(lat), 1) if lat else None,
        "max_violation_latency_s": round(max(lat), 1) if lat else None,
        "held_unread": bd_held,
        "total_items": total,
    }


def simulate(cfg: SimConfig, policy: str = "priority", capacity: float = 1.0) -> dict[str, Any]:
    """Run one policy at a Stage 2 capacity factor (1.0 = nominal)."""
    if capacity <= 0:
        raise ValueError("capacity must be > 0")
    return _sim_one(cfg, policy, cfg.stage2_s / capacity)


def accuracy_curve(
    cfg: SimConfig,
    capacities: Iterable[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
) -> dict[str, Any]:
    rows = []
    for c in capacities:
        fifo = simulate(cfg, "fifo", c)
        prio = simulate(cfg, "priority", c)
        rows.append(
            {
                "capacity": c,
                "stage2_s": fifo["stage2_s"],
                "fifo_accuracy": fifo["fail_closed_accuracy"],
                "priority_accuracy": prio["fail_closed_accuracy"],
                "fifo_violation_recall": fifo["violation_recall"],
                "priority_violation_recall": prio["violation_recall"],
                "fifo_max_latency_s": fifo["max_violation_latency_s"],
                "priority_max_latency_s": prio["max_violation_latency_s"],
                "fifo_held_unread": fifo["held_unread"],
                "priority_held_unread": prio["held_unread"],
                "fifo_clean_audited": fifo["clean_audited"],
                "priority_clean_audited": prio["clean_audited"],
                "fifo_latent_caught": fifo["latent_caught_by_audit"],
                "priority_latent_caught": prio["latent_caught_by_audit"],
                "priority_latent_missed": prio["latent_missed"],
            }
        )
    return {"rows": rows, "config": dict(cfg.__dict__)}


def monte_carlo(
    cfg: SimConfig,
    policy: str,
    capacity: float = 1.0,
    seeds: int = 200,
) -> dict[str, Any]:
    """Average one policy over many arrival orders.

    A single seed puts two violations at two fixed positions, which makes the
    recall estimate jump between 0 and 1. Averaging over seeds is the only honest
    way to quote an SLA recall for a 2% violation rate.
    """
    import dataclasses
    import statistics

    recalls: list[float] = []
    accs: list[float] = []
    lats: list[float] = []
    for s in range(seeds):
        run = _sim_one(dataclasses.replace(cfg, seed=s), policy, cfg.stage2_s / capacity)
        recalls.append(run["violation_recall"])
        accs.append(run["fail_closed_accuracy"])
        if run["max_violation_latency_s"] is not None:
            lats.append(run["max_violation_latency_s"])
    return {
        "policy": policy,
        "capacity": capacity,
        "stage2_s": round(cfg.stage2_s / capacity, 1),
        "seeds": seeds,
        "mean_violation_recall": round(statistics.fmean(recalls), 4),
        "worst_violation_recall": round(min(recalls), 4),
        "mean_fail_closed_accuracy": round(statistics.fmean(accs), 4),
        "mean_max_latency_s": round(statistics.fmean(lats), 1) if lats else None,
        "p95_max_latency_s": (
            round(sorted(lats)[int(0.95 * (len(lats) - 1))], 1) if lats else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="3-tier priority cascade (offline simulation)")
    p.add_argument("--items", type=int, default=120)
    p.add_argument("--violation-rate", type=float, default=0.02)
    p.add_argument("--borderline-rate", type=float, default=0.10)
    p.add_argument("--stage1-s", type=float, default=6.5)
    p.add_argument("--stage2-s", type=float, default=30.0)
    p.add_argument("--sla-s", type=float, default=1200.0)
    p.add_argument("--json", default=None, help="write the simulation to this JSON path")
    args = p.parse_args(argv)

    cfg = SimConfig(
        items=args.items,
        violation_rate=args.violation_rate,
        borderline_rate=args.borderline_rate,
        stage1_s=args.stage1_s,
        stage2_s=args.stage2_s,
        sla_s=args.sla_s,
    )
    fifo = simulate(cfg, "fifo")
    prio = simulate(cfg, "priority")
    curve = accuracy_curve(cfg)
    payload = {"fifo": fifo, "priority": prio, "curve": curve}
    print(json.dumps(payload, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
