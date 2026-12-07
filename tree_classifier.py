"""Tree traversal with early pruning, always-on guard hops and full traces.

The main walk is unchanged: one yes/no question per hop, one generated token
each, all hops sharing one byte-identical static prefix so the server's KV cache
is reused.

After the main walk terminates — on a leaf *or* on an early prune — every
``always_on_nodes`` guard from the rules tree is scored on that same prefix.
A guard can only add a tag and an escalation; it can never clear a flag the main
tree raised, and it never rewrites the main leaf.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jev_client import JevPrompt, JevScore, build_prefix
from rules_loader import (
    estimate_tokens,
    load_always_on_nodes,
    pad_rule_context,
    tree_to_rules_text,
)

FORCED_ACTION = "force_tag_and_escalate_stage2"


@dataclass
class ClassificationResult:
    post_id: str
    text: str
    severity: str
    flagged: bool
    leaf_id: str
    tag: str
    action: str
    pruned: bool
    ambiguous_path: bool
    question_count: int
    prefix_hash: str
    min_decision_prob: float
    path: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    # Always-on sidecar results, keyed by gate id, so the audit trail says which
    # gate fired, at which band, with which probability.
    always_on: dict[str, Any] = field(default_factory=dict)
    forced_escalation: bool = False
    forced_priority: int | None = None
    forced_tags: list[str] = field(default_factory=list)
    tag_original: str | None = None
    p_risk: float = 0.0

    @property
    def ai_tampering(self) -> dict[str, Any] | None:
        """Trace of the ai_tampering guard hop, if the tree ships one."""
        return self.always_on.get("ai_tampering_check")

    @property
    def jp_law_violation(self) -> dict[str, Any] | None:
        """Trace of the JP-law guard hop, if the tree ships one."""
        return self.always_on.get("jp_law_violation_check")

    @property
    def legal_review(self) -> bool:
        """True when a guard demanded a legal/human review (Priority 0)."""
        return any(
            isinstance(entry, dict) and entry.get("legal_review")
            for entry in self.always_on.values()
        )

    @property
    def escalation_priority(self) -> int | None:
        """Priority tier for the queue: 1 when a guard forced the escalation."""
        return self.forced_priority

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        out = {
            "post_id": self.post_id,
            "severity": self.severity,
            "flagged": self.flagged,
            "leaf_id": self.leaf_id,
            "tag": self.tag,
            "tag_original": self.tag_original,
            "action": self.action,
            "pruned": self.pruned,
            "ambiguous_path": self.ambiguous_path,
            "question_count": self.question_count,
            "prefix_hash": self.prefix_hash,
            "min_decision_prob": round(self.min_decision_prob, 6),
            "p_risk": round(self.p_risk, 6),
            "path": self.path,
            "always_on": self.always_on,
            "ai_tampering": self.always_on.get("ai_tampering_check"),
            "forced_escalation": self.forced_escalation,
            "forced_priority": self.forced_priority,
            "escalation_priority": self.forced_priority,
            "forced_tags": self.forced_tags,
            "error": self.error,
        }
        if include_text:
            out["text"] = self.text
        return out


class TreeClassifier:
    """Walks the binary tree, asking one yes/no question per hop."""

    def __init__(
        self,
        tree: dict[str, Any],
        backend,
        *,
        rules_text: str | None = None,
        pad_tokens: int = 0,
        tokenizer=None,
        prompt_mode: str = "chat",
        max_hops: int = 15,
        always_on: list[dict[str, Any]] | None = None,
        tamper_guard: bool = True,
    ) -> None:
        self.tree = tree
        self.backend = backend
        base_rules = rules_text if rules_text is not None else tree_to_rules_text(tree)
        self.pad_meta: dict[str, Any] = {}
        if pad_tokens:
            base_rules, self.pad_meta = pad_rule_context(base_rules, pad_tokens, tokenizer=tokenizer)
        self.rules_text = base_rules
        self.prompt_mode = prompt_mode
        self.max_hops = max_hops
        self.rules_tokens = estimate_tokens(base_rules)
        # Always-on guards come from the tree by default. An explicit list wins
        # over tamper_guard (it names exactly which sidecars to score);
        # tamper_guard=False alone disables the tree-derived guards.
        if always_on is not None:
            self.always_on: list[dict[str, Any]] = list(always_on)
        elif not tamper_guard:
            self.always_on = []
        else:
            self.always_on = load_always_on_nodes(tree)

    def _make_prompt(self, text: str, meta: dict[str, Any] | None) -> JevPrompt:
        return build_prefix(
            self.rules_text,
            text,
            mode=self.prompt_mode,
            meta=meta,
        )

    def classify(
        self,
        post_id: str,
        text: str,
        meta: dict[str, Any] | None = None,
    ) -> ClassificationResult:
        prompt = self._make_prompt(text, meta)
        node: dict[str, Any] = self.tree
        path: list[dict[str, Any]] = []
        ambiguous = False
        guard_error: str | None = None

        while node.get("kind") == "split":
            if len(path) >= self.max_hops:
                node = {
                    "id": "guard_max_hops",
                    "kind": "leaf",
                    "severity": "borderline",
                    "tag": "bd_guard_max_hops",
                    "action": "soft_flag_review",
                    "prune": False,
                }
                guard_error = "max hop guard reached"
                ambiguous = True
                break

            score: JevScore = self.backend.score(prompt, node)
            p_yes = score.p_yes
            b = float(node.get("borderline_threshold", 0.35))
            v = float(node.get("violation_threshold", 0.65))
            risk_dir = node.get("risk_direction", "none")

            if risk_dir in ("yes", "no"):
                p_risk = p_yes if risk_dir == "yes" else 1.0 - p_yes
                if p_risk >= v:
                    band = "violation_signal"
                    take_yes = risk_dir == "yes"
                elif p_risk <= b:
                    band = "clean_signal"
                    take_yes = risk_dir != "yes"
                else:
                    band = "borderline"
                    take_yes = p_yes >= 0.5
                    bd = node.get("borderline_to")
                    if isinstance(bd, dict):
                        path.append(
                            self._entry(node, score, band, "borderline_redirect", b, v, p_yes, p_risk)
                        )
                        node = bd
                        ambiguous = True
                        break
                    ambiguous = True
            else:
                if p_yes >= v:
                    band = "confident_yes"
                    take_yes = True
                elif p_yes <= b:
                    band = "confident_no"
                    take_yes = False
                else:
                    band = "ambiguous_route"
                    take_yes = p_yes >= 0.5 if node.get("tie_break", "yes") != "no" else p_yes > 0.5
                    ambiguous = True
                    bd = node.get("borderline_to")
                    if isinstance(bd, dict) and not node.get("continue_on_ambiguous"):
                        path.append(
                            self._entry(node, score, band, "ambiguous_redirect", b, v, p_yes, None)
                        )
                        node = bd
                        break

            decision = "yes" if take_yes else "no"
            path.append(self._entry(node, score, band, decision, b, v, p_yes,
                                    p_risk if risk_dir in ("yes", "no") else None))
            node = node["yes"] if take_yes else node["no"]

        leaf = node
        severity = leaf.get("severity", "borderline")
        if ambiguous and severity == "clean":
            severity = "borderline"
        tag = leaf.get("tag", "unknown")
        action = leaf.get("action", "soft_flag_review")
        leaf_id = leaf.get("id", "unknown")
        pruned = bool(leaf.get("prune", False))
        main_paths = list(path)
        main_min = min_decision_prob(main_paths)
        p_risk = max((float(p.get("p_risk") or 0.0) for p in main_paths), default=0.0)

        forced = False
        forced_priority: int | None = None
        forced_tags: list[str] = []
        always_on: dict[str, Any] = {}
        tag_original: str | None = None

        if self.always_on:
            always_on, forced, forced_priority, forced_tags = self._run_always_on(prompt, path)
            if forced:
                # A forced gate outranks the main tree in one direction only: it
                # promotes and it escalates. It never clears, and it never
                # rewrites the main leaf or the prune decision (both stay in the
                # record as the tree's own finding).
                band = always_on_band(always_on)
                if band == "violation":
                    severity = "risky"
                elif severity == "clean":
                    severity = "borderline"
                if forced_tags and tag not in forced_tags:
                    tag_original = tag
                    tag = forced_tags[0]
                action = _forced_action(
                    always_on, preferred_tag=forced_tags[0] if forced_tags else None
                )
                forced_priority = forced_priority if forced_priority is not None else 1

        return ClassificationResult(
            post_id=post_id,
            text=text,
            severity=severity,
            flagged=severity in ("risky", "borderline"),
            leaf_id=leaf_id,
            tag=tag,
            action=action,
            pruned=pruned,
            ambiguous_path=ambiguous,
            question_count=len(path),
            prefix_hash=prompt.static_hash(),
            min_decision_prob=main_min,
            p_risk=p_risk,
            path=path,
            error=guard_error,
            always_on=always_on,
            forced_escalation=forced,
            forced_priority=forced_priority,
            forced_tags=forced_tags,
            tag_original=tag_original,
        )

    def _run_always_on(
        self,
        prompt: JevPrompt,
        path: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, int | None, list[str]]:
        """Score every always-on sidecar on the already-built prefix.

        The prompt object is reused verbatim, so the static prefix hash is
        identical to the main tree's: the server reuses its KV cache and each
        gate costs one generated token, not one prefill.
        """
        results: dict[str, Any] = {}
        forced = False
        priority: int | None = None
        tags: list[str] = []

        for node in self.always_on:
            degraded = False
            try:
                score: JevScore = self.backend.score(prompt, node)
                degraded = bool(score.low_confidence)
                if degraded:
                    # Fail closed: one retry on the same prefix, then treat the
                    # hop as a coin flip (borderline) rather than letting a
                    # missing logprob clear the post.
                    score = self.backend.score(prompt, node)
                    degraded = bool(score.low_confidence)
            except Exception:  # noqa: BLE001 - infrastructure failure is not a clearance
                score = JevScore(
                    str(node.get("id", "always_on")), 0.5, 0.5,
                    low_confidence=True, backend="degraded",
                )
                degraded = True

            p_yes = 0.5 if degraded else score.p_yes
            risk_dir = node.get("risk_direction", "yes")
            p_risk = p_yes if risk_dir == "yes" else 1.0 - p_yes
            b = float(node.get("borderline_threshold", 0.35))
            v = float(node.get("violation_threshold", 0.65))
            if p_risk >= v:
                band, leaf = "violation", node.get("yes", {})
            elif p_risk >= b:
                band, leaf = "borderline", node.get("borderline_to") or node.get("yes", {})
            else:
                band, leaf = "clear", node.get("no", {})

            entry = self._entry(node, score, band, "yes" if band != "clear" else "no",
                                b, v, p_yes, p_risk)
            this_prio = leaf.get("priority", node.get("priority"))
            this_prio = 1 if this_prio is None else int(this_prio)
            entry["gate"] = node.get("id")
            entry["degraded_confidence"] = degraded
            entry["forced_tag"] = node.get("force_tag") if band != "clear" else None
            entry["review_required"] = band == "borderline"
            entry["action"] = leaf.get("action") if band != "clear" else None
            entry["priority"] = this_prio if band != "clear" else None
            entry["legal_review"] = bool(leaf.get("legal_review", False)) if band != "clear" else False
            entry["overrode_clean"] = band != "clear"
            results[node["id"]] = entry
            path.append(entry)

            if band != "clear":
                forced = True
                priority = this_prio if priority is None else min(priority, this_prio)
                force_tag = node.get("force_tag")
                if force_tag and force_tag not in tags:
                    tags.append(force_tag)

        return results, forced, priority, tags

    @staticmethod
    def _entry(
        node: dict[str, Any],
        score: JevScore,
        band: str,
        decision: str,
        b: float,
        v: float,
        p_yes: float,
        p_risk: float | None,
    ) -> dict[str, Any]:
        return {
            "node_id": node.get("id"),
            "question": node.get("question"),
            "p_yes": round(p_yes, 6),
            "p_risk": None if p_risk is None else round(p_risk, 6),
            "borderline_threshold": b,
            "violation_threshold": v,
            "band": band,
            "decision": decision,
            "token_confidence": round(score.confidence, 6),
            "low_confidence": score.low_confidence,
            "latency_ms": round(score.latency_ms, 3),
            "top": [
                {"token": item["token"], "logprob": round(item["logprob"], 4)}
                for item in score.top
            ],
        }

    def classify_many(self, rows: list[dict[str, Any]]) -> list[ClassificationResult]:
        """Strict input order. Any per-row failure is isolated, not reordered."""
        results: list[ClassificationResult] = []
        for row in rows:
            pid = str(row.get("id") or row.get("post_id") or len(results))
            text = str(row.get("text") or row.get("body") or "")
            meta = {"scene": row.get("scene"), "sub_scene": row.get("sub_scene")}
            try:
                results.append(self.classify(pid, text, meta))
            except Exception as exc:  # noqa: BLE001 - isolate one bad row
                results.append(
                    ClassificationResult(
                        post_id=pid,
                        text=text,
                        severity="borderline",
                        flagged=True,
                        leaf_id="error",
                        tag="error",
                        action="soft_flag_review",
                        pruned=False,
                        ambiguous_path=False,
                        question_count=0,
                        prefix_hash="",
                        min_decision_prob=0.0,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        return results


def _forced_action(always_on: dict[str, Any], preferred_tag: str | None = None) -> str:
    """Action of the gate that fired hardest, defaulting to the standard one.

    The gate with the lowest priority number wins (P0 before P1); the band is
    only a tie-breaker inside one priority.
    """
    candidates = [
        entry for entry in always_on.values()
        if entry.get("overrode_clean") and entry.get("action")
    ]
    if preferred_tag is not None:
        tagged = [e for e in candidates if e.get("forced_tag") == preferred_tag]
        if tagged:
            candidates = tagged
    if not candidates:
        return FORCED_ACTION
    best = min(
        candidates,
        key=lambda e: (
            e.get("priority") if e.get("priority") is not None else 99,
            0 if e.get("band") == "violation" else 1,
        ),
    )
    return str(best["action"])


def min_decision_prob(path: list[dict[str, Any]]) -> float:
    if not path:
        return 0.0
    vals = []
    for entry in path:
        p = float(entry.get("p_yes", 0.5))
        decision = entry.get("decision")
        vals.append(p if decision == "yes" else 1.0 - p)
    return min(vals)


# ---------------------------------------------------------------------------
# Always-on sidecar helpers: keep the audit trail readable at the record level.
# ---------------------------------------------------------------------------

def always_on_band(always_on: dict[str, Any]) -> str:
    """Worst band across the sidecars: violation > borderline > clear."""
    bands = {entry.get("band") for entry in always_on.values()}
    if "violation" in bands:
        return "violation"
    if "borderline" in bands:
        return "borderline"
    return "clear"


def always_on_leaf_id(always_on: dict[str, Any]) -> str:
    """Leaf id of the sidecar that fired hardest (violation before borderline)."""
    worst: tuple[int, str] = (-1, "unknown")
    rank = {"clear": 0, "borderline": 1, "violation": 2}
    for entry in always_on.values():
        band = entry.get("band", "clear")
        if rank.get(band, 0) > worst[0]:
            gate = entry.get("gate", "always_on")
            worst = (rank.get(band, 0), f"{gate}:{band}")
    return worst[1]
