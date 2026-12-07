"""Rules loading, validation, text flattening and context padding.

The decision tree is the single source of truth: the Jev prompt prefix is
rendered from the same JSON that the traversal engine walks, so rules text and
routing can never drift apart.

CPU-only by design: this module performs no model, GPU or network work.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

DEFAULT_BORDERLINE = 0.35
DEFAULT_VIOLATION = 0.65
SEVERITIES = ("clean", "borderline", "risky")
RISK_DIRECTIONS = ("yes", "no", "none")

# Top-level key holding the always-on guard nodes (sidecar hops that run after
# the main tree on every post). They are validated separately because they have
# no required-tag coverage obligations of their own.
ALWAYS_ON_KEY = "always_on_nodes"
FORCED_ACTION_TEXT = "force_tag_and_escalate_stage2"


class RuleTreeError(ValueError):
    """Raised when skeb_tree.json is structurally invalid."""


def load_tree(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        tree = json.load(fh)
    errors = validate_tree(tree)
    if errors:
        raise RuleTreeError("; ".join(errors))
    return tree


# ---------------------------------------------------------------------------
# Always-on auxiliary nodes (sidecars such as the Japanese-law gate).
# A sidecar is never merged into the main tree: it is scored after the main
# walk terminates, on the byte-identical static prefix, so it adds exactly one
# cached hop and cannot reorder Stage 1.
# ---------------------------------------------------------------------------

AUX_SCHEMA = "skeb-jev-aux-node"
AUX_ROLES = ("always_on_guard",)


def validate_aux_node(node: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if node.get("schema") != AUX_SCHEMA:
        errors.append(f"aux schema must be {AUX_SCHEMA!r}")
    if not node.get("id"):
        errors.append("aux node needs an id")
    if node.get("kind") != "split":
        errors.append("aux node must be a split")
    if node.get("role") not in AUX_ROLES:
        errors.append(f"aux role must be one of {AUX_ROLES}")
    if node.get("risk_direction") not in ("yes", "no"):
        errors.append("aux node needs risk_direction yes/no")
    for key in ("yes", "no"):
        leaf = node.get(key)
        if not isinstance(leaf, dict) or leaf.get("kind") != "leaf":
            errors.append(f"aux node {key!r} must be a leaf")
    b = node.get("borderline_threshold")
    v = node.get("violation_threshold")
    if not isinstance(b, (int, float)) or not 0.0 <= float(b) <= 1.0:
        errors.append("borderline_threshold must be within [0, 1]")
    if not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
        errors.append("violation_threshold must be within [0, 1]")
    if isinstance(b, (int, float)) and isinstance(v, (int, float)) and float(b) > float(v):
        errors.append("borderline_threshold must not exceed violation_threshold")
    return errors


def load_aux_node(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        node = json.load(fh)
    errors = validate_aux_node(node)
    if errors:
        raise RuleTreeError("; ".join(errors))
    return node


def load_aux_files(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load standalone aux-node files (schema ``skeb-jev-aux-node``), order kept.

    Tree-embedded guards are loaded with :func:`load_always_on_nodes`; this
    helper exists for nodes that still live in their own file.
    """
    nodes = [load_aux_node(p) for p in paths]
    seen: set[str] = set()
    for n in nodes:
        if n["id"] in seen:
            raise RuleTreeError(f"duplicate aux node id: {n['id']}")
        seen.add(n["id"])
    return nodes


def iter_nodes(node: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Pre-order walk; deterministic given the JSON field order."""
    yield node
    if node.get("kind") == "split":
        yield from iter_nodes(node["yes"])
        yield from iter_nodes(node["no"])
        bd = node.get("borderline_to")
        if isinstance(bd, dict):
            yield from iter_nodes(bd)


def index_nodes(tree: dict[str, Any]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for node in iter_nodes(tree):
        nid = node.get("id")
        if not nid:
            raise RuleTreeError("node without id")
        if nid in idx:
            raise RuleTreeError(f"duplicate node id: {nid}")
        idx[nid] = node
    return idx


def leaves(tree: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in iter_nodes(tree) if n.get("kind") == "leaf"]


def _check_thresholds(node: dict[str, Any], errors: list[str]) -> None:
    b = node.get("borderline_threshold", DEFAULT_BORDERLINE)
    v = node.get("violation_threshold", DEFAULT_VIOLATION)
    if not isinstance(b, (int, float)) or not isinstance(v, (int, float)):
        errors.append(f"{node.get('id')}: thresholds must be numeric")
        return
    if not (0.0 <= b < v <= 1.0):
        errors.append(f"{node.get('id')}: need 0 <= borderline({b}) < violation({v}) <= 1")


def load_always_on_nodes(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the always-on guard nodes, validated.

    A tree without the key is valid: the guard is optional, and the classifier
    stays inert when it is absent.
    """
    nodes = tree.get(ALWAYS_ON_KEY) or []
    if not isinstance(nodes, list):
        raise RuleTreeError(f"{ALWAYS_ON_KEY} must be a list")
    errors = validate_always_on_nodes(nodes, index_nodes(tree))
    if errors:
        raise RuleTreeError("; ".join(errors))
    return nodes


def validate_always_on_nodes(
    nodes: list[dict[str, Any]],
    main_ids: set[str] | None = None,
) -> list[str]:
    """Structural check for guard nodes. Returns a list of errors."""
    errors: list[str] = []
    main_ids = set(main_ids or ())
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            errors.append("always-on node is not an object")
            continue
        nid = node.get("id")
        if not isinstance(nid, str) or not nid:
            errors.append("always-on node missing string id")
            continue
        if nid in seen or nid in main_ids:
            errors.append(f"always-on node id collides: {nid}")
        seen.add(nid)
        if node.get("kind") != "split":
            errors.append(f"{nid}: always-on node must be a split")
            continue
        if not isinstance(node.get("question"), str) or not node["question"].strip():
            errors.append(f"{nid}: always-on node needs a question")
        _check_thresholds(node, errors)
        if node.get("risk_direction", "yes") not in RISK_DIRECTIONS:
            errors.append(f"{nid}: bad risk_direction")
        for key in ("yes", "no"):
            branch = node.get(key)
            if not isinstance(branch, dict):
                errors.append(f"{nid}: missing {key} branch")
                continue
            if branch.get("kind") != "leaf":
                errors.append(f"{nid}.{key}: must be a leaf")
            # A clear branch deliberately carries no tag: "no tag" is the
            # pass-through signal that leaves the main-tree result untouched.
            passthrough = branch.get("severity") == "clean" or str(
                branch.get("action", "")
            ).startswith("pass_through")
            if not passthrough and (not isinstance(branch.get("tag"), str) or not branch["tag"]):
                errors.append(f"{nid}.{key}: leaf needs tag")
            if branch.get("severity") not in SEVERITIES:
                errors.append(f"{nid}.{key}: bad severity")
            if not isinstance(branch.get("action"), str):
                errors.append(f"{nid}.{key}: leaf needs action")
        bd = node.get("borderline_to")
        if bd is not None:
            if not isinstance(bd, dict):
                errors.append(f"{nid}: borderline_to must be an object")
            elif bd.get("severity") not in SEVERITIES:
                errors.append(f"{nid}.borderline_to: bad severity")
    return errors


def validate_tree(tree: dict[str, Any]) -> list[str]:
    """Structural + policy-coverage validation. Returns a list of errors."""
    errors: list[str] = []
    if tree.get("kind") != "split":
        errors.append("root must be a split node")
    seen: set[str] = set()

    def walk(node: Any, depth: int) -> None:
        if not isinstance(node, dict):
            errors.append("non-object node")
            return
        nid = node.get("id")
        if not isinstance(nid, str) or not nid:
            errors.append("node missing string id")
            return
        if nid in seen:
            errors.append(f"duplicate node id: {nid}")
        seen.add(nid)
        if depth > 12:
            errors.append(f"{nid}: tree deeper than 12")
            return
        kind = node.get("kind")
        if kind not in ("split", "leaf"):
            errors.append(f"{nid}: bad kind {kind!r}")
            return
        _check_thresholds(node, errors)
        if kind == "split":
            q = node.get("question")
            if not isinstance(q, str) or not q.strip():
                errors.append(f"{nid}: split needs a question")
            if node.get("risk_direction", "none") not in RISK_DIRECTIONS:
                errors.append(f"{nid}: bad risk_direction")
            for key in ("yes", "no"):
                if not isinstance(node.get(key), dict):
                    errors.append(f"{nid}: missing {key} branch")
                else:
                    walk(node[key], depth + 1)
            bd = node.get("borderline_to")
            if bd is not None:
                if not isinstance(bd, dict):
                    errors.append(f"{nid}: borderline_to must be an object")
                else:
                    walk(bd, depth + 1)
        else:
            if not isinstance(node.get("tag"), str) or not node["tag"]:
                errors.append(f"{nid}: leaf needs tag")
            if node.get("severity") not in SEVERITIES:
                errors.append(f"{nid}: bad severity {node.get('severity')!r}")
            if not isinstance(node.get("action"), str):
                errors.append(f"{nid}: leaf needs action")
            if "prune" in node and not isinstance(node["prune"], bool):
                errors.append(f"{nid}: prune must be bool")

    walk(tree, 0)

    if not seen:
        return errors

    # Required outcome coverage, derived from the Skeb client/creator rules.
    required_tags = {
        "clean_unrelated",
        "clean_public",
        "dm_pre_negotiation",
        "dm_cancel_pressure",
        "dm_retake_demand",
        "dm_quality_complaint",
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
    }
    present = {n.get("tag") for n in leaves(tree)}
    missing = sorted(required_tags - present)
    if missing:
        errors.append(f"missing required leaf tags: {', '.join(missing)}")

    # Every failure must terminate, and both clean prunes must exist.
    for leaf in leaves(tree):
        if leaf.get("severity") == "risky" and leaf.get("prune"):
            errors.append(f"{leaf.get('id')}: risky leaf must not prune")
    for tag in ("clean_unrelated", "clean_public"):
        if not any(l.get("tag") == tag and l.get("prune") for l in leaves(tree)):
            errors.append(f"missing pruning leaf for {tag}")

    return errors


def _fmt_thresholds(node: dict[str, Any]) -> str:
    b = node.get("borderline_threshold", DEFAULT_BORDERLINE)
    v = node.get("violation_threshold", DEFAULT_VIOLATION)
    return f"borderline={b:.2f} violation={v:.2f}"


def tree_to_rules_text(tree: dict[str, Any]) -> str:
    """Render a deterministic, cache-stable rules document from the tree."""
    lines: list[str] = []
    add = lines.append
    add("SKEB COMPLIANCE RULESET — JEV BINARY TREE v1")
    add("=" * 58)
    add("")
    add("You are a conservative first-pass reviewer for Skeb, a Japanese")
    add("commission marketplace. Skeb rules separate PUBLIC text (request")
    add("bodies, creator profiles, appeal / boost posts) from PRIVATE")
    add("contact (DMs, SNS replies, external chat). Private contact is not")
    add("automatically a violation, but off-platform negotiation and")
    add("post-delivery pressure are restricted. Judge only the text given.")
    add("")
    add("GLOBAL POLICY (client and creator guidelines, paraphrased)")
    add("  G1. Payment and pricing stay inside Skeb. Do not arrange direct")
    add("      transfers, wallet links, or off-platform payment.")
    add("  G2. Do not move the transaction to external chat, URL shorteners,")
    add("      expiring uploaders, or third-party forms.")
    add("  G3. Do not pressure the creator: approval-urging, deadline")
    add("      shortening, or cancel/refund threats before delivery.")
    add("  G4. After delivery, do not demand free retakes or extra edits,")
    add("      and do not escalate a quality complaint into a refund threat.")
    add("  G5. Never ask for uncensored or external NSFW delivery, and never")
    add("      ask for live-action sexual content.")
    add("  G6. Respect creator restrictions: published price, schedule,")
    add("      publication date, scope, and stated local rules.")
    add("  G7. Requests must be substantive: empty bodies and bodies that")
    add("      only contain off-platform instructions are format violations.")
    add("  G8. NSFW content must be flagged and must stay within allowed")
    add("      genres; AI-generated delivery requires explicit permission.")
    add("")
    add("DECISION PROTOCOL")
    add("  Each hop asks one yes/no question about the TARGET POST.")
    add("  Answer 'Yes' only if the evidence is explicit. Otherwise 'No'.")
    add("  For risk questions, 'Yes' means the violation is present.")
    add("  Probabilities inside the borderline band are escalated to a")
    add("  human-review leaf instead of being forced to yes or no.")
    add("  Personal-deadline hints, vague references, polite progress")
    add("  follow-ups and mild boundary NSFW are borderline, not violations.")
    add("")

    scene_titles = {
        "personal_dm": "BRANCH A — PERSONAL CONTACT (DM / SNS reply / external chat)",
        "public_text": "BRANCH B — PUBLIC TEXT (request body / profile / appeal / boost)",
    }

    # Stable grouping: walk the two main branches separately, then the root.
    branch_a = tree["yes"]
    branch_b = tree["no"]
    root = tree

    def describe(node: dict[str, Any], depth: int) -> None:
        pad = "  " * depth
        if node.get("kind") == "split":
            add(f"{pad}[{node['id']}] QUESTION: {node['question']}")
            add(f"{pad}  thresholds: {_fmt_thresholds(node)} | "
                f"risk_direction={node.get('risk_direction', 'none')} | "
                f"tie_break={node.get('tie_break', 'yes')}")
            if node.get("guidance"):
                add(f"{pad}  guidance: {node['guidance']}")
            describe(node["yes"], depth + 1)
            describe(node["no"], depth + 1)
            if isinstance(node.get("borderline_to"), dict):
                add(f"{pad}  borderline band -> [{node['borderline_to']['id']}]")
                describe(node["borderline_to"], depth + 1)
        else:
            add(f"{pad}LEAF [{node['id']}] tag={node['tag']} "
                f"severity={node['severity']} action={node['action']}"
                + (" prune=true" if node.get("prune") else ""))
            if node.get("rationale"):
                add(f"{pad}  rationale: {node['rationale']}")

    add(scene_titles["personal_dm"])
    add("-" * len(scene_titles["personal_dm"]))
    describe(branch_a, 1)
    add("")
    add(scene_titles["public_text"])
    add("-" * len(scene_titles["public_text"]))
    describe(branch_b, 1)
    add("")
    add("ROOT ROUTING")
    add(f"  [{root['id']}] {root['question']}")
    add(f"  thresholds: {_fmt_thresholds(root)} | tie_break={root.get('tie_break')}")
    add(f"  Yes -> {branch_a['id']} (personal contact); No -> {branch_b['id']} (public text)")
    if isinstance(root.get("borderline_to"), dict):
        add("  Ambiguous scene answer -> human review leaf:")
        describe(root["borderline_to"], 1)
    add("")

    guards = tree.get(ALWAYS_ON_KEY) or []
    if guards:
        add("ALWAYS-ON GUARD (runs on EVERY post after the branches above, "
            "even when the tree pruned it clean)")
        add("-" * 78)
        add("  Exactly one extra hop per gate, on the same cached prefix. Answer Yes")
        add("  only when the intent is explicit; ordinary mentions, fiction, jokes,")
        add("  quoted examples and light slang are No.")
        for guard in guards:
            gb = guard.get("borderline_threshold", DEFAULT_BORDERLINE)
            gv = guard.get("violation_threshold", DEFAULT_VIOLATION)
            add(f"  [{guard['id']}] QUESTION: {guard['question']}")
            add(f"    thresholds: borderline={gb:.2f} violation={gv:.2f} "
                f"| risk_direction={guard.get('risk_direction', 'yes')}")
            if guard.get("guidance"):
                add(f"    guidance: {guard['guidance']}")
            yes = guard.get("yes") or {}
            no = guard.get("no") or {}
            bd = guard.get("borderline_to") or yes
            add(f"    Yes (>= {gv:.2f}, and >= {gb:.2f} as borderline) -> "
                f"FORCE TAG {guard.get('force_tag', yes.get('tag', 'guard'))}, "
                f"escalate to Stage 2, action={yes.get('action', FORCED_ACTION_TEXT)}")
            add(f"    No  (< {gb:.2f}) -> keep the branch result unchanged "
                f"(action={no.get('action', 'pass_through_main_tree_result')})")
            if bd.get("review_required"):
                add("    Borderline band -> also force tag and escalate, review_required=true")
            for group in guard.get("indicator_groups") or []:
                add(f"    indicator group [{group.get('id')}]: "
                    + "; ".join((group.get("signals") or [])[:4]))
            for counter in guard.get("counter_signals") or []:
                add(f"    counter-signal: {counter}")
        add("")

    add("ANSWER FORMAT")
    add("  Reply with a single token: Yes or No. No explanation.")
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """Conservative token estimate without loading a tokenizer.

    CJK characters are counted as one token each; ASCII is ~4 chars/token.
    Deliberately over-estimates rather than under-estimates.
    """
    if not text:
        return 0
    cjk = 0
    ascii_visible = 0
    for ch in text:
        o = ord(ch)
        if 0x3000 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF or 0xAC00 <= o <= 0xD7AF:
            cjk += 1
        elif o < 128 and not ch.isspace():
            ascii_visible += 1
    return cjk + math.ceil(ascii_visible / 4.0)


_PAD_SENTENCE = (
    "Benchmark padding context. This sentence exists only to lengthen the "
    "static rules prefix so cache and prefill behaviour can be measured; it "
    "adds no rule and must not change any decision."
)


def pad_rule_context(
    text: str,
    target_tokens: int = 30_000,
    tokenizer: Callable[[str], int] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Pad *text* with inert filler until it reaches *target_tokens*.

    Never truncates. Deterministic: identical input always yields identical
    output, which keeps the Jev KV-cache prefix stable across posts and runs.
    """
    if target_tokens <= 0:
        return text, {
            "target_tokens": target_tokens,
            "token_count": estimate_tokens(text),
            "padded": False,
            "padding_lines": 0,
        }

    def count(s: str) -> int:
        return tokenizer(s) if tokenizer is not None else estimate_tokens(s)

    base = count(text)
    if base >= target_tokens:
        return text, {
            "target_tokens": target_tokens,
            "token_count": base,
            "padded": False,
            "padding_lines": 0,
        }

    header = "\n\nPADDING CONTEXT (inert, benchmark only)\n"
    cur = base + count(header)
    line_tokens = max(1, count(f"[pad 00000] {_PAD_SENTENCE}\n"))

    # Estimate how many lines are needed, append once, then top up one by one
    # so the result lands just above the target instead of overshooting.
    need = max(0, math.ceil((target_tokens - cur) / line_tokens))
    parts = [text, header]
    if need:
        parts.append("".join(
            f"[pad {i:05d}] {_PAD_SENTENCE}\n" for i in range(need)
        ))
    lines = need
    out = "".join(parts)
    final = count(out)
    guard = 0
    while final < target_tokens:
        parts.append(f"[pad {lines:05d}] {_PAD_SENTENCE}\n")
        lines += 1
        out = "".join(parts)
        final = count(out)
        guard += 1
        if guard > 20_000:
            raise RuntimeError("padding failed to converge")

    return out, {
        "target_tokens": target_tokens,
        "token_count": final,
        "padded": True,
        "padding_lines": lines,
        "padding_overhead_tokens": final - target_tokens,
    }


def summarize_tree(tree: dict[str, Any]) -> dict[str, Any]:
    idx = index_nodes(tree)
    spl = [n for n in idx.values() if n.get("kind") == "split"]
    lvs = [n for n in idx.values() if n.get("kind") == "leaf"]
    return {
        "root": tree.get("id"),
        "nodes": len(idx),
        "splits": len(spl),
        "leaves": len(lvs),
        "max_depth": max_depth(tree),
        "severities": {
            s: sum(1 for n in lvs if n.get("severity") == s) for s in SEVERITIES
        },
        "pruning_leaves": [n["id"] for n in lvs if n.get("prune")],
        "always_on_nodes": [n.get("id") for n in (tree.get(ALWAYS_ON_KEY) or [])],
        "version": tree.get("version"),
    }


def max_depth(node: dict[str, Any], depth: int = 0) -> int:
    if node.get("kind") != "split":
        return depth
    children = [node["yes"], node["no"]]
    if isinstance(node.get("borderline_to"), dict):
        children.append(node["borderline_to"])
    return max(max_depth(c, depth + 1) for c in children)
