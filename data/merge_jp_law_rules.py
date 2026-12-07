# -*- coding: utf-8 -*-
"""Merge rules/jp_law_violation_node.json into rules/skeb_tree.json.

Idempotent: re-running replaces the jp_law_violation_check entry instead of
appending a duplicate. The ai_tampering entry (if present) is left untouched.

Usage:  python data/merge_jp_law_rules.py [output_path]
Default output path is rules/skeb_tree.json itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TREE = ROOT / "rules" / "skeb_tree.json"
AUX = ROOT / "rules" / "jp_law_violation_node.json"

DROP = {
    "schema", "version", "compatible_tree_schema", "compatible_tree_version",
    "integration", "provenance",
}


def merge(tree: dict, aux: dict) -> dict:
    node = {k: v for k, v in aux.items() if k not in DROP}
    node["enabled"] = True
    node["always_on"] = True
    node["guaranteed_hops"] = 1

    nodes = [n for n in tree.get("always_on_nodes", []) if n.get("id") != node["id"]]
    nodes.append(node)
    # Deterministic order: Priority 0 legal gate first, then ai_tampering.
    nodes.sort(key=lambda n: (int(n.get("force_escalate", {}).get("priority", 9)), n.get("id", "")))
    tree["always_on_nodes"] = nodes

    tree["always_on_policy"] = {
        "runs": "after the main binary tree finishes, on every post, including posts pruned clean",
        "hop_order": [n.get("id") for n in nodes],
        "hops_added": len(nodes),
        "prefix": "byte-identical to the main-tree prefix; only the question suffix is appended, so the KV cache is reused",
        "priority_0": "jp_law_violation_check: p_yes >= 0.25 force-tags jp_law_violation and routes to Priority 0 (legal/human review); preempts Priority 1 and ai_tampering",
        "priority_1": "ai_tampering_check: p_yes >= 0.35 force-tags ai_tampering and interrupts at Priority 1",
        "no_downgrade": "an always-on node can only add a tag and an escalation; it never clears a main-tree flag",
        "ordering": "force-escalation adds the record to Stage 2 in input order; it never reorders the responder",
        "estimated_cost_ms": sum(int(n.get("cost", {}).get("expected_latency_ms", 0)) for n in nodes),
    }

    gate_id = node["id"]
    already = any(n.get("id") == gate_id for n in (tree.get("always_on_nodes") or []))
    current = int(tree.get("version", 1))
    target = 3 if gate_id == "jp_law_violation_check" else current
    # Idempotent: an already-merged gate does not bump the version again.
    tree["version"] = current if already else max(current + 1, target)
    desc = tree.get("description", "").rstrip()
    marker = "Version 3 adds"
    if marker not in desc:
        desc += (
            " Version 3 adds a second always-on guard (jp_law_violation_check) that runs "
            "after the main tree and after ai_tampering_check: any Japanese-law signal at "
            "p_yes >= 0.25 force-tags jp_law_violation and takes Priority 0, preempting "
            "Priority 1 Skeb violations and forcing legal plus human review in Stage 2."
        )
    tree["description"] = desc
    return tree


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else TREE
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    aux = json.loads(AUX.read_text(encoding="utf-8"))
    merged = merge(tree, aux)
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ids = [n.get("id") for n in merged["always_on_nodes"]]
    print(f"wrote {out} ({out.stat().st_size} bytes) always_on_nodes={ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
