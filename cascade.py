"""End-to-end JSONL runner: classify -> sequential respond -> reports.

Ordering is strictly input order. A post is responded to immediately after it
is classified (riskier posts are not batched or reordered), and the responder
itself is sequential.

Default run is offline (mock backend + mock responder). No GPU, no server
launch, no network unless an explicit backend/responder is requested.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

# The dev Python runs with safe-path semantics; make sibling modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hermes_responder import DEFAULT_HERMES_HOME, make_responder
from jev_client import make_jev_backend
from rules_loader import load_tree, summarize_tree
from safety import guard_output_path, guard_path, redact
from tree_classifier import TreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TREE = PROJECT_ROOT / "rules" / "skeb_tree.json"
DEFAULT_HERMES = Path(os.environ.get("HERMES_BIN", "hermes"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path.name}:{lineno}: record must be an object")
            rows.append(obj)
    return rows


def _excerpt(text: str, limit: int = 110) -> str:
    clean = " ".join(str(text).split())
    clean = redact(clean)
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _label_agreement(records: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [r for r in records if r.get("expected", {}).get("risk")]
    if not labeled:
        return {"labeled": 0}
    sev_ok = sum(1 for r in labeled if r["expected"]["risk"] == r["classification"]["severity"])
    tag_checked = 0
    tag_ok = 0
    for r in labeled:
        expected_tags = r["expected"].get("tags") or []
        if expected_tags:
            tag_checked += 1
            if r["classification"]["tag"] in expected_tags:
                tag_ok += 1
    return {
        "labeled": len(labeled),
        "severity_accuracy": round(sev_ok / len(labeled), 4),
        "severity_matches": sev_ok,
        "tag_checked": tag_checked,
        "tag_hit_rate": round(tag_ok / tag_checked, 4) if tag_checked else None,
    }


def summarize(records: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    sev = Counter(r["classification"]["severity"] for r in records)
    tags = Counter(r["classification"]["tag"] for r in records)
    flagged = [r for r in records if r["classification"]["flagged"]]
    responded = [r for r in records if r.get("responder")]
    resp_ok = sum(1 for r in responded if r["responder"].get("ok"))
    errors = [
        {"post_id": r["post_id"], "error": r["classification"].get("error")}
        for r in records
        if r["classification"].get("error")
    ]
    qcounts = [r["classification"]["question_count"] for r in records]
    probs = [r["classification"]["min_decision_prob"] for r in records]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "totals": {
            "records": len(records),
            "flagged": len(flagged),
            "clean": sev.get("clean", 0),
            "risky": sev.get("risky", 0),
            "borderline": sev.get("borderline", 0),
            "pruned": sum(1 for r in records if r["classification"]["pruned"]),
            "ambiguous_paths": sum(1 for r in records if r["classification"]["ambiguous_path"]),
            "responder_calls": len(responded),
            "responder_ok": resp_ok,
            "responder_failed": len(responded) - resp_ok,
            "classifier_errors": len(errors),
            "avg_questions": round(sum(qcounts) / len(qcounts), 3) if qcounts else 0.0,
            "min_decision_prob_mean": round(sum(probs) / len(probs), 4) if probs else 0.0,
            "min_decision_prob_min": round(min(probs), 4) if probs else 0.0,
        },
        "by_severity": dict(sev),
        "by_tag": dict(tags.most_common()),
        "label_agreement": _label_agreement(records),
        "errors": errors,
    }


def render_markdown(
    records: list[dict[str, Any]], summary: dict[str, Any], tree_info: dict[str, Any]
) -> str:
    s = summary["totals"]
    cfg = summary["config"]
    lines: list[str] = []
    a = lines.append
    a("# Skeb Jev Cascade Report")
    a("")
    a(f"- Generated: {summary['generated_at']}")
    a(f"- Input: `{cfg['input']}`")
    a(f"- Jev backend: `{cfg['jev_backend']}` | Responder: `{cfg['responder']}`")
    a(f"- Rules tokens (estimated): {cfg['rules_tokens']} | pad target: {cfg['pad_tokens']}")
    a(f"- Tree: {tree_info['nodes']} nodes / {tree_info['splits']} splits / "
      f"{tree_info['leaves']} leaves / depth {tree_info['max_depth']}")
    a("")
    a("> Safety: this run used no GPU, launched no inference server, and did not "
      "read any credential file. Every hop is a single-token yes/no score.")
    a("")
    a("## Summary")
    a("")
    a("| metric | value |")
    a("|---|---|")
    for key in (
        "records", "flagged", "risky", "borderline", "clean", "pruned",
        "ambiguous_paths", "responder_calls", "responder_ok", "responder_failed",
        "classifier_errors", "avg_questions", "min_decision_prob_mean",
        "min_decision_prob_min",
    ):
        a(f"| {key} | {s[key]} |")
    a("")
    la = summary.get("label_agreement", {})
    if la.get("labeled"):
        a("## Label agreement (demo set)")
        a("")
        a(f"- labeled records: {la['labeled']}")
        a(f"- severity accuracy: {la['severity_accuracy']:.2%} ({la['severity_matches']}/{la['labeled']})")
        if la.get("tag_hit_rate") is not None:
            a(f"- tag hit rate: {la['tag_hit_rate']:.2%} over {la['tag_checked']} non-empty tags")
        a("")
    a("## Tag distribution")
    a("")
    a("| tag | count |")
    a("|---|---|")
    for tag, count in summary["by_tag"].items():
        a(f"| `{tag}` | {count} |")
    a("")
    a("## Flagged posts (risky / borderline)")
    a("")
    if not records:
        a("_No records._")
    else:
        a("| id | severity | tag | hops | min p | responder | excerpt |")
        a("|---|---|---|---|---|---|---|")
        shown = 0
        for r in records:
            c = r["classification"]
            if not c["flagged"]:
                continue
            resp = r.get("responder")
            resp_cell = "—" if not resp else ("ok" if resp["ok"] else "FAIL")
            a(f"| {r['post_id']} | {c['severity']} | `{c['tag']}` | {c['question_count']} | "
              f"{c['min_decision_prob']:.3f} | {resp_cell} | {_excerpt(r['text'], 70)} |")
            shown += 1
            if shown >= 200:
                a("| … | | | | | | truncated |")
                break
    a("")
    if summary["errors"]:
        a("## Errors")
        a("")
        for err in summary["errors"]:
            a(f"- `{err['post_id']}`: {redact(str(err['error']))}")
        a("")
    a("## Probability trace format")
    a("")
    a("Each record in the JSONL carries `classification.path`, a list of hops with")
    a("`node_id`, `question`, `p_yes`, `band`, `decision`, thresholds, token")
    a("confidence, and the top logprob tokens. This is the full trace needed to")
    a("audit any decision without re-running the model.")
    a("")
    return "\n".join(lines)


def build_config(args: argparse.Namespace, tree_info: dict[str, Any], rules_tokens: int) -> dict[str, Any]:
    return {
        "input": str(args.input),
        "jev_backend": args.jev_backend,
        "jev_base_url": args.jev_base_url,
        "jev_model": args.jev_model,
        "responder": "none" if args.no_respond else args.responder,
        "responder_base_url": args.responder_base_url,
        "responder_model": args.responder_model,
        "pad_tokens": args.pad_tokens,
        "rules_tokens": rules_tokens,
        "tree": tree_info,
        "prompt_mode": args.prompt_mode,
        "mock_use_scene": args.mock_use_scene,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_path = guard_path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"input not found: {input_path}")
    rows = read_jsonl(input_path)
    if args.limit:
        rows = rows[: args.limit]

    tree = load_tree(args.tree)
    tree_info = summarize_tree(tree)

    backend = make_jev_backend(
        args.jev_backend,
        base_url=args.jev_base_url,
        model=args.jev_model,
        mode=args.prompt_mode,
        use_scene_hint=args.mock_use_scene,
    )
    classifier = TreeClassifier(
        tree,
        backend,
        pad_tokens=args.pad_tokens,
        prompt_mode=args.prompt_mode,
    )

    responder = None
    if not args.no_respond and args.responder != "none":
        kwargs: dict[str, Any] = {"model": args.responder_model}
        if args.responder in ("strata", "strata-direct"):
            kwargs["base_url"] = args.responder_base_url
        if args.responder == "hermes":
            kwargs["hermes_launcher"] = args.hermes_launcher
            kwargs["python_exe"] = args.hermes_python
            kwargs["timeout"] = args.hermes_timeout
            kwargs["hermes_home"] = args.hermes_home
        responder = make_responder(args.responder, **kwargs)

    records: list[dict[str, Any]] = []
    for row in rows:  # strict input order
        pid = str(row.get("id") or row.get("post_id") or f"row-{len(records)}")
        text = str(row.get("text") or row.get("body") or "")
        meta = {"scene": row.get("scene"), "sub_scene": row.get("sub_scene")}
        cls = classifier.classify(pid, text, meta)
        rec: dict[str, Any] = {
            "post_id": pid,
            "text": redact(text),  # never persist credential-shaped strings
            "scene": row.get("scene"),
            "sub_scene": row.get("sub_scene"),
            "expected": {
                "risk": row.get("expected_risk"),
                "tags": row.get("expected_tags") or [],
            },
            "classification": cls.to_dict(include_text=False),
            "responder": None,
        }
        if responder is not None and cls.flagged:
            # Inline, sequential: response order follows record order exactly.
            res = responder.respond_many([(pid, text, cls)], fail_fast=args.fail_fast)[0]
            rec["responder"] = res.to_dict()
            if args.fail_fast and not res.ok:
                records.append(rec)
                break
        records.append(rec)

    config = build_config(args, tree_info, classifier.rules_tokens)
    summary = summarize(records, config)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = Path(args.out_prefix) if args.out_prefix else (PROJECT_ROOT / "out" / f"cascade_{stamp}")
    prefix = guard_output_path(prefix, PROJECT_ROOT)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = prefix.with_suffix(".jsonl")
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary["outputs"] = {
        "jsonl": str(jsonl_path),
        "json": str(json_path),
        "markdown": str(md_path),
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(records, summary, tree_info))

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skeb Jev cascade runner (CPU/mock by default)")
    p.add_argument("--input", required=True, help="input JSONL with id/text (optional scene)")
    p.add_argument("--tree", default=str(DEFAULT_TREE))
    p.add_argument("--jev-backend", default="mock", choices=["mock", "strata", "llama"])
    p.add_argument("--jev-base-url", default="http://127.0.0.1:8080")
    p.add_argument("--jev-model", default="")
    p.add_argument("--prompt-mode", default="chat", choices=["chat", "completion"])
    p.add_argument("--responder", default="mock", choices=["mock", "hermes", "strata", "none"])
    p.add_argument("--responder-base-url", default="http://127.0.0.1:8080")
    p.add_argument("--responder-model", default="")
    p.add_argument("--hermes-launcher", default=str(DEFAULT_HERMES))
    p.add_argument("--hermes-python", default=None)
    p.add_argument("--hermes-timeout", type=float, default=240.0)
    p.add_argument("--hermes-home", default=str(DEFAULT_HERMES_HOME),
                   help="HERMES_HOME for the hermes responder (minimal Skeb profile)")
    p.add_argument("--no-respond", action="store_true", help="classify only")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--pad-tokens", type=int, default=0, help="pad rules prefix (e.g. 30000)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--mock-use-scene", action="store_true",
                   help="let the mock backend use the scene field (plumbing demos only)")
    p.add_argument("--out-prefix", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run(args)
    except Exception as exc:  # noqa: BLE001
        print(f"cascade failed: {redact(str(exc))}", file=sys.stderr)
        return 2
    t = summary["totals"]
    print(f"records={t['records']} flagged={t['flagged']} risky={t['risky']} "
          f"borderline={t['borderline']} clean={t['clean']} errors={t['classifier_errors']}")
    print(f"jsonl: {summary['outputs']['jsonl']}")
    print(f"json:  {summary['outputs']['json']}")
    print(f"md:    {summary['outputs']['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
