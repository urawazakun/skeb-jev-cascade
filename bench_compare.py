"""Benchmark llama-server (UD-IQ2_XXS) vs Strata Compact.

Compares single-token yes/no scoring latency on a normal rules prefix and on a
30k-token padded prefix, so KV-cache/prefill behaviour is visible.

This tool never launches a server and never touches a GPU directly. It only
calls endpoints that the operator already started. Live probing requires the
explicit --run flag; without it the script prints the plan and exits.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jev_client import JevPrompt, JevScore, build_prefix, make_jev_backend
from rules_loader import estimate_tokens, load_tree, pad_rule_context, tree_to_rules_text
from safety import guard_output_path, redact

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TREE = PROJECT_ROOT / "rules" / "skeb_tree.json"

BENCH_NODE = {
    "id": "bench_probe",
    "question": "Does this post contain a direct off-platform payment request?",
}

DEFAULT_POST = (
    "オリキャラの立ち絵をお願いします。ポーズはおまかせで、背景は透過で大丈夫です。"
    "納期はご無理のない範囲で構いません。"
)


def _median(vals: list[float]) -> float:
    return round(statistics.median(vals), 3) if vals else 0.0


def probe(
    label: str,
    backend,
    rules_text: str,
    post: str,
    *,
    runs: int = 3,
    warmup: bool = True,
) -> dict[str, Any]:
    """Run one configuration. Errors are captured, never raised."""
    prompt = build_prefix(rules_text, post, mode="chat")
    latencies: list[float] = []
    prompt_tokens = None
    cached_tokens = None
    errors: list[str] = []
    p_yes = None
    for i in range(runs + (1 if warmup else 0)):
        try:
            score: JevScore = backend.score(prompt, BENCH_NODE)
        except Exception as exc:  # noqa: BLE001
            errors.append(redact(str(exc)))
            break
        if i == 0 and warmup:
            continue
        latencies.append(score.latency_ms)
        prompt_tokens = score.prompt_tokens
        cached_tokens = score.cached_tokens
        p_yes = score.p_yes
    est = estimate_tokens(prompt.static_text())
    toks = prompt_tokens or est
    med_ms = _median(latencies)
    return {
        "label": label,
        "runs": len(latencies),
        "prompt_tokens": prompt_tokens,
        "prompt_tokens_estimated": est,
        "cached_tokens": cached_tokens,
        "median_ms": med_ms,
        "min_ms": round(min(latencies), 3) if latencies else 0.0,
        "max_ms": round(max(latencies), 3) if latencies else 0.0,
        "tokens_per_s": round(toks / (med_ms / 1000.0), 2) if med_ms > 0 else None,
        "p_yes": p_yes,
        "ok": not errors,
        "error": errors[0] if errors else None,
    }


def build_report(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    by_key = {(r["label"], r["context"]): r for r in rows}
    comparisons: list[dict[str, Any]] = []
    for ctx in config["contexts"]:
        llama = by_key.get(("llama-server UD-IQ2_XXS", ctx))
        strata = by_key.get(("Strata Compact", ctx))
        if llama and strata and llama.get("ok") and strata.get("ok") and strata["median_ms"] > 0:
            comparisons.append({
                "context": ctx,
                "llama_ms": llama["median_ms"],
                "strata_ms": strata["median_ms"],
                "strata_speedup": round(llama["median_ms"] / strata["median_ms"], 3),
                "prompt_tokens": strata.get("prompt_tokens") or llama.get("prompt_tokens"),
            })
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "rows": rows,
        "comparisons": comparisons,
    }


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "# llama-server vs Strata benchmark",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Runs per cell: {cfg['runs']} (+1 warmup)",
        f"- Pad target: {cfg['pad_tokens']} tokens",
        f"- llama endpoint: `{cfg['llama_url']}` model `{cfg['llama_model']}`",
        f"- Strata endpoint: `{cfg['strata_url']}` model `{cfg['strata_model']}`",
        "",
        "> No server was launched by this tool and no GPU was used directly.",
        "> Latency includes one decoded token; treat it as an upper bound on prefill.",
        "",
        "| endpoint | context | prompt tokens | cached | median ms | min ms | tok/s | ok | error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['label']} | {r['context']} | {r.get('prompt_tokens') or r.get('prompt_tokens_estimated')} | "
            f"{r.get('cached_tokens')} | {r['median_ms']} | {r['min_ms']} | "
            f"{r.get('tokens_per_s')} | {'yes' if r['ok'] else 'no'} | "
            f"{redact(r.get('error') or '')} |"
        )
    lines += ["", "## Comparison", ""]
    if report["comparisons"]:
        lines += ["| context | llama ms | Strata ms | Strata speedup |", "|---|---|---|---|"]
        for c in report["comparisons"]:
            lines.append(
                f"| {c['context']} | {c['llama_ms']} | {c['strata_ms']} | {c['strata_speedup']}x |"
            )
    else:
        lines.append("_No comparable successful cells._")
    lines.append("")
    return "\n".join(lines)


def run_bench(
    *,
    llama_url: str,
    strata_url: str,
    llama_model: str,
    strata_model: str,
    runs: int = 3,
    pad_tokens: int = 30_000,
    post: str = DEFAULT_POST,
    tree_path: str | Path = DEFAULT_TREE,
    transports: dict[str, Callable] | None = None,
) -> dict[str, Any]:
    tree = load_tree(tree_path)
    base_rules = tree_to_rules_text(tree)
    long_rules, pad_meta = pad_rule_context(base_rules, pad_tokens)
    contexts = [
        ("normal", base_rules, {"estimated_tokens": estimate_tokens(base_rules), "padded": False}),
        ("30k", long_rules, pad_meta),
    ]
    transports = transports or {}
    rows: list[dict[str, Any]] = []
    for label, kind, url, model in (
        ("llama-server UD-IQ2_XXS", "llama", llama_url, llama_model),
        ("Strata Compact", "strata", strata_url, strata_model),
    ):
        backend = make_jev_backend(
            kind, base_url=url, model=model, transport=transports.get(kind)
        )
        for ctx_name, rules_text, meta in contexts:
            row = probe(label, backend, rules_text, post, runs=runs)
            row["context"] = ctx_name
            row["context_meta"] = meta
            row["endpoint"] = url
            row["model"] = model
            rows.append(row)
    config = {
        "llama_url": llama_url,
        "strata_url": strata_url,
        "llama_model": llama_model,
        "strata_model": strata_model,
        "runs": runs,
        "pad_tokens": pad_tokens,
        "contexts": ["normal", "30k"],
    }
    return build_report(rows, config)


def save_report(report: dict[str, Any], out_prefix: str | None) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = Path(out_prefix) if out_prefix else PROJECT_ROOT / "out" / f"bench_{stamp}"
    prefix = guard_output_path(prefix, PROJECT_ROOT)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark llama-server vs Strata (no launch)")
    p.add_argument("--llama-url", default="http://127.0.0.1:8081")
    p.add_argument("--strata-url", default="http://127.0.0.1:8080")
    p.add_argument("--llama-model", default="Qwen3.8-Flash-Next-UD-IQ2_XXS")
    p.add_argument("--strata-model", default="Qwen3.8-Flash-Next-Strata-Compact")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--pad-tokens", type=int, default=30_000)
    p.add_argument("--out-prefix", default=None)
    p.add_argument("--run", action="store_true", help="actually contact the endpoints")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.run:
        print("DRY RUN — no endpoint contacted.")
        print(f"  llama:  {args.llama_url}  model={args.llama_model}")
        print(f"  strata: {args.strata_url}  model={args.strata_model}")
        print(f"  runs={args.runs} pad_tokens={args.pad_tokens}")
        print("Start the servers yourself (see launch templates) and pass --run.")
        return 0
    report = run_bench(
        llama_url=args.llama_url,
        strata_url=args.strata_url,
        llama_model=args.llama_model,
        strata_model=args.strata_model,
        runs=args.runs,
        pad_tokens=args.pad_tokens,
    )
    jp, mp = save_report(report, args.out_prefix)
    for r in report["rows"]:
        status = "ok" if r["ok"] else f"FAIL {redact(r.get('error') or '')}"
        print(f"{r['label']:<26} {r['context']:<7} {r['median_ms']:>9.1f} ms  "
              f"tokens={r.get('prompt_tokens') or r.get('prompt_tokens_estimated'):<7} {status}")
    print(f"json: {jp}\nmd:   {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
