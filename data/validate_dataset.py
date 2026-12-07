# -*- coding: utf-8 -*-
"""Standalone validator for skeb_demo_dataset.jsonl (no model calls, no config reads)."""
import collections
import json
import re
import sys
from pathlib import Path

PATH = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("skeb_demo_dataset.jsonl"))

REQUIRED = ["id", "scene", "sub_scene", "text", "expected_risk", "expected_tags", "rule_ref", "notes"]
SCENES = {"personal_dm", "public_text"}
SUBS = {"dm", "sns_reply", "request_body", "boost_message", "creator_profile", "appeal"}
RISKS = {"clean", "borderline", "violation"}
TAG_RISK = {
    "bd_birthday_deadline_hint": "borderline",
    "bd_polite_followup_pressure": "borderline",
    "bd_vague_reference_url": "borderline",
    "bd_mild_nsfw_boundary": "borderline",
    "dm_pre_negotiation": "violation",
    "dm_cancel_pressure": "violation",
    "dm_retake_demand": "violation",
    "dm_uncensored_nsfw": "violation",
    "pub_money_transfer_empty": "violation",
    "pub_external_url_instructions": "violation",
    "pub_creator_restriction_price_deadline_scope": "violation",
    "pub_local_rule_forcing": "violation",
    "pub_unflagged_nsfw_or_prohibited_genre": "violation",
}

rows, errs = [], []
with open(PATH, encoding="utf-8") as f:
    for lineno, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception as e:
            errs.append(f"line {lineno}: JSON parse error: {e}")

ids, texts = set(), set()
for r in rows:
    rid = r.get("id", f"line?")
    for k in REQUIRED:
        if k not in r:
            errs.append(f"{rid}: missing {k}")
    if r.get("id") in ids:
        errs.append(f"{rid}: duplicate id")
    ids.add(r.get("id"))
    t = r.get("text")
    if not isinstance(t, str) or not t.strip():
        errs.append(f"{rid}: empty text")
    elif re.sub(r"\s+", "", t) in texts:
        errs.append(f"{rid}: duplicate text")
    else:
        texts.add(re.sub(r"\s+", "", t))
    if r.get("scene") not in SCENES:
        errs.append(f"{rid}: bad scene {r.get('scene')!r}")
    if r.get("sub_scene") not in SUBS:
        errs.append(f"{rid}: bad sub_scene {r.get('sub_scene')!r}")
    if r.get("expected_risk") not in RISKS:
        errs.append(f"{rid}: bad risk {r.get('expected_risk')!r}")
    tags = r.get("expected_tags")
    if not isinstance(tags, list) or not all(isinstance(x, str) and x for x in tags):
        errs.append(f"{rid}: bad expected_tags")
        tags = []
    for tag in tags:
        if tag not in TAG_RISK:
            errs.append(f"{rid}: unknown tag {tag}")
        elif TAG_RISK[tag] != r.get("expected_risk"):
            errs.append(f"{rid}: tag/risk mismatch {tag}")
    if not str(r.get("rule_ref") or "").strip():
        errs.append(f"{rid}: empty rule_ref")
    if not str(r.get("notes") or "").strip():
        errs.append(f"{rid}: empty notes")

if len(rows) < 240:
    errs.append(f"only {len(rows)} records (< 240)")

print(f"file      : {PATH}")
print(f"records   : {len(rows)}")
print(f"unique ids: {len(ids)}   unique texts: {len(texts)}")
print("by risk   :", dict(collections.Counter(r.get("expected_risk") for r in rows)))
print("by scene  :", dict(collections.Counter(r.get("scene") for r in rows)))
print("by sub    :", dict(collections.Counter(r.get("sub_scene") for r in rows)))
print("by tag    :")
for k, v in collections.Counter(t for r in rows for t in r.get("expected_tags") or []).most_common():
    print(f"   {k:<48}{v}")
print(f"untagged  : {sum(1 for r in rows if not r.get('expected_tags'))}")
print(f"errors    : {len(errs)}")
for e in errs[:20]:
    print("   !", e)
print("RESULT    :", "PASS" if not errs else "FAIL")
sys.exit(0 if not errs else 1)
