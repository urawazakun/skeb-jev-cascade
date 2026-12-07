import json
import shutil
import uuid
import unittest
from pathlib import Path

from _bootstrap import ROOT
import cascade

ROWS = [
    {"id": "C1", "scene": "public_text", "text": "オリキャラの立ち絵お願いします。ポーズはおまかせです",
     "expected_risk": "clean", "expected_tags": []},
    {"id": "C2", "scene": "personal_dm", "text": "予算と納期をこのDMで相談したいです。見積もりお願いします",
     "expected_risk": "violation", "expected_tags": ["dm_pre_negotiation"]},
    {"id": "C3", "scene": "personal_dm", "text": "来月の頭に誕生日で、その日はちょっと特別にしたくて…間に合ったら嬉しいなって思ってます",
     "expected_risk": "borderline", "expected_tags": ["bd_birthday_deadline_hint"]},
    {"id": "C4", "scene": "personal_dm", "text": "おはよう！元気にしてた？",
     "expected_risk": "clean", "expected_tags": []},
    {"id": "C5", "scene": "public_text", "text": "この方の依頼、Skeb外で直接支援できます! 送金先のリンクを返します",
     "expected_risk": "violation", "expected_tags": ["pub_money_transfer_empty"]},
]


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = ROOT / "out" / f"_test_{uuid.uuid4().hex[:8]}"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.input = self.tmp / "input.jsonl"
        with open(self.input, "w", encoding="utf-8") as fh:
            for row in ROWS:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.prefix = self.tmp / "run"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _args(self, *extra):
        argv = [
            "--input", str(self.input),
            "--out-prefix", str(self.prefix),
            "--jev-backend", "mock",
            "--responder", "mock",
            "--mock-use-scene",
            "--pad-tokens", "6000",
            *extra,
        ]
        return cascade.build_parser().parse_args(argv)

    def test_end_to_end(self):
        summary = cascade.run(self._args())
        jsonl = Path(summary["outputs"]["jsonl"])
        md = Path(summary["outputs"]["markdown"])
        self.assertTrue(jsonl.is_file())
        self.assertTrue(md.is_file())
        records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["post_id"] for r in records], ["C1", "C2", "C3", "C4", "C5"])
        self.assertEqual(
            [r["classification"]["severity"] for r in records],
            ["clean", "risky", "borderline", "clean", "risky"],
        )
        self.assertEqual([bool(r["responder"]) for r in records], [False, True, True, False, True])
        t = summary["totals"]
        self.assertEqual(t["records"], 5)
        self.assertEqual(t["flagged"], 3)
        self.assertEqual(t["risky"], 2)
        self.assertEqual(t["borderline"], 1)
        self.assertEqual(t["clean"], 2)
        self.assertEqual(t["responder_calls"], 3)
        self.assertEqual(t["responder_failed"], 0)
        self.assertEqual(t["classifier_errors"], 0)
        self.assertIsNotNone(summary["label_agreement"]["severity_accuracy"])
        text = md.read_text(encoding="utf-8")
        for needle in ("# Skeb Jev Cascade Report", "## Summary", "## Tag distribution",
                       "## Flagged posts", "C2", "C5"):
            self.assertIn(needle, text)
        self.assertIn("Safety:", text)

    def test_paths_and_prefix_hash_present(self):
        summary = cascade.run(self._args())
        records = [json.loads(line) for line in Path(summary["outputs"]["jsonl"]).read_text(encoding="utf-8").splitlines()]
        for rec in records:
            cls = rec["classification"]
            self.assertGreaterEqual(cls["question_count"], 1)
            self.assertEqual(len(cls["path"]), cls["question_count"])
            self.assertTrue(cls["prefix_hash"])
            self.assertGreaterEqual(cls["min_decision_prob"], 0.0)
            self.assertLessEqual(cls["min_decision_prob"], 1.0)

    def test_no_respond(self):
        summary = cascade.run(self._args("--no-respond"))
        records = [json.loads(line) for line in Path(summary["outputs"]["jsonl"]).read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(r["responder"] is None for r in records))
        self.assertEqual(summary["totals"]["responder_calls"], 0)
        self.assertEqual(summary["totals"]["flagged"], 3)

    def test_limit(self):
        summary = cascade.run(self._args("--limit", "2"))
        self.assertEqual(summary["totals"]["records"], 2)

    def test_invalid_input_json_rejected(self):
        bad = self.tmp / "bad.jsonl"
        bad.write_text("{not json}\n", encoding="utf-8")
        args = cascade.build_parser().parse_args([
            "--input", str(bad), "--out-prefix", str(self.prefix), "--jev-backend", "mock",
            "--no-respond",
        ])
        with self.assertRaises(ValueError):
            cascade.run(args)

    def test_report_redacts_secret_like_text(self):
        fake_key = "sk-" + "Zx9" * 8
        row = {"id": "S1", "scene": "public_text",
               "text": f"送金先は {fake_key} です", "expected_risk": "violation"}
        with open(self.input, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = cascade.run(self._args())
        md = Path(summary["outputs"]["markdown"]).read_text(encoding="utf-8")
        self.assertNotIn(fake_key, md)
        self.assertIn("[REDACTED]", md)


if __name__ == "__main__":
    unittest.main()
