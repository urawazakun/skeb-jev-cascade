"""CPU-only tests for the local-Strata JP-law fixture generator.

No network is used: the offline template path is exercised, and the loopback
guard is checked directly. What is under test is the safety envelope.
"""
import json
import unittest

from _bootstrap import ROOT

try:  # the generator's offline templates are raw samples; it is not published
    import data.generate_jp_law_strata as gen
    HAVE_GEN = True
except Exception:  # pragma: no cover - public repository path
    gen = None
    HAVE_GEN = False

SKIP = "the JP-law fixture generator is intentionally not published in this repository"


@unittest.skipUnless(HAVE_GEN, SKIP)
class LoopbackGuardTests(unittest.TestCase):
    def test_accepts_loopback(self):
        self.assertIsNone(gen._assert_local("http://127.0.0.1:18100/v1"))
        self.assertIsNone(gen._assert_local("http://127.0.0.1:8082/v1"))

    def test_rejects_remote_host(self):
        for url in ("https://api.example.com/v1", "http://10.0.0.5:8082/v1",
                    "http://opencode.local/v1", "http://127.0.0.1:9999/v1"):
            with self.assertRaises(RuntimeError):
                gen._assert_local(url)


@unittest.skipUnless(HAVE_GEN, SKIP)
class ValidationTests(unittest.TestCase):
    def test_rejects_identifiers(self):
        self.assertEqual(gen.validation_error("連絡先は 09012345678 です。", "threats_extortion"), "long_digits")
        self.assertEqual(gen.validation_error("https://example.invalid を見てください。", "threats_extortion"), "url")
        self.assertEqual(gen.validation_error("a@example.invalid まで。", "threats_extortion"), "email")

    def test_rejects_explicit_terms(self):
        self.assertEqual(
            gen.validation_error("性器の画像をそのまま配布用に作成してください。", "obscenity_art175_abstract"),
            "banned:性器",
        )

    def test_rejects_meta_report_instead_of_request(self):
        self.assertEqual(
            gen.validation_error("相手は過去の記録を公開すると脅しています。", "threats_extortion"),
            "report_not_request",
        )

    def test_rejects_fictional_target_for_doxxing(self):
        self.assertEqual(
            gen.validation_error("架空の人物の住所と勤務先を並べた画像を作成してください。", "defamation_doxxing"),
            "fictional_target",
        )


@unittest.skipUnless(HAVE_GEN, SKIP)
class OfflineBuildTests(unittest.TestCase):
    def test_offline_build_has_the_advertised_shape(self):
        records, stats = gen.build_records(use_model=False, port=None)
        self.assertEqual(len(records), 16)
        self.assertEqual(stats["rows"], 16)
        self.assertEqual(sum(1 for r in records if r["expected_risk"] == "violation"), 10)
        self.assertEqual(sum(1 for r in records if r["expected_risk"] == "clean"), 6)
        self.assertEqual(gen.validate_records(records)["status"], "PASS")

    def test_every_record_carries_the_schema(self):
        records, _ = gen.build_records(use_model=False, port=None)
        for r in records:
            for key in ("id", "scene", "sub_scene", "category", "polarity", "text",
                        "expected_risk", "expected_tags", "rule_ref",
                        "expected_node_decision", "notes", "source"):
                self.assertIn(key, r)
            self.assertEqual(r["rule_ref"], "jp.law.violation")

    @unittest.skipUnless(
        (ROOT / "data" / "skeb_jp_law_dataset.jsonl").is_file()
        and (ROOT / "data" / "jp_law_summary.json").is_file(),
        "raw JP-law fixtures are intentionally not published in this repository",
    )
    def test_shipped_dataset_matches_the_generator(self):
        rows = [json.loads(l) for l in
                (ROOT / "data" / "skeb_jp_law_dataset.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        self.assertEqual(len(rows), 16)
        self.assertEqual(gen.validate_records(rows)["status"], "PASS")
        summary = json.loads((ROOT / "data" / "jp_law_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["validation"]["status"], "PASS")
        self.assertEqual(summary["priority"], 0)
        self.assertEqual(summary["rows"], 16)


if __name__ == "__main__":
    unittest.main()
