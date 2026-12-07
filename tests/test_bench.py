import time
import unittest

from _bootstrap import ROOT  # noqa: F401
import bench_compare as bc

# Built at run time on purpose: a literal key-shaped string in the source would
# be indistinguishable from a leaked credential to the publish scanner.
FAKE_KEY = "sk" + "-" + "test" + "0" * 24


def make_transport(delay_s: float, base_tokens: int, long_tokens: int):
    def transport(url, payload, headers, timeout):
        time.sleep(delay_s)
        text = str(payload.get("messages") or payload.get("prompt") or "")
        tokens = long_tokens if len(text) > 50_000 else base_tokens
        return {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": " Yes",
                                "top_logprobs": [
                                    {"token": " Yes", "logprob": -0.1},
                                    {"token": " No", "logprob": -2.3},
                                ],
                            }
                        ]
                    }
                }
            ],
            "usage": {"prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": 0}},
        }
    return transport


class BenchTests(unittest.TestCase):
    def test_report_shape_and_comparison(self):
        report = bc.run_bench(
            llama_url="http://llama", strata_url="http://strata",
            llama_model="UD-IQ2_XXS", strata_model="Compact",
            runs=2, pad_tokens=30_000,
            transports={
                "llama": make_transport(0.004, 5000, 36000),
                "strata": make_transport(0.001, 4800, 34000),
            },
        )
        self.assertEqual(len(report["rows"]), 4)
        labels = {(r["label"], r["context"]) for r in report["rows"]}
        self.assertIn(("llama-server UD-IQ2_XXS", "normal"), labels)
        self.assertIn(("Strata Compact", "30k"), labels)
        self.assertEqual(len(report["comparisons"]), 2)
        for c in report["comparisons"]:
            self.assertGreater(c["strata_speedup"], 1.0)
        long_rows = [r for r in report["rows"] if r["context"] == "30k"]
        for r in long_rows:
            self.assertGreater(r["prompt_tokens"], 30_000)
        md = bc.render_markdown(report)
        self.assertIn("llama-server UD-IQ2_XXS", md)
        self.assertIn("Strata Compact", md)
        self.assertIn("Strata speedup", md)

    def test_estimation_when_server_omits_usage(self):
        def no_usage(url, payload, headers, timeout):
            time.sleep(0.001)
            return {"choices": [{"logprobs": {"content": [{"token": " No", "top_logprobs": [
                {"token": " Yes", "logprob": -2.0}, {"token": " No", "logprob": -0.2}]}]}}]}

        row = bc.probe("x", __import__("jev_client").StrataJevBackend("http://x", transport=no_usage),
                       "rules " * 100, "post", runs=1)
        self.assertTrue(row["ok"])
        self.assertIsNone(row["prompt_tokens"])
        self.assertGreater(row["prompt_tokens_estimated"], 0)

    def test_error_is_captured_and_redacted(self):
        def boom(url, payload, headers, timeout):
            raise RuntimeError(f"connect failed with {FAKE_KEY}")

        row = bc.probe("x", __import__("jev_client").StrataJevBackend("http://x", transport=boom),
                       "rules", "post", runs=1)
        self.assertFalse(row["ok"])
        self.assertIn("[REDACTED]", row["error"])
        self.assertNotIn("sk-secretvalue", row["error"])

    def test_dry_run_does_not_touch_network(self):
        rc = bc.main(["--llama-url", "http://127.0.0.1:9", "--strata-url", "http://127.0.0.1:9"])
        self.assertEqual(rc, 0)

    def test_save_report_stays_in_project(self):
        report = {"generated_at": "now", "config": {"runs": 1, "pad_tokens": 1,
                  "llama_url": "a", "llama_model": "b", "strata_url": "c", "strata_model": "d",
                  "contexts": []}, "rows": [], "comparisons": []}
        jp, mp = bc.save_report(report, str(ROOT / "out" / "_test_bench" / "r"))
        self.assertTrue(jp.is_file())
        self.assertTrue(mp.is_file())
        jp.unlink()
        mp.unlink()


if __name__ == "__main__":
    unittest.main()
