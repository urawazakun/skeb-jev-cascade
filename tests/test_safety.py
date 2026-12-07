import re
import unittest
from pathlib import Path

from _bootstrap import ROOT
from safety import (
    UnsafeLaunchError,
    UnsafePathError,
    assert_gpu_env,
    assert_gpu_pin,
    assert_safe_command,
    find_forbidden_python_imports,
    guard_output_path,
    guard_path,
    redact,
    train_exe_running,
)

PY_FILES = sorted(p for p in ROOT.glob("*.py") if p.name != "probe_env.py")


class RedactionTests(unittest.TestCase):
    def test_common_secret_shapes(self):
        samples = [
            "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4",
            "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6",
            "xoxb-" + "1234567890-abcdefghij",
            "Bot " + "MTIzNDU2Nzg5MDEyMzQ1" + "Njc4.abcdef.ABCDEFGHIJKLMNO" + "PQRSTUVWXYZ012",
            "Authorization: " + "Bear" + "er a1b2c3d4e5f6g7h8i9j0k1l2m3n4",
            "api_key=" + "supersecretvalue123",
            "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6",
        ]
        for s in samples:
            self.assertIn("[REDACTED]", redact(s), s)
        self.assertEqual(redact("普通の文章です"), "普通の文章です")
        self.assertEqual(redact(None), "")


class PathGuardTests(unittest.TestCase):
    def test_downloads_forbidden(self):
        for p in ("/downloads/x.jsonl", "/mnt/downloads/y", "downloads/z"):
            with self.assertRaises(UnsafePathError):
                guard_path(p)

    def test_normal_path_allowed(self):
        self.assertTrue(str(guard_path(ROOT / "rules" / "skeb_tree.json")).endswith("skeb_tree.json"))

    def test_output_confined_to_project(self):
        ok = guard_output_path(ROOT / "out" / "x.json", ROOT)
        self.assertTrue(str(ok).startswith(str(ROOT)))
        with self.assertRaises(UnsafePathError):
            guard_output_path(ROOT.parent / "escape.json", ROOT)


class LaunchGuardTests(unittest.TestCase):
    def test_blocks_gpu_servers_while_trainer_runs(self):
        for exe in (
            r"/opt/tool/strata.exe",
            r"/opt/tool/llama-server.exe",
        ):
            with self.assertRaises(UnsafeLaunchError):
                assert_safe_command([exe, "serve"], train_running=True)

    def test_allows_gpu_servers_when_trainer_is_stopped(self):
        for exe in (
            r"/opt/tool/strata.exe",
            r"/opt/tool/llama-server.exe",
        ):
            assert_safe_command([exe, "--version"], train_running=False)

    def test_train_probe_reads_the_live_table(self):
        self.assertTrue(train_exe_running(lambda: "train.exe  37408 Console 1  1,234 K"))
        self.assertFalse(train_exe_running(lambda: "python.exe 123 Console 1 1 K"))
        self.assertFalse(train_exe_running(lambda: ""))

    def test_gpu_pin_must_be_exactly_one_card(self):
        self.assertEqual(assert_gpu_pin("1"), "1")
        self.assertEqual(assert_gpu_pin(" 0 "), "0")
        for bad in ("0,1", "1,0", "", None, "2", "all"):
            with self.assertRaises(UnsafeLaunchError):
                assert_gpu_pin(bad)

    def test_gpu_env_matches_intended_card(self):
        assert_gpu_env({"CUDA_VISIBLE_DEVICES": "1"}, "1")
        with self.assertRaises(UnsafeLaunchError):
            assert_gpu_env({"CUDA_VISIBLE_DEVICES": "0"}, "1")
        with self.assertRaises(UnsafeLaunchError):
            assert_gpu_env({}, "1")

    def test_allows_hermes(self):
        assert_safe_command([r"/opt/tool/python.exe",
                             r"/opt/tool/hermes", "chat", "-q", "hi"])



class SourceInvariantTests(unittest.TestCase):
    def test_no_gpu_imports(self):
        for path in PY_FILES:
            hits = find_forbidden_python_imports(path.read_text(encoding="utf-8"))
            self.assertEqual(hits, [], f"{path.name} imports {hits}")

    def test_no_forbidden_subprocess_targets(self):
        for path in PY_FILES:
            text = path.read_text(encoding="utf-8")
            for m in re.finditer(r"subprocess\.\w+\(", text):
                window = text[m.start(): m.start() + 400].lower()
                self.assertNotIn("strata", window, path.name)
                self.assertNotIn("llama-server", window, path.name)

    def test_no_downloads_file_access(self):
        for path in PY_FILES:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                low = line.lower()
                if "downloads" in low:
                    self.assertNotRegex(
                        low, r"(open|read_text|read_bytes|glob)\(",
                        f"{path.name}:{lineno} accesses Downloads",
                    )

    def test_no_secret_literals_in_source(self):
        pats = (r"sk-[A-Za-z0-9_\-]{20,}", r"gh[pousr]_[A-Za-z0-9]{20,}",
                r"xox[baprs]-[A-Za-z0-9\-]{10,}")
        for path in PY_FILES:
            text = path.read_text(encoding="utf-8")
            for pat in pats:
                for m in re.finditer(pat, text):
                    self.fail(f"{path.name} contains a credential-like literal: {m.group(0)[:12]}...")

    def test_launch_scripts_are_live_and_pinned(self):
        scripts = sorted(ROOT.glob("launch/*.ps1"))
        self.assertGreaterEqual(len(scripts), 2)
        for path in scripts:
            text = path.read_text(encoding="utf-8")
            low = text.lower()
            self.assertIn("train.exe", low, path.name)
            self.assertIn("cuda_visible_devices", low, path.name)
            self.assertIn("exit 1", low, path.name)
            # each script pins exactly one card and never both
            self.assertNotRegex(low, r"cuda_visible_devices\s*=\s*[\"']?\d\s*,\s*\d", path.name)
            self.assertIn("must be exactly '0' or '1'", low, path.name)

    def test_no_python_code_executes_launch_scripts(self):
        for path in PY_FILES:
            text = path.read_text(encoding="utf-8")
            for m in re.finditer(r"subprocess\.\w+\(", text):
                window = text[m.start(): m.start() + 400].lower()
                self.assertNotIn(".ps1", window, path.name)


if __name__ == "__main__":
    unittest.main()
