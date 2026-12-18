import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comfyui_runtime"))
from tf_installer import build, pins


class ComfyuiBuildGuardTests(unittest.TestCase):
    def test_executable_raises_install_error_on_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no-such-bin"
            with self.assertRaises(pins.InstallError):
                build.executable(str(missing), "zig")

    def test_run_command_validates_arguments_timeout_and_expected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "cmd.log"
            with self.assertRaises(pins.InstallError):
                build.run_command([], root, log)
            for bad_timeout in (True, 0, -1, float("nan"), float("inf"), 10**400, "5"):
                with self.subTest(timeout=bad_timeout), self.assertRaises(pins.InstallError):
                    build.run_command([sys.executable, "-c", "pass"], root, log, timeout=bad_timeout)
            for bad_expected in (True, 1.5, "0"):
                with self.subTest(expected=bad_expected), self.assertRaises(pins.InstallError):
                    build.run_command([sys.executable, "-c", "pass"], root, log, expected=bad_expected)
            with self.assertRaises(pins.InstallError):
                build.run_command([str(root / "missing-exe")], root, log, timeout=5)

    def test_run_command_enforces_log_limit_even_when_command_exits_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "fast.log"
            with (
                patch.object(build, "MAX_LOG_BYTES", 32, create=True),
                self.assertRaisesRegex(pins.InstallError, "log-size"),
            ):
                build.run_command([sys.executable, "-c", "print('x' * 256)"], root, log, timeout=5)

    def test_prepare_source_wraps_missing_paths_and_bad_zig_version_in_install_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(pins.InstallError):
                build.prepare_source(root, checkout=root / "missing-checkout")
            with self.assertRaises(pins.InstallError):
                build.prepare_source(root, archive=root / "missing-archive.tar.gz")
            not_a_dir = root / "file.txt"
            not_a_dir.write_text("hi\n", encoding="utf-8")
            with self.assertRaises(pins.InstallError):
                build.prepare_source(root, checkout=not_a_dir)

            unpacked = root / "source-unpacked" / pins.SOURCE_ROOT
            unpacked.mkdir(parents=True)
            archive = root / "archive.tar.gz"
            archive.write_bytes(b"fake")
            with patch.object(build, "verify_hash"), patch.object(build, "extract_archive", return_value=(unpacked, [])):
                with self.assertRaises(pins.InstallError):
                    build.prepare_source(root, archive=archive)
                (unpacked / ".zig-version").write_bytes(b"\xff\xfe")
                with self.assertRaises(pins.InstallError):
                    build.prepare_source(root, archive=archive)


if __name__ == "__main__":
    unittest.main()
