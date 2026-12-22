#!/usr/bin/env python3
"""End-to-end tests for default pure-engine vs opt-in Myelin archive selection in install.sh."""
import functools
from http.server import ThreadingHTTPServer
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


def _load_helpers():
    path = Path(__file__).with_name("install_test_helpers.py")
    spec = importlib.util.spec_from_file_location("tensorfold_install_test_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_helpers = _load_helpers()
REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "packaging" / "install.sh"
PLATFORM = "linux-x86_64"
VERSION = "1.4.4"
STANDARD_NAME = f"tensorfold-{VERSION}-{PLATFORM}.tar.gz"
MYELIN_NAME = f"tensorfold-{VERSION}-{PLATFORM}-myelin.tar.gz"


class InstallMyelinTests(unittest.TestCase):
    """Exercise archive selection, signature checks, flag reset, and fail-closed checksums."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tf-myelin-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.web_root = self.root / "www"
        self.web_root.mkdir()
        self.priv_key, self.pub_key = self.root / "priv.pem", self.root / "pub.pem"
        ossl = _helpers._find_openssl3()
        if not ossl:
            self.skipTest("OpenSSL 3+ required for Ed25519 signing")
        subprocess.run([ossl, "genpkey", "-algorithm", "ED25519", "-out", str(self.priv_key)], check=True, capture_output=True)
        subprocess.run([ossl, "pkey", "-in", str(self.priv_key), "-pubout", "-out", str(self.pub_key)], check=True, capture_output=True)
        self.requests: list[str] = []
        handler_cls = type("ScopedHandler", (_helpers.RedirectAwareHandler,), {"request_paths": self.requests, "redirect_map": {}})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler_cls, directory=str(self.web_root)))
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self._stop_server)
        self.env = _helpers.make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda")

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()

    def run_installer(self, args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["sh", str(INSTALL_SH), "--public-key", str(self.pub_key), *args],
            env=self.env, capture_output=True, text=True, timeout=30,
        )

    def build_signed(self, version: str = VERSION, **kwargs) -> Path:
        return _helpers.build_archive(self.web_root, version, PLATFORM, "libtfgrammar.so", sign_key=self.priv_key, **kwargs)

    def test_default_dry_run_and_local_install_select_pure_engine_archive(self):
        self.build_signed()
        self.build_signed(with_myelin=True)
        prefix = self.root / "default-edition"
        dry = self.run_installer(["--dry-run", "--version", VERSION, "--prefix", str(prefix), "--base-url", self.base_url])
        self.assertEqual(dry.returncode, 0, dry.stderr + dry.stdout)
        self.assertIn("Edition: standard (zero Myelin)", dry.stdout)
        self.assertIn(f"{self.base_url}/v{VERSION}/{STANDARD_NAME}", dry.stdout)
        self.assertNotIn(MYELIN_NAME, dry.stdout)
        self.assertEqual(self.requests, [])
        self.assertFalse(prefix.exists())

        res = self.run_installer(
            ["--version", VERSION, "--prefix", str(prefix), "--base-url", self.base_url, "--yes", "--no-modify-path"]
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("Edition: standard (zero Myelin)", res.stdout)
        self.assertIn("Ed25519 signature verified", res.stdout)
        self.assertIn("SHA-256 verified", res.stdout)
        self.assertTrue((prefix / "tensorfold").is_file())
        for suffix in ("", ".sha256", ".sha256.sig"):
            self.assertIn(f"/v{VERSION}/{STANDARD_NAME}{suffix}", self.requests)
        self.assertFalse(any("-myelin" in path for path in self.requests))

    def test_with_myelin_selects_signed_myelin_archive_and_verifies_checksum(self):
        self.build_signed()
        self.build_signed(with_myelin=True)
        prefix = self.root / "myelin-edition"
        dry = self.run_installer(
            ["--dry-run", "--with-myelin", "--version", VERSION, "--prefix", str(prefix), "--base-url", self.base_url]
        )
        self.assertEqual(dry.returncode, 0, dry.stderr + dry.stdout)
        self.assertIn("Edition: myelin (opt-in)", dry.stdout)
        self.assertIn(f"{self.base_url}/v{VERSION}/{MYELIN_NAME}", dry.stdout)
        self.assertEqual(self.requests, [])

        res = self.run_installer(
            ["--with-myelin", "--version", VERSION, "--prefix", str(prefix), "--base-url", self.base_url,
             "--yes", "--no-modify-path"]
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("Edition: myelin (opt-in)", res.stdout)
        self.assertIn("Ed25519 signature verified", res.stdout)
        self.assertIn("SHA-256 verified", res.stdout)
        self.assertTrue((prefix / "tensorfold").is_file())
        for suffix in ("", ".sha256", ".sha256.sig"):
            self.assertIn(f"/v{VERSION}/{MYELIN_NAME}{suffix}", self.requests)
        self.assertNotIn(f"/v{VERSION}/{STANDARD_NAME}", self.requests)

    def test_with_myelin_then_no_myelin_resets_to_pure_engine_archive(self):
        self.build_signed()
        self.build_signed(with_myelin=True)
        prefix = self.root / "reset-edition"
        res = self.run_installer(
            ["--with-myelin", "--no-myelin", "--version", VERSION, "--prefix", str(prefix),
             "--base-url", self.base_url, "--yes", "--no-modify-path"]
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("Edition: standard (zero Myelin)", res.stdout)
        self.assertTrue((prefix / "tensorfold").is_file())
        self.assertIn(f"/v{VERSION}/{STANDARD_NAME}", self.requests)
        self.assertFalse(any("-myelin" in path for path in self.requests))

    def test_missing_myelin_checksum_entry_fails_closed_without_fallback(self):
        self.build_signed()
        self.build_signed(with_myelin=True, checksum_name=STANDARD_NAME)
        prefix_a = self.root / "missing-entry"
        res_a = self.run_installer(
            ["--with-myelin", "--version", VERSION, "--prefix", str(prefix_a),
             "--base-url", self.base_url, "--yes", "--no-modify-path"]
        )
        self.assertNotEqual(res_a.returncode, 0)
        self.assertIn("Checksum filename mismatch", res_a.stderr)
        self.assertIn(MYELIN_NAME, res_a.stderr)
        self.assertFalse(prefix_a.exists())
        self.assertNotIn(f"/v{VERSION}/{STANDARD_NAME}", self.requests)

        self.requests.clear()
        next_version = "1.4.5"
        self.build_signed(version=next_version)
        myelin_archive = self.build_signed(version=next_version, with_myelin=True)
        myelin_archive.with_name(myelin_archive.name + ".sha256").unlink()
        myelin_archive.with_name(myelin_archive.name + ".sha256.sig").unlink()
        prefix_b = self.root / "missing-checksum-file"
        res_b = self.run_installer(
            ["--with-myelin", "--version", next_version, "--prefix", str(prefix_b),
             "--base-url", self.base_url, "--yes", "--no-modify-path"]
        )
        self.assertNotEqual(res_b.returncode, 0)
        self.assertIn("Download failed (HTTP 404)", res_b.stderr)
        self.assertIn(f"tensorfold-{next_version}-{PLATFORM}-myelin.tar.gz.sha256", res_b.stderr)
        self.assertFalse(prefix_b.exists())
        self.assertNotIn(f"/v{next_version}/tensorfold-{next_version}-{PLATFORM}.tar.gz", self.requests)


if __name__ == "__main__":
    unittest.main()
