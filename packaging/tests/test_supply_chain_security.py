#!/usr/bin/env python3
"""Supply-chain and installer security regressions for installers, xgrammar pinning, web CI, and Dockerfile."""
import base64
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest


def _load_install_tests():
    """Load sibling test_install_scripts.py without colliding with PyPI's `packaging` package."""
    path = Path(__file__).with_name("test_install_scripts.py")
    spec = importlib.util.spec_from_file_location("tensorfold_test_install_scripts", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


base = _load_install_tests()

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "packaging" / "install.sh"
INSTALL_PS1 = REPO_ROOT / "packaging" / "install.ps1"
TRUST_JSON = REPO_ROOT / "packaging" / "runtime-trust.json"
DOCKERFILE = REPO_ROOT / "Dockerfile"
GRAMMAR_LIB = REPO_ROOT / "zig" / "src" / "platform" / "grammar_library.zig"
GRAMMAR_BUILD = REPO_ROOT / "zig" / "build" / "grammar.zig"
GRAMMAR_WF = REPO_ROOT / ".github" / "workflows" / "grammar-xgrammar.yml"
WEB_WF = REPO_ROOT / ".github" / "workflows" / "web.yml"
WEB_LOCK = REPO_ROOT / "web" / "uv.lock"
WEB_README = REPO_ROOT / "web" / "README.md"


def find_openssl3() -> str | None:
    """Locate an OpenSSL 3+ binary (skipping macOS LibreSSL which lacks Ed25519 pkeyutl)."""
    candidates = [
        shutil.which("openssl"),
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/opt/homebrew/bin/openssl",
        "/usr/local/opt/openssl@3/bin/openssl",
        "/usr/bin/openssl",
    ]
    for cand in candidates:
        if not cand or not Path(cand).is_file():
            continue
        out = subprocess.run([cand, "version"], capture_output=True, text=True).stdout
        if re.match(r"^OpenSSL (1\.1\.1|[3-9]\.|[1-9][0-9]\.)", out):
            return cand
    return None


def generate_ed25519_keypair(tmp: Path) -> tuple[Path, Path]:
    """Generate an ephemeral Ed25519 keypair in PEM format using OpenSSL 3+."""
    ossl = find_openssl3()
    if not ossl:
        raise unittest.SkipTest("OpenSSL 3+ required to generate Ed25519 test keypair")
    priv = tmp / "test-priv.pem"
    pub = tmp / "test-pub.pem"
    subprocess.run([ossl, "genpkey", "-algorithm", "ED25519", "-out", str(priv)], check=True, capture_output=True)
    subprocess.run([ossl, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], check=True, capture_output=True)
    return priv, pub


def sign_checksum_file(sum_file: Path, priv_pem: Path) -> Path:
    """Sign `tensorfold-native-checksum-v1\\n` + checksum bytes into `<sum_file>.sig`."""
    ossl = find_openssl3()
    if not ossl:
        raise unittest.SkipTest("OpenSSL 3+ required to sign Ed25519 test checksum")
    sig_file = sum_file.with_name(sum_file.name + ".sig")
    payload = sum_file.with_name(sum_file.name + ".payload")
    payload.write_bytes(b"tensorfold-native-checksum-v1\n" + sum_file.read_bytes())
    try:
        subprocess.run(
            [ossl, "pkeyutl", "-sign", "-inkey", str(priv_pem), "-rawin", "-in", str(payload), "-out", str(sig_file)],
            check=True,
            capture_output=True,
        )
    finally:
        payload.unlink(missing_ok=True)
    return sig_file


class InstallerSignatureFailClosedTests(unittest.TestCase):
    """End-to-end tests proving install.sh fails closed on missing, tampered, or untrusted signatures."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tf-sig-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.web_root = self.root / "www"
        self.web_root.mkdir()
        self.priv, self.pub = generate_ed25519_keypair(self.root)
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(self.web_root))
        handler_cls = type("QuietHandler", (SimpleHTTPRequestHandler,), {"log_message": lambda *_: None})
        bound = functools.partial(handler_cls, directory=str(self.web_root))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), bound)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        _ = handler

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()

    def _env(self, *, omit_openssl: bool = False, py_sentinel: Path | None = None, legacy_openssl: bool = False) -> dict[str, str]:
        tag = "legacy" if legacy_openssl else ("py" if omit_openssl else "ossl")
        env_root = self.root / f"env-{tag}"
        env_root.mkdir(exist_ok=True)
        omit = ("openssl",) if (omit_openssl or legacy_openssl) else ()
        env = base.make_mock_env(env_root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda", omit_tools=omit)
        extra_dir = env_root / "sig-tools"
        extra_dir.mkdir(exist_ok=True)
        py = shutil.which("python3") or sys.executable
        if py_sentinel is not None:
            shim = extra_dir / "python3"
            shim.write_text(f"#!/bin/sh\nprintf ok > '{py_sentinel}'\nexec '{py}' \"$@\"\n", encoding="utf-8")
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env["PATH"] = f"{extra_dir}:{env['PATH']}"
        elif py and not shutil.which("python3", path=env["PATH"]):
            link = extra_dir / "python3"
            if not link.exists():
                link.symlink_to(py)
            env["PATH"] = f"{env['PATH']}:{extra_dir}"
        if legacy_openssl:
            fake_ossl = extra_dir / "openssl"
            fake_ossl.write_text("#!/bin/sh\nif [ \"${1:-}\" = version ]; then echo 'OpenSSL 1.0.2u  20 Dec 2019'; exit 0; fi\nexit 99\n", encoding="utf-8")
            fake_ossl.chmod(fake_ossl.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env["PATH"] = f"{extra_dir}:{env['PATH']}"
        elif omit_openssl:
            self.assertIsNone(shutil.which("openssl", path=env["PATH"]), "openssl must be absent from PATH when omit_openssl=True")
        elif not shutil.which("openssl", path=env["PATH"]):
            ossl = find_openssl3()
            if ossl:
                link = extra_dir / "openssl"
                if not link.exists():
                    link.symlink_to(ossl)
                env["PATH"] = f"{env['PATH']}:{extra_dir}"
        return env

    def _run(self, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", str(INSTALL_SH), *args], env=env, capture_output=True, text=True, timeout=30)

    def test_missing_signature_fails_closed(self):
        archive = base.build_archive(self.web_root, "1.4.8", "linux-x86_64", "libtfgrammar.so")
        sig = archive.with_name(archive.name + ".sha256.sig")
        sig.unlink(missing_ok=True)
        prefix = self.root / "no-sig"
        res = self._run(
            ["--version", "1.4.8", "--prefix", str(prefix), "--base-url", self.base_url],
            self._env(),
        )
        self.assertNotEqual(res.returncode, 0, res.stdout)
        self.assertIn(".sha256.sig", res.stderr)
        self.assertFalse(prefix.exists())

    def test_tampered_signature_and_tampered_checksum_fail_closed(self):
        archive = base.build_archive(self.web_root, "1.4.8", "linux-x86_64", "libtfgrammar.so")
        sum_file = archive.with_name(archive.name + ".sha256")
        sig_file = sign_checksum_file(sum_file, self.priv)

        # 1. Valid signature succeeds (both with OpenSSL 3+ and pure-Python3 fallback).
        has_fixed_ossl = any(
            Path(p).is_file()
            for p in ("/opt/homebrew/opt/openssl@3/bin/openssl", "/opt/homebrew/bin/openssl",
                      "/usr/local/opt/openssl@3/bin/openssl", "/usr/local/bin/openssl")
        )
        for omit_ossl, tag in ((False, "ossl"), (True, "py")):
            prefix_ok = self.root / f"ok-{tag}"
            sentinel = (self.root / "py-used.txt") if omit_ossl else None
            res_ok = self._run(
                ["--version", "1.4.8", "--prefix", str(prefix_ok), "--base-url", self.base_url, "--public-key", str(self.pub)],
                self._env(omit_openssl=omit_ossl, py_sentinel=sentinel),
            )
            self.assertEqual(res_ok.returncode, 0, f"{tag}: {res_ok.stderr}\n{res_ok.stdout}")
            self.assertTrue((prefix_ok / "tensorfold").is_file())
            if omit_ossl and not has_fixed_ossl:
                self.assertTrue(sentinel.is_file(), "install.sh must execute verify_signature_python when openssl is absent")

        # 1b. Legacy OpenSSL 1.0.2x on PATH must be skipped in favor of pure-Python3 fallback (or valid newer OpenSSL).
        prefix_leg = self.root / "ok-legacy"
        leg_sentinel = self.root / "py-legacy-used.txt"
        res_leg = self._run(
            ["--version", "1.4.8", "--prefix", str(prefix_leg), "--base-url", self.base_url, "--public-key", str(self.pub)],
            self._env(legacy_openssl=True, py_sentinel=leg_sentinel),
        )
        self.assertEqual(res_leg.returncode, 0, f"legacy: {res_leg.stderr}\n{res_leg.stdout}")
        if not has_fixed_ossl:
            self.assertTrue(leg_sentinel.is_file(), "legacy OpenSSL 1.0.2x must fall back to verify_signature_python")

        # 1c. Directly exercise install.sh's pure-Python3 verifier (even on macOS where Homebrew OpenSSL is installed).
        signed_payload = self.root / "direct-signed.txt"
        signed_payload.write_bytes(b"tensorfold-native-checksum-v1\n" + sum_file.read_bytes())
        sh_src = INSTALL_SH.read_text(encoding="utf-8")
        py_fn_m = re.search(r"(verify_signature_python\(\) \{.*?\n\})", sh_src, re.S)
        self.assertIsNotNone(py_fn_m, "verify_signature_python not found in install.sh")
        direct_ok = subprocess.run(
            ["sh", "-c", f"set -eu\n{py_fn_m.group(1)}\nverify_signature_python \"$1\" \"$2\" \"$3\"",
             "_", str(self.pub), str(signed_payload), str(sig_file)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(direct_ok.returncode, 0, direct_ok.stderr)
        bad_direct_sig = self.root / "direct-bad.sig"
        flipped = bytearray(sig_file.read_bytes())
        flipped[0] ^= 0x80
        bad_direct_sig.write_bytes(bytes(flipped))
        direct_bad = subprocess.run(
            ["sh", "-c", f"set -eu\n{py_fn_m.group(1)}\nverify_signature_python \"$1\" \"$2\" \"$3\"",
             "_", str(self.pub), str(signed_payload), str(bad_direct_sig)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(direct_bad.returncode, 0, "pure-Python3 verifier must reject tampered signature")

        # 2. Signed with an untrusted test key must fail against the default embedded release key.
        prefix_wrong_key = self.root / "wrong-key"
        res_wrong = self._run(
            ["--version", "1.4.8", "--prefix", str(prefix_wrong_key), "--base-url", self.base_url],
            self._env(),
        )
        self.assertNotEqual(res_wrong.returncode, 0, res_wrong.stdout)
        self.assertFalse(prefix_wrong_key.exists())

        # 3. Flip 1 byte in signature -> must fail closed (both OpenSSL and Python fallback).
        raw_sig = bytearray(sig_file.read_bytes())
        raw_sig[0] ^= 0x01
        sig_file.write_bytes(bytes(raw_sig))
        for omit_ossl, tag in ((False, "ossl"), (True, "py")):
            prefix_bad_sig = self.root / f"bad-sig-{tag}"
            res_bad = self._run(
                ["--version", "1.4.8", "--prefix", str(prefix_bad_sig), "--base-url", self.base_url, "--public-key", str(self.pub)],
                self._env(omit_openssl=omit_ossl),
            )
            self.assertNotEqual(res_bad.returncode, 0, f"{tag}: {res_bad.stdout}")
            self.assertFalse(prefix_bad_sig.exists())

        # 4. Re-sign, then tamper with checksum file -> signature verification fails closed before sha256 check.
        sign_checksum_file(sum_file, self.priv)
        orig_sum = sum_file.read_text(encoding="utf-8")
        tampered = ("0" if orig_sum[0] != "0" else "1") + orig_sum[1:]
        sum_file.write_text(tampered, encoding="utf-8")
        prefix_bad_sum = self.root / "bad-sum"
        res_sum = self._run(
            ["--version", "1.4.8", "--prefix", str(prefix_bad_sum), "--base-url", self.base_url, "--public-key", str(self.pub)],
            self._env(),
        )
        self.assertNotEqual(res_sum.returncode, 0, res_sum.stdout)
        self.assertIn("signature", res_sum.stderr.lower())
        self.assertFalse(prefix_bad_sum.exists())

    def _signed_release(self, version: str) -> Path:
        archive = base.build_archive(self.web_root, version, "linux-x86_64", "libtfgrammar.so")
        return sign_checksum_file(archive.with_name(archive.name + ".sha256"), self.priv)

    def _with_fake_openssl(self, env: dict[str, str], tag: str, body: str) -> dict[str, str]:
        fake_dir = self.root / f"fake-openssl-{tag}"
        fake_dir.mkdir(exist_ok=True)
        exe = fake_dir / "openssl"
        exe.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        exe.chmod(0o755)
        env["PATH"] = f"{fake_dir}:{env['PATH']}"
        return env

    def test_openssl_is_probed_for_ed25519_rawin_instead_of_trusted_by_version(self):
        sig_file = self._signed_release("1.4.8")
        claims = "if [ \"${1:-}\" = version ]; then echo 'OpenSSL 3.0.0  7 Sep 2021'; exit 0; fi\n"
        no_rawin = claims + "echo 'pkeyutl: Unknown option: -rawin' >&2\nexit 1\n"
        accepts_all = claims + "exit 0\n"
        args = ["--version", "1.4.8", "--base-url", self.base_url, "--public-key", str(self.pub)]
        prefix = self.root / "probe-no-rawin"
        env = self._with_fake_openssl(self._env(omit_openssl=True), "no-rawin", no_rawin)
        res = self._run([*args, "--prefix", str(prefix)], env)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        raw = bytearray(sig_file.read_bytes())
        raw[0] ^= 0x01
        sig_file.write_bytes(bytes(raw))
        prefix = self.root / "probe-accepts-all"
        env = self._with_fake_openssl(self._env(omit_openssl=True), "accepts-all", accepts_all)
        res = self._run([*args, "--prefix", str(prefix)], env)
        self.assertNotEqual(res.returncode, 0, "an openssl that verifies anything must not be trusted")
        self.assertFalse(prefix.exists())

    def test_python_verifier_ignores_modules_planted_in_the_working_directory(self):
        sum_file = self._signed_release("1.4.8").with_suffix("")
        sig_file = sum_file.with_name(sum_file.name + ".sig")
        payload = self.root / "plant-signed.txt"
        payload.write_bytes(b"tensorfold-native-checksum-v1\n" + sum_file.read_bytes())
        fn = re.search(r"(verify_signature_python\(\) \{.*?\n\})", INSTALL_SH.read_text(encoding="utf-8"), re.S).group(1)
        work = self.root / "planted-cwd"
        work.mkdir()
        sentinel = work / "imported.txt"
        for mod in ("base64", "hashlib"):
            (work / f"{mod}.py").write_text(f"open({str(sentinel)!r}, 'w').write('x')\nraise SystemExit(0)\n", encoding="utf-8")
        bad_sig = self.root / "plant-bad.sig"
        bad_sig.write_bytes(bytes([sig_file.read_bytes()[0] ^ 0x80]) + sig_file.read_bytes()[1:])
        for sig, want_ok in ((sig_file, True), (bad_sig, False)):
            res = subprocess.run(["sh", "-c", f"set -eu\n{fn}\nverify_signature_python \"$1\" \"$2\" \"$3\"",
                                  "_", str(self.pub), str(payload), str(sig)], cwd=work, capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode == 0, want_ok, res.stderr)
        self.assertFalse(sentinel.exists(), "python3 imported a module from the working directory")

    def test_embedded_probe_vector_verifies_and_rejects_another_message(self):
        sh_src = INSTALL_SH.read_text(encoding="utf-8")
        ps_src = INSTALL_PS1.read_text(encoding="utf-8")
        pub = re.search(r'TF_PROBE_PUB="([^"]+)"', sh_src).group(1)
        sig = re.search(r'TF_PROBE_SIG="([^"]+)"', sh_src).group(1)
        self.assertIn(f'$ProbePublicKeyB64 = "{pub}"', ps_src)
        self.assertIn(f'$ProbeSignatureB64 = "{sig}"', ps_src)
        pem, sig_path = self.root / "probe.pem", self.root / "probe.sig"
        pem.write_text(f"-----BEGIN PUBLIC KEY-----\n{pub}\n-----END PUBLIC KEY-----\n", encoding="utf-8")
        sig_path.write_bytes(base64.b64decode(sig))
        fn = re.search(r"(verify_signature_python\(\) \{.*?\n\})", sh_src, re.S).group(1)
        for message, want in ((b"r", 0), (b"s", 1)):
            msg = self.root / "probe.msg"
            msg.write_bytes(message)
            res = subprocess.run(["sh", "-c", f"set -eu\n{fn}\nverify_signature_python \"$1\" \"$2\" \"$3\"",
                                  "_", str(pem), str(msg), str(sig_path)], capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, want, res.stderr)

    def test_latest_release_older_than_the_floor_is_refused(self):
        floor = re.search(r'TF_MIN_LATEST="([0-9.]+)"', INSTALL_SH.read_text(encoding="utf-8")).group(1)
        self.assertIn(f'$MinLatestVersion = "{floor}"', INSTALL_PS1.read_text(encoding="utf-8"))
        self._signed_release("1.4.9")
        (self.web_root / "latest").write_text("v1.4.9\n", encoding="utf-8")
        args = ["--base-url", self.base_url, "--public-key", str(self.pub), "--yes"]
        stale = self.root / "stale"
        res = self._run([*args, "--prefix", str(stale)], self._env())
        self.assertNotEqual(res.returncode, 0, res.stdout)
        self.assertIn("Refusing stale latest release v1.4.9", res.stderr)
        self.assertFalse(stale.exists())
        chosen = self.root / "chosen"
        res = self._run([*args, "--version", "1.4.9", "--prefix", str(chosen)], self._env())
        self.assertEqual(res.returncode, 0, res.stderr)
        self._signed_release(floor)
        (self.web_root / "latest").write_text(f"v{floor}\n", encoding="utf-8")
        current = self.root / "current"
        res = self._run([*args, "--prefix", str(current)], self._env())
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((current / "tensorfold").is_file())


class SupplyChainStaticTests(unittest.TestCase):
    """Static verification for embedded release key, PS1 opt-in PATH, xgrammar SHA pin, web uv.lock, and Dockerfile."""

    def test_installers_embed_runtime_trust_key_and_ps1_path_is_opt_in(self):
        trust = json.loads(TRUST_JSON.read_text(encoding="utf-8"))
        key_body = [ln.strip() for ln in trust["ed25519PublicKey"].splitlines() if not ln.startswith("-----")][0]
        sh_text = INSTALL_SH.read_text(encoding="utf-8")
        ps_text = INSTALL_PS1.read_text(encoding="utf-8")
        for name, text in (("install.sh", sh_text), ("install.ps1", ps_text)):
            self.assertIn(key_body, text, f"{name} missing embedded release Ed25519 public key")
            self.assertIn("tensorfold-native-checksum-v1", text, f"{name} missing checksum signing domain")
            self.assertIn(".sha256.sig", text, f"{name} missing .sha256.sig fetch")
        # PowerShell PATH modification must be opt-in via -ModifyPath (keeping -NoModifyPath accepted).
        self.assertIn("[switch]$ModifyPath", ps_text)
        self.assertIn("[switch]$NoModifyPath", ps_text)
        self.assertNotIn("SkipModify $NoModifyPath.IsPresent", ps_text)

    def test_ps1_probes_openssl_floors_latest_and_isolates_python(self):
        ps_text = INSTALL_PS1.read_text(encoding="utf-8")
        self.assertEqual(ps_text.count("(Assert-FreshLatest -Resolved (Resolve-SemVer"), 2)
        self.assertIn("if (Test-OpenSslEd25519 -Exe $ossl.Source -WorkDir $WorkDir)", ps_text)
        self.assertNotIn('$ver -match "^OpenSSL', ps_text)
        self.assertIn("& $py.Source -I $pyFile", ps_text)
        self.assertIn("python3 -I -", INSTALL_SH.read_text(encoding="utf-8"))

    def test_xgrammar_pins_immutable_commit_sha_and_has_ci_workflow(self):
        lib_text = GRAMMAR_LIB.read_text(encoding="utf-8")
        build_text = GRAMMAR_BUILD.read_text(encoding="utf-8")
        self.assertIn("97787376faee5ed8466cfad57c99855e4ce2f6aa", lib_text)
        self.assertIn("bbd2f4d32427e548797929af08cfe2a9cbb3cf12", lib_text)
        self.assertIn("rev-parse", build_text)
        self.assertIn("pinned_sha", build_text)
        self.assertIn("dlpack_sha", build_text)
        self.assertTrue(GRAMMAR_WF.is_file(), "missing .github/workflows/grammar-xgrammar.yml")
        wf_text = GRAMMAR_WF.read_text(encoding="utf-8")
        self.assertIn("97787376faee5ed8466cfad57c99855e4ce2f6aa", wf_text)
        self.assertIn("test-grammar-budget", wf_text)
        self.assertIn("test-grammar-tools", wf_text)

    def test_web_ci_enforces_uv_lock_and_lockfile_has_cryptography(self):
        wf_text = WEB_WF.read_text(encoding="utf-8")
        self.assertNotIn('pip install -e ".[dev]"', wf_text)
        self.assertIn("uv sync --frozen", wf_text)
        self.assertIn("astral-sh/setup-uv@", wf_text)
        checkouts = re.findall(r"uses:\s*actions/checkout@", wf_text)
        self.assertGreaterEqual(len(checkouts), 3)
        self.assertEqual(wf_text.count("persist-credentials: false"), len(checkouts))
        self.assertIn('name = "cryptography"', WEB_LOCK.read_text(encoding="utf-8"))
        self.assertIn("uv sync --frozen", WEB_README.read_text(encoding="utf-8"))

    def test_dockerfile_verifies_signature_before_sha256_and_hardens_stage1(self):
        doc = DOCKERFILE.read_text(encoding="utf-8")
        self.assertIn("DEBIAN_FRONTEND=noninteractive", doc)
        self.assertIn("apt-get clean", doc)
        self.assertIn("--no-same-owner", doc)
        sig_pos = doc.index("openssl pkeyutl -verify")
        sha_pos = doc.index('sha256sum -c "$a.sha256"')
        self.assertLess(sig_pos, sha_pos, "Dockerfile must verify Ed25519 signature BEFORE trusting $a.sha256")


if __name__ == "__main__":
    unittest.main()
