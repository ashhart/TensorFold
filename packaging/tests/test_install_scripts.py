#!/usr/bin/env python3
"""Offline end-to-end and static tests for packaging/install.sh and packaging/install.ps1."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "packaging" / "install.sh"
INSTALL_PS1 = REPO_ROOT / "packaging" / "install.ps1"
DIST_ZIG = REPO_ROOT / "zig" / "build" / "dist.zig"
STANDALONE_PY = REPO_ROOT / "tools" / "release" / "standalone.py"
VULKAN_MAIN_ZIG = REPO_ROOT / "engines" / "vulkan_tf" / "src" / "main.zig"
SYSTEM_BIN_DIRS = ("/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin")


class RedirectAwareHandler(SimpleHTTPRequestHandler):
    """Serve static test archives plus scripted HTTP redirects while recording requests."""

    request_paths = []
    redirect_map = {}

    def do_GET(self):
        self.request_paths.append(self.path)
        for prefix, target_fn in self.redirect_map.items():
            if self.path.startswith(prefix):
                self.send_response(302)
                self.send_header("Location", target_fn(self.path[len(prefix):]))
                self.end_headers()
                return
        super().do_GET()

    def log_message(self, format, *args):
        return


def _find_openssl3() -> str | None:
    for cand in (shutil.which("openssl"), "/opt/homebrew/opt/openssl@3/bin/openssl", "/opt/homebrew/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl", "/usr/bin/openssl"):
        if cand and Path(cand).is_file() and re.match(r"^OpenSSL (1\.1\.1|[3-9]\.|[1-9][0-9]\.)", subprocess.run([cand, "version"], capture_output=True, text=True).stdout):
            return cand
    return None


def build_archive(dest_dir: Path, version: str, platform: str, lib_name: str, *,
                  bad_sha: bool = False, wrong_sum_name: bool = False,
                  traversal_entry: bool = False, symlink_entry: bool = False,
                  hardlink_entry: bool = False, with_dsv41: bool = False,
                  sign_key: Path | None = None) -> Path:
    """Create a synthetic release .tar.gz and companion .sha256 matching package.sh layout."""
    tag_dir = dest_dir / f"v{version}"
    tag_dir.mkdir(parents=True, exist_ok=True)
    stem = f"tensorfold-{version}-{platform}"
    archive_name = f"{stem}.tar.gz"
    archive_path = tag_dir / archive_name

    fake_bin = (
        f"#!/bin/sh\n"
        f"if [ \"${{1:-}}\" = \"--version\" ]; then echo 'tensorfold {version} ({platform})'; exit 0; fi\n"
        f"echo 'tensorfold stub'\n"
    ).encode("utf-8")
    fake_lib = f"synthetic-{lib_name}-{version}-{platform}\n".encode("utf-8")

    with tarfile.open(archive_path, "w:gz") as tar:
        entries = [
            (f"{stem}/bin/tensorfold-native", fake_bin, 0o755),
            (f"{stem}/lib/{lib_name}", fake_lib, 0o755),
            (f"{stem}/VERSION", f"{version}\n".encode("utf-8"), 0o644),
            (f"{stem}/LICENSE", b"Apache-2.0\n", 0o644),
        ]
        if traversal_entry:
            entries.append(("../escape.txt", b"should-never-extract\n", 0o644))
        if with_dsv41:
            fake_dsv41 = (
                f"#!/bin/sh\n"
                f"if [ \"${{1:-}}\" = \"--version\" ]; then echo 'tensorfold-dsv41 {version} ({platform})'; exit 0; fi\n"
                f"echo 'tensorfold-dsv41 stub'\n"
            ).encode("utf-8")
            entries.append((f"{stem}/bin/tensorfold-dsv41", fake_dsv41, 0o755))
        for arcname, payload, mode in entries:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            info.mode = mode
            tar.addfile(info, io.BytesIO(payload))
        if symlink_entry:
            sym = tarfile.TarInfo(name=f"{stem}/share/tensorfold/evil-link")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tar.addfile(sym)
        if hardlink_entry:
            hl = tarfile.TarInfo(name=f"{stem}/bin/hard-alias")
            hl.type = tarfile.LNKTYPE
            hl.linkname = f"{stem}/bin/tensorfold-native"
            tar.addfile(hl)

    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if bad_sha:
        digest = ("0" if digest[0] != "0" else "f") + digest[1:]
    recorded_name = "other-archive.tar.gz" if wrong_sum_name else archive_name
    sum_path = tag_dir / f"{archive_name}.sha256"
    sum_path.write_text(f"{digest}  {recorded_name}\n", encoding="utf-8")
    if sign_key is not None and (ossl := _find_openssl3()):
        payload = tag_dir / f"{archive_name}.payload"
        payload.write_bytes(b"tensorfold-native-checksum-v1\n" + sum_path.read_bytes())
        subprocess.run([ossl, "pkeyutl", "-sign", "-inkey", str(sign_key), "-rawin", "-in", str(payload), "-out", str(tag_dir / f"{archive_name}.sha256.sig")], check=True, capture_output=True)
        payload.unlink(missing_ok=True)
    return archive_path


def write_executable(path: Path, script: str) -> None:
    """Write an executable POSIX shell stub for deterministic hardware mocking."""
    path.write_text("#!/bin/sh\n" + script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_mock_env(root: Path, *, os_name: str, arch_name: str,
                  gpu_mode: str = "cpu", driver_ver: str = "580.95.05",
                  rocm_gfx: str = "gfx1201", groups: str = "users",
                  home_dir: Path | None = None, shell: str = "/bin/zsh",
                  omit_tools: tuple[str, ...] = (), rosetta: bool = False,
                  kfd_present: bool = False) -> dict[str, str]:
    """Build an isolated PATH and environment with mocked uname and GPU probe tools."""
    tag = f"{os_name}-{arch_name}-{gpu_mode}-{driver_ver}-{'r' if rosetta else 'n'}-{'k' if kfd_present else 'nk'}-{'_'.join(omit_tools)}"
    shim_dir = root / f"shims-{tag}"
    shim_dir.mkdir(parents=True, exist_ok=True)
    write_executable(
        shim_dir / "uname",
        f'case "${{1:-}}" in -s) echo "{os_name}" ;; -m) echo "{arch_name}" ;; *) echo "{os_name}" ;; esac\n',
    )
    if os_name == "Darwin":
        write_executable(shim_dir / "sysctl", f'echo "{"1" if rosetta else "0"}"\n')
    if gpu_mode == "cuda":
        write_executable(shim_dir / "nvidia-smi", f'echo "{driver_ver}"\n')
    elif gpu_mode == "rocm":
        write_executable(shim_dir / "rocminfo", f'echo "  Name:                    {rocm_gfx}"\n')
    if gpu_mode == "rocm" or kfd_present:
        write_executable(shim_dir / "id", f'if [ "${{1:-}}" = "-nG" ]; then echo "{groups}"; else echo "tester"; fi\n')

    tool_dir = root / f"sys-tools-{tag}"
    tool_dir.mkdir(parents=True, exist_ok=True)
    needed = ("awk", "basename", "cat", "chmod", "cp", "curl", "dirname", "find",
              "grep", "head", "id", "mkdir", "mktemp", "mv", "rm", "sed", "sh",
              "sha256sum", "shasum", "tar", "tr", "wc", "gzip", "python3")
    for name in needed:
        if name in omit_tools or (shim_dir / name).exists():
            continue
        found = shutil.which(name, path=":".join(SYSTEM_BIN_DIRS))
        if found:
            link = tool_dir / name
            if not link.exists():
                link.symlink_to(found)
    if "openssl" not in omit_tools and (ossl := _find_openssl3()) and not (tool_dir / "openssl").exists():
        (tool_dir / "openssl").symlink_to(ossl)

    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    home = home_dir or (root / "home")
    home.mkdir(parents=True, exist_ok=True)
    if kfd_present:
        kfd_file = root / f"kfd-{tag}"
        kfd_file.write_text("", encoding="utf-8")
        kfd_env = str(kfd_file)
    else:
        kfd_env = ""
    return {
        "PATH": f"{shim_dir}:{tool_dir}",
        "HOME": str(home),
        "TMPDIR": str(tmp_dir),
        "SHELL": shell,
        "NO_COLOR": "1",
        "LC_ALL": "C",
        "INSTALL_KFD_PATH": kfd_env,
    }


class InstallShellTests(unittest.TestCase):
    """End-to-end tests exercising packaging/install.sh against a loopback HTTP server."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tf-install-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.web_root = self.root / "www"
        self.web_root.mkdir()
        self.priv_key, self.pub_key = self.root / "test-priv.pem", self.root / "test-pub.pem"
        ossl = _find_openssl3()
        if not ossl:
            self.skipTest("OpenSSL 3+ required for Ed25519 signing")
        subprocess.run([ossl, "genpkey", "-algorithm", "ED25519", "-out", str(self.priv_key)], check=True, capture_output=True)
        subprocess.run([ossl, "pkey", "-in", str(self.priv_key), "-pubout", "-out", str(self.pub_key)], check=True, capture_output=True)
        self.requests: list[str] = []
        self.redirects = {
            "/redir-ok/": lambda rest: f"/{rest}", "/redir-ext/": lambda rest: f"http://example.com/{rest}",
            "/redir-spoof/": lambda rest: f"http://127.0.0.1.example.test:8080/{rest}",
            "/redir-port/": lambda rest: f"http://127.0.0.1:9/{rest}", "/redir-loop/": lambda rest: f"/redir-loop/{rest}",
        }
        handler_cls = type("ScopedHandler", (RedirectAwareHandler,), {"request_paths": self.requests, "redirect_map": self.redirects})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler_cls, directory=str(self.web_root)))
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()

    def run_installer(self, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
        extra = ["--public-key", str(self.pub_key)] if "--public-key" not in args else []
        return subprocess.run(["sh", str(INSTALL_SH), *extra, *args], env=env, capture_output=True, text=True, timeout=30)

    def build_signed(self, version: str, platform: str, lib_name: str, **kwargs) -> Path:
        return build_archive(self.web_root, version, platform, lib_name, sign_key=self.priv_key, **kwargs)

    def test_shell_syntax_hygiene_and_help(self):
        text = INSTALL_SH.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertLessEqual(len(lines), 600)
        prev_comment = False
        for idx, line in enumerate(lines, 1):
            is_comment = bool(re.match(r"^\s*#(?!!)", line))
            if is_comment:
                self.assertLessEqual(len(line), 115, f"install.sh:{idx} comment exceeds 115 cols")
                self.assertFalse(prev_comment, f"install.sh:{idx} has consecutive comment lines")
            prev_comment = is_comment
        for forbidden in ("/" + "Users/", "/" + "home/", "/" + "root/", ":\\" + "Users\\"):
            self.assertNotIn(forbidden, text)
        for shell in ("sh", "dash", "bash"):
            if shutil.which(shell):
                res = subprocess.run([shell, "-n", str(INSTALL_SH)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"{shell} -n failed: {res.stderr}")
        help_res = subprocess.run(["sh", str(INSTALL_SH), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        for flag in ("--version", "--prefix", "--backend", "--dry-run", "--yes", "--no-modify-path", "--base-url"):
            self.assertIn(flag, help_res.stdout)

    def test_happy_path_linux_cuda_install_and_upgrade(self):
        self.build_signed("1.4.4", "linux-x86_64", "libtfgrammar.so")
        self.build_signed("1.4.5", "linux-x86_64", "libtfgrammar.so")
        prefix = self.root / "custom-prefix"
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda", driver_ver="580.95.05")
        res = self.run_installer(
            ["--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url, "--yes", "--no-modify-path"],
            env,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertNotIn("\x1b[", res.stdout)
        self.assertIn("R580+ OK", res.stdout)
        installed_bin = prefix / "tensorfold"
        installed_lib = prefix / "libtfgrammar.so"
        self.assertTrue(installed_bin.is_file() and os.access(installed_bin, os.X_OK))
        self.assertFalse((prefix / "tensorfold-native").exists())
        self.assertEqual(installed_lib.read_text(encoding="utf-8"), "synthetic-libtfgrammar.so-1.4.4-linux-x86_64\n")
        ver = subprocess.run([str(installed_bin), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("tensorfold 1.4.4 (linux-x86_64)", ver.stdout)

        res_up = self.run_installer(["--version", "1.4.5", "--prefix", str(prefix), "--base-url", self.base_url], env)
        self.assertEqual(res_up.returncode, 0, res_up.stderr + res_up.stdout)
        ver_up = subprocess.run([str(installed_bin), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("tensorfold 1.4.5 (linux-x86_64)", ver_up.stdout)
        self.assertEqual(list(prefix.glob("*.install.*")), [])
        self.assertEqual(list((self.root / "tmp").glob("tensorfold-install.*")), [])

    def test_happy_path_macos_arm64_shasum_fallback_and_latest(self):
        self.build_signed("1.4.5", "macos-arm64", "libtfgrammar.dylib")
        (self.web_root / "latest").write_text("v1.4.5\n", encoding="utf-8")
        prefix = self.root / "mac-bin"
        omit = ("sha256sum",) if shutil.which("shasum") else ()
        env = make_mock_env(self.root, os_name="Darwin", arch_name="arm64", omit_tools=omit)
        res = self.run_installer(["--prefix", str(prefix), "--base-url", self.base_url, "--yes"], env)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("macos-arm64 (backend: metal)", res.stdout)
        self.assertTrue((prefix / "tensorfold").is_file() and (prefix / "libtfgrammar.dylib").is_file())
        self.assertFalse((prefix / "tensorfold-dsv41").exists())

    def test_bundled_dsv41_companion_installed_beside_tensorfold_on_macos_and_linux_cuda(self):
        cases = (
            ("Darwin", "arm64", "cpu", "macos-arm64", "libtfgrammar.dylib"),
            ("Linux", "aarch64", "cuda", "linux-aarch64", "libtfgrammar.so"),
        )
        for os_name, arch_name, gpu_mode, platform, lib_name in cases:
            with self.subTest(platform=platform):
                self.build_signed("1.4.8", platform, lib_name, with_dsv41=True)
                prefix = self.root / f"dsv41-{platform}"
                env = make_mock_env(self.root, os_name=os_name, arch_name=arch_name, gpu_mode=gpu_mode)
                res = self.run_installer(["--version", "1.4.8", "--prefix", str(prefix), "--base-url", self.base_url, "--yes"], env)
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                dsv41_bin = prefix / "tensorfold-dsv41"
                self.assertTrue(dsv41_bin.is_file() and os.access(dsv41_bin, os.X_OK))
                ver = subprocess.run([str(dsv41_bin), "--version"], capture_output=True, text=True, check=True)
                self.assertIn(f"tensorfold-dsv41 1.4.8 ({platform})", ver.stdout)

    def test_macos_intel_refused_and_rosetta_accepted(self):
        prefix = self.root / "mac-x64"
        env_intel = make_mock_env(self.root, os_name="Darwin", arch_name="x86_64", rosetta=False)
        res_intel = self.run_installer(["--dry-run", "--version", "1.4.4", "--prefix", str(prefix)], env_intel)
        self.assertNotEqual(res_intel.returncode, 0)
        self.assertIn("Apple Silicon", res_intel.stderr)

        env_ros = make_mock_env(self.root, os_name="Darwin", arch_name="x86_64", rosetta=True)
        res_ros = self.run_installer(["--dry-run", "--version", "1.4.4", "--prefix", str(prefix)], env_ros)
        self.assertEqual(res_ros.returncode, 0, res_ros.stderr)
        self.assertIn("macos-arm64", res_ros.stdout)

    def test_linux_cpu_and_rocm_refused_before_download_while_cuda_and_optin_succeed(self):
        prefix = self.root / "gpu-gate"
        env_cpu = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cpu")
        res_cpu = self.run_installer(["--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url], env_cpu)
        self.assertNotEqual(res_cpu.returncode, 0)
        self.assertIn("No prebuilt linux-x86_64 archive is available for backend 'cpu'", res_cpu.stderr)
        self.assertEqual(self.requests, [])
        self.assertFalse(prefix.exists())

        env_rocm = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="rocm",
                                 rocm_gfx="gfx1201", groups="users")
        res_rocm = self.run_installer(["--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url], env_rocm)
        self.assertNotEqual(res_rocm.returncode, 0)
        self.assertIn("AMD ROCm (gfx1201)", res_rocm.stdout)
        self.assertIn("-Dgpu=gfx1201", res_rocm.stderr)
        self.assertIn("render,video", res_rocm.stderr)
        self.assertEqual(self.requests, [])

        res_optin = self.run_installer(["--dry-run", "--backend", "cuda", "--version", "1.4.4", "--prefix", str(prefix)], env_cpu)
        self.assertEqual(res_optin.returncode, 0, res_optin.stderr)
        self.assertIn("tensorfold-1.4.4-linux-x86_64.tar.gz", res_optin.stdout)

        env_old = make_mock_env(self.root, os_name="Linux", arch_name="aarch64", gpu_mode="cuda", driver_ver="550.54.14")
        res_old = self.run_installer(["--dry-run", "--version", "v1.4.4", "--prefix", str(prefix)], env_old)
        self.assertEqual(res_old.returncode, 0, res_old.stderr)
        self.assertIn("linux-aarch64", res_old.stdout)
        self.assertIn("R580+", res_old.stderr)

    def test_kfd_device_detection_and_explicit_cuda_override_on_rocm_host(self):
        self.build_signed("1.4.4", "linux-x86_64", "libtfgrammar.so")
        env_kfd = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cpu", kfd_present=True)
        res_kfd = self.run_installer(["--version", "1.4.4", "--prefix", str(self.root / "kfd-deny"), "--base-url", self.base_url], env_kfd)
        self.assertNotEqual(res_kfd.returncode, 0)
        self.assertIn("AMD ROCm (/dev/kfd detected)", res_kfd.stdout)
        self.assertIn("backend 'rocm'", res_kfd.stderr)
        self.assertIn("render,video", res_kfd.stderr)
        self.assertEqual(self.requests, [])

        prefix_kfd = self.root / "kfd-cuda-stage"
        res_stage_kfd = self.run_installer(["--backend", "cuda", "--version", "1.4.4", "--prefix", str(prefix_kfd), "--base-url", self.base_url], env_kfd)
        self.assertEqual(res_stage_kfd.returncode, 0, res_stage_kfd.stderr + res_stage_kfd.stdout)
        self.assertTrue((prefix_kfd / "tensorfold").is_file())

        env_rocm_kfd = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="rocm", rocm_gfx="gfx1201", kfd_present=True)
        res_stage_rocm = self.run_installer(["--dry-run", "--backend", "cuda", "--version", "1.4.4", "--prefix", str(self.root / "rocm-cuda-dry")], env_rocm_kfd)
        self.assertEqual(res_stage_rocm.returncode, 0, res_stage_rocm.stderr)
        self.assertIn("tensorfold-1.4.4-linux-x86_64.tar.gz", res_stage_rocm.stdout)

        env_mac = make_mock_env(self.root, os_name="Darwin", arch_name="arm64")
        res_mac_cuda = self.run_installer(["--dry-run", "--backend", "cuda", "--version", "1.4.4"], env_mac)
        self.assertNotEqual(res_mac_cuda.returncode, 0)
        self.assertIn("Linux only", res_mac_cuda.stderr)

    def test_sha256_mismatch_and_filename_mismatch_refused_without_partial_files(self):
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda")
        self.build_signed("1.4.4", "linux-x86_64", "libtfgrammar.so", bad_sha=True)
        prefix_a = self.root / "bad-sha"
        res_a = self.run_installer(["--version", "1.4.4", "--prefix", str(prefix_a), "--base-url", self.base_url], env)
        self.assertNotEqual(res_a.returncode, 0)
        self.assertIn("SHA-256 mismatch", res_a.stderr)
        self.assertFalse(prefix_a.exists())

        self.build_signed("1.4.5", "linux-x86_64", "libtfgrammar.so", wrong_sum_name=True)
        prefix_b = self.root / "bad-name"
        res_b = self.run_installer(["--version", "1.4.5", "--prefix", str(prefix_b), "--base-url", self.base_url], env)
        self.assertNotEqual(res_b.returncode, 0)
        self.assertIn("Checksum filename mismatch", res_b.stderr)
        self.assertFalse(prefix_b.exists())

    def test_archive_traversal_symlink_and_hardlink_members_refused_before_extract(self):
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda")
        cases = (
            ("1.4.4", {"traversal_entry": True}, "unsafe path entry"),
            ("1.4.5", {"symlink_entry": True}, "non-regular or link member"),
            ("1.4.6", {"hardlink_entry": True}, "non-regular or link member"),
        )
        for ver, flags, expected_err in cases:
            with self.subTest(version=ver, flags=flags):
                self.build_signed(ver, "linux-x86_64", "libtfgrammar.so", **flags)
                prefix = self.root / f"bad-tar-{ver}"
                res = self.run_installer(["--version", ver, "--prefix", str(prefix), "--base-url", self.base_url], env)
                self.assertNotEqual(res.returncode, 0, res.stdout)
                self.assertIn(expected_err, res.stderr)
                self.assertFalse(prefix.exists())

    def test_redirect_policy_permits_same_loopback_and_refuses_escape(self):
        self.build_signed("1.4.4", "linux-x86_64", "libtfgrammar.so")
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda")

        ok_prefix = self.root / "redir-ok-bin"
        res_ok = self.run_installer(["--version", "1.4.4", "--prefix", str(ok_prefix), "--base-url", f"{self.base_url}/redir-ok"], env)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
        self.assertTrue((ok_prefix / "tensorfold").is_file())

        for route, needle in (("redir-ext", "Refusing insecure HTTP URL"), ("redir-spoof", "Refusing"), ("redir-port", "permitted loopback authority"), ("redir-loop", "Too many redirects")):
            with self.subTest(route=route):
                prefix = self.root / f"bad-{route}"
                res = self.run_installer(["--version", "1.4.4", "--prefix", str(prefix), "--base-url", f"{self.base_url}/{route}"], env)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(needle, res.stderr)
                self.assertFalse(prefix.exists())

    def test_dry_run_and_path_rc_idempotency_with_apostrophe_backslash_and_fish(self):
        self.build_signed("1.4.4", "linux-x86_64", "libtfgrammar.so")
        home_dir = self.root / "fake-home"
        home_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.root / "opt's\\bin"
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda",
                            home_dir=home_dir, shell="/bin/zsh")

        dry = self.run_installer(["--dry-run", "--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url], env)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertEqual(self.requests, [])
        self.assertFalse(prefix.exists())

        zshrc_path = home_dir / ".zshrc"
        zshrc_path.write_text(f"# unrelated note mentioning {prefix}\n", encoding="utf-8")
        for _ in range(2):
            res = self.run_installer(
                ["--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url, "--modify-path"],
                env,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
        rc_lines = [line for line in zshrc_path.read_text(encoding="utf-8").splitlines() if line.startswith("export PATH=")]
        self.assertEqual(len(rc_lines), 1, zshrc_path.read_text(encoding="utf-8"))
        eval_path = subprocess.run(
            ["sh", "-c", f'. "{zshrc_path}" && printf "%s" "$PATH"'],
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(eval_path.split(":")[0], str(prefix))

        env_fish = dict(env, SHELL="/usr/bin/fish")
        for _ in range(2):
            res_f = self.run_installer(
                ["--version", "1.4.4", "--prefix", str(prefix), "--base-url", self.base_url, "--modify-path"],
                env_fish,
            )
            self.assertEqual(res_f.returncode, 0, res_f.stderr)
        fish_cfg = (home_dir / ".config" / "fish" / "config.fish").read_text(encoding="utf-8")
        fish_lines = [line for line in fish_cfg.splitlines() if line.startswith("fish_add_path ")]
        self.assertEqual(len(fish_lines), 1, fish_cfg)
        self.assertIn("opt\\'s\\\\bin", fish_lines[0])

    def test_non_loopback_http_and_malicious_urls_or_versions_refused(self):
        env = make_mock_env(self.root, os_name="Linux", arch_name="x86_64", gpu_mode="cuda")
        for bad in (
            "http://example.com/releases",
            "http://127.0.0.1.example.test:8080/releases",
            "http://127.0.0.1:80@example.test/releases",
            "ftp://example.com/releases",
            "file:///tmp/releases",
            "https://example.com/$(id)",
        ):
            with self.subTest(url=bad):
                res = self.run_installer(["--dry-run", "--version", "1.4.4", "--base-url", bad], env)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("Refusing", res.stderr)

        for bad_ver in ("../1.4.4", "01.4.4", "1.4", "vv1.4.4"):
            with self.subTest(version=bad_ver):
                res = self.run_installer(["--dry-run", "--version", bad_ver], env)
                self.assertNotEqual(res.returncode, 0)


class InstallPowerShellAndMatrixTests(unittest.TestCase):
    """Static structure, PS 5.1+ compatibility, producer-matrix alignment, and CLI checks."""

    def setUp(self):
        self.text = INSTALL_PS1.read_text(encoding="utf-8")
        self.lines = self.text.splitlines()

    def test_line_budget_comment_hygiene_and_ps51_compat(self):
        self.assertLessEqual(len(self.lines), 600)
        prev_comment = False
        for idx, line in enumerate(self.lines, 1):
            is_comment = bool(re.match(r"^\s*#", line))
            if is_comment:
                self.assertLessEqual(len(line), 115, f"install.ps1:{idx} comment exceeds 115 cols")
                self.assertFalse(prev_comment, f"install.ps1:{idx} has consecutive comment lines")
            prev_comment = is_comment
        for forbidden in ("/" + "Users/", "/" + "home/", "/" + "root/", ":\\" + "Users\\"):
            self.assertNotIn(forbidden, self.text)
        self.assertEqual(self.text.count("{"), self.text.count("}"))
        self.assertEqual(self.text.count("("), self.text.count(")"))
        self.assertIn("SecurityProtocolType]::Tls12", self.text)
        self.assertNotIn("??=", self.text)
        self.assertNotRegex(self.text, r"\s\?\?\s")
        self.assertNotRegex(self.text, r"\s&&\s")

    def test_windows_matrix_redirects_atomic_replace_and_vulkan_cli_match_producers(self):
        standalone_src = STANDALONE_PY.read_text(encoding="utf-8")
        dist_src = DIST_ZIG.read_text(encoding="utf-8")
        vulkan_src = VULKAN_MAIN_ZIG.read_text(encoding="utf-8")

        self.assertIn('"windows-x86_64-vulkan"', standalone_src)
        for label in ('"macos-arm64"', '"linux-x86_64"', '"linux-aarch64"'):
            self.assertIn(label, dist_src)

        self.assertIn('$PlatformSlug = "windows-x86_64-vulkan"', self.text)
        self.assertIn('if ($Arch -eq "arm64")', self.text)
        self.assertNotIn("windows-arm64-vulkan", self.text)
        self.assertNotIn('"windows-$AssetArch"', self.text)

        self.assertIn("$req.AllowAutoRedirect = $false", self.text)
        self.assertIn("PinnedLoopbackAuthority", self.text)
        self.assertIn("GetUnresolvedProviderPathFromPSPath", self.text)
        self.assertIn("Resolve-AbsoluteFileSystemPath -InputPath $Prefix", self.text)
        self.assertIn("$absDest = Resolve-AbsoluteFileSystemPath -InputPath $DestPath", self.text)
        self.assertIn("[System.IO.File]::Replace($stage, $absDest, $backup, $true)", self.text)
        self.assertIn("[System.IO.File]::Move($stage, $absDest)", self.text)
        self.assertIn("finally {", self.text)
        self.assertIn("0xA000", self.text)
        self.assertIn("ReparsePoint", self.text)

        vulkan_branch = self.text.split("} elseif ($null -ne $VulkanBin) {", 1)[1]
        self.assertIn('Join-Path $Prefix "vulkan_tf.exe"', vulkan_branch)
        self.assertNotIn("tensorfold start", vulkan_branch)
        self.assertNotIn("tensorfold setup", vulkan_branch)
        for cmd in ("--version", "info", "serve", "generate"):
            self.assertIn(f"vulkan_tf {cmd}", vulkan_branch)
            self.assertIn(f'"{cmd}"', vulkan_src)


    def test_windows_relative_prefix_resolved_before_dotnet_file_ops(self):
        self.assertIn("function Resolve-AbsoluteFileSystemPath", self.text)
        self.assertIn("GetUnresolvedProviderPathFromPSPath($InputPath, [ref]$provider, [ref]$drive)", self.text)
        self.assertIn("$provider.Name -ne \"FileSystem\"", self.text)
        self.assertIn("[System.IO.Path]::GetFullPath($resolved)", self.text)

        resolve_idx = self.text.index("$Prefix = Format-NormalizedDirPath -DirPath (Resolve-AbsoluteFileSystemPath -InputPath $Prefix)")
        mkdir_idx = self.text.index("New-Item -ItemType Directory -Path $Prefix -Force")
        path_idx = self.text.index("Update-UserPath -TargetDir $Prefix")
        self.assertLess(resolve_idx, mkdir_idx)
        self.assertLess(resolve_idx, path_idx)

        atomic_fn = self.text.split("function Install-AtomicFile {", 1)[1].split("function Update-UserPath {", 1)[0]
        self.assertIn("$absSource = Resolve-AbsoluteFileSystemPath -InputPath $SourcePath", atomic_fn)
        self.assertIn("$absDest = Resolve-AbsoluteFileSystemPath -InputPath $DestPath", atomic_fn)
        self.assertIn("[System.IO.File]::Replace($stage, $absDest, $backup, $true)", atomic_fn)
        self.assertIn("[System.IO.File]::Move($stage, $absDest)", atomic_fn)
        self.assertNotIn("[System.IO.File]::Replace($stage, $DestPath", atomic_fn)
        self.assertNotIn("[System.IO.File]::Move($stage, $DestPath", atomic_fn)

    def test_windows_path_normalization_preserves_drive_roots(self):
        self.assertIn("function Format-NormalizedDirPath", self.text)
        fmt_fn = self.text.split("function Format-NormalizedDirPath {", 1)[1].split("function Update-UserPath {", 1)[0]
        upd_fn = self.text.split("function Update-UserPath {", 1)[1].split("if ($Help)", 1)[0]
        self.assertIn(r'"^[A-Za-z]:\\+$"', fmt_fn)
        self.assertIn(r'"^[A-Za-z]:$"', fmt_fn)
        self.assertIn("$normTarget = Format-NormalizedDirPath -DirPath $TargetDir", upd_fn)
        self.assertIn("$normEntry = Format-NormalizedDirPath -DirPath $entry", upd_fn)
        self.assertNotIn('$TargetDir.TrimEnd("\\")', upd_fn)
        self.assertNotIn('$entry.TrimEnd("\\")', upd_fn)

        def normalize_ps(path: str) -> str:
            clean = path.strip()
            if re.match(r"^[A-Za-z]:\\+$", clean):
                return clean[:2] + "\\"
            if re.match(r"^[A-Za-z]:$", clean):
                return clean
            return clean.rstrip("\\")

        self.assertEqual(normalize_ps("C:\\"), "C:\\")
        self.assertEqual(normalize_ps("C:\\\\"), "C:\\")
        self.assertEqual(normalize_ps("C:"), "C:")
        self.assertNotEqual(normalize_ps("C:").lower(), normalize_ps("C:\\").lower())
        self.assertEqual(normalize_ps("D:\\TensorFold\\bin\\"), "D:\\TensorFold\\bin")

if __name__ == "__main__":
    unittest.main()
