#!/usr/bin/env python3
"""Shared offline archive, Ed25519 signing, HTTP server, and mock-environment helpers for installer tests."""
import hashlib
from http.server import SimpleHTTPRequestHandler
import io
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile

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
    for cand in (
        shutil.which("openssl"),
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/opt/homebrew/bin/openssl",
        "/usr/local/opt/openssl@3/bin/openssl",
        "/usr/bin/openssl",
    ):
        if cand and Path(cand).is_file() and re.match(
            r"^OpenSSL (1\.1\.1|[3-9]\.|[1-9][0-9]\.)",
            subprocess.run([cand, "version"], capture_output=True, text=True).stdout,
        ):
            return cand
    return None


def build_archive(
    dest_dir: Path,
    version: str,
    platform: str,
    lib_name: str,
    *,
    bad_sha: bool = False,
    wrong_sum_name: bool = False,
    traversal_entry: bool = False,
    symlink_entry: bool = False,
    hardlink_entry: bool = False,
    with_dsv41: bool = False,
    with_myelin: bool = False,
    checksum_name: str | None = None,
    sign_key: Path | None = None,
) -> Path:
    """Create a synthetic release .tar.gz and companion .sha256 matching package.sh layout."""
    tag_dir = dest_dir / f"v{version}"
    tag_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-myelin" if with_myelin else ""
    stem = f"tensorfold-{version}-{platform}{suffix}"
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
    recorded_name = checksum_name or ("other-archive.tar.gz" if wrong_sum_name else archive_name)
    sum_path = tag_dir / f"{archive_name}.sha256"
    sum_path.write_text(f"{digest}  {recorded_name}\n", encoding="utf-8")
    if sign_key is not None and (ossl := _find_openssl3()):
        payload = tag_dir / f"{archive_name}.payload"
        payload.write_bytes(b"tensorfold-native-checksum-v1\n" + sum_path.read_bytes())
        subprocess.run(
            [ossl, "pkeyutl", "-sign", "-inkey", str(sign_key), "-rawin", "-in", str(payload),
             "-out", str(tag_dir / f"{archive_name}.sha256.sig")],
            check=True,
            capture_output=True,
        )
        payload.unlink(missing_ok=True)
    return archive_path


def write_executable(path: Path, script: str) -> None:
    """Write an executable POSIX shell stub for deterministic hardware mocking."""
    path.write_text("#!/bin/sh\n" + script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_mock_env(
    root: Path,
    *,
    os_name: str,
    arch_name: str,
    gpu_mode: str = "cpu",
    driver_ver: str = "580.95.05",
    rocm_gfx: str = "gfx1201",
    groups: str = "users",
    home_dir: Path | None = None,
    shell: str = "/bin/zsh",
    omit_tools: tuple[str, ...] = (),
    rosetta: bool = False,
    kfd_present: bool = False,
) -> dict[str, str]:
    """Build an isolated PATH and environment with mocked uname and GPU probe tools."""
    tag = (
        f"{os_name}-{arch_name}-{gpu_mode}-{driver_ver}-"
        f"{'r' if rosetta else 'n'}-{'k' if kfd_present else 'nk'}-{'_'.join(omit_tools)}"
    )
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
