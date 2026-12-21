"""Tests for verified release manifest rendering and CUDA Docker packaging definitions."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGING_DIR = REPO_ROOT / "packaging"
RENDERER_PATH = PACKAGING_DIR / "distro_render.py"
DOCKER_CUDA_PATH = PACKAGING_DIR / "docker" / "Dockerfile.cuda"
DOCKER_CPU_PATH = PACKAGING_DIR / "docker" / "Dockerfile.cpu"

SHA_MAC = "a" * 64
SHA_LINUX_X64 = "b" * 64
SHA_LINUX_ARM64 = "c" * 64
SHA_WIN_VK = "d" * 64


def _load_renderer():
    """Load packaging/distro_render.py dynamically without mutating repo package layout."""
    if not RENDERER_PATH.is_file():
        raise FileNotFoundError(f"Missing renderer module: {RENDERER_PATH}")
    spec = importlib.util.spec_from_file_location("tensorfold_distro_render", RENDERER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _valid_manifest_dict(version: str = "1.3.10") -> dict[str, Any]:
    """Build a valid release checksum manifest referencing real shipped archives."""
    base = f"https://github.com/ashhart/TensorFold/releases/download/v{version}"
    return {
        "schema": 1,
        "version": version,
        "artifacts": {
            "macos-arm64": {
                "filename": f"tensorfold-{version}-macos-arm64.tar.gz",
                "url": f"{base}/tensorfold-{version}-macos-arm64.tar.gz",
                "sha256": SHA_MAC,
                "size_bytes": 42_000_000,
            },
            "linux-x86_64": {
                "filename": f"tensorfold-{version}-linux-x86_64.tar.gz",
                "url": f"{base}/tensorfold-{version}-linux-x86_64.tar.gz",
                "sha256": SHA_LINUX_X64,
                "size_bytes": 68_000_000,
            },
            "linux-aarch64": {
                "filename": f"tensorfold-{version}-linux-aarch64.tar.gz",
                "url": f"{base}/tensorfold-{version}-linux-aarch64.tar.gz",
                "sha256": SHA_LINUX_ARM64,
                "size_bytes": 66_000_000,
            },
            "windows-x86_64-vulkan": {
                "filename": f"tensorfold-{version}-windows-x86_64-vulkan.zip",
                "url": f"{base}/tensorfold-{version}-windows-x86_64-vulkan.zip",
                "sha256": SHA_WIN_VK,
                "size_bytes": 54_000_000,
            },
        },
    }


def test_shipped_platforms_match_zig_build_dist_definitions():
    mod = _load_renderer()
    dist_zig = (REPO_ROOT / "zig/build/dist.zig").read_text(encoding="utf-8")
    standalone_zig = (REPO_ROOT / "zig/build/standalone_dist.zig").read_text(encoding="utf-8")

    for platform, spec in mod.SHIPPED_PLATFORMS.items():
        assert "-host-only" not in platform
        if spec.source == "zig/build/dist.zig":
            assert f'"{platform}"' in dist_zig
        else:
            assert spec.source == "zig/build/standalone_dist.zig"
            assert f'"{platform}"' in standalone_zig


def test_no_cpu_dockerfile_while_linux_archives_are_cuda_only():
    dist_zig = (REPO_ROOT / "zig/build/dist.zig").read_text(encoding="utf-8")
    assert "cuda.distServer" in dist_zig
    assert not DOCKER_CPU_PATH.exists(), "Do not ship Dockerfile.cpu until a CPU Linux release archive exists"
    mod = _load_renderer()
    assert all("cpu" not in platform for platform in mod.SHIPPED_PLATFORMS)


def test_homebrew_formula_renders_valid_ruby_contract():
    mod = _load_renderer()
    manifest = mod.validate_manifest(_valid_manifest_dict("1.3.10"))
    formula = mod.render_homebrew_formula(manifest)

    assert "class Tensorfold < Formula" in formula
    assert 'homepage "https://github.com/ashhart/TensorFold"' in formula
    assert (
        'url "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/'
        'tensorfold-1.3.10-macos-arm64.tar.gz"'
    ) in formula
    assert 'version "1.3.10"' in formula
    assert f'sha256 "{SHA_MAC}"' in formula
    assert "depends_on arch: :arm64" in formula
    assert "depends_on macos: :ventura" in formula
    assert 'bin.install_symlink libexec/"bin/tensorfold-native" => "tensorfold-native"' in formula
    assert 'bin.install_symlink libexec/"bin/tensorfold-native" => "tensorfold"' in formula
    assert 'bin.install_symlink libexec/"bin/tensorfold-dsv41" => "tensorfold-dsv41"' in formula
    template_rb = (PACKAGING_DIR / "homebrew" / "tensorfold.rb.in").read_text(encoding="utf-8")
    assert 'bin.install_symlink libexec/"bin/tensorfold-dsv41" => "tensorfold-dsv41"' in template_rb
    assert formula.count("class ") + formula.count("def ") + formula.count("test do") == formula.count("\n  end") + 1
    assert formula.rstrip().endswith("end")

    ruby = shutil.which("ruby")
    if ruby:
        proc = subprocess.run([ruby, "-c", "-"], input=formula, text=True, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_winget_manifests_follow_schema_and_vulkan_tf_contract():
    mod = _load_renderer()
    manifest = mod.validate_manifest(_valid_manifest_dict("1.3.10"))
    files = mod.render_winget_manifests(manifest)

    assert set(files.keys()) == {
        "AshHart.TensorFold.yaml",
        "AshHart.TensorFold.installer.yaml",
        "AshHart.TensorFold.locale.en-US.yaml",
    }
    version_yaml = files["AshHart.TensorFold.yaml"]
    installer_yaml = files["AshHart.TensorFold.installer.yaml"]
    locale_yaml = files["AshHart.TensorFold.locale.en-US.yaml"]

    assert "PackageIdentifier: AshHart.TensorFold" in version_yaml
    assert "PackageVersion: 1.3.10" in version_yaml
    assert "ManifestType: version" in version_yaml
    assert "ManifestVersion: 1.6.0" in version_yaml

    assert "ManifestType: installer" in installer_yaml
    assert "InstallerType: zip" in installer_yaml
    assert "NestedInstallerType: portable" in installer_yaml
    assert r"RelativeFilePath: tensorfold-1.3.10-windows-x86_64-vulkan\bin\vulkan_tf.exe" in installer_yaml
    assert "PortableCommandAlias: vulkan_tf" in installer_yaml
    assert "Architecture: x64" in installer_yaml
    assert (
        "InstallerUrl: https://github.com/ashhart/TensorFold/releases/download/v1.3.10/"
        "tensorfold-1.3.10-windows-x86_64-vulkan.zip"
    ) in installer_yaml
    assert f"InstallerSha256: {SHA_WIN_VK.upper()}" in installer_yaml
    assert "tensorfold.exe" not in installer_yaml
    assert "windows-x86_64.zip" not in installer_yaml

    assert "ManifestType: defaultLocale" in locale_yaml
    assert "PackageLocale: en-US" in locale_yaml
    assert "License: Apache-2.0" in locale_yaml
    assert "Moniker: vulkan_tf" in locale_yaml


def test_deb_and_rpm_manifests_reference_shipped_linux_archives():
    mod = _load_renderer()
    manifest = mod.validate_manifest(_valid_manifest_dict("1.3.10"))
    debs = mod.render_deb_controls(manifest)
    rpm = mod.render_rpm_spec(manifest)

    assert set(debs.keys()) == {
        "deb/linux-x86_64/DEBIAN/control",
        "deb/linux-aarch64/DEBIAN/control",
    }
    amd64 = debs["deb/linux-x86_64/DEBIAN/control"]
    arm64 = debs["deb/linux-aarch64/DEBIAN/control"]
    assert "Package: tensorfold" in amd64
    assert "Version: 1.3.10" in amd64
    assert "Architecture: amd64" in amd64
    assert "Depends: libc6 (>= 2.28)" in amd64
    assert "tensorfold-1.3.10-linux-x86_64.tar.gz" in amd64
    assert SHA_LINUX_X64 in amd64
    assert "Architecture: arm64" in arm64
    assert "tensorfold-1.3.10-linux-aarch64.tar.gz" in arm64
    assert SHA_LINUX_ARM64 in arm64

    assert "Name:           tensorfold" in rpm
    assert "Version:        1.3.10" in rpm
    assert "ExclusiveArch:  x86_64 aarch64" in rpm
    assert "Requires:       glibc >= 2.28" in rpm
    assert "tensorfold-%{version}-linux-x86_64.tar.gz" in rpm
    assert "tensorfold-%{version}-linux-aarch64.tar.gz" in rpm
    assert f"%global tf_sha256 {SHA_LINUX_X64}" in rpm
    assert f"%global tf_sha256 {SHA_LINUX_ARM64}" in rpm
    assert "sha256sum -c -" in rpm
    assert "sha256sum --quiet -c SHA256SUMS" in rpm
    assert "/opt/tensorfold/bin/tensorfold-dsv41" in rpm
    assert "%{_bindir}/tensorfold-dsv41" in rpm


@pytest.mark.parametrize(
    "bad_version",
    ["", "1.2", "1.2.3.4", "01.2.3", "v1.2.3", "1.2.3-rc1", "1.2.3+build", "1.2.-3", "4294967296.0.0", "1.2.3/x"],
)
def test_semver_validation_rejects_noncanonical_versions(bad_version: str):
    mod = _load_renderer()
    with pytest.raises(ValueError):
        mod.validate_semver(bad_version)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz",
        "https://evil.example/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz",
        "https://" + "user" + "@" + "github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz",
        "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz?x=1",
        "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz#frag",
        "https://github.com/ashhart/TensorFold/releases/download/v1.3.9/tensorfold-1.3.10-macos-arm64.tar.gz",
        "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/../tensorfold-1.3.10-macos-arm64.tar.gz",
        "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-windows-x86_64.zip",
    ],
)
def test_strict_https_url_validation_rejects_untrusted_or_mismatched_urls(bad_url: str):
    mod = _load_renderer()
    with pytest.raises(ValueError):
        mod.validate_release_url(bad_url, "1.3.10", "macos-arm64")


@pytest.mark.parametrize("bad_sha", ["", "a" * 63, "a" * 65, "g" * 64, "a" * 62 + "\n\n", " " + "a" * 64])
def test_sha256_validation_requires_exact_64_hex_chars(bad_sha: str):
    mod = _load_renderer()
    with pytest.raises(ValueError):
        mod.validate_sha256(bad_sha)


def test_unknown_and_host_only_platforms_are_rejected():
    mod = _load_renderer()
    payload = _valid_manifest_dict("1.3.10")
    payload["artifacts"]["linux-x86_64-host-only"] = {
        "filename": "tensorfold-1.3.10-linux-x86_64-host-only.tar.gz",
        "url": "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/"
        "tensorfold-1.3.10-linux-x86_64-host-only.tar.gz",
        "sha256": "e" * 64,
    }
    with pytest.raises(ValueError, match="Unsupported release platform"):
        mod.validate_manifest(payload)


def test_iterative_json_depth_and_cycle_guards_for_python_314():
    mod = _load_renderer()
    deep_raw = "[" * 5000 + "0" + "]" * 5000
    with pytest.raises(ValueError, match="depth"):
        mod.parse_manifest_json(deep_raw)

    deep_obj: Any = {}
    cursor = deep_obj
    for _ in range(mod.MAX_JSON_DEPTH + 4):
        nxt: dict[str, Any] = {}
        cursor["k"] = nxt
        cursor = nxt
    with pytest.raises(ValueError, match="depth"):
        mod.check_json_depth(deep_obj)

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="cyclic"):
        mod.check_json_depth(cyclic)


def test_oversized_integers_booleans_and_nonfinite_numbers_rejected():
    mod = _load_renderer()
    huge_int_json = (
        '{"schema": 1, "version": "1.3.10", "artifacts": {"macos-arm64": {'
        '"url": "https://github.com/ashhart/TensorFold/releases/download/v1.3.10/'
        'tensorfold-1.3.10-macos-arm64.tar.gz", '
        f'"sha256": "{SHA_MAC}", "size_bytes": {"9" * 5000}}}}}'
    )
    with pytest.raises(ValueError, match="integer"):
        mod.parse_manifest_json(huge_int_json)

    overflow_payload = _valid_manifest_dict("1.3.10")
    overflow_payload["artifacts"]["macos-arm64"]["size_bytes"] = 1 << 80
    with pytest.raises(ValueError, match="size_bytes"):
        mod.validate_manifest(overflow_payload)

    bool_payload = _valid_manifest_dict("1.3.10")
    bool_payload["artifacts"]["macos-arm64"]["size_bytes"] = True
    with pytest.raises(TypeError, match="size_bytes"):
        mod.validate_manifest(bool_payload)

    nan_json = '{"schema": 1, "version": "1.3.10", "artifacts": {"macos-arm64": {"size_bytes": NaN}}}'
    with pytest.raises(ValueError, match="Non-finite"):
        mod.parse_manifest_json(nan_json)


def test_safe_write_outputs_rejects_path_traversal_and_symlinks(tmp_path: Path):
    mod = _load_renderer()
    out_dir = tmp_path / "dist-out"
    out_dir.mkdir()

    for bad_rel in ("../escape.rb", "/etc/passwd", r"sub\..\escape", "a/../../b", "bad\x00name"):
        with pytest.raises(ValueError, match="path"):
            mod.safe_write_outputs({bad_rel: "data\n"}, out_dir)

    outside = tmp_path / "outside"
    outside.mkdir()
    (out_dir / "linkdir").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        mod.safe_write_outputs({"linkdir/pwn.rb": "data\n"}, out_dir)


def test_cli_end_to_end_writes_all_manifest_targets(tmp_path: Path):
    mod = _load_renderer()
    manifest_file = tmp_path / "release-manifest.json"
    manifest_file.write_text(json.dumps(_valid_manifest_dict("1.3.10")), encoding="utf-8")
    out_dir = tmp_path / "rendered"

    rc = mod.main(["--manifest", str(manifest_file), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "homebrew/tensorfold.rb").is_file()
    assert (out_dir / "winget/manifests/a/AshHart/TensorFold/1.3.10/AshHart.TensorFold.installer.yaml").is_file()
    assert (out_dir / "deb/linux-x86_64/DEBIAN/control").is_file()
    assert (out_dir / "deb/linux-aarch64/DEBIAN/control").is_file()
    assert (out_dir / "rpm/tensorfold.spec").is_file()


def test_cuda_dockerfile_enforces_sig_before_checksum_nonroot_and_healthcheck():
    assert DOCKER_CUDA_PATH.is_file(), f"Missing Dockerfile: {DOCKER_CUDA_PATH}"
    text = DOCKER_CUDA_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 600

    from_lines = [line for line in lines if re.match(r"^\s*FROM\s+", line)]
    assert len(from_lines) >= 2, "Expected multi-stage build"
    assert any(" AS fetch" in line for line in from_lines)

    user_lines = [line.strip() for line in lines if re.match(r"^\s*USER\s+", line)]
    assert user_lines, "Expected explicit non-root USER"
    final_user = user_lines[-1].split()[1]
    assert final_user not in {"root", "0", "0:0"}

    assert any(
        line.strip().startswith("HEALTHCHECK ") and "http://127.0.0.1:8080/health" in line
        for line in lines
    ), "Expected HEALTHCHECK probing http://127.0.0.1:8080/health"

    sig_pos = text.find("openssl pkeyutl -verify")
    sha_pos = text.find('sha256sum -c "$a.sha256"')
    tar_pos = text.find('tar --no-same-owner --no-same-permissions -xzf "$a"')
    assert sig_pos != -1 and sha_pos != -1 and tar_pos != -1
    assert sig_pos < sha_pos < tar_pos, "Ed25519 signature must precede sha256sum -c and tar extraction"
    assert "packaging/runtime-trust.json" in text
    assert "awk -v f=" in text, "Checksum file must be constrained to the single expected archive filename"
    assert "sha256sum --quiet -c SHA256SUMS" in text
    assert "https://github.com/ashhart/TensorFold/releases/download/v" in text
    assert "linux-x86_64" in text and "linux-aarch64" in text
    assert "nvidia/cuda:" in text
    assert "NVIDIA_DRIVER_CAPABILITIES=" in text


def test_duplicate_json_keys_and_missing_target_artifacts_rejected(tmp_path: Path):
    mod = _load_renderer()
    dup_json = '{"schema": 1, "version": "1.3.10", "version": "1.3.11", "artifacts": {}}'
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        mod.parse_manifest_json(dup_json)

    partial = _valid_manifest_dict("1.3.10")
    del partial["artifacts"]["windows-x86_64-vulkan"]
    manifest = mod.validate_manifest(partial)
    with pytest.raises(ValueError, match="windows-x86_64-vulkan"):
        mod.render_winget_manifests(manifest)

    manifest_file = tmp_path / "m.json"
    manifest_file.write_text(json.dumps(_valid_manifest_dict("1.3.10")), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(manifest_file)
    assert mod.main(["--manifest", str(link), "--out", str(tmp_path / "out")]) == 2
