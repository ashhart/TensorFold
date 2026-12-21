#!/usr/bin/env python3
"""Render verified Homebrew, Winget, Debian, and RPM release manifests from a checksum manifest JSON."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCHEMA_VERSION = 1
MAX_JSON_BYTES = 1_048_576
MAX_JSON_DEPTH = 16
MAX_JSON_NODES = 10_000
MAX_INT_DIGITS = 24
MAX_INT_VALUE = (1 << 63) - 1
MAX_ARCHIVE_BYTES = 16 * 1024**3
MAX_U32 = 0xFFFFFFFF

RELEASE_HOST = "github.com"
RELEASE_OWNER = "ashhart"
RELEASE_REPO = "TensorFold"
HOMEPAGE_URL = f"https://{RELEASE_HOST}/{RELEASE_OWNER}/{RELEASE_REPO}"
MAINTAINER = "TensorFold Maintainers <71890694+ashhart@users.noreply.github.com>"
ALLOWED_TARGETS = ("homebrew", "winget", "deb", "rpm")

SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class PlatformSpec:
    """Release archive contract produced by TensorFold's Zig distribution targets."""

    extension: str
    binary_relpath: str
    source: str
    deb_arch: str | None = None
    rpm_arch: str | None = None


SHIPPED_PLATFORMS: dict[str, PlatformSpec] = {
    "macos-arm64": PlatformSpec(".tar.gz", "bin/tensorfold-native", "zig/build/dist.zig"),
    "linux-x86_64": PlatformSpec(".tar.gz", "bin/tensorfold-native", "zig/build/dist.zig", "amd64", "x86_64"),
    "linux-aarch64": PlatformSpec(".tar.gz", "bin/tensorfold-native", "zig/build/dist.zig", "arm64", "aarch64"),
    "windows-x86_64-vulkan": PlatformSpec(".zip", "bin/vulkan_tf.exe", "zig/build/standalone_dist.zig"),
    "macos-arm64-mlx_tf": PlatformSpec(".tar.gz", "bin/mlx_tf", "zig/build/standalone_dist.zig"),
}


@dataclass(frozen=True)
class ReleaseArtifact:
    """Validated archive entry from a TensorFold release checksum manifest."""

    platform: str
    filename: str
    url: str
    sha256: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class ReleaseManifest:
    """Validated release manifest pinned to exact version, URLs, and SHA-256 digests."""

    version: str
    artifacts: dict[str, ReleaseArtifact]


def check_raw_json_depth(raw_text: str, *, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iteratively bound JSON nesting depth before parsing to stay safe on Python 3.14."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError("max_depth must be a positive integer")
    depth = 0
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})")
        elif ch in "}]":
            depth = max(0, depth - 1)


def check_json_depth(
    value: Any,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_nodes: int = MAX_JSON_NODES,
) -> None:
    """Iteratively verify parsed container depth, total node count, and acyclicity."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (max_depth, max_nodes)):
        raise ValueError("max_depth and max_nodes must be positive integers")
    stack: list[tuple[Any, int, frozenset[int]]] = [(value, 0, frozenset())]
    visited = 0
    while stack:
        current, depth, ancestors = stack.pop()
        is_map = isinstance(current, Mapping)
        is_seq = isinstance(current, (Sequence, set, frozenset)) and not isinstance(current, (str, bytes, bytearray))
        if not is_map and not is_seq:
            continue
        visited += 1
        if visited > max_nodes:
            raise ValueError(f"Manifest exceeds maximum allowed container nodes ({max_nodes})")
        obj_id = id(current)
        if obj_id in ancestors:
            raise ValueError("Manifest contains a cyclic container reference")
        if depth >= max_depth:
            raise ValueError(f"Manifest nesting depth exceeds maximum allowed ({max_depth})")
        next_ancestors = ancestors | {obj_id}
        next_depth = depth + 1
        if is_map:
            for key, item in current.items():
                stack.append((key, next_depth, next_ancestors))
                stack.append((item, next_depth, next_ancestors))
        else:
            for item in current:
                stack.append((item, next_depth, next_ancestors))


def _checked_int(token: str) -> int:
    """Parse a bounded JSON integer without allocating oversized arbitrary-precision values."""
    digits = token.removeprefix("-")
    if len(digits) > MAX_INT_DIGITS:
        raise ValueError("Oversized integer literal in release manifest")
    value = int(token)
    if value < -MAX_INT_VALUE or value > MAX_INT_VALUE:
        raise ValueError("Integer literal out of signed 64-bit bounds in release manifest")
    return value


def _checked_float(token: str) -> float:
    """Parse a finite JSON float, rejecting overflow and non-finite representations."""
    if len(token) > 64:
        raise ValueError("Oversized numeric literal in release manifest")
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite numeric value in release manifest")
    return value


def _reject_constant(token: str) -> Any:
    """Reject JSON NaN and Infinity constants explicitly."""
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a dict while rejecting duplicate object keys in JSON input."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_semver(version: Any) -> str:
    """Validate canonical MAJOR.MINOR.PATCH version matching zig/build/dist.zig."""
    if not isinstance(version, str):
        raise TypeError("Version must be a string")
    match = SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"Version must be canonical MAJOR.MINOR.PATCH: {version!r}")
    if any(int(part) > MAX_U32 for part in match.groups()):
        raise ValueError(f"Version component exceeds 32-bit unsigned range: {version!r}")
    return version


def validate_sha256(digest: Any) -> str:
    """Validate a 64-hex SHA-256 digest and normalize to lowercase."""
    if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
        raise ValueError("SHA-256 digest must be exactly 64 hexadecimal characters")
    return digest.lower()


def expected_archive_name(version: str, platform: str) -> str:
    """Return the canonical release archive filename for a shipped TensorFold platform."""
    canonical_version = validate_semver(version)
    spec = SHIPPED_PLATFORMS.get(platform)
    if spec is None:
        raise ValueError(f"Unsupported release platform: {platform!r}")
    return f"tensorfold-{canonical_version}-{platform}{spec.extension}"


def validate_release_url(url: Any, version: str, platform: str) -> str:
    """Require exact HTTPS GitHub Releases URL for the expected shipped archive."""
    if not isinstance(url, str) or not url:
        raise ValueError("Release URL must be a non-empty string")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url) or "%" in url:
        raise ValueError("Release URL contains disallowed whitespace, control, or encoded characters")
    expected_name = expected_archive_name(version, platform)
    expected_path = f"/{RELEASE_OWNER}/{RELEASE_REPO}/releases/download/v{version}/{expected_name}"
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != RELEASE_HOST:
        raise ValueError(f"Release URL must use https://{RELEASE_HOST}: {url!r}")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError(f"Release URL must not contain credentials, query, or fragment: {url!r}")
    if ".." in parts.path.split("/") or parts.path != expected_path:
        raise ValueError(f"Release URL path must match {expected_path}: {url!r}")
    return url


def _validate_size_bytes(raw_size: Any) -> int | None:
    """Validate optional archive byte size while rejecting booleans and oversized ints."""
    if raw_size is None:
        return None
    if isinstance(raw_size, bool) or not isinstance(raw_size, int):
        raise TypeError("Artifact size_bytes must be a positive integer")
    if raw_size <= 0 or raw_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"Artifact size_bytes out of allowed range (1..{MAX_ARCHIVE_BYTES})")
    return raw_size


def validate_manifest(payload: Mapping[str, Any]) -> ReleaseManifest:
    """Validate an in-memory release checksum manifest mapping."""
    if not isinstance(payload, Mapping):
        raise TypeError("Manifest payload must be a JSON object")
    check_json_depth(payload)
    schema = payload.get("schema", SCHEMA_VERSION)
    if isinstance(schema, bool) or schema != SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema version: {schema!r}")
    version = validate_semver(payload.get("version"))
    raw_artifacts = payload.get("artifacts")
    if not isinstance(raw_artifacts, Mapping) or not raw_artifacts:
        raise ValueError("Manifest must include a non-empty artifacts object")
    artifacts: dict[str, ReleaseArtifact] = {}
    for platform, entry in raw_artifacts.items():
        if not isinstance(platform, str) or platform not in SHIPPED_PLATFORMS:
            raise ValueError(f"Unsupported release platform: {platform!r}")
        if not isinstance(entry, Mapping):
            raise TypeError(f"Artifact entry for {platform} must be an object")
        expected_name = expected_archive_name(version, platform)
        filename = entry.get("filename", expected_name)
        if not isinstance(filename, str) or filename != expected_name:
            raise ValueError(f"Artifact filename for {platform} must be {expected_name!r}")
        url = validate_release_url(entry.get("url"), version, platform)
        digest = validate_sha256(entry.get("sha256"))
        size_bytes = _validate_size_bytes(entry.get("size_bytes"))
        artifacts[platform] = ReleaseArtifact(platform, filename, url, digest, size_bytes)
    return ReleaseManifest(version=version, artifacts=artifacts)


def parse_manifest_json(raw_text: str) -> ReleaseManifest:
    """Parse and validate a release checksum manifest JSON string safely."""
    if not isinstance(raw_text, str):
        raise TypeError("Manifest JSON must be a string")
    if len(raw_text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"Manifest JSON exceeds maximum size ({MAX_JSON_BYTES} bytes)")
    check_raw_json_depth(raw_text)
    try:
        parsed = json.loads(
            raw_text,
            parse_int=_checked_int,
            parse_float=_checked_float,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid manifest JSON: {exc.msg}") from exc
    if not isinstance(parsed, Mapping):
        raise TypeError("Manifest JSON root must be an object")
    return validate_manifest(parsed)


def render_homebrew_formula(manifest: ReleaseManifest) -> str:
    """Render the Apple Silicon Homebrew formula referencing the shipped macOS archive."""
    art = manifest.artifacts.get("macos-arm64")
    if art is None:
        raise ValueError("Homebrew formula requires the macos-arm64 release artifact")
    return (
        f"# Generated from verified TensorFold v{manifest.version} release checksums.\n"
        "class Tensorfold < Formula\n"
        '  desc "Native TensorFold inference server for Apple Silicon"\n'
        f'  homepage "{HOMEPAGE_URL}"\n'
        f'  url "{art.url}"\n'
        f'  version "{manifest.version}"\n'
        f'  sha256 "{art.sha256}"\n'
        '  license "Apache-2.0"\n'
        "\n"
        "  depends_on arch: :arm64\n"
        "  depends_on macos: :ventura\n"
        "\n"
        "  def install\n"
        '    libexec.install Dir["*"]\n'
        '    bin.install_symlink libexec/"bin/tensorfold-native" => "tensorfold-native"\n'
        '    bin.install_symlink libexec/"bin/tensorfold-native" => "tensorfold"\n'
        '    bin.install_symlink libexec/"bin/tensorfold-dsv41" => "tensorfold-dsv41" if (libexec/"bin/tensorfold-dsv41").exist?\n'
        "  end\n"
        "\n"
        "  def caveats\n"
        "    <<~EOS\n"
        "      To pick a model that fits this Mac, pull it, start the local server and verify the first reply:\n"
        "        tensorfold start --check\n"
        "    EOS\n"
        "  end\n"
        "\n"
        "  test do\n"
        '    assert_equal "tensorfold-native #{version}", shell_output("#{bin}/tensorfold-native --version").strip\n'
        '    assert_match "serve MODEL", shell_output("#{bin}/tensorfold-native --help")\n'
        '    assert_equal "tensorfold-native #{version}", shell_output("#{bin}/tensorfold-dsv41 --version").strip if (bin/"tensorfold-dsv41").exist?\n'
        "  end\n"
        "end\n"
    )


def render_winget_manifests(manifest: ReleaseManifest) -> dict[str, str]:
    """Render Winget 1.6.0 manifests for the shipped Windows Vulkan standalone archive."""
    art = manifest.artifacts.get("windows-x86_64-vulkan")
    if art is None:
        raise ValueError("Winget manifests require the windows-x86_64-vulkan release artifact")
    ver = manifest.version
    rel_exe = rf"tensorfold-{ver}-windows-x86_64-vulkan\bin\vulkan_tf.exe"
    version_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json\n"
        "PackageIdentifier: AshHart.TensorFold\n"
        f"PackageVersion: {ver}\n"
        "DefaultLocale: en-US\n"
        "ManifestType: version\n"
        "ManifestVersion: 1.6.0\n"
    )
    installer_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json\n"
        "PackageIdentifier: AshHart.TensorFold\n"
        f"PackageVersion: {ver}\n"
        "InstallerType: zip\n"
        "NestedInstallerType: portable\n"
        "NestedInstallerFiles:\n"
        f"  - RelativeFilePath: {rel_exe}\n"
        "    PortableCommandAlias: vulkan_tf\n"
        "Installers:\n"
        "  - Architecture: x64\n"
        f"    InstallerUrl: {art.url}\n"
        f"    InstallerSha256: {art.sha256.upper()}\n"
        "ManifestType: installer\n"
        "ManifestVersion: 1.6.0\n"
    )
    locale_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json\n"
        "PackageIdentifier: AshHart.TensorFold\n"
        f"PackageVersion: {ver}\n"
        "PackageLocale: en-US\n"
        "Publisher: AshHart\n"
        f"PublisherUrl: {HOMEPAGE_URL}\n"
        "PackageName: TensorFold Vulkan Standalone\n"
        f"PackageUrl: {HOMEPAGE_URL}\n"
        "License: Apache-2.0\n"
        f"LicenseUrl: {HOMEPAGE_URL}/blob/main/LICENSE\n"
        "ShortDescription: Native Vulkan inference executable from the TensorFold standalone release.\n"
        "Description: Portable Windows x64 Vulkan release archive shipping bin/vulkan_tf.exe and pinned assets.\n"
        "Moniker: vulkan_tf\n"
        "Tags:\n"
        "  - ai\n"
        "  - inference\n"
        "  - llm\n"
        "  - vulkan\n"
        "ManifestType: defaultLocale\n"
        "ManifestVersion: 1.6.0\n"
    )
    return {
        "AshHart.TensorFold.yaml": version_yaml,
        "AshHart.TensorFold.installer.yaml": installer_yaml,
        "AshHart.TensorFold.locale.en-US.yaml": locale_yaml,
    }


def render_deb_controls(manifest: ReleaseManifest) -> dict[str, str]:
    """Render Debian control files for shipped Linux x86_64 and aarch64 release archives."""
    outputs: dict[str, str] = {}
    for platform in ("linux-x86_64", "linux-aarch64"):
        art = manifest.artifacts.get(platform)
        if art is None:
            continue
        deb_arch = SHIPPED_PLATFORMS[platform].deb_arch
        assert deb_arch is not None
        size_line = f"Installed-Size: {max(1, (art.size_bytes + 1023) // 1024)}\n" if art.size_bytes else ""
        outputs[f"deb/{platform}/DEBIAN/control"] = (
            "Package: tensorfold\n"
            f"Version: {manifest.version}\n"
            "Section: utils\n"
            "Priority: optional\n"
            f"Architecture: {deb_arch}\n"
            "Depends: libc6 (>= 2.28)\n"
            f"{size_line}"
            f"Maintainer: {MAINTAINER}\n"
            f"Homepage: {HOMEPAGE_URL}\n"
            f"X-TensorFold-Source-Archive: {art.filename}\n"
            f"X-TensorFold-Source-Url: {art.url}\n"
            f"X-TensorFold-Source-Sha256: {art.sha256}\n"
            "Description: Native TensorFold inference server for Linux\n"
            " Installs /opt/tensorfold from the verified release archive and exposes\n"
            " /usr/bin/tensorfold-native and /usr/bin/tensorfold symlinks.\n"
        )
    if not outputs:
        raise ValueError("Debian control rendering requires at least one Linux release artifact")
    return outputs


def render_rpm_spec(manifest: ReleaseManifest) -> str:
    """Render an RPM spec supporting shipped Linux x86_64 and aarch64 release archives."""
    x64 = manifest.artifacts.get("linux-x86_64")
    arm64 = manifest.artifacts.get("linux-aarch64")
    if x64 is None and arm64 is None:
        raise ValueError("RPM spec rendering requires at least one Linux release artifact")
    arches = [a for a, art in (("x86_64", x64), ("aarch64", arm64)) if art is not None]
    arch_blocks: list[str] = []
    if x64 is not None:
        arch_blocks.append(
            "%ifarch x86_64\n"
            "%global tf_platform linux-x86_64\n"
            f"%global tf_sha256 {x64.sha256}\n"
            f"Source0:        {HOMEPAGE_URL}/releases/download/v%{{version}}/tensorfold-%{{version}}-linux-x86_64.tar.gz\n"
            "%endif\n"
        )
    if arm64 is not None:
        arch_blocks.append(
            "%ifarch aarch64\n"
            "%global tf_platform linux-aarch64\n"
            f"%global tf_sha256 {arm64.sha256}\n"
            f"Source0:        {HOMEPAGE_URL}/releases/download/v%{{version}}/tensorfold-%{{version}}-linux-aarch64.tar.gz\n"
            "%endif\n"
        )
    return (
        "Name:           tensorfold\n"
        f"Version:        {manifest.version}\n"
        "Release:        1%{?dist}\n"
        "Summary:        Native TensorFold inference server for Linux\n"
        "License:        Apache-2.0\n"
        f"URL:            {HOMEPAGE_URL}\n"
        f"ExclusiveArch:  {' '.join(arches)}\n"
        "Requires:       glibc >= 2.28\n"
        "AutoReqProv:    no\n"
        "\n"
        + "".join(arch_blocks)
        + "\n"
        "%description\n"
        "Native TensorFold inference server packaged from the verified release archive.\n"
        "\n"
        "%prep\n"
        "printf '%s  %s\\n' \"%{tf_sha256}\" \"%{SOURCE0}\" | sha256sum -c -\n"
        "rm -rf %{_builddir}/tensorfold-%{version}-%{tf_platform}\n"
        "tar -xzf %{SOURCE0} -C %{_builddir}\n"
        "cd %{_builddir}/tensorfold-%{version}-%{tf_platform} && sha256sum --quiet -c SHA256SUMS\n"
        "\n"
        "%install\n"
        "install -d %{buildroot}/opt/tensorfold %{buildroot}%{_bindir}\n"
        "cp -a %{_builddir}/tensorfold-%{version}-%{tf_platform}/. %{buildroot}/opt/tensorfold/\n"
        "ln -s /opt/tensorfold/bin/tensorfold-native %{buildroot}%{_bindir}/tensorfold-native\n"
        "ln -s /opt/tensorfold/bin/tensorfold-native %{buildroot}%{_bindir}/tensorfold\n"
        ": > %{_builddir}/tensorfold-extra.files\n"
        "if [ -x %{buildroot}/opt/tensorfold/bin/tensorfold-dsv41 ]; then\n"
        "  ln -s /opt/tensorfold/bin/tensorfold-dsv41 %{buildroot}%{_bindir}/tensorfold-dsv41\n"
        "  printf '%s\\n' '%{_bindir}/tensorfold-dsv41' >> %{_builddir}/tensorfold-extra.files\n"
        "fi\n"
        "\n"
        "%files -f %{_builddir}/tensorfold-extra.files\n"
        "/opt/tensorfold\n"
        "%{_bindir}/tensorfold-native\n"
        "%{_bindir}/tensorfold\n"
    )


def render_all(manifest: ReleaseManifest, targets: Sequence[str] = ALLOWED_TARGETS) -> dict[str, str]:
    """Render requested distribution targets into a map of safe relative output paths."""
    selected = tuple(targets)
    if not selected:
        raise ValueError("At least one packaging target must be requested")
    unknown = [item for item in selected if item not in ALLOWED_TARGETS]
    if unknown:
        raise ValueError(f"Unknown packaging target(s): {', '.join(unknown)}")
    files: dict[str, str] = {}
    if "homebrew" in selected:
        files["homebrew/tensorfold.rb"] = render_homebrew_formula(manifest)
    if "winget" in selected:
        prefix = f"winget/manifests/a/AshHart/TensorFold/{manifest.version}"
        for name, content in render_winget_manifests(manifest).items():
            files[f"{prefix}/{name}"] = content
    if "deb" in selected:
        files.update(render_deb_controls(manifest))
    if "rpm" in selected:
        files["rpm/tensorfold.spec"] = render_rpm_spec(manifest)
    return files


def _validate_relative_output_path(rel_path: str) -> tuple[str, ...]:
    """Ensure a rendered output path is strictly relative without traversal or special chars."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"Invalid relative output path: {rel_path!r}")
    if rel_path.startswith("/") or (len(rel_path) > 1 and rel_path[1] == ":"):
        raise ValueError(f"Absolute output path is forbidden: {rel_path!r}")
    parts = rel_path.split("/")
    for part in parts:
        if part in {"", ".", ".."} or SAFE_SEGMENT_RE.fullmatch(part) is None:
            raise ValueError(f"Unsafe output path segment in {rel_path!r}")
    return tuple(parts)


def safe_write_outputs(rendered: Mapping[str, str], out_dir: Path) -> list[Path]:
    """Write rendered manifests strictly inside out_dir while refusing traversal and symlinks."""
    if out_dir.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    written: list[Path] = []
    for rel_path, content in rendered.items():
        parts = _validate_relative_output_path(rel_path)
        current = out_dir
        for part in parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Refusing symlink directory in output path: {rel_path!r}")
            current.mkdir(exist_ok=True)
        target = current / parts[-1]
        if target.is_symlink():
            raise ValueError(f"Refusing symlink destination in output path: {rel_path!r}")
        resolved = target.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Output path escapes destination directory: {rel_path!r}")
        target.write_text(content, encoding="utf-8", newline="\n")
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint rendering verified release packaging files from a manifest JSON."""
    parser = argparse.ArgumentParser(description="Render verified TensorFold distro manifests.")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to release checksum manifest JSON.")
    parser.add_argument("--out", required=True, type=Path, help="Destination directory for rendered files.")
    parser.add_argument(
        "--targets",
        default=",".join(ALLOWED_TARGETS),
        help="Comma-separated subset of targets: homebrew,winget,deb,rpm.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    targets = [item.strip() for item in args.targets.split(",") if item.strip()]
    if args.manifest.is_symlink() or not args.manifest.is_file():
        print("Error: manifest path must be a regular file", file=sys.stderr)
        return 2
    raw = args.manifest.read_text(encoding="utf-8")
    manifest = parse_manifest_json(raw)
    rendered = render_all(manifest, targets)
    safe_write_outputs(rendered, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
