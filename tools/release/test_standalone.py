#!/usr/bin/env python3
"""Host fixtures qualify archive structure; executable and device qualification run on their target OS."""
import argparse
import contextlib
import io
import hashlib
import importlib.util
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

spec = importlib.util.spec_from_file_location("standalone", Path(__file__).with_name("standalone.py"))
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--path-checker", type=Path)
parser.add_argument("--legacy-script", type=Path)
parser.add_argument("--version-fixture", type=Path)
options, remaining = parser.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]


def executable(platform):
    data = bytearray(256)
    if platform.startswith("windows"):
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 128)
        data[128:132] = b"PE\0\0"
        struct.pack_into("<H", data, 132, 0x8664)
        struct.pack_into("<H", data, 152, 0x20B)
    else:
        data[:4] = b"\xcf\xfa\xed\xfe"
        struct.pack_into("<I", data, 4, 0x100000C)
    return bytes(data)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="standalone-host-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        for name in release.LEGAL:
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("synthetic legal fixture: " + name + "\n")
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.pins = {}
        for name in release.PINS:
            data = ("synthetic pinned tokenizer fixture: " + name + "\n").encode()
            (self.assets / name).write_bytes(data)
            self.pins[name] = release.digest(data)
        self.output = self.root / "archives"
        self.output.mkdir()
        self.checker = options.path_checker
        if self.checker is None:
            self.checker = self.root / "checker"
            self.checker.write_text("#!/bin/sh\nexit 0\n")
            self.checker.chmod(0o755)
        self.checker = self.checker.resolve()
        self.binary = self.root / "input"

    def args(self, platform):
        self.binary.write_bytes(executable(platform))
        return SimpleNamespace(version="1.3.10", platform=platform, binary=self.binary, source=self.source,
                               tokenizer=self.assets, output=self.output, path_checker=self.checker, build_root=ROOT)

    def pack(self, platform):
        args = self.args(platform)
        if options.legacy_script:
            runtime = self.source / "RUNTIME.md"
            runtime.write_text("synthetic runtime fixture\n")
            subprocess.run(["sh", str(options.legacy_script.resolve()), args.version, platform, str(args.binary),
                            str(self.source / "LICENSE"), str(self.source / "NOTICE"), str(runtime),
                            str(self.source / "LICENSES"), str(self.source / "THIRD_PARTY_NOTICES.md"), str(self.output),
                            "--path-checker=" + str(self.checker), "--build-root=" + str(ROOT)], check=True)
        else:
            with mock.patch.dict(release.PINS, self.pins, clear=True), contextlib.redirect_stdout(io.StringIO()):
                release.package(args)
        return self.output / (f"tensorfold-{args.version}-{platform}" + release.PLATFORMS[platform][2])

    def unpack(self, archive, platform, suffix="unpacked"):
        with mock.patch.dict(release.PINS, self.pins, clear=True):
            return release.unpack_checked(archive, "1.3.10", platform, self.root / suffix)

    def test_required_layout_and_checksums(self):
        for platform, (_, binary, _) in release.PLATFORMS.items():
            with self.subTest(platform=platform):
                archive = self.pack(platform)
                self.assertTrue(archive.is_file(), "standalone archive format is missing")
                root, _, actual = self.unpack(archive, platform, platform)
                self.assertEqual(binary, actual)
                self.assertEqual((root / "VERSION").read_bytes(), b"1.3.10\n")
                self.assertEqual((root / binary).read_bytes(), executable(platform))
                self.assertFalse((root / "bin/tensorfold-native").exists())
                for name in self.pins:
                    self.assertEqual((root / release.TOKENIZER / name).read_bytes(), (self.assets / name).read_bytes())

    def test_reproducible_and_rerun_drops_stale_files(self):
        for platform in release.PLATFORMS:
            archive = self.pack(platform)
            before = archive.read_bytes()
            self.assertEqual(before, self.pack(platform).read_bytes())
            (self.source / "LICENSES/extra.txt").write_text("extra\n")
            self.pack(platform)
            (self.source / "LICENSES/extra.txt").unlink()
            self.assertEqual(before, self.pack(platform).read_bytes())

    def test_production_tokenizer_pins_refuse_fixture_assets(self):
        native = (ROOT / "tools/release/package.sh").read_text()
        if "qwen4_tokenizer=" in native:
            for name, digest in release.PINS.items():
                self.assertIn(name + ") expected=" + digest, native)
        args = self.args("windows-x86_64-vulkan")
        with self.assertRaisesRegex(ValueError, "checksum"):
            release.package(args)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_absent_tokenizer_or_legal_files_do_not_replace_output(self):
        platform = "windows-x86_64-vulkan"
        archive = self.pack(platform)
        before = archive.read_bytes()
        args = self.args(platform)
        for path in (self.assets / "LICENSE.qwen-tokenizer", self.source / "LICENSE"):
            data = path.read_bytes()
            path.unlink()
            try:
                with mock.patch.dict(release.PINS, self.pins, clear=True), self.assertRaises(ValueError):
                    release.package(args)
                self.assertEqual(before, archive.read_bytes())
            finally:
                path.write_bytes(data)

    def test_symlink_inputs_are_rejected(self):
        args = self.args("windows-x86_64-vulkan")
        target = self.assets / "LICENSE.qwen-tokenizer"
        content = target.read_bytes()
        target.unlink()
        original = self.root / "license"
        original.write_bytes(content)
        target.symlink_to(original)
        with mock.patch.dict(release.PINS, self.pins, clear=True), self.assertRaisesRegex(ValueError, "regular"):
            release.package(args)

    def test_windows_text_newlines_cannot_change_release_bytes(self):
        platform = "windows-x86_64-vulkan"
        canonical = self.pack(platform).read_bytes()
        def windows_text(path, text, *args, **kwargs):
            return path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        with mock.patch.object(Path, "write_text", windows_text):
            self.assertEqual(canonical, self.pack(platform).read_bytes())

    @unittest.skipUnless(sys.platform.startswith("linux"), "legacy package.sh fixture runs on Linux")
    def test_legacy_package_hashes_nested_manifests(self):
        args = self.args("macos-arm64-mlx_tf")
        runtime = self.source / "RUNTIME.md"
        runtime.write_text("synthetic runtime fixture\n")
        overlay = self.root / "overlay"
        (overlay / "nested").mkdir(parents=True)
        (overlay / "nested" / "SHA256SUMS").write_text("nested manifest\n")
        (overlay / "SHA256SUMS").write_text("root overlay manifest\n")
        subprocess.run([
            "sh", str(ROOT / "tools/release/package.sh"), args.version, args.platform, str(args.binary),
            str(self.source / "LICENSE"), str(self.source / "NOTICE"), str(runtime),
            str(self.source / "LICENSES"), str(self.source / "THIRD_PARTY_NOTICES.md"), str(self.output),
            "--path-checker=" + str(self.checker), "--build-root=" + str(ROOT), "--overlay=" + str(overlay),
        ], check=True, capture_output=True, text=True)
        archive = self.output / "tensorfold-1.3.10-macos-arm64-mlx_tf.tar.gz"
        with tarfile.open(archive, "r:gz") as source:
            manifest = source.extractfile("tensorfold-1.3.10-macos-arm64-mlx_tf/SHA256SUMS")
            assert manifest is not None
            sums = manifest.read().decode()
        self.assertIn("./nested/SHA256SUMS", sums)
        self.assertNotIn("./SHA256SUMS\n", sums)

    def test_archive_size_is_checked_before_reading(self):
        archive = self.pack("windows-x86_64-vulkan")
        with mock.patch.object(release, "MAX_TOTAL_BYTES", 1), mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("archive was read before its size check")) as read:
            with self.assertRaisesRegex(ValueError, "size budget"):
                release.unpack_checked(archive, "1.3.10", "windows-x86_64-vulkan", self.root / "too-large", companion=False)
        read.assert_not_called()

    def test_archive_and_internal_checksum_controls(self):
        platform = "windows-x86_64-vulkan"
        archive = self.pack(platform)
        clean = archive.read_bytes()
        archive.write_bytes(clean + b"changed")
        with self.assertRaisesRegex(ValueError, "companion"):
            self.unpack(archive, platform)
        archive.write_bytes(clean)
        with zipfile.ZipFile(archive) as source:
            files = {item.filename: source.read(item) for item in source.infolist()}
        binary = next(name for name in files if name.endswith(".exe"))
        files[binary] += b"changed"
        with zipfile.ZipFile(archive, "w") as output:
            for name, data in files.items():
                output.writestr(name, data)
        archive.with_name(archive.name + ".sha256").write_text(release.digest(archive.read_bytes()) + "  " + archive.name + "\n")
        with self.assertRaisesRegex(ValueError, "internal checksum mismatch"):
            self.unpack(archive, platform)

    def test_wrong_binary_architecture_or_version_is_refused(self):
        for platform in release.PLATFORMS:
            args = self.args(platform)
            self.binary.write_bytes(b"wrong architecture")
            with self.assertRaises(ValueError):
                release.package(args)
        for version in ("v1.3.10", "1.3", "01.3.10", "1.3.10-rc1", "4294967296.1.0"):
            with self.assertRaises(ValueError):
                release.valid_version(version)

    def test_qualify_checks_empty_cwd_version_and_help(self):
        platform = "windows-x86_64-vulkan"
        archive = self.pack(platform)
        calls = []
        def run(command, **kwargs):
            self.assertEqual(list(kwargs["cwd"].iterdir()), [])
            self.assertTrue(Path(kwargs["env"]["HOME"]).is_dir())
            calls.append(command[-1])
            return SimpleNamespace(stdout="TensorFold vulkan_tf 1.3.10\n" if command[-1] == "--version" else "vulkan_tf serve MODEL\n", stderr="")
        args = SimpleNamespace(archive=archive, platform=platform, version="1.3.10")
        with mock.patch.dict(release.PINS, self.pins, clear=True), mock.patch.object(release.sys, "platform", "win32"), mock.patch.object(release.subprocess, "run", side_effect=run), mock.patch.object(release.tempfile, "mkdtemp", return_value=str(self.root / "qualify-ok")), contextlib.redirect_stdout(io.StringIO()):
            release.qualify(args)
        self.assertEqual(calls, ["--version", "--help"])
        with mock.patch.dict(release.PINS, self.pins, clear=True), mock.patch.object(release.sys, "platform", "win32"), mock.patch.object(release.subprocess, "run", return_value=SimpleNamespace(stdout="TensorFold vulkan_tf 0.1.0\n", stderr="")), mock.patch.object(release.tempfile, "mkdtemp", return_value=str(self.root / "qualify-bad")):
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                release.qualify(args)

    @unittest.skipUnless(options.version_fixture, "compiled host release entry supplied by the Zig host step")
    def test_actual_host_release_version_and_forwarding(self):
        cwd = self.root / "empty"
        cwd.mkdir()
        for flag, expected in (("--version", "TensorFold vulkan_tf 1.3.10\n"), ("--help", "vulkan_tf serve MODEL\n")):
            run = subprocess.run([str(options.version_fixture.resolve()), flag], cwd=cwd, capture_output=True, text=True, check=True)
            self.assertEqual(run.stdout, expected)

    @unittest.skipUnless(options.path_checker, "real release privacy checker supplied by the Zig host step")
    def test_real_privacy_checker_rejects_builder_path(self):
        args = self.args("windows-x86_64-vulkan")
        (self.source / "NOTICE").write_text(str(ROOT) + "/zig/src/main.zig\n")
        with mock.patch.dict(release.PINS, self.pins, clear=True), self.assertRaises(subprocess.CalledProcessError):
            release.package(args)

    def test_unpack_windows_zip_with_zero_external_attr_preserves_readable_modes(self):
        import os, stat
        platform = "windows-x86_64-vulkan"
        archive = self.pack(platform)
        with zipfile.ZipFile(archive) as source:
            members = [(item.filename, source.read(item)) for item in source.infolist()]
        with zipfile.ZipFile(archive, "w") as output:
            for name, data in members:
                info = zipfile.ZipInfo(name)
                info.external_attr = 0x20
                output.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        archive.with_name(archive.name + ".sha256").write_text(
            release.digest(archive.read_bytes()) + "  " + archive.name + "\n"
        )
        root, _, binary = self.unpack(archive, platform, "dos-zero-mode")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE((root / "VERSION").stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE((root / binary).stat().st_mode), 0o755)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *remaining])
