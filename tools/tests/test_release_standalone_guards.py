"""Regression guards for standalone archive budgets, symlinks, and PE/version checks."""
import contextlib
import importlib.util
import io
import struct
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

STANDALONE_PATH = Path(__file__).resolve().parents[1] / "release" / "standalone.py"
SPEC = importlib.util.spec_from_file_location("standalone_guards_target", STANDALONE_PATH)
standalone = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(standalone)


def _pe_bytes(offset=128):
    data = bytearray(max(256, offset + 32))
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, offset)
    data[offset:offset + 4] = b"PE\0\0"
    struct.pack_into("<H", data, offset + 4, 0x8664)
    struct.pack_into("<H", data, offset + 24, 0x20B)
    return bytes(data)


def _macho_bytes():
    data = bytearray(64)
    data[:4] = b"\xcf\xfa\xed\xfe"
    struct.pack_into("<I", data, 4, 0x100000C)
    return bytes(data)


class ReleaseStandaloneGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_symlink(self, link: Path, target: Path):
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable on this host: {exc}")

    def _build_package(self, platform="windows-x86_64-vulkan"):
        source = self.root / f"src-{platform}"
        source.mkdir()
        for name in standalone.LEGAL:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("fixture: " + name + "\n")
        assets = self.root / f"assets-{platform}"
        assets.mkdir()
        pins = {}
        for name in standalone.PINS:
            raw = ("pin: " + name + "\n").encode()
            (assets / name).write_bytes(raw)
            pins[name] = standalone.digest(raw)
        checker = self.root / f"checker-{platform}"
        checker.write_text("fixture checker\n")
        binary = self.root / f"bin-{platform}"
        binary.write_bytes(_pe_bytes() if platform.startswith("windows") else _macho_bytes())
        out = self.root / f"out-{platform}"
        out.mkdir()
        args = SimpleNamespace(
            version="1.2.3", platform=platform, binary=binary, source=source,
            tokenizer=assets, output=out, path_checker=checker, build_root=self.root,
        )
        ok_run = SimpleNamespace(returncode=0)
        with (
            mock.patch.dict(standalone.PINS, pins, clear=True),
            mock.patch.object(standalone.subprocess, "run", return_value=ok_run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            standalone.package(args)
        ext = standalone.PLATFORMS[platform][2]
        return out / f"tensorfold-1.2.3-{platform}{ext}", pins

    def test_symlink_archive_and_symlink_destination_rejected_without_companion(self):
        archive, pins = self._build_package("macos-arm64-mlx_tf")
        link_dir = self.root / "links"
        link_dir.mkdir()
        linked_archive = link_dir / archive.name
        self._make_symlink(linked_archive, archive)
        with (
            mock.patch.dict(standalone.PINS, pins, clear=True),
            self.assertRaisesRegex(ValueError, "regular release input"),
        ):
            standalone.unpack_checked(
                linked_archive, "1.2.3", "macos-arm64-mlx_tf", self.root / "dest1", companion=False
            )

        dest = self.root / "dest2"
        escape = self.root / "outside"
        escape.mkdir()
        root = dest / "tensorfold-1.2.3-macos-arm64-mlx_tf"
        root.mkdir(parents=True)
        self._make_symlink(root / "VERSION", escape / "pwned")
        with (
            mock.patch.dict(standalone.PINS, pins, clear=True),
            self.assertRaisesRegex(ValueError, "symlink"),
        ):
            standalone.unpack_checked(archive, "1.2.3", "macos-arm64-mlx_tf", dest, companion=False)
        self.assertFalse((escape / "pwned").exists())

    def test_qualify_rejects_symlink_archive_before_resolving(self):
        archive, pins = self._build_package("macos-arm64-mlx_tf")
        link_dir = self.root / "qual-links"
        link_dir.mkdir()
        linked_archive = link_dir / archive.name
        self._make_symlink(linked_archive, archive)
        companion = link_dir / (archive.name + ".sha256")
        companion.write_bytes(archive.with_name(archive.name + ".sha256").read_bytes())
        qual_scratch = self.root / "qual-scratch"
        qual_scratch.mkdir()
        args = SimpleNamespace(archive=linked_archive, version="1.2.3", platform="macos-arm64-mlx_tf")
        with (
            mock.patch.dict(standalone.PINS, pins, clear=True),
            mock.patch.object(standalone.sys, "platform", "darwin"),
            mock.patch.object(standalone.tempfile, "mkdtemp", return_value=str(qual_scratch)),
            mock.patch.object(standalone.subprocess, "run") as run_mock,
            self.assertRaisesRegex(ValueError, "regular release input"),
        ):
            standalone.qualify(args)
        run_mock.assert_not_called()

    def test_members_enforces_budgets_tar_metadata_limits_and_truncated_tar(self):
        archive, pins = self._build_package("windows-x86_64-vulkan")
        with (
            mock.patch.object(standalone, "MAX_TOTAL_BYTES", 64),
            self.assertRaisesRegex(ValueError, "budget"),
        ):
            list(standalone.members(archive, ".zip"))
        with (
            mock.patch.object(standalone, "MAX_MEMBERS", 2),
            self.assertRaisesRegex(ValueError, "too many"),
        ):
            list(standalone.members(archive, ".zip"))

        tar_archive, _ = self._build_package("macos-arm64-mlx_tf")
        with (
            mock.patch.object(tarfile.TarFile, "extractfile", return_value=None),
            self.assertRaisesRegex(ValueError, "unreadable tar member"),
        ):
            list(standalone.members(tar_archive, ".tar.gz"))

        pax_tar = self.root / "pax.tar.gz"
        with tarfile.open(pax_tar, "w:gz", format=tarfile.PAX_FORMAT) as tf:
            ti = tarfile.TarInfo("tensorfold-1.2.3-macos-arm64-mlx_tf/VERSION")
            ti.pax_headers = {"comment": "x" * 65536}
            ti.size = 6
            tf.addfile(ti, io.BytesIO(b"1.2.3\n"))
        with self.assertRaisesRegex(ValueError, "extended tar member"):
            list(standalone.members(pax_tar, ".tar.gz"))

        gnu_tar = self.root / "gnu.tar.gz"
        with tarfile.open(gnu_tar, "w:gz", format=tarfile.GNU_FORMAT) as tf:
            ti = tarfile.TarInfo("tensorfold-1.2.3-macos-arm64-mlx_tf/" + "a" * 160)
            ti.size = 6
            tf.addfile(ti, io.BytesIO(b"1.2.3\n"))
        with self.assertRaisesRegex(ValueError, "extended tar member"):
            list(standalone.members(gnu_tar, ".tar.gz"))

        bomb_tar = self.root / "bomb.tar.gz"
        with tarfile.open(bomb_tar, "w:gz", format=tarfile.USTAR_FORMAT) as tf:
            ti = tarfile.TarInfo("tensorfold-1.2.3-macos-arm64-mlx_tf/VERSION")
            payload = b"x" * 4096
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
        with (
            mock.patch.object(standalone, "MAX_TOTAL_BYTES", 2048),
            mock.patch.object(standalone, "MAX_TAR_OVERHEAD_BYTES", 512),
            self.assertRaisesRegex(ValueError, "budget"),
        ):
            list(standalone.members(bomb_tar, ".tar.gz"))

        fake_item = tarfile.TarInfo("tensorfold-1.2.3-macos-arm64-mlx_tf/VERSION")
        fake_item.size = 10
        fake_tar = mock.MagicMock()
        fake_tar.__enter__.return_value = fake_tar
        fake_tar.__iter__.return_value = iter([fake_item])
        fake_tar.extractfile.return_value = io.BytesIO(b"123")
        with (
            mock.patch.object(standalone.tarfile, "open", return_value=fake_tar),
            self.assertRaisesRegex(ValueError, "size mismatch"),
        ):
            list(standalone.members(tar_archive, ".tar.gz"))
        self.assertTrue(pins)

    def test_control_char_member_names_overlapping_pe_header_and_non_str_version_rejected(self):
        with self.assertRaisesRegex(ValueError, "MAJOR.MINOR.PATCH"):
            standalone.valid_version(123)
        with self.assertRaisesRegex(ValueError, "PE header"):
            standalone.binary_shape(_pe_bytes(offset=4), "windows-x86_64-vulkan")

        bad_zip = self.root / "tensorfold-1.2.3-windows-x86_64-vulkan.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("tensorfold-1.2.3-windows-x86_64-vulkan/bad\nname", b"x")
        with self.assertRaisesRegex(ValueError, "unexpected archive member"):
            standalone.unpack_checked(
                bad_zip, "1.2.3", "windows-x86_64-vulkan", self.root / "ctl", companion=False
            )

    def test_symlink_output_directory_rejected_by_package(self):
        real_out = self.root / "real-out"
        real_out.mkdir()
        link_out = self.root / "link-out"
        self._make_symlink(link_out, real_out)
        args = SimpleNamespace(
            version="1.2.3", platform="windows-x86_64-vulkan", binary=self.root / "b",
            source=self.root / "s", tokenizer=self.root / "t", output=link_out,
            path_checker=self.root / "c", build_root=self.root,
        )
        with self.assertRaisesRegex(ValueError, "symlink output"):
            standalone.package(args)


if __name__ == "__main__":
    unittest.main()
