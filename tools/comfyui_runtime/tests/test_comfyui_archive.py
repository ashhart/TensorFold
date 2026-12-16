import gzip
import hashlib
import io
import lzma
import stat
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tf_installer import archive
from tf_installer.pins import InstallError


def build_tar_bytes(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for name, data, kind, mode, pax in entries:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.mode = mode
            if pax:
                info.pax_headers = pax
            if kind == tarfile.DIRTYPE:
                info.size = 0
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_valid_engine_dir(root, version="1.0.0"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "bin").mkdir(exist_ok=True)
    files = {
        "bin/tensorfold-native": b"#!/bin/sh\nexit 0\n",
        "VERSION": (version + "\n").encode("ascii"),
        "LICENSE": b"MIT\n",
        "NOTICE": b"Notice\n",
        "THIRD_PARTY_NOTICES.md": b"Third party\n",
        "RUNTIME.md": b"Runtime\n",
    }
    lines = []
    for rel, content in sorted(files.items()):
        target = root / rel
        target.write_bytes(content)
        if rel == "bin/tensorfold-native":
            target.chmod(0o755)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return set(files) | {"SHA256SUMS"}


class ArchiveGuardTests(unittest.TestCase):
    def test_valid_extract_and_verify_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_path = root / "pkg.tar.gz"
            tar_path.write_bytes(build_tar_bytes([
                ("engine/", b"", tarfile.DIRTYPE, 0o755, None),
                ("engine/bin/", b"", tarfile.DIRTYPE, 0o755, None),
                ("engine/bin/tensorfold-native", b"#!/bin/sh\n", tarfile.REGTYPE, 0o755, None),
            ]))
            extracted, files = archive.extract_archive(tar_path, root / "out", "engine")
            self.assertEqual(files, {"bin/tensorfold-native"})
            self.assertTrue((extracted / "bin/tensorfold-native").stat().st_mode & stat.S_IXUSR)

    def test_corrupt_gzip_stream_raises_install_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                info = tarfile.TarInfo("engine/big.bin")
                payload = b"".join(hashlib.sha256(i.to_bytes(4, "little")).digest() for i in range(4096))
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            gz_bytes = bytearray(gzip.compress(buf.getvalue()))
            gz_bytes[len(gz_bytes) // 2] ^= 0xFF
            tar_path = root / "corrupt.tar.gz"
            tar_path.write_bytes(bytes(gz_bytes))
            with self.assertRaises(InstallError):
                archive.extract_archive(tar_path, root / "out", "engine")

    def test_pax_sparse_header_is_refused(self):
        cases = (
            ("v1_0", {"GNU.sparse.major": "1", "GNU.sparse.minor": "0"}),
            ("realsize_bad_int", {"GNU.sparse.realsize": "not-a-number"}),
            ("realsize_int", {"GNU.sparse.realsize": "123"}),
            ("v0_0_bad_int", {"GNU.sparse.size": "not-a-number"}),
            ("v0_1_bad_map", {"GNU.sparse.map": "not-a-number"}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, pax in cases:
                tar_path = root / f"sparse-{label}.tar.gz"
                tar_path.write_bytes(build_tar_bytes([
                    ("engine/", b"", tarfile.DIRTYPE, 0o755, None),
                    ("engine/file.bin", b"abc", tarfile.REGTYPE, 0o644, pax),
                ]))
                with self.subTest(label=label), self.assertRaises(InstallError):
                    archive.extract_archive(tar_path, root / f"out-{label}", "engine")

    def test_corrupt_xz_and_bad_max_bytes_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buf = io.BytesIO()
            payload = b"".join(hashlib.sha256(i.to_bytes(4, "little")).digest() for i in range(4096))
            with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                info = tarfile.TarInfo("engine/big.bin")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            xz_bytes = bytearray(lzma.compress(buf.getvalue()))
            xz_bytes[len(xz_bytes) // 2] ^= 0xFF
            xz_path = root / "corrupt.tar.xz"
            xz_path.write_bytes(bytes(xz_bytes))
            with self.assertRaises(InstallError):
                archive.extract_archive(xz_path, root / "out_xz", "engine")
            good_tar = root / "good.tar.gz"
            good_tar.write_bytes(build_tar_bytes([
                ("engine/", b"", tarfile.DIRTYPE, 0o755, None),
                ("engine/a.txt", b"x", tarfile.REGTYPE, 0o644, None),
            ]))
            for bad_limit in (0, -1, True, False, "100"):
                with self.subTest(bad_limit=bad_limit), self.assertRaises(InstallError):
                    archive.extract_archive(good_tar, root / f"out-{bad_limit}", "engine", max_bytes=bad_limit)

    def test_verify_hash_and_parse_sums_wrap_invalid_types_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "sample.bin"
            sample.write_bytes(b"hello")
            for bad_expected in (None, 123, []):
                with self.subTest(bad_expected=bad_expected), self.assertRaises(InstallError):
                    archive.verify_hash(sample, bad_expected)
            with self.assertRaises(InstallError):
                archive.verify_hash(root / "missing.bin", "a" * 64)
            for bad_text in (None, 123, b"abc"):
                with self.subTest(bad_text=bad_text), self.assertRaises(InstallError):
                    archive.parse_sums(bad_text)

    def test_verify_engine_wraps_decode_and_version_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "eng1"
            files = make_valid_engine_dir(root)
            archive.verify_engine(root, files, "1.0.0")
            for bad_ver in (None, "", "  ", 123):
                with self.subTest(bad_ver=bad_ver), self.assertRaises(InstallError):
                    archive.verify_engine(root, files, bad_ver)
            (root / "SHA256SUMS").write_bytes(b"\xff\xfeinvalid")
            with self.assertRaises(InstallError):
                archive.verify_engine(root, files, "1.0.0")

            root2 = Path(tmp) / "eng2"
            files2 = make_valid_engine_dir(root2)
            bad_version = b"\xff\xfe\n"
            (root2 / "VERSION").write_bytes(bad_version)
            lines = []
            for rel in sorted(files2 - {"SHA256SUMS"}):
                lines.append(f"{archive.file_hash(root2 / rel)}  {rel}")
            (root2 / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(InstallError):
                archive.verify_engine(root2, files2, "1.0.0")


if __name__ == "__main__":
    unittest.main()
