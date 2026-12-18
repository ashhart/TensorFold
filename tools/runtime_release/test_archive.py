import io
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from archive import package, unpack, verify, verify_inventory


class Archives(unittest.TestCase):
    def archive(self, root, change=None):
        version = "1.2.4"
        name = f"tensorfold-{version}-macos-arm64"
        file = root / f"{name}.tar.gz"
        entries = {"bin/tensorfold-native": b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01fixture",
                   "lib/libtfgrammar.dylib": b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01grammar",
                   "LICENSE": b"license", "NOTICE": b"notice", "THIRD_PARTY_NOTICES.md": b"notices", "VERSION": b"1.2.4\n"}
        if change:
            change(entries)
        with tarfile.open(file, "w:gz") as target:
            for path, body in entries.items():
                member = tarfile.TarInfo(name + "/" + path)
                member.size = len(body)
                target.addfile(member, io.BytesIO(body))
        return file

    def test_repack_is_repeatable_and_independently_verifies_every_original_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.archive(root)
            first = package("1.2.4", root / "tensorfold-1.2.4-macos-arm64.tar.gz", root)
            self.assertEqual(verify("1.2.4", root), first)
            other = root / "other"
            other.mkdir()
            second = package("1.2.4", root / "tensorfold-1.2.4-macos-arm64.tar.gz", other)
            self.assertEqual(first, second)
            metadata = root / "package.json"
            doc = json.loads(metadata.read_text())
            doc["files"][0]["sha256"] = "a" * 64
            metadata.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                verify("1.2.4", root)

    def test_traversal_wrong_platform_missing_grammar_and_host_only_archives_are_refused(self):
        changes = [lambda entries: entries.update({"../escape": b"no"}),
                   lambda entries: entries.update({"bin/tensorfold-native": b"script"}),
                   lambda entries: entries.pop("lib/libtfgrammar.dylib"),
                   lambda entries: entries.update({"HOST-ONLY": b"not qualified"})]
        for change in changes:
            with self.subTest(change=changes.index(change)), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = self.archive(root, change)
                with self.assertRaises(ValueError):
                    package("1.2.4", source, root)
                self.assertFalse((root / "escape").exists())

    def test_signing_host_does_not_require_identical_cross_platform_gzip_compression(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.archive(root)
            doc = package("1.2.4", source, root)
            archive = root / f"{doc['id']}.tar.gz"
            original = archive.read_bytes()
            alternate = gzip.compress(gzip.decompress(original), compresslevel=1, mtime=0)
            self.assertNotEqual(original, alternate)
            archive.write_bytes(alternate)
            doc["sha256"] = hashlib.sha256(alternate).hexdigest()
            doc["bytes"] = len(alternate)
            (root / "package.json").write_text(json.dumps(doc))
            self.assertEqual(verify("1.2.4", root), doc)

    def test_unpack_refuses_file_trailing_slash_nonzero_dir_sparse_and_truncated_gzip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trailing = root / "trailing.tar.gz"
            with tarfile.open(trailing, "w:gz") as target:
                member = tarfile.TarInfo("LICENSE/")
                member.size = 7
                target.addfile(member, io.BytesIO(b"license"))
            with self.assertRaises(ValueError):
                unpack(trailing, root / "out1")

            nonzero_dir = root / "nonzero-dir.tar.gz"
            with tarfile.open(nonzero_dir, "w:gz") as target:
                member = tarfile.TarInfo("bin")
                member.type = tarfile.DIRTYPE
                member.size = 4
                target.addfile(member)
            with self.assertRaises(ValueError):
                unpack(nonzero_dir, root / "out2")

            truncated = root / "truncated.tar.gz"
            raw = self.archive(root).read_bytes()
            truncated.write_bytes(raw[:len(raw) // 2])
            with self.assertRaises(ValueError):
                unpack(truncated, root / "out3")

    def test_verify_refuses_symlink_archive_and_malformed_package_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.archive(root)
            doc = package("1.2.4", source, root)
            archive_path = root / f"{doc['id']}.tar.gz"
            real_copy = root / "real.tar.gz"
            real_copy.write_bytes(archive_path.read_bytes())
            archive_path.unlink()
            os.symlink(real_copy, archive_path)
            with self.assertRaises(ValueError):
                verify("1.2.4", root)

            archive_path.unlink()
            archive_path.write_bytes(real_copy.read_bytes())
            (root / "runtime.tar.gz").write_bytes(real_copy.read_bytes())
            verify_inventory(root)
            (root / "runtime.tar.gz").unlink()
            os.symlink(real_copy, root / "runtime.tar.gz")
            with self.assertRaises(ValueError):
                verify_inventory(root)

            (root / "runtime.tar.gz").unlink()
            (root / "runtime.tar.gz").write_bytes(real_copy.read_bytes())
            for bad in (b"\xff\xfe", b"[]", b"{}", json.dumps({**doc, "bytes": True}).encode(),
                        json.dumps({**doc, "files": ["bad"]}).encode()):
                with self.subTest(bad=bad[:24]):
                    (root / "package.json").write_bytes(bad)
                    with self.assertRaises(ValueError):
                        verify("1.2.4", root)
                    with self.assertRaises(ValueError):
                        verify_inventory(root)

    def test_dsv41_companion_binary_is_preserved_executable_and_checked_as_macho(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.archive(root, lambda entries: entries.update(
                {"bin/tensorfold-dsv41": b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01dsv41"}))
            doc = package("1.2.4", source, root)
            self.assertEqual(verify("1.2.4", root), doc)
            dsv41 = next(record for record in doc["files"] if record["path"] == "bin/tensorfold-dsv41")
            self.assertTrue(dsv41["executable"])
            with tarfile.open(root / f"{doc['id']}.tar.gz", "r:gz") as tar:
                self.assertEqual(tar.getmember("bin/tensorfold-dsv41").mode, 0o755)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bad = self.archive(root, lambda entries: entries.update({"bin/tensorfold-dsv41": b"script"}))
            with self.assertRaises(ValueError):
                package("1.2.4", bad, root)


if __name__ == "__main__":
    unittest.main()
