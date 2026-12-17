"""Regression tests for archive emptiness, duplicate path, size budget, truncation, and input guards."""
import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "release"))
import check_archive


def _make_archive(path: Path, entries):
    with tarfile.open(path, "w:gz") as tar:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind == tarfile.REGTYPE:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.size = 0
                tar.addfile(info)
    return path


class CheckArchiveGuardsTests(unittest.TestCase):
    def test_rejects_empty_archive_and_empty_relative_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = _make_archive(root / "empty.tar.gz", [])
            dot = _make_archive(root / "dot.tar.gz", [("./", b"", tarfile.DIRTYPE)])
            clean = _make_archive(
                root / "clean.tar.gz",
                [("pkg/", b"", tarfile.DIRTYPE), ("pkg/file.txt", b"ok\n", tarfile.REGTYPE)],
            )
            with mock.patch.object(check_archive, "scan"):
                check_archive.check("/bin/true", "/build", clean)
                for bad in (empty, dot):
                    with self.subTest(bad=bad.name), self.assertRaises(ValueError):
                        check_archive.check("/bin/true", "/build", bad)

    def test_rejects_duplicate_normalized_member_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dup = _make_archive(
                root / "dup.tar.gz",
                [
                    ("pkg/app.txt", b"first\n", tarfile.REGTYPE),
                    ("./pkg/app.txt", b"second\n", tarfile.REGTYPE),
                ],
            )
            with mock.patch.object(check_archive, "scan"), self.assertRaises(ValueError):
                check_archive.check("/bin/true", "/build", dup)

    def test_rejects_symlink_archive_and_invalid_checker_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = _make_archive(root / "clean.tar.gz", [("pkg/a.txt", b"ok\n", tarfile.REGTYPE)])
            link = root / "link.tar.gz"
            link.symlink_to(clean)
            with mock.patch.object(check_archive, "scan") as scan_mock:
                with self.assertRaises(ValueError):
                    check_archive.check("/bin/true", "/build", link)
                for checker, build_root in (("", "/build"), ("/bin/true", ""), ("bad\0", "/build")):
                    with self.subTest(checker=checker, build_root=build_root), self.assertRaises(ValueError):
                        check_archive.check(checker, build_root, clean)
                scan_mock.assert_not_called()

    def test_rejects_total_size_budget_overflow_truncation_and_unreadable_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            two = _make_archive(
                root / "two.tar.gz",
                [
                    ("pkg/a.bin", b"a" * 6, tarfile.REGTYPE),
                    ("pkg/b.bin", b"b" * 6, tarfile.REGTYPE),
                ],
            )
            with (
                mock.patch.object(check_archive, "scan"),
                mock.patch.object(check_archive, "MAX_TOTAL_BYTES", 10),
                self.assertRaises(ValueError),
            ):
                check_archive.check("/bin/true", "/build", two)

            # Truncated stream or None from extractfile must raise ValueError cleanly.
            clean = _make_archive(root / "one.tar.gz", [("pkg/a.bin", b"1234567890", tarfile.REGTYPE)])
            for fake_stream in (io.BytesIO(b"1234"), None):
                fake_member = tarfile.TarInfo("pkg/a.bin")
                fake_member.size = 10
                fake_tar = mock.MagicMock()
                fake_tar.pax_headers = {}
                fake_tar.getmembers.return_value = [fake_member]
                fake_tar.extractfile.return_value = fake_stream
                fake_tar.__enter__.return_value = fake_tar
                fake_tar.__exit__.return_value = False
                with (
                    self.subTest(stream=fake_stream),
                    mock.patch.object(check_archive.tarfile, "open", return_value=fake_tar),
                    mock.patch.object(check_archive, "scan"),
                    self.assertRaises(ValueError),
                ):
                    check_archive.check("/bin/true", "/build", clean)


if __name__ == "__main__":
    unittest.main()
