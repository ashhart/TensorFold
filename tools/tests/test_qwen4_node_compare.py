"""CLI contracts for exact saved-node comparisons, including false-green controls."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "qwen4_node_compare.py"


class NodeCompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a, self.b = self.root / "a", self.root / "b"
        for directory in (self.a, self.b):
            directory.mkdir()
            self.write(directory)

    def write(self, directory, kind="bf16", data=None, **changes):
        data = struct.pack("<HH", 0x3F80, 0x4000) if data is None else data
        entry = dict(name="layer.0", first=0, rows=1, width=2, kind=kind, file="0000.bin")
        entry.update(changes)
        (directory / "0000.bin").write_bytes(data)
        (directory / "manifest.json").write_text(json.dumps([entry]))

    def run_compare(self, expected, *args):
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.a), str(self.b), *args],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def test_equal_and_bit_difference(self):
        self.run_compare(0)
        self.write(self.b, data=struct.pack("<HH", 0x3F81, 0x4000))
        self.assertIn("FIRST", self.run_compare(1).stdout)

    def test_signed_zero_and_nan_payloads_are_exact(self):
        for left, right in ((0, 0x8000), (0x7FC1, 0x7FC2)):
            with self.subTest(left=left):
                self.write(self.a, data=struct.pack("<HH", left, 0))
                self.write(self.b, data=struct.pack("<HH", right, 0))
                self.run_compare(1)

    def test_f32_and_integer_bytes(self):
        for kind, fmt, values in (("f32", "<II", (0x3F800000, 0x40000000)),
                                  ("i32", "<ii", (-7, 9))):
            with self.subTest(kind=kind):
                self.write(self.a, kind, struct.pack(fmt, *values))
                self.write(self.b, kind, struct.pack(fmt, *values))
                self.run_compare(0, "--all", "--examples", "0")
                self.write(self.b, kind, struct.pack(fmt, values[0], values[1] + 1))
                self.run_compare(1)

    def test_manifest_difference_cannot_pass(self):
        for changes in (dict(name="other"), dict(first=1), dict(rows=2, width=1)):
            with self.subTest(changes=changes):
                self.write(self.b, **changes)
                self.run_compare(1)

    def test_missing_node_cannot_pass(self):
        entries = json.loads((self.b / "manifest.json").read_text())
        entries.append(dict(entries[0], name="extra"))
        (self.b / "manifest.json").write_text(json.dumps(entries))
        self.run_compare(1)

    def test_empty_manifest_is_not_evidence(self):
        for directory in (self.a, self.b):
            (directory / "manifest.json").write_text("[]")
        self.run_compare(2)

    def test_truncated_and_oversized_nodes_are_invalid(self):
        for data in (b"\0", b"\0" * 6):
            with self.subTest(size=len(data)):
                self.write(self.b, data=data)
                self.run_compare(2)

    def test_bad_metadata_is_invalid(self):
        for changes in (dict(kind="unknown"), dict(rows=-1), dict(first=True), dict(width=0)):
            with self.subTest(changes=changes):
                self.write(self.b, **changes)
                self.run_compare(2)

    def test_missing_binary_is_invalid(self):
        (self.b / "0000.bin").unlink()
        self.run_compare(2)

    def test_file_cannot_escape_dump_directory(self):
        outside = self.root / "outside.bin"
        outside.write_bytes(b"\0" * 4)
        self.write(self.b, file="../outside.bin")
        self.run_compare(2)
        self.write(self.b)
        (self.b / "0000.bin").unlink()
        try:
            (self.b / "0000.bin").symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable on this host")
        self.run_compare(2)

    def test_repeated_nodes_pair_in_manifest_order(self):
        for directory in (self.a, self.b):
            entries = json.loads((directory / "manifest.json").read_text())
            entries.append(dict(entries[0], file="0001.bin"))
            (directory / "0001.bin").write_bytes(struct.pack("<HH", 3, 4))
            (directory / "manifest.json").write_text(json.dumps(entries))
        self.run_compare(0)
        (self.b / "0001.bin").write_bytes(struct.pack("<HH", 3, 5))
        self.run_compare(1)

    def test_order_and_bad_options(self):
        self.run_compare(2, "--examples", "-1")
        self.run_compare(2, "--unknown")
        for directory in (self.a, self.b):
            entries = json.loads((directory / "manifest.json").read_text())
            entries.append(dict(entries[0], name="second"))
            if directory == self.b:
                entries.reverse()
            (directory / "manifest.json").write_text(json.dumps(entries))
        self.run_compare(1)


if __name__ == "__main__":
    unittest.main()
