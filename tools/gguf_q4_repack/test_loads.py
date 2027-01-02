"""Exercise the host-load verifier with the published data and deliberately damaged copies."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).with_name("loads.py")
RECEIPT = TOOL.parents[2] / "docs/receipts/gguf-q4-host/gb10.csv"


class LoadReport(unittest.TestCase):
    def setUp(self):
        with RECEIPT.open(newline="") as f:
            self.fields, *self.data = csv.reader(f)

    def verify(self, *options):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([self.fields, *self.data])
            return subprocess.run([sys.executable, str(TOOL), "verify", *options, str(path)],
                                  capture_output=True, text=True, timeout=30)

    def test_published_results(self):
        result = self.verify("--both")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 4)

    def test_single_machine_replay(self):
        self.data = self.data[:32]
        self.assertEqual(self.verify().returncode, 0)
        self.assertIn("missing machine", self.verify("--both").stderr)

    def test_impossible_page_count(self):
        for row in self.data:
            row[self.fields.index("total_pages")] = "1"
            row[self.fields.index("resident_pages")] = "1" if "warm" in row else "0"
        self.assertIn("inconsistent page cache", self.verify().stderr)

    def test_unexpected_column(self):
        self.data[0].append("extra")
        self.assertIn("unexpected CSV row", self.verify().stderr)

    def test_corrupted_weight_digest(self):
        self.data[-1][self.fields.index("output_sha256")] = "0" * 64
        self.assertIn("different model geometry or prepared weights", self.verify().stderr)


if __name__ == "__main__":
    unittest.main()
