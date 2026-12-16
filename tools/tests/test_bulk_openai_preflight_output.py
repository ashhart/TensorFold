"""A bulk run refused for its HTTP bounds leaves no output file, so the corrected rerun can start fresh."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bulk_openai import main  # noqa: E402


class BulkOpenAIPreflightOutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name) / "input.jsonl"
        self.output = Path(self.tmp.name) / "output.jsonl"
        row = {"custom_id": "r0", "method": "POST", "url": "/v1/chat/completions",
               "body": {"model": "fixture", "messages": [{"role": "user", "content": "test"}]}}
        self.source.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_rejected_bounds_leave_no_output(self):
        for bad in (["--timeout", "0"], ["--max-response-bytes", "512"]):
            with self.subTest(bad=bad):
                self.assertEqual(main(["http://127.0.0.1:9", str(self.source), str(self.output), *bad]), 2)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
