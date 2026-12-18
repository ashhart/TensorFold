"""Shared-prefix load refuses an in-flight count or item limit that would leave queued items unsent."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "shared_prefix_load.py"


class SharedPrefixLoadBoundsTests(unittest.TestCase):
    def test_unsendable_bounds_are_refused(self):
        item = {"id": 0, "messages": [{"role": "user", "content": "A public fixture."}]}
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.json"
            prompts.write_text(json.dumps({"items": [item, {**item, "id": 1}]}), encoding="utf-8")
            for flag, value in (("--concurrency", "0"), ("--concurrency", "-2"), ("--first", "-1")):
                with self.subTest(flag=flag, value=value):
                    r = subprocess.run([sys.executable, str(TOOL), "http://127.0.0.1:9", "fixture", str(prompts),
                                        flag, value], capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn(flag, r.stderr)
                    self.assertEqual(r.stdout, "")


if __name__ == "__main__":
    unittest.main()
