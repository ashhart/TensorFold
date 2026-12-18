"""bench_trace creates its output only once the client accepts its limits, so a corrected rerun can write it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace
import bench_trace_slo as slo


class RejectedOptionsLeaveNoOutput(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source, self.output, self.identity = root / "in.jsonl", root / "trace.json", root / "identity.json"
        row = {"custom_id": "r0", "method": "POST", "url": "/v1/chat/completions",
               "body": {"model": "fixture", "messages": [{"role": "user", "content": "test"}]}}
        self.source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        self.identity.write_text(json.dumps({k: "fixture" for k in slo.IDENTITY_FIELDS} | {"ranks": 1}),
                                 encoding="utf-8")

    def main(self, *extra):
        return bench_trace.main(["http://127.0.0.1:9", str(self.source), str(self.output),
                                 "--identity", str(self.identity), "--ttft-ms", "500", *extra])

    def test_rejected_client_limits_create_no_output(self):
        for extra in (["--timeout", "0"], ["--max-response-bytes", "10"]):
            with self.subTest(extra=extra):
                self.output.unlink(missing_ok=True)
                self.assertEqual(self.main(*extra), 2)
                self.assertFalse(self.output.exists())

    def test_corrected_rerun_writes_the_trace(self):
        self.assertEqual(self.main("--timeout", "0"), 2)
        self.assertEqual(self.main("--timeout", "5"), 1)
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], "tensorfold.trace.v1")
        self.assertEqual(len(report["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
