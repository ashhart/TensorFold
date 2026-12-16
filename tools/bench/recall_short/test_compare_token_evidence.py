import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import evaluate


class CompareTokenEvidenceTests(unittest.TestCase):
    def reports(self):
        source = evaluate.WORKLOAD.read_bytes()
        cases = [case for case in json.loads(source)["cases"] if case["split"] != "train"]
        rows = [{"id": case["id"], "split": case["split"], "tokens": 2,
                 "token_ids": [7, 8], "finish": "length", "decode_seconds": 1,
                 "delivery_seconds": 1, "end_to_end_seconds": 1, "recall": None} for case in cases]
        return [{"mode": "measure", "arm": arm, "block": 0, "model": "local-model",
                 "workload_sha256": hashlib.sha256(source).hexdigest(),
                 "before": {"ids": 128, "tokenizer": "fixture"}, "rows": copy.deepcopy(rows)}
                for arm in evaluate.ARMS]

    def compare(self, reports):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.json" for i in range(len(reports))]
            for path, report in zip(paths, reports):
                path.write_text(json.dumps(report))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                evaluate.compare(paths)
            return json.loads(output.getvalue())

    def test_valid_evidence_still_establishes_parity(self):
        self.assertIs(self.compare(self.reports())["parity"], True)

    def test_matching_empty_tokens_cannot_establish_parity(self):
        reports = self.reports()
        for report in reports:
            report["rows"][0].update(token_ids=[], tokens=0)
        with self.assertRaisesRegex(ValueError, "token evidence"):
            self.compare(reports)

    def test_matching_inconsistent_or_invalid_tokens_are_rejected(self):
        for ids, count in (([7], 2), ([True, 8], 2), ([-1, 8], 2), ([2 ** 32, 8], 2), ([7.5, 8], 2)):
            with self.subTest(ids=ids, count=count):
                reports = self.reports()
                for report in reports:
                    report["rows"][0].update(token_ids=ids, tokens=count)
                with self.assertRaisesRegex(ValueError, "token evidence"):
                    self.compare(reports)


if __name__ == "__main__":
    unittest.main()
