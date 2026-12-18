"""Focused overlap, type and manifest guard tests for tools/boxq/ek_campaign.py."""
import copy
import math
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
BOXQ_DIR = TESTS_DIR.parent / "boxq"
for path in (str(BOXQ_DIR), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import ek_campaign  # noqa: E402
from ek_fixture import PLAN, PROMPTS, manifest_for, sample  # noqa: E402


class EkCampaignGuardTests(unittest.TestCase):
    def test_peer_evidence_rejects_nan_inverted_spans_bool_streams_and_bool_cache(self):
        p0 = sample(batch=2, stream=0, batches=[[1.0, 0, 3], [5.0, 3, 3]])
        p1_nan = sample(batch=2, stream=1, batches=[[math.nan, 0, 3], [math.nan, 3, 3]])
        errs, overlaps = ek_campaign.peer_evidence([p0, p1_nan])
        self.assertEqual(overlaps[p0["probe"]], 0)
        self.assertTrue(any("overlap" in e for e in errs), errs)

        p1_inv = sample(batch=2, stream=1, batches=[[8.0, 0, 3], [2.0, 3, 3]])
        errs, overlaps = ek_campaign.peer_evidence([p0, p1_inv])
        self.assertEqual(overlaps[p0["probe"]], 0)
        self.assertTrue(any("overlap" in e for e in errs), errs)

        bool_stream = sample(batch=1, stream=False)
        errs, _ = ek_campaign.peer_evidence([bool_stream])
        self.assertTrue(any("missing or duplicate peers" in e for e in errs), errs)

        bool_wanted = sample(batch=True, stream=0)
        errs, _ = ek_campaign.peer_evidence([bool_wanted])
        self.assertTrue(any("missing or duplicate peers" in e for e in errs), errs)

        bool_cold = sample(usage={"completion_tokens": 6, "prompt_tokens": 2,
                                  "prompt_tokens_details": {"cached_tokens": False}})
        errs, _ = ek_campaign.peer_evidence([bool_cold])
        self.assertTrue(any("missing cold control" in e for e in errs), errs)

        bad_usage = sample(usage=["not-a-dict"])
        errs, _ = ek_campaign.peer_evidence([bad_usage])
        self.assertTrue(any("missing cold control" in e for e in errs), errs)

    def test_coverage_rejects_bool_int_confusion_and_malformed_inputs(self):
        rows = [sample()]
        manifest = manifest_for(rows)
        self.assertEqual(ek_campaign.coverage(manifest, rows), [])

        bool_row = copy.deepcopy(rows)
        bool_row[0]["batch"] = True
        errs = ek_campaign.coverage(manifest, bool_row)
        self.assertTrue(any("changed batch" in e for e in errs), errs)

        bool_stream_row = copy.deepcopy(rows)
        bool_stream_row[0]["stream"] = False
        errs = ek_campaign.coverage(manifest, bool_stream_row)
        self.assertTrue(errs)

        unhashable_row = copy.deepcopy(rows)
        unhashable_row[0]["probe"] = ["unhashable"]
        errs = ek_campaign.coverage(manifest, unhashable_row)
        self.assertTrue(errs)

        self.assertTrue(ek_campaign.coverage(["not-a-dict"], rows))

    def test_make_manifest_handles_blank_lines_and_rejects_odd_cell_options(self):
        with_blanks = "\n\n" + PLAN + "\n   \n"
        built = ek_campaign.make_manifest(with_blanks, PROMPTS, 4096)
        self.assertTrue(built["servers"])
        self.assertTrue(built["cells"])

        bad_plan = "SERVER s0 1 4096 none\nCELL s0 batch --label x --context 4096 --draft off --dangling\n"
        with self.assertRaises(ValueError):
            ek_campaign.make_manifest(bad_plan, PROMPTS, 4096)


if __name__ == "__main__":
    unittest.main()
