"""Regression guards for boxq ek_cells request, barrier, row, stagger, and resume checks."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BOXQ = Path(__file__).resolve().parents[1] / "boxq"
if str(BOXQ) not in sys.path:
    sys.path.insert(0, str(BOXQ))

import ek_cells
from ek_diagnostics import WIRE_MODEL


class EkCellsGuardsTests(unittest.TestCase):
    def test_body_validates_sampler_tokens_ids_and_options(self):
        for kw in (
            {"model": WIRE_MODEL, "ids": [1, 2], "tokens": 0, "sampler": "greedy", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [1, 2], "tokens": True, "sampler": "greedy", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [True, 2], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [-1], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [1], "tokens": 4, "sampler": "unknown", "seed": 1, "draft": False},
            {"model": WIRE_MODEL, "ids": [1], "tokens": 4, "sampler": "seeded", "seed": True, "draft": False},
            {"model": WIRE_MODEL, "ids": [1], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": "no"},
            {"model": WIRE_MODEL, "ids": [1], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": False, "logprobs": True},
            {"model": WIRE_MODEL, "ids": [1], "tokens": 4, "sampler": "greedy", "seed": 1, "draft": False, "logprobs": -1},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ek_cells.body(**kw)

    def test_request_returns_error_row_and_aborts_gate_on_bad_base_timeout_or_nan_payload(self):
        base_payload = ek_cells.body(WIRE_MODEL, [1, 2], 4, "greedy", 1, False)
        cases = [
            ("file:///tmp/bad", base_payload, 1.0),
            ("http://127.0.0.1:0", base_payload, 1.0),
            ("http://127.0.0.1:8080", dict(base_payload, temperature=float("nan")), 1.0),
            ("http://127.0.0.1:8080", base_payload, True),
            ("http://127.0.0.1:8080", base_payload, 10**400),
        ]
        for base, payload, timeout in cases:
            gate = mock.Mock()
            gate.wait.side_effect = AssertionError("must validate before barrier wait")
            with self.subTest(base=base, timeout=timeout, temp=payload.get("temperature")):
                with mock.patch.object(ek_cells.urllib.request, "urlopen", side_effect=AssertionError("must not open")):
                    got = ek_cells.request(base, payload, gate=gate, timeout=timeout)
                self.assertTrue(got["error"])
                self.assertFalse(got["done"])
                gate.abort.assert_called_once()
                gate.wait.assert_not_called()

    def test_row_rejects_bool_final_ids_match_and_write_rejects_nan(self):
        got = {
            "sent": 1.0,
            "finished": 2.0,
            "error": None,
            "done": True,
            "batches": [[1.5, 0, [1, 2]]],
            "tensorfold": {"token_ids": [True, 2]},
            "usage": {},
            "speculative": {},
            "top_logprobs": [],
            "text": "ab",
        }
        out = ek_cells.row({"cell": "batch"}, 0, "json-4096", got)
        self.assertFalse(out["final_ids_match"])

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "rows.jsonl"
            with self.assertRaises(ValueError):
                ek_cells.write(str(target), [{"sent": float("nan")}])

    def test_together_and_admit_validate_timings_and_gate_skips_bogus_resume_on_failed_probe(self):
        payload = ek_cells.body(WIRE_MODEL, [1, 2], 4, "greedy", 1, False)
        for bad_stagger in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(stagger=bad_stagger), self.assertRaises(ValueError):
                ek_cells.together("http://127.0.0.1:8080", [payload], stagger=bad_stagger)

        doc = {
            "generate": 6,
            "prompts": {
                k: {"ids": [1, 2]}
                for k in ("json-4096", "code-4096", "prose-4096", "recall-4096", "tool", "admit-16384")
            },
        }
        admit_args = argparse.Namespace(model=WIRE_MODEL, context=4096, batch=4, draft="off",
                                        label="admit", base="http://127.0.0.1:8080", warm=-1.0)
        with (
            mock.patch.object(ek_cells, "request", side_effect=AssertionError("must not start live threads")),
            self.assertRaises(ValueError),
        ):
            ek_cells.admit_cell(admit_args, doc)

        gate_args = argparse.Namespace(model=WIRE_MODEL, context=4096, batch=1, draft="off",
                                       label="solo-plain", base="http://127.0.0.1:8080")
        failed_got = {
            "batches": [], "usage": {}, "tensorfold": {}, "speculative": {}, "top_logprobs": [],
            "text": "", "error": "completion request failed", "done": False, "sent": 1.0,
            "finished": 2.0, "expected_tokens": 6, "prompt_sha256": "0" * 64,
        }
        with mock.patch.object(ek_cells, "together", return_value=[failed_got]), \
                mock.patch.object(ek_cells, "request", side_effect=AssertionError("must not send bogus resume")):
            rows = ek_cells.gate_cell(gate_args, doc)
        resumed = [r for r in rows if r.get("role") == "resumed"]
        self.assertEqual(len(resumed), 1)
        self.assertTrue(resumed[0]["error"])
        self.assertFalse(resumed[0]["done"])


if __name__ == "__main__":
    unittest.main()
