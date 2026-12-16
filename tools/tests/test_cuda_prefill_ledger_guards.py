"""Focused validation and counter-guard tests for tools/cuda_prefill_ledger.py."""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'cuda_prefill_ledger.py'
spec = importlib.util.spec_from_file_location('cuda_prefill_ledger_guards_mod', TOOL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

N = 4096
HEADER = '[tensorfold] serving test (drafts: DFlash2 (example/drafter) + copies; context: 4352)'


def encode(rows):
    return '\n'.join(map(json.dumps, rows))


class CudaPrefillLedgerGuardTests(unittest.TestCase):
    def test_records_rejects_nonfinite_and_deep_nesting_on_schema_lines(self):
        nonfinite = '{"schema":"' + module.SCHEMA + '","extra":NaN}'
        with self.assertRaises(ValueError):
            module.records(nonfinite)
        deep = ('[' * 12000) + '"' + module.SCHEMA + '"' + (']' * 12000)
        with self.assertRaises(ValueError):
            module.records(deep)

    def test_ledger_rejects_boolean_positions_buckets_and_invalid_args(self):
        valid = module.sample_sequence(True)
        mutations = [
            ('bool_start_token', lambda rs: rs[1].__setitem__('start_token', False)),
            ('bool_bucket_segments', lambda rs: rs[1].__setitem__('shape_bucket_segments', True)),
            ('bool_trailing_rows', lambda rs: rs[3].__setitem__('rows', True)),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                rows = copy.deepcopy(valid)
                mutate(rows)
                with self.assertRaises(ValueError):
                    module.ledger(encode(rows), N, True)
        with self.assertRaises(ValueError):
            module.ledger(encode(valid), True, True)
        with self.assertRaises(ValueError):
            module.ledger(encode(valid), 0, False)

    def test_drafter_evidence_rejects_impossible_counters_and_bad_shapes(self):
        rows = module.sample_sequence(True)
        opened = copy.deepcopy(rows[2])
        opened.update(stage='drafter_open', rows=0, start_token=0)
        rows.insert(2, opened)
        for index, row in enumerate(rows):
            row['sequence'] = index
        with self.assertRaises(ValueError):
            module.drafter_evidence(HEADER, True, True, rows, {'drafted': 4, 'accepted': 9})
        with self.assertRaises(ValueError):
            module.drafter_evidence(HEADER, True, True, rows, None)
        with self.assertRaises(ValueError):
            module.drafter_evidence(HEADER, True, True, ['not-a-dict'], {'drafted': 4, 'accepted': 2})
        with self.assertRaises(ValueError):
            module.drafter_evidence(HEADER + ' +', True, True, rows, {'drafted': 4, 'accepted': 2}, expected='---')

    def test_cli_validation_holds_under_optimized_python(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / 'nonempty'
            out.mkdir()
            (out / 'existing').write_text('x', encoding='utf-8')
            base_args = [sys.executable, '-O', str(TOOL), '--binary', str(root / 'b'),
                         '--model-dir', str(root / 'm'), '--drafter', str(root / 'd')]
            cases = [
                ['--output', str(out)],
                ['--output', str(root / 'o1'), '--lengths', '0'],
                ['--output', str(root / 'o2'), '--reps', '0'],
                ['--output', str(root / 'o3'), '--start-timeout', 'nan'],
                ['--output', str(root / 'o4'), '--trace-arms', '2'],
            ]
            for extra in cases:
                with self.subTest(extra=extra):
                    res = subprocess.run(base_args + extra, capture_output=True, text=True)
                    self.assertEqual(res.returncode, 2, res.stdout + res.stderr)


if __name__ == '__main__':
    unittest.main()
