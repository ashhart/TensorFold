"""Focused validation and type-guard tests for tools/glm_prefill_trace.py."""
import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'glm_prefill_trace.py'
spec = importlib.util.spec_from_file_location('glm_prefill_trace_guards_mod', TOOL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SOLO = ('head', 'experts', 'dense_gemm', 'norms', 'all_gather')
STEP = 14


def make_ledger(rank, stages=SOLO):
    total = STEP * len(stages)
    rows = [dict(stage='request', parent=None, cls='request'), dict(stage='chunk', parent=0, cls='chunk')]
    rows += [dict(stage=s, parent=1, cls='stage') for s in stages]
    out, segments, exclusive = [], [], []
    for i, r in enumerate(rows):
        begin, end = (0, total) if i < 2 else (STEP * (i - 2), STEP * (i - 1))
        out.append({'sequence': i, 'parent': r['parent'], 'stage': r['stage'], 'class': r['cls'],
                    'event_status': 'complete', 'cuda_event_ns': end - begin, 'cuda_begin_ns': begin,
                    'cuda_end_ns': end, 'wall_begin_ns': begin, 'wall_end_ns': end})
        exclusive.append(0 if i < 2 else STEP)
        if i >= 2:
            segments.append({'begin_ns': begin, 'end_ns': end, 'bucket': 'stage', 'row': i})
    view = {'total_ns': total, 'accounted_ns': total, 'exclusive_by_row_ns': exclusive, 'segments': segments,
            'parent_self_ns': 0, 'overlap_ns': 0, 'gap_ns': 0, 'class_ns': [0, 0, total]}
    return {'schema': 'tf-glm-prefill-v2', 'world': 2, 'rank': rank, 'complete': True, 'dropped_stages': 0,
            'prompt_tokens': 8192, 'rows': out, 'class_order': ['request', 'chunk', 'stage'],
            'gpu_accounting': view, 'wall_accounting': copy.deepcopy(view)}


def make_receipt():
    return {'complete': True, 'cached_tokens': 0, 'prompt_tokens': 8192, 'tokens': 64,
            'token_sha256': 'a' * 64, 'input_ids_sha256': 'b' * 64,
            'speculative': {'rounds': 4, 'drafted': 8, 'accepted': 4}}


class GlmPrefillTraceGuardTests(unittest.TestCase):
    def _read_pair(self, doc0, doc1):
        with tempfile.TemporaryDirectory() as tmp:
            p0, p1 = Path(tmp) / 'r0.json', Path(tmp) / 'r1.json'
            p0.write_text(doc0 if isinstance(doc0, str) else json.dumps(doc0), encoding='utf-8')
            p1.write_text(doc1 if isinstance(doc1, str) else json.dumps(doc1), encoding='utf-8')
            args = argparse.Namespace(ledgers=[str(p0), str(p1)], tokens=8192,
                                      paired=False, mtp=False, joint=False, images=False)
            return module.read_ledgers(args)

    def test_partition_rejects_booleans_and_malformed_containers(self):
        base = make_ledger(0)
        rows = base['rows']
        classes = base['class_order']
        mutations = [
            ('bool_begin', lambda v: v['segments'][0].__setitem__('begin_ns', False)),
            ('bool_parent_self', lambda v: v.__setitem__('parent_self_ns', False)),
            ('bool_overlap', lambda v: v.__setitem__('overlap_ns', False)),
            ('bool_gap', lambda v: v.__setitem__('gap_ns', False)),
            ('bool_exclusive', lambda v: v['exclusive_by_row_ns'].__setitem__(0, False)),
            ('bool_class_ns', lambda v: v['class_ns'].__setitem__(0, False)),
            ('nonlist_segments', lambda v: v.__setitem__('segments', None)),
            ('nondict_segment', lambda v: v['segments'].__setitem__(0, 'bad')),
            ('unhashable_bucket', lambda v: v['segments'][0].__setitem__('bucket', [])),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                view = copy.deepcopy(base['gpu_accounting'])
                mutate(view)
                with self.assertRaises(ValueError):
                    module.partition(view, rows, classes)

    def test_read_ledgers_rejects_bool_fields_nonfinite_and_nesting(self):
        d0, d1 = make_ledger(0), make_ledger(1)
        bool_ranks = (dict(d0, rank=False), dict(d1, rank=True))
        with self.assertRaises(ValueError):
            self._read_pair(*bool_ranks)
        cases = [
            ('bool_dropped', lambda d: d.__setitem__('dropped_stages', False)),
            ('bool_sequence', lambda d: d['rows'][0].__setitem__('sequence', False)),
            ('float_world', lambda d: d.__setitem__('world', 2.0)),
            ('float_tokens', lambda d: d.__setitem__('prompt_tokens', 8192.0)),
            ('unhashable_class_order', lambda d: d.__setitem__('class_order', [[]])),
            ('unhashable_stage', lambda d: d['rows'][0].__setitem__('stage', [])),
        ]
        for label, mutate in cases:
            with self.subTest(label=label):
                bad = copy.deepcopy(d0)
                mutate(bad)
                with self.assertRaises(ValueError):
                    self._read_pair(bad, d1)
        with self.assertRaises(ValueError):
            self._read_pair('[]', d1)
        with self.assertRaises(ValueError):
            self._read_pair('{"schema":"tf-glm-prefill-v2","x":NaN}', d1)
        deep = '[' * 12000 + ']' * 12000
        with self.assertRaises(ValueError):
            self._read_pair(deep, d1)

    def test_verify_rejects_truthy_complete_bool_cache_null_spec_and_impossible_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            l0, l1 = root / 'l0.json', root / 'l1.json'
            l0.write_text(json.dumps(make_ledger(0)), encoding='utf-8')
            l1.write_text(json.dumps(make_ledger(1)), encoding='utf-8')
            off_p, on_p = root / 'off.json', root / 'on.json'
            args = argparse.Namespace(off=str(off_p), on=str(on_p), ledgers=[str(l0), str(l1)],
                                      tokens=8192, paired=False, mtp=False, joint=False, images=False)
            off_p.write_text(json.dumps(make_receipt()), encoding='utf-8')
            on_p.write_text(json.dumps(make_receipt()), encoding='utf-8')
            module.verify(args)
            bad_cases = [
                ('truthy_complete', lambda r: r.__setitem__('complete', 1)),
                ('bool_cached', lambda r: r.__setitem__('cached_tokens', False)),
                ('float_tokens', lambda r: r.__setitem__('tokens', 64.0)),
                ('non_str_sha', lambda r: r.__setitem__('token_sha256', 123)),
                ('null_speculative', lambda r: r.__setitem__('speculative', None)),
                ('accepted_gt_drafted', lambda r: r['speculative'].__setitem__('accepted', 9)),
            ]
            for label, mutate in bad_cases:
                with self.subTest(label=label):
                    bad = make_receipt()
                    mutate(bad)
                    off_p.write_text(json.dumps(bad), encoding='utf-8')
                    on_p.write_text(json.dumps(bad), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        module.verify(args)

    def test_cli_exits_cleanly_on_deeply_nested_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad, good = root / 'bad.json', root / 'good.json'
            bad.write_text('[' * 12000 + ']' * 12000, encoding='utf-8')
            good.write_text(json.dumps(make_ledger(1)), encoding='utf-8')
            out = root / 'out'
            res = subprocess.run([sys.executable, str(TOOL), 'collect', '--tokens', '8192',
                                  '--output', str(out), str(bad), str(good)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 1)
            self.assertNotIn('Traceback', res.stderr)


if __name__ == '__main__':
    unittest.main()
