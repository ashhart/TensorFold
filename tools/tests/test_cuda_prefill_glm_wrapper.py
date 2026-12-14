"""GLM cold-prefill wrapper: a solo two-rank ledger passes, and a missing real stage still fails."""
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
TOOL = Path(__file__).resolve().parents[1] / 'glm_prefill_trace.py'
spec = importlib.util.spec_from_file_location('glm_prefill_trace', TOOL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SOLO = ('head', 'experts', 'dense_gemm', 'norms', 'all_gather')
STEP = 14


def ledger(rank, stages=SOLO):
    # request and chunk cover the whole interval; each stage owns one contiguous STEP of it.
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
            'gpu_accounting': view, 'wall_accounting': json.loads(json.dumps(view))}


class GlmPrefillWrapperTests(unittest.TestCase):
    def read(self, stages=SOLO, **flags):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for rank in (0, 1):
                path = Path(tmp) / ('prefill.rank%d.json' % rank)
                path.write_text(json.dumps(ledger(rank, stages)))
                paths.append(str(path))
            args = argparse.Namespace(ledgers=paths, tokens=8192, paired=False, mtp=False, joint=False, images=False)
            vars(args).update(flags)
            return module.read_ledgers(args)

    def test_solo_ledger_with_the_emitted_stages_passes(self):
        self.assertEqual([d['rank'] for _, d in self.read()], [0, 1])

    def test_a_missing_head_or_experts_stage_still_fails(self):
        for missing in ('head', 'experts'):
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, 'missing required GLM stages: ' + missing):
                    self.read(tuple(s for s in SOLO if s != missing))

    def test_paired_requires_the_paired_stages_too(self):
        with self.assertRaisesRegex(ValueError, 'missing required GLM stages: commit,ffn'):
            self.read(paired=True)
        self.read(SOLO + ('paired_prefill', 'ffn', 'shared_expert', 'output_projection', 'commit'), paired=True)


if __name__ == '__main__':
    unittest.main()
