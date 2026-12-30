"""Planted failures exercise exact serving receipt comparison without a model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from reuse_served import compare
from reuse_served_exact import receipts


class ExactReceipts(unittest.TestCase):
    def test_legacy_compare_accepts_rows_without_token_ids_or_speculation(self):
        sha = 'a' * 64
        row = {"i": 0, "conv": "A", "turn": 0, "arm": "plain", "ok": True,
               "body": {"model": "legacy"}, "got": {"sha": sha, "cached": 0, "prompt": 1}}
        fresh = {"i": 0, "got": {"sha": sha, "cached": 0, "prompt": 1}}
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            rows, replay = (Path(directory) / name for name in ('rows.jsonl', 'replay.jsonl'))
            rows.write_text(json.dumps(row) + '\n')
            replay.write_text(json.dumps(fresh) + '\n')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, compare(str(rows), str(replay)))

    def test_lane_swap_missing_state_and_malformed_receipts_are_red(self):
        a, b = 'a' * 64, 'b' * 64
        lines = [f'ple_exact rows=1 tokens_sha256={a} id_sha256={a} staged_sha256={a} '
                 f'sums_sha256={a} history_before_sha256={a} history_after_sha256={a}']
        for seq, digest in ((1, a), (2, b)):
            lines.append(f'flashnext_ple_lane seq={seq} prompt_sha256={digest}')
            for kind in ('resume', 'verify', 'rollback'):
                lines.append(f'flashnext_ple_receipt kind={kind} seq={seq} position=5 tail_bytes=32 '
                             f'tail_sha256={digest} history_sha256={digest}')
            lines.append(f'flashnext_logits_receipt kind=verify seq={seq} position=5 bytes=32 sha256={digest}')
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            reference, candidate = (Path(directory) / name for name in ('reference.log', 'candidate.log'))
            reference.write_text('\n'.join(lines) + '\n')
            with contextlib.redirect_stdout(io.StringIO()):
                candidate.write_text(reference.read_text())
                self.assertEqual(0, receipts(str(reference), str(candidate)))
                swapped = [line.replace(f'tail_sha256={a}', f'tail_sha256={b}') if 'seq=1 ' in line else
                           line.replace(f'tail_sha256={b}', f'tail_sha256={a}') for line in lines]
                candidate.write_text('\n'.join(swapped) + '\n')
                self.assertEqual(1, receipts(str(reference), str(candidate)))
                candidate.write_text('\n'.join(line for line in lines if 'kind=rollback' not in line) + '\n')
                self.assertEqual(1, receipts(str(reference), str(candidate)))
                candidate.write_text('ple_exact\n')
                self.assertEqual(1, receipts(str(candidate), str(candidate)))


if __name__ == '__main__':
    unittest.main()
