"""Receipt consistency, direct API and privacy regressions independent of live services."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_profile_guards import Verdict, compare_rows, reply_problem  # noqa: E402
from bench_profile_qualify import report  # noqa: E402
from bench_profile_verify import verify_bundle  # noqa: E402
from fake_profile_receipts import META, cell, clean_bundle, resumed_receipt, sha, solo_receipt  # noqa: E402


class ProfileRegressions(unittest.TestCase):
    def refused(self, receipts):
        verdict = verify_bundle(META, receipts)
        self.assertFalse(verdict['passed'], verdict)
        self.assertFalse(verdict['device_qualified'])
        self.assertFalse(verdict['fast_exact_enabled'])
        return verdict

    def mutate_both(self, mutate):
        receipts = clean_bundle()
        for arm in ('stable_concurrent', 'candidate_concurrent'):
            mutate(cell(receipts, arm, 'chat', 2))
        return receipts

    def test_cross_arm_agreement_cannot_replace_each_arms_own_reference(self):
        for part in ('alone', 'serial'):
            with self.subTest(part=part):
                def mutate(c):
                    for row in c['reps'][0]['comparisons']:
                        row[part]['token_sha256'] = sha('a different reference')
                self.refused(self.mutate_both(mutate))

    def test_comparison_concurrent_rows_must_match_actual_measured_replies(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                def mutate(c):
                    for row in c['reps'][0]['comparisons']:
                        if missing:
                            row.pop('concurrent')
                        else:
                            row['concurrent']['token_sha256'] = sha('a different measurement')
                self.refused(self.mutate_both(mutate))

    def test_each_reference_and_comparison_uses_full_reply_guards(self):
        cases = ({'tokens': 0}, {'tokens': 9}, {'tokens': True}, {'status': 500},
                 {'status': True}, {'error': 'fixture failure'}, {'complete': False})
        for part in ('concurrent', 'alone', 'serial'):
            for change in cases:
                with self.subTest(part=part, change=change):
                    def mutate(c):
                        for row in c['reps'][0]['comparisons']:
                            row[part].update(change)
                    self.refused(self.mutate_both(mutate))

    def test_summary_counts_cannot_claim_unobserved_comparisons(self):
        for part, value in (('alone', 1), ('alone', 3), ('serial', 3)):
            with self.subTest(part=part, value=value):
                self.refused(self.mutate_both(lambda c: c[part].update(equal=value)))

    def test_legitimate_deduplicated_serial_summary_and_repeated_alone_checks(self):
        receipts = self.mutate_both(lambda c: (c['reps'].append(copy.deepcopy(c['reps'][0])),
                                              c['alone'].update(equal=4), c['serial'].update(equal=1)))
        verdict = verify_bundle(META, receipts)
        self.assertTrue(verdict['passed'], verdict['failures'])

    def test_reported_per_reply_alone_results_cannot_disagree_with_the_rows(self):
        for reported in ([True, False], [1, 1], True):
            with self.subTest(reported=reported):
                self.refused(self.mutate_both(lambda c: c['reps'][0].update(equal_alone=reported)))

    def test_direct_optional_half_pairs_return_named_failures_without_exceptions(self):
        for kind, factory in (('solo', solo_receipt), ('resumed', resumed_receipt)):
            for side in ('stable', 'candidate'):
                with self.subTest(kind=kind, side=side):
                    receipts = {**clean_bundle(), f'{side}_{kind}': factory()}
                    verdict = self.refused(receipts)
                    self.assertFalse(verdict['checks'][kind]['passed'])
                    self.assertIn('only one arm', '\n'.join(verdict['failures']))

    def test_malformed_nested_identities_never_reach_json_or_stderr(self):
        marker = 'PRIVATE_FIXTURE_MARKER'
        private = '/' + 'Users/example/' + marker
        for field in ('family', 'backend', 'checkpoint', 'switch'):
            for value in ([{'nested': private}], {'nested': [marker]}, float('nan')):
                with self.subTest(field=field, value_type=type(value).__name__):
                    verdict = verify_bundle({**META, field: value}, clean_bundle())
                    self.assertFalse(verdict['passed'])
                    self.assertIsNone(verdict['metadata']['supplied'][field])
                    self.assertNotIn(marker, json.dumps(verdict, allow_nan=False))
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        self.assertEqual(1, report(verdict, None))
                    self.assertNotIn(marker, stdout.getvalue() + stderr.getvalue())

    def test_vacuous_reasons_stay_bounded_and_do_not_render_containers(self):
        marker = 'UNPUBLISHABLE_REASON_MARKER'
        reasons = ({'nested': [marker]}, [marker], 'x' * 1000 + marker,
                   '/' + 'Users/example/' + marker, 1 << 20000, None, False, float('nan'))
        for part in ('alone', 'serial'):
            for reason in reasons:
                with self.subTest(part=part, reason_type=type(reason).__name__):
                    receipts = clean_bundle()
                    cell(receipts, 'candidate_concurrent', 'chat', 2)[part]['vacuous'] = reason
                    verdict = self.refused(receipts)
                    self.assertFalse(verdict['checks']['concurrent']['passed'])
                    self.assertTrue(any('checks are vacuous' in f for f in verdict['failures']))
                    self.assertTrue(all(len(f) < 260 for f in verdict['failures']))
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with tempfile.TemporaryDirectory() as directory:
                        output = Path(directory) / 'verdict.json'
                        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                            self.assertEqual(1, report(verdict, output))
                        text = output.read_text()
                        self.assertFalse(json.loads(text)['passed'])
                    self.assertNotIn(marker, text + stdout.getvalue() + stderr.getvalue())

    def test_malformed_reply_diagnostics_do_not_render_nested_containers(self):
        marker = 'PRIVATE_FIXTURE_MARKER'
        for field in ('status', 'error', 'complete', 'token_sha256', 'tokens'):
            row = {'tokens': 8, 'complete': True, 'token_sha256': sha('ok'), field: {'nested': marker}}
            reason = reply_problem(row, 'token_sha256')
            self.assertIsNotNone(reason)
            self.assertNotIn(marker, reason)

    def test_compare_rows_fails_closed_when_stable_is_empty(self):
        row = {'status': 200, 'sha': sha('ok'), 'tokens': 8}
        for stable_rows, cand_rows in (([], [row]), ([], [])):
            with self.subTest(stable=len(stable_rows), candidate=len(cand_rows)):
                verdict = Verdict()
                compare_rows('conformance', 'solo ["poem"]', stable_rows, cand_rows, verdict)
                self.assertTrue(verdict.failures)


if __name__ == '__main__':
    unittest.main()
