"""Synthetic complete-round records; none are GPU measurements."""
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda_round_attribution as m


def fixture(mt2=False, wall=100):
    header = dict(schema='tensorfold.cuda-round-identity.v1', source='a'*40+':'+'b'*40,
                  binary_sha256='c'*64, checkpoint={'checkpoint_sha256': 'd'*64}, drafter=None,
                  quantization={'format': 'NVFP4'}, kv8=False, geometry={}, conditions='fixed',
                  operation_names=m.OPS, phase_names=m.PHASES, driver=13000, sm_major=12, sm_minor=0,
                  checkpoint_config_sha256='f'*64)
    raw = json.dumps(header, separators=(',', ':'))
    key = hashlib.sha256(raw.encode()).hexdigest()
    q = dict(m=8, n=17408, k=5120, sk=4, cluster=[4, 1, 1], reduce=True, mode='nvfp4')
    devices = [dict(correlation=2, parent_scope=1, graph_replay=None, stream=17,
                    phase='forward', op='qmmf', symbol='projection', begin_ns=10, end_ns=50, qmmf=[q]),
               dict(correlation=3, parent_scope=1, graph_replay=7, stream=17,
                    phase='forward', op='attention', symbol='attention', begin_ns=30, end_ns=60, qmmf=[])]
    hosts = [dict(correlation=1, parent_scope=0, phase='forward', kind='span', begin_ns=0, end_ns=70),
             dict(correlation=2, parent_scope=1, phase='forward', kind='span', begin_ns=0, end_ns=5),
             dict(correlation=7, parent_scope=1, phase='forward', kind='span', begin_ns=5, end_ns=10),
             dict(correlation=8, parent_scope=1, phase='token_readback', kind='wait', begin_ns=40, end_ns=70)]
    request = dict(stream='stream', prompt_sha256='e'*64, sampling_json=json.dumps(dict(sampling={'seed': 7}, penalties={}, drafts=True)), cached=8)
    window = dict(stream='stream', kind='head', offered_rows=5, proposal_nodes=4, connected_accepted_depth=2,
                  kept_path=[0, 2, 4], committed_ids=[101, 37], cached_after=11, pending_after=5, rolled_back_rows=2)
    r = dict(schema='tensorfold.cuda-round.v1', round=1, identity=key, complete=True, problem=None,
             requests=[request], windows=[window], frames=[dict(correlation=1, live_rows=5, windows=1, shape_bucket=8, shape_key=42 | ((1 << 29) if mt2 else 0), mt2=mt2)],
             host=hosts, device=devices, budget=dict(complete_round_wall_ns=wall, functional_return_ns=80, device_envelope_ns=90))
    r['budget'] = m.calculate(r)
    return header, raw, key, r


def lines(f):
    _, raw, key, r = f
    return ['unrelated startup line\n', f'TF_ROUND_IDENTITY {key} {raw}\n', 'TF_ROUND '+json.dumps(r)+'\n']


class Attribution(unittest.TestCase):
    def test_mlx_members_share_one_event_and_keep_each_shape_and_split(self):
        f = fixture()
        event = f[3]['device'][0]
        event.update(op='affine_g64', qmmf=[], affine_g64=[
            dict(m=5, n=48, k=5120, sk=4, cluster=[1,1,1], reduce=False,
                 mode='mlx_affine4_g64', reduction='cta_k_order'),
            dict(m=5, n=6144, k=5120, sk=1, cluster=[1,1,1], reduce=False,
                 mode='mlx_affine4_g64', reduction='none')])
        f[3]['budget'] = m.calculate(f[3])
        data = m.read(lines(f)); summary = m.summary(data)
        self.assertEqual(.8, summary['affine_g64_event_span_share'])
        self.assertEqual(0, summary['qmmf_event_span_share'])
        self.assertEqual(.8, summary['projection_event_span_share'])
        self.assertEqual(2, len(data[1][0]['device'][0]['affine_g64']))
        stages = summary['per_round'][0]
        self.assertEqual(10, stages['host_outside_named_spans_ns'])
        self.assertEqual(50, stages['device_phase_union_ns']['forward'])
        self.assertEqual(50, stages['device_stage_union_ns']['target_verify'])
        self.assertEqual(0, stages['device_stage_union_ns']['absorb'])
        for field, bad in [('mode','nvfp4'),('sk',0),('k',5121),('reduction','none')]:
            changed = copy.deepcopy(f)
            changed[3]['device'][0]['affine_g64'][0][field] = bad
            with self.assertRaises(m.InvalidTrace): m.read(lines(changed))
        changed = copy.deepcopy(f); changed[3]['device'][0]['affine_g64'] = []
        with self.assertRaises(m.InvalidTrace): m.read(lines(changed))

    def test_round_and_overlap_have_separate_denominators(self):
        f = fixture()
        data = m.read(lines(f))
        b = data[1][0]['budget']
        self.assertEqual(100, b['complete_round_wall_ns'])
        self.assertEqual(50, b['device_event_span_union_ns'])
        self.assertEqual(70, b['kernel_event_span_sum_ns'])
        self.assertEqual(40, b['device_envelope_gap_ns'])
        self.assertEqual(30, b['host_wait_union_ns'])
        self.assertIn('UNQUALIFIED', m.summary(data)['qmmf_60_percent_gate'])

    def test_event_sum_substitution_is_a_failing_control(self):
        f = fixture()
        f[3]['budget']['complete_round_wall_ns'] = 70
        with self.assertRaises(m.InvalidTrace):
            m.read(lines(f))

    def test_budget_corruption_is_refused(self):
        for field in fixture()[3]['budget']:
            f = fixture()
            if isinstance(f[3]['budget'][field], list):
                f[3]['budget'][field][0] += 1
            else:
                f[3]['budget'][field] += 1
            # The three measured boundaries are inputs; check invalid ordering separately.
            if field in ('complete_round_wall_ns', 'functional_return_ns', 'device_envelope_ns'):
                continue
            with self.subTest(field=field), self.assertRaises(m.InvalidTrace):
                m.read(lines(f))

    def test_unjoined_or_partial_data_never_pass(self):
        changes = [lambda r: r.update(complete=False), lambda r: r.update(problem='lost graph'),
                   lambda r: r.update(device=[]), lambda r: r['device'][0].update(parent_scope=999),
                   lambda r: r['device'][0].update(correlation=999),
                   lambda r: r['device'][0].update(qmmf=[]),
                   lambda r: r['windows'][0].update(connected_accepted_depth=4),
                   lambda r: r['windows'][0].update(rolled_back_rows=0),
                   lambda r: r['frames'][0].update(live_rows=4),
                   lambda r: r['windows'][0].update(committed_ids=[1, 2, 3, 4]),
                   lambda r: r['device'][0].update(end_ns=100)]
        for change in changes:
            f = fixture(); change(f[3])
            with self.subTest(change=change), self.assertRaises(m.InvalidTrace):
                m.read(lines(f))

    def test_missing_header_and_digest_mismatch(self):
        for text in (lines(fixture())[2:], ['TF_ROUND_IDENTITY '+'f'*64+' {}\n'], []):
            with self.assertRaises(m.InvalidTrace):
                m.read(text)

    def test_duplicate_round_or_launch(self):
        f = fixture()
        with self.assertRaises(m.InvalidTrace):
            m.read(lines(f)+[lines(f)[-1]])
        f[3]['device'][1]['correlation'] = 2
        with self.assertRaises(m.InvalidTrace):
            m.read(lines(f))

    def test_ab_compares_actual_ids_and_published_state(self):
        on, off = m.read(lines(fixture(True, 100))), m.read(lines(fixture(False, 102)))
        result = m.compare(on, off)
        self.assertEqual('do not invest in fusion', result['experiment_decision'])
        self.assertEqual('UNQUALIFIED', result['release_gate'])
        for field, bad in [('committed_ids', [101, 38]), ('cached_after', 12), ('pending_after', 6)]:
            wrong = copy.deepcopy(off); wrong[1][0]['windows'][0][field] = bad
            with self.subTest(field=field), self.assertRaises(m.InvalidTrace):
                m.compare(on, wrong)

    def test_ab_rejects_false_mt2_on_and_different_binary(self):
        data = m.read(lines(fixture()))
        with self.assertRaises(m.InvalidTrace):
            m.compare(data, data)
        on = m.read(lines(fixture(True)))
        wrong = copy.deepcopy(data)
        next(iter(wrong[0].values()))['binary_sha256'] = 'f'*64
        with self.assertRaises(m.InvalidTrace):
            m.compare(on, wrong)

    def test_ab_allows_request_uuids_to_change(self):
        on, off = m.read(lines(fixture(True))), m.read(lines(fixture(False)))
        off[1][0]['requests'][0]['stream'] = 'other UUID'
        off[1][0]['windows'][0]['stream'] = 'other UUID'
        self.assertEqual('UNQUALIFIED', m.compare(on, off)['release_gate'])

    def test_forced_rows_are_not_accepted_proposals(self):
        f = fixture(); w = f[3]['windows'][0]
        w.update(kind='forced', proposal_nodes=0, connected_accepted_depth=0)
        self.assertEqual(0, m.summary(m.read(lines(f)))['accepted_depth'])
        w['connected_accepted_depth'] = 2
        with self.assertRaises(m.InvalidTrace):
            m.read(lines(f))

    def test_nan_and_explicit_errors_refused(self):
        for text in (['TF_ROUND_ERROR round=1 budget=lost\n'], ['TF_ROUND {"round":NaN}\n']):
            with self.assertRaises(m.InvalidTrace):
                m.read(text)


class ReviewAB(unittest.TestCase):
    def test_round_device_config_and_frame_mismatches(self):
        on, off = m.read(lines(fixture(True))), m.read(lines(fixture(False)))
        changes = [('round', lambda h, r: r.update(round=2))]
        for key, value in [('driver', 13001), ('sm_major', 11), ('sm_minor', 1), ('checkpoint_config_sha256', '0'*64)]:
            changes.append((key, lambda h, r, k=key, v=value: h.update({k: v})))
        for key, value in [('live_rows', 6), ('windows', 2), ('shape_bucket', 16), ('shape_key', 43)]:
            changes.append((key, lambda h, r, k=key, v=value: r['frames'][0].update({k: v})))
        for key, change in changes:
            wrong = copy.deepcopy(off)
            change(next(iter(wrong[0].values())), wrong[1][0])
            with self.subTest(key=key), self.assertRaises(m.InvalidTrace):
                m.compare(on, wrong)

    def test_only_correlation_and_mt2_bit_may_differ(self):
        on, off = m.read(lines(fixture(True))), m.read(lines(fixture(False)))
        off[1][0]['frames'][0]['correlation'] = 99
        self.assertEqual('UNQUALIFIED', m.compare(on, off)['release_gate'])


class ReviewSchema(unittest.TestCase):
    def test_missing_and_incompatible_identity_versions(self):
        for schema in (None, 'tensorfold.cuda-round-identity.v2', 'arbitrary'):
            header, _, _, record = fixture()
            if schema is None:
                del header['schema']
            else:
                header['schema'] = schema
            raw = json.dumps(header, separators=(',', ':'))
            key = hashlib.sha256(raw.encode()).hexdigest()
            record['identity'] = key
            with self.subTest(schema=schema), self.assertRaisesRegex(m.InvalidTrace, 'identity schema'):
                m.read(lines((header, raw, key, record)))


class ReviewJoins(unittest.TestCase):
    def test_frame_requires_host_span_and_integer_shape_key(self):
        for key, value in [('correlation', 999), ('correlation', 8), ('shape_key', True), ('shape_key', 1.5), ('shape_key', -1)]:
            f = fixture()
            f[3]['frames'][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(m.InvalidTrace):
                m.read(lines(f))

    def test_frames_cannot_redistribute_rows_between_window_groups(self):
        f = fixture()
        r = f[3]
        r['windows'].append(dict(r['windows'][0], offered_rows=3, proposal_nodes=2, kept_path=[0, 2], connected_accepted_depth=1, rolled_back_rows=1))
        r['frames'] = [dict(r['frames'][0], live_rows=4), dict(r['frames'][0], live_rows=4)]
        with self.assertRaisesRegex(m.InvalidTrace, 'frame window rows'):
            m.read(lines(f))
        r['frames'][0]['live_rows'] = 5
        r['frames'][1]['live_rows'] = 3
        m.read(lines(f))

    def test_eager_and_replay_launches_cannot_join_waits(self):
        for correlation in (2, 7):
            f = fixture()
            next(h for h in f[3]['host'] if h['correlation'] == correlation)['kind'] = 'wait'
            f[3]['budget'] = m.calculate(f[3])
            with self.subTest(correlation=correlation), self.assertRaisesRegex(m.InvalidTrace, 'device launch'):
                m.read(lines(f))


class ReviewStrictGuards(unittest.TestCase):
    def test_sampling_list_and_bool_window_or_budget_fields_are_refused(self):
        f = fixture()
        f[3]['requests'][0]['sampling_json'] = json.dumps(['sampling', 'penalties', 'drafts'])
        with self.assertRaisesRegex(m.InvalidTrace, 'sampling settings'):
            m.read(lines(f))

        for field, bad in (('connected_accepted_depth', False), ('proposal_nodes', False), ('rolled_back_rows', False)):
            f = fixture()
            f[3]['windows'][0].update(kind='forced', offered_rows=1, kept_path=[0], committed_ids=[101],
                                      proposal_nodes=0, connected_accepted_depth=0, rolled_back_rows=0)
            f[3]['frames'][0].update(live_rows=1)
            f[3]['windows'][0][field] = bad
            with self.subTest(field=field), self.assertRaises(m.InvalidTrace):
                m.read(lines(f))

        f = fixture()
        f[3]['budget']['device_by_operation_union_ns'][0] = False
        with self.assertRaisesRegex(m.InvalidTrace, 'budget differs'):
            m.read(lines(f))

    def test_crlf_headers_non_object_payloads_and_bad_spans_are_handled(self):
        f = fixture()
        crlf_lines = [line.replace('\n', '\r\n') for line in lines(f)]
        self.assertEqual(len(m.read(crlf_lines)[1]), 1)

        bad_header = '[]'
        bad_key = hashlib.sha256(bad_header.encode()).hexdigest()
        for bad_lines in (
            [f'TF_ROUND_IDENTITY {bad_key} {bad_header}\n'],
            ['TF_ROUND_IDENTITY malformed\n'],
            [lines(f)[1], 'TF_ROUND []\n'],
            [lines(f)[1], 'TF_ROUND {"identity":[],"round":1}\n'],
            [lines(f)[1], f'TF_ROUND {{"identity":"{f[2]}","round":[]}}\n'],
        ):
            with self.subTest(bad_lines=bad_lines), self.assertRaises(m.InvalidTrace):
                m.read(bad_lines)

        with self.assertRaises(m.InvalidTrace):
            m.union([(0, 10), ('bad', 5)])

        on, off = m.read(lines(fixture(True))), m.read(lines(fixture(False)))
        off[0][next(iter(off[0]))]['driver'] = True
        on[0][next(iter(on[0]))]['driver'] = 1
        with self.assertRaisesRegex(m.InvalidTrace, 'A/B identity differs'):
            m.compare(on, off)

    def test_main_refuses_non_object_header_and_recursion_error_with_exit_2(self):
        bad_header = '[]'
        bad_key = hashlib.sha256(bad_header.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'bad.log'
            log.write_text(f'TF_ROUND_IDENTITY {bad_key} {bad_header}\n', encoding='utf-8')
            err = io.StringIO()
            with patch.object(sys, 'argv', ['cuda_round_attribution.py', str(log)]), redirect_stderr(err):
                with self.assertRaises(SystemExit) as ctx:
                    m.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn('REFUSED:', err.getvalue())

            with patch.object(m.json, 'loads', side_effect=RecursionError('deep')):
                with self.assertRaisesRegex(m.InvalidTrace, 'deeply nested'):
                    m.loads('{}')
                err2 = io.StringIO()
                with patch.object(sys, 'argv', ['cuda_round_attribution.py', str(log)]), redirect_stderr(err2):
                    with self.assertRaises(SystemExit) as ctx2:
                        m.main()
                self.assertEqual(ctx2.exception.code, 2)
                self.assertIn('REFUSED:', err2.getvalue())

    def test_lossy_kv8_trace_is_refused(self):
        header, _, _, r = fixture()
        header['kv8'] = True
        raw = json.dumps(header, separators=(',', ':'))
        key = hashlib.sha256(raw.encode()).hexdigest()
        r['identity'] = key
        with self.assertRaisesRegex(m.InvalidTrace, 'quantized kv8 trace refused'):
            m.read(lines((header, raw, key, r)))


if __name__ == '__main__':
    unittest.main()
