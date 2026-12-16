"""Regression guards for cuda_round_device JSON depth, overflow, token hash, and CLI checks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TESTS))
import cuda_round_device as device
from test_cuda_round_device import encode as encode_trace
from test_cuda_round_device import sample as sample_trace


class CudaRoundDeviceGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_token_hash_rejects_booleans_and_out_of_range_or_non_sequence_inputs(self):
        for bad in ([True], [False], [-1], [2**32], "abc", 42):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid token IDs"):
                device.token_hash(bad)
        self.assertEqual(len(device.token_hash([0, 1, 2**32 - 1])), 64)

    def test_policy_receipt_rejects_deep_non_finite_huge_int_and_malformed_entries(self):
        good_cfg = 'TF_POLICY_CONFIG {"timed":true,"note":"' + "[" * 200 + ']' * 200 + '"}\n'
        good_ev = 'TF_POLICY {"kind":"done","key":0,"mark":"cost","ms":0}\n'
        good_end = "TF_POLICY_END complete=true events=1\n"
        parsed = device.policy_receipt(good_cfg + good_ev + good_end)
        self.assertTrue(parsed["config"]["timed"])

        deep_cfg = 'TF_POLICY_CONFIG {"timed":true,"x":' + "[" * 130 + "0" + "]" * 130 + "}\n"
        with self.assertRaisesRegex(ValueError, "depth"):
            device.policy_receipt(deep_cfg + good_ev + good_end)

        for label, bad_num in (("nan", "NaN"), ("inf", "Infinity"), ("ovf", "1e309")):
            with self.subTest(label=label):
                bad_cfg = f'TF_POLICY_CONFIG {{"timed":true,"x":{bad_num}}}\n'
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    device.policy_receipt(bad_cfg + good_ev + good_end)

        huge_ms = f'TF_POLICY {{"kind":"done","key":0,"mark":"cost","ms":{10**400}}}\n'
        with self.assertRaisesRegex(ValueError, "invalid policy event"):
            device.policy_receipt(good_cfg + huge_ms + good_end)

        for bad_ev in ('TF_POLICY []\n', 'TF_POLICY {"kind":"done"}\n'):
            with self.subTest(bad_ev=bad_ev), self.assertRaisesRegex(ValueError, "invalid policy event"):
                device.policy_receipt(good_cfg + bad_ev + good_end)

        with self.assertRaisesRegex(ValueError, "adaptive timing"):
            device.policy_receipt("TF_POLICY_CONFIG []\n" + good_ev + good_end)

    def test_prompts_and_compare_reject_bad_json_shapes_and_bool_streams(self):
        prompts_dir = self.root / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "code-4-0.json").write_text("[" * 130 + "1" + "]" * 130, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "depth"):
            device.prompts("http://127.0.0.1:1", prompts_dir, "code", 4, 1)

        (prompts_dir / "code-4-0.json").write_text('{"0": 1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid saved prompt IDs"):
            device.prompts("http://127.0.0.1:1", prompts_dir, "code", 4, 1)

        fresh_dir = self.root / "prompts2"
        with (
            mock.patch.object(device, "request", return_value={"tokens": "not-a-list"}),
            self.assertRaisesRegex(ValueError, "invalid tokenization"),
        ):
            device.prompts("http://127.0.0.1:1", fresh_dir, "code", 4, 1)

        reply = {
            "prompt_tokens": 4, "prompt_sha256": "a" * 64, "completion_tokens": 2,
            "cached_tokens": 0, "token_sha256": "b" * 64,
            "speculative": {"rounds": 1, "drafted": 1, "accepted": 1},
        }
        arm = {
            "binary_sha256": "c" * 64, "source_hashes": {}, "source": "s", "kind": "code",
            "length": 32, "streams": True, "cache_gib": 24, "max_tokens": 4,
            "policy_sha256": "d" * 64, "replies": [reply],
        }
        with self.assertRaisesRegex(ValueError, "invalid stream count"):
            device.compare(arm, dict(arm))

    def test_main_rejects_duplicate_matrix_axes_and_bad_conditions(self):
        base_argv = [
            "--binary", str(self.root / "bin"),
            "--model-dir", str(self.root / "model"),
            "--drafter", str(self.root / "draft"),
            "--output", str(self.root / "out"),
            "--source", "a" * 40 + ":" + "b" * 40,
        ]
        bad_cases = (
            (["--conditions", "   "], "invalid conditions"),
            (["--conditions", "ok\nline2"], "invalid conditions"),
            (["--conditions", "ok", "--lengths", "4096,4096"], "invalid context lengths"),
            (["--conditions", "ok", "--streams", "1,1"], "1/4 streams"),
            (["--conditions", "ok", "--kinds", "code,code"], "invalid prompt kinds"),
        )
        for extra, pattern in bad_cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, pattern):
                device.main(base_argv + extra)

    def test_decode_rounds_enforces_explicit_json_depth_and_string_controls(self):
        brackets = "[" * 200 + '"]' * 200
        h, r, replies = sample_trace(1)
        h["note"] = brackets
        r["note"] = brackets
        r["requests"][0]["sampling_json"] = json.dumps(
            {"sampling": {"seed": 7, "note": brackets}, "penalties": {}, "drafts": True}
        )
        ok = device.decode_rounds(encode_trace(h, r), "c" * 64, replies, 1)
        self.assertTrue(ok["trace_commit_ids_equal"])

        deep_val = None
        for _ in range(130):
            deep_val = [deep_val]

        for label in ("identity", "round", "sampling_json"):
            with self.subTest(label=label):
                hb, rb, rep = sample_trace(1)
                if label == "identity":
                    hb["deep"] = deep_val
                elif label == "round":
                    rb["deep"] = deep_val
                else:
                    rb["requests"][0]["sampling_json"] = json.dumps(
                        {"sampling": {"deep": deep_val}, "penalties": {}, "drafts": True}
                    )
                with self.assertRaisesRegex(ValueError, "depth"):
                    device.decode_rounds(encode_trace(hb, rb), "c" * 64, rep, 1)


if __name__ == "__main__":
    unittest.main()
