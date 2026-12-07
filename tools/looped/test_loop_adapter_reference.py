"""Exact-word and cancellation-sensitive controls for the Looped adapter reference."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ModuleNotFoundError:
    raise unittest.SkipTest("numpy is required for loop_adapter_reference tests")
import loop_adapter_reference as ref


def f32(values):
    return np.array(values, dtype=np.float32)


class ExactWords(unittest.TestCase):
    def check(self, raw, want):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            accepted = ref.check_f32("fixture.f32", raw, want)
        return accepted, output.getvalue()

    def test_identical_signed_zero_and_nan_payload_words_pass(self):
        words = np.array([0x00000000, 0x80000000, 0x7fc00001], dtype="<u4")
        accepted, _ = self.check(words.tobytes(), words.view("<f4"))
        self.assertTrue(accepted)

    def test_one_ulp_reports_the_first_flat_word_index(self):
        want = f32([[1, 1], [1, 1]])
        got = np.array([0x3f800000, 0x3f800001, 0x3f800002, 0x3f800000], dtype="<u4")
        accepted, output = self.check(got.tobytes(), want)
        self.assertFalse(accepted)
        self.assertIn("first differing index 1", output)
        self.assertIn("got 0x3f800001, want 0x3f800000", output)

    def test_signed_zero_and_nan_payload_differences_fail(self):
        for got, want in [(0x80000000, 0), (0x7fc00002, 0x7fc00001)]:
            with self.subTest(got=got, want=want):
                actual = np.array([got], dtype="<u4")
                expected = np.array([want], dtype="<u4").view("<f4")
                self.assertFalse(self.check(actual.tobytes(), expected)[0])

    def test_missing_extra_and_partial_words_fail(self):
        for raw, index in [(b"", 0), (f32([1, 1]).tobytes(), 1), (f32([1]).tobytes() + b"\0", 1)]:
            with self.subTest(raw=raw):
                accepted, output = self.check(raw, f32([1]))
                self.assertFalse(accepted)
                self.assertIn(f"first differing index {index}", output)

    def test_partial_tail_does_not_hide_an_earlier_word_difference(self):
        accepted, output = self.check(f32([2]).tobytes() + b"\0", f32([1]))
        self.assertFalse(accepted)
        self.assertIn("first differing index 0", output)


class FoldOrder(unittest.TestCase):
    def entry_tensors(self):
        tensors = {
            "workspace_entry.norm_s.weight": f32([1]),
            "workspace_entry.norm_a.weight": f32([1]),
            "workspace_entry.entry_a": f32([[1, 0]]),
            "workspace_entry.entry_b": f32([[1]]),
        }
        for name in ("g_state", "g_mix"):
            tensors[f"workspace_entry.{name}_base"] = f32([0])
            tensors[f"workspace_entry.{name}_pass"] = f32([[0]])
            tensors[f"workspace_entry.{name}_rem"] = f32([[0]])
        return tensors

    def cancellation(self, tensors, base, passed, remaining):
        tensors[base] = f32([1])
        tensors[passed] = f32([[2**24]])
        tensors[remaining] = f32([[-2**24]])

    def entry(self, tensors):
        with mock.patch.object(ref, "H", 1), \
                mock.patch.object(ref, "grouped_rms", side_effect=lambda x, w: x), \
                mock.patch.object(ref, "rms_per_stream", side_effect=np.ones_like):
            return ref.entry(tensors, 1, 2, f32([[0]]), f32([[1]]))

    def test_g_mix_base_one_survives_pass_remaining_cancellation(self):
        tensors = self.entry_tensors()
        self.cancellation(tensors, "workspace_entry.g_mix_base",
                          "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem")
        got = self.entry(tensors)
        self.assertEqual(int(got.view(np.uint32)[0, 0]), 0x3f800000)

    def test_g_state_uses_the_same_grouping_before_tanh(self):
        tensors = self.entry_tensors()
        self.cancellation(tensors, "workspace_entry.g_state_base",
                          "workspace_entry.g_state_pass", "workspace_entry.g_state_rem")
        got = self.entry(tensors)
        want = np.tanh(f32([[1]]))
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

    def test_both_mixer_conditioning_tables_group_the_deltas_first(self):
        prefix = "core_steps.0.mixer."
        for field, x, previous, expected in [("gamma", 0, 1, 1), ("dkappa", 1, 0, 2)]:
            with self.subTest(field=field):
                tensors = {prefix + "norm.weight": f32([1]), prefix + "mix_a": f32([[1]]),
                           prefix + "mix_b": f32([[1]]), prefix + "gamma": f32([0]),
                           prefix + "delta_kappa": f32([0])}
                for name in ("gamma", "dkappa"):
                    tensors[prefix + name + "_pass"] = f32([[0]])
                    tensors[prefix + name + "_rem"] = f32([[0]])
                base = "gamma" if field == "gamma" else "delta_kappa"
                self.cancellation(tensors, prefix + base, prefix + field + "_pass", prefix + field + "_rem")
                with mock.patch.object(ref, "grouped_rms", side_effect=lambda value, weight: value):
                    got = ref.mixer(tensors, 0, 1, 2, f32([[x]]), f32([[previous]]))
                np.testing.assert_array_equal(got.view(np.uint32), f32([[expected]]).view(np.uint32))

    def test_lora_gate_groups_the_deltas_before_adding_one(self):
        tensors = {"layer.lora_a": f32([[1]]), "layer.lora_b": f32([[1]]),
                   "layer.pass_delta": f32([[2**24]]), "layer.rem_delta": f32([[-2**24]])}
        got = ref.lora(tensors, "layer", 1, 2, f32([[1]]), 1)
        self.assertEqual(int(got.view(np.uint32)[0, 0]), 0x3f800000)


class CheckerExit(unittest.TestCase):
    def run_checker(self, changed=False):
        want = f32([[1], [1], [1]])

        def read(path, *args, **kwargs):
            name = Path(path).name
            if name in ("anchor.f32", "m_prev.f32", "x.f32"):
                return np.zeros(ref.ROWS * ref.W, np.float32)
            if name == "xin.f32":
                return np.zeros(ref.ROWS * 6144, np.float32)
            got = want.reshape(-1).copy()
            if changed and name == "entry_T2_p1.f32":
                got.view(np.uint32)[1] = 0x3f800001
            return got

        sidecar = '{"loop_config":{"lora_alpha":1,"core_start":16}}'
        output = io.StringIO()
        with mock.patch.object(sys, "argv", ["reference", "adapter.safetensors", "outputs"]), \
                mock.patch.object(ref, "W", 1), mock.patch.object(ref, "load", return_value={}), \
                mock.patch.object(ref, "entry", return_value=want), \
                mock.patch.object(ref, "mixer", return_value=want), \
                mock.patch.object(ref, "lora", return_value=want), \
                mock.patch.object(ref.np, "fromfile", side_effect=read), \
                mock.patch.object(Path, "read_bytes", lambda path: read(path).tobytes()), \
                mock.patch("builtins.open", mock.mock_open(read_data=sidecar)), \
                contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as done:
                ref.main()
        return done.exception.code, output.getvalue()

    def test_identical_word_files_exit_zero(self):
        code, _ = self.run_checker()
        self.assertEqual(code, 0)

    def test_one_ulp_file_difference_exits_one(self):
        code, output = self.run_checker(changed=True)
        self.assertEqual(code, 1)
        self.assertIn("entry_T2_p1.f32: first differing index 1", output)


if __name__ == "__main__":
    unittest.main()
