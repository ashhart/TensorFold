"""Deterministic threadgroup-reservation generation and the prefill MLX caller."""
import unittest
from unittest import mock

import gen_glm_kernels as glm
import prefill_kernels as prefill
from metal_source import Arg


def attribute(threads):
    return f"[[max_total_threads_per_threadgroup({threads})]]\n"


def glm_spec(header="", threads=128):
    return glm.Spec("unit", "tf_unit", "  OUT[0] = X[0];\n", [Arg("X", "float32", 64)],
                    [Arg("OUT", "float32", 64)], header=header, threads=threads)


def variant(threads):
    family = prefill.Family("unit.metal", "tf_unit", ("X",), ("OUT",), "  OUT[0] = X[0];\n", (), threads)
    return prefill.Variant(family, (), ("float32", "float32"))


class RecordingFast:
    def __init__(self):
        self.calls = []

    def metal_kernel(self, **kwargs):
        self.calls.append(kwargs)
        return object()


class RecordingMLX:
    def __init__(self):
        self.fast = RecordingFast()


class GLMGenerationTest(unittest.TestCase):
    def test_empty_header_inserts_once_without_changing_other_bytes(self):
        _, plain = glm.rendered(glm_spec(threads=0))
        _, reserved = glm.rendered(glm_spec())
        self.assertEqual(reserved, plain.replace("[[kernel]] void", attribute(128) + "[[kernel]] void", 1))
        self.assertEqual(reserved.count("max_total_threads_per_threadgroup"), 1)

    def test_already_reserved_header_is_preserved_byte_for_byte(self):
        self.assertEqual(glm.rendered(glm_spec(attribute(128))), glm.rendered(glm_spec()))

    def test_conflicting_and_repeated_reservations_fail_closed(self):
        for label, header in (("conflicting", attribute(64)), ("repeated", attribute(128) * 2)):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "conflicting or repeated"):
                glm.rendered(glm_spec(header))



    def test_qmv_template_unifies_bfloat16_and_float_outputs(self):
        body = "  if (lane == 0) OUT[r * N + row0 + j] = bfloat(v);\n"
        inp = [Arg("X", "bfloat16", 64, 2), Arg("W", "uint32", 64, 2), Arg("S", "bfloat16", 64, 2), Arg("B", "bfloat16", 64, 2)]
        qmv_s = glm.Spec("qmv_4096_24896", "tf_glm5_qmv_rows64_x", body, inp, [Arg("OUT", "bfloat16", 64, 2)],
                         template=[("K", 4096), ("N", 24896), ("RPS", 4)], shares="qmv")
        pbody = "  if (lane == 0) OUT[r * N + row0 + j] = v;\n"
        qmvp_s = glm.Spec("qmvp_4096_4096", "tf_glm5_qmv_rows64_partial_y", pbody, inp, [Arg("OUT", "float32", 64, 2)],
                          template=[("K", 4096), ("N", 4096), ("RPS", 4)], shares="qmv")
        fn0, txt0 = glm.rendered(qmv_s)
        fn1, txt1 = glm.rendered(qmvp_s)
        tpl = glm.qmv_template(txt0)
        self.assertEqual(tpl, glm.qmv_template(txt1))
        self.assertTrue(tpl.startswith(glm.QMV_HEADER))
        self.assertNotIn(glm.GENERATED_HEADER, tpl)
        self.assertIn("typename OUT_T", tpl)
        committed_header = glm.OUT.joinpath("qmv.metal").read_text().splitlines(keepends=True)[0]
        self.assertEqual(tpl.splitlines(keepends=True)[0], committed_header)
        self.assertEqual(glm.qmv_instantiation(qmv_s, fn0), f'qmv("qmv_4096_24896", "{fn0}", "<4096, 24896, 4, bfloat16_t>")')
        self.assertEqual(glm.qmv_instantiation(qmvp_s, fn1), f'qmv("qmvp_4096_4096", "{fn1}", "<4096, 4096, 4, float>")')
        reg = glm.names_zig([(qmv_s, fn0), (qmvp_s, fn1)])
        committed_lines = glm.NAMES.read_text().splitlines()
        self.assertEqual(reg.splitlines()[:8], committed_lines[:8])
        self.assertIn('host_name(\\"" ++ name ++', reg)
        self.assertIn(f'    qmv("qmv_4096_24896", "{fn0}", "<4096, 24896, 4, bfloat16_t>"),\n', reg)
        self.assertIn(f'    qmv("qmvp_4096_4096", "{fn1}", "<4096, 4096, 4, float>"),\n', reg)
        self.assertNotIn('.key = "qmv', reg)
        self.assertEqual(sum(line.startswith('    qmv("qmv') for line in committed_lines), 15)
        self.assertFalse(any('.key = "qmv' in line for line in committed_lines))

    def test_moe_templates_unify_gateup_and_down_shapes(self):
        gu_body = "  ACT[0] = bfloat(0.0f);\n"
        gu_in = [Arg("X", "bfloat16", 64, 2)]
        gu1 = glm.Spec("moe_gateup_1", "tf_glm5_fused_moe_gateup_x", gu_body, gu_in, [Arg("ACT", "bfloat16", 64, 3)],
                       template=[("K", 4096), ("N", 2048), ("RPS", 4), ("TOPK", 8), ("MAXR", 16), ("MAXU", 128),
                                 ("PART", 1), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_gateup")
        gu2h = glm.Spec("moe_gateup_2h", "tf_glm5_fused_moe_gateup_x", gu_body, gu_in, [Arg("ACT", "bfloat16", 64, 3)],
                        template=[("K", 4096), ("N", 1024), ("RPS", 4), ("TOPK", 8), ("MAXR", 16), ("MAXU", 128),
                                  ("PART", 2), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_gateup")
        gu_fn1, gu_t1 = glm.rendered(gu1)
        gu_fn2, gu_t2 = glm.rendered(gu2h)
        gu_tpl = glm.moe_gateup_template(gu_t1)
        self.assertEqual(gu_tpl, glm.moe_gateup_template(gu_t2))
        self.assertTrue(gu_tpl.startswith(glm.MOE_GATEUP_HEADER))
        self.assertNotIn(glm.GENERATED_HEADER, gu_tpl)
        self.assertIn("[[kernel]] void tf_glm5_fused_moe_gateup(", gu_tpl)
        self.assertEqual(
            glm.moe_gateup_instantiation(gu2h, gu_fn2),
            f'moeGateup("moe_gateup_2h", "{gu_fn2}", "<4096, 1024, 4, 8, 16, 128, 2, 4, 16, 8>")',
        )

        dn_in = [Arg("ACT", "bfloat16", 64, 3), Arg("DW", "uint32", 64, 3), Arg("DS", "bfloat16", 64, 3),
                 Arg("DB", "bfloat16", 64, 3), Arg("SDW", "uint32", 64, 2), Arg("SDS", "bfloat16", 64, 2),
                 Arg("SDB", "bfloat16", 64, 2), Arg("UIDS", "int32", 64), Arg("UMEM", "int32", 64, 2),
                 Arg("UCOUNT", "int32", 8)]
        dn_body = "  if (lane == 0) Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = bfloat(v);\n"
        dnp_body = "  if (lane == 0) Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = v;\n"
        dn1 = glm.Spec("moe_down_1", "tf_glm5_fused_moe_down_x", dn_body, dn_in, [Arg("Y", "bfloat16", 64, 3)],
                       template=[("K", 2048), ("N", 4096), ("RPS", 4), ("TOPK", 8), ("MAXR", 16), ("MAXU", 128),
                                 ("PART", 1), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_down")
        dn2h = glm.Spec("moe_down_2h", "tf_glm5_fused_moe_down_partial_y", dnp_body, dn_in, [Arg("Y", "float32", 64, 3)],
                        template=[("K", 1024), ("N", 4096), ("RPS", 4), ("TOPK", 8), ("MAXR", 16), ("MAXU", 128),
                                  ("PART", 2), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_down")
        dn_fn1, dn_t1 = glm.rendered(dn1)
        dn_fn2, dn_t2 = glm.rendered(dn2h)
        dn_tpl = glm.moe_down_template(dn_t1)
        self.assertEqual(dn_tpl, glm.moe_down_template(dn_t2))
        self.assertTrue(dn_tpl.startswith(glm.MOE_DOWN_HEADER))
        self.assertIn("typename OUT_T", dn_tpl)
        self.assertEqual(
            glm.moe_down_instantiation(dn1, dn_fn1),
            f'moeDown("moe_down_1", "{dn_fn1}", "<2048, 4096, 4, 8, 16, 128, 1, 4, 16, 8, bfloat16_t>")',
        )
        self.assertEqual(
            glm.moe_down_instantiation(dn2h, dn_fn2),
            f'moeDown("moe_down_2h", "{dn_fn2}", "<1024, 4096, 4, 8, 16, 128, 2, 4, 16, 8, float>")',
        )
        committed_lines = glm.NAMES.read_text().splitlines()
        self.assertEqual(sum(line.startswith('    moeGateup("moe_gateup_') for line in committed_lines), 3)
        self.assertEqual(sum(line.startswith('    moeDown("moe_down_') for line in committed_lines), 3)
        self.assertFalse(any('.key = "moe_gateup_' in line or '.key = "moe_down_' in line for line in committed_lines))

    def test_gemv_templates_unify_gemv_t_and_gemv_scores_tilings(self):
        inp = [Arg("X", "bfloat16", 64, 2), Arg("M", "bfloat16", 64, 2)]
        out = [Arg("OUT", "bfloat16", 64, 2)]
        body = "  OUT[0] = X[0];\n"
        gt1 = glm.Spec("gemv_t_igate", "tf_glm5_gemv_t_rows_x", body, inp, out,
                       template=[("T", "bfloat16"), ("BM", 1), ("BN", 2), ("SM", 8), ("SN", 4), ("TM", 4), ("TN", 4)],
                       shares="gemv_t")
        gt2 = glm.Spec("gemv_t_values", "tf_glm5_gemv_t_rows_x", body, inp, out,
                       template=[("T", "bfloat16"), ("BM", 1), ("BN", 4), ("SM", 8), ("SN", 4), ("TM", 4), ("TN", 4)],
                       shares="gemv_t")
        gt_fn1, gt_t1 = glm.rendered(gt1)
        gt_fn2, gt_t2 = glm.rendered(gt2)
        gt_tpl = glm.gemv_t_template(gt_t1)
        self.assertEqual(gt_tpl, glm.gemv_t_template(gt_t2))
        self.assertTrue(gt_tpl.startswith(glm.GEMV_T_HEADER))
        self.assertIn("[[kernel]] void tf_glm5_gemv_t_rows(", gt_tpl)
        self.assertEqual(
            glm.gemv_t_instantiation(gt2, gt_fn2),
            f'gemvT("gemv_t_values", "{gt_fn2}", "<bfloat16_t, 1, 4, 8, 4, 4, 4>")',
        )

        gs1 = glm.Spec("gemv_scores_lt4", "tf_glm5_gemv_rows_y", body, inp, out,
                       template=[("T", "bfloat16"), ("BM", 1), ("BN", 8), ("SM", 1), ("SN", 32), ("TM", 1), ("TN", 4)],
                       shares="gemv_scores")
        gs2 = glm.Spec("gemv_scores", "tf_glm5_gemv_rows_y", body, inp, out,
                       template=[("T", "bfloat16"), ("BM", 4), ("BN", 1), ("SM", 1), ("SN", 32), ("TM", 4), ("TN", 4)],
                       shares="gemv_scores")
        gs_fn1, gs_t1 = glm.rendered(gs1)
        gs_fn2, gs_t2 = glm.rendered(gs2)
        gs_tpl = glm.gemv_scores_template(gs_t1)
        self.assertEqual(gs_tpl, glm.gemv_scores_template(gs_t2))
        self.assertTrue(gs_tpl.startswith(glm.GEMV_SCORES_HEADER))
        self.assertIn("[[kernel]] void tf_glm5_gemv_rows(", gs_tpl)
        self.assertEqual(
            glm.gemv_scores_instantiation(gs2, gs_fn2),
            f'gemvScores("gemv_scores", "{gs_fn2}", "<bfloat16_t, 4, 1, 1, 32, 4, 4>")',
        )
        committed_lines = glm.NAMES.read_text().splitlines()
        self.assertEqual(sum(line.startswith('    gemvT("gemv_t_') for line in committed_lines), 2)
        self.assertEqual(sum(line.startswith('    gemvScores("gemv_scores') for line in committed_lines), 3)
        self.assertFalse(any('.key = "gemv_' in line for line in committed_lines))

    def test_handwritten_glm_ownership_distinguished_from_generated(self):
        committed = glm.NAMES.read_text()
        generated_paths = {glm.OUT / name for name in sorted(p.name for p in glm.OUT.glob("*.metal") if p.name not in glm.HANDWRITTEN)}
        overlap, missing_hw, extra = glm.check_ownership({p: "" for p in generated_paths}, glm.OUT)
        self.assertEqual(overlap, [])
        self.assertEqual(missing_hw, [])
        self.assertEqual(extra, [])
        for name in glm.HANDWRITTEN:
            self.assertNotIn(f'@embedFile("{name}")', committed)
        # Dropping a generated file from the expected set must still be flagged as extra.
        dropped = next(iter(sorted(generated_paths)))
        _, _, extra_after_drop = glm.check_ownership({p: "" for p in generated_paths if p != dropped}, glm.OUT)
        self.assertEqual(extra_after_drop, [dropped])


class PrefillGenerationTest(unittest.TestCase):
    def text(self, header, threads=128):
        # Only file expansion is replaced: Variant.text and reserve_threads remain the production path.
        with mock.patch.object(prefill, "header", return_value=header):
            return variant(threads).text()

    def test_empty_header_inserts_once_without_changing_other_bytes(self):
        plain = self.text("", threads=0)
        reserved = self.text("")
        self.assertEqual(reserved, plain.replace("[[kernel]] void", attribute(128) + "[[kernel]] void", 1))
        self.assertEqual(reserved.count("max_total_threads_per_threadgroup"), 1)

    def test_already_reserved_header_is_preserved_byte_for_byte(self):
        self.assertEqual(self.text(attribute(128)), self.text(""))

    def test_conflicting_and_repeated_reservations_fail_closed(self):
        for label, header in (("conflicting", attribute(64)), ("repeated", attribute(128) * 2)):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "conflicting or repeated"):
                self.text(header)


class RunnerTest(unittest.TestCase):
    def test_kernel_path_for_unreserved_and_reserved_variants(self):
        for threads in (0, 128):
            with self.subTest(threads=threads):
                mx = RecordingMLX()
                runner = prefill.Runner(mx)
                with mock.patch.object(prefill, "header", return_value=""):
                    first = runner.kernel(variant(threads))
                    second = runner.kernel(variant(threads))
                self.assertIs(first, second)
                self.assertEqual(len(mx.fast.calls), 1)
                call = mx.fast.calls[0]
                self.assertEqual(call["name"], "tf_unit")
                self.assertEqual(call["input_names"], ["X"])
                self.assertEqual(call["output_names"], ["OUT"])
                self.assertEqual(call["source"], "  OUT[0] = X[0];\n")
                self.assertEqual(call["header"], attribute(threads) if threads else "")
                self.assertEqual(call["header"].count("max_total_threads_per_threadgroup"), bool(threads))


if __name__ == "__main__":
    unittest.main()
