#!/usr/bin/env python3
"""Fixtures for pdl_early_loads.py: early reads and waits a path can skip fail; later reads and weight copies pass."""
import os
import sys
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdl_early_loads as p  # noqa: E402


COPY = "LDGSTS.E.BYPASS.128 [R7], desc[UR10][R4.64]"
COPIES = (COPY, "UBLKCP.S.G [UR8], [UR4], UR6", "UTMALDG.2D [UR8], [UR4]")
LOAD = "LDG.E R4, desc[UR4][R2.64]"
READS = (LOAD, "LDG.E.CONSTANT R4, desc[UR14][R2.64]", "LD.E R4, desc[UR4][R2.64]", "ULDG.E UR4, desc[UR6][UR8.64]")
QMMF = "_ZN7tf_qmmf11qmmf_kernelILi%dELi%dELi%dELi%dELi%dELi%dELb%dELb%dELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
# qmmf_kernel<MODE, BM, BN, WM, WN, STAGES, F32, CLUSTER, FUSE>: FP4, MXFP8, BF16 decode tiles and a 128x128 prompt tile
WEIGHT_FIRST = ("tf_route_logits_w1", "tf_route_logits_eb2_k256", "tf_route_logits_eb4_k128",
                QMMF % (0, 16, 64, 1, 4, 4, 0, 0), QMMF % (2, 16, 64, 1, 4, 4, 1, 1), QMMF % (4, 16, 16, 1, 2, 4, 0, 1),
                QMMF % (2, 128, 128, 2, 4, 3, 1, 0))
DEPENDENT = ("tf_route_logits", "tf_route_logits_wide", "tf_route_logits_few", "tf_route_topk", "tf_route_topk_plan_r8",
             "tf_route_logits_w1_extra", "xtf_route_logits_w1", "tf_route_logits_eb2_k128", "tf_route_logits_eb4_k256",
             "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif")
PLAIN = ("tf_route_logits_m32", "tf_route_logits_m64", "tf_route_logits_slice", "tf_route_logits_topk_bm128",
         "tf_route_topk_warp", "tf_route_topk_warp_ep", "tf_route_fused_decode", "tf_route_fused_decode_v2",
         "_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", "tf_qmmf_shared64",
         "tf_qmmf_native_fp4_check", "tf_qmmf_bf16_narrow8_bm64", "tf_qmmf_bf16_narrow48_wk2",
         "tf_qmmf_bf16_narrow48_wk4", "tf_qmmf_bf16_prompt_k64_smtot", "tf_qmmf_reduce_cols")
NEAR_PLAIN = ("tf_route_topk_plan_r8", "tf_route_logits", "tf_qmmf_reduce_cols_extra", "tf_qmmf_bf16_narrow48_wk8",
              "tf_route_fused_decode_v3")


def dump(arch, fn, *lines):
    body = "\n".join(f"        /*{i * 16:04x}*/  {x} ;" for i, x in enumerate(lines))
    return f"\tcode for sm_{arch}\n\t\tFunction : {fn}\n{body}\n"


class Scan(unittest.TestCase):
    def check(self, text, problems, functions=1):
        got, n = p.scan(text)
        self.assertEqual(len(got), problems, got)
        self.assertEqual(n, functions)

    def test_read_after_wait_passes(self):
        self.check(dump(121, "tf_glm_a", "ACQBULK", "LDG.E.CONSTANT R4, desc[UR14][R2.64]"), 0)

    def test_constant_load_before_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "LDG.E.CONSTANT R4, desc[UR14][R2.64]", "ACQBULK"), 1)

    def test_generic_load_before_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "LD.E R4, desc[UR4][R2.64]", "ACQBULK"), 1)

    def test_texture_load_before_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "TLD.SCR.LZ R0, R2, R4", "ACQBULK"), 1)

    def test_shared_and_constant_bank_loads_pass(self):
        banks = ("LDS R4, [R2]", "LDC R1, c[0x0][0x37c]", "ULDC UR4, c[0x0][0x208]")
        self.check(dump(121, "tf_glm_a", *banks, "ACQBULK"), 0)

    def test_weight_first_copies_pass(self):
        self.check(dump(121, "_ZN7tf_qmmf11qmmf_kernelILi2E", COPY, "ACQBULK"), 0)
        self.check(dump(121, "glm_mm16_rows", COPY, "ACQBULK"), 0)

    def test_copies_elsewhere_fail(self):
        self.check(dump(121, "glm_mm_reduce", COPY, "ACQBULK"), 1)

    def test_plain_only_kernels_skipped(self):
        self.check(dump(121, "tf_qmmf_shared64", COPY, "LDG.E R4, desc[UR4][R2.64]"), 0, 0)

    def test_a_dependent_kernel_without_its_wait_fails(self):
        self.check(dump(121, "glm_mm16_16", COPY, "LDG.E R4, desc[UR4][R2.64]"), 1)

    def test_predicated_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "@P0 ACQBULK", "LDG.E R4, desc[UR4][R2.64]"), 1)

    def test_branch_past_the_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "@P0 BRA 0x30", "ACQBULK", "NOP", "LDG.E R4, desc[UR4][R2.64]"), 1)
        self.check(dump(121, "glm_mm16_rows", COPY, "BRA.U !UP0, 0x30", "ACQBULK", "LDG.E R4, desc[UR4][R2.64]"), 1)

    def test_indirect_branch_before_the_wait_fails(self):
        self.check(dump(121, "tf_glm_a", "BRX R4 -0x20", "ACQBULK"), 1)

    def test_branch_to_exit_or_within_the_prologue_passes(self):
        self.check(dump(121, "tf_glm_a", "@P0 BRA 0x20", "ACQBULK", "EXIT"), 0)
        self.check(dump(121, "glm_mm16_rows", COPY, "BRA.U UP0, 0x0", "ACQBULK", "LDG.E R4, desc[UR4][R2.64]"), 0)

    def test_router_and_qmmf_weight_copies_pass(self):
        for fn in WEIGHT_FIRST:
            for copy in COPIES:
                with self.subTest(fn=fn, copy=copy):
                    self.check(dump(121, fn, copy, "ACQBULK", LOAD), 0)

    def test_router_and_qmmf_reads_before_wait_fail(self):
        for fn in WEIGHT_FIRST:
            for read in READS:
                with self.subTest(fn=fn, read=read):
                    self.check(dump(121, fn, COPY, read, "ACQBULK"), 1)

    def test_router_and_qmmf_wait_a_path_can_skip_fails(self):
        for fn in WEIGHT_FIRST:
            with self.subTest(fn=fn):
                self.check(dump(121, fn, COPY, LOAD), 1)
                self.check(dump(121, fn, COPY, "@P0 ACQBULK", LOAD), 1)
                self.check(dump(121, fn, COPY, "@P0 BRA 0x30", "ACQBULK", LOAD), 1)

    def test_copies_in_other_router_and_qmmf_kernels_fail(self):
        for fn in DEPENDENT:
            for copy in COPIES:
                with self.subTest(fn=fn, copy=copy):
                    self.check(dump(121, fn, copy, "ACQBULK"), 1)

    def test_plain_router_and_qmmf_entries_skipped(self):
        for fn in PLAIN:
            with self.subTest(fn=fn):
                self.check(dump(121, fn, COPY, LOAD), 0, 0)

    def test_names_near_plain_entries_checked(self):
        for fn in NEAR_PLAIN:
            with self.subTest(fn=fn):
                self.check(dump(121, fn, LOAD), 1)

    def test_pre_pdl_targets_skipped(self):
        self.check(dump(80, "tf_glm_a", "LDG.E R4, desc[UR4][R2.64]"), 0, 0)


class Main(unittest.TestCase):
    def test_no_images_is_usage(self):
        self.assertEqual(p.main(["pdl_early_loads.py", "cuobjdump"]), 2)

    def check_disassembler_refusal(self, returncode, stdout="", stderr=""):
        tool, image = "cuobjdump", "x.fatbin"
        command = [tool, "-sass", image]
        result = CompletedProcess(command, returncode, stdout, stderr)
        with patch.object(p.subprocess, "run", return_value=result) as run:
            self.assertEqual(p.main(["pdl_early_loads.py", tool, image]), 1)
        run.assert_called_once_with(command, capture_output=True, text=True)

    def test_failed_tool_fails(self):
        # A clean dump passes if the exit status is ignored.
        self.check_disassembler_refusal(1, stdout=dump(121, "tf_glm_a", "ACQBULK"), stderr="disassembly failed")

    def test_empty_dump_fails(self):
        self.check_disassembler_refusal(0)


if __name__ == "__main__":
    unittest.main()
