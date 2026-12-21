#!/usr/bin/env python3
"""Unit tests for tools/gpu_static_guard.py covering PTX, Metal, Vulkan, GB10 sync, spec-cliff, and diff."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import gpu_static_guard as gsg


class PtxGuardTests(unittest.TestCase):
    """Verify sm_120/sm_121 PTX addressing, async-proxy, and elect.sync static rules."""

    def test_s32_mul_lo_address_wrap_caught_and_mul_wide_passes(self) -> None:
        bad_ptx = (
            ".visible .entry kv_addr_bad() {\n"
            "  mul.lo.s32 %r4, %r1, %r2;\n"
            "  cvt.s64.s32 %rd5, %r4;\n"
            "  add.s64 %rd6, %rd0, %rd5;\n"
            "}\n"
        )
        hits = gsg.scan_ptx_text("bad.ptx", bad_ptx, True)
        self.assertEqual([h.rule for h in hits], ["ptx-s32-addr-wrap"])

        good_ptx = (
            ".visible .entry kv_addr_ok() {\n"
            "  mul.wide.s32 %rd5, %r1, %r2;\n"
            "  add.s64 %rd6, %rd0, %rd5;\n"
            "}\n"
        )
        self.assertEqual(gsg.scan_ptx_text("ok.ptx", good_ptx, True), [])

    def test_tcgen05_and_cp_async_bulk_proxy_and_mbarrier_order(self) -> None:
        bad_ptx = (
            ".visible .entry async_bad() {\n"
            "  st.shared.b32 [%r1], %r2;\n"
            "  tcgen05.cp.cta_group::1.128x256b [%r3], %rd4;\n"
            "  cp.async.bulk.shared::cta.global [%r5], [%rd6], 128;\n"
            "}\n"
        )
        rules = {h.rule for h in gsg.scan_ptx_text("async_bad.ptx", bad_ptx, True)}
        self.assertEqual(rules, {"ptx-proxy-fence", "ptx-tcgen05-commit", "ptx-bulk-commit-wait"})

        order_bad = (
            ".visible .entry order_bad() {\n"
            "  cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd2], 64, [%r3];\n"
            "  mbarrier.arrive.expect_tx.shared.b64 _, [%r3], 64;\n"
            "}\n"
        )
        self.assertEqual([h.rule for h in gsg.scan_ptx_text("order.ptx", order_bad, True)], ["ptx-mbarrier-order"])

        good_cu = (
            "__global__ void ok_bulk() {\n"
            '  asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(b));\n'
            '  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n'
            '  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], 64;" :: "r"(m));\n'
            '  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];"\n'
            '               :: "r"(s), "l"(g), "r"(m));\n'
            '  asm volatile("tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2;" :: "r"(d), "l"(x), "l"(y));\n'
            '  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(m));\n'
            '  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(g), "r"(n));\n'
            "}\n"
        )
        self.assertEqual(gsg.scan_ptx_text("ok.cu", good_cu, False), [])

    def test_elect_sync_combined_with_laneid_caught(self) -> None:
        bad = (
            ".visible .entry elect_bad() {\n"
            "  elect.sync %r0|%p0, 0xffffffff;\n"
            "  mov.u32 %r1, %laneid;\n"
            "}\n"
        )
        self.assertEqual([h.rule for h in gsg.scan_ptx_text("elect.ptx", bad, True)], ["ptx-elect-laneid"])


class MetalAndVulkanGuardTests(unittest.TestCase):
    """Verify Metal scale promotion/affine lint and Vulkan timestamp/MoE WAR guards."""

    def test_metal_fp16_scale_in_fp32_acc_and_mixed_affine_scale(self) -> None:
        bad_metal = (
            "kernel void bad_qmm(const device bfloat* scales [[buffer(0)]],\n"
            "                    const device half* biases [[buffer(1)]]) {\n"
            "  half group_scale = half(scales[0]);\n"
            "  float acc = 0.0f;\n"
            "  acc += 1.5f * group_scale;\n"
            "}\n"
        )
        rules = {h.rule for h in gsg.scan_metal_text("bad.metal", bad_metal)}
        self.assertEqual(rules, {"metal-fp16-scale-in-fp32-acc", "metal-mixed-affine-scale"})

        good_metal = (
            "kernel void ok_qmm(const device bfloat* scales [[buffer(0)]],\n"
            "                   const device bfloat* biases [[buffer(1)]]) {\n"
            "  half group_scale = half(scales[0]);\n"
            "  float acc = 0.0f;\n"
            "  acc += 1.5f * float(group_scale);\n"
            "}\n"
        )
        self.assertEqual(gsg.scan_metal_text("ok.metal", good_metal), [])

    def test_vulkan_timestamp_pool_limit_and_moe_war(self) -> None:
        bad_ts = "pub const max_timestamp_queries = 4096;\ncmdWriteTimestamp(cb, pool, 4096);\n"
        hits = gsg.scan_vulkan_text("gpu.zig", bad_ts)
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h.rule == "vulkan-ts-pool-limit" for h in hits))

        ok_ts = "pub const max_timestamp_queries = 256;\ncmdWriteTimestamp(cb, pool, 255);\n"
        self.assertEqual(gsg.scan_vulkan_text("gpu.zig", ok_ts), [])

        bad_comp = (
            "shared float expert_buf[256];\n"
            "void main() {\n"
            "  float x = expert_buf[gl_LocalInvocationIndex];\n"
            "  expert_buf[gl_LocalInvocationIndex] = x + 1.0;\n"
            "}\n"
        )
        self.assertEqual([h.rule for h in gsg.scan_vulkan_text("moe.comp", bad_comp)], ["vulkan-moe-war"])

        ok_comp = (
            "shared float expert_buf[256];\n"
            "void main() {\n"
            "  float x = expert_buf[gl_LocalInvocationIndex];\n"
            "  barrier();\n"
            "  expert_buf[gl_LocalInvocationIndex] = x + 1.0;\n"
            "}\n"
        )
        self.assertEqual(gsg.scan_vulkan_text("moe.comp", ok_comp), [])

        bad_host = "fn dispatchMoe() void {\n  vkCmdDispatch(cb, 8, 1, 1);\n  vkCmdDispatch(cb, 8, 1, 1);\n}\n"
        self.assertEqual([h.rule for h in gsg.scan_vulkan_text("moe_host.zig", bad_host)], ["vulkan-moe-war"])

        ok_host = (
            "fn dispatchMoe() void {\n"
            "  vkCmdDispatch(cb, 8, 1, 1);\n"
            "  vkCmdPipelineBarrier(cb, 0, 0, 0, 0, null, 0, null, 0, null);\n"
            "  vkCmdDispatch(cb, 8, 1, 1);\n"
            "}\n"
        )
        self.assertEqual(gsg.scan_vulkan_text("moe_host.zig", ok_host), [])


class ReceiptSpecCliffAndDiffTests(unittest.TestCase):
    """Verify GB10 blocking sync receipts, B=1..16 spec-cliff detector, and --diff --ci-gate exit 3."""

    def test_spark_blocking_sync_and_bench_card(self) -> None:
        bad_doc = {"target": "sm_121", "chip": "GB10", "speculative_lookup": True, "benchmark_card": True}
        rules = {h.rule for h in gsg.scan_spark_sync_json("bad.json", bad_doc)}
        self.assertEqual(rules, {"spark-blocking-sync", "bench-card-lookup-corpus", "bench-card-split"})

        ok_doc = {
            "target": "sm_121",
            "cuda_ctx_flags": "CU_CTX_SCHED_BLOCKING_SYNC",
            "speculative_lookup": True,
            "lookup_corpus": "public-code-v1",
            "benchmark_card": True,
            "cold_fresh_prose": True,
            "reuse_edit_split": True,
        }
        self.assertEqual(gsg.scan_spark_sync_json("ok.json", ok_doc), [])

        bad_cu = "// sm_121 timing\ncuCtxCreate(&ctx, CU_CTX_SCHED_SPIN, dev);\n"
        self.assertEqual([h.rule for h in gsg.scan_spark_sync_code("t.cu", bad_cu)], ["spark-blocking-sync"])

        ok_cu = "// sm_121 timing\ncuCtxCreate(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev);\n"
        self.assertEqual(gsg.scan_spark_sync_code("t.cu", ok_cu), [])

    def test_spec_cliff_detector_catches_15pct_jump_within_b1_16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sweep.json"
            p.write_text(json.dumps({
                "rows": [
                    {"series": "qwen", "B": 1, "verify_ms": 10.0},
                    {"series": "qwen", "B": 2, "verify_ms": 10.8},
                    {"series": "qwen", "B": 4, "verify_ms": 13.0},
                    {"series": "qwen", "B": 8, "verify_ms": 14.0},
                    {"series": "qwen", "B": 32, "verify_ms": 50.0},
                ],
            }), encoding="utf-8")
            hits = gsg.scan_spec_cliff(p, 15.0)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].rule, "spec-cliff")
            self.assertIn("B=2->4", hits[0].message)

    def test_profiler_diff_ci_gate_exits_3_and_ignores_renamed_or_new_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base.json"
            cand = Path(td) / "cand.json"
            base.write_text(json.dumps({"rows": [
                {"name": "sdpa_decode", "mean_ms": 10.0},
                {"name": "qmm_q4", "mean_ms": 20.0},
                {"name": "old_kernel_name", "mean_ms": 5.0},
            ]}), encoding="utf-8")
            cand.write_text(json.dumps({"rows": [
                {"name": "sdpa_decode", "mean_ms": 10.4},
                {"name": "qmm_q4", "mean_ms": 22.0},
                {"name": "renamed_kernel_name", "mean_ms": 99.0},
                {"name": "brand_new_kernel", "mean_ms": 50.0},
            ]}), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail = gsg.main(["--diff", str(base), str(cand), "--ci-gate", "5.0", "--json"])
            self.assertEqual(rc_fail, 3)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_pass = gsg.main(["diff", str(base), str(cand), "--ci-gate", "15.0", "--json"])
            self.assertEqual(rc_pass, 0)

            csv_base = Path(td) / "base.csv"
            csv_cand = Path(td) / "cand.csv"
            csv_base.write_text("name,tok_s\ndecode_q4,100.0\n", encoding="utf-8")
            csv_cand.write_text("name,tok_s\ndecode_q4,90.0\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_tps = gsg.main(["--diff", str(csv_base), str(csv_cand), "--ci-gate", "5.0"])
            self.assertEqual(rc_tps, 3)

            rep = gsg.diff_receipts(base, cand, 5.0)
            self.assertEqual(rep["matched"], 2)
            self.assertEqual(rep["ignored_added"], 2)
            self.assertEqual(rep["ignored_removed"], 1)
            self.assertEqual(len(rep["regressions"]), 1)
            self.assertEqual(rep["regressions"][0]["row"], "qmm_q4")

    def test_diff_preserves_distinct_shapes_and_rejects_ambiguous_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "b.json"
            cand = Path(td) / "c.json"
            base.write_text(json.dumps({"rows": [
                {"name": "gemv", "shape": [1, 256], "mean_ms": 1.0},
                {"name": "gemv", "shape": [16, 256], "mean_ms": 2.0},
            ]}), encoding="utf-8")
            cand.write_text(json.dumps({"rows": [
                {"name": "gemv", "shape": [1, 256], "mean_ms": 2.0},
                {"name": "gemv", "shape": [16, 256], "mean_ms": 2.0},
            ]}), encoding="utf-8")
            rep = gsg.diff_receipts(base, cand, 5.0)
            self.assertFalse(rep["passed"])
            self.assertEqual(rep["matched"], 2)
            self.assertEqual(len(rep["regressions"]), 1)
            self.assertIn("[1,256]", rep["regressions"][0]["row"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gsg.main(["--diff", str(base), str(cand), "--ci-gate", "5.0"]), 3)

            dup = Path(td) / "dup.json"
            dup.write_text(json.dumps({"rows": [
                {"name": "gemv", "shape": [1, 256], "mean_ms": 1.0},
                {"name": "gemv", "shape": [1, 256], "mean_ms": 2.0},
            ]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                gsg.diff_receipts(dup, cand, 5.0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(gsg.main(["diff", str(dup), str(cand), "--ci-gate", "5.0"]), 2)

    def test_nan_inf_negative_gates_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "b.json"
            cand = Path(td) / "c.json"
            base.write_text(json.dumps({"rows": [{"name": "k", "mean_ms": 1.0}]}), encoding="utf-8")
            cand.write_text(json.dumps({"rows": [{"name": "k", "mean_ms": 2.0}]}), encoding="utf-8")
            for bad in ("nan", "inf", "-inf", "-1.0"):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm1:
                        gsg.main(["--diff", str(base), str(cand), "--ci-gate", bad])
                self.assertEqual(cm1.exception.code, 2)
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm2:
                        gsg.main(["diff", str(base), str(cand), "--ci-gate", bad])
                self.assertEqual(cm2.exception.code, 2)
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm3:
                        gsg.main(["spec-cliff", str(base), "--threshold", bad])
                self.assertEqual(cm3.exception.code, 2)
            for val in (float("nan"), float("inf"), -0.1):
                with self.assertRaises(ValueError):
                    gsg.diff_receipts(base, cand, val)
                with self.assertRaises(ValueError):
                    gsg.scan_spec_cliff(base, val)


if __name__ == "__main__":
    unittest.main()
