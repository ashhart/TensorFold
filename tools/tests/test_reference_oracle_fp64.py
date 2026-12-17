"""Tests for the measuring-only fp64 reference oracle harness (tools/reference_oracle.py)."""
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import reference_oracle as ro


class ReferenceOracleFp64Test(unittest.TestCase):
    def test_bf16_round_to_nearest_even_and_ulp_distance(self):
        # 1.0 in BF16 is 0x3F80; 1.0 + 2^-7 is 0x3F81; midpoint 1.0 + 2^-8 ties to even -> 0x3F80.
        self.assertEqual(ro.f64_to_bf16_u16(1.0), 0x3F80)
        self.assertEqual(ro.f64_to_bf16_u16(1.0 + 2.0**-8), 0x3F80)
        # 1.0 + 2^-7 + 2^-8 ties to even -> 0x3F82.
        self.assertEqual(ro.f64_to_bf16_u16(1.0 + 2.0**-7 + 2.0**-8), 0x3F82)
        self.assertEqual(ro.bf16_ulp_distance(0x0000, 0x8000), 0)
        self.assertEqual(ro.bf16_ulp_distance(0x3F80, 0x3F82), 2)
        self.assertEqual(ro.bf16_ulp_distance(0x8001, 0x0001), 2)

    def test_bf16_overflow_rounds_to_signed_infinity(self):
        mid = float(2**128 - 2**119)
        below = math.nextafter(mid, 0.0)
        above = math.nextafter(mid, math.inf)
        self.assertEqual(ro.f64_to_bf16_u16(below), 0x7F7F)
        self.assertEqual(ro.f64_to_bf16_u16(mid), 0x7F80)
        self.assertEqual(ro.f64_to_bf16_u16(above), 0x7F80)
        self.assertEqual(ro.f64_to_bf16_u16(float(2**128)), 0x7F80)
        self.assertEqual(ro.f64_to_bf16_u16(-below), 0xFF7F)
        self.assertEqual(ro.f64_to_bf16_u16(-mid), 0xFF80)
        self.assertEqual(ro.f64_to_bf16_u16(-above), 0xFF80)
        self.assertEqual(ro.f64_to_bf16_u16(-float(2**128)), 0xFF80)

    def test_swiglu_fp32_exact_beats_bf16_silu_node(self):
        res = ro.measure_swiglu()
        self.assertGreater(res["fp32_exact"]["correctly_rounded_pct"], res["bf16_silu_node"]["correctly_rounded_pct"])
        self.assertLessEqual(res["fp32_exact"]["max_ulp"], res["bf16_silu_node"]["max_ulp"])
        verdict = ro.evaluate_gate(res["bf16_silu_node"], res["fp32_exact"])
        self.assertTrue(verdict["passed"])
        reverse = ro.evaluate_gate(res["fp32_exact"], res["bf16_silu_node"])
        self.assertFalse(reverse["passed"])

    def test_fp8_and_nvfp4_oracles_are_deterministic_and_bounded(self):
        fp8_a = ro.measure_fp8_scale_order()
        fp8_b = ro.measure_fp8_scale_order()
        self.assertEqual(fp8_a, fp8_b)
        self.assertGreater(fp8_a["fp8_global_f32"]["correctly_rounded_pct"], fp8_a["bf16_prescaled_e4m3"]["correctly_rounded_pct"])
        nv4 = ro.measure_nvfp4_scale_order()
        self.assertEqual(set(nv4), {"nvfp4_per_weight_global", "nvfp4_epilogue_global"})
        self.assertGreaterEqual(nv4["nvfp4_per_weight_global"]["correctly_rounded_pct"], 80.0)

    def test_evaluate_gate_enforces_plus_one_ulp_bound(self):
        base = {"correctly_rounded_pct": 90.0, "max_ulp": 1}
        ok = {"correctly_rounded_pct": 95.0, "max_ulp": 2}
        bad_ulp = {"correctly_rounded_pct": 99.0, "max_ulp": 3}
        self.assertTrue(ro.evaluate_gate(base, ok)["passed"])
        self.assertFalse(ro.evaluate_gate(base, bad_ulp)["passed"])

    def test_cli_pair_compare_depth_guard_and_atomic_output(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "oracle.json"
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                rc = ro.main(["--suite", "all", "--pair", "swiglu:bf16_silu_node:fp32_exact", "--output", str(out_path)])
            self.assertEqual(rc, 0)
            saved = ro.load_json_bounded(out_path)
            self.assertTrue(saved["pair_gates"]["swiglu:bf16_silu_node:fp32_exact"]["passed"])
            self.assertEqual([p.name for p in Path(td).iterdir() if p.name.startswith(".reference_oracle_")], [])

            # Re-comparing against identical saved report passes; inverted pair fails with exit 1.
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(ro.main(["--suite", "all", "--compare", str(out_path)]), 0)
                self.assertEqual(ro.main(["--suite", "swiglu", "--pair", "swiglu:fp32_exact:bf16_silu_node"]), 1)

            deep = Path(td) / "deep.json"
            deep.write_text("{" * 129 + "}" * 129, encoding="utf-8")
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as ctx:
                    ro.main(["--suite", "swiglu", "--compare", str(deep)])
                self.assertEqual(ctx.exception.code, 2)

            for name, body in (
                ("ovf_pos.json", "[1e400]"),
                ("ovf_neg.json", "[-1e400]"),
                ("ovf_nested.json", "{\"suites\":{\"swiglu\":[1e400,-1e400]}}"),
            ):
                p_ovf = Path(td) / name
                p_ovf.write_text(body, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "nonfinite_json_number"):
                    ro.load_json_bounded(p_ovf)

            bad_baselines = [
                {"suites": {}},
                {"schema": "tensorfold.reference_oracle.v1", "oracle_precision": "fp64", "output_dtype": "bf16", "suites": {}},
                {"schema": "tensorfold.reference_oracle.v1", "oracle_precision": "fp64", "output_dtype": "bf16", "suites": {"other": {}}},
                {"schema": "tensorfold.reference_oracle.v1", "oracle_precision": "fp64", "output_dtype": "bf16", "suites": {"swiglu": {}}},
            ]
            partial = json.loads(out_path.read_text(encoding="utf-8"))
            partial["suites"]["swiglu"].pop("fp32_exact")
            bad_baselines.append(partial)
            bad_metric = json.loads(out_path.read_text(encoding="utf-8"))
            bad_metric["suites"]["swiglu"]["fp32_exact"]["correctly_rounded_pct"] = 101.0
            bad_baselines.append(bad_metric)
            bad_ulp = json.loads(out_path.read_text(encoding="utf-8"))
            bad_ulp["suites"]["swiglu"]["fp32_exact"]["max_ulp"] = True
            bad_baselines.append(bad_ulp)
            for idx, payload in enumerate(bad_baselines):
                bp = Path(td) / f"bad_{idx}.json"
                bp.write_text(json.dumps(payload), encoding="utf-8")
                with mock.patch("sys.stderr", new_callable=io.StringIO):
                    with self.assertRaises(SystemExit) as ctx:
                        ro.main(["--suite", "swiglu", "--compare", str(bp)])
                    self.assertEqual(ctx.exception.code, 2)

            stricter = json.loads(out_path.read_text(encoding="utf-8"))
            stricter["suites"]["swiglu"]["bf16_silu_node"]["correctly_rounded_pct"] = 100.0
            strict_path = Path(td) / "stricter.json"
            strict_path.write_text(json.dumps(stricter), encoding="utf-8")
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(ro.main(["--suite", "swiglu", "--compare", str(strict_path)]), 1)


if __name__ == "__main__":
    unittest.main()
