"""Unit and pr_check integration tests for the Metal 3.1/3.2 reference-qualifier static gate."""
from pathlib import Path
import sys
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
ZIG_TOOLS_DIR = TOOLS_DIR / "zig"
if str(ZIG_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(ZIG_TOOLS_DIR))

import metal_msl3_check as mc
import pr_check as pc


class MetalMsl3CheckTests(unittest.TestCase):
    def assert_flagged(self, src, expected_count=1, expected_kind=None, expected_line=None):
        hits = mc.check_source(src, "test.metal")
        self.assertEqual(len(hits), expected_count, f"expected {expected_count} hit(s), got {hits}")
        if expected_kind is not None:
            self.assertEqual(hits[0].kind, expected_kind)
        if expected_line is not None:
            self.assertEqual(hits[0].line, expected_line)
        return hits

    def assert_clean(self, src):
        hits = mc.check_source(src, "test.metal")
        self.assertEqual(hits, [], f"unexpected findings: {hits}")

    def test_catches_unqualified_simple_and_const_params(self):
        self.assert_flagged("inline void f(float &x) { x = 1.0f; }\n", 1, "reference parameter", 1)
        self.assert_flagged("inline float g(const float& y) { return y; }\n", 1, "reference parameter", 1)

    def test_catches_multiline_signature_exact_line(self):
        src = (
            "inline void step(\n"
            "    thread float &ok,\n"
            "    const device half &also_ok,\n"
            "    float &bad_param,\n"
            "    uint n\n"
            ") {\n"
            "    bad_param += ok;\n"
            "}\n"
        )
        self.assert_flagged(src, 1, "reference parameter", 4)

    def test_catches_templated_and_nested_template_params(self):
        self.assert_flagged("inline void f(vec<float, 4> &v) { v[0] = 0.0f; }\n", 1, "reference parameter", 1)
        self.assert_flagged("inline void g(Foo<Bar<float>> &v) { (void)v; }\n", 1, "reference parameter", 1)
        self.assert_flagged(
            "template <typename T>\ninline void acc(thread long (&a)[4], T& cT) { a[0] += cT[0]; }\n",
            1,
            "reference parameter",
            2,
        )

    def test_catches_array_local_range_for_and_structured_binding_refs(self):
        self.assert_flagged("inline void f(long (&acc)[4]) { acc[0] = 0; }\n", 1, "reference parameter", 1)
        self.assert_flagged(
            "kernel void k(thread S dg, thread S du, uint v) {\n"
            "    const TfExl3Expert& d = (v == 0u) ? dg : du;\n"
            "}\n",
            1,
            "local reference",
            2,
        )
        self.assert_flagged(
            "kernel void k() {\n    float raw[4];\n    float (&arr)[4] = raw;\n}\n",
            1,
            "local reference",
            3,
        )
        self.assert_flagged(
            "kernel void k() {\n    P p;\n    auto& [a, b] = p;\n}\n",
            1,
            "local reference",
            3,
        )
        self.assert_flagged(
            "kernel void k(thread float (&xs)[4]) {\n    for (auto& x : xs) { x += 1.0f; }\n}\n",
            1,
            "local reference",
            2,
        )

    def test_catches_lambda_params_with_auto_and_decltype(self):
        src = (
            "kernel void k() {\n"
            "    auto finish = [&](auto& acc_b, uint n) { acc_b[0] = float(n); };\n"
            "    auto load_h = [&](decltype(h0)& hh, uint dkb) { hh[0] = float(dkb); };\n"
            "    auto stage_h = [&](const decltype(h0)& hh, uint dkb) { (void)hh; };\n"
            "}\n"
        )
        hits = self.assert_flagged(src, 3, "lambda parameter", 2)
        self.assertEqual([h.line for h in hits], [2, 3, 4])

    def test_catches_return_refs_forward_decls_and_operator_overloads(self):
        self.assert_flagged("inline float& ref_of(thread float& x) { return x; }\n", 1, "return reference", 1)
        self.assert_flagged("auto ref_of(thread float& x) -> float& { return x; }\n", 1, "return reference", 1)
        self.assert_flagged("inline void fwd_decl(float &x);\n", 1, "reference parameter", 1)
        self.assert_flagged(
            "struct V { inline void operator+=(const V& rhs) {} };\n",
            1,
            "reference parameter",
            1,
        )
        self.assert_flagged(
            "inline void f([[maybe_unused]] float &x) { (void)x; }\n",
            1,
            "reference parameter",
            1,
        )

    def test_fast_screen_soundness_on_adversarial_contexts(self):
        self.assert_flagged("inline void f(return_type &x) { (void)x; }\n", 1, "reference parameter", 1)
        self.assert_flagged("inline thread float f(float &x) { return x; }\n", 1, "reference parameter", 1)
        self.assert_flagged("inline void f(Foo<device float> &x) { (void)x; }\n", 1, "reference parameter", 1)
        self.assert_flagged(
            "kernel void k(thread float y) {\n    if (sizeof(device float) == 4) float &r = y;\n}\n",
            1,
            "local reference",
            2,
        )
        self.assert_flagged("struct S { thread float& m; S(float &x) : m(x) {} };\n", 1, "reference parameter", 1)

    def test_allows_all_explicit_metal_address_space_qualifiers(self):
        src = (
            "inline thread float& ret_ok(thread float &a) { return a; }\n"
            "inline void all_spaces(\n"
            "    thread float &a,\n"
            "    const thread float &b,\n"
            "    thread const float &c,\n"
            "    float const thread &d,\n"
            "    device const half &e,\n"
            "    const device half &f,\n"
            "    threadgroup float &g,\n"
            "    threadgroup_imageblock float &h,\n"
            "    constant Params &p,\n"
            "    ray_data Payload &r,\n"
            "    object_data Obj &o,\n"
            "    thread vec<float, 4> &v,\n"
            "    const thread vec<vec<float, 2>> &nv,\n"
            "    thread long (&acc)[4],\n"
            "    device float* &ptr_ref\n"
            ") {\n"
            "    const thread S& local_ref = s0;\n"
            "    thread auto& [u, w] = pair_val;\n"
            "    for (thread auto& item : acc) { item += 1; }\n"
            "    auto fn1 = [&](thread auto& x) { x += a; };\n"
            "    auto fn2 = [&](const thread decltype(a)& y) { (void)y; };\n"
            "}\n"
        )
        self.assert_clean(src)

    def test_ignores_bitwise_logical_address_of_comments_strings_and_macros(self):
        src = (
            "// inline void commented(float &x) {}\n"
            "/* const Foo& block_commented = a; */\n"
            "#define MACRO_REF(T) inline void mf(T &x) { \\\n"
            "    float &local_in_macro = x; \\\n"
            "}\n"
            "inline uint bits(uint a, uint b, uint mask = a & b) {\n"
            "    const constant char* msg = \"float &x; const Foo& d = a;\";\n"
            "    uint x = a & b;\n"
            "    if ((a & b) == 0u && (x & mask) != 0u) {\n"
            "        x &= mask;\n"
            "        atomic_store_explicit(&hist[x], 0u, memory_order_relaxed);\n"
            "        tensor<device float, dextents<int, 1>> t(&tg[0]);\n"
            "        float y = as_type<float>(a & b);\n"
            "        auto cb = [=, &x](thread uint& out) { out = x & mask; };\n"
            "        return a & b;\n"
            "    }\n"
            "    return x & mask;\n"
            "}\n"
        )
        self.assert_clean(src)

    def test_pr_check_change_checks_integration(self):
        bad = "inline void broken(float &x) { x = 0.0f; }\n"
        good = "inline void ok(thread float &x) { x = 0.0f; }\n"
        changelog = "## Unreleased\n\n- Fix (#99).\n"
        bad_found = pc.change_checks(
            {},
            {"zig/kernels/metal/a.metal": bad, "CHANGELOG.md": changelog},
            {"zig/kernels/metal/a.metal"},
            {"zig/kernels/metal/a.metal": [(1, bad.strip())]},
            pr=99,
        )
        self.assertEqual(len(bad_found), 1)
        self.assertEqual(bad_found[0][0], "ERROR")
        self.assertIn("Metal 3.1/3.2", bad_found[0][1])

        good_found = pc.change_checks(
            {},
            {"zig/kernels/metal/a.metal": good, "zig/kernels/metal/untouched.metal": bad, "CHANGELOG.md": changelog},
            {"zig/kernels/metal/a.metal"},
            {"zig/kernels/metal/a.metal": [(1, good.strip())]},
            pr=99,
        )
        self.assertEqual(good_found, [])

    def test_fixed_repo_metal_files_are_clean(self):
        root = TOOLS_DIR.parent
        for rel in (
            "zig/kernels/metal/inkling2_exl3/experts_exl3_v3.metal",
            "zig/kernels/metal/qwen4/gdn_chunk_nax_recur.metal",
        ):
            src = (root / rel).read_text(encoding="utf-8")
            self.assertEqual(mc.check_source(src, rel), [], f"regression in {rel}")


if __name__ == "__main__":
    unittest.main()
