"""Negative compiler-diagnostic reproductions and legal assembled Metal syntax controls."""
from pathlib import Path
import unittest
import metal_lint as m

FIXTURES = Path(__file__).with_name("fixtures") / "metal_lint"


class MetalLint(unittest.TestCase):
    def test_supplied_diagnostic_classes(self):
        expected = {"threadgroup": ("threadgroup-scope", [3, 4, 5]),
                    "inputs": ("input-width", [3, 3]), "inverse": ("unknown-index", [3])}
        for name, (rule, lines) in expected.items():
            with self.subTest(name=name):
                findings = m.lint((FIXTURES / (name + ".metal")).read_text())
                self.assertEqual([(f.rule, f.line) for f in findings], [(rule, n) for n in lines])

    def test_exact_assembled_line_numbers_survive_comments_and_strings(self):
        text = '\n' * 117 + '/* threadgroup float fake[2];\nignored() */\n'
        text += 'inline void f() {\n threadgroup float x[4];\n}\n'
        self.assertEqual([(f.rule, f.line) for f in m.lint(text)], [("threadgroup-scope", 121)])

    def test_legal_kernel_storage_helper_reference_and_linear_simd_indices(self):
        text = '''inline void helper(threadgroup float (&scratch)[16]) { scratch[0] = 1; }
[[kernel, max_total_threads_per_threadgroup(32)]] void rows(
 device float* out [[buffer(0)]], uint2 grid [[thread_position_in_grid]],
 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
 threadgroup float scratch[16]; helper(scratch); out[grid.x] = fma(scratch[lane], 2.0f, 1.0f);
}'''
        self.assertEqual(m.lint(text), [])

    def test_scalar_vector_and_stage_inputs(self):
        for attrs in [("thread_position_in_grid", "threads_per_threadgroup"), ("stage_in", "stage_in")]:
            source = f'kernel void f(uint x [[{attrs[0]}]], uint3 y [[{attrs[1]}]]) {{}}'
            self.assertEqual(len([f for f in m.lint(source) if f.rule == "input-width"]), 2 if attrs[0] != attrs[1] else 1)

    def test_unknown_calls_and_forward_definitions(self):
        self.assertEqual([f.name for f in m.lint('kernel void f() { missing(1); }')], ["missing"])
        self.assertEqual(m.lint('kernel void f() { helper(1); } inline float helper(float x) {return sqrt(x);}'), [])

    def test_indexed_identifier_is_function_scoped(self):
        text = 'void other(device float* inverse) { inverse[0] = 0; } kernel void f() { inverse[0] = 1; }'
        self.assertEqual([f.name for f in m.lint(text)], ["inverse"])
        self.assertEqual(m.lint('kernel void f() {threadgroup float inverse[4]; inverse[0]=1;}'), [])

    def test_no_global_threadgroup_storage(self):
        self.assertEqual([f.rule for f in m.lint('threadgroup float bad[8];')], ["threadgroup-scope"])

    def test_template_types_and_calls(self):
        text = 'template<typename T> T convert(T x) { return as_type<T>(x); } kernel void f() { convert<float>(1); }'
        self.assertEqual(m.lint(text), [])

    def test_preprocessor_selects_balanced_active_branch_without_moving_lines(self):
        text = "#define CTRL 0\nvoid helper() {\n#if CTRL == 1\nfor(int i=0;i<2;++i) {\n#else\nfor(int i=0;i<3;++i) {\n#endif\n} }\nkernel void f() { helper(); }\n"
        self.assertEqual(m.lint(text), [])
        self.assertEqual(m.lint("#if 0\nvoid bad(){threadgroup float x[8];}\n#endif\nkernel void f(){}"), [])

    def test_macro_arguments_and_multiple_initialized_arrays(self):
        text = "#define ARGS device float* M [[buffer(0)]]\nkernel void f(ARGS) { float a[2]={0,0}, b[2]={1,1}; M[0]=a[0]+b[0]; }"
        self.assertEqual(m.lint(text), [])
        text = "#define FN(T,N) T N(T x) { return x; }\nFN(float, helper)\nkernel void f() {helper(1);}"
        self.assertEqual(m.lint(text), [])

    def test_fixed_standard_methods_do_not_hide_unknown_member_calls(self):
        self.assertEqual([f.name for f in m.lint("kernel void f() { object.misspelled(); }")], ["misspelled"])

    def test_macro_lifetime_ends_at_undef(self):
        text = "#define VALUE(x) (x)\nkernel void f() { VALUE(1); }\n#undef VALUE\nkernel void g() { VALUE(1); }"
        self.assertEqual([(f.name, f.line) for f in m.lint(text)], [("VALUE", 4)])

    def test_stage_struct_and_alias_dimensions(self):
        text = "struct Inputs {uint3 grid; uint2 local;}; kernel void f(Inputs in [[stage_in]]) {}"
        self.assertEqual([f.rule for f in m.lint(text)], ["input-width"])
        text = "using Position=uint3; kernel void f(Position p [[thread_position_in_grid]], uint q [[threads_per_threadgroup]]) {}"
        self.assertEqual(len(m.lint(text)), 2)

    def test_unsupported_conditions_fail_closed(self):
        with self.assertRaises(ValueError):
            m.lint("#if feature_query(1)\nkernel void f(){}\n#endif")


if __name__ == "__main__":
    unittest.main()
