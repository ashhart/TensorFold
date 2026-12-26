"""Negative compiler-diagnostic reproductions and legal assembled Metal syntax controls."""
from pathlib import Path
import unittest
import tempfile
import contextlib
import io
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

    def test_template_member_calls_keep_the_member_whitelist(self):
        text = "kernel void f() { tA.template slice<64, 128>(0, 0); p->template slice<64, 128>(0, 0); tA.template bogus<64>(0); }"
        self.assertEqual([f.name for f in m.lint(text)], ["bogus"])

    def test_metal4_cooperative_tensor_queries(self):
        text = '''#if __METAL_VERSION__ >= 400
kernel void f() {
 auto acc = op.get_destination_cooperative_tensor<float>();
 for (uint i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
 }
 acc_ptr->get_capacity(); acc_ptr->is_valid_element(0);
}
#endif'''
        self.assertEqual(m.lint(text, 400), [])

    def test_metal41_fp8_unpack(self):
        text = '''#if __METAL_VERSION__ >= 410
kernel void f() {
 packed_metal_fp8_e4m3<8> pk;
 const vec<bfloat, 8> u0 = unpack<bfloat>(pk);
 const vec<bfloat, 8> u1 = metal::unpack<bfloat>(pk);
 u0[0]; u1[0];
}
#endif'''
        self.assertEqual(m.lint(text, 410), [])
        self.assertEqual(m.lint(text.replace("unpack", "misspelled"), 410),
                         [m.Finding(4, "unknown-call", "misspelled"),
                          m.Finding(5, "unknown-call", "misspelled")])

    def test_helper_tensor_threadgroup_views(self):
        for kind in ("tensor", "tensor_view"):
            for opening in (f"{kind}<", f"{kind} <\n", f"metal::{kind}<"):
                with self.subTest(opening=opening):
                    text = ('inline void helper(threadgroup int8_t* sm_a) {\n'
                            f' {opening}threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> '
                            'tA(sm_a, dextents<int32_t, 2>(128, 16));\n'
                            '}')
                    self.assertEqual(m.lint(text, 400), [])

    def test_helper_threadgroup_storage_still_fails(self):
        text = 'inline void helper() {\n threadgroup float sm[8];\n threadgroup int x;\n}'
        self.assertEqual(m.lint(text), [m.Finding(2, "threadgroup-scope", "threadgroup"),
                                       m.Finding(3, "threadgroup-scope", "threadgroup")])

    def test_tensor_view_does_not_hide_adjacent_helper_storage(self):
        text = '''inline void helper(threadgroup int8_t* sm_a) {
 tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
 threadgroup float sm[8];
 threadgroup int x;
}'''
        self.assertEqual(m.lint(text), [m.Finding(3, "threadgroup-scope", "threadgroup"),
                                       m.Finding(4, "threadgroup-scope", "threadgroup")])

    def test_tensor_queries_only_allow_known_member_calls(self):
        text = ('kernel void f() { acc.get_capacity(); acc.is_valid_element(0); '
                'acc.bogus_call(); get_capacity(); is_valid_element(0); }')
        self.assertEqual(m.lint(text), [m.Finding(1, "unknown-call", "bogus_call"),
                                       m.Finding(1, "unknown-call", "get_capacity"),
                                       m.Finding(1, "unknown-call", "is_valid_element")])

    def test_other_template_arguments_do_not_exempt_threadgroup(self):
        text = 'inline void helper() { Other<threadgroup float> value; }'
        self.assertEqual(m.lint(text), [m.Finding(1, "threadgroup-scope", "threadgroup")])

    def test_macro_lifetime_ends_at_undef(self):
        text = "#define VALUE(x) (x)\nkernel void f() { VALUE(1); }\n#undef VALUE\nkernel void g() { VALUE(1); }"
        self.assertEqual([(f.name, f.line) for f in m.lint(text)], [("VALUE", 4)])
        self.assertEqual([f.name for f in m.lint("#define T float\n#undef T\nkernel void f(){T(1);}")], ["T"])
        self.assertEqual([f.name for f in m.lint("#define F(x) float\nkernel void g(){F[0]=0;}")], ["F"])
        self.assertEqual(m.lint("#define F(x) float\nkernel void g(device float* F){F[0]=0;}"), [])

    def test_stage_struct_and_alias_dimensions(self):
        text = "struct Inputs {uint3 grid; uint2 local;}; kernel void f(Inputs in [[stage_in]]) {}"
        self.assertEqual([f.rule for f in m.lint(text)], ["input-width"])
        text = "using Position=uint3; kernel void f(Position p [[thread_position_in_grid]], uint q [[threads_per_threadgroup]]) {}"
        self.assertEqual(len(m.lint(text)), 2)

    def test_unsupported_conditions_fail_closed(self):
        with self.assertRaises(ValueError):
            m.lint("#if feature_query(1)\nkernel void f(){}\n#endif")

    def test_macro_rule_bodies(self):
        cases = {
            'threadgroup-scope': ('inline void N(){threadgroup float bad[8];}', 'kernel void N(){threadgroup float bad[8];}'),
            'input-width': ('kernel void N(uint2 p [[threadgroup_position_in_grid]], uint q [[thread_position_in_grid]]){}', 'kernel void N(uint2 p [[threadgroup_position_in_grid]], uint2 q [[thread_position_in_grid]]){}'),
            'unknown-call': ('kernel void N(){misspelled();}', 'kernel void N(){sqrt(1.0);}'),
            'unknown-index': ('kernel void N(){inverse[0]=0;}', 'kernel void N(device float* inverse [[buffer(0)]]){inverse[0]=0;}'),
        }
        for rule, (bad, good) in cases.items():
            with self.subTest(rule=rule):
                source = lambda body: '#define MAKE(N) ' + chr(92) + '\n' + body + '\nMAKE(probe)\n'
                findings = m.lint(source(bad))
                self.assertTrue(findings and all(f.rule == rule and f.line == 2 for f in findings))
                self.assertEqual(m.lint(source(good)), [])

    def test_preprocessor_integer_versions_and_numeric_separators(self):
        self.assertEqual(m.preprocess.integer('-3 / 2', {}), -1)
        self.assertEqual(m.preprocess.integer('-3 % 2', {}), -1)
        source = '#if __METAL_VERSION__ >= 410\nkernel void f(){missing();}\n#endif'
        self.assertEqual(m.lint(source, 400), [])
        self.assertEqual([f.name for f in m.lint(source, 410)], ['missing'])
        self.assertEqual([f.name for f in m.lint("kernel void f(){uint n=1'000; missing(n);}")], ['missing'])
        self.assertEqual([f.name for f in m.lint('kernel void f(){read(1); object.read(1);}')], ['read'])

    def test_macro_nested_paste_variadic_empty_and_lifetime(self):
        source = '#define FN(N,...) kernel void N##_kernel(){__VA_ARGS__}\n#define WRAP(N) FN(N, sqrt(1.0);)\nWRAP(probe)'
        self.assertEqual(m.lint(source), [])
        self.assertEqual([f.name for f in m.lint(source.replace('sqrt', 'misspelled'))], ['misspelled'])
        self.assertEqual(m.lint('#define EMPTY(x)\nkernel void f(){EMPTY(missing());}'), [])

    def test_continued_macro_definition_offsets(self):
        text = '#define MAKE(N) ' + chr(92) + '\n kernel void N(){ ' + chr(92) + '\n missing();}\nMAKE(probe)'
        self.assertEqual([(f.name, f.line) for f in m.lint(text)], [('missing', 3)])

    def test_cpp_argument_prescan_and_stringification(self):
        for text in ("#define STR(x) #x\nkernel void f(){const char* s=STR(missing(1));}",
                     "#define ALIAS probe\n#define CAT(a,b) a##b\n#define WRAP(a) CAT(a,_fn)\nkernel void WRAP(ALIAS)(){}\nkernel void g(){probe_fn();}"):
            self.assertEqual(m.lint(text), [])

class Manifest(unittest.TestCase):
    def test_old_five_column_manifests_keep_default_and_sidecar_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.tsv").write_text("a.metal\tcore\ta\tsafe\tfast\n")
            self.assertEqual(400, list(m.sources(root))[0][2])
            (root / "metal-version.txt").write_text("410\n")
            self.assertEqual(410, list(m.sources(root))[0][2])

    def test_six_column_language_wins_and_mixed_rows_keep_their_own_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.tsv").write_text(
                "a.metal\tcore\ta\tsafe\tfast\t262145\n"
                "b.metal\tcore\tb\tsafe\tprecise\t196610\n"
                "old.metal\tcore\told\tsafe\tfast\n")
            (root / "metal-version.txt").write_text("400")
            self.assertEqual([410, 320, 400], [e[2] for e in m.sources(root)])

    def test_entry_language_drives_actual_preprocessing_and_ignores_unused_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.tsv").write_text("a.metal\tcore\ta\tsafe\tfast\t262145\n")
            (root / "metal-version.txt").write_text("unused malformed fallback")
            (root / "a.metal").write_text(
                "#if __METAL_VERSION__ < 410\nkernel void f(){missing();}\n#else\nkernel void f(){}\n#endif")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, m.main([str(root)]))

    def test_malformed_manifest_and_language_fail_closed(self):
        for row in ("a\tb\tc\td", "a\tb\tc\td\te\tbad", "a\tb\tc\td\te\t-1",
                    "a\tb\tc\td\te\t262154", "../a\tb\tc\td\te\t262145"):
            with self.subTest(row=row), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "manifest.tsv").write_text(row + "\n")
                with self.assertRaises(ValueError):
                    list(m.sources(root))


if __name__ == "__main__":
    unittest.main()
