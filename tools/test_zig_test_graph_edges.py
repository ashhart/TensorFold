"""Edge tests for zig_test_graph.py: b.path arguments, unfollowed build shapes, run-time paths and C includes."""
from pathlib import Path
import tempfile
import unittest

import zig_test_graph as graph_tool

HDR = 'const std = @import("std");\n'
HOST = ".target = b.graph.host"
LIB = f'    const lib = b.createModule(.{{ .root_source_file = b.path("zig/src/lib.zig"), {HOST} }});\n'
STEPS = ('    const st = b.step("test-a-host", "a");\n'
         '    st.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod_a, .name = "d" })).step);\n'
         '    st.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lib })).step);\n'
         f'    const mod_b = b.createModule(.{{ .root_source_file = b.path("zig/src/b.zig"), {HOST} }});\n'
         '    b.step("test-b-host", "b").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod_b })).step);\n}\n')
FILES = {".zig-version": "0.17.0\n", "zig/src/lib.zig": "pub const x = 1;\n", "zig/src/a.zig": 'test "a" {}\n',
         "zig/src/d.zig": 'test "d" {}\n', "zig/src/xa.zig": 'test "xa" {}\n', "zig/src/b.zig": 'test "b" {}\n',
         "build.zig": HDR + 'pub fn build(b: *std.Build) void {\n    @import("zig/build/tests.zig").steps(b);\n}\n'}
XA = '"zig/src/x" ++ "a.zig"'
CALL_MK = f"    const mod_a = mk(b, {XA}, lib);\n"
APPLY = f"fn apply(b: *std.Build, f: anytype, lib: *std.Build.Module) *std.Build.Module {{\n    return f(b, {XA}, lib);\n}}\n"
IMPORT_O = 'const o = @import("other.zig");\n'
PATH_WHY = "reaches path( or a .path value other than a recognised b.path"
A_ROOT = 'b.path("zig/src/a.zig")'
READ = "    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, {}, std.testing.allocator, .limited(1 << 20));\n"
JOIN = "    const a = std.testing.allocator;\n    const p = try {};\n    defer a.free(p);\n"
COPY = '    _ = files.addCopyFile(b.path("zig/kernels/xa.comp"), "xa.comp");\n'
EMBED = 'files.add("gen.zig", "pub const text = @embedFile(\\"xa.comp\\");\\n")'
CYCLE = ('    const other = b.createModule(.{ .root_source_file = files.add("o.zig", "pub const g = @import(\\"gen\\");") });\n'
         '    const gen = b.createModule(.{ .root_source_file = files.add("gen.zig", "pub const t = @embedFile(\\"xa.comp\\");'
         'pub const o = @import(\\"other\\");"), .imports = &.{.{ .name = "other", .module = other }} });\n'
         '    other.addImport("gen", gen);\n')
OTHER_OPTS = "fn other(b: *std.Build) void {\n    const opts = b.addOptions();\n    _ = opts;\n}\n"
UNKNOWN_ADD = '    _ = files.add(b.graph.host.result.cpu.model.name, "x");\n'
GEN_MOD = f"b.createModule(.{{ .root_source_file = {EMBED} }})"
GEN_CALL = '.{ .name = "gen", .module = gen(b) }'
GEN_FN = (f'fn gen(b: *std.Build) *std.Build.Module {{\n    const files = b.addWriteFiles();\n{COPY}'
          f'    return {GEN_MOD};\n}}\n')
EXE = ('    const exe = b.addExecutable(.{ .name = "chk", .root_module = b.createModule(.{ '
       f'.root_source_file = b.path("zig/src/main.zig"), {HOST} }}) }});\n    const run_x = b.addRunArtifact(exe);\n')


def mk(receiver="b", root="b.path(p)"):
    """A helper that builds the module of test-a-host from its path parameter p."""
    return (f'fn mk({receiver}: *std.Build, p: []const u8, lib: *std.Build.Module) *std.Build.Module {{\n'
            f'    _ = lib;\n    return {receiver}.createModule(.{{ .root_source_file = {root.replace("b.", receiver + ".")}, '
            f'.target = {receiver}.graph.host }});\n}}\n')


def two_roots(root, prefix="", top=""):
    """Build code for test-a-host, with lib as one root and the module root as the other."""
    return HDR + top + 'pub fn steps(b: *std.Build) void {\n' + LIB + prefix + root + STEPS


def module(root):
    return f'    const mod_a = b.createModule(.{{ .root_source_file = {root}, {HOST} }});\n'


def reader(expr, pre=""):
    """a.zig: a test that reads a repository file at run time through the path expression expr."""
    return HDR + 'test "a" {\n' + pre + READ.format(expr) + "    defer std.testing.allocator.free(text);\n}\n"


def with_exe(arg):
    """Build code where test-a-host also runs an executable given arg on its command line."""
    build = two_roots(module(A_ROOT), EXE + f"    run_x.addArg({arg});\n")
    return build.replace('"a");\n', '"a");\n    st.dependOn(&run_x.step);\n', 1)


def wf_build(setup, root=EMBED, imports=None):
    """Build code whose test-a-host root imports gen, a module rooted in what the WriteFiles files writes."""
    gen = f"    const gen = b.createModule(.{{ .root_source_file = {root} }});\n" if root else ""
    imp = imports or '.{ .name = "gen", .module = gen }'
    mod = f'    const mod_a = b.createModule(.{{ .root_source_file = {A_ROOT}, {HOST}, .imports = &.{{{imp}}} }});\n'
    return two_roots(mod, "    const files = b.addWriteFiles();\n" + setup + gen)


def c_build(source="zig/src/c.c", flags='"-std=c11"'):
    """Build code where the test-a-host module compiles one C source."""
    add = f'    mod_a.addCSourceFile(.{{ .file = b.path("{source}"), .flags = &.{{{flags}}} }});\n'
    return two_roots(module(A_ROOT) + add)


class BuildPathEdges(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def graph(self, build, files=None):
        for rel, text in {**FILES, **(files or {}), "zig/build/tests.zig": build}.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")
        return graph_tool.TestGraph(self.root)

    def test_inline_fmt_fill_is_evaluated_never_guessed_from_slice_literals(self):
        fmt = 'b.path(b.fmt("zig/src/{s}.zig", .{NAME}))'
        cases = {"fmt_direct_const_fill": two_roots(module(fmt.replace("NAME", "a_name")), '    const a_name = "x" ++ "a";\n'),
                 "fmt_direct_param_fill": two_roots('    const mod_a = mk(b, "x" ++ "a", lib);\n',
                                                    top=mk(root=fmt.replace("NAME", "p")))}
        for case, build in cases.items():
            with self.subTest(case=case):
                g = self.graph(build)
                closure = g.closure("test-a-host")
                self.assertEqual((g.problems("test-a-host"), "zig/src/xa.zig" in closure), ([], True))
                self.assertNotIn("zig/src/a.zig", closure)
                self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])
                before = g.fingerprint("test-a-host")
                (self.root / "zig/src/xa.zig").write_text('test "xa" { unreachable; }\n')
                self.assertNotEqual(graph_tool.TestGraph(self.root).fingerprint("test-a-host"), before)

    def test_a_decoy_literal_never_stands_in_for_an_unknown_fill(self):
        build = two_roots(module('b.path(b.fmt("zig/src/{s}.zig", .{name}))'), '    var name: []const u8 = "x";\n'
                          '    name = "x" ++ "a";\n')
        g = self.graph(build)
        self.assertTrue(any(p.startswith("computed build path b.fmt(") for p in g.problems("test-a-host")))
        self.assertNotIn("zig/src/d.zig", g.closure("test-a-host"))
        self.assertIsNone(g.fingerprint("test-a-host"))
        self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])

    def test_receivers_lazy_paths_function_values_and_call_builtins_fail_closed(self):
        helper = f'    const mod_a = mk(b, {XA}, lib);\n'
        cases = {"receiver_not_b": (two_roots(helper, top=mk("bb")), "uses a *std.Build named bb"),
                 "local_copy_of_b": (two_roots(module(f"bc.path({XA})").replace("b.createModule", "bc.createModule"),
                                               "    const bc = b;\n"), "uses a *std.Build named bc"),
                 "cwd_relative": (two_roots(module(f".{{ .cwd_relative = {XA} }}")), "builds a LazyPath through .cwd_relative"),
                 "src_path": (two_roots(module(f".{{ .src_path = .{{ .owner = b, .sub_path = {XA} }} }}")),
                              "builds a LazyPath through .src_path"),
                 "local_fn_alias": (two_roots(helper.replace("mk(", "make("), "    const make = mk;\n", mk()),
                                    "reaches mk through the function value make"),
                 "top_fn_alias": (two_roots(helper.replace("mk(", "make("), top=mk() + "const make = mk;\n"),
                                  "reaches mk through the function value make"),
                 "call_builtin": (two_roots(f'    const mod_a = @call(.auto, mk, .{{ b, {XA}, lib }});\n', top=mk()),
                                  "calls a helper through @call")}
        for case, (build, why) in cases.items():
            with self.subTest(case=case):
                g = self.graph(build)
                self.assertIn(f"zig/build/tests.zig: {why}", g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))
                self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])
                self.assertEqual(g.problems("test-b-host"), [])
        g = self.graph(two_roots(helper, top=mk()))
        self.assertEqual((g.problems("test-a-host"), "zig/src/xa.zig" in g.closure("test-a-host")), ([], True))

    def assert_closed(self, build, why, files=None):
        """test-a-host fails closed with why: no fingerprint, and a change to its hidden root selects it."""
        g = self.graph(build, files)
        self.assertIn(f"zig/build/tests.zig: {why}", g.problems("test-a-host"))
        self.assertIsNone(g.fingerprint("test-a-host"))
        self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])
        self.assertEqual(g.problems("test-b-host"), [])

    def test_std_build_path_and_deref_receivers_fail_closed(self):
        for root in (f"std.Build.path(b, {XA})", f"b.*.path({XA})", f"(b).path({XA})", f"b\n        .path({XA})"):
            with self.subTest(root=root):
                self.assert_closed(two_roots(module(root)), PATH_WHY)

    def test_anytype_receiver_fails_closed(self):
        self.assert_closed(two_roots(CALL_MK, top=mk("bb").replace("bb: *std.Build", "bb: anytype")), PATH_WHY)

    def test_type_alias_receiver_fails_closed(self):
        self.assert_closed(two_roots(CALL_MK, top="const B = std.Build;\n" + mk("bb").replace("*std.Build", "*B", 1)), PATH_WHY)

    def test_function_pointer_fails_closed(self):
        build = two_roots(CALL_MK.replace("mk(", "make("), "    const make = &mk;\n", mk())
        self.assert_closed(build, "uses the build function mk as a value")

    def test_function_passed_as_argument_fails_closed(self):
        build = two_roots("    const mod_a = apply(b, mk, lib);\n", top=mk() + APPLY)
        self.assert_closed(build, "uses the build function mk as a value")

    def test_quoted_names_qualified_values_and_foreign_b_fail_closed_while_calls_stay_exact(self):
        quoted = "uses @field, @unionInit or a quoted identifier"
        bad = "reads b.path where b may not be the *std.Build parameter"
        union = f'@unionInit(std.Build.LazyPath, "src_path", .{{ .owner = b, .sub_path = {XA} }})'
        local_b = mk("c").replace("    _ = lib;", "    _ = lib;\n    const b = c;").replace("c.path(p)", "b.path(p)")
        cases = {"quoted": (two_roots(module(f'b.@"path"({XA})')), quoted),
                 "union_init": (two_roots(module(union)), quoted),
                 "path_value": (two_roots(module(f"pf(b, {XA})"), "    const pf = std.Build.path;\n"), PATH_WHY),
                 "imported": (two_roots("    const mod_a = apply(b, o.mk, lib);\n", top=IMPORT_O + APPLY),
                              "uses the build function o.mk as a value"),
                 "this": (two_roots("    const mod_a = apply(b, @This().mk, lib);\n", top=mk() + APPLY),
                          "uses the build function @This().mk as a value"),
                 "anytype_b": (two_roots(CALL_MK, top=mk().replace("b: *std.Build", "b: anytype", 1)), bad),
                 "local_b": (two_roots(CALL_MK, top=local_b), bad)}
        for case, (build, why) in cases.items():
            with self.subTest(case=case):
                self.assert_closed(build, why, {"zig/build/other.zig": HDR + "pub " + mk()})
        walk = "const Walk = struct {\n    fn step(w: Walk) void {\n        _ = w;\n    }\n};\n"
        for build in (two_roots(CALL_MK.replace("mk(", "mk ("), top=mk()),
                      two_roots(CALL_MK.replace("mk(", "H.mk("), top="const H = struct {\n" + mk() + "};\n"),
                      two_roots(module(f"b.path({XA})"), '    const step = b.step("noop", "n");\n    _ = step;\n', walk)):
            g = self.graph(build)
            self.assertEqual((g.problems("test-a-host"), "zig/src/xa.zig" in g.closure("test-a-host")), ([], True))

    def assert_exact(self, build, files=None, target="zig/src/xa.zig", opens=False):
        """test-a-host keeps a fingerprint over target: a change to target changes it and selects the step."""
        g = self.graph(build, files)
        self.assertEqual((g.problems("test-a-host"), target in g.closure("test-a-host")), ([], True))
        before = g.fingerprint("test-a-host")
        (self.root / target).parent.mkdir(parents=True, exist_ok=True)
        (self.root / target).write_text("#define XA 2\n" if target.endswith(".h") else 'test "xa" { unreachable; }\n')
        after = graph_tool.TestGraph(self.root)
        self.assertNotEqual(after.fingerprint("test-a-host"), before)
        plan = after.plan([target])
        self.assertEqual((plan["fail_open"], "test-a-host" in plan["selected"]), (opens, True))

    def test_build_helpers_reached_through_names_the_slicer_cannot_resolve_fail_closed(self):
        reexport = {"zig/build/other.zig": HDR + "pub " + mk() + "pub const make = mk;\n"}
        plain = {"zig/build/other.zig": HDR + "pub " + mk()}
        cases = {"reexport_alias_call": (two_roots(f"    const mod_a = o.make(b, {XA}, lib);\n", top=IMPORT_O),
                                         reexport, "calls o.make"),
                 "reexport_alias_value": (two_roots("    const mod_a = apply(b, o.make, lib);\n", top=IMPORT_O + APPLY),
                                          reexport, "calls f"),
                 "module_alias_of_alias": (two_roots(f"    const mod_a = h2.mk(b, {XA}, lib);\n",
                                                     top=IMPORT_O + "const h2 = o;\n"), plain, "calls h2.mk"),
                 "computed_callee": (two_roots(f"    const mod_a = pick()(b, {XA}, lib);\n",
                                               top=mk() + "fn pick() @TypeOf(mk) {\n    return mk;\n}\n"),
                                     {}, "calls a computed callee"),
                 "local_import_alias": (two_roots('    const p = @import("other.zig");\n'
                                                  f'    const mod_a = p.make(b, {XA}, lib);\n',
                                                  top=mk().replace("fn mk(", "fn make(").replace("b.path(p)", A_ROOT)),
                                        reexport, "calls p.make")}
        for case, (build, files, why) in cases.items():
            with self.subTest(case=case):
                self.assert_closed(build, f"{why}, which the slicer cannot resolve", files)
        nested = {"zig/build/other.zig": HDR + "pub const H = struct {\n    pub " + mk() + "};\n"}
        self.assert_exact(two_roots(f"    const mod_a = o.H.mk(b, {XA}, lib);\n", top=IMPORT_O), nested)
        self.assert_exact(two_roots(f'    const mod_a = @import("other.zig").H.mk(b, {XA}, lib);\n'), nested)

    def test_run_time_paths_are_evaluated_or_read_the_folder_above(self):
        exact = {"rt_concat_src": reader('"zig/src/x" ++ "a.zig"'),
                 "rt_comptimeprint_src": reader('std.fmt.comptimePrint("zig/src/{s}.zig", .{"xa"})')}
        for case, source in exact.items():
            with self.subTest(case=case):
                self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": source})
        with self.subTest(case="exe_arg_concat_build"):
            self.assert_exact(with_exe(XA), {"zig/src/main.zig": "pub fn main() void {}\n"})
        fill = '    const p = try std.fmt.bufPrint(&buf, "zig/src/{s}a.zig", .{"x"});\n'
        with self.subTest(case="rt_bufprint_known"):
            self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", "    var buf: [64]u8 = undefined;\n" + fill)})
        fill = fill.replace('.{"x"}', '.{@tagName(@import("builtin").os.tag)}')
        buf = reader("p", "    var buf: [64]u8 = undefined;\n" + fill)
        cases = {"rt_bufprint_src": (two_roots(module(A_ROOT)), {"zig/src/a.zig": buf},
                                     "zig/src/a.zig: reads the directory zig/src"),
                 "exe_arg_unknown": (with_exe('b.fmt("zig/src/{s}a.zig", .{b.graph.host.result.cpu.model.name})'),
                                     {"zig/src/main.zig": "pub fn main() void {}\n"}, "reads the directory zig/src")}
        for case, (build, files, why) in cases.items():
            with self.subTest(case=case):
                g = self.graph(build, files)
                self.assertIn(f"{why} at run time", g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))
                self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])
                self.assertEqual(g.problems("test-b-host"), [])

    def test_flag_forms_escapes_joins_and_multiline_strings_never_hide_a_run_time_path(self):
        for case, expr in (("flag", '"--file=zig/src/xa.zig"'), ("escaped", '"zig\\x2fsrc\\x2fxa.zig"')):
            with self.subTest(case=case):
                self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader(expr)})
        with self.subTest(case="join"):
            join = JOIN.format('std.fs.path.join(a, &.{ "zig", "src", "xa.zig" })')
            self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", join)})
        cases = {"multiline": (reader("\n        \\\\zig/src/xa.zig\n    "), "zig/src")}
        for case, (source, folder) in cases.items():
            with self.subTest(case=case):
                g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": source})
                self.assertIn(f"zig/src/a.zig: reads the directory {folder} at run time", g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))
                self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])

    def test_a_whole_path_to_no_file_yet_is_read_and_adding_it_selects_the_step(self):
        g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader('"zig/src/gone.txt"')})
        self.assertEqual((g.problems("test-a-host"), "zig/src/gone.txt" in g.closure("test-a-host")), ([], True))
        before = g.fingerprint("test-a-host")
        (self.root / "zig/src/gone.txt").write_text("back\n")
        after = graph_tool.TestGraph(self.root)
        self.assertNotEqual(after.fingerprint("test-a-host"), before)
        self.assertEqual(after.plan(["zig/src/gone.txt"])["selected"], ["test-a-host"])

    def test_c_sources_follow_quoted_includes_beside_them_and_fail_closed_otherwise(self):
        files = {"zig/src/c.c": '#include "xa.h"\n#include <stdint.h>\nint c_value(void) { return XA; }\n',
                 "zig/src/xa.h": '#include "deep.h"\n', "zig/src/deep.h": "#define XA 1\n"}
        self.assert_exact(c_build(), files, "zig/src/xa.h", opens=True)
        self.assert_exact(c_build(), files, "zig/src/deep.h", opens=True)
        cases = {"not_beside": ({"zig/src/c.c": '#include "inc/xa.h"\n'}, c_build(),
                                'zig/src/c.c: #include "inc/xa.h" is not beside it and may come from an include path'),
                 "computed": ({"zig/src/c.c": "#include XA_HEADER\n"}, c_build(), "zig/src/c.c: #include XA_HEADER is computed"),
                 "include_flag": ({"zig/src/c.c": "int c;\n"}, c_build(flags='"-Izig/src"'),
                                  "zig/build/tests.zig: passes the include folder flag -Izig/src")}
        for case, (extra, build, why) in cases.items():
            with self.subTest(case=case):
                g = self.graph(build, {**files, **extra})
                self.assertIn(why.replace("zig/build/tests.zig: ", ""), g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))


    def test_split_padded_listed_and_formatted_run_time_paths_are_matched_or_fail_closed(self):
        dirs = '    var dir: []const u8 = "zig";\n    var buf: [64]u8 = undefined;\n'
        exact = {"concat_top_split": reader('"zig" ++ "/src/xa.zig"'),
                 "fmt_top_field": reader('std.fmt.comptimePrint("{s}/src/xa.zig", .{"zig"})'),
                 "leading_space": reader("p", '    const p = std.mem.trim(u8, " zig/src/xa.zig", " ");\n'),
                 "list_newline": reader("p", '    var it = std.mem.splitScalar(u8, ".zig-version\\nzig/src/xa.zig", '
                                        "'\\n');\n    _ = it.next();\n    const p = it.next().?;\n"),
                 "unknown_top_fmt": reader("p", dirs + '    const p = try std.fmt.bufPrint(&buf, "{s}/src/xa.zig", .{dir});\n'),
                 "unknown_top_join": reader("p", dirs + JOIN.format('std.fs.path.join(a, &.{ dir, "src/xa.zig" })')),
                 "fmt_positional": reader('std.fmt.comptimePrint("{1s}/{0s}", .{ "src/xa.zig", "zig" })'),
                 "tuple_variable": reader("p", dirs + '    const args = .{dir};\n'
                                          '    const p = try std.fmt.bufPrint(&buf, "{s}\\x2fsrc/xa.zig", args);\n'),
                 "unknown_top_parts": reader("p", dirs + JOIN.format('std.fs.path.join(a, &.{ dir, "src", "xa.zig" })')),
                 "unknown_top_concat": reader("p", dirs + JOIN.format('std.mem.concat(a, u8, &.{ dir, "/src/xa.zig" })'))}
        for case, source in exact.items():
            with self.subTest(case=case):
                self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": source})
        with self.subTest(case="exe_arg_top_split"):
            self.assert_exact(with_exe('"zig" ++ "/src/xa.zig"'), {"zig/src/main.zig": "pub fn main() void {}\n"})
        ml = '    const raw =\n        \\\\\n        \\\\zig/src/xa.zig\n    ;\n    const p = std.mem.trim(u8, raw, "\\n");\n'
        both = dirs + '    var name: []const u8 = "a";\n    const p = try std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name });\n'
        with self.subTest(case="all_unknown_fmt"):
            self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", both)})
        many = {f"zig/src/gen/f{n}.zig": "" for n in range(70)}
        split = '    const raw =\n        \\\\zig\n        \\\\/src/xa.zig\n    ;\n    const p = raw;\n'
        cases = {"multiline_blank_first": (ml, "reads the directory zig/src", {}),
                 "multiline_split_top": (split, "reads the directory zig/src", {}),
                 "all_unknown_past_limit": (both, "reads the directory . ", many)}
        for case, (pre, why, extra) in cases.items():
            with self.subTest(case=case):
                g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", pre), **extra})
                self.assertTrue(any(p.startswith("zig/src/a.zig: " + why) for p in g.problems("test-a-host")))
                self.assertIsNone(g.fingerprint("test-a-host"))
                self.assertIn("test-a-host", g.plan(["zig/src/xa.zig"])["selected"])

    def test_format_messages_and_glued_source_text_stay_exact(self):
        pre = ('    std.debug.print("{d} heads over {d} key/value heads {d}/{d}\\n", .{ 1, 2, 3, 4 });\n'
               '    const src = "}  // done\\n" ++ @embedFile("lib.zig");\n    _ = src;\n')
        g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": HDR + 'test "a" {\n' + pre + "}\n"})
        self.assertEqual(g.problems("test-a-host"), [])

    def test_c_directives_are_read_after_trigraphs_splices_comments_and_char_literals(self):
        body = "int c_value(void) { return XA; }\n"
        cases = {"digraph": '%:include "xa.h"\n', "line_splice": '#inc\\\nlude "xa.h"\n',
                 "trigraph": '??=include "xa.h"\n', "charlit_comment": "static const int o = '/*';\n#include \"xa.h\"\n"
                 "static const int c = '*/';\n", "raw_string": 'static const char *r = R"x(/*)x";\n#include "xa.h"\n'
                 'static const char *q = "*/";\n', "comment_hides_other": '/* #include "no.h" */\n#include "xa.h"\n',
                 "digit_separator": "static const int k = 1'000, o = '/*';\n#include \"xa.h\"\nstatic const int c = '*/';\n"}
        for case, head in cases.items():
            with self.subTest(case=case):
                files = {"zig/src/c.c": head + body, "zig/src/xa.h": "#define XA 1\n"}
                self.assert_exact(c_build(), files, "zig/src/xa.h", opens=True)
                self.assertNotIn("zig/src/no.h", self.graph(c_build(), files).closure("test-a-host"))
        with self.subTest(case="computed_after_splice"):
            g = self.graph(c_build(), {"zig/src/c.c": "#include \\\nXA_HEADER\n" + body})
            self.assertIn("zig/src/c.c: #include XA_HEADER is computed", g.problems("test-a-host"))
            self.assertIsNone(g.fingerprint("test-a-host"))
    def test_writefiles_copies_a_generated_root_names_join_its_closure(self):
        ml = 'files.add("gen.zig",\n        \\\\pub const text = @embedFile("xa.comp");\n        \\\\\n    )'
        loop = '    inline for (.{"xa"}) |n|\n        _ = files.addCopyFile(b.path("zig/kernels/" ++ n ++ ".comp"), n ++ ".comp");\n'
        nest = '    _ = files.add("in.zig", "pub const text = @embedFile(\\"xa.comp\\");\\n");\n'
        cases = {"literal": wf_build(COPY), "multiline": wf_build(COPY, ml), "inline_for": wf_build(loop),
                 "inline_module": wf_build(COPY, None, f'.{{ .name = "gen", .module = {GEN_MOD} }}'),
                 "nested_add": wf_build(COPY + nest, 'files.add("gen.zig", "pub const text = @import(\\"in.zig\\").text;")'),
                 "glued": wf_build(COPY, 'files.add("gen.zig", "pub const text = " ++ "@embedFile(\\"xa.comp\\");")'),
                 "helper": wf_build("", None, GEN_CALL).replace("pub fn steps", GEN_FN + "pub fn steps")}
        use = {"zig/src/a.zig": 'const gen = @import("gen");\ntest "a" { _ = gen.text; }\n', "zig/kernels/xa.comp": "x\n"}
        for case, build in cases.items():
            with self.subTest(case=case):
                self.assert_exact(build, use, "zig/kernels/xa.comp")
        with self.subTest(case="named_import_beside_an_unknown_add"):
            xa = f'    const xa = b.createModule(.{{ .root_source_file = b.path("zig/src/xa.zig"), {HOST} }});\n'
            xa += UNKNOWN_ADD
            self.assert_exact(wf_build(xa, 'files.add("gen.zig", "pub const xa = @import(\\"xa\\");"), '
                                           '.imports = &.{.{ .name = "xa", .module = xa }}'), use)

    def test_writefiles_inputs_that_cannot_be_proven_fail_closed(self):
        helper = 'fn fill(b: *std.Build, files: *std.Build.Step.WriteFile) void {\n' + COPY + '}\n'
        cases = {"directory": wf_build('    _ = files.addCopyDirectory(b.path("zig/kernels"), "xa.comp", .{});\n'),
                 "helper": wf_build("    fill(b, files);\n").replace("pub fn steps", helper + "pub fn steps"),
                 "alias": wf_build('    const w = files;\n' + COPY.replace("files.", "w.")),
                 "not_copied": wf_build('    _ = files.add("xa.comp", "x");\n'.replace("add(", "addCopyFile(b.path(\"zig/no\"), ")),
                 "helper_var": wf_build("", None, GEN_CALL).replace(
                     "pub fn steps", GEN_FN.replace(COPY, '    const s = b.path("zig/kernels/xa.comp");\n' + COPY.replace(
                         'b.path("zig/kernels/xa.comp")', "s")) + "pub fn steps"),
                 "cycle": wf_build(COPY + CYCLE, None), "unknown_add": wf_build(COPY + UNKNOWN_ADD), "missing": wf_build(""),
                 "chained": wf_build(COPY, EMBED.replace("files.", "b.addWriteFiles().")),
                 "zig_import": wf_build(COPY.replace("kernels/xa.comp", "src/xa.zig").replace('"xa.comp"', '"xa.zig"'),
                                        'files.add("gen.zig", "pub const m = @import(\\"xa.zig\\");")')}
        use = {"zig/src/a.zig": 'const gen = @import("gen");\ntest "a" { _ = gen; }\n', "zig/kernels/xa.comp": "x\n"}
        for case, build in cases.items():
            with self.subTest(case=case):
                g = self.graph(build, use)
                self.assertIn('zig/src/a.zig: @import("gen") is unbound', g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))

    def test_writefiles_embeds_without_one_literal_operand_fail_closed(self):
        name = 'files.add("gen.zig", "pub const text = @embedFile(name);\\nconst name = \\"xa.comp\\";\\n")'
        glued = 'files.add("gen.zig", "pub const text = @embedFile(\\"xa\\" ++ \\".comp\\");\\n")'
        use = {"zig/src/a.zig": 'const gen = @import("gen");\ntest "a" { _ = gen.text; }\n',
               "zig/kernels/xa.comp": "x\n"}
        c_import = 'files.add("gen.zig", "const c = @cImport(@cInclude(\\"xa.h\\"));\\npub const text = c.X;\\n")'
        for case, root in {"const_name": name, "concat_arg": glued, "c_import": c_import}.items():
            with self.subTest(case=case):
                g = self.graph(wf_build(COPY, root), use)
                self.assertIn('zig/src/a.zig: @import("gen") is unbound', g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))

    def test_translate_c_modules_fail_closed_while_options_modules_stay_exact(self):
        tc = 'b.addTranslateC(.{ .root_source_file = ROOT, .target = b.graph.host, .optimize = .Debug })'
        direct = tc.replace("ROOT", 'b.path("zig/kernels/xa.h")')
        copied = tc.replace("ROOT", 'b.addWriteFiles().addCopyFile(b.path("zig/kernels/xa.h"), "xa.h")')
        helper = f"fn header(b: *std.Build) *std.Build.Module {{\n    const t = {direct};\n    return t.createModule();\n}}\n"
        shapes = {"direct": (f"    const t = {direct};\n", "t.createModule()", ""),
                  "nested": (f"    const t = {direct};\n", "t.createModule()", ""),
                  "writefiles_copy": (f"    const t = {copied};\n", "t.createModule()", ""),
                  "helper": ("", "header(b)", helper), "inline": ("", direct + ".createModule()", ""),
                  "module_const": (f"    const t = {direct};\n    const m = t.createModule();\n", "m", ""),
                  "named": (f'    const t = {direct};\n    _ = t.addModule("c");\n', 'b.modules.get("c").?', ""),
                  "options_name": (f"    const opts = {direct};\n", "opts.createModule()", OTHER_OPTS),
                  "spaced": (f"    const t = {direct};\n", "t.createModule( )", "")}
        mod = module(A_ROOT).replace(" }", ', .imports = &.{.{ .name = "c", .module = M }} }', 1)
        use = {"zig/src/a.zig": 'const c = @import("c");\nconst xa = @import("xa.zig");\ntest "a" { _ = c; _ = xa; }\n',
               "zig/kernels/xa.h": "#define XA 1\n"}
        for case, (setup, expr, top) in shapes.items():
            with self.subTest(case=case):
                nest = {"zig/kernels/xa.h": '#include "xb.h"\n', "zig/kernels/xb.h": "#define XA 1\n"}
                files = {**use, **nest} if case == "nested" else use
                g = self.graph(two_roots(mod.replace("M", expr), setup, top), files)
                self.assertIn('zig/src/a.zig: @import("c") is unbound', g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))
        param = "fn flags(o: *std.Build.Step.Options) *std.Build.Module {\n    return o.createModule();\n}\n"
        for case, (setup, expr, top) in {"local": ("    const opts = b.addOptions();\n", "opts.createModule()", ""),
                                         "inline": ("", "b.addOptions().createModule()", ""),
                                         "parameter": ("    const opts = b.addOptions();\n", "flags(opts)", param)}.items():
            with self.subTest(case=f"options_{case}"):
                self.assert_exact(two_roots(mod.replace("M", expr), setup, top), use)

    def test_option_paths_dependencies_and_translate_c_outputs_fail_closed(self):
        tc = '    const t = b.addTranslateC(.{ .root_source_file = b.path("zig/kernels/xa.h"), .target = b.graph.host });\n'
        out = "b.createModule(.{ .root_source_file = t.getOutput() })"
        opts = EXE + '    const opts = b.addOptions();\n    opts.addOptionPath("probe", exe.getEmittedBin());\n'
        helper = 'fn named(b: *std.Build) *std.Build.Module {\n    return b.modules.get("c").?;\n}\n'
        shapes = {"option_path": (opts, "opts.createModule()", ""),
                  "dependency": ("", 'b.dependency("vend", .{}).module("vend")', ""),
                  "add_module_const": (tc + '    const cm = t.addModule("c");\n', "cm", ""),
                  "add_module_inline": (tc, 't.addModule("c")', ""), "output_root": (tc, out, ""),
                  "output_module_create": (tc, out.replace("b.createModule(", "std.Build.Module.create(b, "), ""),
                  "array_elem": (tc + "    const mods = [_]*std.Build.Module{t.createModule()};\n", "mods[0]", ""),
                  "helper_lookup": (tc + '    _ = t.addModule("c");\n', "named(b)", helper)}
        mod = module(A_ROOT).replace(" }", ', .imports = &.{.{ .name = "c", .module = M }} }', 1)
        use = {"zig/src/a.zig": 'const c = @import("c");\nconst xa = @import("xa.zig");\ntest "a" { _ = c; _ = xa; }\n',
               "zig/kernels/xa.h": '#include "xb.h"\n', "zig/kernels/xb.h": "#define XA 1\n",
               "zig/src/main.zig": "pub fn main() void {}\n"}
        late = (module(A_ROOT), tc + '    const cm = t.addModule("c");\n', '    mod_a.addImport("c", cm);\n')
        cases = [(c, two_roots(mod.replace("M", e), s, top)) for c, (s, e, top) in shapes.items()]
        for case, build in cases + [("add_import_after", two_roots(late[0] + late[2], late[1]))]:
            with self.subTest(case=case):
                g = self.graph(build, use)
                self.assertIn('zig/src/a.zig: @import("c") is unbound', g.problems("test-a-host"))
                self.assertIsNone(g.fingerprint("test-a-host"))
        with self.subTest(case="option_path_via_add_options"):
            attach = '    mod_a.addOptions("c", opts);\n'
            self.assert_exact(two_roots(module(A_ROOT) + attach, opts), use, "zig/src/main.zig")
        with self.subTest(case="build_add_module"):
            named = f'b.addModule("c", .{{ .root_source_file = b.path("zig/src/xa.zig"), {HOST} }})'
            self.assert_exact(two_roots(mod.replace("M", named)), use)

    def test_a_self_forward_adds_nothing_while_a_forward_cycle_fails_closed(self):
        xa = f'    const xa = b.createModule(.{{ .root_source_file = b.path("zig/src/xa.zig"), {HOST} }});\n'
        mod = f'    const mod_a = b.createModule(.{{ .root_source_file = {A_ROOT}, {HOST}, .imports = &.{{IMP}} }});\n'
        use = {"zig/src/a.zig": 'const xa = @import("xa");\ntest "a" { _ = xa; }\n'}
        both = '.{ .name = "xa", .module = xa }, .{ .name = "xa", .module = lib.import_table.get("xa").? }'
        self.assert_exact(two_roots(xa + mod.replace("IMP", both)), use)
        loop = ('    lib.addImport("xb", lib.import_table.get("xa").?);\n'
                '    lib.addImport("xa", lib.import_table.get("xb").?);\n')
        g = self.graph(two_roots(loop + mod.replace("IMP", '.{ .name = "xa", .module = lib.import_table.get("xa").? }')), use)
        self.assertIn('zig/src/a.zig: @import("xa") is unbound', g.problems("test-a-host"))
        self.assertIsNone(g.fingerprint("test-a-host"))

    def test_a_shared_import_name_never_hides_a_binding_site_that_does_not_resolve(self):
        good = f'b.createModule(.{{ .root_source_file = b.path("zig/src/xa.zig"), {HOST} }})'
        top = 'fn pick(b: *std.Build) []const u8 {\n    _ = b;\n    return "zig/src/" ++ "d.zig";\n}\n'
        tc = ('    const t = b.addTranslateC(.{ .root_source_file = b.path("zig/kernels/xa.h"), .target = b.graph.host });\n'
              "    const m_param = b.graph.zig_lib_directory;\n")
        shapes = {"fn_result": good.replace('"zig/src/xa.zig"', "pick(b)"),
                  "option_orelse": good.replace('"zig/src/xa.zig"', 'b.option([]const u8, "p", "x") orelse "zig/src/d.zig"'),
                  "translate_c_output": "b.createModule(.{ .root_source_file = t.getOutput() })",
                  "dependency": 'b.dependency("v", .{}).module("v")', "lookup": 'b.modules.get("v").?', "param_module": "m_param"}
        use = {"zig/src/a.zig": 'const c = @import("c");\ntest "a" { _ = c; }\n', "zig/kernels/xa.h": "#define XA 1\n",
               "zig/src/b.zig": 'const c = @import("c");\nconst d = @import("d.zig");\ntest "b" { _ = c; _ = d; }\n'}
        old = f'b.path("zig/src/b.zig"), {HOST} }})'
        steps = STEPS.replace(old, old[:-3] + f', .imports = &.{{.{{ .name = "c", .module = {good} }}}} }})')
        for case, bad in shapes.items():
            with self.subTest(case=case):
                mod = module(A_ROOT).replace(" }", f', .imports = &.{{.{{ .name = "c", .module = {bad} }}}} }}', 1)
                led = self.root / case
                g = self.graph(HDR + top + "pub fn steps(b: *std.Build) void {\n" + LIB + tc + mod + steps, use)
                if (before := g.fingerprint("test-a-host")) is None:
                    self.assertIn('zig/src/a.zig: @import("c") is unbound', g.problems("test-a-host"))
                else:
                    both = {"zig/src/d.zig", "zig/src/xa.zig"} <= g.closure("test-a-host")
                    self.assertEqual((case, both), ("option_orelse", True))
                    graph_tool.record_pass(str(led), {"test-a-host": before})
                (self.root / "zig/src/d.zig").write_text('test "d" { unreachable; }\n', encoding="utf-8")
                plan = graph_tool.TestGraph(self.root).plan(["zig/src/d.zig"], str(led) if before else None)
                self.assertIn("test-a-host", plan["run"])
                self.assertNotIn("test-a-host", plan["skipped_cached"])

    def test_joins_rewrites_dirname_and_build_multiline_literals_are_exact_or_fail_closed(self):
        for case, sep in (("letter", '"a"'), ("empty", '""')):
            with self.subTest(case=case):
                parts = '"zig/src/x", ".zig"' if sep == '"a"' else '"zig/src/x", "a.zig"'
                join = JOIN.format(f"std.mem.join(a, {sep}, &.{{ {parts} }})")
                self.assert_exact(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", join)})
        with self.subTest(case="replace"):
            g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", JOIN.format(
                'std.mem.replaceOwned(u8, a, "zig/src/XX.zig", "XX", "xa")'))})
            self.assertIn("zig/src/a.zig: reads the directory zig/src at run time", g.problems("test-a-host"))
        with self.subTest(case="unknown_separator"):
            join = JOIN.format('std.mem.join(a, sep(), &.{ "zig/src/x", ".zig" })')
            g = self.graph(two_roots(module(A_ROOT)), {"zig/src/a.zig": reader("p", join).replace(
                'test "a"', 'fn sep() []const u8 {\n    return "a";\n}\ntest "a"')})
            self.assertIn("zig/src/a.zig: reads the directory zig/src at run time", g.problems("test-a-host"))
        with self.subTest(case="dirname"):
            cwd = '    run_x.setCwd(b.path("zig/src/a.zig").dirname());\n'
            g = self.graph(with_exe(XA).replace("    run_x.addArg", cwd + "    run_x.addArg"))
            self.assertIn("zig/build/tests.zig: takes a LazyPath's .dirname()", g.problems("test-a-host"))
            self.assertIsNone(g.fingerprint("test-a-host"))
        for case, arg in (("multiline", "\n        \\\\zig/src/xa.zig\n    "), ("glued", '\n        \\\\zig/src/x\n    ++ "a.zig"')):
            with self.subTest(case=case):
                self.assert_exact(with_exe(arg), {"zig/src/main.zig": "pub fn main() void {}\n"})


if __name__ == "__main__":
    unittest.main()
