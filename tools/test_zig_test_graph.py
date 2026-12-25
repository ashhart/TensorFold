"""Unit tests for tools/zig_test_graph.py: discovery, transitive closures, fail-open selection and ledger reuse."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import zig_test_graph as graph_tool
import zig_test_graph_parse as parse_tool

TOOL = Path(__file__).resolve().parent / "zig_test_graph.py"
REPO = Path(__file__).resolve().parents[1]
CHAIN, OTHER, DYN = "test-chain-host", "test-other-host", "test-dyn-host"
HOST = ".target = b.graph.host"
FILES = {
    ".zig-version": "0.17.0\n",
    "build.zig.zon": '.{ .name = .demo, .version = "0.0.0" }\n',
    "build.zig": 'const std = @import("std");\npub fn build(b: *std.Build) void {\n'
                 '    @import("zig/build/chain_host.zig").steps(b);\n    @import("zig/build/other_host.zig").steps(b);\n}\n',
    "zig/build/chain_host.zig": (
        'const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
        f'    const lib = b.createModule(.{{ .root_source_file = b.path("zig/src/lib/root.zig"), {HOST} }});\n'
        f'    const mod = b.createModule(.{{ .root_source_file = b.path("zig/src/a.zig"), {HOST},\n'
        '        .imports = &.{.{ .name = "lib", .module = lib }} });\n'
        f'    b.step("{CHAIN}", "a, b, c and lib").dependOn(&b.addRunArtifact(b.addTest(.{{ .root_module = mod }})).step);\n}}\n'),
    "zig/build/other_host.zig": (
        'const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
        f'    const root = b.createModule(.{{ .root_source_file = b.path("zig/src/other.zig"), {HOST} }});\n'
        f'    const step = b.step("{OTHER}", "Two files that import each other");\n'
        '    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);\n}\n'),
    "zig/build/helper.zig": "pub fn flags() []const u8 {\n    return \"-O\";\n}\n",
    "zig/src/a.zig": 'const b = @import("b.zig");\nconst lib = @import("lib");\ntest "a" {}\n',
    "zig/src/b.zig": 'pub const c = @import("sub/c.zig");\n',
    "zig/src/sub/c.zig": 'pub const data = @embedFile("data.txt");\n',
    "zig/src/sub/data.txt": "payload\n",
    "zig/src/lib/root.zig": "pub const x = 1;\n",
    "zig/src/other.zig": 'const one = @import("cyc1.zig");\n// const ghost = @import("ghost.zig");\n',
    "zig/src/cyc1.zig": 'const two = @import("cyc2.zig");\n',
    "zig/src/cyc2.zig": 'const one = @import("cyc1.zig");\n',
    "zig/src/unmapped.zig": "pub const y = 2;\n",
    "docs/notes.md": "Notes only.\n",
}


def dyn_host(source):
    """A build file whose step's only source is source, for conservative-import cases."""
    return {"zig/build/dyn_host.zig": (
        'const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
        f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/dyn.zig"), {HOST} }});\n'
        f'    b.step("{DYN}", "Unknowable inputs").dependOn(&b.addRunArtifact(b.addTest(.{{ .root_module = m }})).step);\n}}\n'),
        "zig/src/dyn.zig": source}


class SyntheticRepo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ledger = self.root / "cache" / "ledger.json"
        self.write(FILES)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, files):
        for rel, text in files.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")

    def graph(self):
        return graph_tool.TestGraph(self.root)

    def cli(self, *args):
        cmd = [sys.executable, str(TOOL), "--root", str(self.root), *args]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)

    def test_multi_hop_chain_embed_and_named_module_closure(self):
        g = self.graph()
        self.assertEqual(sorted(g.steps), [CHAIN, OTHER])
        closure = g.closure(CHAIN)
        for rel in ("zig/src/a.zig", "zig/src/b.zig", "zig/src/sub/c.zig", "zig/src/sub/data.txt",
                    "zig/src/lib/root.zig", "zig/build/chain_host.zig"):
            self.assertIn(rel, closure)
        self.assertNotIn("zig/src/other.zig", closure)
        self.assertEqual(g.problems(CHAIN), [])

    def test_import_cycle_terminates_and_comments_are_ignored(self):
        g = self.graph()
        self.assertTrue({"zig/src/other.zig", "zig/src/cyc1.zig", "zig/src/cyc2.zig"} <= g.closure(OTHER))
        self.assertNotIn("zig/src/ghost.zig", g.closure(OTHER))
        self.assertEqual(g.problems(OTHER), [])

    def test_leaf_embed_and_named_module_changes_select_only_their_step(self):
        for rel in ("zig/src/sub/c.zig", "zig/src/sub/data.txt", "zig/src/lib/root.zig", "zig/src/a.zig"):
            with self.subTest(rel=rel):
                result = self.graph().select([rel])
                self.assertFalse(result["fail_open"])
                self.assertEqual(result["selected"], [CHAIN])
                self.assertEqual(result["skipped_unaffected"], [OTHER])
        self.assertEqual(self.graph().select(["zig/src/cyc2.zig"])["selected"], [OTHER])

    def test_recognized_build_file_selects_only_the_steps_it_declares(self):
        g = self.graph()
        self.assertIn("zig/build/other_host.zig", g.recognized)
        self.assertEqual(g.select(["zig/build/other_host.zig"])["selected"], [OTHER])

    def test_fail_open_selects_every_step_with_a_reason(self):
        cases = {(): "no changed paths", ("build.zig",): "build.zig changed", (".zig-version",): ".zig-version changed",
                 ("build.zig.zon",): "build.zig.zon changed", ("zig/build/host_tests.zig",): "host_tests.zig changed",
                 ("zig/build/helper.zig",): "shared build helper", ("zig/src/unmapped.zig",): "in no discovered",
                 ("zig/src/gone.zig",): "deleted or missing", ("zig/src/a.zig", "build.zig"): "build.zig changed"}
        for paths, reason in cases.items():
            with self.subTest(paths=paths):
                result = self.graph().select(list(paths))
                self.assertTrue(result["fail_open"])
                self.assertIn(reason, result["reason"])
                self.assertEqual(result["selected"], [CHAIN, OTHER])
                self.assertEqual(result["skipped_unaffected"], [])

    def test_deleted_file_still_imported_fails_open_and_marks_its_step(self):
        (self.root / "zig/src/sub/c.zig").unlink()
        g = self.graph()
        self.assertTrue(g.select(["zig/src/sub/c.zig"])["fail_open"])
        self.assertTrue(any("missing target sub/c.zig" in p for p in g.problems(CHAIN)))
        self.assertIsNone(g.fingerprint(CHAIN))

    def test_missing_paths_fail_open_before_the_graph_is_built(self):
        g = self.graph()
        plan = g.plan(["zig/src/a.zig", "zig/src/gone.txt"], self.ledger)
        self.assertEqual((plan["fail_open"], plan["reason"]), (True, "zig/src/gone.txt is deleted or missing"))
        self.assertEqual((plan["run"], plan["fingerprints"], g._build), ([CHAIN, OTHER], {}, None))
        self.assertEqual(self.graph().select(["zig/src/a.zig", "docs/gone.md"])["selected"], [CHAIN])

    def test_docs_only_change_selects_nothing(self):
        result = self.graph().select(["docs/notes.md"])
        self.assertFalse(result["fail_open"])
        self.assertEqual((result["selected"], result["ignored"]), ([], ["docs/notes.md"]))

    def test_dynamic_unbound_or_missing_imports_are_conservative(self):
        cases = {"computed": 'pub fn blob(comptime n: []const u8) []const u8 {\n    return @embedFile(n);\n}\n',
                 "unbound": 'const lost = @import("nowhere_bound");\n', "missing": 'const gone = @import("gone.zig");\n'}
        for case, source in cases.items():
            with self.subTest(case=case):
                self.write(dyn_host(source))
                g = self.graph()
                self.assertTrue(g.problems(DYN))
                self.assertIsNone(g.fingerprint(DYN))
                self.assertEqual(g.select(["zig/src/sub/c.zig"])["selected"], [CHAIN, DYN])
                self.assertEqual(g.select(["docs/notes.md"])["selected"], [])
                self.assertEqual(g.plan(["zig/src/sub/c.zig"])["fingerprints"][DYN], None)

    def test_loop_names_caller_modules_runtime_reads_and_build_runner_inputs(self):
        self.write({"zig/src/cfg.zig": "pub const on = true;\n", "zig/fixtures/list.txt": "a\n", "zig/src/param.zig": "",
                    "zig/fixtures/data.json": "{}\n", "zig/src/p.zig": 'const fixture = "zig/fixtures/data.json";\n',
                    "zig/build/extra_host.zig": (
            'const std = @import("std");\nconst cfg = @import("../src/cfg.zig");\npub fn steps(b: *std.Build) void {\n'
            '    _ = b.build_root.handle.access("zig/fixtures/list.txt", .{}) catch {};\n'
            f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/p.zig"), {HOST} }});\n'
            '    inline for (.{ "p", "q" }) |s| {\n        const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));\n'
            '        b.step("test-loop-" ++ s ++ "-host", "loop").dependOn(&run.step);\n    }\n'
            f'    attach(b, b.createModule(.{{ .root_source_file = b.path("zig/src/param.zig"), {HOST} }}));\n}}\n'
            'fn attach(b: *std.Build, m: *std.Build.Module) void {\n'
            '    b.step("test-param-host", "p").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n}\n')})
        g = self.graph()
        self.assertTrue({"test-loop-p-host", "test-loop-q-host", "test-param-host"} <= set(g.steps))
        self.assertIn("zig/src/param.zig", g.closure("test-param-host"))
        self.assertEqual(g.problems("test-param-host"), [])
        self.assertEqual(g.select(["zig/fixtures/data.json"])["selected"], ["test-loop-p-host", "test-loop-q-host"])
        self.assertIn("build runner", g.select(["zig/src/cfg.zig"])["reason"])
        before = g.fingerprint(CHAIN)
        self.write({"zig/fixtures/list.txt": "b\n"})
        self.assertNotEqual(self.graph().fingerprint(CHAIN), before)

    def test_fail_open_plan_ignores_recorded_passes(self):
        graph_tool.record_pass(self.ledger, self.graph().plan(["zig/src/a.zig", "zig/src/cyc1.zig"])["fingerprints"])
        self.assertEqual(self.graph().plan(["zig/src/a.zig"], self.ledger)["skipped_cached"], [CHAIN])
        plan = self.graph().plan(["build.zig"], self.ledger)
        self.assertEqual((plan["run"], plan["skipped_cached"]), ([CHAIN, OTHER], []))

    def test_runtime_directory_reads_are_conservative_and_never_reused(self):
        opener = ('const std = @import("std");\ntest "d" {\n'
                  '    var dir = try std.Io.Dir.cwd().openDir(std.testing.io, "zig/fixtures", .{});\n'
                  '    dir.close(std.testing.io);\n}\n')
        for case, source in {"open": opener, "literal": 'const folder = "zig/fixtures/";\ntest "d" {}\n',
                             "walk": 'test "d" { var w = try folder().walk(a); _ = &w; }\n'}.items():
            with self.subTest(case=case):
                self.write(dyn_host(source))
                self.write({"zig/fixtures/value.txt": "good", "zig/src/b.zig": 'const v = "zig/fixtures/value.txt";\n'})
                g = self.graph()
                self.assertTrue(g.problems(DYN))
                self.assertIsNone(g.fingerprint(DYN))
                self.ledger.parent.mkdir(exist_ok=True)
                self.ledger.write_text(json.dumps({"entries": {DYN: {"fingerprint": "0" * 64, "status": "pass"}}}))
                plan = g.plan(["zig/fixtures/value.txt"], self.ledger)
                self.assertIn(DYN, plan["run"])
                self.assertNotIn(DYN, plan["skipped_cached"])

    def test_each_computed_embed_resolves_exactly_or_stays_conservative(self):
        quoted = 'const zig_text = "@embedFile(\\"quoted\\")";\n'
        embeds = 'const unrelated = @embedFile("unrelated.txt");\nconst actual = @embedFile("act" ++ "ual.txt");\n'
        self.write(dyn_host(embeds + quoted))
        self.write({"zig/src/unrelated.txt": "same", "zig/src/actual.txt": "good"})
        g = self.graph()
        self.assertIn("zig/src/actual.txt", g.closure(DYN))
        self.assertEqual(g.problems(DYN), [])
        self.assertIn(DYN, g.select(["zig/src/actual.txt"])["selected"])
        before = g.fingerprint(DYN)
        self.write({"zig/src/actual.txt": "BAD!"})
        self.assertNotEqual(self.graph().fingerprint(DYN), before)
        self.write(dyn_host('const unrelated = @embedFile("unrelated.txt");\n'
                            'pub fn blob(comptime n: []const u8) []const u8 {\n    return @embedFile(n);\n}\n'))
        g = self.graph()
        self.assertTrue(any("@embedFile(n) has no exact set of targets" in p for p in g.problems(DYN)))
        self.assertIsNone(g.fingerprint(DYN))

    def test_step_names_in_variables_are_found_or_force_the_full_suite(self):
        step = 'b.step("test-tmp-host", "t").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n'
        head = ('const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
                f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/p.zig"), {HOST} }});\n')
        named = '    const name = "test-" ++ "var" ++ "-host";\n    ' + step.replace('"test-tmp-host"', "name")
        self.write({"zig/src/p.zig": "", "zig/build/var_host.zig": head + named + "}\n"})
        g = self.graph()
        self.assertIn("test-var-host", g.steps)
        self.assertEqual(g.unnamed, [])
        self.assertIn("zig/src/p.zig", g.closure("test-var-host"))
        self.write({"zig/build/var_host.zig": head + "    " + step.replace('"test-tmp-host"', "stepName()") + "}\n"})
        graph_tool.record_pass(self.ledger, {CHAIN: self.graph().fingerprint(CHAIN)})
        g = self.graph()
        plan = g.plan(["zig/src/sub/c.zig"], self.ledger)
        self.assertEqual(g.unnamed, ["zig/build/var_host.zig: b.step(stepName(), ...)"])
        self.assertTrue(plan["fail_open"] and plan["discovery_incomplete"] and plan["use_full_suite"])
        self.assertIn("test-host", plan["fallback_action"])
        self.assertEqual((plan["skipped_cached"], plan["fingerprints"]), ([], {}))
        self.assertIn("discovery incomplete", self.cli("--changed", "zig/src/sub/c.zig").stdout)

    def test_mutable_names_unsupported_formats_and_unresolved_tables_force_the_full_suite(self):
        step = 'b.step(NAME, "t").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n'
        head = ('const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
                f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/p.zig"), {HOST} }});\n')
        mutable = '    var name: []const u8 = "test-" ++ "a" ++ "-host";\n    name = "test-" ++ "hidden" ++ "-host";\n    '
        cases = {"mutable_step_name": head + mutable + step.replace("NAME", "name") + "}\n",
                 "unresolved_loop_table": head + '    inline for (names()) |name| {\n        ' + step.replace("NAME", "name")
                 + '    }\n}\nfn names() [1][]const u8 {\n    return .{"test-" ++ "loop" ++ "-host"};\n}\n'}
        cases["mutable_loop_table"] = (head + '    var names = [_][]const u8{"test-" ++ "a" ++ "-host"};\n'
                                       '    for (names) |name| {\n        ' + step.replace("NAME", "name") + "    }\n}\n")
        for spec in ("{x}", "{X}", "{o}", "{b}", "{s:>8}", "{d:0>3}", "{0}", "{any}", "{}", "{{d}}", "{d}"):
            for arg in ("16", '"a"', '"16"', "count"):
                if spec != "{d}" or arg != "16":
                    shape = f'b.fmt("test-{spec}-host", .{{{arg}}})'
                    cases[f"format {spec} {arg}"] = head + "    const count = 16;\n    " + step.replace("NAME", shape) + "}\n"
        for case, build in cases.items():
            with self.subTest(case=case):
                self.write({"zig/src/p.zig": "", "zig/build/var_host.zig": build})
                g = self.graph()
                self.assertEqual(sorted(g.steps), [CHAIN, OTHER])
                self.assertEqual(len(g.unnamed), 1)
                plan = g.plan(["zig/src/sub/c.zig"], self.ledger)
                self.assertTrue(plan["fail_open"] and plan["discovery_incomplete"] and plan["use_full_suite"])
        done = self.cli("--changed", "build.zig", "--ledger", str(self.ledger), "--json")
        out = json.loads(done.stdout)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(out["fail_open"] and out["discovery_incomplete"] and out["use_full_suite"])
        self.assertEqual((out["skipped_cached"], out["fingerprints"]), ([], {}))
        for arg, name in (("0x10", "test-16-host"), ("1_000", "test-1000-host"), ("7", "test-7-host")):
            self.write({"zig/build/var_host.zig": head + "    " + step.replace("NAME", f'b.fmt("test-{{d}}-host", .{{{arg}}})')
                        + "}\n"})
            self.assertIn(name, self.graph().steps)

    def test_mutable_or_unsupported_format_embeds_stay_conservative(self):
        mutable = ('test "a" {\n    comptime var file: []const u8 = "initial.txt";\n    file = "actual.txt";\n'
                   '    _ = @embedFile(file);\n}\n')
        hexed = 'const std = @import("std");\nconst actual = @embedFile(std.fmt.comptimePrint("{x}.txt", .{16}));\n'
        self.write({"zig/src/initial.txt": "same", "zig/src/actual.txt": "good", "zig/src/16.txt": "same",
                    "zig/src/10.txt": "good"})
        for case, source in {"mutable_computed_embed": mutable, "hex_format_computed_embed": hexed}.items():
            with self.subTest(case=case):
                self.write(dyn_host(source))
                g = self.graph()
                self.assertTrue(any("has no exact set of targets" in p for p in g.problems(DYN)), g.problems(DYN))
                self.assertIsNone(g.fingerprint(DYN))
                self.assertIn(DYN, g.plan(["zig/src/10.txt", "zig/src/actual.txt", "zig/src/dyn.zig"], self.ledger)["run"])
        self.write(dyn_host(hexed.replace("{x}", "{d}").replace("16}", "0x10}")))
        g = self.graph()
        self.assertIn("zig/src/16.txt", g.closure(DYN))
        self.assertEqual(g.problems(DYN), [])

    def test_closed_loop_block_and_function_scopes_never_resolve_a_later_use(self):
        loop = '    inline for (.{"initial.txt"}) |file| {\n        _ = @embedFile(file);\n    }\n'
        use = '    const file = "actual.txt";\n    _ = @embedFile(file);\n}\n'
        capture = ('    const maybe: ?[]const u8 = "actual.txt";\n'
                   '    if (maybe) |file| {\n        _ = @embedFile(file);\n    }\n}\n')
        earlier = '    const file = "initial.txt";\n    _ = @embedFile(file);\n'
        blob = 'fn blob(comptime file: []const u8) []const u8 {\n    return @embedFile(file);\n}\n'
        self.write({"zig/src/initial.txt": "same", "zig/src/actual.txt": "good"})
        exact = {"closed_loop_same_test": 'test "a" {\n' + loop + use,
                 "closed_loop_other_test": 'test "x" {\n' + loop + '}\ntest "a" {\n' + use,
                 "for_else_branch": 'test "a" {\n    inline for (.{"initial.txt"}) |file| _ = @embedFile(file) else {\n'
                 '    ' + use + '}\n'}
        unknown = {"closed_block_if_capture": 'test "a" {\n    {\n    ' + earlier.replace("\n    ", "\n        ")
                   + '    }\n' + capture,
                   "earlier_test_if_capture": 'test "x" {\n' + earlier + '}\ntest "a" {\n' + capture,
                   "unindented_earlier_test": 'test "x" {\n' + earlier.replace("    ", "") + '}\ntest "a" {\n' + capture,
                   "earlier_fn_param_if_capture": blob + 'test "x" {\n    _ = blob("initial.txt");\n}\ntest "a" {\n' + capture,
                   "multi_object_loop": 'test "a" {\n    inline for (.{"actual.txt"}, .{"initial.txt"}) |file, other| {\n'
                   '        _ = other;\n        _ = @embedFile(file);\n    }\n}\n'}
        for case, source in {**exact, **unknown}.items():
            with self.subTest(case=case):
                self.write(dyn_host(source))
                g = self.graph()
                if case in exact:
                    self.assertEqual(g.problems(DYN), [])
                    self.assertIn("zig/src/actual.txt", g.closure(DYN))
                else:
                    self.assertIn("zig/src/dyn.zig: @embedFile(file) has no exact set of targets", g.problems(DYN))
                    self.assertIsNone(g.fingerprint(DYN))
                self.assertIn(DYN, g.plan(["zig/src/actual.txt"], self.ledger)["run"])
        head = ('const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
                f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/p.zig"), {HOST} }});\n')
        step = '    b.step(name, "t").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n'
        closed = '    for ([_][]const u8{"test-" ++ "a" ++ "-host"}) |name| {\n        _ = name;\n    }\n'
        self.write({"zig/src/p.zig": "", "zig/build/var_host.zig": head + closed
                    + '    const name = "test-" ++ "hidden" ++ "-host";\n' + step + "}\n"})
        g = self.graph()
        self.assertEqual((set(g.steps) - {CHAIN, OTHER, DYN}, g.unnamed), ({"test-hidden-host"}, []))
        block = '    {\n        const name = "test-" ++ "a" ++ "-host";\n        _ = name;\n    }\n'
        maybe = '    const maybe: ?[]const u8 = "test-" ++ "hidden" ++ "-host";\n    if (maybe) |name| {\n    '
        self.write({"zig/build/var_host.zig": head + block + maybe + step + "    }\n}\n"})
        g = self.graph()
        self.assertEqual((set(g.steps) - {CHAIN, OTHER, DYN}, len(g.unnamed)), (set(), 1))
        self.assertTrue(g.select([])["use_full_suite"])

    def test_escaped_literals_are_never_decoded_and_qualified_helper_calls_count(self):
        head = ('const std = @import("std");\npub fn steps(b: *std.Build) void {\n'
                f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/p.zig"), {HOST} }});\n')
        step = 'b.step(NAME, "t").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n'
        for case, name in {"escaped_step_name": '"test-" ++ "\\x61" ++ "-host"',
                           "escaped_tag_name": '"test-" ++ @tagName(.@"\\x61") ++ "-host"'}.items():
            with self.subTest(case=case):
                build = head + "    " + step.replace("NAME", name) + "}\n"
                self.write({"zig/src/p.zig": "", "zig/build/var_host.zig": build})
                g = self.graph()
                self.assertEqual((sorted(g.steps), len(g.unnamed)), ([CHAIN, OTHER], 1))
                self.assertTrue(g.plan(["zig/src/sub/c.zig"], self.ledger)["use_full_suite"])
        escaped = dyn_host('const a = @embedFile("act" ++ "\\x75" ++ "al.txt");\n')
        self.write({"zig/src/actual.txt": "good", **escaped})
        self.assertTrue(any("has no exact set of targets" in p for p in self.graph().problems(DYN)))
        helper = 'fn add(b: *std.Build, m: *std.Build.Module, name: []const u8) void {\n    '
        helper += step.replace("NAME", "name") + "}\n"
        calls = (f'    const q = b.createModule(.{{ .root_source_file = b.path("zig/src/q.zig"), {HOST} }});\n'
                 '    add(b, m, "test-" ++ "a" ++ "-host");\n    QUAL.add(b, q, "test-" ++ "hidden" ++ "-host");\n}\n')
        for case, build in {"mixed_nonpub": head + calls.replace("QUAL", "@This()") + helper,
                            "mixed_pub": head + calls.replace("QUAL", "@This()") + "pub " + helper,
                            "all_qualified": head + calls.replace("    add(", "    S.add(").replace("QUAL", "S")
                            + "const S = struct {\n" + helper + "};\n"}.items():
            with self.subTest(case=case):
                self.write({"zig/src/p.zig": "", "zig/src/q.zig": "", "zig/build/var_host.zig": build})
                g = self.graph()
                self.assertEqual(g.unnamed, [])
                self.assertEqual(set(g.steps) - {CHAIN, OTHER, DYN}, {"test-a-host", "test-hidden-host"})
                self.assertEqual(g.problems("test-hidden-host"), [])
                self.assertLessEqual({"zig/src/p.zig", "zig/src/q.zig"}, g.closure("test-hidden-host"))

    def test_string_char_comment_and_multiline_contents_are_never_read_as_code(self):
        self.assertEqual(parse_tool.code("a = '\"'; // {\nb = \\\\{ \"\n  \\\\c\n;"), "a = ' '; \nb = \"\\\\\"\n;")
        self.assertEqual(parse_tool.unescape(r'\x41\u{42}\n\"\\'), 'AB\n"\\')
        loop = '    inline for (.{"initial.txt"}) |file| {\n        _ = file;\nBODY    }\n'
        self.write({"zig/src/initial.txt": "same", "zig/src/actual.txt": "good"})
        for case, (pre, post) in {"string_for": ("", '    _ = "for (files) |file| {";\n'),
                                  "string_const": ("", '    _ = "const file = other;";\n'),
                                  "multiline_const": ("", '    _ = \\\\const file = "initial.txt"; {\n    ;\n'),
                                  "inline_multiline": (loop.replace("BODY", '        _ = \\\\{\n        ;\n'), ""),
                                  "char_and_comment": (loop.replace("BODY", "        _ = '\"'; // {\n"), "")}.items():
            with self.subTest(case=case):
                top = 'const other = "initial.txt";\nconst files = .{"initial.txt"};\ntest "a" {\n' + pre
                self.write(dyn_host(top + '    const file = "actual.txt";\n' + post + '    _ = @embedFile(file);\n}\n'))
                self.assertEqual(((g := self.graph()).problems(DYN), "zig/src/actual.txt" in g.closure(DYN)), ([], True))
        head = ('const std = @import("std");\nconst alt = "test-" ++ "a" ++ "-host";\nconst names = .{alt};\n'
                f'pub fn steps(b: *std.Build) void {{\n    const m = b.createModule(.{{ .root_source_file = '
                f'b.path("zig/src/p.zig"), {HOST} }});\n')
        step = '    b.step(NAME, "t").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n}\n'
        hidden, ml = '    const name = "test-" ++ "hidden" ++ "-host";\n', '    _ = \\\\{\n    ;\n'
        for fake in (hidden + '    _ = "const name = alt; for (names) |name| {";\n',
                     '    inline for (names) |name| {\n        _ = name;\n    ' + ml + '    }\n' + hidden):
            self.write({"zig/src/p.zig": "", "zig/build/var_host.zig": head + fake + step.replace("NAME", "name")})
            self.assertEqual((set((g := self.graph()).steps) - {CHAIN, OTHER, DYN}, g.unnamed), ({"test-hidden-host"}, []))
        self.write({"zig/build/var_host.zig": head + step.replace("NAME", '\n        \\\\test-hidden-host\n    ')})
        self.assertEqual(((g := self.graph()).unnamed, "test-hidden-host" in g.steps), ([], True))

    def test_build_path_arguments_resolve_exactly_or_stay_conservative(self):
        two = ('const std = @import("std");\nTOP pub fn steps(b: *std.Build) void {\n    const lib = b.createModule(.{ '
               f'.root_source_file = b.path("zig/src/lib/root.zig"), {HOST} }});\nPRE    const m = b.createModule(.{{ '
               f'.root_source_file = ROOT, {HOST} }});\n    const st = b.step("test-two-host", "t");\n'
               '    st.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n'
               '    st.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lib })).step);\n}\n')
        mk = 'fn mk(b: *std.Build, root: []const u8) std.Build.LazyPath {\n    return b.path(root);\n}\n'
        var = '    var p: []const u8 = "zig/src/b.zig";\n    p = "zig/src/unmapped.zig";\n'
        cases = {"const_concat": ("", '    const p = "zig/src/un" ++ "mapped.zig";\n', "b.path(p)"),
                 "const_fmt": ("", '    const p = b.fmt("zig/src/{s}.zig", .{"unmapped"});\n', "b.path(p)"),
                 "helper_param": (mk, "", 'mk(b, "zig/src/un" ++ "mapped.zig")'),
                 "escaped_literal": ("", "", 'b.path("zig/src/\\x75nmapped.zig")'), "var_binding": ("", var, "b.path(p)")}
        for case, (top, pre, root) in cases.items():
            with self.subTest(case=case):
                self.write({"zig/build/two_host.zig": two.replace("TOP ", top).replace("PRE", pre).replace("ROOT", root)})
                g, exact = self.graph(), case in ("const_concat", "const_fmt", "helper_param")
                problems, closure, fp = g.problems("test-two-host"), g.closure("test-two-host"), g.fingerprint("test-two-host")
                self.assertEqual((problems == [], "zig/src/unmapped.zig" in closure or not exact), (exact, True))
                self.assertEqual((any("computed build path" in p for p in problems), fp is None), (not exact, not exact))

    def test_a_computed_top_level_get_that_extends_a_step_is_conservative(self):
        cross = ('const name = "test-" ++ "dyn" ++ "-host";\npub fn cross(b: *std.Build) void {\n'
                 '    const top = b.top_level_steps.get(name) orelse return;\n'
                 f'    const m = b.createModule(.{{ .root_source_file = b.path("zig/src/extra.zig"), {HOST} }});\n'
                 '    top.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);\n}\n')
        files = dyn_host("test {}\n")
        files["zig/build/dyn_host.zig"] += cross
        self.write({**files, "zig/src/extra.zig": "test {}\n"})
        g = self.graph()
        self.assertIn("zig/src/extra.zig", g.closure(DYN))
        self.assertIn("zig/build/dyn_host.zig walks the top-level steps", g.problems(DYN))
        self.assertEqual(g.problems(CHAIN), [])

    def test_paths_that_leave_the_repository_are_never_read(self):
        outside = Path(self.tmp.name + "-outside.txt")
        self.addCleanup(lambda: outside.unlink() if outside.exists() else None)
        outside.write_text("outside")
        os.symlink(str(outside), str(self.root / "zig/src/outside.txt"))
        real = os.path.realpath(str(self.root))
        for rel in ("/etc/hosts", "zig/../../outside.txt", "zig/../zig/src/a.zig", "zig/src/outside.txt"):
            self.assertIsNone(parse_tool.safe_repo_path(real, rel))
        self.assertTrue(parse_tool.safe_repo_path(real, "zig/src/a.zig").endswith("a.zig"))
        for case, source in {"symlink": 'const blob = @embedFile("outside.txt");\n',
                             "lexical": 'const path = "zig/../../' + outside.name + '";\n',
                             "literal symlink": 'const path = "zig/src/outside.txt";\n'}.items():
            with self.subTest(case=case):
                self.write(dyn_host(source))
                g = self.graph()
                self.assertTrue(any("leaves the repository" in p for p in g.problems(DYN)))
                self.assertIsNone(g.fingerprint(DYN))
                self.assertFalse([p for p in g.closure(DYN) if parse_tool.safe_repo_path(real, p) is None])
        before = graph_tool.fingerprint_step(self.root, DYN, ["zig/src/outside.txt"], "0.17.0")
        outside.write_text("changed outside")
        self.assertEqual(graph_tool.fingerprint_step(self.root, DYN, ["zig/src/outside.txt"], "0.17.0"), before)

    def test_host_toolchain_literal_ignored_while_escaping_build_reads_fail_open(self):
        with tempfile.TemporaryDirectory() as ext:
            real, ext_posix = os.path.realpath(str(self.root)), Path(ext).as_posix()
            self.assertEqual(parse_tool.files_under(real, ext_posix), ([], True))
            self.assertEqual(parse_tool.files_under(real, "/no/such/host/toolchain"), ([], True))
            # Unrelated absolute fallback beside Dir.cwd() (like /opt/rocm/bin) must not poison _outside.
            self.write({"zig/build/tool.zig": 'const std = @import("std");\npub fn probe(b: *std.Build) []const u8 {\n'
                        f'    std.Io.Dir.cwd().access(b.graph.io, "zig/src", .{{}}) catch {{}};\n'
                        f'    return b.pathResolve(&.{{ std.fs.path.dirname("hipcc") orelse "{ext_posix}", "..", "include" }});\n}}\n'})
            g = self.graph()
            self.assertEqual((g.problems(CHAIN), g.select(["zig/src/sub/c.zig"])["selected"]), ([], [CHAIN]))
            self.assertIsNotNone(g.fingerprint(CHAIN))
            os.symlink(ext, str(self.root / "zig/src/ext_link"))
            for case, body in {"symlink": 'std.Io.Dir.cwd().openDir(b.graph.io, "zig/src/ext_link", .{})',
                               "direct_abs": f'std.Io.Dir.cwd().openDir(b.graph.io, "{ext_posix}", .{{}})',
                               "direct_dotdot": 'b.build_root.handle.openDir(b.graph.io, "../outside", .{})'}.items():
                with self.subTest(case=case):
                    self.write({"zig/build/tool.zig": f'const std = @import("std");\npub fn f(b: *std.Build) void {{ _ = {body}; }}\n'})
                    g = self.graph()
                    self.assertTrue(any("leaves the repository" in p for p in g.problems(CHAIN)) and g.fingerprint(CHAIN) is None)

    def test_fail_open_plan_skips_fingerprints(self):
        g = self.graph()
        plan = g.plan(["build.zig"], self.ledger)
        self.assertEqual((plan["fingerprints"], plan["run"], plan["skipped_cached"], g._build), ({}, [CHAIN, OTHER], [], None))

    def test_fingerprints_are_deterministic_and_cover_only_the_closure(self):
        first, files = self.graph().fingerprint(CHAIN), ["zig/src/b.zig", "zig/src/a.zig"]
        self.assertRegex(first, r'^[0-9a-f]{64}$')
        self.assertEqual(self.graph().fingerprint(CHAIN), first)
        fp = lambda f, v="0.17.0", d=None: graph_tool.fingerprint_step(self.root, CHAIN, f, v, d)
        self.assertEqual(fp(files), fp(files[::-1], d={}))
        self.assertNotEqual(fp(files), fp(files, "0.17.1"))
        self.write({"zig/src/other.zig": 'const one = @import("cyc1.zig");\n'})
        self.assertEqual(self.graph().fingerprint(CHAIN), first)

    def test_ledger_reuse_and_invalidation(self):
        changed = ["zig/src/sub/c.zig"]
        plan = self.graph().plan(changed, self.ledger)
        self.assertEqual((plan["run"], plan["skipped_cached"]), ([CHAIN], []))
        graph_tool.record_pass(self.ledger, {CHAIN: plan["fingerprints"][CHAIN]})
        self.assertEqual((os.listdir(self.ledger.parent), self.graph().plan(changed, self.ledger)["skipped_cached"]), (["ledger.json"], [CHAIN]))
        self.write({"zig/src/sub/c.zig": 'pub const data = @embedFile("data.txt"); \n'})
        plan = self.graph().plan(changed, self.ledger)
        self.assertEqual((plan["run"], plan["skipped_cached"]), ([CHAIN], []))
        graph_tool.record_pass(self.ledger, plan["fingerprints"])
        self.assertEqual(self.graph().plan(changed, self.ledger)["skipped_cached"], [CHAIN])
        self.write({".zig-version": "0.17.1\n"})
        self.assertEqual(self.graph().plan(changed, self.ledger)["run"], [CHAIN])
        plan = self.graph().plan([".zig-version"], self.ledger)
        self.assertEqual((plan["fail_open"], plan["run"], plan["skipped_cached"]), (True, [CHAIN, OTHER], []))

    def test_ledger_only_skips_recorded_passes(self):
        fp = self.graph().fingerprint(CHAIN)
        self.ledger.parent.mkdir(parents=True)
        self.ledger.write_text(json.dumps({"version": 1, "entries": {CHAIN: {"fingerprint": fp, "status": "fail"}}}), encoding="utf-8")
        self.assertEqual(graph_tool.plan_cached({CHAIN: fp}, self.ledger), ([CHAIN], []))
        self.ledger.write_text("not json", encoding="utf-8")
        self.assertEqual(graph_tool.plan_cached({CHAIN: fp, DYN: None}, self.ledger), ([CHAIN, DYN], []))
        self.assertRaises(ValueError, graph_tool.record_pass, self.ledger, {DYN: None})

    def test_failed_atomic_write_keeps_the_old_ledger_and_no_temp_file(self):
        graph_tool.record_pass(self.ledger, {CHAIN: "a" * 64})
        before = self.ledger.read_bytes()
        with mock.patch.object(graph_tool.os, "replace", side_effect=OSError("disk full")):
            self.assertRaises(OSError, graph_tool.record_pass, self.ledger, {OTHER: "b" * 64})
        self.assertEqual((self.ledger.read_bytes(), os.listdir(self.ledger.parent)), (before, ["ledger.json"]))

    def test_cli_json_explain_and_record_pass(self):
        done = self.cli("--changed", "zig/src/sub/c.zig", "--json")
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertTrue({"fail_open", "reason", "discovered_count", "selected", "skipped_unaffected", "fingerprints", "skipped_cached"} <= set(result))
        self.assertEqual((result["selected"], result["discovered_count"]), ([CHAIN], 2))
        explain = self.cli("--explain", CHAIN)
        self.assertEqual(explain.returncode, 0, explain.stderr)
        self.assertTrue(f"fingerprint {result['fingerprints'][CHAIN]}" in explain.stdout and "  zig/src/sub/data.txt\n" in explain.stdout)
        recorded = self.cli("--ledger", str(self.ledger), "--record-pass", CHAIN)
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        again = json.loads(self.cli("--changed", "zig/src/sub/c.zig", "--json", "--ledger", str(self.ledger)).stdout)
        self.assertEqual((again["run"], again["skipped_cached"], self.cli("--explain", "test-nope-host").returncode), ([], [CHAIN], 2))
        self.assertIn("fail_open true", self.cli("--changed").stdout)


@unittest.skipUnless((REPO / "zig/build").is_dir() and (REPO / "build.zig").is_file(), "needs the TensorFold tree")
class RealRepo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = graph_tool.TestGraph(REPO)

    def test_discovers_real_host_steps(self):
        self.assertGreaterEqual(len(self.g.steps), 40)
        self.assertTrue(all(n.startswith("test-") and n.endswith("-host") for n in self.g.steps))
        self.assertIn("test-kv-compress-lossless-host", self.g.steps)

    def test_real_fingerprint_is_deterministic(self):
        name = "test-kv-compress-lossless-host"
        self.assertEqual(self.g.problems(name), [])
        self.assertIn("zig/src/core/kv_compress_lossless/codec.zig", self.g.closure(name))
        self.assertTrue({"build.zig", ".zig-version", *self.g.build} <= self.g.build_inputs())
        files = self.g.closure(name) | self.g.build_inputs() | self.g._reads
        fresh = graph_tool.fingerprint_step(REPO, name, files, self.g.zig_version, {})
        self.assertEqual(self.g.fingerprint(name), fresh)

    def test_leaf_changes_select_only_steps_whose_closure_holds_them(self):
        for leaf in ("zig/src/core/kv_compress_lossless/codec.zig", "zig/tests/drama_prefill_plan.zig"):
            with self.subTest(leaf=leaf):
                result = self.g.select([leaf])
                reaching = set(self.g.reaching(leaf))
                self.assertFalse(result["fail_open"])
                self.assertTrue(reaching)
                self.assertEqual(set(result["selected"]), reaching | set(result["conservative"]))
                self.assertLess(len(result["selected"]), result["discovered_count"])
        isolated = self.g.select(["zig/tests/drama_prefill_plan.zig"])
        self.assertEqual(self.g.reaching("zig/tests/drama_prefill_plan.zig"), ["test-drama-prefill-host"])
        self.assertIn("test-drama-prefill-host", isolated["selected"])
        self.assertLessEqual(set(isolated["selected"]) - set(isolated["conservative"]), {"test-drama-prefill-host"})

    def test_template_inventory_walk_is_conservative_and_never_reused(self):
        name = "test-template-prefix-host"
        self.assertIn("zig/template_prefix_test.zig: opens or walks a directory at run time", self.g.problems(name))
        self.assertIsNone(self.g.fingerprint(name))
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            ledger.write_text(json.dumps({"entries": {name: {"fingerprint": "0" * 64, "status": "pass"}}}))
            plan = self.g.plan(["zig/template_prefix_test.zig"], ledger)
        self.assertIn(name, plan["run"])
        self.assertNotIn(name, plan["skipped_cached"])

    def test_build_zig_plan_with_a_ledger_is_fast_and_never_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            began, graph = time.monotonic(), graph_tool.TestGraph(REPO)
            plan, elapsed = graph.plan(["build.zig"], Path(tmp) / "ledger.json"), time.monotonic() - began
        self.assertEqual((plan["fail_open"], len(plan["run"]), plan["fingerprints"], plan["skipped_cached"], graph._build), (True, len(graph.steps), {}, [], None))
        self.assertLess(elapsed, 10.0)

    def test_missing_path_plan_is_fast_and_never_builds_the_graph(self):
        began, graph = time.monotonic(), graph_tool.TestGraph(REPO)
        plan, elapsed = graph.plan(["zig/src/core/no_such_file.zig"]), time.monotonic() - began
        self.assertEqual((plan["fail_open"], plan["reason"]), (True, "zig/src/core/no_such_file.zig is deleted or missing"))
        self.assertEqual((len(plan["run"]), plan["fingerprints"], graph._build), (len(graph.steps), {}, None))
        self.assertLess(elapsed, 10.0)

    def test_build_zig_and_zig_version_fail_open(self):
        for path in ("build.zig", ".zig-version", "zig/build/host_tests.zig"):
            with self.subTest(path=path):
                result = self.g.select([path])
                self.assertTrue(result["fail_open"])
                self.assertEqual(result["selected"], sorted(self.g.steps))


if __name__ == "__main__":
    unittest.main()
