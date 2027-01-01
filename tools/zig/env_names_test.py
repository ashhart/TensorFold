"""env_names.py: reads found by lookup call, computed lookups failing closed, scopes, gates and the doc's rows."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import env_lookups
import env_names
import env_scope

READS = '''const std = @import("std");
const key_name = "TF_BY_CONSTANT";
pub fn path(env: ?*const std.process.Environ.Map) ?[]const u8 {
    const e = env orelse return null;
    return e.get("HOME") orelse e.get("USERPROFILE");
}
fn proxies(m: *const std.process.Environ.Map) void {
    _ = m.get("https_proxy");
    _ = std.c.getenv("PATH");
    _ = std.c.getenv(key_name);
}
fn knobs(get: *const fn ([]const u8) ?[]const u8) void {
    _ = get("TMPDIR");
}
// _ = std.c.getenv("TF_IN_A_COMMENT");
test "a test block" {
    _ = std.c.getenv("TF_IN_A_TEST");
}
const label = "TF_LOOKS_LIKE_ONE";
'''
COMPUTED = '''const std = @import("std");
fn lookup(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}
pub fn read() void {
    _ = lookup("TF_THROUGH_WRAPPER");
    for ([_][:0]const u8{ "TF_LISTED_A", "TF_LISTED_B" }) |n| _ = std.c.getenv(n);
}
'''
GATED = '''const std = @import("std");
pub fn main() void {
    _ = if (comptime @import("build_options").slide_test_hooks) hook() else 0;
}
fn hook() u32 {
    _ = std.c.getenv("TF_HOOK");
    return 0;
}
'''
CLOSED = '''const std = @import("std");
test "a test block" {
    _ = std.c.getenv("TF_IN_A_TEST");
} // closes the test
pub fn after() void {
    _ = std.c.getenv("TF_AFTER_THE_TEST");
}
'''
WRAPPED = '''const std = @import("std");
fn lookup(name: [:0]const u8, other: [:0]const u8) ?[]const u8 {
    _ = std.c.getenv(other);
    return std.mem.span(std.c.getenv(name) orelse return null);
}
pub fn read() void {
    _ = lookup("TF_THROUGH_WRAPPER", "TF_SECOND");
}
'''
ARRAYS = '''const std = @import("std");
const typed: [2][:0]const u8 = .{ "TF_TYPED_A", "TF_TYPED_B" }; // a typed initializer
const empty = [_][:0]const u8{};
const mixed = [_][:0]const u8{ "TF_MIXED", other_name };
pub fn read(n: [:0]const u8) void {
    _ = std.c.getenv(n);
}
'''
ALIASED = '''const env = @import("sys").environment;
pub fn read() !bool {
    return env.read(bool, "TF_THROUGH_AN_ALIAS", false);
}
'''
CONCATENATED = '''const std = @import("std");
fn lookup(name: [:0]const u8) ?[*:0]const u8 {
    return std.c.getenv(name ++ name);
}
'''
DIRECT = '''const setting = @import("helpers/env_helper.zig").setting;
const helper = @import("helpers/env_helper.zig");
const get = helper.setting;
pub fn read() void {
    _ = setting(0, "TF_THROUGH_A_DIRECT_ALIAS");
    _ = get(0, "TF_THROUGH_A_MEMBER_COPY");
}
'''
TEST_ALLOC = '''const std = @import("std");
const t = std.testing;
pub fn env(a: std.mem.Allocator, key: []const u8) !?[]u8 {
    _ = try t.environ.getAlloc(a, "TF_TEST_ALLOC");
    return t.environ.getAlloc(a, key);
}
'''
CHAIN = '''const getenv = @import("helpers/env_helper.zig").getenv;
const Sources = struct {
    pub const env = getenv;
};
pub fn pool(key: [:0]const u8) void {
    poolFor(Sources, key);
}
fn poolFor(comptime Host: type, key: [:0]const u8) void {
    _ = Host.env("TF_THROUGH_THE_CHAIN");
    _ = Host.env("lowercase_through_the_chain");
    _ = Host.env(key);
}
'''
COMMENTED = '''const std = @import("std");
pub fn read() void {
    _ = std.c.getenv("TF_SPELLED"); // a variable such as "TF_IN_A_TRAILING_COMMENT" is only an example
}
'''
GRAPH ="\n".join(["M\t0\tzig/src/server.zig", "M\t1\tzig/src/tool.zig", "M\t2\tzig/src/only_tests.zig",
                   "M\t3\tzig/src/lib/root.zig", "I\t0\tlib\t3", "I\t1\tlib\t3",
                   "C\texe\ttensorfold-native\t0\tdist", "C\texe\ttf-tool\t1\t-", "C\ttest\ttest\t2\t-", ""])


def tree(root: Path, files: dict[str, str]) -> list:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return env_names.sources(root)


class Reads(unittest.TestCase):
    def test_strict_reads_require_linked_rules_even_when_documented(self):
        parser = "zig/src/platform/environment.zig"
        files = {
            parser: 'pub const rules = @import("environment_split.zig").rules;\n',
            "zig/src/platform/environment_split.zig": '.{ .name = "TF_REGISTERED", .kind = .flag },\n',
            "zig/src/platform/environment_unlinked.zig": '.{ .name = "TF_MISSING", .kind = .flag },\n',
            "zig/src/reader.zig": '''const env = @import("platform").environment;
pub fn start() void {
    _ = env.read(bool, "TF_REGISTERED", false);
    _ = env.read(bool, "TF_MISSING", false);
    _ = env.parse("TF_PARSE_MISSING", "1");
    // _ = env.read(bool, "TF_COMMENT", false);
}
test "test inputs need no row" {
    _ = env.parse("TF_TEST", "1");
}
''',
            "docs/environment-names.md": '| `TF_MISSING` | release | other |\n',
        }
        with tempfile.TemporaryDirectory() as d:
            srcs = tree(Path(d), files)
            issues = env_names.strict_problems(srcs)
            self.assertEqual(len(issues), 2)
            self.assertTrue(any("TF_MISSING has no strict" in p for p in issues))
            self.assertTrue(any("TF_PARSE_MISSING has no strict" in p for p in issues))
            files[parser] += 'pub const extra = @import("environment_unlinked.zig").rules;\n'
            issues = env_names.strict_problems(tree(Path(d), files))
            self.assertEqual(len(issues), 1)
            self.assertIn("TF_PARSE_MISSING", issues[0])

    def test_registry_sweep_includes_split_nemotron_rules(self):
        paths = ("environment.zig", "environment_safe_rules.zig", "environment_dsv41_rules.zig", "environment_nemotron_rules.zig")
        names = ("TF_MAIN", "TF_SAFE", "TF_DSV", "TF_TAP_DIAG")
        sources = [env_names.er.Source("zig/src/platform/" + path, '.{ .name = "' + name + '" },')
                   for path, name in zip(paths, names)]
        self.assertEqual(set(env_names.named(sources[0], "registry", sources)), set(names))

    def test_lookups_by_call_find_lowercase_and_underscore_free_names(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", ()), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, problems = env_names.reads(tree(Path(d), {"zig/src/reads.zig": READS}))
        names = {n for r in found for n in r.names}
        self.assertEqual(names, {"HOME", "USERPROFILE", "https_proxy", "PATH", "TF_BY_CONSTANT", "TMPDIR"})
        self.assertEqual(problems, [])

    def test_an_unwrapped_typed_environment_map_field_is_a_read(self):
        config = 'const std = @import("std");\npub const Config = struct { environ: ?*const std.process.Environ.Map = null };\n'
        read = 'pub fn read(srv: anytype) void {\n    if (srv.config.environ) |env|\n        _ = env.get("TF_FIELD_UNWRAPPED");\n}\n'
        unrelated = 'pub fn read(environ: anytype) void {\n    _ = environ.get("TF_UNRELATED");\n}\n'
        files = {"zig/src/config.zig": config, "zig/src/read.zig": read, "zig/src/unrelated.zig": unrelated}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", ()), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, problems = env_names.reads(tree(Path(d), files))
        self.assertEqual({n for r in found for n in r.names}, {"TF_FIELD_UNWRAPPED"})
        self.assertEqual(problems, [])

    def test_a_shaped_literal_no_lookup_reads_needs_an_explanation(self):
        shaped = {"TF_LOOKS_LIKE_ONE": "zig/src/reads.zig:19"}
        found = env_names.problems({}, {}, shaped)
        self.assertIn("no lookup reads it", found[0])
        with mock.patch.object(env_lookups, "NOT_READ", {"TF_LOOKS_LIKE_ONE": "a label"}):
            self.assertEqual(env_names.problems({}, {}, shaped), [])

    def test_forced_labels_are_explicit_and_cannot_hide_a_real_read(self):
        root = Path(__file__).resolve().parents[2]
        names = {row["name"] for family in ("qwen35", "inkling2")
                 for row in json.loads((root / f"tools/zig/forced_path_{family}.json").read_text())["switches"]
                 if row["kind"] == "family"}
        for name in names:
            self.assertIn("CLI selector label", env_lookups.NOT_READ.get(name, ""))
            with mock.patch.object(env_lookups, "NOT_READ", {name: env_lookups.NOT_READ[name]}):
                shaped = {name: "zig/src/fixture.zig:1"}
                self.assertEqual([], env_names.problems({}, {}, shaped))
                problems = env_names.problems({name: {"release"}}, {name: ("release", "other")}, shaped)
                self.assertTrue(any(f"NOT_READ {name} is read" in p for p in problems))

    def test_a_computed_lookup_fails_closed_until_listed(self):
        files = {"zig/src/computed.zig": COMPUTED}
        with tempfile.TemporaryDirectory() as d:
            srcs = tree(Path(d), files)
            with mock.patch.object(env_lookups, "WRAPPERS", ()), mock.patch.object(env_lookups, "NAMED", {}):
                _, problems = env_names.reads(srcs)
            self.assertEqual(len(problems), 2)
            self.assertTrue(all("computed lookup" in p for p in problems))
            wrapper = (("zig/src/computed.zig", "lookup", 0, "file"),)
            named = {("zig/src/computed.zig", "std.c.getenv(n)"): ("TF_LISTED_A", "TF_LISTED_B")}
            with mock.patch.object(env_lookups, "WRAPPERS", wrapper), mock.patch.object(env_lookups, "NAMED", named):
                found, problems = env_names.reads(srcs)
            self.assertEqual(problems, [])
            self.assertEqual({n for r in found for n in r.names}, {"TF_THROUGH_WRAPPER", "TF_LISTED_A", "TF_LISTED_B"})
            stale = {("zig/src/computed.zig", "std.c.getenv(gone)"): ("TF_GONE",)} | named
            with mock.patch.object(env_lookups, "WRAPPERS", wrapper), mock.patch.object(env_lookups, "NAMED", stale):
                _, problems = env_names.reads(srcs)
            self.assertEqual(len(problems), 1)
            self.assertTrue(problems[0].startswith("warning: ") and "matches no computed lookup" in problems[0])

    def test_a_wrapper_exempts_only_its_forwarding_read(self):
        wrapper = (("zig/src/wrapped.zig", "lookup", 0, "file"),)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", wrapper), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, problems = env_names.reads(tree(Path(d), {"zig/src/wrapped.zig": WRAPPED}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_THROUGH_WRAPPER"})
        self.assertEqual(problems, ["zig/src/wrapped.zig:3: computed lookup std.c.getenv(other) is not in "
                                    "tools/zig/env_lookups.py"])

    def test_a_wrapper_s_concatenated_name_is_not_its_forwarding_read(self):
        wrapper = (("zig/src/joined.zig", "lookup", 0, "file"),)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", wrapper), \
                mock.patch.object(env_lookups, "NAMED", {}):
            _, problems = env_names.reads(tree(Path(d), {"zig/src/joined.zig": CONCATENATED}))
        self.assertEqual(problems[0], "zig/src/joined.zig:3: computed lookup std.c.getenv(name++name) is not in "
                                      "tools/zig/env_lookups.py")

    def test_a_direct_alias_of_a_public_wrapper_is_a_read(self):
        wrapper = (("zig/src/helpers/env_helper.zig", "setting", 1, "public"),)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", wrapper), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, _ = env_names.reads(tree(Path(d), {"zig/src/direct.zig": DIRECT}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_THROUGH_A_DIRECT_ALIAS", "TF_THROUGH_A_MEMBER_COPY"})

    def test_the_test_runner_s_get_alloc_reads_its_second_argument_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", ()), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, problems = env_names.reads(tree(Path(d), {"zig/src/checks.zig": TEST_ALLOC}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_TEST_ALLOC"})
        self.assertEqual(problems, ["zig/src/checks.zig:5: computed lookup t.environ.getAlloc(a,key) is not in "
                                    "tools/zig/env_lookups.py"])

    def test_a_wrapper_alias_re_exported_through_a_struct_and_a_type_parameter_is_a_read(self):
        wrapper = (("zig/src/helpers/env_helper.zig", "getenv", 0, "public"),)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", wrapper), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, problems = env_names.reads(tree(Path(d), {"zig/src/chain.zig": CHAIN}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_THROUGH_THE_CHAIN", "lowercase_through_the_chain"})
        self.assertEqual(problems, ["zig/src/chain.zig:11: computed lookup Host.env(key) is not in "
                                    "tools/zig/env_lookups.py"])

    def test_a_listed_array_is_read_typed_and_fails_closed_when_missing_or_mixed(self):
        with tempfile.TemporaryDirectory() as d:
            srcs = tree(Path(d), {"zig/src/arrays.zig": ARRAYS})
            for array, names, failed in (("typed", {"TF_TYPED_A", "TF_TYPED_B"}, False), ("empty", set(), False),
                                         ("mixed", set(), True), ("missing", set(), True)):
                named = {("zig/src/arrays.zig", "std.c.getenv(n)"): f"list:{array}"}
                with mock.patch.object(env_lookups, "WRAPPERS", ()), mock.patch.object(env_lookups, "NAMED", named):
                    found, problems = env_names.reads(srcs)
                self.assertEqual({n for r in found for n in r.names}, names, array)
                self.assertEqual(any("not an array of strings" in p for p in problems), failed, array)

    def test_a_closing_brace_with_a_comment_ends_the_test(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", ()), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, _ = env_names.reads(tree(Path(d), {"zig/src/closed.zig": CLOSED}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_AFTER_THE_TEST"})

    def test_a_module_member_alias_reaches_the_member_s_wrappers(self):
        wrapper = (("zig/src/platform/environment.zig", "read", 1, "public"),)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", wrapper), \
                mock.patch.object(env_lookups, "NAMED", {}):
            found, _ = env_names.reads(tree(Path(d), {"zig/src/aliased.zig": ALIASED}))
        self.assertEqual({n for r in found for n in r.names}, {"TF_THROUGH_AN_ALIAS"})

    def test_a_trailing_comment_s_example_is_not_a_spelling(self):
        with tempfile.TemporaryDirectory() as d:
            shaped = env_names.spelled(tree(Path(d), {"zig/src/commented.zig": COMMENTED}))
        self.assertEqual(set(shaped), {"TF_SPELLED"})

    def test_the_verify_sink_startup_helper_s_generic_read_is_found_outside_tests(self):
        rel = "zig/src/platform/environment_verify_sink.zig"
        with tempfile.TemporaryDirectory() as d:
            found, problems = env_names.reads(tree(Path(d), {rel: (env_names.ROOT / rel).read_text(encoding="utf-8")}))
        startup = [r for r in found if r.file == rel and r.function == "unwired"]
        self.assertEqual([r.names for r in startup], [("TF_VERIFY_SINK_AUDIT",)])
        self.assertEqual([p for p in problems if rel in p], [])
        reached = {rel: {"release", "tool", "test"}}
        self.assertEqual(env_names.scopes(startup, reached, [])["TF_VERIFY_SINK_AUDIT"], {"release", "tool", "test"})


@mock.patch.object(env_names, "GATES", {("zig/src/server/main.zig", "hook"): "slide_test_hooks"})
class Scopes(unittest.TestCase):
    def test_build_graph_paths_use_the_same_keys_on_windows_and_posix(self):
        windows_graph = "\n".join((
            "M\t0\t" r"zig\src\server\main.zig", "M\t1\t" r"zig/src\lib/./root.zig", "I\t0\tlib\t1",
            "C\texe\ttensorfold-native\t0\tdist", "C\ttest\ttest\t1\t-",
        ))
        files = {
            "zig/src/server/main.zig": 'const lib = @import("lib");\nconst helper = @import("./helper.zig");\n',
            "zig/src/server/helper.zig": "",
            "zig/src/lib/root.zig": 'const sys = @import("../platform/sys.zig");\n',
            "zig/src/platform/sys.zig": "",
        }
        expected = {
            "zig/src/server/main.zig": {"release"},
            "zig/src/server/helper.zig": {"release"},
            "zig/src/lib/root.zig": {"release", "test"},
            "zig/src/platform/sys.zig": {"release", "test"},
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            preloaded = {s.rel: s for s in tree(root, files)}
            for graph in (windows_graph, windows_graph.replace("\\", "/")):
                with self.subTest(graph=graph):
                    self.assertEqual(env_scope.reach(root, graph, preloaded), expected)

    def test_build_graph_ignores_roots_and_imports_outside_the_repo(self):
        source = "zig/src/main.zig"
        outside = ("../../../outside.zig", "/outside.zig", r"C:\outside.zig", "C:outside.zig",
                   r"\\server\share\outside.zig")
        graph = [f"M\t0\t{source}", "C\texe\ttensorfold-native\t0\tdist"]
        for module, path in enumerate((*outside, "./C:/outside.zig"), 1):
            graph += [f"M\t{module}\t{path}", f"C\ttest\ttest\t{module}\t-"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_scope.Imports, "of") as imports:
            imports.side_effect = lambda rel, _: (*outside, "../../C:outside.zig") if rel == source else []
            self.assertEqual(env_scope.reach(Path(d), "\n".join(graph)), {source: {"release"}})

    def test_build_roots_test_blocks_and_gates_set_scopes(self):
        files = {"zig/src/server.zig": 'const lib = @import("lib");\ntest {\n    _ = @import("helper.zig");\n}\n',
                 "zig/src/tool.zig": 'const lib = @import("lib");\nconst t = @import("tool_only.zig");\n',
                 "zig/src/only_tests.zig": 'const h = @import("helper.zig");\n', "zig/src/helper.zig": "",
                 "zig/src/tool_only.zig": "", "zig/src/lib/root.zig": 'const x = @import("x.zig");\n',
                 "zig/src/lib/x.zig": "", "zig/src/server/main.zig": GATED}
        with tempfile.TemporaryDirectory() as d:
            srcs = tree(Path(d), files)
            reached = env_scope.reach(Path(d), GRAPH)
            self.assertEqual(reached["zig/src/lib/x.zig"], {"release", "tool"})
            self.assertEqual(reached["zig/src/tool_only.zig"], {"tool"})
            self.assertEqual(reached["zig/src/helper.zig"], {"test"})
            with mock.patch.object(env_lookups, "WRAPPERS", ()), mock.patch.object(env_lookups, "NAMED", {}):
                found, _ = env_names.reads(srcs)
            self.assertEqual(env_names.scopes(found, reached, srcs), {"TF_HOOK": {"test"}})
            self.assertEqual(env_names.gate_problems(srcs), [])
            loose = GATED.replace("_ = if (comptime", "_ = hook();\n    _ = if (comptime")
            srcs = tree(Path(d), {"zig/src/server/main.zig": loose})
            self.assertIn("called outside slide_test_hooks", env_names.gate_problems(srcs)[0])

    def test_opt_in_hip_and_vulkan_graphs_add_tool_reads_without_claiming_release(self):
        def configure(argv, cwd, check, stdout):
            rows = ["M\t0\tzig/src/server.zig", "C\texe\ttensorfold-native\t0\tdist"]
            for backend in ("hip", "vulkan"):
                if f"-D{backend}=true" in argv:
                    rows += [f"M\t1\tzig/src/{backend}/server.zig", f"I\t0\t{backend}\t1", "C\texe\ttensorfold-native\t1\t-"]
            out = next(a for a in argv if a.startswith("-Denv-graph=")).split("=", 1)[1]
            Path(out).write_text("\n".join(rows) + "\n")
        files = {"zig/src/server.zig": 'const hip = @import("hip"); const vk = @import("vulkan");\n'}
        for backend in ("hip", "vulkan"):
            files[f"zig/src/{backend}/server.zig"] = 'const r = @import("runtime.zig");\n'
            files[f"zig/src/{backend}/runtime.zig"] = ""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_scope.subprocess, "run", configure):
            tree(Path(d), files)
            reached = env_scope.reach(Path(d), env_scope.graph_text(Path(d)))
        for backend in ("hip", "vulkan"):
            self.assertEqual(reached[f"zig/src/{backend}/runtime.zig"], {"tool"})
        self.assertEqual(reached["zig/src/server.zig"], {"release"})

    def test_preloaded_reach_and_overlapped_collect_match_direct_scan(self):
        files = {"zig/src/server.zig": 'const lib = @import("lib");\n' + READS,
                 "zig/src/lib/root.zig": 'const x = @import("x.zig");\n',
                 "zig/src/lib/x.zig": 'const std = @import("std");\npub fn r() void { _ = std.c.getenv("TF_X"); }\n'}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            srcs = tree(root, files)
            direct = env_scope.reach(root, GRAPH)
            preloaded = env_scope.reach(root, GRAPH, {s.rel: s for s in srcs})
            self.assertEqual(preloaded, direct)
            with mock.patch.object(env_lookups, "WRAPPERS", ()), mock.patch.object(env_lookups, "NAMED", {}), \
                    mock.patch.object(env_scope, "graph_text", return_value=GRAPH):
                self.assertEqual(env_names.collect(root), env_names.collect(root, GRAPH))


@mock.patch.object(env_lookups, "NOT_READ", {})
class Rows(unittest.TestCase):
    def test_rows_need_known_tags_and_matching_scopes(self):
        names = {"HOME": {"release", "test"}, "TF_DEV": {"tool"}}
        ok = {"HOME": ("release, test", "writes-content, loads"), "TF_DEV": ("tool", "logs")}
        self.assertEqual(env_names.problems(names, ok, {}), [])
        bad = {"HOME": ("tool, test", "untagged"), "TF_DEV": ("tool", "logs"), "TF_GONE": ("tool", "other")}
        found = env_names.problems(names, bad, {})
        self.assertTrue(any("TF_GONE is listed but nothing reads it" in f for f in found))
        self.assertTrue(any("HOME scope 'tool, test'" in f for f in found))
        self.assertTrue(any("HOME has tag 'untagged'" in f for f in found))

    def test_written_keeps_tags_and_brings_new_reads_in_untagged(self):
        doc = "# Names\n\nIntro.\n\n## Variables\n\n| Name | Scope | Tags |\n| --- | --- | --- |\n" \
              "| `https_proxy` | release | other |\n| `TF_GONE` | tool | logs |\n"
        out = env_names.written(doc, {"https_proxy": {"release"}, "TF_NEW": {"tool", "test"}})
        self.assertTrue(out.startswith("# Names\n\nIntro.\n\n## Variables\n"))
        self.assertEqual(env_names.listed(out), {"TF_NEW": ("tool, test", "untagged"), "https_proxy": ("release", "other")})
        self.assertEqual(env_names.written(out, {"https_proxy": {"release"}, "TF_NEW": {"tool", "test"}}), out)
        other_host = out.replace("| `https_proxy` | release |", "| `https_proxy` | release, tool |")
        rewritten = env_names.written(other_host, {"https_proxy": {"release"}, "TF_NEW": {"tool", "test"}})
        self.assertEqual(env_names.listed(rewritten)["https_proxy"], ("release, tool", "other"))

    def test_write_leaves_the_doc_when_the_scan_has_errors(self):
        doc = "# Names\n\n## Variables\n\n| Name | Scope | Tags |\n| --- | --- | --- |\n" \
              "| `TF_LISTED_A` | release | other |\n| `TF_THROUGH_WRAPPER` | release | other |\n"
        with tempfile.TemporaryDirectory() as d, mock.patch.object(env_lookups, "WRAPPERS", ()), \
                mock.patch.object(env_lookups, "NAMED", {}), contextlib.redirect_stdout(io.StringIO()):
            tree(Path(d), {"zig/src/server.zig": COMPUTED, env_names.DOC: doc})
            self.assertEqual(env_names.main(["--write"], Path(d), GRAPH), 1)
            self.assertEqual((Path(d) / env_names.DOC).read_text(encoding="utf-8"), doc)
            tree(Path(d), {"zig/src/server.zig": READS})
            env_names.main(["--write"], Path(d), GRAPH)
            self.assertNotIn("TF_LISTED_A", (Path(d) / env_names.DOC).read_text(encoding="utf-8"))

    def test_supplement_rows_are_validated_and_keep_their_document_on_write(self):
        header = "# Names\n\n## Variables\n\n| Name | Scope | Tags |\n| --- | --- | --- |\n"
        row = "| `TF_EXTRA` | release | other |\n"
        part = "docs/environment-names/extra.md"
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            tree(root, {env_names.DOC: header, part: header + row})
            with mock.patch.object(env_names, "collect", return_value=({"TF_EXTRA": {"release"}}, {}, [])):
                self.assertEqual(env_names.main([], root, GRAPH), 0)
                self.assertEqual(env_names.main(["--write"], root, GRAPH), 0)
                self.assertEqual((root / part).read_text(), header + row)
                self.assertEqual((root / env_names.DOC).read_text(), header)
                tree(root, {env_names.DOC: header + row})
                self.assertEqual(env_names.main(["--write"], root, GRAPH), 1)
                self.assertEqual((root / env_names.DOC).read_text(), header + row)
                tree(root, {env_names.DOC: header, part: header + row.replace("other", "untagged")})
                self.assertEqual(env_names.main([], root, GRAPH), 1)
                tree(root, {part: header + row.replace("TF_EXTRA", "TF_GONE")})
                self.assertEqual(env_names.main([], root, GRAPH), 1)


if __name__ == "__main__":
    unittest.main()
