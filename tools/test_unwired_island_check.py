"""Unit and real-repo tests for the anti-island CI ratchet gate."""
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pr_check as pc
import unwired_island_check as uic


def minimal_repo():
    """Small synthetic repo with barrels, build.zig, and one production server entrypoint."""
    return {
        "build.zig": 'const std = @import("std");\n',
        "zig/src/core/root.zig": 'pub const live_mod = @import("live_mod/root.zig");\n',
        "zig/src/tensorfold.zig": (
            'const core = @import("core/root.zig");\n'
            'pub const live_mod = core.live_mod;\n'
        ),
        "zig/src/core/live_mod/root.zig": "pub fn run() u32 { return 1; }\n",
        "zig/src/server/routes.zig": (
            'const core = @import("core");\n'
            "pub fn handle() u32 { return core.live_mod.run(); }\n"
        ),
    }


class UnwiredIslandGateTests(unittest.TestCase):
    def test_clean_real_repo_matches_baseline_and_stays_fast(self):
        files = uic.load_repo_zig(uic.ROOT)
        t0 = time.perf_counter()
        findings, unwired = uic.check_tree(files)
        elapsed = time.perf_counter() - t0
        self.assertEqual(findings, [])
        self.assertTrue(unwired.issubset(uic.BASELINE_UNWIRED_ISLANDS))
        self.assertLess(elapsed, 15.0)
        cmp_findings, counts = uic.compare(files, files)
        self.assertEqual(cmp_findings, [])
        self.assertEqual(counts["new_island"], 0)
        self.assertEqual(counts["removed_island"], 0)
        self.assertEqual(counts["island_head"], len(unwired))

    def test_new_unwired_core_dir_referenced_only_by_tests_barrels_and_build_fails(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/foo_island/root.zig"] = "pub fn answer() u32 { return 42; }\n"
        head["zig/src/core/foo_island/foo_island_test.zig"] = (
            'const foo = @import("root.zig");\n'
            'test "foo" { _ = foo.answer(); }\n'
        )
        head["zig/src/core/root.zig"] += 'pub const foo_island = @import("foo_island/root.zig");\n'
        head["zig/src/tensorfold.zig"] += "pub const foo_island = core.foo_island;\n"
        head["zig/build/foo_island_host.zig"] = (
            'pub fn step(b: anytype) void {\n'
            '    const m = b.createModule(.{ .root_source_file = b.path("zig/src/core/foo_island/root.zig") });\n'
            '    m.addImport("foo_island", m);\n'
            "}\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 1)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0][0], "ERROR")
        self.assertIn("zig/src/core/foo_island", findings[0][1])

    def test_unwired_standalone_file_and_formats_dir_both_fail(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/orphan_helper.zig"] = "pub fn orphan() void {}\n"
        head["zig/src/formats/new_pack/root.zig"] = "pub fn decode() void {}\n"
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 2)
        msgs = [m for _, m in findings]
        self.assertTrue(any("zig/src/core/orphan_helper.zig" in m for m in msgs))
        self.assertTrue(any("zig/src/formats/new_pack" in m for m in msgs))

    def test_wiring_into_server_cli_or_families_passes(self):
        base = minimal_repo()
        # Case 1: wired into zig/src/server/ via core barrel member access.
        head_srv = dict(base)
        head_srv["zig/src/core/foo_island/root.zig"] = "pub fn run() u32 { return 7; }\n"
        head_srv["zig/src/core/root.zig"] += 'pub const foo_island = @import("foo_island/root.zig");\n'
        head_srv["zig/src/server/routes.zig"] += "pub fn route2() u32 { return core.foo_island.run(); }\n"
        findings, counts = uic.compare(base, head_srv, baseline=None)
        self.assertEqual(findings, [])
        self.assertEqual(counts["new_island"], 0)

        # Case 2: wired into zig/src/cli/ via direct relative import.
        head_cli = dict(base)
        head_cli["zig/src/core/foo_island/root.zig"] = "pub fn run() u32 { return 7; }\n"
        head_cli["zig/src/cli/cmd.zig"] = (
            'const foo = @import("../core/foo_island/root.zig");\n'
            "pub fn main() u32 { return foo.run(); }\n"
        )
        findings, counts = uic.compare(base, head_cli, baseline=None)
        self.assertEqual(findings, [])
        self.assertEqual(counts["new_island"], 0)

        # Case 3: wired into zig/src/families/ via build-wired named module.
        head_fam = dict(base)
        head_fam["zig/src/core/foo_island/root.zig"] = "pub fn run() u32 { return 7; }\n"
        head_fam["zig/build/foo_wire.zig"] = (
            'pub fn wire(b: anytype, m: anytype) void {\n'
            '    const fm = b.createModule(.{ .root_source_file = b.path("zig/src/core/foo_island/root.zig") });\n'
            '    m.addImport("foo_island", fm);\n'
            "}\n"
        )
        head_fam["zig/src/families/demo/run.zig"] = (
            'const foo = @import("foo_island");\n'
            "pub fn step() u32 { return foo.run(); }\n"
        )
        findings, counts = uic.compare(base, head_fam, baseline=None)
        self.assertEqual(findings, [])
        self.assertEqual(counts["new_island"], 0)

    def test_experimental_module_is_exempt_and_passes(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/experimental/proto_lab/root.zig"] = "pub fn demo() void {}\n"
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(findings, [])
        self.assertEqual(counts["new_island"], 0)

    def test_mutual_unwired_cluster_and_test_block_in_prod_file_still_fail(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/island_a/root.zig"] = (
            'const b = @import("../island_b/root.zig");\n'
            "pub fn a() u32 { return b.b(); }\n"
        )
        head["zig/src/core/island_b/root.zig"] = (
            'const a = @import("../island_a/root.zig");\n'
            "pub fn b() u32 { return a.a(); }\n"
        )
        head["zig/src/core/root.zig"] += 'pub const island_a = @import("island_a/root.zig");\n'
        head["zig/src/server/routes.zig"] += (
            'test "sneaky test block" {\n'
            "    _ = core.island_a.a();\n"
            "}\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 2)
        msgs = [m for _, m in findings]
        self.assertTrue(any("zig/src/core/island_a" in m for m in msgs))
        self.assertTrue(any("zig/src/core/island_b" in m for m in msgs))

    def test_wiring_existing_baseline_island_moves_ratchet_down_and_blocks_reintroduction(self):
        base = minimal_repo()
        base["zig/src/core/old_island/root.zig"] = "pub fn legacy() u32 { return 9; }\n"
        base["zig/src/core/root.zig"] += 'pub const old_island = @import("old_island/root.zig");\n'
        baseline = frozenset({"core/old_island"})

        # Unchanged base with old_island in baseline passes.
        findings, counts = uic.compare(base, base, baseline=baseline)
        self.assertEqual(findings, [])
        self.assertEqual(counts["island_head"], 1)

        # Wiring old_island into server shrinks island_head to 0 and passes.
        wired = dict(base)
        wired["zig/src/server/routes.zig"] += "pub fn useLegacy() u32 { return core.old_island.legacy(); }\n"
        findings, counts = uic.compare(base, wired, baseline=baseline)
        self.assertEqual(findings, [])
        self.assertEqual(counts["island_head"], 0)
        self.assertEqual(counts["removed_island"], 1)

        # Once wired on base, unwiring old_island fails even if still in baseline.
        findings, counts = uic.compare(wired, base, baseline=baseline)
        self.assertEqual(counts["new_island"], 1)
        self.assertEqual(findings[0][0], "ERROR")
        self.assertIn("zig/src/core/old_island", findings[0][1])

    def test_pr_check_blocks_new_unwired_island_end_to_end(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, env, clear=True):
            root = Path(folder)
            pc.git(root, "init", "-q")
            pc.git(root, "config", "user.name", "Test")
            pc.git(root, "config", "user.email", "test@example.com")
            for rel, text in minimal_repo().items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
            pc.git(root, "add", ".")
            pc.git(root, "commit", "-q", "-m", "base")
            base_rev = pc.git(root, "rev-parse", "HEAD").decode().strip()

            # Add an unwired core module in the working tree.
            island = root / "zig/src/core/unwired_demo/root.zig"
            island.parent.mkdir(parents=True, exist_ok=True)
            island.write_text("pub fn unused() u32 { return 1; }\n", encoding="utf-8")
            with patch.object(pc.runpy, "run_path", return_value={}), \
                 patch.object(pc, "lean_counts", return_value=pc.Counter()), \
                 patch.object(pc, "import_cycles", return_value=([], dict(
                     cycle_base=0, cycle_head=0, new_cycle=0, closing_cycle=0, removed_cycle=0,
                     unresolved=0, family_base=0, family_head=0, new_family=0, removed_family=0,
                     allowed_family=0,
                 ))):
                findings, counts = pc.check(root, requested=base_rev)
            self.assertEqual(counts["new_island"], 1)
            self.assertTrue(
                any(lvl == "ERROR" and "zig/src/core/unwired_demo" in msg for lvl, msg in findings)
            )


    def test_wire_one_shared_table_and_custom_build_receiver_wire_modules(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/table_mod.zig"] = "pub fn ok() u32 { return 1; }\n"
        head["zig/src/core/custom_recv.zig"] = "pub fn ok() u32 { return 2; }\n"
        head["zig/build/shared_tbl.zig"] = (
            "const Shared = struct { name: []const u8, path: []const u8 };\n"
            "const shared = [_]Shared{\n"
            '    .{ .name = "table_mod", .path = "core/table_mod.zig" },\n'
            "};\n"
            "pub fn wire(build_: anytype) void {\n"
            "    for (shared) |s| wireOne(build_, null, s);\n"
            '    const m = build_.createModule(.{ .root_source_file = build_.path("zig/src/core/custom_recv.zig") });\n'
            '    build_.addImport("custom_recv", m);\n'
            "}\n"
        )
        head["zig/src/families/demo/use.zig"] = (
            'const a = @import("table_mod");\n'
            'const b = @import("custom_recv");\n'
            "pub fn f() u32 { return a.ok() + b.ok(); }\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(findings, [])
        self.assertEqual(counts["new_island"], 0)

    def test_indented_test_block_inside_struct_cannot_bypass_gate(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/indented_island/root.zig"] = "pub fn x() u32 { return 1; }\n"
        head["zig/src/core/root.zig"] += 'pub const indented_island = @import("indented_island/root.zig");\n'
        head["zig/src/server/routes.zig"] += (
            "const _Box = struct {\n"
            '    test "indented" {\n'
            "        _ = core.indented_island.x();\n"
            "    }\n"
            "};\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 1)
        self.assertIn("zig/src/core/indented_island", findings[0][1])

    def test_multiline_string_braces_in_test_block_neither_bypass_nor_swallow_prod(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/escaped_island/root.zig"] = "pub fn dead() u32 { return 1; }\n"
        head["zig/src/core/after_test/root.zig"] = "pub fn live() u32 { return 2; }\n"
        head["zig/src/core/root.zig"] += (
            'pub const escaped_island = @import("escaped_island/root.zig");\n'
            'pub const after_test = @import("after_test/root.zig");\n'
        )
        head["zig/src/server/routes.zig"] += (
            'test "multiline closing brace cannot end test block early" {\n'
            "    const s =\n"
            "        \\\\}\n"
            "    ;\n"
            "    _ = s;\n"
            "    _ = core.escaped_island.dead();\n"
            "}\n"
            'test "multiline opening brace cannot swallow following prod fn" {\n'
            "    const s =\n"
            "        \\\\{\n"
            "    ;\n"
            "    _ = s;\n"
            "}\n"
            "pub fn prodAfterTest() u32 { return core.after_test.live(); }\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 1)
        self.assertIn("zig/src/core/escaped_island", findings[0][1])
        self.assertFalse(any("after_test" in msg for _, msg in findings))

    def test_relative_root_barrel_inside_core_subdir_test_block_cannot_bypass(self):
        base = minimal_repo()
        head = dict(base)
        head["zig/src/core/hidden_island/root.zig"] = "pub fn hidden() u32 { return 3; }\n"
        head["zig/src/core/root.zig"] += 'pub const hidden_island = @import("hidden_island/root.zig");\n'
        head["zig/src/core/live_mod/root.zig"] += (
            'test "relative barrel in test block" {\n'
            '    const c = @import("../root.zig");\n'
            "    _ = c.hidden_island.hidden();\n"
            "}\n"
        )
        findings, counts = uic.compare(base, head, baseline=None)
        self.assertEqual(counts["new_island"], 1)
        self.assertIn("zig/src/core/hidden_island", findings[0][1])

if __name__ == "__main__":
    unittest.main()
