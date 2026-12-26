"""Real Zig build graphs must include new host checks and keep reviewed external requirements outside CI."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "zig/build/host_tests.zig"
EXCLUDED = (
    "test-grammar-budget",
    "test-grammar-tools",
    "check-release-paths",
    "test-startup-states-timing",
    "test-imprint-ops-timing",
    "test-host-draw-timing",
)


@unittest.skipUnless(sys.platform.startswith("linux"), "test-host is a native Linux CI aggregate")
class HostTestGraphTests(unittest.TestCase):
    ASSIGN = '        if (shardForStep(step, name, &reach_a, &reach_b) == 0) shard_a.dependOn(step) else shard_b.dependOn(step);'
    def setUp(self):
        self.zig = os.environ.get("ZIG") or shutil.which("zig")
        if not self.zig:
            self.skipTest("no Zig compiler found (set ZIG, or put zig on PATH)")
        temporary = tempfile.TemporaryDirectory(prefix="tensorfold-host-graph-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copyfile(POLICY, self.root / "host_tests.zig")
        shutil.copyfile(POLICY.with_name("host_test_dedup.zig"), self.root / "host_test_dedup.zig")

    def build(self, extra="", omit=None, args=None):
        excluded = "\n".join(
            f'    b.step("{name}", "external requirement").dependOn(&b.addFail("external gate ran").step);'
            for name in EXCLUDED if name != omit
        )
        source = '''const std = @import("std");
fn forceTests(b: *std.Build, step: *std.Build.Step, seen: *std.AutoHashMapUnmanaged(*std.Build.Step, void)) void {
    if ((seen.getOrPut(b.allocator, step) catch @panic("OOM")).found_existing) return;
    if (step.cast(std.Build.Step.Run)) |run| {
        if (run.producer) |exe| {
            if (exe.kind == .@"test") run.has_side_effects = true;
        }
    }
    for (step.dependencies.items) |dep| forceTests(b, dep, seen);
}
pub fn build(b: *std.Build) void {
    _ = b.option(bool, "fixed-cpu", "Portable graph fixture");
    const target = b.standardTargetOptions(.{});
    defer {
        @import("host_tests.zig").wire(b, target);
        // Count actual executions after rewriting, even when another fixture populated the run cache.
        var seen: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
        for (b.top_level_steps.values()) |top| forceTests(b, &top.step, &seen);
    }
''' + excluded + "\n" + extra + "\n}\n"
        (self.root / "build.zig").write_text(source)
        cache = os.environ.get("ZIG_LOCAL_CACHE_DIR", str(self.root / ".zig-cache"))
        return subprocess.run([self.zig, "build", "-j1", "-Dfixed-cpu", "--cache-dir", cache,
                               *(args or ["test-host", "--summary", "all"])],
                              cwd=self.root, capture_output=True, text=True, timeout=300)

    def assert_failed_with(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(message, result.stdout + result.stderr)

    def patch_policy(self, old, new):
        policy = self.root / "host_tests.zig"
        source = policy.read_text()
        self.assertIn(old, source)
        policy.write_text(source.replace(old, new, 1))

    def test_new_named_host_test_is_included_after_the_collector_is_declared(self):
        result = self.build('    b.step("test-new-host", "new host test").dependOn(&b.addFail("new host test reached").step);')
        self.assert_failed_with(result, "new host test reached")

    def test_existing_unnamed_unit_tests_are_preserved(self):
        result = self.build('    b.step("test", "existing units").dependOn(&b.addFail("existing units reached").step);')
        self.assert_failed_with(result, "existing units reached")

    def test_new_compile_only_check_is_included(self):
        (self.root / "broken.zig").write_text('comptime { @compileError("new compile check reached"); }\n')
        result = self.build('''    const check = b.addObject(.{ .name = "compile-only", .root_module = b.createModule(.{
        .root_source_file = b.path("broken.zig"), .target = target,
    }) });
    b.step("check-new-host", "compile only").dependOn(&check.step);''')
        self.assert_failed_with(result, "new compile check reached")

    def test_fixture_gates_are_the_reviewed_exclusions(self):
        block = POLICY.read_text().split("const exclusions = [_]Exclusion{", 1)[1].split("};", 1)[0]
        self.assertEqual(sorted(EXCLUDED), sorted(re.findall(r'\.name = "([^"]+)"', block)))

    def test_reviewed_external_requirements_are_not_executed(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("external gate ran", result.stdout + result.stderr)

    def test_alias_to_an_excluded_check_is_rejected(self):
        result = self.build('''    b.step("test-alias", "alias").dependOn(&b.top_level_steps.get("test-grammar-budget").?.step);''')
        self.assert_failed_with(result, "test-host reaches excluded test-grammar-budget")
        self.assertNotIn("external gate ran", result.stdout + result.stderr)

    def test_direct_alias_to_an_excluded_action_is_rejected(self):
        result = self.build('''    const external = b.top_level_steps.get("test-grammar-tools").?;
    b.step("test-action-alias", "alias").dependOn(external.step.dependencies.items[0]);''')
        self.assert_failed_with(result, "test-host reaches excluded test-grammar-tools")
        self.assertNotIn("external gate ran", result.stdout + result.stderr)

    def test_empty_named_check_is_rejected(self):
        result = self.build('    _ = b.step("test-empty", "accidentally disconnected");')
        self.assert_failed_with(result, "named check test-empty has no build steps")

    def test_removed_external_step_requires_review_of_its_exclusion(self):
        result = self.build(omit="test-grammar-tools")
        self.assert_failed_with(result, "stale exclusion test-grammar-tools")

    def test_cross_target_does_not_acquire_a_native_host_aggregate(self):
        result = self.build(args=["--help", "-Dtarget=x86_64-windows-gnu"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotRegex(result.stdout, r"(?m)^\s+test-host\s")

    def test_new_named_host_test_is_in_exactly_one_shard(self):
        extra = '    b.step("test-new-host", "new host test").dependOn(&b.addFail("new host test reached").step);'
        a = self.build(extra=extra, args=["test-host-a", "--summary", "all"])
        b = self.build(extra=extra, args=["test-host-b", "--summary", "all"])
        out = a.stdout + a.stderr + b.stdout + b.stderr
        self.assertEqual(len([r for r in (a, b) if "new host test reached" in r.stdout + r.stderr]), 1, out)
        self.assertEqual(sum(r.returncode != 0 for r in (a, b)), 1, out)

    def test_a_check_in_both_shards_is_rejected(self):
        self.patch_policy(self.ASSIGN, "        shard_a.dependOn(step);\n        shard_b.dependOn(step);")
        extra = '    b.step("test-doubled", "doubled").dependOn(&b.addFail("doubled reached").step);'
        result = self.build(extra=extra)
        self.assert_failed_with(result, "check test-doubled is in both shards")
        self.assertNotIn("doubled reached", result.stdout + result.stderr)

    def test_a_check_in_neither_shard_is_rejected(self):
        self.patch_policy(self.ASSIGN, "        // deliberately unassigned")
        extra = '    b.step("test-orphan", "orphan").dependOn(&b.addFail("orphan reached").step);'
        result = self.build(extra=extra)
        self.assert_failed_with(result, "check test-orphan is in neither shard")
        self.assertNotIn("orphan reached", result.stdout + result.stderr)

    def test_child_of_pinned_aggregate_stays_in_same_shard(self):
        extra = (
            '    const child = b.step("test-child-in-b", "child check");\n'
            '    child.dependOn(&b.addFail("child reached").step);\n'
            '    b.step("test-host-ci-linux-host", "pinned a").dependOn(child);\n'
        )
        a = self.build(extra=extra, args=["test-host-a", "--summary", "all"])
        b = self.build(extra=extra, args=["test-host-b", "--summary", "all"])
        self.assertIn("child reached", a.stdout + a.stderr)
        self.assertNotIn("child reached", b.stdout + b.stderr)

    def test_test_host_runs_the_union_of_both_shards(self):
        extra = (
            '    b.step("test-cuda-host", "pinned to shard a").dependOn(&b.addFail("shard a reached").step);\n'
            '    b.step("test-server-cpu", "pinned to shard b").dependOn(&b.addFail("shard b reached").step);'
        )
        result = self.build(extra=extra)
        self.assert_failed_with(result, "shard a reached")
        self.assertIn("shard b reached", result.stdout + result.stderr)

    def test_second_shard_leaves_out_an_action_the_first_runs(self):
        extra = (
            '    const shared = &b.addFail("shared action reached").step;\n'
            '    b.step("test", "pinned to shard a").dependOn(shared);\n'
            '    const server = b.step("test-server-cpu", "pinned to shard b");\n'
            '    server.dependOn(shared);\n'
            '    server.dependOn(&b.addFail("own action reached").step);\n'
        )
        expected = {
            "test-host-a": (True, False),
            "test-host-b": (False, True),
            "test-host": (True, True),
            "test-server-cpu": (True, True),
        }
        for step, reached in expected.items():
            with self.subTest(step=step):
                result = self.build(extra=extra, args=[step, "--summary", "all"])
                out = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0, out)
                self.assertEqual(("shared action reached" in out, "own action reached" in out), reached, out)

    def runtime_fixture(self, actions, failing=False):
        directory = self.root / "zig/build"
        directory.mkdir(parents=True)
        for name in ("shared_filtered_tests.zig", "test_runner_source.zig"):
            shutil.copyfile(POLICY.with_name(name), directory / name)
        other = "return error.PlantedFailure;" if failing else ""
        (self.root / "probe.zig").write_text(
            'test "keep alpha" {}\ntest "keep beta" {}\ntest "other" {' + other + '}\n')
        return '''    const m = b.createModule(.{
        .root_source_file = b.path("probe.zig"), .target = target, .optimize = .debug,
    });
''' + actions + '\n    @import("zig/build/shared_filtered_tests.zig").wire(b);'

    def assert_tests(self, result, count):
        out = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, out)
        self.assertIn(f"{count}/{count} tests passed", out)

    def full_and_filtered(self, adjustment=""):
        return self.runtime_fixture('''    const full = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    const filtered = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep alpha"} }));
''' + adjustment + '''
    b.step("test-full", "full").dependOn(&full.step);
    b.step("test-filtered", "filtered").dependOn(&filtered.step);
''')

    def test_aggregate_omits_covered_filter_but_individual_step_stays_filtered(self):
        extra = self.full_and_filtered()
        self.assert_tests(self.build(extra), 3)
        self.assert_tests(self.build(extra, args=["test-filtered", "--summary", "all"]), 1)

    def test_duplicate_unfiltered_runs_share_one_execution(self):
        extra = self.runtime_fixture('''    const exe = b.addTest(.{ .root_module = m });
    b.step("test-one", "one").dependOn(&b.addRunArtifact(exe).step);
    b.step("test-two", "two").dependOn(&b.addRunArtifact(exe).step);''')
        self.assert_tests(self.build(extra), 3)

    def test_broader_filter_covers_narrower_filter_in_aggregate_only(self):
        extra = self.runtime_fixture('''
    b.step("test-wide", "wide").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep"} })).step);
    b.step("test-narrow", "narrow").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep alpha"} })).step);''')
        self.assert_tests(self.build(extra), 2)
        self.assert_tests(self.build(extra, args=["test-narrow", "--summary", "all"]), 1)

    def test_complete_unfiltered_partition_covers_filtered_run(self):
        extra = self.runtime_fixture('''    const full = b.step("test-full", "partition");
    const exe = b.addTest(.{ .root_module = m });
    for (0..2) |index| {
        const part = b.addRunArtifact(exe);
        part.addArg(b.fmt("--tf-shard={d}/2", .{index}));
        full.dependOn(&part.step);
    }
    b.step("test-filtered", "filtered").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep beta"} })).step);''')
        self.assert_tests(self.build(extra), 3)

    def test_incomplete_partition_keeps_uncovered_filter(self):
        extra = self.runtime_fixture('''    const part = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    part.addArg("--tf-shard=0/2");
    b.step("test-part", "part").dependOn(&part.step);
    b.step("test-filtered", "filtered").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep beta"} })).step);''')
        self.assert_tests(self.build(extra), 3)

    def test_different_environment_keeps_both_runs(self):
        extra = self.full_and_filtered('''    full.setEnvironmentVariable("HOST_GRAPH_CASE", "one");
    filtered.setEnvironmentVariable("HOST_GRAPH_CASE", "two");''')
        self.assert_tests(self.build(extra), 4)

    def test_different_working_directory_keeps_both_runs(self):
        for name in ("one", "two"):
            (self.root / name).mkdir()
        extra = self.full_and_filtered('''    full.setCwd(b.path("one"));
    filtered.setCwd(b.path("two"));''')
        self.assert_tests(self.build(extra), 4)

    def declared_files(self, full, filtered):
        for name in {full, filtered}:
            (self.root / name).write_text("read at run time")
        return self.full_and_filtered(f'''    full.addFileInput(b.path("{full}"));
    filtered.addFileInput(b.path("{filtered}"));''')

    def test_same_declared_files_share_one_execution(self):
        self.assert_tests(self.build(self.declared_files("one.txt", "one.txt")), 3)

    def test_different_declared_files_keep_both_runs(self):
        self.assert_tests(self.build(self.declared_files("one.txt", "two.txt")), 4)

    def test_explicit_side_effects_preserve_deliberate_repeat(self):
        extra = self.full_and_filtered('''    full.has_side_effects = true;
    filtered.has_side_effects = true;''')
        self.assert_tests(self.build(extra), 4)

    def test_filtered_extra_dependency_is_not_lost(self):
        extra = self.full_and_filtered('''    filtered.step.dependOn(&b.addFail("kept extra dependency").step);''')
        self.assert_failed_with(self.build(extra), "kept extra dependency")

    def test_full_run_still_reaches_planted_failure(self):
        extra = self.runtime_fixture('''
    b.step("test-full", "full").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    b.step("test-filtered", "filtered").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep alpha"} })).step);''', failing=True)
        self.assert_failed_with(self.build(extra), "PlantedFailure")
        self.assert_tests(self.build(extra, args=["test-filtered", "--summary", "all"]), 1)

    def test_optimize_modes_are_distinct_coverage(self):
        extra = self.runtime_fixture('''
    const safe = b.createModule(.{ .root_source_file = b.path("probe.zig"), .target = target, .optimize = .safe });
    b.step("test-debug", "debug").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    b.step("test-safe", "safe").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = safe, .filters = &.{"keep alpha"} })).step);''')
        self.assert_tests(self.build(extra), 4)

    def test_unknown_custom_runner_is_preserved(self):
        extra = self.runtime_fixture('''    const exe = b.addTest(.{
        .root_module = m, .test_runner = .{ .path = std.Build.LazyPath.zig_lib.path(b, "compiler/test_runner.zig"), .mode = .server },
    });
    b.step("test-one", "one").dependOn(&b.addRunArtifact(exe).step);
    b.step("test-two", "two").dependOn(&b.addRunArtifact(exe).step);''')
        self.assert_tests(self.build(extra), 6)

    def test_shards_keep_their_own_coverage_while_union_omits_duplicate(self):
        extra = self.runtime_fixture('''
    b.step("test-cuda-host", "pinned a").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    b.step("test-server-cpu", "pinned b").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep alpha"} })).step);''')
        self.assert_tests(self.build(extra, args=["test-host-a", "--summary", "all"]), 3)
        self.assert_tests(self.build(extra, args=["test-host-b", "--summary", "all"]), 1)
        self.assert_tests(self.build(extra), 3)

    def test_filter_runner_probes_remain_distinct_invocations(self):
        extra = self.runtime_fixture('''    const step = b.step("test-shared-filtered-tests-host", "runner probes");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"keep alpha"} })).step);''')
        self.assert_tests(self.build(extra), 4)


if __name__ == "__main__":
    unittest.main()
