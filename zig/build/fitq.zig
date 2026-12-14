//! FITQ 1.0 CPU container reader, verifier, and conformance-vector checks, independent of GPU modules.

const std = @import("std");

const fixture_dir = "zig/tests/fixtures/fitq_golden";
const fixtures = [_][]const u8{ "EXPECTED.json", "drafter.fitq", "ends.fitq", "rows.fitq" };

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const golden = b.option([]const u8, "fitq-golden", "Another fitq-golden/1 EXPECTED.json for the FITQ golden test");
    const step = b.step("test-fitq-host", "FITQ 1.0 CPU reader: canonical header, refusals, SPEC vectors, decode, golden fixtures");
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod, .filters = &.{"FITQ"} }));
        run.addFileInput(b.path(fixture_dir ++ "/drafter.fitq"));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    const options = b.addOptions();
    options.addOption([]const u8, "golden", golden orelse fixture_dir ++ "/EXPECTED.json");
    const host_fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const golden_test = b.createModule(.{
        .root_source_file = b.path("zig/tests/fitq_golden_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "fitq", .module = host_fitq }, .{ .name = "fitq_options", .module = options.createModule() } },
    });
    const golden_run = b.addRunArtifact(b.addTest(.{ .root_module = golden_test }));
    golden_run.has_side_effects = golden != null;
    if (golden == null) inline for (fixtures) |f| golden_run.addFileInput(b.path(fixture_dir ++ "/" ++ f));
    golden_run.setCwd(b.path("."));
    step.dependOn(&golden_run.step);
}
