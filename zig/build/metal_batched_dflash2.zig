//! Host tests for the row-invariant Metal batched DFlash2 verify planner and contract.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const sys = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/sys.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
    });
    const bd = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/batched_dflash2/root.zig"),
        .target = host,
        .optimize = .debug,
        .imports = &.{.{ .name = "sys", .module = sys }},
    });
    const refusal = b.createModule(.{
        .root_source_file = b.path("zig/src/native/metal_batched_dflash2_refusal.zig"),
        .target = host,
        .optimize = .debug,
        .imports = &.{.{ .name = "sys", .module = sys }},
    });
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/batched_dflash2/batched_dflash2_test.zig"),
        .target = host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "batched_dflash2", .module = bd },
            .{ .name = "native_refusal", .module = refusal },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = suite }));
    b.step("test-metal-batched-dflash2-host", "Row-invariant Metal batched DFlash2 verify host tests").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
