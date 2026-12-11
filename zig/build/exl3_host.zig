//! The EXL3 host tests of the Flash Next module.
const std = @import("std");

pub fn steps(b: *std.Build, flashnext: *std.Build.Module) void {
    const family = b.addTest(.{ .root_module = flashnext, .test_runner = .{ .path = @import("shared_filtered_tests.zig").runnerSource(b, false), .mode = .server } });
    const family_run = b.addRunArtifact(family);
    family_run.addPassthruArgs();
    b.step("compile-flashnext-cuda-host", "Compile all Flash Next family host contracts").dependOn(&family.step);
    b.step("test-flashnext-cuda-host", "Flash Next CUDA family host contracts for both comptime Shapes").dependOn(&family_run.step);
    b.step("test-flashnext-exl3-host", "Flash Next EXL3 admission, store, sizing and loader host tests").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{"exl3: "} })).step);
    const commands = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/flashnext_exl3_tp_commands.zig"), .target = b.graph.host, .optimize = .debug });
    b.step("test-flashnext-exl3-commands-host", "The runner's EXL3 expert-parallel diagnostics stay advertised and dispatched, and tpe's tp=2 gate is bit-exact").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = commands })).step);
}
