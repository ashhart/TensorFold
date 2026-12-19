//! Build wiring for NemoChonk (Mistral 5 Nano) on HIP: host tests of the EXL3 config, admission and placement.
const std = @import("std");

pub fn host(b: *std.Build, core: *std.Build.Module, test_step: *std.Build.Step) void {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/hip_root.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-nemochonk-hip-host", "NemoChonk HIP EXL3 config, admission and placement without devices").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
