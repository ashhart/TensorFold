//! Cosmos3 operator groundwork, without guessed checkpoint aliases or device qualification.
const std = @import("std");
pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/cosmos3/host_test.zig"), .target = target });
    root.addImport("safetensors", b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = target, .link_libc = true }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-cosmos3-host", "Cosmos3 typed geometry, bound projector tensors and FP64 spatial merge reference").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
