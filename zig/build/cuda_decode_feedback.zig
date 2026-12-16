//! Host test step for the opt-in CUDA device-resident token feedback and 2-slot decode input ring.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step, cuda: *std.Build.Module) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/decode_feedback/root.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true;
    const step = b.step("test-cuda-decode-feedback-host", "CUDA device-resident token feedback, 2-slot ring, overrun rollback and mutation checks");
    step.dependOn(&run.step);
    parent.dependOn(step);
}
