//! Flash Next CUDA logprob rows: the capability, the first row and the launch wiring, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, all: *std.Build.Step) void {
    const step = b.step("test-flashnext-logprobs-host", "Flash Next CUDA logprob rows: the capability, the first row and the launch wiring, without a GPU");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"logprob"} })).step);
    all.dependOn(step);
}
