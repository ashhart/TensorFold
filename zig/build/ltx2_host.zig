//! LTX-2.5 pure-Zig host unit tests (config, checkpoint, RoPE, sampler) without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/root.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    const ltx2 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ltx2/ltx2.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const step = b.step("test-ltx2-host", "LTX-2.5 host core: config, checkpoint discovery, RoPE and sampler");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ltx2 })).step);
    all.dependOn(step);
}
