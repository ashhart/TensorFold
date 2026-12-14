//! `test-cuda-host-kv-paging`: online VRAM-to-host KV paging over a deferred-execution fake driver, no GPU.
const std = @import("std");

/// The step over the host build's `cuda` runtime, attached to `test-cuda-host` (`all`).
pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, all: *std.Build.Step) void {
    const paging = b.createModule(.{ .root_source_file = b.path("zig/src/kv_paging/root.zig"), .target = host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = cuda }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = paging }));
    const step = b.step("test-cuda-host-kv-paging", "Online VRAM-to-host KV paging: spills, the layer-ahead ring and its fences on a fake driver");
    step.dependOn(&run.step);
    all.dependOn(&run.step);
}
