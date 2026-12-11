//! Parakeet-TDT's host reference: config, the shared mel frontend, encoder, LSTM, TDT decode.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const host = b.graph.host;
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = host, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    core.addImport("tokenizer", tokenizer);
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/parakeet_tdt/parakeet_tdt.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const checks = b.step("test-parakeet-tdt-host", "Parakeet-TDT host f32 reference: config, encoder, LSTM, TDT decode and safetensors");
    checks.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    all.dependOn(checks);
}
