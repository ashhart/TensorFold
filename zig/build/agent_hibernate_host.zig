//! Host tests for `.tfsnap` exact agent hibernation, O(1) COW fork, Ed25519 receipts, and GGUF parity.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/agent_hibernate_host_entry.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const tests = b.addTest(.{ .root_module = mod });
    b.step("test-agent-hibernate-host", "Exact agent hibernation (.tfsnap), COW fork, Ed25519 receipts and GGUF parity")
        .dependOn(&b.addRunArtifact(tests).step);
}
