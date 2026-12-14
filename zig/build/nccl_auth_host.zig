//! The NCCL open guard (zig/nccl_auth_host.zig): communicators made only behind the rank key proof, from source.
const std = @import("std");

/// `test-nccl-auth-host`, returned for test-server-security to run on every CI host.
pub fn step(b: *std.Build) *std.Build.Step {
    const root = b.createModule(.{ .root_source_file = b.path("zig/nccl_auth_host.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.setCwd(b.path(".")); // the walk reads zig/src and zig/tests from the repository root
    run.has_side_effects = true; // it walks the tree, and a reused pass can't see a call added since
    const s = b.step("test-nccl-auth-host", "Every NCCL communicator and id is made behind the rank key proof, or listed with why");
    s.dependOn(&run.step);
    const safe = b.createModule(.{ .root_source_file = b.path("zig/nccl_auth_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const safe_run = b.addRunArtifact(b.addTest(.{ .root_module = safe }));
    safe_run.setCwd(b.path("."));
    safe_run.has_side_effects = true;
    b.step("test-nccl-auth-safe-host", "The unchanged source guard and planted control with optimized scanning").dependOn(&safe_run.step);
    return s;
}
