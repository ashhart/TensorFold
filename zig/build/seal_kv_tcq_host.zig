//! SealKV Phase 2's trellis residual host reference as `test-seal-kv-tcq-host`, also under the test aggregate.
const std = @import("std");

/// Declared before bf16_round's wire, which gives this module its `bf16_round` import.
pub fn wire(b: *std.Build, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/seal_kv_tcq.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const step = b.step("test-seal-kv-tcq-host", "SealKV tail-biting trellis residual codes: exact search, records, error, refusals");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    all.dependOn(step);
}
