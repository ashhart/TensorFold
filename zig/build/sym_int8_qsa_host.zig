//! test-sym-int8-qsa-host: the TFQ sym-int8 QSA block-selection contract and its FP64 oracle (std only, no device).
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-sym-int8-qsa-host", "sym-int8 QSA: INT8 key codes, proved logit envelope, certified dropped mass or exact fallback");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/sym_int8_qsa.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    test_step.dependOn(step);
}
