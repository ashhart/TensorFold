//! TF_QWEN4_PLE_POPULATE host checks: refusals, room and prefault through afterOpen, and the CUDA engine's wiring.
const std = @import("std");

pub fn steps(b: *std.Build, native: *std.Build.Module) void {
    const step = b.step("test-qwen4-ple-populate-host", "TF_QWEN4_PLE_POPULATE: refusals by name before open, afterOpen room and prefault, CUDA wiring");
    for ([_]*std.Build.Module{ native, native.import_table.get("qwen4").? }) |m| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 PLE populate"} }));
        run.has_side_effects = true;
        step.dependOn(&run.step);
    }
}
