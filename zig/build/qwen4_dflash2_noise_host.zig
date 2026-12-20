//! The sampled draft coupling regression runs with both checked optimization modes.
const std = @import("std");

pub fn wire(b: *std.Build, core: *std.Build.Module, parent: *std.Build.Step) void {
    const step = b.step("test-qwen4-dflash2-noise-host", "Qwen4 sampled draft chains match unit keyed target noise");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = @import("qwen4.zig").module(b, b.graph.host, mode, core, core.import_table.get("engine_api").?);
        root.root_source_file = b.path("zig/qwen4_dflash2_noise_host.zig");
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen4 DFlash2 noise:"} }));
        run.has_side_effects = true;
        step.dependOn(&run.step);
    }
    parent.dependOn(step);
}
