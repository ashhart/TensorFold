//! Host tests for core's opt-in WSP readout_only taps; they need no device and no other engine module.
const std = @import("std");

/// `test-wsp-readout-core-host` in Debug and ReleaseSafe, also run by `zig build test`.
pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-wsp-readout-core-host", "Core readout_only taps: f64 parity, untouched rows, null no-op, sink, Metal contracts");
    const contract_step = b.step("test-wsp-metal-contract-host", "Metal readout_only WSP admission, zero-overhead tap binding, and planted shader controls");
    const metal_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |optimize| {
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/wsp_readout_test.zig"), .target = b.graph.host, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
        const metal = b.createModule(.{ .root_source_file = b.path("zig/src/core/wsp_metal_test.zig"), .target = b.graph.host, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metal })).step);
        const contract = b.createModule(.{
            .root_source_file = b.path("zig/src/core/wsp_metal_contract_test.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "lanes", .module = lanes },
                .{ .name = "metal_sources", .module = metal_sources },
            },
        });
        const contract_run = b.addRunArtifact(b.addTest(.{ .root_module = contract }));
        step.dependOn(&contract_run.step);
        contract_step.dependOn(&contract_run.step);
    }
    test_step.dependOn(step);
}
