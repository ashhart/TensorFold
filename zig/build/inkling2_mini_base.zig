//! Host tests for Inkling 2 Mini Base: config, EOS, and Model.load's pre-device admission parity with Instruct.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const mod = @import("inkling2_host.zig").module(b, host, .debug, "zig/src/inkling2_mini_base_host_test.zig");
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true;
    const what = "Inkling 2 Mini Base admission, layout, weight and visit parity on host; Metal forward runs on a Mac";
    b.step("test-inkling2-mini-base-host", what).dependOn(&run.step);
    test_step.dependOn(&run.step);
}
