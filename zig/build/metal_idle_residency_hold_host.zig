//! Host tests for the opt-in Metal idle residency hold (TF_METAL_IDLE_RESIDENCY_HOLD): no GPU, injected residency.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = host, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/metal_idle_residency_hold_host_test.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    root.addImport("sys", sys);
    if (host.result.os.tag == .macos) root.linkSystemLibrary("objc", .{});
    // only this feature's tests: the Metal runtime it type-checks against keeps its own device tests elsewhere
    const filters: []const []const u8 = &.{ "idle residency hold", "metal idle hold" };
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = filters }));
    run.has_side_effects = true;
    b.step("test-metal-idle-residency-hold-host", "Metal idle residency hold: reuse, expiry, pressure, leases, shutdown, faults, refusals").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
