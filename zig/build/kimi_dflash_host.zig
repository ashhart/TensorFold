//! Kimi K3 on the host, without Metal: K3.1 DFlash2 tap planes, layout and verify limits, and KDA's replay order.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/kimi_dflash_taps_host.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    all.dependOn(&run.step);
    b.step("test-kimi-dflash-taps-host", "Kimi K3.1 DFlash2 tap planes, layout, registry row and verify limits without Metal").dependOn(&run.step);
    const order = b.createModule(.{ .root_source_file = b.path("zig/kimi_kda_order_host.zig"), .target = b.graph.host, .optimize = .debug });
    const order_run = b.addRunArtifact(b.addTest(.{ .root_module = order }));
    all.dependOn(&order_run.step);
    b.step("test-kimi-kda-order-host", "Kimi KDA on Metal: kept log rows are read, fenced on device memory, then written again").dependOn(&order_run.step);
}
