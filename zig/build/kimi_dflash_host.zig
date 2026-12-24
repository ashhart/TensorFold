//! Kimi K3.1 DFlash2 tap planes, layout and verify limits on the host, without Metal.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/kimi_dflash_taps_host.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    all.dependOn(&run.step);
    b.step("test-kimi-dflash-taps-host", "Kimi K3.1 DFlash2 tap planes, layout, registry row and verify limits without Metal").dependOn(&run.step);
}
