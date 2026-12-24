//! `test-arch-desc-host`: every released architecture has a kernel, or a stated reason, for each step it asks for.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-arch-desc-host", "ArchDesc: the descriptors and the kernel table agree on every backend");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/arch_desc/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    const names = b.addSystemCommand(&.{ "python3", "-m", "unittest", "discover", "-s", "tools/zig", "-p", "arch_desc_report_test.py" });
    names.setCwd(b.path("."));
    step.dependOn(&names.step);
}
