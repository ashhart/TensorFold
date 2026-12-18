//! HotBP's host steps: the std-only plan, charge and share checks, and expert bytes against the pack's EXL3 parts.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-dsv41-hotbp-host", "HotBP opt-in dual-plane experts: off reads hi, exact rows stay hi, rank charge and admission");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        for ([_][]const u8{ "hotbp_test.zig", "hotbp_share_test.zig" }) |root| {
            const m = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/src/families/deepseek_v41/{s}", .{root})), .target = b.graph.host, .optimize = mode });
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
        }
        const layout = @import("dsv41_shared.zig").moduleAt(b, b.graph.host, mode, "hotbp_layout_test.zig");
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = layout })).step);
    }
}
