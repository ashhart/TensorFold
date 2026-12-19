const std = @import("std");

pub fn add(b: *std.Build, tests: *std.Build.Step) void {
    const host = b.step("test-lbf11-tree-mtp-host", "Verify LBF11 lossless BF16 codec and Tree-MTP budget planner");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe, .ReleaseFast }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/lbf11_tree_mtp_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        }) }));
        host.dependOn(&run.step);
    }
    tests.dependOn(host);
}
