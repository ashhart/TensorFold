const std = @import("std");

pub fn add(b: *std.Build, tests: *std.Build.Step, shaders: *std.Build.Module) void {
    const host = b.step("test-verify-tree-bounds-host", "Verify tree metadata and admission in all host safety modes");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe, .ReleaseFast }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/verify_tree_bounds_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        }) }));
        host.dependOn(&run.step);
    }
    tests.dependOn(host);

    const check = b.addObject(.{ .name = "verify-tree-macos-check", .root_module = b.createModule(.{
        .root_source_file = b.path("src/verify_tree_compile_check.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders }},
    }) });
    b.step("check-verify-tree-macos", "Compile Model.verifyTree for macOS arm64 without linking frameworks").dependOn(&check.step);
}
