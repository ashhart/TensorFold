const std = @import("std");

pub fn add(b: *std.Build, tests: *std.Build.Step, shaders: *std.Build.Module) void {
    const step = b.step("test-mistral5-flash-parity-host", "Mistral 5 Flash/95B/24B config, Tekken v15, TOOL_CALLS, and min_p parity");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/mistral5_flash_parity_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "shaders", .module = shaders }},
        }) }));
        step.dependOn(&run.step);
    }
    tests.dependOn(step);
}
