//! test-learn-recovery: learned-state planning, recovery and admission on the CPU, over GLM's own config.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, lanes: *std.Build.Module) void {
    const host = b.graph.host;
    const canon = @import("cuda_engines.zig").canonModule(b, host, .debug);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/glm_disk_tests.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    // GLM's config reads GLM-5.4's loop, which needs the DSA config and the shares' modules
    root.addImport("canon", canon);
    root.addImport("mesh", @import("mesh.zig").module(b, host, .debug, canon));
    root.addImport("glm_dsa_config", b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_dsa/config.zig"), .target = host, .optimize = .debug }));
    const step = b.step("test-learn-recovery", "CPU learned-state recovery and admission tests");
    for (@import("shard_helper.zig").attach(b, step, b.addTest(.{ .root_module = root }), 4)) |run| all.dependOn(&run.step);
}
