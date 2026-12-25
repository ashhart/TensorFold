//! The `mega_dispatch` module, and `test-mega-dispatch-host`: each family's round against its engine.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const table = b.createModule(.{
        .root_source_file = b.path("zig/src/core/arch_desc/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/mega_dispatch/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "arch_desc", .module = table }},
    });
}

/// The instance every engine over one CUDA runtime shares, since a file may stand in only one module of a program.
pub fn shared(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module) *std.Build.Module {
    if (cuda.import_table.get("mega_dispatch")) |made| return made;
    cuda.addImport("mega_dispatch", module(b, target, optimize));
    return cuda.import_table.get("mega_dispatch").?;
}

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-mega-dispatch-host", "One decode round for every CUDA family, against its engine's launch order");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, mode) })).step);
    }
    const order = b.addSystemCommand(&.{ "python3", "-m", "unittest", "discover", "-s", "tools/zig", "-p", "mega_dispatch_check_test.py" });
    order.setCwd(b.path("."));
    step.dependOn(&order.step);
}
