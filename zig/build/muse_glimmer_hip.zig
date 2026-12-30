//! Muse Glimmer 1.5's HIP text family: its module over the HIP engine modules, kernel groups, and host tests.
const std = @import("std");
const Module = std.Build.Module;

fn kernels(b: *std.Build, hip: *Module) *Module {
    const source = "const hip = @import(\"hip\"); pub const arch = hip.kernels.arch; pub const bytes = hip.kernels.images[@intFromEnum(hip.kernels.Group.muse_glimmer)];\n";
    return b.createModule(.{ .root_source_file = b.addWriteFiles().add("muse_glimmer_kernels.zig", source), .imports = &.{.{ .name = "hip", .module = hip }} });
}

/// The family's launchers alone (hip/ops.zig over the muse_glimmer image), for the kernel contract.
pub fn ops(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip: *Module) *Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/hip/ops.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "hip", .module = hip }, .{ .name = "muse_glimmer_kernels", .module = kernels(b, hip) } },
    });
}

const kernel_paths = [_][]const u8{ "muse_glimmer/text.hip", "muse_glimmer/attention.hip", "muse_glimmer/vision.hip" };
const kernel_strict = [_]bool{ true, true, true };

/// The family's kernel groups after the shared ones, in zig/src/hip/kernels.zig's Group order.
pub fn groups(comptime Source: type) [kernel_paths.len]Source {
    var out: [kernel_paths.len]Source = undefined;
    for (&out, kernel_paths, kernel_strict) |*g, path, strict| g.* = .{ .path = path, .strict = strict };
    return out;
}

/// The family module, its kernels the `muse_glimmer` group of `hip.kernels` and its strict config validator.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip: *Module, core: *Module, lanes: *Module, api: *Module, serve: *Module) *Module {
    const config = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/hip/config.zig"), .target = target, .optimize = optimize });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/hip/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "hip_serve", .module = serve },
            .{ .name = "muse_glimmer_kernels", .module = kernels(b, hip) },
            .{ .name = "muse_glimmer_config", .module = config },
            .{ .name = "muse_glimmer_hip_vision", .module = @import("muse_glimmer_vision_hip.zig").module(b, target, optimize, hip) },
        },
    });
}

/// The family's CPU tests (inert kernels) under `test`, and the device logits check against a PyTorch reference.
pub fn tests(b: *std.Build, family: *Module, device: *Module, hip: *Module, test_step: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    const parity_host_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/muse_glimmer_parity_test.zig"),
        .target = family.resolved_target.?,
        .optimize = family.optimize.?,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = family.import_table.get("hip").? },
            .{ .name = "core", .module = family.import_table.get("core").? },
            .{ .name = "lanes", .module = family.import_table.get("lanes").? },
            .{ .name = "hip_serve", .module = family.import_table.get("hip_serve").? },
            .{ .name = "muse_glimmer", .module = family },
        },
    });
    const parity_host = b.addRunArtifact(b.addTest(.{ .root_module = parity_host_mod, .filters = &.{"muse_glimmer HIP parity host:"} }));
    const parity_compile = b.addTest(.{ .root_module = parity_host_mod });
    test_step.dependOn(&run.step);
    test_step.dependOn(&parity_host.step);
    test_step.dependOn(&parity_compile.step);
    const host_step = b.step("test-muse-glimmer-hip-host", "Muse Glimmer HIP cache layout, split plans, rope table and refusals on the CPU");
    host_step.dependOn(&run.step);
    host_step.dependOn(&parity_host.step);
    host_step.dependOn(&parity_compile.step);
    const parity = b.addTest(.{ .name = "tf-muse-glimmer-hip-parity-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/muse_glimmer_parity_test.zig"),
        .target = device.resolved_target.?,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = hip.import_table.get("core").? },
            .{ .name = "lanes", .module = device.import_table.get("lanes").? },
            .{ .name = "hip_serve", .module = device.import_table.get("hip_serve").? },
            .{ .name = "muse_glimmer", .module = device },
        },
    }), .filters = &.{"muse_glimmer HIP parity:"} });
    b.step("build-muse-glimmer-hip-parity-test", "Build the teacher-forced logits check against a PyTorch reference").dependOn(&b.addInstallArtifact(parity, .{}).step);
}
