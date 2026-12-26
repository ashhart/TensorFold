//! Build steps for the shared Metal RMS norm helper and DFlash2 norm macro tests (#2251).
const std = @import("std");

pub fn hostTest(b: *std.Build, parent: *std.Build.Step) void {
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const ink_exl3 = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/inkling2_exl3_sources.zig"), .target = b.graph.host });
    const run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/rms_norm_host_test.zig"),
            .target = b.graph.host,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "kernel_sources", .module = sources },
                .{ .name = "inkling2_exl3_sources", .module = ink_exl3 },
            },
        }),
        .filters = &.{"rms norm host:"},
    }));
    run.has_side_effects = true;
    b.step("test-rms-norm-host", "Verify shared RMS norm inlining, rounding modes, and df_norm anchors without a GPU").dependOn(&run.step);
    parent.dependOn(&run.step);
}

pub fn metalTest(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal_mod: *std.Build.Module, sources: *std.Build.Module) void {
    const ink_exl3 = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/inkling2_exl3_sources.zig"), .target = target });
    const t = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_rms_norm_exact.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = metal_mod },
                .{ .name = "kernel_sources", .module = sources },
                .{ .name = "inkling2_exl3_sources", .module = ink_exl3 },
            },
        }),
        .filters = &.{"rms norm exact:"},
    });
    const run = b.addRunArtifact(t);
    run.has_side_effects = true;
    b.step("test-rms-norm-exact", "Verify RMS norm and df_norm byte equality and rounding controls on Metal").dependOn(&run.step);
}
