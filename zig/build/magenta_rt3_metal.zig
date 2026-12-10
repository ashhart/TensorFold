//! macOS: Magenta RealTime 3 family module over Metal, `zig build magenta-rt3-generate` and GPU tests.
const std = @import("std");

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, test_step: *std.Build.Step) void {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("tokenizer", tokenizer);
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/magenta_rt3/sources.zig"), .target = target, .optimize = optimize });
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/magenta_rt3/magenta_rt3_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources } },
    });
    const tool = b.createModule(.{
        .root_source_file = b.path("zig/src/families/magenta_rt3/generate.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "magenta_rt3", .module = family }},
    });
    const exe = b.addExecutable(.{ .name = "magenta-rt3-generate", .root_module = tool });
    b.installArtifact(exe);
    const gen = b.step("magenta-rt3-generate", "Magenta RealTime 3 audio-to-audio generation and benchmark on Metal");
    gen.dependOn(&b.addInstallArtifact(exe, .{}).step);

    const srv_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/magenta_rt3/server.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "magenta_rt3", .module = family }},
    });
    const srv_exe = b.addExecutable(.{ .name = "magenta-rt3-server", .root_module = srv_mod });
    b.installArtifact(srv_exe);
    const srv = b.step("magenta-rt3-server", "Magenta RealTime 3 warm Metal HTTP/WebSocket live jam server and Studio UI");
    srv.dependOn(&b.addInstallArtifact(srv_exe, .{}).step);

    const contract_mod = @import("kernel_contract.zig").module(b, target, optimize);
    const kc_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_magenta_rt3_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "contract", .module = contract_mod },
            .{ .name = "kernel_sources", .module = sources },
        },
    });
    const kc_exe = b.addExecutable(.{ .name = "magenta-rt3-contract", .root_module = kc_mod });
    const kc_step = b.step("magenta-rt3-contract", "Run Metal kernel contract gates 1-5 for Magenta RealTime 3");
    kc_step.dependOn(&b.addRunArtifact(kc_exe).step);

    const run_tests = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    const unit = b.step("test-magenta-rt3", "Magenta RealTime 3 host schema, STFT, reference, and Metal GPU tests");
    unit.dependOn(&run_tests.step);
    test_step.dependOn(unit);
}
