//! Portable Mistral 5 (NemoChonk Flash 422B / Nano 95B) host unit tests and type-check build steps.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const tekken = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tokenizer/tekken_v15.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const mistral5 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/mistral5.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "tekken", .module = tekken }},
    });
    const tekken_run = b.addRunArtifact(b.addTest(.{ .root_module = tekken }));
    const m5_run = b.addRunArtifact(b.addTest(.{ .root_module = mistral5 }));
    const step = b.step("test-mistral5-host", "Mistral 5 Flash/Nano config, weights, Tekken v15, vision, MTP3, and sampler tests");
    step.dependOn(&tekken_run.step);
    step.dependOn(&m5_run.step);
    all.dependOn(step);

    const server_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/server.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{.{ .name = "tekken", .module = tekken }},
    });
    const server_exe = b.addExecutable(.{ .name = "mistral5-server", .root_module = server_mod });
    const verify_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/checkpoint_verify.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{.{ .name = "tekken", .module = tekken }},
    });
    const verify_exe = b.addExecutable(.{ .name = "mistral5-verify", .root_module = verify_mod });
    const hip_server_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/hip_server.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{.{ .name = "tekken", .module = tekken }},
    });
    const hip_server_exe = b.addExecutable(.{ .name = "mistral5-hip-server", .root_module = hip_server_mod });
    const compile_step = b.step("compile-mistral5-host", "Compile Mistral 5 standalone CUDA/HIP servers and checkpoint verifier");
    compile_step.dependOn(&b.addInstallArtifact(server_exe, .{}).step);
    compile_step.dependOn(&b.addInstallArtifact(hip_server_exe, .{}).step);
    compile_step.dependOn(&b.addInstallArtifact(verify_exe, .{}).step);
    const hip_step = b.step("compile-mistral5-hip", "Compile Mistral 5 standalone HIP gfx1201 TP2 server and verifier");
    hip_step.dependOn(&b.addInstallArtifact(hip_server_exe, .{}).step);
    hip_step.dependOn(&b.addInstallArtifact(verify_exe, .{}).step);
}
