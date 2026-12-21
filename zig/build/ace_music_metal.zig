//! macOS: ACE-Music-V1-Flash Metal family module (runtime NAX kernels), native server registration, and CLI tool.
const std = @import("std");

const shader_dir = "zig/kernels/metal/ace_music";

pub fn sourcesModule(b: *std.Build) *std.Build.Module {
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(b.path(shader_dir ++ "/common.h"), "common.h");
    _ = wf.addCopyFile(b.path(shader_dir ++ "/linear.metal"), "linear.metal");
    _ = wf.addCopyFile(b.path(shader_dir ++ "/qwen.metal"), "qwen.metal");
    _ = wf.addCopyFile(b.path(shader_dir ++ "/dit_dec.metal"), "dit_dec.metal");
    const root = wf.add("ace_music_sources.zig",
        \\pub const common = @embedFile("common.h");
        \\pub const linear = @embedFile("linear.metal");
        \\pub const qwen = @embedFile("qwen.metal");
        \\pub const dit_dec = @embedFile("dit_dec.metal");
        \\
    );
    return b.createModule(.{ .root_source_file = root });
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    core: *std.Build.Module,
    tokenizer: *std.Build.Module,
    kernel_sources: *std.Build.Module,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/ace_music/ace_music_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "kernel_sources", .module = kernel_sources },
            .{ .name = "ace_music_sources", .module = sourcesModule(b) },
        },
    });
}

/// Attaches `ace_music` to the Metal native engines module.
pub fn addNative(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    native: *std.Build.Module,
) void {
    const core = native.import_table.get("core").?;
    const tokenizer = core.import_table.get("tokenizer").?;
    const kernel_sources = native.import_table.get("kernel_sources").?;
    native.addImport("ace_music", module(b, target, optimize, metal, core, tokenizer, kernel_sources));
}

pub fn targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    native: *std.Build.Module,
    test_step: *std.Build.Step,
) void {
    const family = native.import_table.get("ace_music").?;
    const tool = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ace_music/generate.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "ace_music", .module = family }},
    });
    const exe = b.addExecutable(.{ .name = "ace-music-generate", .root_module = tool });
    const step = b.step("ace-music-generate", "ACE-Music-V1-Flash song generator and parity checker on Metal");
    step.dependOn(&b.addInstallArtifact(exe, .{}).step);
    const run_tests = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    b.step("test-ace-music", "ACE-Music-V1-Flash host contract, flow, sampling, and iSTFT unit tests").dependOn(&run_tests.step);
    test_step.dependOn(&run_tests.step);
}
