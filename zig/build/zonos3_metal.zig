//! macOS: ZONOS3 Mini's metallib, the family module over Metal and `zig build zonos3-generate`.
const std = @import("std");
const metal_std = @import("metal_std.zig");

const dir = "zig/kernels/metal/zonos3";
const sources = [_][]const u8{ "backbone.metal", "codec.metal", "encoder.metal", "teacher.metal" };

/// Each source with `dir` on the include path, safe math, precise fp32 functions, no contraction (CUDA's --fmad=false).
pub fn metallib(b: *std.Build, spec: metal_std.Spec) std.Build.LazyPath {
    const target_flags = metal_std.targetFlags(b, spec);
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("zonos3.metallib");
    for (sources) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise", "-ffp-contract=off" });
        cc.addArgs(target_flags);
        cc.addPrefixedDirectoryArg("-I", b.path(dir));
        cc.addFileInput(b.path(dir ++ "/z3_common.h"));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("z3_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

/// The family over Metal, the core and the lane core (its keyed sampler), with the metallib embedded.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, lib: std.Build.LazyPath) *std.Build.Module {
    const bytes = @import("metal_targets.zig").embedded(b, lib, "zonos3.metallib");
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/zonos3_metal.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "zonos3_metallib", .module = bytes } } });
}

/// ZONOS3 in the Metal engines as `zonos3`, over the core Drama's addNative gave them (torch_pth and wav).
pub fn addNative(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, native: *std.Build.Module, lanes: *std.Build.Module, lib: std.Build.LazyPath) void {
    native.addImport("zonos3", module(b, target, optimize, metal, native.import_table.get("core").?, lanes, lib));
}

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, lanes: *std.Build.Module, lib: std.Build.LazyPath, test_step: *std.Build.Step, no_compiler: ?*std.Build.Step) void {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("tokenizer", tokenizer);
    const family = module(b, target, optimize, metal, core, lanes, lib);
    const tool = b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/generate.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "zonos3", .module = family } } });
    const exe = b.addExecutable(.{ .name = "zonos3-generate", .root_module = tool });
    const step = b.step("zonos3-generate", "ZONOS3 Mini on Metal against the reference's dumps");
    step.dependOn(&b.addInstallArtifact(exe, .{}).step);
    if (no_compiler) |fail| step.dependOn(fail);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
}
