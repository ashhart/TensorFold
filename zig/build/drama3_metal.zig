//! macOS: Drama 3's metallib, the family module over Metal, `zig build drama3-generate` and its host tests.
const std = @import("std");

const embedded = @import("metal_targets.zig").embedded;
const metal_std = @import("metal_std.zig");

const dir = "zig/kernels/metal/drama3";
const sources = [_][]const u8{ "dense.metal", "gdn.metal", "attn.metal", "moe.metal", "nvfp4.metal", "guidance.metal", "sample.metal", "codec.metal" };

/// Drama Metal core imports: safetensors, torch_pth, wav, audio, tokenizer and frame_rounds.
pub fn addNative(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, native: *std.Build.Module, lib: std.Build.LazyPath) void {
    const tokenizer = native.import_table.get("tokenizer") orelse tok: {
        const t = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
        native.addImport("tokenizer", t);
        break :tok t;
    };
    const rounds = b.createModule(.{ .root_source_file = b.path("zig/src/core/frame_rounds.zig"), .target = target, .optimize = optimize });
    const shim = b.addWriteFiles().add("drama3_core.zig", "pub const safetensors = @import(\"tensorfold\").safetensors;\npub const kv_pool = @import(\"tensorfold\").kv_pool;\npub const kv_prompts = @import(\"tensorfold\").kv_prompts;\npub const tokenizer = @import(\"tokenizer\");\npub const frame_rounds = @import(\"frame_rounds\");\npub const torch_pth = @import(\"tensorfold\").torch_pth;\npub const wav = @import(\"tensorfold\").wav;\npub const audio = @import(\"tensorfold\").audio;\npub const digest_cache = @import(\"tensorfold\").digest_cache;\npub const checkpoint_identity = @import(\"tensorfold\").checkpoint_identity;\n");
    const core = b.createModule(.{ .root_source_file = shim, .target = target, .optimize = optimize, .imports = &.{
        .{ .name = "tensorfold", .module = native.import_table.get("tensorfold").? },
        .{ .name = "tokenizer", .module = tokenizer },
        .{ .name = "frame_rounds", .module = rounds },
    } });
    const bytes = embedded(b, lib, "drama3.metallib");
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = metal }, .{ .name = "drama3_metallib", .module = bytes } },
    });
    native.addImport("core", core);
    native.addImport("drama3", family);
}

/// Each source compiled with `dir` on the include path (d3_common.h), safe math and precise fp32 functions.
pub fn metallib(b: *std.Build, spec: metal_std.Spec) std.Build.LazyPath {
    const target_flags = metal_std.targetFlags(b, spec);
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("drama3.metallib");
    for (sources) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise" });
        cc.addArgs(target_flags);
        cc.addPrefixedDirectoryArg("-I", b.path(dir));
        cc.addFileInput(b.path(dir ++ "/d3_common.h"));
        // codec.metal and nvfp4.metal include shared core helpers; a change there must rebuild their .air.
        if (std.mem.eql(u8, name, "codec.metal")) cc.addFileInput(b.path("zig/kernels/metal/core/copy_u32.metal"));
        if (std.mem.eql(u8, name, "nvfp4.metal")) cc.addFileInput(b.path("zig/kernels/metal/core/fp4_e8m0.h"));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("d3_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, lib: std.Build.LazyPath, test_step: *std.Build.Step, no_compiler: ?*std.Build.Step) void {
    const bytes = embedded(b, lib, "drama3.metallib");
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("tokenizer", tokenizer);
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "drama3_metallib", .module = bytes } },
    });
    const quant_check = b.addExecutable(.{
        .name = "drama3-metal-quant-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/drama_nvfp4_metal.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "drama3", .module = family }, .{ .name = "drama3_metallib", .module = bytes } },
        }),
    });
    const quant = b.step("drama3-metal-quant-check", "Build the NVFP4 Metal operator checker; does not execute GPU work");
    quant.dependOn(&b.addInstallArtifact(quant_check, .{}).step);
    if (no_compiler) |fail| quant.dependOn(fail);
    const tool = b.createModule(.{
        .root_source_file = b.path("zig/src/families/drama3/generate.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "drama3", .module = family } },
    });
    const exe = b.addExecutable(.{ .name = "drama3-generate", .root_module = tool });
    b.installArtifact(exe);
    const generate = b.step("drama3-generate", "Fish Audio Drama 3 text to speech on Metal");
    generate.dependOn(&b.addInstallArtifact(exe, .{}).step);
    if (no_compiler) |fail| generate.dependOn(fail);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
}
