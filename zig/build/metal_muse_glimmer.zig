//! Muse Glimmer 1.5 Metal module & metallib construction.
const std = @import("std");
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("muse_glimmer.metallib");
    for (lists.muse_glimmer_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.muse_glimmer_dir));
        for (lists.muse_glimmer_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.muse_glimmer_dir, hdr })));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.muse_glimmer_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("mg_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    lanes: *std.Build.Module,
) *std.Build.Module {
    const mg = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/muse_glimmer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/muse_glimmer/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
    mg.addImport("lanes", lanes);
    return mg;
}
