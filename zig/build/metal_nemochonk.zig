//! NemoChonk (Mistral 5 Nano) Metal module & metallib construction.
const std = @import("std");
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("nemochonk.metallib");
    for (lists.nemochonk_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.nemochonk_dir));
        for (lists.nemochonk_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, hdr })));
        cc.addFileInput(b.path("zig/kernels/metal/core/fp4_e8m0.h"));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("nc_{s}.air", .{std.fs.path.stem(name)})));
    }
    const sample_cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
    sample_cc.addArgs(flags);
    sample_cc.addArg("-c");
    sample_cc.addFileArg(b.path("zig/kernels/metal/nemotron/nemotron_sample.metal"));
    sample_cc.addArg("-o");
    link.addFileArg(sample_cc.addOutputFileArg("nc_nemotron_sample.air"));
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
    const nc = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/nemochonk.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/nemochonk/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "core", .module = engine },
                    .{ .name = "engine_api", .module = engine.import_table.get("engine_api").? },
                },
            }) },
        },
    });
    nc.addImport("lanes", lanes);
    nc.addAnonymousImport("nemochonk_wide_res_fast", .{ .root_source_file = b.path("zig/kernels/metal/nemochonk/wide_res_fast.metal") });
    return nc;
}
