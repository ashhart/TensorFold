//! NemoChonk (Mistral 5 Nano) Metal module & metallib construction.
const std = @import("std");
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("nemochonk.metallib");
    var fq2_buf: [3][]const u8 = .{ "-std=metal3.2", "-fmetal-math-mode=safe", "-mmacosx-version-min=15.0" };
    for (flags) |fl| if (std.mem.startsWith(u8, fl, "-mmacosx-version-min=")) {
        fq2_buf[2] = fl;
    };
    const fq2_flags = fq2_buf;
    for (lists.nemochonk_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(if (std.mem.eql(u8, name, "fitq2_bridge.metal")) &fq2_flags else flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.nemochonk_dir));
        for (lists.nemochonk_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, hdr })));
        cc.addFileInput(b.path("zig/kernels/metal/core/fp4_e8m0.h"));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("nc_{s}.air", .{std.fs.path.stem(name)})));
    }
    for ([_][3][]const u8{
        .{ "zig/kernels/metal/core/fitq2_gemv.metal", "nc_fitq2_gemv.air", "" },
        .{ "zig/kernels/metal/core/fitq2_moe_gemv.metal", "nc_fitq2_moe_gemv.air", "-Dtf_fitq2_unpack_tiles=tf_fitq2_moe_unpack_dup" },
    }) |pair| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(&fq2_flags);
        if (pair[2].len > 0) cc.addArg(pair[2]);
        cc.addArg("-include");
        cc.addFileArg(b.path("zig/kernels/metal/core/fitq2_decode.h"));
        cc.addArg("-c");
        cc.addFileArg(b.path(pair[0]));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(pair[1]));
    }
    var fq2e_buf: [4][]const u8 = .{ "-std=metal3.2", "-O3", "-fmetal-math-mode=safe", "-mmacosx-version-min=15.0" };
    for (flags) |fl| {
        if (std.mem.startsWith(u8, fl, "-std=")) fq2e_buf[0] = fl;
        if (std.mem.startsWith(u8, fl, "-mmacosx-version-min=")) fq2e_buf[3] = fl;
    }
    const fq2e_flags = fq2e_buf;
    for ([_][]const u8{
        "fitq2_exact_bridge_dense.metal",
        "fitq2_exact_bridge_dec_fast.metal",
        "fitq2_exact_bridge_dec_enc.metal",
        "fitq2_exact_bridge_moe.metal",
        "fitq2_exact_bridge_moe_rot.metal",
        "fitq2_exact_bridge_nax.metal",
        "fitq2_exact_bridge_nax_fast.metal",
    }) |name| {
        const fq2e_cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        fq2e_cc.addArgs(&fq2e_flags);
        fq2e_cc.addArg(b.fmt("-Dtf_fitq2_unpack_tiles=tf_fitq2_exact_unpack_{s}", .{std.fs.path.stem(name)}));
        fq2e_cc.addPrefixedDirectoryArg("-I", b.path(lists.nemochonk_dir));
        for (lists.nemochonk_headers) |hdr| fq2e_cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, hdr })));
        fq2e_cc.addFileInput(b.path(b.fmt("{s}/fitq2_exact_bridge_common.h", .{lists.nemochonk_dir})));
        fq2e_cc.addFileInput(b.path(b.fmt("{s}/fitq2_exact_bridge_dec_common.h", .{lists.nemochonk_dir})));
        fq2e_cc.addFileInput(b.path("zig/kernels/metal/core/fitq2_decode.h"));
        fq2e_cc.addFileInput(b.path("zig/kernels/metal/core/fitq2_exact_math.h"));
        fq2e_cc.addArg("-c");
        fq2e_cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, name })));
        fq2e_cc.addArg("-o");
        link.addFileArg(fq2e_cc.addOutputFileArg(b.fmt("nc_{s}.air", .{std.fs.path.stem(name)})));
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
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
    nc.addImport("lanes", lanes);
    nc.addAnonymousImport("nemochonk_wide_res_fast", .{ .root_source_file = b.path("zig/kernels/metal/nemochonk/wide_res_fast.metal") });
    return nc;
}

pub fn fitq2Sources(b: *std.Build) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/fitq2_sources.zig") });
}

pub fn fitq2ContractModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engine: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/fitq2_contract.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/nemochonk/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
}

/// Host-only NemoChonk FITQ 2.0 loader and CPU reference checks, with no Metal device or shader compiler.
pub fn hostSteps(b: *std.Build, engine: *std.Build.Module, all: *std.Build.Step) *std.Build.Step {
    const step = b.step("test-metal-nemochonk-fitq2-host", "NemoChonk FITQ 2.0 loader and CPU reference host tests");
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const core_bridge = b.createModule(.{
            .root_source_file = b.path("zig/src/families/nemochonk/core_bridge.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "core", .module = engine }},
        });
        const ref_root = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_nemochonk_fitq2_ref.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "tensorfold", .module = engine }},
        });
        const ref_run = b.addRunArtifact(b.addTest(.{
            .root_module = ref_root,
            .filters = &.{ "FITQ2 fixture tile spans are whole tiles and byte-exact", "FITQ2 FWHT-128 kernel form applies the unnormalised 1/128 twice" },
        }));
        ref_run.setCwd(b.path("."));
        step.dependOn(&ref_run.step);

        const loader_root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/nemochonk/weights_fitq2.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "core_bridge", .module = core_bridge }},
        });
        for (engine.import_table.keys(), engine.import_table.values()) |name, m| loader_root.addImport(name, m);
        const loader_run = b.addRunArtifact(b.addTest(.{
            .root_module = loader_root,
            .filters = &.{ "MoE expert code2 must agree inside and across experts", "Holder partial-init cleanup frees earlier arrays" },
        }));
        loader_run.setCwd(b.path("."));
        step.dependOn(&loader_run.step);
    }
    return step;
}
