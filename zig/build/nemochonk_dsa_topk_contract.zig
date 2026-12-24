//! NemoChonk CUDA chunk-parallel Top-K contract image (nc_dsa_topk_par.cu) across supported SMs.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const kernel: catalog.Kernel = .{
    .name = "nc_dsa_topk_par",
    .flags = &.{"-O3"},
    .min_sm = 80,
};

fn buildImage(
    b: *std.Build,
    prebuilt: ?[]const u8,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    sms: []const u8,
) ?std.Build.LazyPath {
    if (!catalog.anyImage(&.{kernel}, sms)) return null;
    if (prebuilt) |dir| {
        const path = b.pathJoin(&.{ dir, "nc_dsa_topk_par.fatbin" });
        if (std.Io.Dir.cwd().access(b.graph.io, path, .{})) |_| {
            return b.graph.cwdRelativePath(path);
        } else |_| {}
    }
    const tool = nvcc orelse return null;
    const ver = version orelse blk: {
        const vrun = b.addSystemCommand(&.{ tool, "--version" });
        vrun.has_side_effects = true;
        break :blk vrun.captureStdOut(.{});
    };
    const run = b.addSystemCommand(&.{ tool, "--fatbin", "-O3" });
    run.addFileInput(ver);
    run.addFileInput(b.path("zig/kernels/cuda/nemochonk/nc_common.cuh"));
    for ([_][]const u8{ "qmm_frag.cuh", "fp_pairs.cuh", "cp_async.cuh", "ldmatrix2t.cuh" }) |hdr| {
        run.addFileInput(b.path(b.fmt("zig/kernels/cuda/common/{s}", .{hdr})));
    }
    run.addDirectoryArg2(b.path("zig/kernels/cuda"), .{ .prefix = "-I" });
    run.addDirectoryArg2(b.path("zig/kernels/cuda/nemochonk"), .{ .prefix = "-I" });
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| {
        const t = catalog.Target.parse(sm);
        if (catalog.profile(kernel, t) == null) continue;
        run.addArg(b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ sm, sm }));
    }
    run.addArgs(&.{ "-MD", "-MF" });
    _ = run.addDepFileOutputArg2("nc_dsa_topk_par.d", .{});
    run.addArg("-o");
    const out = run.addOutputFileArg("nc_dsa_topk_par.fatbin");
    run.addFileArg(b.path("zig/kernels/cuda/nemochonk/nc_dsa_topk_par.cu"));
    return out;
}

pub fn target(
    b: *std.Build,
    runner: *std.Build.Step.Compile,
    prebuilt: ?[]const u8,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    sms: []const u8,
    install: *std.Build.Step,
) void {
    const image = buildImage(b, prebuilt, nvcc, version, sms);
    const empty = b.addWriteFiles().add("nc_dsa_topk_par.fatbin", "");
    runner.root_module.addAnonymousImport("fatbin_nc_dsa_topk_par", .{ .root_source_file = image orelse empty });
    const run = b.addRunArtifact(runner);
    run.addArg("nemochonk-dsa-topk-contract");
    b.step("nemochonk-dsa-topk-contract", "NemoChonk CUDA nc_dsa_topk_par.cu gates 1-5 and controls").dependOn(&run.step);
    if (image) |file| {
        install.dependOn(&b.addInstallFile(file, "fatbin/nc_dsa_topk_par.fatbin").step);
    }
}
