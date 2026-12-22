//! Build the SM12.1 NemoChonk Pixtral vision contract fatbin from nc_vision.cu.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const name = "nc_vision.fatbin";

pub fn wire(
    b: *std.Build,
    runner_exe: *std.Build.Step.Compile,
    install: *std.Build.Step,
    opts: @import("options.zig").Cuda,
    version: ?std.Build.LazyPath,
    guard: ?*std.Build.Step,
) void {
    const image = build(b, opts, version, guard);
    runner_exe.root_module.addAnonymousImport("fatbin_nc_vision", .{
        .root_source_file = image orelse b.addWriteFiles().add(name, ""),
    });
    if (image) |file| install.dependOn(&b.addInstallFile(file, "fatbin/" ++ name).step);
    const run = b.addRunArtifact(runner_exe);
    run.addArg("nemochonk-vision-contract");
    b.step("nemochonk-vision-contract", "Run SM12.1 NemoChonk Pixtral vision kernel contract and planted controls").dependOn(&run.step);
}

fn build(
    b: *std.Build,
    opts: @import("options.zig").Cuda,
    version: ?std.Build.LazyPath,
    guard: ?*std.Build.Step,
) ?std.Build.LazyPath {
    const k: catalog.Kernel = .{ .name = "nc_vision", .flags = &.{"-O3"}, .min_sm = 121, .max_sm = 121 };
    if (!catalog.anyImage(&.{k}, opts.sms)) return null;
    if (opts.fatbins) |dir| {
        const path = b.pathJoin(&.{ dir, name });
        std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch return null;
        return b.graph.cwdRelativePath(path);
    }
    const nvcc = opts.nvcc orelse return null;
    const run = b.addSystemCommand(&.{ nvcc, "--fatbin", "-O3" });
    if (guard) |g| run.step.dependOn(g);
    run.addFileInput(version.?);
    run.addFileInput(b.path("zig/kernels/cuda/nemochonk/nc_common.cuh"));
    for ([_][]const u8{ "qmm_frag.cuh", "fp_pairs.cuh", "cp_async.cuh", "ldmatrix2t.cuh" }) |hdr| {
        run.addFileInput(b.path(b.fmt("zig/kernels/cuda/common/{s}", .{hdr})));
    }
    run.addDirectoryArg2(b.path("zig/kernels/cuda"), .{ .prefix = "-I" });
    run.addDirectoryArg2(b.path("zig/kernels/cuda/nemochonk"), .{ .prefix = "-I" });
    run.addArg("-gencode=arch=compute_121,code=sm_121");
    run.addArg("-o");
    const out = run.addOutputFileArg(name);
    run.addFileArg(b.path("zig/kernels/cuda/nemochonk/nc_vision.cu"));
    return out;
}
