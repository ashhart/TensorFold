//! NemoChonk CUDA 0-ULP Certified Shadow Proxy LM Head contract image (nc_head_screen.cu) across supported SMs.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const kernel: catalog.Kernel = .{
    .name = "nc_head_screen",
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
        const path = b.pathJoin(&.{ dir, "nc_head_screen.fatbin" });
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
    run.addFileInput(b.path("zig/kernels/cuda/nemochonk/nc_dense_common.cuh"));
    run.addDirectoryArg2(b.path("zig/kernels/cuda"), .{ .prefix = "-I" });
    run.addDirectoryArg2(b.path("zig/kernels/cuda/nemochonk"), .{ .prefix = "-I" });
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| {
        const t = catalog.Target.parse(sm);
        if (catalog.profile(kernel, t) == null) continue;
        run.addArg(b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ sm, sm }));
    }
    run.addArgs(&.{ "-MD", "-MF" });
    _ = run.addDepFileOutputArg2("nc_head_screen.d", .{});
    run.addArg("-o");
    const out = run.addOutputFileArg("nc_head_screen.fatbin");
    run.addFileArg(b.path("zig/kernels/cuda/nemochonk/nc_head_screen.cu"));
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
    const empty = b.addWriteFiles().add("nc_head_screen.fatbin", "");
    runner.root_module.addAnonymousImport("fatbin_nc_head_screen", .{ .root_source_file = image orelse empty });
    const run = b.addRunArtifact(runner);
    run.addArg("nemochonk-head-screen-contract");
    b.step("nemochonk-head-screen-contract", "NemoChonk CUDA nc_head_screen.cu gates 1-5 and controls").dependOn(&run.step);
    if (image) |file| {
        install.dependOn(&b.addInstallFile(file, "fatbin/nc_head_screen.fatbin").step);
    }
}
