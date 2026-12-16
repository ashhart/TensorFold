//! Build the Spark contract image from the same translation unit as libclef_cuda.so.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const name = "clef_cuda.fatbin";

pub fn wire(b: *std.Build, runner: *std.Build.Module, install: *std.Build.Step, fatbins: *std.Build.Step, opts: @import("options.zig").Cuda, version: ?std.Build.LazyPath, guard: ?*std.Build.Step) void {
    install.dependOn(fatbins);
    const image = build(b, opts, version, guard);
    runner.addAnonymousImport("fatbin_clef_cuda", .{ .root_source_file = image orelse b.addWriteFiles().add(name, "") });
    if (image) |file| install.dependOn(&b.addInstallFile(file, "fatbin/" ++ name).step);
    shares(b, runner);
}

/// The library's rank shares as linkable C, so the contract runner and host tests call the library's own code.
fn shares(b: *std.Build, m: *std.Build.Module) void {
    m.addCSourceFile(.{ .file = b.path("tools/clef2_cuda/shares.c"), .flags = &.{"-std=c11"} });
}

/// `test-kernel-contract`: every record length's rank shares at two and four ranks, on any host.
pub fn hostTest(b: *std.Build, step: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/clef_shares_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    shares(b, m);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
}

fn build(b: *std.Build, opts: @import("options.zig").Cuda, version: ?std.Build.LazyPath, guard: ?*std.Build.Step) ?std.Build.LazyPath {
    const k: catalog.Kernel = .{ .name = "clef_cuda", .flags = &.{}, .min_sm = 121, .max_sm = 121 };
    if (!catalog.anyImage(&.{k}, opts.sms)) return null;
    if (opts.fatbins) |dir| {
        const path = b.pathJoin(&.{ dir, name });
        std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch return null;
        return b.graph.cwdRelativePath(path);
    }
    const nvcc = opts.nvcc orelse return null;
    const run = b.addSystemCommand(&.{ nvcc, "-fatbin", "-gencode=arch=compute_121a,code=sm_121a", "-std=c++17", "-O3", "-Xcompiler=-fPIC", "--cudart=shared" });
    if (guard) |g| run.step.dependOn(g);
    run.addFileInput(version.?);
    run.addFileArg(b.path("tools/clef2_cuda/clef_cuda.cu"));
    run.addFileInput(b.path("tools/clef2_cuda/shares.h"));
    for ([_][]const u8{ "common", "attention", "delta", "delta_fused", "delta_fused_chunks", "delta_fused_ops", "dense", "experts", "flash", "mix_fast", "moe_mx8", "ple" }) |header|
        run.addFileInput(b.path(b.fmt("tools/clef2_cuda/{s}.cuh", .{header})));
    run.addArg("-o");
    return run.addOutputFileArg(name);
}
