//! Optional Linux GB10 backend. The build consumes a local checkout and hashes each required source.
const std = @import("std");
const home = "zig/kernels/cuda/dspark16/";

pub fn attach(b: *std.Build, rt: *std.Build.Module, target: std.Build.ResolvedTarget, nvcc: []const u8, source: []const u8) void {
    const job = b.addSystemCommand(&.{"python3"});
    job.addFileArg(b.path(home ++ "build.py"));
    job.addArgs(&.{ nvcc, source });
    inline for ([_][]const u8{ "prepare.py", "source.sha256", "ds16.h", "ds16.cu" }) |name| job.addFileInput(b.path(home ++ name));
    var lines = std.mem.tokenizeScalar(u8, @embedFile("../kernels/cuda/dspark16/source.sha256"), '\n');
    while (lines.next()) |row| job.addFileInput(b.graph.cwdRelativePath(b.pathJoin(&.{ source, "src", row[66..] })));
    const version = b.addSystemCommand(&.{ nvcc, "--version" });
    version.has_side_effects = true;
    job.addFileInput(version.captureStdOut(.{}));
    const archive = job.addOutputFileArg("libtf_dspark16.a");
    contractStep(b, target, nvcc, source, archive);
    const bin = std.fs.path.dirname(nvcc).?;
    const lib = b.pathResolve(&.{ bin, "../lib64" });
    link(b, rt, archive, lib);
    const abi = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen4_dspark16.zig"), .target = target, .link_libc = true });
    const options = b.addOptions();
    options.addOption(bool, "dspark16", true);
    abi.addOptions("dspark_options", options);
    link(b, abi, archive, lib);
    const probe = b.addTest(.{ .root_module = abi });
    b.step("test-dspark16-abi", "Link DSpark-16 and check its ABI and loader without weights").dependOn(&b.addRunArtifact(probe).step);
}

fn link(b: *std.Build, mod: *std.Build.Module, archive: std.Build.LazyPath, lib: []const u8) void {
    mod.addObjectFile(archive);
    mod.addLibraryPath(b.graph.cwdRelativePath(lib));
    for ([_][]const u8{ "cudart", "cublasLt", "cublas" }) |name| mod.linkSystemLibrary(name, .{});
    // nvcc uses the host g++ ABI. Zig treats -lstdc++ as a request for its own libc++.
    for ([_][]const u8{ "libstdc++.so.6", "libgcc_s.so.1" }) |name|
        mod.addObjectFile(b.graph.cwdRelativePath(b.pathJoin(&.{ "/usr/lib/aarch64-linux-gnu", name })));
}

pub fn hostTests(b: *std.Build, build_options: *std.Build.Step.Options, step: *std.Build.Step) void {
    const ds_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen4_dspark16.zig"), .target = b.graph.host });
    ds_module.addOptions("dspark_options", build_options);
    const dspark = b.addRunArtifact(b.addTest(.{ .root_module = ds_module }));
    b.step("test-dspark16-host", "DSpark-16 file and digest validation without CUDA").dependOn(&dspark.step);
    step.dependOn(&dspark.step);
}

fn contractStep(b: *std.Build, target: std.Build.ResolvedTarget, nvcc: []const u8, source: []const u8, archive: std.Build.LazyPath) void {
    const images = b.addSystemCommand(&.{"python3"});
    images.addFileArg(b.path("zig/tests/cuda/dspark16/images.py"));
    images.addArgs(&.{ nvcc, source });
    images.addFileArg(archive);
    inline for ([_][]const u8{ "build.py", "prepare.py", "source.sha256" }) |name| images.addFileInput(b.path(home ++ name));
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_dspark16.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    });
    suite.addImport("contract", @import("kernel_contract.zig").module(b, target, .ReleaseSafe));
    suite.addImport("cuda", @import("cuda_runtime.zig").runtimeFor(b, target, .ReleaseSafe, &.{}, 121));
    const exe = b.addExecutable(.{ .name = "dspark16-contract", .root_module = suite });
    const run = b.addRunArtifact(exe);
    run.addFileArg(images.addOutputFileArg("ds16.cubin"));
    run.addFileArg(images.addOutputFileArg("oracle.cubin"));
    run.has_side_effects = true;
    b.step("test-dspark16-contract", "Check the DSpark-16 adapter on GB10 with its static archive").dependOn(&run.step);
}
