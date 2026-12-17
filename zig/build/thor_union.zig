//! Thor (sm_110) 262K sparse block-union pre-pass image, host tests, and compile-only contract check.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const kernel: catalog.Kernel = .{
    .name = "thor_union",
    .flags = &.{"-O3"},
    .min_sm = 110,
    .max_sm = 110,
};

pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_union.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-thor-union-host", "Thor sm_110 262K sparse block-union admission and bit-exact host oracle").dependOn(&run.step);
    all.dependOn(&run.step);
}

pub fn target(
    b: *std.Build,
    runner: *std.Build.Step.Compile,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    sms: []const u8,
    install: *std.Build.Step,
) void {
    const image = if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, kernel, sms) else null;
    const empty = b.addWriteFiles().add("thor_union.fatbin", "");
    runner.root_module.addAnonymousImport("fatbin_thor_union", .{ .root_source_file = image orelse empty });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_union.zig"),
        .target = runner.root_module.resolved_target,
        .optimize = runner.root_module.optimize,
    });
    runner.root_module.addImport("thor_union", mod);
    const run = b.addRunArtifact(runner);
    run.addArg("thor-union-contract");
    b.step("thor-union-contract", "Thor sm_110 262K sparse block-union contract and planted red control").dependOn(&run.step);
    const images = b.step("thor-union-images", "Build and install Thor sm_110 thor_union fatbin (needs -Dnvcc -Dsm=110)");
    if (image) |file| {
        const inst = &b.addInstallFile(file, "fatbin/thor_union.fatbin").step;
        images.dependOn(inst);
        install.dependOn(inst);
    } else {
        images.dependOn(&b.addFail("thor-union-images needs -Dnvcc=PATH").step);
    }
}

/// Compiles the contract runner with a synthetic thor_union image so device contract code stays analyzed without a GPU.
pub fn hostCompile(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const root = b.createModule(.{
        .root_source_file = runner.root_module.root_source_file,
        .target = runner.root_module.resolved_target,
        .optimize = .debug,
        .link_libc = true,
    });
    var imports = runner.root_module.import_table.iterator();
    while (imports.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "fatbin_thor_union")) continue;
        root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    }
    root.addAnonymousImport("fatbin_thor_union", .{
        .root_source_file = b.addWriteFiles().add("thor-union-compile-only", "SYNTHETIC-COMPILE-ONLY"),
    });
    const compile_ = b.addExecutable(.{ .name = "thor-union-compile-only", .root_module = root });
    const check = b.step("check-thor-union-host", "Compile the CUDA contract runner and thor_union contract without a GPU");
    check.dependOn(&runner.step);
    check.dependOn(&compile_.step);
}
