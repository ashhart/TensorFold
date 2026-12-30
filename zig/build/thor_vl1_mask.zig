//! Thor (sm_110) speculative dead-row MoE pick mask image, host tests, and compile-only contract check.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const kernel: catalog.Kernel = .{
    .name = "thor_vl1_mask",
    .flags = &.{"-O3"},
    .min_sm = 110,
    .max_sm = 110,
};

pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_vl1_mask.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-thor-vl1-mask-host", "Thor sm_110 speculative dead-row MoE mask admission and bit-exact host oracle").dependOn(&run.step);
    all.dependOn(&run.step);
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
    const image: ?std.Build.LazyPath = blk: {
        if (prebuilt) |dir| {
            const path = b.pathJoin(&.{ dir, "thor_vl1_mask.fatbin" });
            if (std.Io.Dir.cwd().access(b.graph.io, path, .{})) |_| break :blk b.graph.cwdRelativePath(path) else |_| {}
        }
        break :blk if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, kernel, sms) else null;
    };
    const empty = b.addWriteFiles().add("thor_vl1_mask.fatbin", "");
    runner.root_module.addAnonymousImport("fatbin_thor_vl1_mask", .{ .root_source_file = image orelse empty });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_vl1_mask.zig"),
        .target = runner.root_module.resolved_target,
        .optimize = runner.root_module.optimize,
    });
    runner.root_module.addImport("thor_vl1_mask", mod);
    const run = b.addRunArtifact(runner);
    run.addArg("thor-vl1-mask-contract");
    b.step("thor-vl1-mask-contract", "Thor sm_110 speculative dead-row MoE mask contract and planted red control").dependOn(&run.step);
    const images = b.step("thor-vl1-mask-images", "Build and install Thor sm_110 thor_vl1_mask fatbin (needs -Dnvcc -Dsm=110)");
    if (image) |file| {
        const inst = &b.addInstallFile(file, "fatbin/thor_vl1_mask.fatbin").step;
        images.dependOn(inst);
        install.dependOn(inst);
    } else {
        images.dependOn(&b.addFail("thor-vl1-mask-images needs -Dnvcc=PATH").step);
    }
}

/// Compile the contract runner with a synthetic thor_vl1_mask image without a GPU.
pub fn hostCompile(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const root = b.createModule(.{
        .root_source_file = runner.root_module.root_source_file,
        .target = runner.root_module.resolved_target,
        .optimize = .debug,
        .link_libc = true,
    });
    var imports = runner.root_module.import_table.iterator();
    while (imports.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "fatbin_thor_vl1_mask")) continue;
        root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    }
    root.addAnonymousImport("fatbin_thor_vl1_mask", .{
        .root_source_file = b.addWriteFiles().add("thor-vl1-mask-compile-only", "SYNTHETIC-COMPILE-ONLY"),
    });
    const compile_ = b.addExecutable(.{ .name = "thor-vl1-mask-compile-only", .root_module = root });
    const check = b.step("check-thor-vl1-mask-host", "Compile the CUDA contract runner and thor_vl1_mask contract without a GPU");
    check.dependOn(&runner.step);
    check.dependOn(&compile_.step);
}
