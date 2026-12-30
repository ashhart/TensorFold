//! Thor (sm_110a) QSA block-score and Top-512 radix-select images, host tests, and compile-only contract check.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const scores_kernel: catalog.Kernel = .{
    .name = "thor_scores",
    .flags = &.{ "-O3", "--fmad=false" },
    .arch_specific = true,
    .arch_specific_min_sm = 110,
    .min_sm = 110,
    .max_sm = 110,
};

pub const select_kernel: catalog.Kernel = .{
    .name = "thor_select",
    .flags = &.{"-O3"},
    .arch_specific = true,
    .arch_specific_min_sm = 110,
    .min_sm = 110,
    .max_sm = 110,
};

pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_qsa_select.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-thor-qsa-select-host", "Thor sm_110a QSA scores/select default-OFF admission and bit-exact host oracle").dependOn(&run.step);
    all.dependOn(&run.step);
}

fn prebuiltOrNvcc(
    b: *std.Build,
    prebuilt: ?[]const u8,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    k: catalog.Kernel,
    sms: []const u8,
) ?std.Build.LazyPath {
    if (prebuilt) |dir| {
        const path = b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) });
        if (std.Io.Dir.cwd().access(b.graph.io, path, .{})) |_| return b.graph.cwdRelativePath(path) else |_| {}
    }
    return if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, k, sms) else null;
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
    const scores_img = prebuiltOrNvcc(b, prebuilt, nvcc, version, scores_kernel, sms);
    const select_img = prebuiltOrNvcc(b, prebuilt, nvcc, version, select_kernel, sms);
    const empty = b.addWriteFiles();
    runner.root_module.addAnonymousImport("fatbin_thor_scores", .{
        .root_source_file = scores_img orelse empty.add("thor_scores.fatbin", ""),
    });
    runner.root_module.addAnonymousImport("fatbin_thor_select", .{
        .root_source_file = select_img orelse empty.add("thor_select.fatbin", ""),
    });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/thor_qsa_select.zig"),
        .target = runner.root_module.resolved_target,
        .optimize = runner.root_module.optimize,
        .link_libc = true,
    });
    runner.root_module.addImport("thor_qsa_select", mod);
    const run = b.addRunArtifact(runner);
    run.addArg("thor-qsa-select-contract");
    b.step("thor-qsa-select-contract", "Thor sm_110a QSA scores and Top-512 select contract with planted controls").dependOn(&run.step);
    const images = b.step("thor-qsa-select-images", "Build and install Thor sm_110a QSA scores and select fatbins (needs -Dnvcc -Dsm=110)");
    if (scores_img != null and select_img != null) {
        const inst_sc = &b.addInstallFile(scores_img.?, "fatbin/thor_scores.fatbin").step;
        const inst_sel = &b.addInstallFile(select_img.?, "fatbin/thor_select.fatbin").step;
        images.dependOn(inst_sc);
        images.dependOn(inst_sel);
        install.dependOn(inst_sc);
        install.dependOn(inst_sel);
    } else {
        images.dependOn(&b.addFail("thor-qsa-select-images needs -Dnvcc=PATH").step);
    }
}

/// Compile the contract runner with synthetic thor_scores and thor_select images without a GPU.
pub fn hostCompile(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const root = b.createModule(.{
        .root_source_file = runner.root_module.root_source_file,
        .target = runner.root_module.resolved_target,
        .optimize = .debug,
        .link_libc = true,
    });
    var imports = runner.root_module.import_table.iterator();
    while (imports.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "fatbin_thor_scores")) continue;
        if (std.mem.eql(u8, entry.key_ptr.*, "fatbin_thor_select")) continue;
        root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    }
    const wf = b.addWriteFiles();
    root.addAnonymousImport("fatbin_thor_scores", .{
        .root_source_file = wf.add("thor-scores-compile-only", "SYNTHETIC-COMPILE-ONLY"),
    });
    root.addAnonymousImport("fatbin_thor_select", .{
        .root_source_file = wf.add("thor-select-compile-only", "SYNTHETIC-COMPILE-ONLY"),
    });
    const compile_ = b.addExecutable(.{ .name = "thor-qsa-select-compile-only", .root_module = root });
    const check = b.step("check-thor-qsa-select-host", "Compile the CUDA contract runner and thor_qsa_select contract without a GPU");
    check.dependOn(&runner.step);
    check.dependOn(&compile_.step);
}
