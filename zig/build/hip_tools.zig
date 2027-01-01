//! HIP host test steps and tool/server executables split out of hip.zig for lean headroom.
const std = @import("std");
const hip = @import("hip.zig");

/// The Qwen3.5 / 3.6 checkpoint loader tests: part of `test` on every build, HIP or not.
pub fn loaderTests(b: *std.Build, test_step: *std.Build.Step) void {
    const loader = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3_5/loader.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = hip.coreModule(b, b.graph.host) }},
    }) }));
    loader.has_side_effects = true; // TF_QWEN_DIR is not a cached input
    test_step.dependOn(&loader.step);
    loader.step.dependOn(@import("mesh.zig").qwenDeclTest(b, hip.coreModule(b, b.graph.host))); // its cuts as declarations
    b.step("test-qwen35", "Qwen3.5 / 3.6 checkpoint loader tests; TF_QWEN_DIR indexes a real checkpoint").dependOn(&loader.step);
}

/// HIP tests that run without an SDK or GPU, including when -Dhip is off.
pub fn alwaysHostTests(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/hip_headers.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true }) }));
    run.setCwd(b.path("."));
    run.has_side_effects = true; // The tests read the current HIP source tree.
    test_step.dependOn(&run.step);
    b.step("test-hip-headers", "HIP source dependency scanning and alignment declaration order").dependOn(&run.step);
    const sdk = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/build/hip_sdk.zig"),
        .target = b.graph.host,
    }) }));
    test_step.dependOn(&sdk.step);
    b.step("test-hip-sdk", "HIP compiler and device library discovery without an SDK").dependOn(&sdk.step);
    const e4m3_mod = b.createModule(.{ .root_source_file = b.path("zig/src/hip/e4m3_decode_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "core", .module = hip.coreModule(b, b.graph.host) }} });
    e4m3_mod.addCSourceFile(.{ .file = b.path("zig/src/hip/e4m3_decode_test.cpp"), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off" } });
    e4m3_mod.link_libcpp = true;
    const e4m3_run = b.addRunArtifact(b.addTest(.{ .root_module = e4m3_mod }));
    test_step.dependOn(&e4m3_run.step);
    b.step("test-hip-e4m3-decode-host", "Branchless FTZ-immune E4M3 decode bit-exact verification across all 256 codes").dependOn(&e4m3_run.step);
    test_step.dependOn(runtimeLoaderTests(b, optimize));
}

fn runtimeLoaderTests(b: *std.Build, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    const fixtures = b.addOptions();
    const abi = b.createModule(.{ .root_source_file = b.path("zig/src/hip/abi.zig") });
    for ([_][]const u8{ "v7", "v6", "legacy", "incomplete", "failed" }) |kind| {
        const variant = b.addOptions();
        variant.addOption([]const u8, "kind", kind);
        const module = b.createModule(.{
            .root_source_file = b.path("zig/tests/hip/loader_mock.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{.{ .name = "hip_abi", .module = abi }},
        });
        module.addOptions("variant", variant);
        const lib = b.addLibrary(.{ .name = b.fmt("hip-loader-mock-{s}", .{kind}), .linkage = .dynamic, .root_module = module });
        fixtures.addOptionPath(kind, lib.getEmittedBin());
    }
    fixtures.addOptionPath("corrupt", b.addWriteFiles().add("corrupt-runtime.dll", "not a shared library\n"));
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/runtime_loader_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    module.addOptions("hip_fixtures", fixtures);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    const step = b.step("test-hip-runtime-host", "HIP runtime selection with CPU-only shared libraries");
    step.dependOn(&run.step);
    step.dependOn(blasLoaderTests(b, optimize));
    return step;
}

fn blasLoaderTests(b: *std.Build, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/blas_loader_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    if (b.graph.host.result.os.tag != .windows) return &run.step;

    const helper = blasFixture(b, optimize, "tf_hip_blas_fixture_helper", "zig/tests/hip/blas_loader_helper.zig");
    const files = b.addWriteFiles();
    for (0..2) |i| {
        const dll = blasFixture(b, optimize, b.fmt("tf_hip_blas_fixture_{d}", .{i}), "zig/tests/hip/blas_loader_mock.zig");
        const variant = b.addOptions();
        variant.addOption(bool, "complete", i == 0);
        dll.root_module.addOptions("variant", variant);
        dll.root_module.linkLibrary(helper);
        const roots: []const []const u8 = if (i == 0) &.{ "complete SDK", "alternate SDK" } else &.{"incomplete SDK"};
        for (roots) |root| {
            _ = files.addCopyFile(dll.getEmittedBin(), b.fmt("{s}/bin/rocblas.dll", .{root}));
            _ = files.addCopyFile(dll.getEmittedBin(), b.fmt("{s}/bin/hipblaslt.dll", .{root}));
            _ = files.addCopyFile(helper.getEmittedBin(), b.fmt("{s}/bin/tf_hip_blas_fixture_helper.dll", .{root}));
        }
    }
    run.setCwd(files.getDirectory());
    run.setEnvironmentVariable("PATH", "");
    run.setEnvironmentVariable("HIP_PATH", "");
    run.setEnvironmentVariable("ROCM_PATH", "");
    return &run.step;
}

fn blasFixture(b: *std.Build, optimize: std.builtin.OptimizeMode, name: []const u8, source: []const u8) *std.Build.Step.Compile {
    return b.addLibrary(.{
        .name = name,
        .linkage = .dynamic,
        .root_module = b.createModule(.{ .root_source_file = b.path(source), .target = b.graph.host, .optimize = optimize }),
    });
}

/// `tf-qwen35-test`: the model checks on a real checkpoint and GPU.
pub fn checksExe(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, e: hip.Engine) *std.Build.Step.Compile {
    return b.addExecutable(.{ .name = "tf-qwen35-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen35/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = e.hip }, .{ .name = "core", .module = e.hip.import_table.get("core").? }, .{ .name = "qwen3_5", .module = e.family }, .{ .name = "lanes", .module = e.lanes }, .{ .name = "npy", .module = b.createModule(.{ .root_source_file = b.path("zig/npy_from_core.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = e.hip.import_table.get("core").? }} }) } },
    }) });
}

pub fn clefExe(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, e: hip.Engine) *std.Build.Step.Compile {
    const core = e.hip.import_table.get("core").?;
    return b.addExecutable(.{ .name = "tf-clef-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/clef/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = e.hip }, .{ .name = "core", .module = core }, .{ .name = "npy", .module = b.createModule(.{ .root_source_file = b.path("zig/npy_from_core.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }) } },
    }) });
}

/// The server over the HIP engines, as the CUDA build makes it: the HTTP side keeps its safety checks.
pub fn server(b: *std.Build, target: std.Build.ResolvedTarget, e: hip.Engine, build_options: *std.Build.Step.Options) *std.Build.Step.Compile {
    const api = e.api;
    const engines = e.native;
    const tokenizer = e.hip.import_table.get("core").?.import_table.get("tokenizer").?;
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const checkpoint_cli = @import("cuda.zig").checkpointCli(b, target, .ReleaseSafe, null, engines, e.hip.import_table.get("core").?);
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = e.hip.import_table.get("core").? }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engines }, .{ .name = "checkpoint_cli", .module = checkpoint_cli } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, exe.root_module, target, .ReleaseSafe);
    return exe;
}
