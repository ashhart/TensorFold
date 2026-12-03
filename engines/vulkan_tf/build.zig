// Build script for TensorFold vulkan_tf executable and vulkantf shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkPlatformLibs(exe_mod, target.result.os.tag);

    const exe = b.addExecutable(.{
        .name = "vulkan_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkPlatformLibs(lib_mod, target.result.os.tag);

    const lib = b.addLibrary(.{
        .name = "vulkantf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    lib.step.dependOn(&exe.step);
    b.installArtifact(lib);

    const header_install = b.addInstallFile(b.path("include/vulkan_tf.h"), "include/vulkan_tf.h");
    b.getInstallStep().dependOn(&header_install.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run vulkan_tf");
    run_step.dependOn(&run_cmd.step);

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/host_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    linkPlatformLibs(tests_mod, target.result.os.tag);
    const host_compile = b.addTest(.{ .root_module = tests_mod });
    const tests = b.addRunArtifact(host_compile);
    const test_step = b.step("test", "Run host tests without creating a Vulkan device");
    test_step.dependOn(&tests.step);
    const gb10_mod = b.createModule(.{ .root_source_file = b.path("src/gb10_host_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(gb10_mod, target.result.os.tag);
    const gb10_compile = b.addTest(.{ .root_module = gb10_mod, .filters = &.{"GB10 control:"} });
    gb10_compile.step.dependOn(&host_compile.step);
    const gb10_run = b.addRunArtifact(gb10_compile);
    gb10_run.has_side_effects = true;
    b.step("test-gb10-host", "GB10 memory, scan and native BF16 controls without a GPU").dependOn(&gb10_run.step);
    test_step.dependOn(&gb10_run.step);
    const export_mod = b.createModule(.{ .root_source_file = b.path("src/gb10_host_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(export_mod, target.result.os.tag);
    const export_run = b.addRunArtifact(b.addTest(.{ .root_module = export_mod, .filters = &.{"GB10 export:"} }));
    export_run.has_side_effects = true;
    b.step("export-gb10-shaders", "Export actual Vulkan shaders for independent validation").dependOn(&export_run.step);
    // Ergo and TFQ unit tests: their own roots, no Vulkan device either.
    const ergo_test_roots = [_][]const u8{ "src/tfq5.zig", "src/kernels_tfq5.zig", "src/kernels_ergo.zig", "src/ergo.zig" };
    var previous_compile = &gb10_compile.step;
    for (ergo_test_roots) |root| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(root),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        linkPlatformLibs(test_mod, target.result.os.tag);
        const compiled = b.addTest(.{ .root_module = test_mod });
        compiled.step.dependOn(previous_compile);
        previous_compile = &compiled.step;
        test_step.dependOn(&b.addRunArtifact(compiled).step);
    }
}

fn linkPlatformLibs(mod: *std.Build.Module, os_tag: std.Target.Os.Tag) void {
    if (os_tag == .windows) {
        mod.linkSystemLibrary("ws2_32", .{});
        mod.linkSystemLibrary("kernel32", .{});
    } else if (os_tag == .linux) {
        mod.linkSystemLibrary("dl", .{});
    }
}
