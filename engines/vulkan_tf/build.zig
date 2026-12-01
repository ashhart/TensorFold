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
    b.step("check-exe", "Compile the actual executable without creating a Vulkan device").dependOn(&exe.step);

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
    b.installArtifact(lib);
    b.step("check-lib", "Compile the actual C library without creating a Vulkan device").dependOn(&lib.step);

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
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = tests_mod }));
    b.step("test", "Run host tests without creating a Vulkan device").dependOn(&tests.step);
    const regression_mod = b.createModule(.{ .root_source_file = b.path("src/inkling2_request_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(regression_mod, target.result.os.tag);
    const regression = b.addRunArtifact(b.addTest(.{ .root_module = regression_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-inkling2-effort-host", "Inkling request effort formatting and precedence without a Vulkan device").dependOn(&regression.step);
    const cache_mod = b.createModule(.{ .root_source_file = b.path("src/pack_cache_placement_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(cache_mod, target.result.os.tag);
    const cache_run = b.addRunArtifact(b.addTest(.{ .root_module = cache_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-pack-cache-placement-host", "Valid warm cache placement errors do not request a repack").dependOn(&cache_run.step);
    const memory_mod = b.createModule(.{ .root_source_file = b.path("src/inkling2_memory_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(memory_mod, target.result.os.tag);
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-inkling2-memory-host", "Inkling load budget, warm cache, KV transaction, OOM response and effort checks without a Vulkan device").dependOn(&memory_run.step);
}

fn linkPlatformLibs(mod: *std.Build.Module, os_tag: std.Target.Os.Tag) void {
    if (os_tag == .windows) {
        mod.linkSystemLibrary("ws2_32", .{});
        mod.linkSystemLibrary("kernel32", .{});
    } else if (os_tag == .linux) {
        mod.linkSystemLibrary("dl", .{});
    }
}
