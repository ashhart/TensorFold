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
    const test_step = b.step("test", "Run host tests without creating a Vulkan device");
    inline for (.{
        .{ "src/inkling2_request_test.zig", "test-inkling2-effort-host", "Inkling 2 request effort formatting and precedence without a Vulkan device" },
        .{ "src/pack_cache_placement_test.zig", "test-pack-cache-placement-host", "A valid warm cache the device cannot place fails the load, never re-packs" },
        .{ "src/inkling2_memory_test.zig", "test-inkling2-memory-host", "Inkling 2 load count, driver budget, OOM reply, KV growth and cache placement" },
    }) |t| {
        const mod = b.createModule(.{ .root_source_file = b.path(t[0]), .target = target, .optimize = optimize, .link_libc = true });
        linkPlatformLibs(mod, target.result.os.tag);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
        b.step(t[1], t[2]).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    test_step.dependOn(&tests.step);
    // Ergo and TFQ unit tests: their own roots, no Vulkan device either.
    const ergo_test_roots = [_][]const u8{ "src/tfq5.zig", "src/kernels_tfq5.zig", "src/kernels_ergo.zig", "src/ergo.zig" };
    for (ergo_test_roots) |root| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(root),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        linkPlatformLibs(test_mod, target.result.os.tag);
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = test_mod })).step);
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
