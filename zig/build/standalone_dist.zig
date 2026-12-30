//! Standalone engine archives share the native release's identity, asset pins and privacy boundary.
const std = @import("std");
const vulkan = @import("vulkan.zig");
const paths = @import("cuda_release_paths.zig");

pub fn targets(b: *std.Build, version: ?[]const u8) void {
    const privacy = paths.checker(b);
    const tests = b.addSystemCommand(&.{"python3"});
    tests.addFileArg(b.path("tools/release/test_standalone.py"));
    tests.addPrefixedFileArg("--path-checker=", privacy.getEmittedBin());
    tests.addArg("-v");
    const identity_options = b.addOptions();
    identity_options.addOption([]const u8, "version", "1.3.10");
    identity_options.addOption([]const u8, "engine", "vulkan_tf");
    const identity = b.addExecutable(.{ .name = "standalone-version-fixture", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/standalone_release_main.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "release_options", .module = identity_options.createModule() }, .{ .name = "application", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/standalone_release_app.zig"), .target = b.graph.host }) } },
    }) });
    identity.step.dependOn(&privacy.step);
    tests.addPrefixedFileArg("--version-fixture=", identity.getEmittedBin());
    tests.has_side_effects = true;
    b.step("test-dist-standalone", "Host archive, tokenizer pin, reproducibility and qualification controls").dependOn(&tests.step);
    const windows = b.step("dist-vulkan-tf-windows", "Build and package ReleaseFast x86_64-windows-gnu Vulkan with Qwen4 Ultra");
    const mac = b.step("dist-mlx-tf", "Package the qualified Qwen4-enabled mlx_tf macOS arm64 executable");
    const windows_check = b.step("qualify-vulkan-tf-windows", "Extract and execute the Windows archive's version/help on Windows");
    const mac_check = b.step("qualify-mlx-tf", "Extract and execute the macOS archive's version/help on macOS");
    const tokenizer = b.option([]const u8, "standalone-qwen4-tokenizer", "Directory of the four pinned Qwen4 Ultra release tokenizer assets");
    const images = b.option([]const u8, "dist-vulkan-shaders", "Qualified #6333 Qwen4 Vulkan 1.2 SPIR-V directory");
    const include = b.option([]const u8, "dist-vulkan-include", "Vulkan SDK include root for the standalone Windows cross build");
    const mlx_binary = b.option([]const u8, "dist-mlx-tf-binary", "Qualified Qwen4-enabled macOS arm64 mlx_tf executable");
    if (version == null or tokenizer == null) {
        for ([_]*std.Build.Step{ windows, mac }) |step| step.dependOn(&b.addFail("standalone release requires -Dversion=MAJOR.MINOR.PATCH and -Dstandalone-qwen4-tokenizer=DIR").step);
        windows_check.dependOn(windows);
        mac_check.dependOn(mac);
        return;
    }
    if (images) |directory| {
        const target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu });
        const runtime = vulkan.module(b, target, .ReleaseFast, .{ .include = include, .glslang = null, .stage1_root = null, .contract_root = null });
        const app = @import("standalone_vulkan.zig").module(b, target, .ReleaseFast, runtime, @import("qwen4_shaders.zig").module(b, directory, null));
        const options = b.addOptions();
        options.addOption([]const u8, "version", version.?);
        options.addOption([]const u8, "engine", "vulkan_tf");
        const entry = b.createModule(.{ .root_source_file = b.path("zig/standalone_release_main.zig"), .target = target, .optimize = .ReleaseFast, .link_libc = true, .strip = true, .imports = &.{ .{ .name = "application", .module = app }, .{ .name = "release_options", .module = options.createModule() } } });
        const exe = b.addExecutable(.{ .name = "vulkan_tf", .root_module = entry });
        archive(b, windows, windows_check, privacy, exe.getEmittedBin(), version.?, tokenizer.?, "windows-x86_64-vulkan", ".zip");
    } else {
        windows.dependOn(&b.addFail("Windows Vulkan release requires -Ddist-vulkan-shaders=DIR with qualified #6333 SPIR-V images").step);
        windows_check.dependOn(windows);
    }
    if (mlx_binary) |file| {
        archive(b, mac, mac_check, privacy, b.graph.cwdRelativePath(file), version.?, tokenizer.?, "macos-arm64-mlx_tf", ".tar.gz");
    } else {
        mac.dependOn(&b.addFail("mlx_tf release requires -Ddist-mlx-tf-binary=PATH to a qualified Qwen4-enabled arm64 mlx_tf executable").step);
        mac_check.dependOn(mac);
    }
}

fn archive(b: *std.Build, step: *std.Build.Step, qualify: *std.Build.Step, checker: *std.Build.Step.Compile, binary: std.Build.LazyPath, version: []const u8, tokenizer: []const u8, platform: []const u8, extension: []const u8) void {
    const pack = b.addSystemCommand(&.{"python3"});
    pack.addFileArg(b.path("tools/release/standalone.py"));
    pack.addArgs(&.{ "package", "--version", version, "--platform", platform, "--binary" });
    pack.addFileArg(binary);
    pack.addArg("--source");
    pack.addDirectoryArg(b.path("."));
    pack.addArg("--tokenizer");
    pack.addDirectoryArg(b.graph.cwdRelativePath(tokenizer));
    pack.addPrefixedFileArg("--path-checker=", checker.getEmittedBin());
    pack.addArg(b.fmt("--build-root={s}", .{paths.absoluteRoot(b)}));
    pack.addArg("--output");
    const output = pack.addOutputDirectoryArg("archives");
    step.dependOn(&b.addInstallDirectory(.{ .source_dir = output, .install_dir = .prefix, .install_subdir = "dist" }).step);
    const check = b.addSystemCommand(&.{"python3"});
    check.addFileArg(b.path("tools/release/standalone.py"));
    check.addArgs(&.{ "qualify", "--version", version, "--platform", platform, "--archive" });
    check.addFileArg(output.path(b, b.fmt("tensorfold-{s}-{s}{s}", .{ version, platform, extension })));
    check.has_side_effects = true;
    qualify.dependOn(&check.step);
    qualify.dependOn(step);
}
