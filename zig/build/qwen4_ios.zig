//! Qwen4 iOS object check (`compile-qwen4-ios`) and static C ABI libraries (`qwen4-ios`, `qwen4-macos-lib`).
const std = @import("std");
const metal_build = @import("metal_targets.zig");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const ios_sdk = b.option([]const u8, "ios-sdk", "Path to iPhoneOS.sdk for aarch64-ios static library builds");

    // 1. Upstream object-only check (no Apple SDK link inputs and no packed shaders).
    {
        const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .os_version_min = .{ .semver = .{ .major = 17, .minor = 0, .patch = 0 } } });
        const m = metal_build.metalEngineModules(b, target, .ReleaseFast, draft_ids);
        m.metal.frameworks.clearRetainingCapacity();
        m.metal.link_objects.clearRetainingCapacity();
        m.sources.addImport("nemotron_packed_metallib", metal_build.embedded(b, b.addWriteFiles().add("qwen4-ios-no-shaders.metallib", ""), "nemotron_packed.metallib"));
        const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_ios_compile.zig"), .target = target, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = m.metal }, .{ .name = "tensorfold", .module = m.engine } } });
        @import("qwen4.zig").metalNative(b, target, root);
        const object = b.addObject(.{ .name = "qwen4-ios", .root_module = root });
        const install = b.addInstallArtifact(object, .{ .dest_dir = .{ .override = .{ .custom = "ios" } } });
        b.step("compile-qwen4-ios", "Compile the Qwen4 Metal engine for aarch64-ios as an object, without linking or shaders").dependOn(&install.step);
    }

    // 2. iOS / iPadOS arm64 static C library (libtensorfold_qwen4_ios.a).
    {
        const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .os_version_min = .{ .semver = .{ .major = 18, .minor = 0, .patch = 0 } } });
        const lib = buildStaticLib(b, "tensorfold_qwen4_ios", target, optimize, draft_ids, ios_sdk);
        const install = b.addInstallArtifact(lib, .{});
        b.step("qwen4-ios", "Build libtensorfold_qwen4_ios.a (aarch64-ios) for Xcode / SwiftUI").dependOn(&install.step);
    }

    // 3. macOS host static library for local C ABI verification.
    {
        const lib = buildStaticLib(b, "tensorfold_qwen4_macos", b.graph.host, optimize, draft_ids, null);
        const install = b.addInstallArtifact(lib, .{});
        b.step("qwen4-macos-lib", "Build libtensorfold_qwen4_macos.a (macOS host) for testing the iOS C ABI locally").dependOn(&install.step);
    }
}

fn buildStaticLib(
    b: *std.Build,
    name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    draft_ids: *std.Build.Module,
    sdk: ?[]const u8,
) *std.Build.Step.Compile {
    const m = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    m.metal.frameworks.clearRetainingCapacity();
    m.metal.link_objects.clearRetainingCapacity();
    m.sources.addImport("nemotron_packed_metallib", metal_build.embedded(b, b.addWriteFiles().add("qwen4-ios-no-shaders.metallib", ""), "nemotron_packed.metallib"));
    const tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/ios/qwen4_c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = m.metal },
            .{ .name = "tensorfold", .module = m.engine },
            .{ .name = "lanes", .module = m.lanes },
            .{ .name = "tokenizer", .module = tok },
        },
    });
    @import("qwen4.zig").metalNative(b, target, root);
    if (sdk) |s| {
        const fw = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "System/Library/Frameworks" }));
        const lib_dir = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "usr/lib" }));
        const inc_dir = b.graph.cwdRelativePath(b.pathJoin(&.{ s, "usr/include" }));
        for ([_]*std.Build.Module{ m.metal, m.engine, m.lanes, tok, root, root.import_table.get("qwen4").? }) |mod| {
            mod.addSystemFrameworkPath(fw);
            mod.addLibraryPath(lib_dir);
            mod.addSystemIncludePath(inc_dir);
        }
    }
    const lib = b.addLibrary(.{ .name = name, .linkage = .static, .root_module = root });
    lib.bundle_compiler_rt = true;
    return lib;
}
