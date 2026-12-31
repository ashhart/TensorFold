//! `compile-qwen4-android`: the standalone Qwen4 Vulkan program and the backend's tests linked for aarch64 Android.
const std = @import("std");
const vulkan_build = @import("vulkan.zig");

const api = 28;

/// Compiles and links, never installs or runs. Without a shader folder or glslang the images are empty.
pub fn steps(b: *std.Build, optimize: std.builtin.Optimize, o: vulkan_build.Options) void {
    const ndk = b.option([]const u8, "android-ndk", "Android NDK root for compile-qwen4-android");
    const step = b.step("compile-qwen4-android", "Compile and link the standalone Qwen4 Vulkan program for aarch64 Android, without installing or running it");
    const host = switch (b.graph.host.result.os.tag) {
        .macos => "darwin-x86_64", // the NDK's name on Apple silicon too
        .windows => "windows-x86_64",
        else => "linux-x86_64",
    };
    const usr = b.pathJoin(&.{ ndk orelse "", "toolchains", "llvm", "prebuilt", host, "sysroot", "usr" });
    const include = b.pathJoin(&.{ usr, "include" });
    const crt = b.pathJoin(&.{ usr, "lib", "aarch64-linux-android", b.fmt("{d}", .{api}) });
    const found = if (std.Io.Dir.cwd().access(b.graph.io, b.pathJoin(&.{ crt, "libc.so" }), .{})) |_| true else |_| false;
    if (ndk == null or !found) {
        step.dependOn(&b.addFail(b.fmt("AndroidNdkMissing: compile-qwen4-android requires -Dandroid-ndk=DIR, an NDK root with API {d} libraries; given: {s}", .{ api, ndk orelse "nothing" })).step);
        return;
    }
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .android, .android_api_level = api });
    const vulkan = vulkan_build.module(b, target, optimize, .{ .include = include, .glslang = null, .stage1_root = null, .contract_root = null });
    // The test program's root: runtime.zig and sys.zig call dlopen, which is in Bionic's libdl.
    vulkan.addLibraryPath(.{ .cwd_relative = crt });
    vulkan.linkSystemLibrary("dl", .{});
    const program = @import("standalone_vulkan.zig").module(b, target, optimize, vulkan, @import("qwen4_shaders.zig").module(b, o.qwen4_ultra_shaders, o.glslang));
    program.addLibraryPath(.{ .cwd_relative = crt });
    const libc = b.addWriteFiles().add("android-libc.txt", b.fmt(
        \\include_dir={s}
        \\sys_include_dir={s}
        \\crt_dir={s}
        \\cc_dir={s}
        \\msvc_lib_dir=
        \\kernel32_lib_dir=
        \\darwin_sdk_dir=
        \\
    , .{ include, b.pathJoin(&.{ include, "aarch64-linux-android" }), crt, crt }));
    for ([_]*std.Build.Step.Compile{ b.addExecutable(.{ .name = "vulkan_tf", .root_module = program }), b.addTest(.{ .root_module = vulkan }) }) |compile| {
        compile.setLibCFile(libc);
        _ = compile.getEmittedBin(); // without it Zig checks the code and skips the link
        step.dependOn(&compile.step);
    }
}
