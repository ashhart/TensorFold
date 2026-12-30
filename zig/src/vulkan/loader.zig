//! The Vulkan loader library's file name on each system: std only, so one host test covers every target.
const std = @import("std");

/// Android ships the loader without a version suffix; other Linux systems by its soname.
pub fn name(os: std.Target.Os.Tag, abi: std.Target.Abi) []const u8 {
    return switch (os) {
        .windows => "vulkan-1.dll",
        .macos => "libvulkan.1.dylib",
        else => if (abi.isAndroid()) "libvulkan.so" else "libvulkan.so.1",
    };
}

test "vulkan loader: only Android drops the version suffix" {
    const cases = .{
        .{ .linux, .android, "libvulkan.so" },  .{ .linux, .androideabi, "libvulkan.so" },
        .{ .linux, .gnu, "libvulkan.so.1" },    .{ .linux, .musl, "libvulkan.so.1" },
        .{ .freebsd, .none, "libvulkan.so.1" }, .{ .windows, .gnu, "vulkan-1.dll" },
        .{ .windows, .msvc, "vulkan-1.dll" },   .{ .macos, .none, "libvulkan.1.dylib" },
    };
    inline for (cases) |c| try std.testing.expectEqualStrings(c[2], name(c[0], c[1]));
}

test "vulkan loader: the runtime opens the target's own name" {
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("runtime.zig"), "return openPath(loader.name(builtin.os.tag, builtin.abi));") != null);
}
