//! Process-backed cluster command runner with native Linux NVIDIA discovery.
const std = @import("std");
const platform = @import("sys");
const launch = @import("launch.zig");
const probe = @import("probe.zig");
const Allocator = std.mem.Allocator;

/// Runs commands with std.process (ssh for remote hosts, /bin/sh for this one).
pub const System = struct {
    io: std.Io,

    pub fn runner(s: *System) launch.Runner {
        return .{ .ptr = s, .run = runFn, .local_nvidia = localNvidia };
    }

    fn localNvidia(a: Allocator) ?probe.Nvidia {
        const inv = platform.nvidia.discover(a) orelse return null;
        defer a.free(inv.devices);
        if (inv.init_error) |code| std.log.warn("local CUDA discovery failed (cuInit error {d})", .{code});
        if (inv.devices.len == 0) return .{};
        const gpu = &inv.devices[0];
        return .{ .name = .of(gpu.name()), .memory = gpu.total orelse 0, .free = gpu.free orelse 0 };
    }

    fn runFn(ptr: *anyopaque, a: Allocator, _: []const u8, argv: []const []const u8) anyerror!launch.Output {
        const s: *System = @ptrCast(@alignCast(ptr));
        const res = try std.process.run(a, s.io, .{ .argv = argv, .stdout_limit = .limited(64 << 20), .stderr_limit = .limited(1 << 20) });
        const code: u8 = switch (res.term) {
            .exited => |c| c,
            else => 255,
        };
        return .{ .code = code, .stdout = res.stdout };
    }
};
