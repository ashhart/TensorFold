//! The Metal calls metal_mv.zig's loader makes: pipelines live in std.testing.allocator, and one asked for fails.
const std = @import("std");

pub var libraries: usize = 0;
pub var made: usize = 0;
pub var fail_at: ?usize = null;

pub const Device = struct {};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        libraries += 1;
        return .{};
    }

    pub fn deinit(_: Library) void {
        libraries -= 1;
    }
};

pub const Pipeline = struct {
    live: *u8,

    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        if (fail_at) |k| {
            if (k == made) return error.PipelineFailed;
        }
        made += 1;
        return .{ .live = try std.testing.allocator.create(u8) };
    }

    pub fn deinit(p: Pipeline) void {
        std.testing.allocator.destroy(p.live);
    }
};
