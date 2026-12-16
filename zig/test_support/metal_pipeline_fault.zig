//! Counted pipeline ownership with a failure at any library or pipeline acquisition.
const std = @import("std");
pub const Device = struct {};
pub const Buffer = struct {};
pub const ComputeEncoder = struct {};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub var fail_at: usize = std.math.maxInt(usize);
pub var calls: usize = 0;
pub var live: [24]bool = @splat(false);
pub var libraries: usize = 0;
pub var fail_library: bool = false;

pub fn reset(at: usize) void {
    fail_at = at;
    calls = 0;
    live = @splat(false);
    libraries = 0;
    fail_library = false;
}

pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        if (fail_library) return error.PlantedLibrary;
        libraries += 1;
        return .{};
    }
    pub fn deinit(_: Library) void {
        std.debug.assert(libraries == 1);
        libraries -= 1;
    }
};

pub const Pipeline = struct {
    index: usize,
    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const at = calls;
        calls += 1;
        if (at == fail_at) return error.PlantedPipeline;
        std.debug.assert(!live[at]);
        live[at] = true;
        return .{ .index = at };
    }
    pub fn deinit(p: Pipeline) void {
        std.debug.assert(live[p.index]);
        live[p.index] = false;
    }
};
