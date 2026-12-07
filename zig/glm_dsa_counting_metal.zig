//! Counting Metal stand-in for ownership tests: host memory for buffers, one planted failure, no device or shaders.
const std = @import("std");

/// Live objects by kind, and the creation (counted over every kind) that fails; null plants no failure.
pub const State = struct {
    buffers: usize = 0,
    pipelines: usize = 0,
    libraries: usize = 0,
    created: usize = 0,
    fail_at: ?usize = null,

    fn create(s: *State) !void {
        defer s.created += 1;
        if (s.fail_at) |at| if (s.created == at) return error.PlantedMetalFailure;
    }
};
pub var state: State = .{};

pub const ResourceOptions = struct {
    pub const shared: usize = 0;
    pub const private: usize = 32;
};
pub const Size = struct { width: usize = 1, height: usize = 1, depth: usize = 1 };
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub const objc = struct {
    pub const Pool = struct {
        pub fn push() Pool {
            return .{};
        }
        pub fn pop(_: Pool) void {}
    };
};

pub const Buffer = struct {
    mem: []u8,

    pub fn deinit(b: Buffer) void {
        std.testing.allocator.free(b.mem);
        state.buffers -= 1;
    }
    pub fn length(b: Buffer) usize {
        return b.mem.len;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return b.mem.ptr;
    }
};

pub const Device = struct {
    pub fn buffer(_: Device, bytes: usize, _: usize) !Buffer {
        try state.create();
        const mem = try std.testing.allocator.alloc(u8, bytes);
        state.buffers += 1;
        return .{ .mem = mem };
    }
};

pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        try state.create();
        state.libraries += 1;
        return .{};
    }
    pub fn deinit(_: Library) void {
        state.libraries -= 1;
    }
};

pub const Pipeline = struct {
    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        try state.create();
        state.pipelines += 1;
        return .{};
    }
    pub fn deinit(_: Pipeline) void {
        state.pipelines -= 1;
    }
};

pub const ComputeEncoder = struct {
    pub fn setPipeline(_: ComputeEncoder, _: Pipeline) void {}
    pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
    pub fn dispatchGroups(_: ComputeEncoder, _: Size, _: Size) void {}
    pub fn barrier(_: ComputeEncoder) void {}
    pub fn end(_: ComputeEncoder) void {}
};
pub const CommandBuffer = struct {
    pub fn compute(_: CommandBuffer, _: anytype) ComputeEncoder {
        return .{};
    }
    pub fn commit(_: CommandBuffer) void {}
    pub fn wait(_: CommandBuffer) void {}
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        return null;
    }
};
pub const Queue = struct {
    pub fn commandBuffer(_: Queue) CommandBuffer {
        return .{};
    }
};
