//! Counts calls to the buffer API used by the real zero-copy TFQ3 loaders, without a Metal device.
const std = @import("std");
pub var allocations: usize = 0;
pub const ResourceOptions = struct {
    pub const shared = 0;
    pub const untracked = 0;
};
pub const Device = struct {
    pub fn bufferNoCopy(_: @This(), p: *anyopaque, n: usize, _: usize) !Buffer {
        allocations += 1;
        return .{ .id = p, .len = n };
    }
    pub fn buffer(_: @This(), _: usize, _: usize) !Buffer {
        allocations += 1;
        return error.UnexpectedCopy;
    }
};
pub const Buffer = struct {
    id: *anyopaque,
    len: usize = 0,
    pub fn deinit(_: @This()) void {}
    pub fn contents(b: @This()) [*]u8 {
        return @ptrCast(b.id);
    }
};
pub const Pipeline = struct {};
pub const ComputeEncoder = struct {};
pub const Size = struct { width: usize, height: usize = 1, depth: usize = 1 };
