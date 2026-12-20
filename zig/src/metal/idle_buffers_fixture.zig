//! Recorded shared allocations exercise the production idle inventory without a Metal device.
const std = @import("std");
pub const State = struct {
    held: usize = 0,
    calls: usize = 0,
    fail_at: usize = 0,
    joins: usize = 0,
    leaves: usize = 0,
    pub fn follow(s: *State) ResidencySet.Follow {
        return .{ .ctx = s, .join = join, .leave = leave };
    }
    fn join(ctx: *anyopaque, _: Buffer) void {
        const s: *State = @ptrCast(@alignCast(ctx));
        s.joins += 1;
    }
    fn leave(ctx: *anyopaque, _: Buffer) void {
        const s: *State = @ptrCast(@alignCast(ctx));
        s.leaves += 1;
    }
};
pub const Buffer = struct {
    owner: *State,
    bytes: []align(16) u8,
    pub fn length(b: Buffer) usize {
        return b.bytes.len;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return b.bytes.ptr;
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.bytes.ptr)))[0..n];
    }
    pub fn deinit(b: Buffer) void {
        b.owner.held -= b.bytes.len;
        std.testing.allocator.free(b.bytes);
    }
};
pub const Device = struct {
    owner: *State,
    pub fn buffer(d: Device, n: usize, _: usize) !Buffer {
        d.owner.calls += 1;
        if (d.owner.calls == d.owner.fail_at) return error.PlantedAllocation;
        const bytes = try std.testing.allocator.alignedAlloc(u8, .@"16", n);
        @memset(bytes, 0);
        d.owner.held += n;
        return .{ .owner = d.owner, .bytes = bytes };
    }
};
pub const ResourceOptions = struct {
    pub const shared = 1;
    pub const untracked = 2;
};
pub const ResidencySet = struct {
    pub const Follow = struct { ctx: *anyopaque, join: *const fn (*anyopaque, Buffer) void, leave: *const fn (*anyopaque, Buffer) void };
};
