//! Recording objects own real host bytes; dispatch records ABI calls without executing Metal arithmetic.
const std = @import("std");
pub var allocations: usize = 0;
pub var live: usize = 0;
pub var pipelines: usize = 0;
pub var dispatches: usize = 0;
pub var encoders: usize = 0;
pub var fail_at: ?usize = null;
pub const ResourceOptions = struct {
    pub const shared: u32 = 0;
    pub const untracked: u32 = 0;
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Size = struct {
    width: usize,
    height: usize,
    depth: usize,
    pub fn of(x: usize, y: usize, z: usize) @This() {
        return .{ .width = x, .height = y, .depth = z };
    }
};
pub const Buffer = struct {
    id: *anyopaque,
    bytes: []align(16) u8,
    pub fn contents(b: @This()) [*]u8 {
        return b.bytes.ptr;
    }
    pub fn slice(b: @This(), comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.bytes.ptr)))[0..n];
    }
    pub fn length(b: @This()) usize {
        return b.bytes.len;
    }
    pub fn deinit(b: @This()) void {
        std.testing.allocator.free(b.bytes);
        live -= 1;
    }
};
pub const Device = struct {
    tensor: bool = true,
    pub fn tensorUnits(d: @This()) bool {
        return d.tensor;
    }
    pub fn buffer(_: @This(), n: usize, _: u32) !Buffer {
        const at = allocations;
        allocations += 1;
        if (fail_at == at) return error.PlantedAllocation;
        const bytes = try std.testing.allocator.alignedAlloc(u8, .@"16", n);
        @memset(bytes, 0);
        live += 1;
        return .{ .id = @ptrCast(bytes.ptr), .bytes = bytes };
    }
};
pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !@This() {
        return .{};
    }
    pub fn deinit(_: @This()) void {}
};
pub const Pipeline = struct {
    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !@This() {
        pipelines += 1;
        return .{};
    }
    pub fn deinit(_: @This()) void {
        pipelines -= 1;
    }
};
pub const ComputeEncoder = struct {
    pub fn setPipeline(_: @This(), _: Pipeline) void {}
    pub fn setBuffer(_: @This(), _: Buffer, _: usize, _: usize) void {}
    pub fn setValue(_: @This(), _: anytype, _: usize) void {}
    pub fn dispatchGroups(_: @This(), _: Size, _: Size) void {
        dispatches += 1;
    }
    pub fn barrier(_: @This()) void {}
};
