//! A cumulative cap on arena backing allocations, including arena overhead and spare capacity.
const std = @import("std");
const Budget = @This();

parent: std.mem.Allocator,
remaining: usize,
exhausted: bool = false,

pub fn create(parent: std.mem.Allocator, limit: usize) !*Budget {
    const b = try parent.create(Budget);
    b.* = .{ .parent = parent, .remaining = limit };
    return b;
}

pub fn destroy(b: *Budget) void {
    b.parent.destroy(b);
}

pub fn allocator(b: *Budget) std.mem.Allocator {
    return .{ .ptr = b, .vtable = &.{
        .alloc = alloc,
        .resize = std.mem.Allocator.noResize,
        .remap = std.mem.Allocator.noRemap,
        .free = free,
    } };
}

fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
    const b: *Budget = @ptrCast(@alignCast(ctx));
    if (len > b.remaining) {
        b.exhausted = true;
        return null;
    }
    const result = b.parent.rawAlloc(len, alignment, ra) orelse return null;
    b.remaining -= len;
    return result;
}

fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
    const b: *Budget = @ptrCast(@alignCast(ctx));
    b.parent.rawFree(memory, alignment, ra);
}
