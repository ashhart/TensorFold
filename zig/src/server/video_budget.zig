//! A child allocator capped at the video store's byte budget for one in-progress clip.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Budget = struct {
    child: Allocator,
    limit: usize,
    used: usize = 0,
    exceeded: bool = false,

    pub fn allocator(b: *Budget) Allocator {
        return .{ .ptr = b, .vtable = &vtable };
    }

    fn cast(ctx: *anyopaque) *Budget {
        return @ptrCast(@alignCast(ctx));
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const b = cast(ctx);
        if (len > b.limit - @min(b.used, b.limit)) {
            b.exceeded = true;
            return null;
        }
        const p = b.child.vtable.alloc(b.child.ptr, len, alignment, ret_addr) orelse return null;
        b.used += len;
        return p;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const b = cast(ctx);
        if (new_len > memory.len and new_len - memory.len > b.limit - @min(b.used, b.limit)) {
            b.exceeded = true;
            return false;
        }
        if (!b.child.vtable.resize(b.child.ptr, memory, alignment, new_len, ret_addr)) return false;
        b.used = b.used - memory.len + new_len;
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const b = cast(ctx);
        if (new_len > memory.len and new_len - memory.len > b.limit - @min(b.used, b.limit)) {
            b.exceeded = true;
            return null;
        }
        const p = b.child.vtable.remap(b.child.ptr, memory, alignment, new_len, ret_addr) orelse return null;
        b.used = b.used - memory.len + new_len;
        return p;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const b = cast(ctx);
        b.child.vtable.free(b.child.ptr, memory, alignment, ret_addr);
        b.used -= memory.len;
    }

    const vtable: Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
};
