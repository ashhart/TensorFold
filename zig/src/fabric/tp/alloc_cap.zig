//! An allocator for tests that refuses past a byte cap and records that it did (the link tests' allocation limit).
const std = @import("std");

pub const Cap = struct {
    left: usize,
    over: bool = false,

    pub fn allocator(c: *Cap) std.mem.Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const c: *Cap = @ptrCast(@alignCast(ctx));
        if (len > c.left) {
            c.over = true;
            return null;
        }
        c.left -= len;
        return std.testing.allocator.rawAlloc(len, al, ra);
    }

    fn resize(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, len: usize, ra: usize) bool {
        const c: *Cap = @ptrCast(@alignCast(ctx));
        if (len > m.len and len - m.len > c.left) {
            c.over = true;
            return false;
        }
        if (!std.testing.allocator.rawResize(m, al, len, ra)) return false;
        c.left = c.left + m.len - len;
        return true;
    }

    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }

    fn free(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, ra: usize) void {
        const c: *Cap = @ptrCast(@alignCast(ctx));
        c.left += m.len;
        std.testing.allocator.rawFree(m, al, ra);
    }
};
