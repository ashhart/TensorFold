//! Rows a lookup will read from a mapped table, advised to the OS first (MADV_WILLNEED) so their page-ins overlap.
const std = @import("std");
const builtin = @import("builtin");

/// One run of whole pages, [lo, hi) as addresses.
pub const Range = struct { lo: usize, hi: usize };

/// The call that gives the advice over one range: madvise by default, a test's recorder in its place.
pub const Advise = struct {
    call: *const fn (ctx: ?*anyopaque, lo: usize, len: usize) void = willNeed,
    ctx: ?*anyopaque = null,
};

/// madvise(MADV_WILLNEED): the kernel may start reading the range in and returns; a failure is ignored (advice only).
pub fn willNeed(_: ?*anyopaque, lo: usize, len: usize) void {
    if (comptime builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.WILLNEED);
}

/// MADV_POPULATE_READ (Linux 5.14+): map the pages read now; Zig's table stops at COLD.
pub const populate_read: u32 = 22;

/// The pages of the rows a window will read: collected before the first read, then advised once each in address order.
pub const Ahead = struct {
    ranges: std.ArrayList(Range) = .empty,

    pub fn deinit(h: *Ahead, a: std.mem.Allocator) void {
        h.ranges.deinit(a);
    }

    /// Adds the whole pages holding `row`, bytes of a mapped tensor.
    pub fn add(h: *Ahead, a: std.mem.Allocator, row: []const u8) !void {
        if (row.len == 0) return;
        const page = std.heap.pageSize();
        const at = @intFromPtr(row.ptr);
        try h.ranges.append(a, .{ .lo = std.mem.alignBackward(usize, at, page), .hi = std.mem.alignForward(usize, at + row.len, page) });
    }

    /// The added pages as sorted runs, overlapping and touching runs joined: every page once.
    pub fn merged(h: *Ahead) []const Range {
        const items = h.ranges.items;
        std.mem.sort(Range, items, {}, lower);
        var n: usize = 0;
        for (items) |r| {
            if (n > 0 and r.lo <= items[n - 1].hi) {
                items[n - 1].hi = @max(items[n - 1].hi, r.hi);
                continue;
            }
            items[n] = r;
            n += 1;
        }
        h.ranges.items.len = n;
        return h.ranges.items;
    }

    /// Advises every page added since the last send, then forgets them.
    pub fn send(h: *Ahead, advise: Advise) void {
        for (h.merged()) |r| advise.call(advise.ctx, r.lo, r.hi - r.lo);
        h.ranges.clearRetainingCapacity();
    }
};

pub fn lower(_: void, x: Range, y: Range) bool {
    return x.lo < y.lo;
}
