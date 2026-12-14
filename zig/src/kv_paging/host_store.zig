//! Pinned host slots for cold KV pages: one page-locked buffer, raw page bytes only, slots handed out lowest first.
const std = @import("std");
const cuda = @import("cuda");

pub const Store = struct {
    gpa: std.mem.Allocator,
    buffer: ?cuda.HostBuffer,
    page_bytes: usize,
    free: std.ArrayList(u32), // free slot ids, the lowest last so it goes first
    count: usize,

    /// `pages` slots of `page_bytes` pinned through `d`; none (pages 0) allocates nothing.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, pages: usize, page_bytes: usize) !Store {
        var free: std.ArrayList(u32) = .empty;
        try free.ensureTotalCapacity(gpa, pages);
        errdefer free.deinit(gpa);
        var i = pages;
        while (i > 0) : (i -= 1) free.appendAssumeCapacity(@intCast(i - 1));
        const bytes = std.math.mul(usize, pages, page_bytes) catch return error.HostKvTooLarge;
        const buffer: ?cuda.HostBuffer = if (pages == 0) null else cuda.HostBuffer.alloc(d, bytes) catch return error.HostKvPinnedMemory;
        return .{ .gpa = gpa, .buffer = buffer, .page_bytes = page_bytes, .free = free, .count = pages };
    }

    /// The caller has proved no copy still reads or writes the buffer.
    pub fn deinit(s: *Store) void {
        if (s.buffer) |*b| b.free();
        s.free.deinit(s.gpa);
        s.* = undefined;
    }

    /// The slot list only: the pinned buffer stays allocated, for copies that may still use it, until exit.
    pub fn abandon(s: *Store) void {
        s.free.deinit(s.gpa);
        s.* = undefined;
    }

    /// A free slot, or HostKvFull: the pinned pool holds no more cold pages.
    pub fn take(s: *Store) error{HostKvFull}!u32 {
        return s.free.pop() orelse error.HostKvFull;
    }

    /// `slot` is free again; the caller has proved no copy still touches it, or that later copies follow in order.
    pub fn give(s: *Store, slot: u32) void {
        std.debug.assert(slot < s.count and s.free.items.len < s.count);
        s.free.appendAssumeCapacity(slot);
    }

    pub fn available(s: *const Store) usize {
        return s.free.items.len;
    }

    /// The pinned bytes of `slot`'s page.
    pub fn page(s: *const Store, slot: u32) []u8 {
        return s.buffer.?.bytes[@as(usize, slot) * s.page_bytes ..][0..s.page_bytes];
    }
};
