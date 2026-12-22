const std = @import("std");
const pages = @import("kv_pages.zig");
const cache = @import("cache.zig");
const Shared = pages.Shared;
const Slot = pages.Slot;
const Mapper = pages.Mapper;
const pagesFor = pages.pagesFor;
const none = std.math.maxInt(u32);

const Record = struct {
    mapped: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    next: u64 = 1 << 40,
    quiesced: usize = 0,
    flushed: usize = 0,
    /// Next clear fails once; `fail_clear_at` fails 1-based clear; `flush_fails` fails that many flushes.
    fail_clear: bool = false,
    fail_clear_at: usize = 0,
    clears: usize = 0,
    flush_fails: usize = 0,
    trace: std.ArrayList(u8) = .empty,

    fn log(r: *Record, tag: u8) void {
        r.trace.append(std.testing.allocator, tag) catch @panic("record trace oom");
    }

    fn of(ctx: *anyopaque) *Record {
        return @ptrCast(@alignCast(ctx));
    }
    fn reserve(ctx: *anyopaque, bytes: usize) anyerror!u64 {
        const r = of(ctx);
        defer r.next += bytes;
        return r.next;
    }
    fn free(_: *anyopaque, _: u64, _: usize) anyerror!void {}
    fn map(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const r = of(ctx);
        r.log('M');
        if (r.mapped.contains(at)) return error.MappedTwice;
        try r.mapped.put(std.testing.allocator, at, id);
    }
    fn clear(ctx: *anyopaque, _: u64) anyerror!void {
        const r = of(ctx);
        r.clears += 1;
        r.log('C');
        if (r.fail_clear) {
            r.fail_clear = false;
            return error.ClearFailed;
        }
        if (r.fail_clear_at != 0 and r.clears == r.fail_clear_at) {
            r.fail_clear_at = 0;
            return error.ClearFailed;
        }
    }
    fn unmap(ctx: *anyopaque, at: u64) anyerror!void {
        const r = of(ctx);
        r.log('U');
        if (!r.mapped.remove(at)) @panic("unmapped a page never mapped");
    }
    fn quiesce(ctx: *anyopaque) anyerror!void {
        const r = of(ctx);
        r.quiesced += 1;
        r.log('Q');
    }
    fn flush(ctx: *anyopaque) bool {
        const r = of(ctx);
        r.flushed += 1;
        if (r.flush_fails == 0) return true;
        r.flush_fails -= 1;
        return false;
    }
    fn mapper(r: *Record) Mapper {
        return .{ .ctx = r, .reserve = reserve, .free = free, .map = map, .clear = clear, .unmap = unmap, .quiesce = quiesce, .flush = flush };
    }
};

/// Two sparse layers of two KV heads, 64-byte pages: a K head's 32 positions a page, raw 16, pooled 128.
fn testLayout() cache.Layout {
    return .{
        .sparse = 2,
        .linear = 1,
        .act = 2,
        .cap = 256,
        .kv_bytes = 2 * 256 * 1 * 2,
        .raw_bytes = 256 * 2 * 2,
        .pooled_bytes = (256 / 4 + 1) * 2 * 2,
        .conv_bytes = 48,
        .state_bytes = 64,
        .tail_rows = 2,
        .tail_bytes = 16,
        .kv_heads = 2,
        .head_dim = 1,
        .index_dim = 2,
        .ratio = 4,
    };
}

test "a slot maps its fixed runs at once and a growing run's pages as positions reach them" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    const fixed = pagesFor(l, 0, 64);
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expect(pagesFor(l, 1, 64) > fixed and pagesFor(l, l.cap, 64) * 64 >= l.bytes());
    for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 100, 255, 256 }) |len| {
        const before = rec.mapped.count();
        const want = slot.need(len);
        try slot.cover(len);
        try std.testing.expectEqual(before + want, rec.mapped.count());
        try std.testing.expectEqual(pagesFor(l, len, 64), rec.mapped.count());
        try std.testing.expect(slot.covered >= len and slot.need(len) == 0);
    }
    const settled = rec.quiesced;
    const flushed = rec.flushed;
    slot.release();
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expectEqual(settled + 1, rec.quiesced);
    try std.testing.expectEqual(flushed + 1, rec.flushed);
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

test "a stream waits (LaneMemory) for the pages its reply needs until another stream's go back" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try Shared.init(std.testing.allocator, 2 * fixed + full + full / 2, 64, rec.mapper());
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 40);
    try std.testing.expectEqual(pagesFor(l, 40, 64), rec.mapped.count() - fixed);
    try std.testing.expectError(error.LaneMemory, b.admit(l.cap, 40));
    try b.admit(64, 40); // a short reply still fits beside it
    b.release();
    s.most = 1;
    try std.testing.expectError(error.KvPoolTooSmall, b.admit(l.cap, 1));
    s.most = s.pool.total() - 2 * fixed;
    a.release();
    try b.admit(l.cap, 200);
    try std.testing.expectEqual(2 * fixed + growPages(l, 200), rec.mapped.count());
    b.release();
    try std.testing.expectEqual(s.pool.total() - 2 * fixed, s.pool.available());
}

/// Every live mapping is one of the slot's pages at the id it took, and every page it holds is mapped.
fn owned(slot: *const Slot, rec: *const Record) !void {
    var n: usize = 0;
    for (slot.ids, 0..) |id, p| if (id != none) {
        try std.testing.expectEqual(@as(?u32, id), rec.mapped.get(slot.base + p * slot.shared.page));
        n += 1;
    };
    try std.testing.expectEqual(n, rec.mapped.count());
}

test "a page whose clear fails is unmapped before the error and maps again only after a flush" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 16);
    rec.fail_clear = true;
    try std.testing.expectError(error.ClearFailed, slot.cover(100));
    try owned(slot, &rec);
    try std.testing.expect(s.pending and slot.covered < 100);
    const flushed = rec.flushed;
    try slot.cover(100);
    try std.testing.expectEqual(flushed + 2, rec.flushed);
    try owned(slot, &rec);
    try std.testing.expect(!s.pending and slot.covered >= 100);
    slot.release();
    try std.testing.expectEqual(s.pool.total() - pagesFor(l, 0, 64), s.pool.available());
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

test "after a failed flush no page maps anywhere until a flush succeeds" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 100);
    rec.flush_fails = 2;
    slot.release();
    try std.testing.expect(s.pending);
    try std.testing.expectEqual(pagesFor(l, 0, 64), rec.mapped.count());
    try std.testing.expectError(error.KvFlush, slot.admit(l.cap, 100));
    try std.testing.expectEqual(pagesFor(l, 0, 64), rec.mapped.count());
    try owned(slot, &rec);
    try slot.admit(l.cap, 100);
    try std.testing.expect(!s.pending and slot.covered >= 100);
    try owned(slot, &rec);
    slot.release();
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

fn growPages(l: cache.Layout, len: usize) usize {
    return pagesFor(l, len, 64) - pagesFor(l, 0, 64);
}

test "the served layout: 10 sparse layers' 262208 positions on 2 MiB pages" {
    const l: cache.Layout = .{
        .sparse = 10,
        .linear = 30,
        .act = 2,
        .cap = 262208,
        .kv_bytes = 2 * 262208 * 256 * 2,
        .raw_bytes = 262208 * 128 * 2,
        .pooled_bytes = (262208 / 4 + 1) * 128 * 2,
        .conv_bytes = 3 * 8192 * 4,
        .state_bytes = 32 * 128 * 128 * 4,
        .tail_rows = 6,
        .tail_bytes = 6 * 4096 * 2,
        .kv_heads = 2,
        .head_dim = 256,
        .index_dim = 128,
        .ratio = 4,
    };
    const page = 2 << 20;
    const full = pagesFor(l, l.cap, page);
    try std.testing.expect(full * page >= l.bytes() and full * page < l.bytes() + page);
    // a 4K-token stream: one or two pages for each K, V head, raw and pooled run, past the fixed ones
    const short = pagesFor(l, 4096, page) - pagesFor(l, 0, page);
    try std.testing.expect(short >= 10 * 6 and short <= 10 * 11);
    try std.testing.expect(pagesFor(l, 0, page) * page < 96 << 20);
}

test "a slot maps its fixed runs and quiesces around page-table updates before any async clear" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    try slot.admit(l.cap, 16);
    try slot.cover(100);
    slot.release();
    try slot.admit(l.cap, 100);
    slot.release();
    // Every map batch must begin on a quiesced device and finish every map before issuing clears.
    var clears_in_flight = false;
    var maps_open = false;
    var quiesced = false;
    for (rec.trace.items) |ev| switch (ev) {
        'Q' => {
            clears_in_flight = false;
            maps_open = false;
            quiesced = true;
        },
        'M' => {
            try std.testing.expect(!clears_in_flight);
            try std.testing.expect(quiesced or maps_open);
            maps_open = true;
            quiesced = false;
        },
        'C' => {
            try std.testing.expect(!maps_open);
            clears_in_flight = true;
            quiesced = false;
        },
        'U' => {
            try std.testing.expect(!clears_in_flight);
            quiesced = false;
        },
        else => unreachable,
    };
}

test "a page whose clear fails mid-batch retains cleared pages and unmaps remaining un-cleared pages" {
    const l = testLayout();
    var rec: Record = .{};
    defer {
        rec.mapped.deinit(std.testing.allocator);
        rec.trace.deinit(std.testing.allocator);
    }
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 16);
    const before = rec.mapped.count();
    rec.fail_clear_at = rec.clears + 3;
    try std.testing.expectError(error.ClearFailed, slot.cover(100));
    try owned(slot, &rec);
    try std.testing.expectEqual(before + 2, rec.mapped.count());
    try std.testing.expect(s.pending and slot.covered < 100);
    const flushed = rec.flushed;
    try slot.cover(100);
    try std.testing.expectEqual(flushed + 2, rec.flushed);
    try owned(slot, &rec);
    try std.testing.expect(!s.pending and slot.covered >= 100);
    slot.release();
    try std.testing.expectEqual(s.pool.total() - pagesFor(l, 0, 64), s.pool.available());
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}
