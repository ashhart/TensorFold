//! The hold's Metal side on a fake residency set: buffers leave and rejoin, addresses fixed, refusals reported.
const std = @import("std");
const idle = @import("metal/idle_hold.zig");
const hold = @import("core/idle_residency_hold.zig");
const t = std.testing;

/// A residency set that applies adds and removes at commit, with planted commits that drop them.
const FakeMetal = struct {
    pub const Buffer = struct {
        addr: u64,
        len: usize,
        pub fn gpuAddress(b: Buffer) u64 {
            return b.addr;
        }
        pub fn length(b: Buffer) usize {
            return b.len;
        }
    };
    const Book = struct {
        committed: std.ArrayList(u64) = .empty,
        pending: std.ArrayList(struct { add: bool, addr: u64, len: usize }) = .empty,
        bytes: u64 = 0,
        requests: usize = 0,
        drop_adds: bool = false,
        drop_removes: bool = false,
        /// Planted partial commit: at most this many adds land in one commit.
        keep_adds: ?usize = null,
    };
    pub const ResidencySet = struct {
        book: *Book,
        pub fn add(s: ResidencySet, b: Buffer) void {
            s.book.pending.append(t.allocator, .{ .add = true, .addr = b.addr, .len = b.len }) catch unreachable;
        }
        pub fn remove(s: ResidencySet, b: Buffer) void {
            s.book.pending.append(t.allocator, .{ .add = false, .addr = b.addr, .len = b.len }) catch unreachable;
        }
        pub fn commit(s: ResidencySet) void {
            defer s.book.pending.clearRetainingCapacity();
            var added: usize = 0;
            for (s.book.pending.items) |p| {
                const at = std.mem.indexOfScalar(u64, s.book.committed.items, p.addr);
                const room = added < (s.book.keep_adds orelse std.math.maxInt(usize));
                if (p.add and at == null and !s.book.drop_adds and room) {
                    s.book.committed.append(t.allocator, p.addr) catch unreachable;
                    s.book.bytes += p.len;
                    added += 1;
                } else if (!p.add and at != null and !s.book.drop_removes) {
                    _ = s.book.committed.swapRemove(at.?);
                    s.book.bytes -= p.len;
                }
            }
        }
        pub fn requestResidency(s: ResidencySet) void {
            s.book.requests += 1;
        }
        pub fn count(s: ResidencySet) usize {
            return s.book.committed.items.len;
        }
        pub fn allocatedSize(s: ResidencySet) u64 {
            return s.book.bytes;
        }
    };
};

const Sets = idle.SetsFor(FakeMetal);
const buffers = [_]FakeMetal.Buffer{ .{ .addr = 0x10_0000, .len = 4 << 20 }, .{ .addr = 0x90_0000, .len = 1 << 20 }, .{ .addr = 0xb0_0000, .len = 256 } };

test "metal idle hold: a set's buffers rejoin and leave its residency set at fixed addresses" {
    var book: FakeMetal.Book = .{};
    defer book.committed.deinit(t.allocator);
    defer book.pending.deinit(t.allocator);
    const set: Sets.Set = .{ .residency = .{ .book = &book }, .buffers = &buffers };
    const s: Sets = .{};
    const before = s.layout(set);
    for (0..3) |_| {
        try t.expect(s.resident(set));
        try t.expectEqual(buffers.len, book.committed.items.len);
        try t.expectEqual(@as(u64, (4 << 20) + (1 << 20) + 256), book.bytes);
        try t.expect(s.release(set));
        try t.expectEqual(@as(usize, 0), book.committed.items.len);
        try t.expectEqual(before, s.layout(set));
    }
    try t.expectEqual(@as(usize, 3), book.requests);
    book.drop_adds = true;
    try t.expect(!s.resident(set));
    book.drop_adds = false;
    try t.expect(s.resident(set));
    book.drop_removes = true;
    try t.expect(!s.release(set));
    book.drop_removes = false;
    try t.expect(s.release(set));
    var moved = buffers;
    moved[1].addr += 4096;
    try t.expect(s.layout(.{ .residency = set.residency, .buffers = &moved }) != before);
    var shorter = buffers;
    shorter[2].len -= 1;
    try t.expect(s.layout(.{ .residency = set.residency, .buffers = &shorter }) != before);
}

test "metal idle hold: the controller drives real residency-set adds and removes across a hold and a refused release" {
    var books: [2]FakeMetal.Book = .{ .{}, .{} };
    defer for (&books) |*b| {
        b.committed.deinit(t.allocator);
        b.pending.deinit(t.allocator);
    };
    var h = try hold.Hold(Sets).init(t.allocator, .{}, .{ .hold_ms = 1000, .watermark_bytes = 0 });
    defer h.deinit();
    for (&books, 0..) |*b, i| _ = try h.register(.{ .residency = .{ .book = b }, .buffers = buffers[i .. i + 2] }, 1 << 20);
    try t.expectError(error.DuplicateSet, h.register(.{ .residency = .{ .book = &books[1] }, .buffers = buffers[0..2] }, 1));
    const a = try h.acquire(0, 0);
    try t.expectEqual(@as(usize, 2), books[0].committed.items.len);
    try h.giveBack(a, 10);
    try h.tick(500, 1 << 40);
    try t.expectEqual(@as(usize, 2), books[0].committed.items.len); // held across the pause
    try h.giveBack(try h.acquire(0, 600), 610);
    try t.expectEqual(@as(usize, 1), h.stats.hits);
    books[0].drop_removes = true;
    try t.expectError(error.ReleaseFailed, h.tick(1610, 1 << 40));
    try t.expectEqual(hold.State.stuck, h.state(0));
    try t.expectEqual(@as(usize, 2), books[0].committed.items.len);
    books[0].drop_removes = false;
    try h.shutdown();
    try t.expectEqual(@as(usize, 0), books[0].committed.items.len);
    try t.expectEqual(@as(usize, 0), books[1].committed.items.len);
}

test "metal idle hold: a set naming one buffer twice is refused before any add, commit or residency request" {
    var book: FakeMetal.Book = .{};
    defer book.committed.deinit(t.allocator);
    defer book.pending.deinit(t.allocator);
    const s: Sets = .{};
    const twice = [_]FakeMetal.Buffer{ buffers[0], buffers[1], buffers[0] };
    try t.expect(!s.resident(.{ .residency = .{ .book = &book }, .buffers = &twice }));
    try t.expectEqual(@as(usize, 0), book.committed.items.len);
    try t.expectEqual(@as(usize, 0), book.pending.items.len);
    try t.expectEqual(@as(usize, 0), book.requests);
    try t.expect(s.resident(.{ .residency = .{ .book = &book }, .buffers = &buffers }));
    try t.expect(s.release(.{ .residency = .{ .book = &book }, .buffers = &buffers }));
}

test "metal idle hold: a partly committed cold request is removed again, or stays on the books until shutdown can" {
    var books: [2]FakeMetal.Book = .{ .{}, .{} };
    defer for (&books) |*b| {
        b.committed.deinit(t.allocator);
        b.pending.deinit(t.allocator);
    };
    var h = try hold.Hold(Sets).init(t.allocator, .{}, .{ .hold_ms = 1000, .watermark_bytes = 0 });
    defer h.deinit();
    const twice = [_]FakeMetal.Buffer{ buffers[2], buffers[2] };
    _ = try h.register(.{ .residency = .{ .book = &books[0] }, .buffers = &buffers }, 5 << 20);
    _ = try h.register(.{ .residency = .{ .book = &books[1] }, .buffers = &twice }, 512);
    try t.expectError(error.ResidentFailed, h.acquire(1, 0));
    try t.expectEqual(@as(usize, 0), books[1].committed.items.len);
    try t.expectEqual(hold.State.released, h.state(1));
    books[0].keep_adds = 1;
    try t.expectError(error.ResidentFailed, h.acquire(0, 0));
    try t.expectEqual(@as(usize, 0), books[0].committed.items.len); // removed again at once
    try t.expectEqual(hold.State.released, h.state(0));
    books[0].drop_removes = true;
    try t.expectError(error.ResidentFailed, h.acquire(0, 10));
    try t.expectEqual(@as(usize, 1), books[0].committed.items.len);
    try t.expectEqual(hold.State.stuck, h.state(0));
    try t.expectEqual(@as(u64, 5 << 20), h.residentBytes());
    try t.expectError(error.ReleaseFailed, h.tick(20, 1 << 40));
    try t.expectError(error.ReleaseFailed, h.shutdown());
    books[0].drop_removes = false;
    books[0].keep_adds = null;
    try h.shutdown();
    for (books) |b| try t.expectEqual(@as(usize, 0), b.committed.items.len);
    try t.expectEqual(@as(u64, 0), h.residentBytes());
}

test "metal idle hold: the adapter's calls match the Metal runtime's residency set and buffer signatures" {
    const M = @import("metal/metal.zig");
    try t.expect(@TypeOf(M.ResidencySet.add) == fn (M.ResidencySet, M.Buffer) void);
    try t.expect(@TypeOf(M.ResidencySet.remove) == fn (M.ResidencySet, M.Buffer) void);
    try t.expect(@TypeOf(M.ResidencySet.commit) == fn (M.ResidencySet) void);
    try t.expect(@TypeOf(M.ResidencySet.requestResidency) == fn (M.ResidencySet) void);
    try t.expect(@TypeOf(M.ResidencySet.count) == fn (M.ResidencySet) usize);
    try t.expect(@TypeOf(M.ResidencySet.allocatedSize) == fn (M.ResidencySet) u64);
    try t.expect(@TypeOf(M.Buffer.gpuAddress) == fn (M.Buffer) u64);
    try t.expect(@TypeOf(M.Buffer.length) == fn (M.Buffer) usize);
    if (comptime @import("builtin").os.tag != .macos) return; // linking the Objective-C runtime needs macOS
    const Real = idle.SetsFor(M);
    _ = &Real.resident;
    _ = &Real.release;
    _ = &Real.layout;
}
