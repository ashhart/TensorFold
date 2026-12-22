//! Each slot's newest tapped rows in one run: a drafter reads rows it owes beside the last verify's.
const std = @import("std");
const cuda = @import("cuda");
const owed = @import("lanes").drafter.owed_max;
const window = @import("pages.zig").window;

/// Rows a slot's buffer holds: twice what a verify must find in it, so its newest rows move to the front now and then.
pub const cap = 2 * (owed + window);

/// Which positions a stream's buffer holds: [lo, end), `lo` in its first row.
pub const Rows = struct {
    lo: u64 = 0,
    end: u64 = 0,

    /// The buffer row the new rows start at, and the row whose `owed` rows go to the front before them.
    pub const Put = struct { at: usize, move: ?usize = null };

    /// `n` verified rows from position `pos`: the `owed` rows before them stay readable, a rejected tail is rewritten.
    pub fn put(r: *Rows, pos: u64, n: usize) Put {
        std.debug.assert(n > 0 and n <= window);
        var move: ?usize = null;
        if (pos < r.lo or pos > r.end) {
            r.lo = pos; // the stream's first row, or one past a gap: nothing held joins it
        } else if (pos + n - r.lo > cap) {
            move = @intCast(pos - owed - r.lo);
            r.lo = pos - owed;
        }
        r.end = pos + n;
        return .{ .at = @intCast(pos - r.lo), .move = move };
    }

    /// The rows from `end` on were rejected.
    pub fn cut(r: *Rows, end: u64) void {
        r.end = @min(r.end, @max(end, r.lo));
    }

    /// The buffer row of position `start`, when it holds all `count` rows from there.
    pub fn find(r: Rows, start: u64, count: usize) ?usize {
        return if (start >= r.lo and start + count <= r.end) @intCast(start - r.lo) else null;
    }
};

/// The slots' buffers, one made when a slot first opens.
pub const Slots = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    row_bytes: usize,
    bufs: []?cuda.DeviceBuffer,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, row_bytes: usize, slots: usize) !Slots {
        const bufs = try gpa.alloc(?cuda.DeviceBuffer, slots);
        @memset(bufs, null);
        return .{ .d = d, .s = s, .row_bytes = row_bytes, .bufs = bufs };
    }

    /// The caller drained the stream.
    pub fn deinit(x: *Slots, gpa: std.mem.Allocator) void {
        for (x.bufs) |*b| if (b.*) |*y| y.free();
        gpa.free(x.bufs);
    }

    pub fn open(x: *Slots, slot: usize) !void {
        if (x.bufs[slot] == null) x.bufs[slot] = try cuda.DeviceBuffer.alloc(x.d, cap * x.row_bytes);
    }

    /// Copies the `n` rows at `src`, positions `pos` on, behind the slot's earlier ones (stream-ordered).
    pub fn store(x: *const Slots, slot: usize, rows: *Rows, src: u64, pos: u64, n: usize) !void {
        const to = x.bufs[slot].?.ptr;
        const p = rows.put(pos, n);
        if (p.move) |from| try x.copy(to, to + from * x.row_bytes, owed);
        try x.copy(to + p.at * x.row_bytes, src, n);
    }

    fn copy(x: *const Slots, to: u64, from: u64, rows: usize) !void {
        try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(to, from, rows * x.row_bytes, x.s.handle), "cuMemcpyDtoDAsync");
    }
};

const t = std.testing;

test "tap rows: whatever a verify keeps, the newest 64 rows read as one run and a rejected row never does" {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var held: [cap]u64 = @splat(std.math.maxInt(u64)); // the position each buffer row was written for
    var rows: Rows = .{};
    var pos: u64 = 99; // a 100-token prompt's last row comes first
    var moves: usize = 0;
    var first = true;
    while (pos < 8192) {
        const n: usize = if (first) 1 else r.intRangeAtMost(usize, 1, window);
        const kept: usize = if (first) 1 else r.intRangeAtMost(usize, 1, n);
        first = false;
        const p = rows.put(pos, n);
        if (p.move) |from| {
            try t.expect(from >= owed); // the copy's halves never overlap
            @memcpy(held[0..owed], held[from..][0..owed]);
            moves += 1;
        }
        for (held[p.at..][0..n], pos..) |*h, q| h.* = q;
        const back = @min(owed, pos - 99);
        try t.expect(rows.find(pos - back, back + 1) != null); // the owed rows, while the new ones are in
        rows.cut(pos + kept);
        pos += kept;
        try t.expectEqual(@as(?usize, null), rows.find(pos, 1));
        const start = @max(99, pos -| owed);
        const at = rows.find(start, @intCast(pos - start)).?;
        for (held[at..][0..@intCast(pos - start)], start..) |h, q| try t.expectEqual(q, h);
    }
    try t.expect(moves > 10);
}

test "tap rows: a slot's next stream reads none of the last one's rows, and an unused slot takes no buffer" {
    const Fake = @import("device_fail_test.zig").Fake;
    var d = Fake.driver();
    var x = try Slots.init(t.allocator, &d, .{ .d = &d, .handle = Fake.queue }, 100, 128);
    try x.open(3);
    try x.open(3);
    try t.expectEqual(@as(usize, 1), Fake.live);
    const to = x.bufs[3].?.ptr;
    var one: Rows = .{};
    try x.store(3, &one, 0x9000, 6000, 1); // its prompt's last row, then a verify of three
    try x.store(3, &one, 0xA000, 6001, 3);
    try t.expectEqual(Fake.Copy{ .dst = to, .src = 0x9000, .len = 100 }, Fake.copies[0]);
    try t.expectEqual(Fake.Copy{ .dst = to + 100, .src = 0xA000, .len = 300 }, Fake.copies[1]);
    try t.expectEqual(@as(?usize, 0), one.find(6000, 4));
    for (0..9) |i| try x.store(3, &one, 0xA000, 6004 + 16 * i, 16); // 148 rows in: the next verify needs the front
    Fake.copied = 0;
    try x.store(3, &one, 0xB000, 6148, 16);
    try t.expectEqual(Fake.Copy{ .dst = to, .src = to + 84 * 100, .len = 64 * 100 }, Fake.copies[0]);
    try t.expectEqual(Fake.Copy{ .dst = to + 64 * 100, .src = 0xB000, .len = 1600 }, Fake.copies[1]);
    try t.expectEqual(@as(?usize, 0), one.find(6084, 80));
    var two: Rows = .{}; // a lane starts with its own
    try x.store(3, &two, 0x9000, 40, 1);
    for ([_][2]u64{ .{ 6000, 1 }, .{ 39, 1 }, .{ 40, 2 } }) |k| try t.expectEqual(@as(?usize, null), two.find(k[0], k[1]));
    try t.expectEqual(@as(?usize, 0), two.find(40, 1));
    x.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), Fake.live);
}
