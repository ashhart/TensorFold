//! The DSpark drafter's state on the card, a pool slot each: K and V rings, f_rnn and the last tapped rows.
const std = @import("std");
const dsp = @import("xpu_dspark.zig");
const shape = @import("xpu_state_shape.zig");

pub const max_slots = shape.max_slots;

/// Dev as xpu_state.State takes it (xpu_dev.Pool): Context, Stream, Memory; alloc, addr, free, copy, zero.
pub fn State(comptime Dev: type) type {
    return struct {
        const Self = @This();
        pub const Place = struct { ctx: *const Dev.Context, stream: Dev.Stream };

        gpa: std.mem.Allocator,
        place: Place,
        g: dsp.Geometry,
        cap: u32,
        nslots: u32,
        mem: []Dev.Memory, // K and V of each layer, then f_rnn, then the tapped rows, over all slots
        made: usize = 0,
        /// Rows the rings hold: positions [0, end) are absorbed.
        end: [max_slots]u32 = @splat(0),
        /// The tapped rows of a slot's last forward: positions [win_at, win_at + win_n), where `window` has them.
        win_at: [max_slots]u32 = @splat(0),
        win_n: [max_slots]u32 = @splat(0),

        fn frnnIndex(s: *const Self) usize {
            return 2 * @as(usize, s.g.layers);
        }

        fn winIndex(s: *const Self) usize {
            return s.frnnIndex() + 1;
        }

        /// Bytes of one slot's K (or V) ring of `layer`: [kv head][ring][head_dim] bf16.
        pub fn ringBytes(s: *const Self, layer: u32) u64 {
            return @as(u64, dsp.kv_heads) * s.g.ring(layer, s.cap) * dsp.head_dim * 2;
        }

        pub fn init(gpa: std.mem.Allocator, place: Place, g: dsp.Geometry, cap: u32, nslots: u32) !Self {
            if (nslots == 0 or nslots > max_slots or cap == 0) return error.Inkling2DrafterState;
            const mem = try gpa.alloc(Dev.Memory, 2 * @as(usize, g.layers) + 2);
            var s: Self = .{ .gpa = gpa, .place = place, .g = g, .cap = cap, .nslots = nslots, .mem = mem };
            errdefer s.deinit();
            for (0..g.layers) |l| for (0..2) |side| try s.take(2 * l + side, nslots * s.ringBytes(@intCast(l)));
            try s.take(s.frnnIndex(), @as(u64, nslots) * g.hidden * 2);
            try s.take(s.winIndex(), @as(u64, nslots) * dsp.taps * dsp.win_rows * g.hidden * 2);
            return s;
        }

        fn take(s: *Self, i: usize, bytes: u64) !void {
            s.mem[i] = try Dev.alloc(s.place.ctx, @intCast(bytes));
            s.made = i + 1;
        }

        pub fn deinit(s: *Self) void {
            for (s.mem[0..s.made]) |*m| Dev.free(s.place.ctx, m);
            s.gpa.free(s.mem);
            s.* = undefined;
        }

        /// Device bytes held: what `slotBytes` says for every slot.
        pub fn total(s: *const Self) u64 {
            return @as(u64, s.nslots) * s.g.slotBytes(s.cap);
        }

        /// Address of `layer`'s K (side 0) or V (side 1) ring of `slot`.
        pub fn ring(s: *const Self, layer: u32, side: u1, slot: u32) u64 {
            return Dev.addr(s.mem[2 * @as(usize, layer) + side]) + @as(u64, slot) * s.ringBytes(layer);
        }

        pub fn frnn(s: *const Self, slot: u32) u64 {
            return Dev.addr(s.mem[s.frnnIndex()]) + @as(u64, slot) * s.g.hidden * 2;
        }

        /// Tap `tap` of window row 0 of `slot`; row r is `r * hidden * 2` on (the taps are planes of `win_rows` rows).
        pub fn window(s: *const Self, slot: u32, tap: u32) u64 {
            const plane = @as(u64, dsp.win_rows) * s.g.hidden * 2;
            return Dev.addr(s.mem[s.winIndex()]) + (@as(u64, slot) * dsp.taps + tap) * plane;
        }

        /// The slot as a stream starts it: nothing absorbed, no rows tapped (the rings need no clearing).
        pub fn reset(s: *Self, slot: u32) void {
            s.end[slot] = 0;
            s.win_at[slot] = 0;
            s.win_n[slot] = 0;
        }

        /// What a forward tapped for the slot: rows [at, at + n) are in its window.
        pub fn tapped(s: *Self, slot: u32, at: u32, n: u32) void {
            s.win_at[slot] = at;
            s.win_n[slot] = n;
        }

        /// `from` at `at` onto `to` (a kept prompt state and back): the rings' live keys and f_rnn; returns the copies.
        pub fn copy(s: *Self, from: u32, to: u32, at: u32) !u32 {
            if (from >= s.nslots or to >= s.nslots or from == to) return error.Inkling2DrafterState;
            if (s.end[from] != at) return error.DSparkSnapshotGeometry;
            var n: u32 = 0;
            for (0..s.g.layers) |l| {
                const layer: u32 = @intCast(l);
                const ring_rows = s.g.ring(layer, s.cap);
                for ([_]u1{ 0, 1 }) |side| {
                    const src = s.ring(layer, side, from);
                    const dst = s.ring(layer, side, to);
                    if (s.g.local[l]) { // the window's keys sit anywhere in the ring: all of it
                        try Dev.copy(s.place.ctx, s.place.stream, dst, src, s.ringBytes(layer));
                        n += 1;
                        continue;
                    }
                    const head = @as(u64, ring_rows) * dsp.head_dim * 2;
                    for (0..dsp.kv_heads) |h| {
                        try Dev.copy(s.place.ctx, s.place.stream, dst + h * head, src + h * head, @as(u64, at) * dsp.head_dim * 2);
                        n += 1;
                    }
                }
            }
            try Dev.copy(s.place.ctx, s.place.stream, s.frnn(to), s.frnn(from), @as(u64, s.g.hidden) * 2);
            s.end[to] = at;
            s.win_n[to] = 0;
            return n + 1;
        }
    };
}

const t = std.testing;
const config = @import("config.zig");
const fixtures = @import("config_test.zig");

const Rec = struct { dst: u64, src: u64, n: u64 };

/// Memory over fake addresses; the copies are recorded.
const Mock = struct {
    pub const Context = u8;
    pub const Stream = u8;
    pub const Memory = struct { at: u64 };
    var copies: std.ArrayList(Rec) = .empty;
    var next: u64 = 1 << 40;
    var live: usize = 0;
    var fail_at: usize = 99;
    var made: usize = 0;

    pub fn alloc(_: *const Context, n: usize) !Memory {
        if (made == fail_at) return error.OutOfDeviceMemory;
        made += 1;
        const m: Memory = .{ .at = next };
        next += std.mem.alignForward(u64, n, 1 << 20);
        live += 1;
        return m;
    }

    pub fn addr(m: Memory) u64 {
        return m.at;
    }

    pub fn free(_: *const Context, _: *Memory) void {
        live -= 1;
    }

    pub fn copy(_: *const Context, _: Stream, dst: u64, src: u64, n: u64) !void {
        try copies.append(t.allocator, .{ .dst = dst, .src = src, .n = n });
    }

    fn reset() void {
        copies.deinit(t.allocator);
        copies = .empty;
        live = 0;
        made = 0;
        fail_at = 99;
    }
};
const S = State(Mock);

fn mini() !dsp.Geometry {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    var c = try config.parse(arena.allocator(), fixtures.mini, &why);
    return dsp.Geometry.fromConfig(&c);
}

test "a slot's drafter state is what the geometry says, and the pool's slots do not overlap" {
    Mock.reset();
    defer Mock.reset();
    const g = try mini();
    var s = try S.init(t.allocator, .{ .ctx = &@as(u8, 0), .stream = 0 }, g, 8192, 3);
    defer s.deinit();
    try t.expectEqual(3 * g.slotBytes(8192), s.total());
    try t.expectEqual(@as(u64, 8 * 1088 * 128 * 2), s.ringBytes(0));
    try t.expectEqual(@as(u64, 8 * 8192 * 128 * 2), s.ringBytes(1));
    try t.expectEqual(s.ring(1, 0, 0) + s.ringBytes(1), s.ring(1, 0, 1));
    try t.expectEqual(s.window(0, 0) + 64 * 2304 * 2, s.window(0, 1));
    try t.expectEqual(s.window(0, 3) + 64 * 2304 * 2, s.window(1, 0));
    try t.expectEqual(s.frnn(0) + 2304 * 2, s.frnn(1));
    try t.expectEqual(@as(usize, 8), Mock.live); // K and V of three layers, f_rnn and the window
}

test "a snapshot copies the global ring's live keys by head, the local rings whole, and f_rnn" {
    Mock.reset();
    defer Mock.reset();
    const g = try mini();
    var s = try S.init(t.allocator, .{ .ctx = &@as(u8, 0), .stream = 0 }, g, 8192, 3);
    defer s.deinit();
    s.end[0] = 3000;
    // 2 local layers x K and V whole, the global one 8 heads x K and V, then f_rnn
    try t.expectEqual(@as(u32, 2 * 2 + 16 + 1), try s.copy(0, 2, 3000));
    try t.expectEqual(@as(u32, 3000), s.end[2]);
    const head = 8192 * 128 * 2;
    var found: usize = 0;
    for (Mock.copies.items) |c| {
        if (c.n == 3000 * 128 * 2) {
            try t.expectEqual((c.src - s.ring(1, 0, 0)) % head, 0); // a head's first key
            try t.expectEqual(c.src - s.ring(1, 0, 0), c.dst - s.ring(1, 0, 2));
            found += 1;
        }
    }
    try t.expectEqual(@as(usize, 16), found);
    try t.expectEqual(Rec{ .dst = s.ring(0, 0, 2), .src = s.ring(0, 0, 0), .n = s.ringBytes(0) }, Mock.copies.items[0]);
    // a snapshot of a state that has not absorbed up to `at` (a stream that does not draft) is refused
    try t.expectError(error.DSparkSnapshotGeometry, s.copy(0, 1, 2999));
    try t.expectError(error.Inkling2DrafterState, s.copy(0, 0, 3000));
    try t.expectError(error.Inkling2DrafterState, s.copy(0, 3, 3000));
}

test "a reset slot starts again, and a failed allocation frees what was made" {
    Mock.reset();
    defer Mock.reset();
    const g = try mini();
    var s = try S.init(t.allocator, .{ .ctx = &@as(u8, 0), .stream = 0 }, g, 1024, 2);
    s.end[1] = 77;
    s.tapped(1, 70, 7);
    try t.expectEqual(@as(u32, 7), s.win_n[1]);
    s.reset(1);
    try t.expectEqual(@as(u32, 0), s.end[1]);
    try t.expectEqual(@as(u32, 0), s.win_n[1]);
    s.deinit();
    try t.expectEqual(@as(usize, 0), Mock.live);
    Mock.reset();
    Mock.fail_at = 5;
    try t.expectError(error.OutOfDeviceMemory, S.init(t.allocator, .{ .ctx = &@as(u8, 0), .stream = 0 }, g, 1024, 2));
    try t.expectEqual(@as(usize, 0), Mock.live);
    try t.expectError(error.Inkling2DrafterState, S.init(t.allocator, .{ .ctx = &@as(u8, 0), .stream = 0 }, g, 1024, 0));
}
