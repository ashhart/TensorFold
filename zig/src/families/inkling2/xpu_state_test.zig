//! Inkling 2 XPU stream state without GPU: Mini/Mini-tiny sizes, per-head snapshot copies, and pool.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const glue = @import("xpu_glue.zig");
const kept_state = @import("kept_state.zig");
const fixtures = @import("config_test.zig");
const st = @import("xpu_state.zig");
const t = std.testing;

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    text: config.Text,
    plan: plan_.Plan,

    fn init(f: *Fixture, json: []const u8) !void {
        f.arena = .init(t.allocator);
        errdefer f.arena.deinit();
        var why: config.Why = .{};
        f.text = (try config.parse(f.arena.allocator(), json, &why)).text;
        var prec: [config.max_layers]plan_.Precision = @splat(.nvfp4);
        f.plan = try plan_.build(&f.text, prec[0..f.text.layers]);
    }

    fn shape(f: *const Fixture, context: u32) !st.Shape {
        return st.Shape.init(&f.text, &f.plan, context);
    }
};

/// Host memory as the device: every allocation is counted, and copies are memcpy between the addresses.
const Mock = struct {
    pub const Context = u8;
    pub const Stream = u8;
    pub const Memory = struct { bytes: []u8 };
    var live: usize = 0;
    var peak: usize = 0;
    var allocs: usize = 0;
    var fail_at: usize = std.math.maxInt(usize);
    var copies: usize = 0;
    var zeros_left: usize = std.math.maxInt(usize);
    var drains = true;
    var freed_before_sync = false;
    var synced = false;
    var device: std.mem.Allocator = t.allocator;

    fn reset() void {
        zeros_left = std.math.maxInt(usize);
        drains = true;
        freed_before_sync = false;
        synced = false;
        device = t.allocator;
        live = 0;
        peak = 0;
        allocs = 0;
        fail_at = std.math.maxInt(usize);
        copies = 0;
    }

    pub fn alloc(_: *const Context, len: usize) !Memory {
        if (allocs == fail_at) return error.OutOfMemory;
        allocs += 1;
        const b = try device.alloc(u8, len);
        @memset(b, 0xee);
        live += len;
        peak = @max(peak, live);
        return .{ .bytes = b };
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.bytes.ptr);
    }

    pub fn free(_: *const Context, m: *Memory) void {
        if (!synced) freed_before_sync = true;
        live -= m.bytes.len;
        device.free(m.bytes);
    }

    fn at(a: u64) [*]u8 {
        return @ptrFromInt(a);
    }

    pub fn copy(_: *const Context, _: Stream, dst: u64, src: u64, n: u64) !void {
        copies += 1;
        @memcpy(at(dst)[0..n], at(src)[0..n]);
    }

    pub fn zero(_: *const Context, _: Stream, dst: u64, n: u64) !void {
        if (zeros_left == 0) return error.LaunchFailed;
        zeros_left -= 1;
        @memset(at(dst)[0..n], 0);
    }

    pub fn sync(_: *const Context, _: Stream) !void {
        if (!drains) return error.DeviceLost;
        synced = true;
    }
};

const S = st.State(Mock);
const ctx: Mock.Context = 0;
const place: S.Place = .{ .ctx = &ctx, .stream = 0 };

/// What the layout says a visit's ring holds, from the config alone.
fn expectRing(f: *const Fixture, context: u32, global: bool) u32 {
    const rows: u32 = @min(2048, context);
    return if (global) std.mem.alignForward(u32, context, 64) else std.mem.alignForward(u32, f.text.window + rows - 1, 64);
}

test "inkling2 xpu state: 48 visits sized from the config and loop.CacheLayout on Mini and Mini-tiny" {
    for ([_][]const u8{ fixtures.mini, fixtures.tiny_mini }) |json| {
        var f: Fixture = undefined;
        try f.init(json);
        defer f.arena.deinit();
        for ([_]u32{ 1, 4096, 8192, 131072 }) |context| {
            const s = try f.shape(context);
            const layout = try loop.CacheLayout.init(&f.text, &f.plan, context);
            try t.expectEqual(f.text.visitCount(), s.n);
            var kv: u64 = 0;
            for (0..s.n) |v| {
                const layer = f.plan.at(f.plan.visits[v].layer);
                const global = layer.kind == .global;
                try t.expectEqual(global, s.v[v].global);
                try t.expectEqual(expectRing(&f, context, global), s.v[v].ring);
                try t.expectEqual(layout.at(@intCast(v)).kv_bytes, 2 * s.ringBytes(@intCast(v)));
                kv += 2 * s.ringBytes(@intCast(v));
            }
            try t.expectEqual(layout.at(0).conv_offset, kv);
            try t.expectEqual(layout.at(0).conv_bytes, 2 * s.convBytes());
            try t.expectEqual(kv + s.n * s.convBytes() + s.logBytes(), s.slotBytes());
        }
    }
}

test "inkling2 xpu state: Mini's numbers at 8192 tokens" {
    var f: Fixture = undefined;
    try f.init(fixtures.mini);
    defer f.arena.deinit();
    const s = try f.shape(8192);
    try t.expectEqual(@as(u32, 48), s.n);
    try t.expectEqual(@as(u64, 3 * (2 * 1024 + 2 * 2304) * 2), s.convBytes());
    try t.expectEqual(@as(u64, 48 * 4 * 19 * 2304 * 2), s.logBytes());
    try t.expectEqual(@as(u64, 3072) * 1024 * 2, s.ringBytes(0));
    // the card's share: 31 GiB of the card after 12 GiB fixed and 2 GiB headroom takes this many slots
    const gib: u64 = 1 << 30;
    try t.expectEqual(@min(@as(u64, 8), (31 * gib - 14 * gib) / s.slotBytes()), s.slotsFit(31 * gib, 12 * gib, 2 * gib));
    try t.expectEqual(@as(u32, 0), s.slotsFit(gib, 12 * gib, 2 * gib));
}

test "inkling2 xpu state: refusals" {
    var f: Fixture = undefined;
    try f.init(fixtures.mini);
    defer f.arena.deinit();
    try t.expectError(error.BadLoopCache, f.shape(0));
    try t.expectError(error.BadLoopCache, f.shape(f.text.max_context + 1));
    var other = f.text;
    other.local.dim = 64;
    try t.expectError(error.Inkling2Geometry, st.Shape.init(&other, &f.plan, 4096));
}

/// The walk's pieces against kept_state.Walk's over caches laid out one after another.
fn expectWalkEqualsKept(s: *const st.Shape, at: u64) !void {
    var vs: [config.max_visits]kept_state.Visit = undefined;
    var base: [config.max_visits]u64 = undefined;
    var acc: u64 = 0;
    for (0..s.n) |v| {
        const x = s.v[v];
        base[v] = acc;
        vs[v] = .{ .k = acc, .v = acc + s.ringBytes(@intCast(v)), .heads = x.heads, .ring = x.ring, .row = x.row, .global = x.global };
        acc += 2 * s.ringBytes(@intCast(v));
    }
    const Check = struct {
        w: kept_state.Walk,
        base: []const u64,
        s: *const st.Shape,
        n: usize = 0,

        pub fn piece(c: *@This(), p: @import("xpu_snapshot.zig").Piece) !void {
            const want = c.w.next().?;
            const side: u64 = if (p.side == 1) c.s.ringBytes(p.visit) else 0;
            try t.expectEqual(want.cache, c.base[p.visit] + side + p.offset);
            try t.expectEqual(want.len, p.len);
            c.n += 1;
        }
    };
    var c: Check = .{ .w = kept_state.Walk.init(vs[0..s.n], s.window, at), .base = &base, .s = s };
    const total = try st.walk(s, at, &c);
    try t.expectEqual(@as(?kept_state.Piece, null), c.w.next());
    try t.expectEqual(c.w.offset, total);
    try t.expectEqual(total + s.n * s.convBytes(), @import("xpu_snapshot.zig").bytes(s, at));
}

test "inkling2 xpu state: the walk is kept_state's, head by head, across wraps" {
    for ([_][]const u8{ fixtures.mini, fixtures.tiny_mini }) |json| {
        var f: Fixture = undefined;
        try f.init(json);
        defer f.arena.deinit();
        const s = try f.shape(8192);
        // before the window, at it, past it, past a sliding ring (3072) and at the last token a ring holds
        for ([_]u64{ 0, 1, 1023, 1024, 1025, 3071, 3072, 3073, 5000, 8192 }) |at| try expectWalkEqualsKept(&s, at);
        try t.expectError(error.Inkling2StateShort, st.walk(&s, 8193, @as(*struct {
            pub fn piece(_: *@This(), _: anytype) !void {}
        }, undefined)));
    }
}

test "inkling2 xpu state: allocations are the shape's, freed whole, and a failure frees what was made" {
    var f: Fixture = undefined;
    try f.init(fixtures.tiny_mini);
    defer f.arena.deinit();
    const s = try f.shape(4096);
    Mock.reset();
    var state = try S.init(t.allocator, place, s, 3);
    try t.expectEqual(@as(usize, 2 * s.n + 4 + 1), Mock.allocs);
    try t.expectEqual(3 * s.slotBytes(), Mock.peak);
    try t.expectEqual(state.total(), Mock.live);
    // the log is glue's: its last conv's end is the buffer's end over three slots
    const g = s.geom;
    try t.expectEqual(@as(usize, 3) * g.logSlotBytes(s.n), g.logOffset(s.n - 1, 3, 3) + 3 * glue.log_rows * g.hidden * 2);
    state.deinit();
    try t.expectEqual(@as(usize, 0), Mock.live);
    for ([_]usize{ 0, 1, s.n, 2 * s.n, 2 * s.n + 4 }) |fail| {
        Mock.reset();
        Mock.fail_at = fail;
        try t.expectError(error.OutOfMemory, S.init(t.allocator, place, s, 2));
        try t.expectEqual(@as(usize, 0), Mock.live);
    }
    try t.expectError(error.Inkling2StateSlots, S.init(t.allocator, place, s, 0));
    try t.expectError(error.Inkling2StateSlots, S.init(t.allocator, place, s, st.max_slots + 1));
}

fn mark(a: u64, n: u64, salt: u8) void {
    const p: [*]u8 = @ptrFromInt(a);
    for (p[0..n], 0..) |*b, i| b.* = @truncate(i *% 31 +% salt);
}

fn bytesAt(a: u64, n: u64) []const u8 {
    const p: [*]const u8 = @ptrFromInt(a);
    return p[0..n];
}

test "inkling2 xpu state: a snapshot restores each head's kept rows and every conv state, and nothing else" {
    var f: Fixture = undefined;
    try f.init(fixtures.tiny_mini);
    defer f.arena.deinit();
    const s = try f.shape(4096);
    for ([_]u32{ 7, 1500, 3500, 4096 }) |at| {
        Mock.reset();
        var state = try S.init(t.allocator, place, s, 3);
        defer state.deinit();
        const a = (try state.acquire()).?;
        const b = (try state.acquire()).?;
        for (0..s.n) |v| for (0..2) |side| mark(state.ring(@intCast(v), @intCast(side), a), s.ringBytes(@intCast(v)), @intCast(v * 2 + side));
        for (0..4) |k| for (0..s.n) |v| mark(state.conv(@intCast(k), @intCast(v), a), 3 * s.convWidth(@intCast(k)) * 2, @intCast(k * 7 + v));
        mark(state.ring(0, 0, b), s.ringBytes(0), 99);
        state.pos[a] = at;
        const before = Mock.copies;
        const sn = try state.save(a, at);
        try t.expect(sn.slot != a and sn.slot != b);
        // a copy a key head of each visit's K and V, and one a conv state
        const heads = blk: {
            var n: usize = 0;
            for (s.v[0..s.n]) |x| n += 2 * x.heads;
            break :blk n;
        };
        try t.expect(Mock.copies - before >= heads + 4 * s.n);
        // the stream goes on and overwrites: the snapshot must not move with it
        for (0..s.n) |v| mark(state.ring(@intCast(v), 0, a), s.ringBytes(@intCast(v)), 200);
        for (0..4) |k| for (0..s.n) |v| mark(state.conv(@intCast(k), @intCast(v), a), 3 * s.convWidth(@intCast(k)) * 2, 201);
        // slot b takes the saved prompt
        try state.restore(sn, b);
        try t.expectEqual(at, state.pos[b]);
        for (0..s.n) |v| for (0..2) |side| {
            const x = s.v[v];
            const kept_rows = kept_state.kept(x.global, s.window, at);
            const want = bytesAt(state.ring(@intCast(v), @intCast(side), sn.slot), s.ringBytes(@intCast(v)));
            const got = bytesAt(state.ring(@intCast(v), @intCast(side), b), s.ringBytes(@intCast(v)));
            for (0..x.heads) |h| for (at - kept_rows..at) |pos| {
                const o = (h * x.ring + pos % x.ring) * x.row;
                try t.expectEqualSlices(u8, want[o..][0..x.row], got[o..][0..x.row]);
            };
        };
        for (0..4) |k| for (0..s.n) |v| {
            const n = 3 * s.convWidth(@intCast(k)) * 2;
            try t.expectEqualSlices(u8, bytesAt(state.conv(@intCast(k), @intCast(v), sn.slot), n), bytesAt(state.conv(@intCast(k), @intCast(v), b), n));
        };
        // a row past `at` is not copied: slot b's V of visit 0 still holds what the pool was given (0xee)
        if (at < s.v[0].ring) {
            for (bytesAt(state.ring(0, 1, b) + @as(u64, at) * s.v[0].row, s.v[0].row)) |x| try t.expectEqual(@as(u8, 0xee), x);
        }
        state.drop(sn);
    }
}

test "inkling2 xpu state: the pool hands slots out, resets conv states and refuses a wrong position" {
    var f: Fixture = undefined;
    try f.init(fixtures.tiny_mini);
    defer f.arena.deinit();
    const s = try f.shape(1024);
    Mock.reset();
    var state = try S.init(t.allocator, place, s, 2);
    defer state.deinit();
    const a = (try state.acquire()).?;
    const b = (try state.acquire()).?;
    try t.expectEqual(@as(?u32, null), try state.acquire());
    try t.expectError(error.Inkling2StateNoSlot, state.save(a, 0));
    state.release(b);
    state.pos[a] = 5;
    try t.expectError(error.Inkling2StatePosition, state.save(a, 6));
    mark(state.conv(2, 3, a), 3 * s.hidden * 2, 5);
    try state.reset(a);
    try t.expectEqual(@as(u32, 0), state.pos[a]);
    for (bytesAt(state.conv(2, 3, a), 3 * s.hidden * 2)) |x| try t.expectEqual(@as(u8, 0), x);
    // a fresh pool's conv states are zero before any stream
    for (bytesAt(state.convBase(0), 2 * s.n * 3 * s.convWidth(0) * 2)) |x| try t.expectEqual(@as(u8, 0), x);
    try t.expectError(error.Inkling2StateSlots, state.copyKept(a, a, 0));
    try t.expectError(error.Inkling2StateSlots, state.copyKept(a, 2, 0));
    // a prompt longer than a global ring cannot be kept
    state.pos[a] = 1025;
    try t.expectError(error.Inkling2StateShort, state.copyKept(a, 1, 1025));
}

test "a state pool whose zeroing fails drains the stream before it frees, and keeps its buffers when it cannot" {
    var f: Fixture = undefined;
    try f.init(fixtures.tiny_mini);
    defer f.arena.deinit();
    const shape = try f.shape(1024);
    Mock.reset();
    Mock.zeros_left = 1;
    try t.expectError(error.LaunchFailed, S.init(t.allocator, place, shape, 2));
    try t.expect(!Mock.freed_before_sync);
    try t.expectEqual(@as(usize, 0), Mock.live);
    // a stream that does not drain: nothing is freed, so this pool's buffers are still allocated
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    Mock.reset();
    Mock.zeros_left = 1;
    Mock.drains = false;
    Mock.device = arena.allocator(); // the kept buffers go with the arena
    const before = Mock.allocs;
    try t.expectError(error.LaunchFailed, S.init(arena.allocator(), place, shape, 2));
    try t.expect(Mock.allocs > before);
    try t.expect(Mock.live > 0);
}
