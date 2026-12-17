//! tf-inkling2-state-check: Inkling 2 Mini's stream state on a card, a snapshot restored byte for byte.
const std = @import("std");
const xpu = @import("xpu");
const state = @import("inkling2_xpu").state;

/// xpu_state.zig's Dev over the Level Zero runtime: device addresses are the pointers themselves.
const Dev = struct {
    pub const Context = xpu.Context;
    pub const Stream = xpu.Stream;
    pub const Memory = xpu.DeviceBuffer;

    pub fn alloc(ctx: *const Context, len: usize) !Memory {
        return xpu.DeviceBuffer.alloc(ctx, len);
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.ptr);
    }

    pub fn free(_: *const Context, m: *Memory) void {
        m.free();
    }

    fn ptr(a: u64) ?*anyopaque {
        return @ptrFromInt(a);
    }

    pub fn copy(_: *const Context, s: Stream, dst: u64, src: u64, n: u64) !void {
        try s.copy(ptr(dst), ptr(src), n);
    }

    pub fn zero(_: *const Context, s: Stream, dst: u64, n: u64) !void {
        try s.fill8(ptr(dst), 0, n);
    }

    pub fn sync(_: *const Context, s: Stream) !void {
        try s.synchronize();
    }
};

const S = state.State(Dev);

/// The byte i of a region seeded `seed`: what the host puts on the card and expects back.
fn pat(seed: u32, i: u64) u8 {
    return @truncate((i *% 2654435761 +% seed *% 40503) >> 11);
}

fn put(s: Dev.Stream, a: u64, n: u64, seed: u32, buf: []u8) !void {
    var done: u64 = 0;
    while (done < n) {
        const m: usize = @intCast(@min(buf.len, n - done));
        for (buf[0..m], 0..) |*b, i| b.* = pat(seed, done + i);
        try s.copy(Dev.ptr(a + done), buf.ptr, m);
        try s.synchronize();
        done += m;
    }
}

fn get(s: Dev.Stream, a: u64, n: u64, buf: []u8) ![]const u8 {
    try s.copy(buf.ptr, Dev.ptr(a), n);
    try s.synchronize();
    return buf[0..n];
}

fn seedOf(v: u32, side: u32, slot_seed: u32) u32 {
    return (v * 2 + side) * 131 + slot_seed;
}

/// Mismatching bytes between slot `slot` and the pattern seeded `slot_seed`: kept rows of each head, every conv state.
fn check(st: *S, slot: u32, at: u32, slot_seed: u32, buf: []u8) !u64 {
    const sh = &st.shape;
    var bad: u64 = 0;
    for (0..sh.n) |v| for (0..2) |side| {
        const x = sh.v[v];
        const got = try get(st.place.stream, st.ring(@intCast(v), @intCast(side), slot), sh.ringBytes(@intCast(v)), buf);
        const kept = if (x.global) at else @min(at, sh.window - 1);
        for (0..x.heads) |h| for (at - kept..at) |pos| {
            const o = (h * x.ring + pos % x.ring) * x.row;
            for (got[o..][0..x.row], 0..) |b, i| bad += @intFromBool(b != pat(seedOf(@intCast(v), @intCast(side), slot_seed), o + i));
        };
    };
    for (0..state.convs) |k| for (0..sh.n) |v| {
        const n = @as(u64, state.conv_inputs) * sh.convWidth(@intCast(k)) * 2;
        const got = try get(st.place.stream, st.conv(@intCast(k), @intCast(v), slot), n, buf);
        for (got, 0..) |b, i| bad += @intFromBool(b != pat(@intCast(7000 + k * 100 + v + slot_seed), i));
    };
    return bad;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var ordinal: ?u32 = null;
    var context: u32 = 8192;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        const n = try std.fmt.parseInt(u32, args[i + 1], 10);
        if (std.mem.eql(u8, args[i], "--device")) ordinal = n else if (std.mem.eql(u8, args[i], "--context")) context = n else return 2;
    }
    var drv = try xpu.Driver.open();
    var ctx = try xpu.Context.init(&drv, ordinal);
    defer ctx.deinit();
    var stream = try xpu.Stream.init(&ctx);
    defer stream.deinit();

    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var why: state.config.Why = .{};
    const text = (try state.config.parse(arena.allocator(), state.fixtures.mini, &why)).text;
    var prec: [state.config.max_layers]state.plan.Precision = @splat(.nvfp4);
    const plan = try state.plan.build(&text, prec[0..text.layers]);
    const shape = try state.Shape.init(&text, &plan, context);

    const free0 = (try @constCast(&ctx.gpu).memory()).free;
    var st = try S.init(a, .{ .ctx = &ctx, .stream = stream }, shape, 3);
    defer st.deinit();
    const used = free0 - (try @constCast(&ctx.gpu).memory()).free;
    var biggest: u64 = 1 << 20;
    for (0..shape.n) |v| biggest = @max(biggest, shape.ringBytes(@intCast(v)));
    const buf = try a.alloc(u8, @intCast(biggest));
    defer a.free(buf);

    const src = (try st.acquire()).?;
    const dst = (try st.acquire()).?;
    var bad_total: u64 = 0;
    var pieces: u32 = 0;
    var copied: u64 = 0;
    for ([_]u32{ 1500, 5000, context }) |at| {
        for (0..shape.n) |v| for (0..2) |side| try put(stream, st.ring(@intCast(v), @intCast(side), src), shape.ringBytes(@intCast(v)), seedOf(@intCast(v), @intCast(side), 0), buf);
        for (0..state.convs) |k| for (0..shape.n) |v| try put(stream, st.conv(@intCast(k), @intCast(v), src), @as(u64, state.conv_inputs) * shape.convWidth(@intCast(k)) * 2, @intCast(7000 + k * 100 + v), buf);
        st.pos[src] = at;
        const snap = try st.save(src, at);
        for (0..shape.n) |v| for (0..2) |side| try put(stream, st.ring(@intCast(v), @intCast(side), src), shape.ringBytes(@intCast(v)), 999, buf);
        pieces = try st.copyKept(snap.slot, dst, at);
        try st.sync();
        copied = state.snapshotBytes(&shape, at);
        const bad = try check(&st, dst, at, 0, buf);
        // not vacuous: a byte flipped in a kept row of the first visit is found, and a restore repairs it
        const flip: u8 = pat(seedOf(0, 0, 0), (at - 1) % shape.v[0].ring * shape.v[0].row) ^ 0xff;
        try stream.copy(Dev.ptr(st.ring(0, 0, dst) + (at - 1) % shape.v[0].ring * shape.v[0].row), &flip, 1);
        try stream.synchronize();
        const planted = try check(&st, dst, at, 0, buf);
        try st.restore(snap, dst);
        try st.sync();
        const repaired = try check(&st, dst, at, 0, buf);
        std.debug.print("at {d}: restored mismatches {d}, planted {d} (want >=1), repaired {d}\n", .{ at, bad, planted, repaired });
        bad_total += bad + repaired + @intFromBool(planted == 0);
        st.drop(snap);
    }
    const whole = shape.slotBytes();
    std.debug.print("SUMMARY inkling2-state-check card={s} context={d} slots=3 visits={d} slot_bytes={d} allocated={d} card_used={d} " ++
        "pieces_last={d} snapshot_bytes_at_context={d} mismatches={d}\n", .{ ctx.name(), context, shape.n, whole, st.total(), used, pieces, copied, bad_total });
    return if (bad_total == 0) 0 else 1;
}
