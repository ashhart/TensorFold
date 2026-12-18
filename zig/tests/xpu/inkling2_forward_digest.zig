//! The forward under a fixed schedule, hashed: queued and replayed in one binary print the same hashes.
const std = @import("std");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

const Sha = std.crypto.hash.sha2.Sha256;

/// Tokens each stream is fed in `digest` mode: past both sliding rings (Mini 3,072 rows, Mini-tiny 2,176).
pub const wrap_tokens = 4096;

/// One call's rows hashed: hidden rows, raw logits (padded width), capped logits (unpadded width), top ids and values.
fn hashCall(rg: anytype, rows: u32, g: r.glue.Geometry, buf: []u8, hs: *[4]Sha) !void {
    const parts = [_]struct { p: ?*anyopaque, n: usize, h: usize }{
        .{ .p = rg.x.hidden, .n = @as(usize, rows) * rg.hidden * 2, .h = 0 },
        .{ .p = rg.x.logits, .n = @as(usize, rows) * g.vocab * 2, .h = 1 },
        .{ .p = rg.x.capped, .n = @as(usize, rows) * g.unpadded_vocab * 4, .h = 2 },
        .{ .p = rg.x.top_id, .n = @as(usize, rows) * 4, .h = 3 },
        .{ .p = rg.x.top_v, .n = @as(usize, rows) * 4, .h = 3 },
    };
    for (parts) |q| {
        try rg.stream.copy(buf.ptr, q.p, q.n);
        try rg.stream.synchronize();
        hs[q.h].update(buf[0..q.n]);
    }
}

/// The K/V rows a slot fed `fed` tokens holds (the ring's other rows were never written), and its conv states.
fn hashState(rg: anytype, slot: u32, fed: u32, kv: *Sha, conv: *Sha) !void {
    const sh = &rg.pool.shape;
    for (0..sh.n) |v| {
        const x = sh.v[v];
        const ring = try rg.gpa.alloc(u8, @intCast(sh.ringBytes(@intCast(v))));
        defer rg.gpa.free(ring);
        for (0..2) |side| {
            try rg.stream.copy(ring.ptr, @ptrFromInt(rg.pool.ring(@intCast(v), @intCast(side), slot)), ring.len);
            try rg.stream.synchronize();
            const kept = if (x.global) fed else @min(fed, x.ring);
            for (0..x.heads) |h| for (fed - kept..fed) |pos| kv.update(ring[(h * x.ring + pos % x.ring) * x.row ..][0..x.row]);
        }
    }
    var buf: [1 << 16]u8 = undefined;
    for (0..4) |kind| for (0..sh.n) |v| { // xpu_state_shape.zig: 4 convs of 3 inputs, zeroed at reset
        const m: usize = @intCast(3 * @as(u64, sh.convWidth(@intCast(kind))) * 2);
        if (m > buf.len) return error.ConvStateTooWide;
        try rg.stream.copy(&buf, @ptrFromInt(rg.pool.conv(@intCast(kind), @intCast(v), slot)), m);
        try rg.stream.synchronize();
        conv.update(buf[0..m]);
    };
}

/// Rows of each tap plane: the widest call that taps (a 1-row step beside a 7-row window, or a recorded 4-row window).
const tap_rows = 8;

/// A fixed schedule of two streams hashed with `replay` on or off, then both slots' written K/V rows and conv states.
pub fn digest(rg: anytype, g: r.glue.Geometry, src: []const i32, n: usize, need_wrap: bool) ![32]u8 {
    const F = r.forward.Forward(r.dev);
    const gpa = rg.gpa;
    const a = try gpa.alloc(u32, n);
    defer gpa.free(a);
    const b = try gpa.alloc(u32, n);
    defer gpa.free(b);
    for (a, 0..) |*x, i| x.* = @intCast(src[i % src.len]);
    for (b, 0..) |*x, i| x.* = a[(i + 7) % n];
    const buf = try gpa.alloc(u8, @as(usize, rg.rows) * g.vocab * 4);
    defer gpa.free(buf);
    var hs: [6]Sha = @splat(.init(.{}));
    for (0..2) |slot| try rg.pool.reset(@intCast(slot));
    const pool = rg.pool;
    const log_len: usize = @intCast(@as(u64, pool.nslots) * pool.shape.logBytes());
    try rg.stream.fill8(@ptrFromInt(pool.log()), 0, log_len); // a recorded call writes its rows; the rest stays zero
    const log_host = try gpa.alloc(u8, log_len);
    defer gpa.free(log_host);
    const plane: usize = tap_rows * @as(usize, rg.hidden) * 2;
    var tap_buf = try @import("xpu").DeviceBuffer.alloc(rg.ctx, 2 * 4 * plane);
    defer tap_buf.free();
    try tap_buf.fill8(rg.stream, 0);
    const nv = pool.shape.n;
    const visits: [3]u32 = .{ 1, nv / 2, nv - 1 };
    var tapped: u32 = 0;
    var rejected: u32 = 0;
    const wa = [_]u32{ 64, 17, 1, 40, 3, 64, 2, 1, 1, 29 };
    const wb = [_]u32{ 7, 3, 1, 5, 7, 2 };
    const half = n / 2;
    var pa: usize = 0;
    var pb: usize = 0;
    var calls: u32 = 0;
    var recorded: u32 = 0;
    var shapes = std.AutoHashMap(u64, void).init(gpa);
    defer shapes.deinit();
    while (pa < n or pb < n) : (calls += 1) {
        var chains: [2]r.forward.Chain = undefined;
        var nc: usize = 0;
        var na: usize = 0;
        var nb: usize = 0;
        var record = false;
        if (pa < half) { // A's prompt alone in mixed widths, 1 to 64 rows
            na = @min(@min(wa[calls % wa.len], rg.rows), half - pa);
        } else if (pb < half) { // A one row beside B's prompt in windows of 1 to 7: calls of at most 8 rows, replayed
            na = @intFromBool(pa < n);
            nb = @min(wb[calls % wb.len], half - pb);
        } else if (pa < n and calls % 97 == 0 and n - pa >= 4) { // a recorded 4-row window for A every 97th call
            na = 4;
            record = true;
            recorded += 1;
        } else {
            na = @intFromBool(pa < n);
            nb = @intFromBool(pb < n);
        }
        if (na > 0) {
            chains[nc] = .{ .slot = 0, .p0 = @intCast(pa), .tokens = a[pa..][0..na] };
            nc += 1;
        }
        if (nb > 0) {
            chains[nc] = .{ .slot = 1, .p0 = @intCast(pb), .tokens = b[pb..][0..nb] };
            nc += 1;
        }
        const rows: u32 = @intCast(na + nb);
        const tap = na <= tap_rows and nb <= tap_rows;
        const taps: ?r.forward.Taps = if (tap) .{ .base = @intFromPtr(tap_buf.ptr), .plane = plane, .rows = tap_rows, .visits = visits } else null;
        try shapes.put(@as(u64, na) << 33 | @as(u64, nb) << 1 | @intFromBool(record), {});
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, chains[0..nc], .{ .heads = rows, .record = record, .taps = taps });
        try rg.stream.synchronize();
        try hashCall(rg, rows, g, buf, hs[0..4]);
        if (tap) {
            tapped += 1;
            for (chains[0..nc]) |ch| for (0..4) |t| { // the slot's planes: three visits, then the final mix
                const m = ch.tokens.len * @as(usize, rg.hidden) * 2;
                try rg.stream.copy(buf.ptr, @ptrFromInt(@intFromPtr(tap_buf.ptr) + (@as(usize, ch.slot) * 4 + t) * plane), m);
                try rg.stream.synchronize();
                hs[5].update(buf[0..m]);
            };
        }
        var fed_a = na;
        if (record) { // the window's conv log, then a verify that keeps 1 to 4 of its 4 rows (the rest rejected)
            try rg.stream.copy(log_host.ptr, @ptrFromInt(pool.log()), log_len);
            try rg.stream.synchronize();
            hs[4].update(log_host);
            fed_a = 1 + (recorded - 1) % 4;
            if (fed_a < na) {
                const bases: [4]r.forward.Ptr = .{ @ptrFromInt(pool.convBase(0)), @ptrFromInt(pool.convBase(1)), @ptrFromInt(pool.convBase(2)), @ptrFromInt(pool.convBase(3)) };
                try F.G.convKeep(&rg.k.glue, rg.stream, @ptrFromInt(pool.log()), bases, 0, pool.nslots, nv, @intCast(fed_a));
                try rg.stream.synchronize();
                rejected += @intCast(na - fed_a);
            }
        }
        pa += fed_a;
        pb += nb;
    }
    var kv: Sha = .init(.{});
    var conv: Sha = .init(.{});
    for (0..2) |slot| try hashState(rg, @intCast(slot), @intCast(n), &kv, &conv);
    const sh = &rg.pool.shape;
    var sliding_ring: u32 = 0;
    var global_ring: u32 = 0;
    for (sh.v[0..sh.n]) |x| if (x.global) {
        global_ring = x.ring;
    } else {
        sliding_ring = x.ring;
    };
    std.debug.print("DIGEST {d} tokens a stream, {d} calls, {d} shapes, {d} recorded windows; ring rows: global {d}, sliding {d} (window {d})\n", .{ n, calls, shapes.count(), recorded, global_ring, sliding_ring, sh.window });
    std.debug.print("DIGEST {d} calls tapped (visits {d}, {d}, {d} and the final mix), {d} verify rows rejected\n", .{ tapped, visits[0], visits[1], visits[2], rejected });
    if (recorded > 0 and rejected == 0) return error.NoVerifyRejected;
    if (need_wrap and n <= sliding_ring) return error.SlidingRingNotWrapped;
    const names = [_][]const u8{ "hidden", "logits", "capped", "tops", "log", "taps" };
    var all: Sha = .init(.{});
    var out: [32]u8 = undefined;
    for (&hs, names) |*h, nm| {
        h.final(&out);
        all.update(&out);
        std.debug.print("DIGEST {s} {x}\n", .{ nm, out[0..8] });
    }
    kv.final(&out);
    all.update(&out);
    std.debug.print("DIGEST kv {x}\n", .{out[0..8]});
    conv.final(&out);
    all.update(&out);
    std.debug.print("DIGEST conv {x}\n", .{out[0..8]});
    all.final(&out);
    std.debug.print("DIGEST all {x}\n", .{out[0..16]});
    return out;
}

/// Graphs captured and replays appended since the process started.
fn counts() [2]u64 {
    return .{ r.dev.replay.captured, r.dev.replay.played };
}

/// The schedule queued, then replayed, in this binary: the same hashes, no graph while queued, graphs replayed after.
pub fn queuedReplayed(rg: anytype, g: r.glue.Geometry, src: []const i32) !void {
    const c0 = counts();
    r.dev.replay.enabled = false;
    std.debug.print("DIGEST queued\n", .{});
    const q = try digest(rg, g, src, wrap_tokens, true);
    const c1 = counts();
    r.dev.replay.enabled = true;
    std.debug.print("DIGEST replayed\n", .{});
    const p = try digest(rg, g, src, wrap_tokens, true);
    const c2 = counts();
    std.debug.print("DIGEST replay: queued run {d} captured, {d} played; replayed run {d} captured, {d} played\n", .{ c1[0] - c0[0], c1[1] - c0[1], c2[0] - c1[0], c2[1] - c1[1] });
    if (c1[0] != c0[0] or c1[1] != c0[1]) return error.QueuedRunReplayed;
    if (c2[0] == c1[0] or c2[1] == c1[1]) return error.ReplayDidNotFire;
    if (!std.mem.eql(u8, &q, &p)) return error.QueuedReplayedDiffer;
    std.debug.print("DIGEST queued = replayed: PASS\n", .{});
}

/// Open, digest, close, twice in one process: the same hashes, and graphs captured and played in each round.
pub fn reopen(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ordinal: ?u32, context: u32, ids: []const i32) !void {
    var first: [32]u8 = undefined;
    for (0..2) |round| {
        const o = try open.open(gpa, io, dir, ordinal, context, 2, 64);
        defer o.deinit();
        const t = o.c.text;
        const rg: bar.Rig(open.F, open.S, @TypeOf(o.loaded)) = .{ .gpa = gpa, .stream = o.stream, .ctx = &o.ctx, .loaded = o.loaded, .k = &o.kern, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .rows = o.rows, .hidden = t.hidden, .slots = o.slots };
        const c0 = counts();
        const h = try digest(rg, try r.glue.Geometry.fromText(t), ids, ids.len, false);
        const c1 = counts();
        std.debug.print("REOPEN round {d}: {d} graphs captured, {d} played\n", .{ round, c1[0] - c0[0], c1[1] - c0[1] });
        if (c1[0] == c0[0] or c1[1] == c0[1]) return error.ReplayDidNotFire;
        if (round == 0) first = h else if (!std.mem.eql(u8, &first, &h)) return error.ReopenDiffers;
    }
    std.debug.print("REOPEN open, digest, close, open, digest: the same hashes, replayed in both: PASS\n", .{});
}
