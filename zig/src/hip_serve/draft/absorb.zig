//! Batched DFlash2 absorb over a shared round's streams: one fc, norm, and per-layer k/v + RoPE pass.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const context = @import("context.zig");
const frame = @import("frame.zig");

const dr = lanes.drafter;
const Ctx = context.Ctx;
const dops = hip.draft_ops;

const Seg = struct {
    ctx: *Ctx,
    taps: u64,
    tap_rows: usize,
    start: u64,
    rows: ?[]const u32,
    skip: usize,
    put: u64,
    n: usize,
    row0: usize = 0,
};

/// Absorbs `items` into their drafter contexts; batches multi-stream decode rounds into one pass.
pub fn run(d: anytype, items: []const dr.Absorb) !void {
    if (items.len == 0) return;
    const dtype: lanes.backend.Features.Dtype = if (d.t.act == .bf16) .bf16 else .f16;
    const row_bytes = d.c.n_taps * d.c.hidden * 2;
    for (items) |it| {
        const o = d.streams.get(it.stream) orelse return error.UnknownStream;
        if (it.offered > 0 and o.ctx.grown > 0) {
            var prefix: [context.most_held + 1]u32 = undefined;
            for (prefix[0..@min(it.follow.len, prefix.len)], 0..) |*x, i| x.* = @intCast(i);
            const kept = it.rows orelse prefix[0..@min(it.follow.len, prefix.len)];
            d.landing.observeTree(it.stream.sampling != null, o.ctx.parents[0..o.ctx.grown], o.ctx.own[0..o.ctx.grown], it.offered, kept);
        }
        o.ctx.grown = 0;
    }
    if (items.len <= 1 or !canBatch(d, items)) {
        for (items) |it| {
            const o = d.streams.get(it.stream) orelse return error.UnknownStream;
            const start = try @import("draft.zig").absorbStart(it, row_bytes, dtype);
            const n = if (it.rows) |rs| rs.len else it.features.rows;
            try d.absorbRows(&o.ctx, it.features.buffer, d.t.taps.rows, start, n, it.rows);
            observeWiden(d, o, it.follow);
        }
        return;
    }
    var segs_buf: [64]Seg = undefined;
    var count: usize = 0;
    var total_rows: usize = 0;
    for (items) |it| {
        const o = d.streams.get(it.stream) orelse return error.UnknownStream;
        const start = try @import("draft.zig").absorbStart(it, row_bytes, dtype);
        const n = if (it.rows) |rs| rs.len else it.features.rows;
        if (it.rows) |rs| if (rs.len != n or n > d.c.window) return error.BadDraftRows;
        observeWiden(d, o, it.follow);
        if (n == 0) continue;
        const span = context.open(&o.ctx, start, n, d.c.window);
        segs_buf[count] = .{
            .ctx = &o.ctx,
            .taps = it.features.buffer,
            .tap_rows = d.t.taps.rows,
            .start = if (it.rows != null) start else span.start,
            .rows = it.rows,
            .skip = @intCast(span.start - start),
            .put = span.start,
            .n = span.n,
        };
        total_rows += span.n;
        count += 1;
    }
    if (total_rows == 0) return;
    const segs = segs_buf[0..count];
    const l = d.layout;
    if (d.queued) try d.t.stream.synchronize();
    const pos = std.mem.bytesAsSlice(i32, d.scalars.bytes[l.absorb..][0 .. 4 * total_rows]);
    var pos_off: usize = 0;
    for (segs) |s| {
        try context.absorbPositions(s.put, @alignCast(pos[pos_off..][0..s.n]));
        pos_off += s.n;
    }
    try hip.raw.upload(d.scalars_dev, l.absorb, d.scalars.bytes[l.absorb..][0 .. 4 * total_rows], d.t.stream.handle);
    d.queued = true;
    const max_pass = @import("draft.zig").absorb_rows;
    var first: usize = 0;
    var pass_rows: usize = 0;
    var pass_pos0: usize = 0;
    for (segs, 0..) |*s, i| {
        if (pass_rows + s.n > max_pass) {
            try pass(d, segs[first..i], pass_rows, d.scalars_dev.base() + l.absorb + 4 * pass_pos0);
            pass_pos0 += pass_rows;
            first = i;
            pass_rows = 0;
        }
        s.row0 = pass_rows;
        pass_rows += s.n;
    }
    if (pass_rows > 0) try pass(d, segs[first..], pass_rows, d.scalars_dev.base() + l.absorb + 4 * pass_pos0);
    for (segs) |s| context.close(s.ctx, .{ .start = s.put, .n = s.n }, d.c.window);
}

fn observeWiden(d: anytype, o: anytype, follow: []const u32) void {
    const was_widened = o.ctx.widen.widened;
    o.ctx.widen.observeSlice(follow);
    if (!was_widened and o.ctx.widen.widened) d.times.widened_streams += 1;
}

fn canBatch(d: anytype, items: []const dr.Absorb) bool {
    if (items.len > 64) return false;
    const max_pass = @import("draft.zig").absorb_rows;
    var total: usize = 0;
    for (items, 0..) |it, i| {
        const n = if (it.rows) |rs| rs.len else it.features.rows;
        if (n > max_pass) return false;
        total += n;
        for (items[0..i]) |prior| if (prior.stream == it.stream) return false;
    }
    return total <= d.c.window;
}

/// One batched absorb pass over `rows` rows across `segs`: shared fc/norm/k/v/qkRope, per-seg gather and ringPut.
fn pass(d: anytype, segs: []const Seg, rows: usize, pos_dev: u64) !void {
    d.arena.reset();
    const o = d.t.ops(&d.arena);
    const net = d.net();
    const c = net.c;
    const width = c.n_taps * c.hidden;
    const taps: hip.ops.Tensor = .{ .ptr = try o.arena.take(rows * width * net.act.size()), .kind = net.act };
    // streams in order with no kept path: one gather and one ring put a layer over all of them
    var whole = segs.len <= dops.pass_most;
    for (segs) |s| whole = whole and s.rows == null;
    if (whole) {
        var p: dops.Pass = .{};
        for (segs) |s| p.add(s.taps, 0, s.start, s.tap_rows, s.n);
        try dops.gatherPass(o, p, width, taps.ptr);
    } else for (segs) |s| {
        const dst = taps.ptr + s.row0 * width * net.act.size();
        if (s.rows) |rs| {
            try dops.gatherRows(o, s.taps, s.tap_rows, s.start, rs[s.skip..][0..s.n], width, dst);
        } else try dops.gatherTaps(o, s.taps, s.tap_rows, s.start, s.n, width, dst);
    }
    const thn: hip.ops.Tensor = .{ .ptr = try o.arena.take(rows * c.hidden * net.act.size()), .kind = net.act };
    if (!(try dops.projectN1RmsTail(o, taps, net.w.fc, null, 0, null, net.w.hidden_norm, null, thn, rows, c.hidden, 0, 0, false, c.eps))) {
        const th = try o.project(taps, net.w.fc, rows, false);
        try o.rms(th, net.w.hidden_norm, thn, rows, c.hidden, c.eps);
    }
    const kvw = c.kvWidth();
    if (whole and o.draftFused() and net.w.kv.n > 0) {
        const kv = try o.project(thn, net.w.kv, rows, false);
        if (kv.kind == net.act) {
            var p: dops.Pass = .{};
            for (segs) |s| {
                const r = frame.rings(c, s.ctx.ring, 0);
                p.add(r[0], r[1], s.put, c.ringRows(), s.n);
            }
            return dops.absorbKvPass(o, kv, net.w.k_norms, pos_dev, p, c.layers, frame.ringLayer(c), c.kv_heads, c.ringRows(), c.theta, c.eps);
        }
    }
    for (net.w.layers, 0..) |layer, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var outs: [4]hip.ops.Tensor = undefined;
        const keys, const values = if (try o.projectGroup(thn, &.{ layer.k, layer.v }, rows, &outs))
            .{ outs[0], outs[1] }
        else
            .{ try o.project(thn, layer.k, rows, false), try o.project(thn, layer.v, rows, false) };
        const k32 = try o.arena.of(f32, rows * kvw);
        try o.qkRope(keys, kvw, dops.head, layer.k_norm, c.eps, rows, c.kv_heads, dops.head, dops.head, c.theta, pos_dev, k32, null, 0);
        if (whole) {
            var p: dops.Pass = .{};
            for (segs) |s| {
                const r = frame.rings(c, s.ctx.ring, i);
                p.add(r[0], r[1], s.put, c.ringRows(), s.n);
            }
            try dops.ringPutPass(o, k32, values, p, kvw, c.ringRows());
        } else for (segs) |s| {
            const r = frame.rings(c, s.ctx.ring, i);
            const v_slice: hip.ops.Tensor = .{ .ptr = values.ptr + s.row0 * kvw * values.kind.size(), .kind = values.kind };
            try dops.ringPut(o, k32 + s.row0 * kvw * 4, v_slice, r[0], r[1], s.n, kvw, s.put, c.ringRows());
        }
    }
}
