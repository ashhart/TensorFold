//! NemoChonk DSA decode in float64: online softmax MQA, split-K partials and the merge, with their fixtures and bounds.
const std = @import("std");
const c = @import("contract.zig");
const rows_ = @import("rows.zig");

pub const head_dim = 256;
pub const heads = 16;
pub const scale: f64 = 0.0625;
pub const kv_elems = 2 * head_dim;
pub const partial_stride = head_dim + 2;
/// The indexer's selection: a context past it attends to this many chosen keys.
pub const topk = 2048;

const u = 0x1p-24;
/// The most roundings a score's sum takes in any order: a lane's 8 fmas, then up to 31 adds across 32 lanes.
const dot_depth = 8 + 31;
/// Metal's documented most for precise::exp, 4 ulps, in units of u.
const exp_units = 8;

pub const Kind = enum { direct, attend, merge };

/// A prepared call: `context` cached keys a slot, a row's slot being its index modulo `slots`.
pub const Call = struct {
    kind: Kind,
    rows: usize,
    context: usize,
    splits: usize,
    slots: usize = 1,

    pub fn sparse(x: Call) bool {
        return x.context > topk;
    }

    pub fn keys(x: Call) usize {
        return @min(x.context, topk);
    }
};

/// Row `row`'s i-th selected key: distinct over a context, out of order, and past topk for some i.
pub fn selected(context: usize, row: usize, i: usize) usize {
    const step: usize = for ([_]usize{ 7, 11, 13, 17, 19 }) |p| {
        if (context % p != 0) break p;
    } else 1;
    return (i * step + row * 5) % context;
}

/// The most roundings in a chain of the output's sums; the derived bound replaces the generic one it feeds.
pub fn depth(shape: c.Shape) usize {
    return dot_depth + 2 * @min(shape.k, topk);
}

pub fn mergeDepth(shape: c.Shape) usize {
    return splitCount(shape.k) + 2;
}

pub fn splitCount(context: usize) usize {
    return if (context <= 64) 1 else if (context <= 256) 4 else 16;
}

fn round(acc: c.Accum, v: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .none => v,
    };
}

/// One row and head over keys [beg, end): `err` gets each output's fp32 error before its store; `acc` .none is float64.
pub fn attendHead(q: []const f32, kv: []const f32, call: Call, row: usize, head: usize, beg: usize, end: usize, acc: c.Accum, order: rows_.Order, out: []f64, err: ?[]f64) void {
    const qv = q[row * (heads * head_dim + 2 * head_dim) + head * head_dim ..][0..head_dim];
    const slot = kv[(row % call.slots) * call.context * kv_elems ..];
    var m: f64 = -std.math.inf(f64);
    var l: f64 = 0;
    var o: [head_dim]f64 = @splat(0);
    var o_abs: [head_dim]f64 = @splat(0);
    var most: f64 = 0;
    var least: f64 = std.math.inf(f64);
    var raised: f64 = 0;
    var terms: [head_dim]f64 = undefined;
    for (beg..@max(beg, end)) |i| {
        const key = if (call.sparse()) selected(call.context, row, i) else i;
        const k = slot[key * kv_elems ..][0..head_dim];
        const v = slot[key * kv_elems + head_dim ..][0..head_dim];
        var size: f64 = 0;
        for (&terms, qv, k) |*t, a, b| {
            t.* = @as(f64, a) * scale * @as(f64, b);
            size += @abs(t.*);
        }
        const score = rows_.sumIn(acc, order, &terms);
        const nm = @max(m, score);
        const e_old = if (m == -std.math.inf(f64)) 0 else @exp(m - nm);
        const e_new = @exp(score - nm);
        l = round(acc, l * e_old + e_new);
        for (&o, &o_abs, v) |*x, *y, b| {
            x.* = round(acc, x.* * e_old + e_new * @as(f64, b));
            y.* = y.* * e_old + e_new * @abs(@as(f64, b));
        }
        raised += @floatFromInt(@intFromBool(nm != m));
        m = nm;
        most = @max(most, size);
        least = @min(least, score);
    }
    const inv = if (l > 0) 1.0 / l else 0;
    const direct = call.kind == .direct;
    for (out[0..head_dim], o) |*x, y| x.* = if (direct) y * inv else y;
    if (!direct) {
        out[head_dim] = m;
        out[head_dim + 1] = l;
    }
    const e = err orelse return;
    // a weight's relative error: its score's and the maximum's, the rounded exponents, each exp, each key's fma
    const score_err = c.gamma(dot_depth, u) * most;
    const n: f64 = @floatFromInt(end -| beg);
    const w = 2 * score_err + u * (2 * (m - least) + exp_units * (raised + 1) + 2 * n);
    for (e[0..head_dim], o_abs) |*x, y| x.* = if (direct) (2 * w + 4 * u) * y * inv else w * y;
    if (!direct) {
        e[head_dim] = score_err;
        e[head_dim + 1] = w * l;
    }
    for (e) |*x| if (!std.math.isFinite(x.*)) {
        x.* = 0; // an empty split's -inf, which must match exactly
    };
}

/// Split `split`'s keys: the split count follows the context, the chunk the keys attended.
pub fn splitRange(call: Call, split: usize) struct { beg: usize, end: usize } {
    const row_splits = @min(call.splits, splitCount(call.context));
    const chunk = (call.keys() + row_splits - 1) / row_splits;
    const beg = split * chunk;
    return .{ .beg = beg, .end = @min(call.keys(), beg + chunk) };
}

/// One head's split partials merged with every sum in `acc`; `err` gets each output's fp32 error before its store.
pub fn mergeHead(partial: []const f64, splits: usize, acc: c.Accum, order: rows_.Order, out: []f64, err: ?[]f64) void {
    var mmax: f64 = -std.math.inf(f64);
    for (0..splits) |s| mmax = @max(mmax, partial[s * partial_stride + head_dim]);
    var w: [16]f64 = @splat(0);
    var each: [16]f64 = @splat(0); // a weighted term's relative error: its exponent, its exp, the chain
    var terms: [16]f64 = @splat(0);
    var l_err: f64 = 0;
    for (0..splits) |s| {
        const ls = partial[s * partial_stride + head_dim + 1];
        if (!(ls > 0)) continue;
        const below = partial[s * partial_stride + head_dim] - mmax;
        w[s] = @exp(below);
        each[s] = u * (@abs(below) + exp_units + 2 + @as(f64, @floatFromInt(splits)));
        terms[s] = ls * w[s];
        l_err += terms[s] * each[s];
    }
    const ltot = rows_.sumIn(acc, order, terms[0..splits]);
    const inv = if (ltot > 0) 1.0 / ltot else 0;
    for (0..head_dim) |d| {
        var size: f64 = 0;
        for (0..splits) |s| {
            const live = partial[s * partial_stride + head_dim + 1] > 0;
            terms[s] = if (live) partial[s * partial_stride + d] * w[s] else 0;
            size += @abs(terms[s]) * each[s];
        }
        out[d] = rows_.sumIn(acc, order, terms[0..splits]) * inv;
        if (err) |e| e[d] = (size + @abs(out[d]) * l_err) * inv + 4 * u * @abs(out[d]);
    }
}

pub fn count(call: Call) usize {
    return switch (call.kind) {
        .direct, .merge => call.rows * heads * head_dim,
        .attend => call.rows * heads * call.splits * partial_stride,
    };
}

/// Scores of 192 on every fourth key and -192 on the rest: ones between +-32768 pairs, exact in fp32, lost below it.
pub fn stressAttention(q: []f32, kv: []f32) void {
    @memset(q, 1024);
    for (kv, 0..) |*x, i| {
        const d = i % head_dim;
        const wins = (i / kv_elems) % 4 == 1;
        const value: f32 = @floatFromInt(8 * (d % 8 + 1));
        x.* = if (i % kv_elems >= head_dim) (if (wins) value else -value) else switch (d % 8) {
            0 => 512,
            7 => -512,
            else => if (wins) 0x1p-6 else -0x1p-6,
        };
    }
}

/// Equal-weight partials 1, 2^-12, -1, 0 (scaled by output): exact in fp32, their small term lost in fp16 and bf16.
pub fn stressMerge(partial: []f32) void {
    for (partial, 0..) |*x, i| {
        const d = i % partial_stride;
        const unit: f32 = switch ((i / partial_stride) % 4) {
            0 => 1,
            1 => 0x1p-12,
            2 => -1,
            else => 0,
        };
        x.* = if (d == head_dim) 0 else if (d == head_dim + 1) 1 else unit * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(d % 4)));
    }
}

test "NemoChonk DSA: the merge's stress partials tell fp16 and bf16 sums from fp32 in every order" {
    var raw: [16 * partial_stride]f32 = undefined;
    stressMerge(&raw);
    var partial: [raw.len]f64 = undefined;
    for (&partial, raw) |*x, v| x.* = v;
    for ([_]usize{ 4, 16 }) |splits| for ([_]rows_.Order{ .sequential, .pairwise, .strided }) |order| {
        var out: [head_dim]f64 = undefined;
        mergeHead(&partial, splits, .none, order, &out, null);
        try std.testing.expectEqual(@as(f64, 0x1p-14), out[0]);
        mergeHead(&partial, splits, .f32, order, &out, null);
        try std.testing.expectEqual(@as(f64, 0x1p-14), out[0]);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            mergeHead(&partial, splits, acc, order, &out, null);
            for (out) |x| try std.testing.expectEqual(@as(f64, 0), x);
        }
    };
}

test "NemoChonk DSA: the attention's stress scores hold in fp32 and vanish in fp16 and bf16" {
    const a = std.testing.allocator;
    const q = try a.alloc(f32, (heads + 2) * head_dim);
    defer a.free(q);
    const kv = try a.alloc(f32, 8 * kv_elems);
    defer a.free(kv);
    stressAttention(q, kv);
    const call: Call = .{ .kind = .direct, .rows = 1, .context = 8, .splits = 1 };
    for ([_]rows_.Order{ .sequential, .pairwise, .strided }) |order| {
        var out: [head_dim]f64 = undefined;
        for ([_]c.Accum{ .none, .f32 }) |acc| {
            attendHead(q, kv, call, 0, 0, 0, 8, acc, order, &out, null);
            for (out, 0..) |x, d| try std.testing.expectEqual(@as(f64, @floatFromInt(8 * (d % 8 + 1))), x);
        }
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            attendHead(q, kv, call, 0, 0, 0, 8, acc, order, &out, null);
            for (out, 0..) |x, d| try std.testing.expect(!(x > @as(f64, @floatFromInt(4 * (d % 8 + 1)))));
        }
    }
}

test "NemoChonk DSA: the float64 reference keeps a score fp32 sums would lose" {
    const a = std.testing.allocator;
    const q = try a.alloc(f32, (heads + 2) * head_dim);
    defer a.free(q);
    const kv = try a.alloc(f32, 2 * kv_elems);
    defer a.free(kv);
    @memset(q, 16);
    @memset(kv, 0);
    kv[0] = 0x1p20;
    kv[1] = 0x1p-4;
    kv[2] = -0x1p20;
    kv[head_dim] = 1;
    const call: Call = .{ .kind = .direct, .rows = 1, .context = 2, .splits = 1 };
    var out: [head_dim]f64 = undefined;
    attendHead(q, kv, call, 0, 0, 0, 2, .none, .sequential, &out, null);
    try std.testing.expectApproxEqAbs(1.0 / (1.0 + @exp(@as(f64, -0x1p-4))), out[0], 1e-15);
    attendHead(q, kv, call, 0, 0, 0, 2, .f32, .sequential, &out, null);
    try std.testing.expectEqual(@as(f64, 0.5), out[0]);
}

test "NemoChonk DSA: a sparse selection is distinct, leaves the dense prefix, and the splits cover it once" {
    for ([_]usize{ topk + 1, 3000, 3003 }) |context| for (0..3) |row| {
        var seen: [3003]bool = @splat(false);
        var past: usize = 0;
        for (0..topk) |i| {
            const key = selected(context, row, i);
            try std.testing.expect(!seen[key]);
            seen[key] = true;
            past += @intFromBool(key >= topk);
        }
        try std.testing.expect(past > 0);
    };
    for ([_]usize{ 65, 256, 257, topk, topk + 1, 3000 }) |context| {
        const call: Call = .{ .kind = .attend, .rows = 1, .context = context, .splits = splitCount(context) };
        var next: usize = 0;
        for (0..call.splits) |s| {
            const r = splitRange(call, s);
            if (r.beg >= r.end) continue;
            try std.testing.expectEqual(next, r.beg);
            next = r.end;
        }
        try std.testing.expectEqual(call.keys(), next);
    }
}
