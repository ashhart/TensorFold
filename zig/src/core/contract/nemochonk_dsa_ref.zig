//! NemoChonk DSA decode in float64: online softmax MQA, split-K partials, and the merge.
const std = @import("std");
const c = @import("contract.zig");
const gates = @import("gates.zig");

pub const head_dim = 256;
pub const heads = 16;
pub const scale: f64 = 0.0625;
pub const kv_elems = 512;
pub const partial_stride = head_dim + 2;

pub const Kind = enum { direct, attend, merge };

pub const Call = struct {
    kind: Kind,
    rows: usize,
    keys: usize,
    splits: usize,
    sparse: bool,
    qkv_stride: usize,
};

pub fn depth(shape: c.Shape) usize {
    return shape.k * head_dim + 32;
}

pub fn mergeDepth(shape: c.Shape) usize {
    const splits: usize = if (shape.k <= 64) 1 else if (shape.k <= 256) 4 else 16;
    return splits + 8;
}

fn bf16(x: f32) f64 {
    return c.fromBf16(c.toBf16(x));
}

fn add(acc: c.Accum, a: f64, b: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(a)) + @as(f32, @floatCast(b)),
        .f16 => @as(f16, @floatCast(a)) + @as(f16, @floatCast(b)),
        .bf16 => bf16(@as(f32, @floatCast(a)) + @as(f32, @floatCast(b))),
        .none => a + b,
    };
}

fn keyIndex(sparse: bool, idx: []const u32, row: usize, keys: usize, i: usize) usize {
    if (!sparse) return i;
    return idx[row * keys + i];
}

/// Online softmax MQA for one row and one head, matching the kernel's fp32 recurrence in float64.
pub fn attendHead(
    q: []const f32,
    kv: []const f32,
    idx: []const u32,
    call: Call,
    row: usize,
    head: usize,
    k_beg: usize,
    k_end: usize,
    acc: c.Accum,
    out: []f64,
    mag: ?[]f64,
) void {
    var qv: [head_dim]f64 = undefined;
    const q_base = row * call.qkv_stride + head * head_dim;
    for (0..head_dim) |d| qv[d] = @as(f64, q[q_base + d]) * scale;
    var m: f64 = -std.math.inf(f64);
    var l: f64 = 0;
    var o: [head_dim]f64 = @splat(0);
    var mabs: f64 = 0;
    var i = k_beg;
    while (i < k_end) : (i += 1) {
        const key = keyIndex(call.sparse, idx, row, call.keys, i);
        const kv_base = key * kv_elems;
        var score: f64 = 0;
        var score_mag: f64 = 0;
        for (0..head_dim) |d| {
            const term = qv[d] * @as(f64, kv[kv_base + d]);
            score = add(acc, score, term);
            score_mag += @abs(term);
        }
        const nm = @max(m, score);
        const e_old = if (m == -std.math.inf(f64)) 0 else @exp(m - nm);
        const e_new = @exp(score - nm);
        l = l * e_old + e_new;
        for (0..head_dim) |d| o[d] = o[d] * e_old + e_new * @as(f64, kv[kv_base + head_dim + d]);
        m = nm;
        mabs = @max(mabs, score_mag);
    }
    const inv = if (l > 0) 1.0 / l else 0;
    for (0..head_dim) |d| {
        out[d] = if (call.kind == .attend) o[d] else o[d] * inv;
        if (mag) |mm| mm[d] = mabs;
    }
    if (call.kind == .attend) {
        out[head_dim] = m;
        out[head_dim + 1] = l;
        if (mag) |mm| {
            mm[head_dim] = mabs;
            mm[head_dim + 1] = mabs;
        }
    }
}

pub fn splitRange(keys: usize, splits: usize, split: usize) struct { beg: usize, end: usize } {
    const row_splits = if (keys <= 64) 1 else if (keys <= 256) @min(splits, 4) else splits;
    const chunk = (keys + row_splits - 1) / row_splits;
    const beg = split * chunk;
    const end = @min(keys, beg + chunk);
    return .{ .beg = beg, .end = end };
}

pub fn mergeHead(partial: []const f64, splits: usize, out: []f64, mag: ?[]f64) void {
    var mmax: f64 = -std.math.inf(f64);
    for (0..splits) |s| {
        const ms = partial[s * partial_stride + head_dim];
        if (std.math.isNan(ms)) {
            for (0..head_dim) |d| {
                out[d] = std.math.nan(f64);
                if (mag) |mm| mm[d] = 1;
            }
            return;
        }
        mmax = @max(mmax, ms);
    }
    var ltot: f64 = 0;
    var acc: [head_dim]f64 = @splat(0);
    var mabs: f64 = 0;
    for (0..splits) |s| {
        const ms = partial[s * partial_stride + head_dim];
        const ls = partial[s * partial_stride + head_dim + 1];
        if (ls > 0) {
            const w = @exp(ms - mmax);
            ltot += ls * w;
            for (0..head_dim) |d| {
                const term = partial[s * partial_stride + d] * w;
                acc[d] += term;
                if (std.math.isNan(partial[s * partial_stride + d])) acc[d] = std.math.nan(f64);
                mabs += @abs(term);
            }
        }
    }
    const inv = if (ltot > 0) 1.0 / ltot else 0;
    for (0..head_dim) |d| {
        out[d] = acc[d] * inv;
        if (mag) |mm| mm[d] = mabs;
    }
}

pub fn count(call: Call) usize {
    return switch (call.kind) {
        .direct, .merge => call.rows * heads * head_dim,
        .attend => call.rows * heads * call.splits * partial_stride,
    };
}
