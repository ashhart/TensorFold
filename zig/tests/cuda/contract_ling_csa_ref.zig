//! Independent float64/exact CPU references and multi-order sum simulator for Ling-3.3 CSA CUDA kernels.
const std = @import("std");
const core = @import("core");

const c = core.contract.spec;
const g = core.contract.gates;

pub const idx_dim: usize = 128;
pub const csa_ratio: usize = 4;

pub fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

pub fn roundAs(v: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .f32 => @floatCast(@as(f32, @floatCast(v))),
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => @floatCast(c.fromBf16(c.toBf16(@floatCast(v)))),
        .none => v,
    };
}

pub fn sumOrder(vals: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (vals.len == 0) return 0;
    switch (order) {
        .sequential => {
            var s: f64 = 0;
            for (vals) |v| s = roundAs(s + roundAs(v, acc), acc);
            return s;
        },
        .pairwise => {
            if (vals.len == 1) return roundAs(vals[0], acc);
            std.debug.assert(vals.len <= 256);
            var tmp: [256]f64 = undefined;
            var n = vals.len;
            for (vals, 0..) |v, i| tmp[i] = roundAs(v, acc);
            while (n > 1) {
                var out: usize = 0;
                var i: usize = 0;
                while (i + 1 < n) : (i += 2) {
                    tmp[out] = roundAs(tmp[i] + tmp[i + 1], acc);
                    out += 1;
                }
                if (i < n) {
                    tmp[out] = tmp[i];
                    out += 1;
                }
                n = out;
            }
            return tmp[0];
        },
        .strided => {
            var s0: f64 = 0;
            var s1: f64 = 0;
            for (vals, 0..) |v, i| {
                if ((i & 1) == 0) s0 = roundAs(s0 + roundAs(v, acc), acc) else s1 = roundAs(s1 + roundAs(v, acc), acc);
            }
            return roundAs(s0 + s1, acc);
        },
    }
}

pub fn floatKey(v: f32) u32 {
    if (std.math.isNan(v)) return 0;
    const norm: f32 = if (v == 0.0) 0.0 else v;
    const bits: u32 = @bitCast(norm);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits ^ 0x8000_0000);
}

pub fn evalUpdateBlock(
    wk: []const u16,
    wkg: []const u16,
    ape: []const f32,
    kn_w: []const f32,
    kn_b: []const f32,
    inv_freq: []const f32,
    blk: usize,
    rope_base: c_int,
    layernorm: bool,
    weighted: bool,
    eps: f32,
    pos3: ?[]const i32,
    frame_end: usize,
    mrope_delta: i32,
    hw_n: usize,
    acc: ?c.Accum,
    order: g.Order,
    dst: []f64,
    rope_mag: []f64,
    mag: ?[]f64,
) void {
    var pv: [idx_dim]f64 = undefined;
    for (0..idx_dim) |d| {
        var pooled: f64 = 0;
        if (weighted) {
            var lg: [csa_ratio]f64 = undefined;
            var m: f64 = -std.math.inf(f64);
            for (0..csa_ratio) |j| {
                lg[j] = bf(wkg[(blk * csa_ratio + j) * idx_dim + d]) + ape[j * idx_dim + d];
                if (!std.math.isNan(lg[j]) and lg[j] > m) m = lg[j];
            }
            var ws: [csa_ratio]f64 = undefined;
            var wsum: f64 = 0;
            for (0..csa_ratio) |j| {
                ws[j] = @exp(lg[j] - m);
                wsum += ws[j];
            }
            for (0..csa_ratio) |j| pooled += bf(wk[(blk * csa_ratio + j) * idx_dim + d]) * (ws[j] / wsum);
        } else {
            var s: f64 = 0;
            for (0..csa_ratio) |j| s += bf(wk[(blk * csa_ratio + j) * idx_dim + d]);
            pooled = 0.25 * s;
        }
        pv[d] = bf(c.toBf16(@floatCast(pooled)));
    }
    const mean: f64 = if (!layernorm) 0.0 else blk_m: {
        const sum = if (acc) |k| sumOrder(&pv, k, order) else sumOrder(&pv, .none, .sequential);
        break :blk_m sum / 128.0;
    };
    var sq: [idx_dim]f64 = undefined;
    for (0..idx_dim) |d| {
        const diff = pv[d] - mean;
        sq[d] = diff * diff;
    }
    const var_sum = if (acc) |k| sumOrder(&sq, if (k == .f32) .f32 else k, order) else sumOrder(&sq, .none, .sequential);
    const rstd = 1.0 / @sqrt(var_sum / 128.0 + @as(f64, eps));
    var nv: [idx_dim]f64 = undefined;
    for (0..idx_dim) |d| {
        const normed = if (layernorm) (pv[d] - mean) * rstd * kn_w[d] + kn_b[d] else pv[d] * rstd * kn_w[d];
        nv[d] = bf(c.toBf16(@floatCast(normed)));
    }
    for (0..idx_dim) |d| {
        if (d < 64) {
            const pi = d >> 1;
            const x0 = nv[2 * pi];
            const x1 = nv[2 * pi + 1];
            const axis: usize = if (hw_n > 0 and hw_n <= 32) (if (pi < hw_n) (if ((pi & 1) == 0) 1 else 2) else 0) else 0;
            const seq_p: i64 = @intCast(blk * csa_ratio);
            const rp: i64 = if (pos3 != null and seq_p >= 0 and seq_p < @as(i64, @intCast(frame_end)))
                @as(i64, pos3.?[@as(usize, @intCast(seq_p)) * 3 + axis]) + rope_base
            else
                seq_p + mrope_delta + rope_base;
            const ang: f64 = @as(f64, inv_freq[pi]) * @as(f64, @floatFromInt(rp));
            const sv = @sin(ang);
            const cv = @cos(ang);
            const rot = if ((d & 1) == 0) x0 * cv - x1 * sv else x1 * cv + x0 * sv;
            dst[d] = if (acc != null) bf(c.toBf16(@floatCast(rot))) else rot;
            rope_mag[d] = @abs(x0) + @abs(x1);
        } else {
            dst[d] = nv[d];
            rope_mag[d] = @abs(nv[d]);
        }
        if (mag) |m| m[d] = rope_mag[d];
    }
}

pub fn evalScore(
    q: []const u16,
    w: []const u16,
    kc: []const u16,
    r: usize,
    blk: usize,
    heads: usize,
    acc: ?c.Accum,
    order: g.Order,
) struct { val: f64, mag: f64 } {
    var h_terms: [64]f64 = undefined;
    var mag: f64 = 0;
    for (0..heads) |h| {
        var d_terms: [idx_dim]f64 = undefined;
        var d_mag: f64 = 0;
        for (0..idx_dim) |d| {
            const p = bf(q[(r * heads + h) * idx_dim + d]) * bf(kc[blk * idx_dim + d]);
            d_terms[d] = p;
            d_mag += @abs(p);
        }
        const dot = if (acc) |k| sumOrder(&d_terms, k, order) else sumOrder(&d_terms, .none, .sequential);
        const wt = bf(w[r * heads + h]);
        if (dot > 0.0) {
            h_terms[h] = dot * wt;
            mag += d_mag * @abs(wt);
        } else {
            h_terms[h] = 0.0;
        }
    }
    const total = if (acc) |k| sumOrder(h_terms[0..heads], k, order) else sumOrder(h_terms[0..heads], .none, .sequential);
    return .{ .val = total, .mag = mag };
}

pub fn computeTopkRef(
    a: std.mem.Allocator,
    scores: []const f32,
    rows: usize,
    max_blks: usize,
    budget: usize,
    pos0: usize,
    tok_w: usize,
    want_tokens: []i32,
    want_counts: []i32,
) !void {
    const Item = struct { key: u32, blk: usize };
    const items = try a.alloc(Item, max_blks);
    defer a.free(items);
    const picked = try a.alloc(usize, budget);
    defer a.free(picked);
    for (0..rows) |r| {
        const total_vis = pos0 + r + 1;
        const n_complete = @min(total_vis / csa_ratio, max_blks);
        const trail_start = n_complete * csa_ratio;
        const trail_n = @min(total_vis - trail_start, tok_w - budget * csa_ratio);
        const dst = want_tokens[r * tok_w ..][0..tok_w];
        if (n_complete <= budget) {
            for (0..total_vis) |i| dst[i] = @intCast(i);
            want_counts[r] = @intCast(total_vis);
            continue;
        }
        const sc = scores[r * max_blks ..][0..n_complete];
        for (0..n_complete) |b| items[b] = .{ .key = floatKey(sc[b]), .blk = b };
        std.mem.sort(Item, items[0..n_complete], {}, struct {
            fn lt(_: void, x: Item, y: Item) bool {
                return if (x.key != y.key) x.key > y.key else x.blk < y.blk;
            }
        }.lt);
        for (0..budget) |i| picked[i] = items[i].blk;
        std.mem.sort(usize, picked, {}, std.sort.asc(usize));
        for (picked, 0..) |b, bi| {
            for (0..csa_ratio) |j| dst[bi * csa_ratio + j] = @intCast(b * csa_ratio + j);
        }
        for (0..trail_n) |j| dst[budget * csa_ratio + j] = @intCast(trail_start + j);
        want_counts[r] = @intCast(budget * csa_ratio + trail_n);
    }
}
