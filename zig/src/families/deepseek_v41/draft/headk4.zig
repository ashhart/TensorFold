//! HeadK4, opt-in and off by default: a calibrated 4-bit copy of DSpark's draft-only Markov head.
const std = @import("std");
const Allocator = std.mem.Allocator;

extern "c" fn exp(x: f64) f64;

pub const Config = struct {
    /// Off unless asked for: `build` makes nothing and the drafter keeps its bf16 Markov head.
    on: bool = false,
    /// Columns that share one scale: even, and a divisor of the head's rank.
    group: u32 = 32,
    /// Clip ratios a group tries, (20 - i) / 20 for i < steps; the first with the least weighted error wins.
    steps: u32 = 10,
};

pub const max_steps = 20;

pub const Error = error{ HeadK4Shape, HeadK4Value, OutOfMemory };

pub fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// [rows, cols] int4 values in -7..7, two's complement nibbles (even column low), times one f16 scale a group.
pub const Table = struct {
    rows: usize,
    cols: usize,
    group: usize,
    nib: []u8,
    scale: []f16,

    pub fn deinit(t: Table, gpa: Allocator) void {
        gpa.free(t.nib);
        gpa.free(t.scale);
    }

    pub fn q(t: Table, r: usize, c: usize) i4 {
        const byte = t.nib[(r * t.cols + c) / 2];
        const bits: u4 = @truncate(if (c % 2 == 0) byte else byte >> 4);
        return @bitCast(bits);
    }

    /// `q * scale` in f32, exact: a 4-bit integer times an 11-bit significand.
    pub fn at(t: Table, r: usize, c: usize) f32 {
        const s: f32 = t.scale[(r * t.cols + c) / t.group];
        return @as(f32, @floatFromInt(t.q(r, c))) * s;
    }

    pub fn bytes(t: Table) usize {
        return t.nib.len + t.scale.len * @sizeOf(f16);
    }
};

/// A table's bytes before allocating it: half a byte a value plus one f16 a group.
pub fn bytesOf(rows: usize, cols: usize, group: usize) usize {
    return rows * cols / 2 + rows * (cols / group) * @sizeOf(f16);
}

/// A value's code under scale `s`: x / s rounded half away from zero, clamped to -7..7; a zero scale codes 0.
pub fn code(x: f32, s: f16) i4 {
    if (s == 0) return 0;
    const v = std.math.clamp(@round(x / @as(f32, s)), -7.0, 7.0);
    return @intFromFloat(v);
}

/// Sum of w[j] * (x[j] - code * s)^2 over a group in index order (w null: every weight 1).
pub fn groupError(xs: []const u16, w: ?[]const f64, s: f16) f64 {
    var acc: f64 = 0.0;
    for (xs, 0..) |b, j| {
        const x = bf16(b);
        const d: f64 = @as(f64, x) - @as(f64, @as(f32, @floatFromInt(code(x, s))) * @as(f32, s));
        acc += (if (w) |ws| ws[j] else 1.0) * d * d;
    }
    return acc;
}

/// The group's scale: f16(amax * ratio / 7) over the clip ratios, least error first; null if every one overflows.
pub fn calibrate(steps: u32, xs: []const u16, w: ?[]const f64) ?f16 {
    var amax: f32 = 0.0;
    for (xs) |b| amax = @max(amax, @abs(bf16(b)));
    if (amax == 0.0) return 0.0;
    var best: ?f16 = null;
    var best_err = std.math.inf(f64);
    var underflow = false;
    for (0..steps) |i| {
        const ratio = @as(f32, @floatFromInt(20 - i)) / 20.0;
        const s: f16 = @floatCast(amax * ratio / 7.0);
        if (!std.math.isFinite(s)) continue;
        if (s == 0) {
            underflow = true;
            continue;
        }
        const e = groupError(xs, w, s);
        if (e < best_err) {
            best = s;
            best_err = e;
        }
    }
    return best orelse if (underflow) 0.0 else null;
}

/// bf16 [rows, cols] to a Table, each group calibrated under its columns' `importance` (null: unweighted).
pub fn quantize(gpa: Allocator, cfg: Config, src: []const u16, rows: usize, cols: usize, importance: ?[]const f64) Error!Table {
    const g: usize = cfg.group;
    if (g < 2 or g % 2 != 0 or cols == 0 or cols % g != 0 or rows == 0) return error.HeadK4Shape;
    if (cfg.steps == 0 or cfg.steps > max_steps) return error.HeadK4Shape;
    const n = std.math.mul(usize, rows, cols) catch return error.HeadK4Shape;
    if (src.len != n) return error.HeadK4Shape;
    if (importance) |w| {
        if (w.len != cols) return error.HeadK4Shape;
        for (w) |x| if (!(x >= 0.0) or !std.math.isFinite(x)) return error.HeadK4Value;
    }
    for (src) |b| if (!std.math.isFinite(bf16(b))) return error.HeadK4Value;
    const nib = try gpa.alloc(u8, n / 2);
    errdefer gpa.free(nib);
    const scale = try gpa.alloc(f16, n / g);
    errdefer gpa.free(scale);
    @memset(nib, 0);
    for (scale, 0..) |*s, gi| {
        const xs = src[gi * g ..][0..g];
        const w = if (importance) |im| im[(gi * g) % cols ..][0..g] else null;
        s.* = calibrate(cfg.steps, xs, w) orelse return error.HeadK4Value;
        for (xs, gi * g..) |b, i| {
            const bits: u8 = @as(u4, @bitCast(code(bf16(b), s.*)));
            nib[i / 2] |= if (i % 2 == 0) bits else bits << 4;
        }
    }
    return .{ .rows = rows, .cols = cols, .group = g, .nib = nib, .scale = scale };
}

/// Per column, the sum over rows of counts[r] * x^2 (counts null: 1): the calibration's expected squared input.
pub fn columnEnergy(gpa: Allocator, src: []const u16, rows: usize, cols: usize, counts: ?[]const u32) Error![]f64 {
    const n = std.math.mul(usize, rows, cols) catch return error.HeadK4Shape;
    if (cols == 0 or src.len != n) return error.HeadK4Shape;
    if (counts) |c| if (c.len != rows) return error.HeadK4Shape;
    const out = try gpa.alloc(f64, cols);
    @memset(out, 0.0);
    for (0..rows) |r| {
        const k: f64 = if (counts) |c| @floatFromInt(c[r]) else 1.0;
        for (out, src[r * cols ..][0..cols]) |*o, b| o.* += k * @as(f64, bf16(b)) * @as(f64, bf16(b));
    }
    return out;
}

/// 10 log10(signal / noise) of a table against its bf16 source, in dB (+inf when exact).
pub fn sqnr(src: []const u16, t: Table) f64 {
    var sig: f64 = 0.0;
    var noise: f64 = 0.0;
    for (0..t.rows) |r| for (0..t.cols) |c| {
        const x: f64 = bf16(src[r * t.cols + c]);
        const d = x - @as(f64, t.at(r, c));
        sig += x * x;
        noise += d * d;
    };
    if (noise == 0.0) return std.math.inf(f64);
    return 10.0 * std.math.log10(sig / noise);
}

/// The Markov head's tables in K4 (markov_head.embed, markov_head.head), the confidence projection borrowed.
pub const Head = struct {
    w1: Table,
    w2: Table,
    rank: u32,
    conf: ?[]const f32 = null,

    pub fn deinit(h: Head, gpa: Allocator) void {
        h.w1.deinit(gpa);
        h.w2.deinit(gpa);
    }

    pub fn bytes(h: Head) usize {
        return h.w1.bytes() + h.w2.bytes();
    }

    /// w2[id] . w1[prev] as dspark's `bias`: f32 products of the exact values, an f32 sum in rank order.
    pub fn bias(h: Head, prev: u32, id: u32) f32 {
        var acc: f32 = 0.0;
        for (0..h.rank) |r| acc += h.w1.at(prev, r) * h.w2.at(id, r);
        return acc;
    }

    const vlanes = 8;
    const Vec = @Vector(vlanes, f32);

    /// z = base + bias after `prev` (-inf where id < 0); 8 lanes, each summed in rank order: same bits.
    pub fn markovZ(h: Head, ids: []const i32, base: []const f32, prev: u32, z: []f32) void {
        if (ids.len == 0) return;
        const g = h.w1.group;
        const cols: usize = h.rank;
        if (g < 2 or g % 2 != 0 or h.w2.group != g or h.w1.cols != cols or h.w2.cols != cols or cols % g != 0) {
            for (ids, base, z) |id, b, *o| o.* = if (id < 0) -std.math.inf(f32) else b + h.bias(prev, @intCast(id));
            return;
        }
        const n_groups = cols / g;
        const half_cols = cols / 2;
        const g2 = g / 2;
        const prev_u: usize = prev;
        const a_nib = h.w1.nib[prev_u * half_cols ..][0..half_cols];
        const a_sc = h.w1.scale[prev_u * n_groups ..][0..n_groups];
        var c0: usize = 0;
        while (c0 < ids.len) : (c0 += vlanes) {
            const nc = @min(vlanes, ids.len - c0);
            var b_nib: [vlanes][*]const u8 = undefined;
            var b_sc: [vlanes][*]const f16 = undefined;
            for (0..vlanes) |j| {
                const id = if (j < nc) ids[c0 + j] else -1;
                if (id < 0) {
                    b_nib[j] = a_nib.ptr;
                    b_sc[j] = a_sc.ptr;
                } else {
                    const u: usize = @intCast(id);
                    b_nib[j] = h.w2.nib[u * half_cols ..].ptr;
                    b_sc[j] = h.w2.scale[u * n_groups ..].ptr;
                }
            }
            var acc: Vec = @splat(0.0);
            for (0..n_groups) |gi| {
                const s1: f32 = a_sc[gi];
                var s2: Vec = undefined;
                inline for (0..vlanes) |j| s2[j] = b_sc[j][gi];
                const byte0 = gi * g2;
                for (0..g2) |bi| {
                    const ab = a_nib[byte0 + bi];
                    const a_lo: f32 = @as(f32, @floatFromInt(@as(i4, @bitCast(@as(u4, @truncate(ab)))))) * s1;
                    const a_hi: f32 = @as(f32, @floatFromInt(@as(i4, @bitCast(@as(u4, @truncate(ab >> 4)))))) * s1;
                    var b_lo_q: Vec = undefined;
                    var b_hi_q: Vec = undefined;
                    inline for (0..vlanes) |j| {
                        const bb = b_nib[j][byte0 + bi];
                        b_lo_q[j] = @floatFromInt(@as(i4, @bitCast(@as(u4, @truncate(bb)))));
                        b_hi_q[j] = @floatFromInt(@as(i4, @bitCast(@as(u4, @truncate(bb >> 4)))));
                    }
                    acc += @as(Vec, @splat(a_lo)) * (b_lo_q * s2);
                    acc += @as(Vec, @splat(a_hi)) * (b_hi_q * s2);
                }
            }
            const sums: [vlanes]f32 = acc;
            for (0..nc) |j| {
                const id = ids[c0 + j];
                z[c0 + j] = if (id < 0) -std.math.inf(f32) else base[c0 + j] + sums[j];
            }
        }
    }

    /// dspark's `confidenceAfter` over the K4 w1: the hidden part, the Markov part in rank order, the sigmoid.
    pub fn confidenceAfter(h: Head, hid_part: f32, d: usize, prev: u32) f32 {
        const cw = h.conf orelse return 0.5;
        var acc = hid_part;
        for (cw[d..][0..h.rank], 0..) |w, r| acc += h.w1.at(prev, r) * w;
        return @floatCast(1.0 / (1.0 + exp(-@as(f64, acc))));
    }
};

/// The K4 head of bf16 tables [vocab, rank]; off, null with nothing allocated. `counts` weigh calibration tokens.
pub fn build(gpa: Allocator, cfg: Config, w1: []const u16, w2: []const u16, vocab: usize, rank: u32, conf: ?[]const f32, counts: ?[]const u32) Error!?Head {
    if (!cfg.on) return null;
    var imp1: ?[]f64 = null;
    var imp2: ?[]f64 = null;
    defer if (imp1) |x| gpa.free(x);
    defer if (imp2) |x| gpa.free(x);
    // A w2 error meets w1[prev] in the bias, and a w1 error meets w2[id]: each weighs the other's column energy.
    if (counts != null) {
        imp1 = try columnEnergy(gpa, w2, vocab, rank, counts);
        imp2 = try columnEnergy(gpa, w1, vocab, rank, counts);
    }
    const t1 = try quantize(gpa, cfg, w1, vocab, rank, imp1);
    errdefer t1.deinit(gpa);
    const t2 = try quantize(gpa, cfg, w2, vocab, rank, imp2);
    return .{ .w1 = t1, .w2 = t2, .rank = rank, .conf = conf };
}

/// dspark's `chain` over a K4 head: `hp` each row's hidden confidence part, `picker.pick(scratch, ids, z, i)`.
pub fn chain(scratch: Allocator, h: Head, ids: []const i32, base: []const f32, c: usize, anchor: u32, hp: ?[]const f32, d: usize, drafts: []u32, conf: []f32, picker: anytype) !void {
    const z = try scratch.alloc(f32, c);
    defer scratch.free(z);
    var prev = anchor;
    for (drafts, conf, 0..) |*t, *q, i| {
        const row_ids = ids[i * c ..][0..c];
        h.markovZ(row_ids, base[i * c ..][0..c], prev, z);
        const tok = (try picker.pick(scratch, row_ids, z, i)) orelse prev;
        q.* = if (hp) |p| h.confidenceAfter(p[i], d, prev) else 0.5;
        t.* = tok;
        prev = tok;
    }
}
