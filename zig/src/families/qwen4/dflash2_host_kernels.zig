//! The draft kernels in plain host arithmetic on any Qwen4 storage: the device kernels' reference.
const std = @import("std");
pub const rope_table = @import("dflash2_rope.zig");
const topk_ = @import("core").bf16_topk;

pub fn f(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}
/// Round to nearest even, as __float2bfloat16_rn (NaN kept quiet).
pub fn bf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
pub fn round(x: f32) f32 {
    return f(bf(x));
}
/// RoPE's inverse frequency of pair i: theta^(-2i / dim) in float64, then f32 (the device kernels take this table).
pub const inverse = rope_table.inverse;

/// Kernels.Attend: query rows against a ring of kept rows [begin, end) and the block's own keys.
pub fn Attend(comptime T: type, comptime Buffer: type) type {
    return struct { q: T, k: T, v: T, keys: Buffer, values: Buffer, cap: usize, begin: u64, end: u64, heads: u32, kv_heads: u32, dim: u32, window: u32, causal: bool, scale: f32 };
}

pub fn Kernels(comptime B: type) type {
    const Scratch = @import("arena.zig").Arena(B);
    const T = Scratch.Tensor;
    return struct {
        const Self = @This();
        pub const Attend_ = Attend(T, B.Buffer);
        a: std.mem.Allocator,
        b: *B,
        /// For a platform's `draftKernels`: one made by `a.create`.
        pub fn deinit(k: *Self) void {
            k.a.destroy(k);
        }
        fn load(k: *Self, t: T) ![]u16 {
            const out = try k.a.alloc(u16, t.rows * t.width);
            errdefer k.a.free(out);
            try k.b.read(t.buffer, t.offset, std.mem.sliceAsBytes(out));
            return out;
        }
        fn store(k: *Self, t: T, words: []const u16) !void {
            try k.b.write(t.buffer, t.offset, std.mem.sliceAsBytes(words));
        }
        /// Each head of `dim` normed by w [dim] (f32): bf16(x * inv * w), inv = 1 / sqrt(mean(x^2) + eps).
        pub fn rms(k: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !void {
            if (x.width != @as(usize, heads) * dim or w.width != dim or w.kind != .f32) return error.DraftOperatorShape;
            const in = try k.load(x);
            defer k.a.free(in);
            const ws = try k.a.alloc(f32, dim);
            defer k.a.free(ws);
            try k.b.read(w.buffer, w.offset, std.mem.sliceAsBytes(ws));
            for (0..x.rows * heads) |h| {
                const row = in[h * dim ..][0..dim];
                var sum: f32 = 0;
                for (row) |v| sum = @mulAdd(f32, f(v), f(v), sum);
                const inv = 1.0 / @sqrt(sum / @as(f32, @floatFromInt(dim)) + eps);
                for (row, ws) |*v, wv| v.* = bf(f(v.*) * inv * wv);
            }
            try k.store(y, in);
        }
        /// Rotate-half RoPE over each head's full `dim` at its row's position: angle = pos * theta^(-2i / dim).
        pub fn rope(k: *Self, x: T, positions: []const u64, heads: u32, dim: u32, theta: f64, y: T) !void {
            if (x.width != @as(usize, heads) * dim or positions.len != x.rows or dim % 2 != 0) return error.DraftOperatorShape;
            @setFloatMode(.strict);
            const table = try rope_table.build(k.a, positions, dim, theta);
            defer k.a.free(table);
            const in = try k.load(x);
            defer k.a.free(in);
            const out = try k.a.alloc(u16, in.len);
            defer k.a.free(out);
            const half = dim / 2;
            for (0..positions.len) |r| for (0..heads) |h| {
                const base = (r * heads + h) * dim;
                for (0..half) |i| {
                    const at = half + 2 * (r * half + i);
                    const c = table[at];
                    const s = table[at + 1];
                    const lo = f(in[base + i]);
                    const hi = f(in[base + half + i]);
                    out[base + i] = bf(lo * c - hi * s);
                    out[base + half + i] = bf(hi * c + lo * s);
                }
            };
            try k.store(y, out);
        }
        /// DFlash2's two-lag dynamic conv (Metal's tf_dynamic_conv2): base and group taps, rounded at each sum.
        pub fn conv(k: *Self, x: T, dynamic: T, base: T, residual: ?T, branch: u32, group: u32, block: u32, y: T) !void {
            const width = x.width;
            if (group == 0 or width % group != 0 or block == 0 or branch > 1 or base.width != 4 * width or dynamic.width != 4 * (width / group) or dynamic.rows != x.rows) return error.DraftOperatorShape;
            const xs = try k.load(x);
            defer k.a.free(xs);
            const ds = try k.load(dynamic);
            defer k.a.free(ds);
            const bs = try k.load(base);
            defer k.a.free(bs);
            const rs = if (residual) |r| try k.load(r) else null;
            defer if (rs) |r| k.a.free(r);
            const out = try k.a.alloc(u16, xs.len);
            defer k.a.free(out);
            const groups = width / group;
            for (0..x.rows) |r| for (0..width) |ch| {
                var total: f32 = 0;
                for (0..2) |lag| {
                    const xv = if (lag == 1 and r % block == 0) 0 else f(xs[(r - lag) * width + ch]);
                    const b = f(bs[(branch * 2 + lag) * width + ch]);
                    const d = f(ds[r * dynamic.width + (branch * 2 + lag) * groups + ch / group]);
                    total = round(total + round(b * xv));
                    total = round(total + round(d * xv));
                }
                out[r * width + ch] = if (rs) |res| bf(f(res[r * width + ch]) + total) else bf(total);
            };
            try k.store(y, out);
        }
        /// Row i (at end + i) sees kept rows within `window`, then block rows (causal: rows 0..i); f32 softmax.
        pub fn attend(k: *Self, s: Attend_, _: *Scratch, y: T) !void {
            const qw = @as(usize, s.heads) * s.dim;
            const kw = @as(usize, s.kv_heads) * s.dim;
            if (s.q.width != qw or s.k.width != kw or s.v.width != kw or s.k.rows != s.q.rows or s.v.rows != s.q.rows or s.heads % s.kv_heads != 0 or s.end - s.begin >= s.cap) return error.DraftOperatorShape;
            const rows = s.q.rows;
            const kept: usize = @intCast(s.end - s.begin);
            const q = try k.load(s.q);
            defer k.a.free(q);
            const kb = try k.load(s.k);
            defer k.a.free(kb);
            const vb = try k.load(s.v);
            defer k.a.free(vb);
            const ring_k = try k.a.alloc(u16, kept * kw);
            defer k.a.free(ring_k);
            const ring_v = try k.a.alloc(u16, kept * kw);
            defer k.a.free(ring_v);
            for (0..kept) |i| {
                const at: usize = @intCast((s.begin + i) % s.cap);
                try k.b.read(s.keys, at * kw * 2, std.mem.sliceAsBytes(ring_k[i * kw ..][0..kw]));
                try k.b.read(s.values, at * kw * 2, std.mem.sliceAsBytes(ring_v[i * kw ..][0..kw]));
            }
            const out = try k.a.alloc(u16, rows * qw);
            defer k.a.free(out);
            const scores = try k.a.alloc(f32, kept + rows);
            defer k.a.free(scores);
            const acc = try k.a.alloc(f32, s.dim);
            defer k.a.free(acc);
            const group = s.heads / s.kv_heads;
            for (0..rows) |i| for (0..s.heads) |h| {
                const kvh = h / group;
                const qrow = q[i * qw + h * s.dim ..][0..s.dim];
                var most = -std.math.inf(f32);
                for (scores, 0..) |*sc, j| {
                    const visible = if (j < kept) s.end + i - (s.begin + j) <= s.window else (!s.causal or j - kept <= i);
                    const key = if (j < kept) ring_k[j * kw + kvh * s.dim ..][0..s.dim] else kb[(j - kept) * kw + kvh * s.dim ..][0..s.dim];
                    sc.* = -std.math.inf(f32);
                    if (!visible) continue;
                    var dot: f32 = 0;
                    for (qrow, key) |a_, b_| dot = @mulAdd(f32, f(a_), f(b_), dot);
                    sc.* = dot * s.scale;
                    most = @max(most, sc.*);
                }
                var total: f32 = 0;
                @memset(acc, 0);
                for (scores, 0..) |sc, j| {
                    if (sc == -std.math.inf(f32)) continue;
                    const p = @exp(sc - most);
                    total += p;
                    const value = if (j < kept) ring_v[j * kw + kvh * s.dim ..][0..s.dim] else vb[(j - kept) * kw + kvh * s.dim ..][0..s.dim];
                    for (acc, value) |*a_, v| a_.* = @mulAdd(f32, p, f(v), a_.*);
                }
                for (out[i * qw + h * s.dim ..][0..s.dim], acc) |*o_, a_| o_.* = bf(a_ / total);
            };
            try k.store(y, out);
        }
        /// Each row's `kk` best tokens, ties to the lower id (bf16_topk's order); a non-finite logit refuses.
        pub fn topk(k: *Self, logits: T, kk: u32, ids: []u32, values: []f32) !void {
            if (ids.len != logits.rows * kk or values.len != ids.len) return error.DraftOperatorShape;
            const words = try k.load(logits);
            defer k.a.free(words);
            for (0..logits.rows) |r| {
                const row = try topk_.oracle(words[r * logits.width ..][0..logits.width], kk);
                if (row.nonfinite != 0 or row.count != kk) return error.DraftLatticeFinite;
                for (row.entries[0..kk], 0..) |entry, j| {
                    ids[r * kk + j] = entry.token;
                    values[r * kk + j] = entry.score;
                }
            }
        }
    };
}
