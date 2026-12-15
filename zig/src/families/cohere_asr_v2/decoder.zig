//! The decoder: rotary GQA self-attention, cross-attention over the projected encoder, SwiGLU, norm, tied head.
const std = @import("std");
const cfg = @import("config.zig");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const Weights = wts.Weights;

pub const State = struct {
    c: Config,
    w: *const Weights,
    rope: ops.Rope,
    /// Encoder frames and how many of them the cross-attention sees.
    frames: usize,
    valid: usize,
    cross_k: [][]f32,
    cross_v: [][]f32,
    self_k: []std.ArrayList(f32),
    self_v: []std.ArrayList(f32),
    /// Tokens already in the self-attention cache: the next token's position.
    pos: usize = 0,

    /// Projects the encoder output [frames, encoder hidden] to the decoder's width and each layer's cross k/v.
    pub fn init(a: std.mem.Allocator, c: Config, w: *const Weights, enc: []const f32, frames: usize, valid: usize) !State {
        const d = c.decoder;
        if (frames == 0 or valid == 0 or valid > frames) return error.NoAudio;
        if (enc.len != frames * c.encoder.hidden) return error.BadEncoderShape;
        const proj = try a.alloc(f32, frames * d.hidden);
        defer a.free(proj);
        ops.linear(.bf16, proj, enc, w.projector, null, frames, d.hidden, c.encoder.hidden);
        var s: State = .{
            .c = c,
            .w = w,
            .rope = try ops.Rope.init(a, d.head_dim, d.rope_theta),
            .frames = frames,
            .valid = valid,
            .cross_k = &.{},
            .cross_v = &.{},
            .self_k = &.{},
            .self_v = &.{},
        };
        errdefer s.deinit(a);
        s.cross_k = try zeroed([]f32, a, d.layers, &.{});
        s.cross_v = try zeroed([]f32, a, d.layers, &.{});
        s.self_k = try zeroed(std.ArrayList(f32), a, d.layers, .empty);
        s.self_v = try zeroed(std.ArrayList(f32), a, d.layers, .empty);
        const qw = d.qWidth();
        const tmp = try a.alloc(f32, frames * qw);
        defer a.free(tmp);
        for (w.decoder, 0..) |*l, i| {
            const x = l.cross;
            s.cross_k[i] = try a.alloc(f32, frames * qw);
            s.cross_v[i] = try a.alloc(f32, frames * qw);
            ops.linear(.bf16, tmp, proj, x.k.w, x.k.b, frames, qw, d.hidden);
            ops.rmsNorm(s.cross_k[i], tmp, x.k_norm, frames * d.heads, d.head_dim, d.eps);
            ops.linear(.bf16, s.cross_v[i], proj, x.v.w, x.v.b, frames, qw, d.hidden);
        }
        return s;
    }

    pub fn deinit(s: *State, a: std.mem.Allocator) void {
        for (s.cross_k) |k| a.free(k);
        for (s.cross_v) |v| a.free(v);
        for (s.self_k) |*k| k.deinit(a);
        for (s.self_v) |*v| v.deinit(a);
        a.free(s.cross_k);
        a.free(s.cross_v);
        a.free(s.self_k);
        a.free(s.self_v);
        s.rope.deinit(a);
    }

    fn zeroed(comptime T: type, a: std.mem.Allocator, n: usize, empty: T) ![]T {
        const out = try a.alloc(T, n);
        @memset(out, empty);
        return out;
    }

    /// Runs `ids` at positions pos.. and writes each row's logits [ids.len, vocab] (bf16 values) into `logits`.
    pub fn forward(s: *State, a: std.mem.Allocator, ids: []const u32, logits: []f32) !void {
        const d = s.c.decoder;
        const n = ids.len;
        if (n == 0) return;
        if (logits.len != n * d.vocab) return error.BadLogitsShape;
        if (s.pos + n > d.max_pos) return error.PastMaxPositions;
        for (ids) |t| if (t >= d.vocab) return error.TokenPastVocab;
        const kept = s.pos * d.kvWidth();
        errdefer for (s.self_k, s.self_v) |*k, *v| {
            k.shrinkRetainingCapacity(@min(k.items.len, kept));
            v.shrinkRetainingCapacity(@min(v.items.len, kept));
        };
        const h = d.hidden;
        const x = try a.alloc(f32, n * h);
        defer a.free(x);
        for (ids, 0..) |t, i| @memcpy(x[i * h ..][0..h], s.w.embed[t * h ..][0..h]);
        var sc = try Scratch.init(a, d, n);
        defer sc.deinit(a);
        for (0..n) |i| s.rope.at(s.pos + i, sc.cos[i * d.head_dim ..][0..d.head_dim], sc.sin[i * d.head_dim ..][0..d.head_dim]);
        for (s.w.decoder, 0..) |*l, li| {
            ops.rmsNorm(sc.normed, x, l.input_norm, n, h, d.eps);
            try s.selfAttention(a, l, li, &sc, n);
            ops.residual(x, sc.out, 1.0);
            ops.rmsNorm(sc.normed, x, l.post_attn_norm, n, h, d.eps);
            try s.crossAttention(a, l, li, &sc, n);
            ops.residual(x, sc.out, 1.0);
            ops.rmsNorm(sc.normed, x, l.final_norm, n, h, d.eps);
            mlp(l.mlp, &sc, n, h, d.inter);
            ops.residual(x, sc.out, 1.0);
        }
        s.pos += n;
        ops.rmsNorm(sc.normed, x, s.w.norm, n, h, d.eps);
        ops.linear(.bf16, logits, sc.normed, s.w.head, null, n, d.vocab, h);
    }

    fn selfAttention(s: *State, a: std.mem.Allocator, l: *const wts.DecoderLayer, li: usize, sc: *Scratch, n: usize) !void {
        const d = s.c.decoder;
        const at = l.self_attn;
        const hd = d.head_dim;
        ops.linear(.bf16, sc.tmp, sc.normed, at.q.w, at.q.b, n, d.qWidth(), d.hidden);
        ops.rmsNorm(sc.q, sc.tmp, at.q_norm, n * d.heads, hd, d.eps);
        ops.linear(.bf16, sc.tmp, sc.normed, at.k.w, at.k.b, n, d.kvWidth(), d.hidden);
        ops.rmsNorm(sc.k, sc.tmp, at.k_norm, n * d.kv_heads, hd, d.eps);
        ops.linear(.bf16, sc.v, sc.normed, at.v.w, at.v.b, n, d.kvWidth(), d.hidden);
        for (0..n) |i| {
            const cos = sc.cos[i * hd ..][0..hd];
            const sin = sc.sin[i * hd ..][0..hd];
            for (0..d.heads) |head| s.rope.apply(sc.q[(i * d.heads + head) * hd ..][0..hd], cos, sin);
            for (0..d.kv_heads) |head| s.rope.apply(sc.k[(i * d.kv_heads + head) * hd ..][0..hd], cos, sin);
        }
        try s.self_k[li].appendSlice(a, sc.k[0 .. n * d.kvWidth()]);
        try s.self_v[li].appendSlice(a, sc.v[0 .. n * d.kvWidth()]);
        const keys = s.pos + n;
        try ops.attention(a, sc.attn, sc.q, s.self_k[li].items, s.self_v[li].items, n, keys, d.heads, d.kv_heads, hd, .{ .causal = s.pos });
        ops.linear(.bf16, sc.out, sc.attn, at.o.w, at.o.b, n, d.hidden, d.qWidth());
    }

    fn crossAttention(s: *State, a: std.mem.Allocator, l: *const wts.DecoderLayer, li: usize, sc: *Scratch, n: usize) !void {
        const d = s.c.decoder;
        const at = l.cross;
        ops.linear(.bf16, sc.tmp, sc.normed, at.q.w, at.q.b, n, d.qWidth(), d.hidden);
        ops.rmsNorm(sc.q, sc.tmp, at.q_norm, n * d.heads, d.head_dim, d.eps);
        try ops.attention(a, sc.attn, sc.q, s.cross_k[li], s.cross_v[li], n, s.frames, d.heads, d.heads, d.head_dim, .{ .prefix = s.valid });
        ops.linear(.bf16, sc.out, sc.attn, at.o.w, at.o.b, n, d.hidden, d.qWidth());
    }
};

const Scratch = struct {
    normed: []f32,
    out: []f32,
    tmp: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    gate: []f32,
    up: []f32,
    cos: []f32,
    sin: []f32,

    const fields = .{ "normed", "out", "tmp", "q", "k", "v", "attn", "gate", "up", "cos", "sin" };

    fn init(a: std.mem.Allocator, d: cfg.Decoder, n: usize) !Scratch {
        var s: Scratch = undefined;
        inline for (fields) |f| @field(s, f) = &.{};
        errdefer s.deinit(a);
        const qw = d.qWidth();
        inline for (.{ .{ "normed", d.hidden }, .{ "out", d.hidden }, .{ "tmp", qw }, .{ "q", qw }, .{ "k", d.kvWidth() }, .{ "v", d.kvWidth() }, .{ "attn", qw }, .{ "gate", d.inter }, .{ "up", d.inter }, .{ "cos", d.head_dim }, .{ "sin", d.head_dim } }) |f| {
            @field(s, f[0]) = try a.alloc(f32, n * f[1]);
        }
        return s;
    }

    fn deinit(s: *Scratch, a: std.mem.Allocator) void {
        inline for (fields) |f| a.free(@field(s, f));
    }
};

fn mlp(f: wts.Ffn, sc: *Scratch, n: usize, h: usize, inter: usize) void {
    ops.linear(.bf16, sc.gate, sc.normed, f.gate.w, f.gate.b, n, inter, h);
    ops.linear(.bf16, sc.up, sc.normed, f.up.w, f.up.b, n, inter, h);
    for (sc.gate, sc.up) |*g, u| g.* = ops.mul(.bf16, ops.silu(g.*), u);
    ops.linear(.bf16, sc.out, sc.gate, f.down.w, f.down.b, n, h, inter);
}

/// A logit row's bf16 bits, as the reference's bf16 logits tensor stores them.
pub fn bits(row: []const f32, out: []u16) void {
    for (row, out) |v, *o| o.* = @intCast(@as(u32, @bitCast(v)) >> 16);
}

/// The greedy pick: the first maximum, as torch's argmax breaks ties.
pub fn argmax(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}
