//! A second transliteration: whole sequences layer by layer, key/value heads repeated per query head, no cache.
const std = @import("std");
const model = @import("model.zig");
const ops = @import("ops.zig");

const bf = ops.bf16;
const f32r = ops.f32r;

/// Logits [tokens.len, vocab] for every position of `tokens`, each from the full causal prefix.
pub fn forward(a: std.mem.Allocator, w: *const model.Weights, tokens: []const u32) ![]f64 {
    const c = w.c;
    const T = tokens.len;
    const h: usize = c.hidden;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const m = arena.allocator();
    const x = try m.alloc(f64, T * h);
    for (tokens, 0..) |tok, t| @memcpy(x[t * h ..][0..h], w.embed[tok * h ..][0..h]);
    const nx = try m.alloc(f64, T * h);
    for (w.layers) |*layer| {
        for (0..T) |t| norm(nx[t * h ..][0..h], x[t * h ..][0..h], layer.in_norm, c.eps);
        const att = try selfAttention(m, w, layer, nx);
        for (x, att) |*xv, v| xv.* = bf(xv.* + v);
        for (0..T) |t| norm(nx[t * h ..][0..h], x[t * h ..][0..h], layer.post_norm, c.eps);
        for (0..T) |t| {
            const row = nx[t * h ..][0..h];
            const f = switch (layer.ffn) {
                .dense => |d| try swiglu(m, d, row),
                .moe => |e| try experts(m, w, e, row),
            };
            for (x[t * h ..][0..h], f) |*xv, v| xv.* = bf(xv.* + v);
        }
    }
    const out = try a.alloc(f64, T * c.vocab);
    for (0..T) |t| {
        norm(nx[t * h ..][0..h], x[t * h ..][0..h], w.norm, c.eps);
        proj(out[t * c.vocab ..][0..c.vocab], w.head, nx[t * h ..][0..h]);
    }
    return out;
}

fn proj(out: []f64, wt: []const f64, x: []const f64) void {
    for (out, 0..) |*o, r| {
        var s: f64 = 0;
        for (wt[r * x.len ..][0..x.len], x) |p, q| s += p * q;
        o.* = bf(s);
    }
}

fn norm(out: []f64, x: []const f64, g: []const f64, eps: f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const r = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (out, x, g) |*o, v, gw| o.* = bf(gw * bf(v * r));
}

fn sig(v: f64) f64 {
    return 1 / (1 + @exp(-v));
}

/// Rotary on [rows of `d`] at position `pos`: the first half against the second, as rotate_half pairs them.
fn rotate(v: []f64, pos: usize, theta: f64) void {
    const half = v.len / 2;
    var i: usize = 0;
    while (i < half) : (i += 1) {
        const ang = @as(f64, @floatFromInt(pos)) * ops.invFreq(theta, i, v.len);
        const lo = v[i];
        const hi = v[half + i];
        v[i] = bf(lo * @cos(ang) - hi * @sin(ang));
        v[half + i] = bf(hi * @cos(ang) + lo * @sin(ang));
    }
}

fn selfAttention(m: std.mem.Allocator, w: *const model.Weights, layer: *const model.Layer, nx: []const f64) ![]f64 {
    const c = w.c;
    const h: usize = c.hidden;
    const T = nx.len / h;
    const d: usize = c.head_dim;
    const qr: usize = @intCast(c.qRows());
    const kr: usize = @intCast(c.kvRows());
    const q = try m.alloc(f64, T * qr);
    const k = try m.alloc(f64, T * kr);
    const v = try m.alloc(f64, T * kr);
    for (0..T) |t| {
        proj(q[t * qr ..][0..qr], layer.q, nx[t * h ..][0..h]);
        proj(k[t * kr ..][0..kr], layer.k, nx[t * h ..][0..h]);
        proj(v[t * kr ..][0..kr], layer.v, nx[t * h ..][0..h]);
    }
    // repeat_kv: query head j reads key/value head j / (heads / kv_heads)
    const rep = c.heads / c.kv_heads;
    const width: usize = @intCast(c.attnWidth());
    const merged = try m.alloc(f64, T * width);
    const parts: usize = if (c.gated) 2 else 1;
    for (0..c.heads) |j| {
        const kvh = j / rep;
        for (0..T) |t| rotate(q[t * qr + j * parts * d ..][0..d], t, c.rope_theta);
        if (j % rep == 0) for (0..T) |t| rotate(k[t * kr + kvh * d ..][0..d], t, c.rope_theta);
        for (0..T) |t| {
            const qv = q[t * qr + j * parts * d ..][0..d];
            const sc = try m.alloc(f64, t + 1);
            var top: f64 = -std.math.inf(f64);
            for (0..t + 1) |u| {
                var s: f64 = 0;
                for (qv, k[u * kr + kvh * d ..][0..d]) |p, r| s += p * r;
                sc[u] = bf(bf(s) * (1 / @sqrt(@as(f64, @floatFromInt(d)))));
                top = @max(top, sc[u]);
            }
            var z: f64 = 0;
            for (sc) |*e| {
                e.* = @exp(e.* - top);
                z += e.*;
            }
            for (sc) |*e| e.* = bf(e.* / z);
            const o = merged[t * width + j * d ..][0..d];
            for (o, 0..) |*ov, i| {
                var acc: f64 = 0;
                for (sc, 0..) |p, u| acc += p * v[u * kr + kvh * d + i];
                ov.* = bf(acc);
            }
            if (c.gated) {
                const gate = q[t * qr + j * 2 * d + d ..][0..d];
                for (o, gate) |*ov, g| ov.* = bf(ov.* * bf(sig(g)));
            }
        }
    }
    const out = try m.alloc(f64, T * h);
    for (0..T) |t| proj(out[t * h ..][0..h], layer.o, merged[t * width ..][0..width]);
    return out;
}

fn swiglu(m: std.mem.Allocator, p: model.Mlp, x: []const f64) ![]f64 {
    const g = try m.alloc(f64, p.inter);
    const u = try m.alloc(f64, p.inter);
    proj(g, p.gate, x);
    proj(u, p.up, x);
    for (g, u) |*gv, uv| gv.* = bf(bf(gv.* * sig(gv.*)) * uv);
    const out = try m.alloc(f64, x.len);
    proj(out, p.down, g);
    return out;
}

const Ranked = struct { id: u32, choice: f64 };

fn before(_: void, l: Ranked, r: Ranked) bool {
    return l.choice > r.choice or (l.choice == r.choice and l.id < r.id);
}

/// Sigmoid scores; experts ranked by score + bias; the top k's unbiased scores normalized and scaled.
fn experts(m: std.mem.Allocator, w: *const model.Weights, e: model.Moe, x: []const f64) ![]f64 {
    const c = w.c;
    const scores = try m.alloc(f64, c.experts);
    const ranked = try m.alloc(Ranked, c.experts);
    for (scores, ranked, 0..) |*s, *r, id| {
        var z: f64 = 0;
        for (e.router[id * x.len ..][0..x.len], x) |p, q| z += p * q;
        s.* = f32r(sig(f32r(z)));
        r.* = .{ .id = @intCast(id), .choice = f32r(s.* + e.bias[id]) };
    }
    std.mem.sort(Ranked, ranked, {}, before);
    const top = ranked[0..c.top_k];
    var total: f64 = 0;
    for (top) |r| total = f32r(total + scores[r.id]);
    const acc = try m.alloc(f64, x.len);
    @memset(acc, 0);
    for (top) |r| {
        const weight = f32r(f32r(scores[r.id] / f32r(total + 1e-20)) * f32r(c.routed_scale));
        const y = try swiglu(m, e.experts[r.id], x);
        for (acc, y) |*s, v| s.* += f32r(v * weight);
    }
    for (acc) |*s| s.* = bf(s.*);
    if (e.shared) |sh| {
        const y = try swiglu(m, sh, x);
        for (acc, y) |*s, v| s.* = bf(s.* + v);
    }
    return acc;
}
