//! The CPU reference forward, one token at a time over a BF16 key/value cache: what a kernel must reproduce.
const std = @import("std");
const cfg = @import("config.zig");
const model = @import("model.zig");
const ops = @import("ops.zig");

/// What one step ran in each layer: the dense MLP, or the experts it picked in rank order.
pub const Trace = struct { dense: []bool, picks: []ops.Route };

pub const State = struct {
    a: std.mem.Allocator,
    keys: [][]f64,
    values: [][]f64,
    pos: usize = 0,
    capacity: usize,
    trace: Trace,

    /// Every allocation a failed init made is freed before its error returns.
    pub fn init(a: std.mem.Allocator, c: cfg.Config, capacity: usize) !State {
        const keys = try a.alloc([]f64, c.layers);
        errdefer a.free(keys);
        const values = try a.alloc([]f64, c.layers);
        errdefer a.free(values);
        var filled: usize = 0;
        errdefer for (keys[0..filled], values[0..filled]) |k, v| {
            a.free(k);
            a.free(v);
        };
        for (keys, values) |*k, *v| {
            k.* = try a.alloc(f64, capacity * c.kvRows());
            errdefer a.free(k.*);
            v.* = try a.alloc(f64, capacity * c.kvRows());
            filled += 1;
        }
        const dense = try a.alloc(bool, c.layers);
        errdefer a.free(dense);
        const picks = try a.alloc(ops.Route, c.layers);
        return .{ .a = a, .keys = keys, .values = values, .capacity = capacity, .trace = .{ .dense = dense, .picks = picks } };
    }

    pub fn deinit(s: *State) void {
        for (s.keys, s.values) |k, v| {
            s.a.free(k);
            s.a.free(v);
        }
        s.a.free(s.keys);
        s.a.free(s.values);
        s.a.free(s.trace.dense);
        s.a.free(s.trace.picks);
    }
};

/// Feeds `token` at the next position and writes the BF16 logits for the position after it.
pub fn step(w: *const model.Weights, s: *State, token: u32, logits: []f64) !void {
    const c = w.c;
    if (token >= c.vocab or s.pos >= s.capacity or logits.len != c.vocab) return error.MiniCpm5Reference;
    const a = s.a;
    const h: usize = c.hidden;
    const x = try a.dupe(f64, w.embed[token * h ..][0..h]);
    defer a.free(x);
    const n = try a.alloc(f64, h);
    defer a.free(n);
    const y = try a.alloc(f64, h);
    defer a.free(y);
    for (w.layers, 0..) |*layer, l| {
        ops.rmsNorm(n, x, layer.in_norm, c.eps);
        try attention(w, layer, s, l, n, y);
        for (x, y) |*xv, yv| xv.* = ops.bf16(xv.* + yv);
        ops.rmsNorm(n, x, layer.post_norm, c.eps);
        s.trace.dense[l] = layer.ffn == .dense;
        switch (layer.ffn) {
            .dense => |m| try ops.mlp(a, y, m.gate, m.up, m.down, m.inter, n),
            .moe => |m| s.trace.picks[l] = try moe(a, c, m, n, y),
        }
        for (x, y) |*xv, yv| xv.* = ops.bf16(xv.* + yv);
    }
    ops.rmsNorm(n, x, w.norm, c.eps);
    ops.linear(logits, w.head, n);
    s.pos += 1;
}

/// Grouped-query attention at position s.pos with the per-head output gate; writes o_proj's BF16 output to `out`.
fn attention(w: *const model.Weights, layer: *const model.Layer, s: *State, l: usize, n: []const f64, out: []f64) !void {
    const c = w.c;
    const a = s.a;
    const d: usize = c.head_dim;
    const q = try a.alloc(f64, c.qRows());
    defer a.free(q);
    ops.linear(q, layer.q, n);
    const kv: usize = @intCast(c.kvRows());
    const kc = s.keys[l][s.pos * kv ..][0..kv];
    const vc = s.values[l][s.pos * kv ..][0..kv];
    ops.linear(kc, layer.k, n);
    ops.linear(vc, layer.v, n);
    for (0..c.kv_heads) |g| ops.rope(kc[g * d ..][0..d], s.pos, c.rope_theta);
    const att = try a.alloc(f64, c.attnWidth());
    defer a.free(att);
    const p = try a.alloc(f64, s.pos + 1);
    defer a.free(p);
    const stride: usize = if (c.gated) 2 * d else d;
    const scale = 1 / @sqrt(@as(f64, @floatFromInt(d)));
    for (0..c.heads) |hd| {
        const qh = q[hd * stride ..][0..d];
        ops.rope(qh, s.pos, c.rope_theta);
        const g = hd / (c.heads / c.kv_heads);
        var m: f64 = -std.math.inf(f64);
        for (p, 0..) |*pv, t| {
            pv.* = ops.bf16(ops.bf16(ops.dot(qh, s.keys[l][t * kv + g * d ..][0..d])) * scale);
            m = @max(m, pv.*);
        }
        var sum: f64 = 0;
        for (p) |*pv| {
            pv.* = @exp(pv.* - m);
            sum += pv.*;
        }
        for (p) |*pv| pv.* = ops.bf16(pv.* / sum);
        for (0..d) |i| {
            var acc: f64 = 0;
            for (p, 0..) |pv, t| acc += pv * s.values[l][t * kv + g * d + i];
            att[hd * d + i] = ops.bf16(acc);
        }
        if (c.gated) for (att[hd * d ..][0..d], q[hd * stride + d ..][0..d]) |*o, gv| {
            o.* = ops.bf16(o.* * ops.bf16(ops.sigmoid(gv)));
        };
    }
    ops.linear(out, layer.o, att);
}

/// The routed experts' float64 sum of weight * output, stored BF16, plus the shared MLP's output, stored BF16.
fn moe(a: std.mem.Allocator, c: cfg.Config, m: model.Moe, n: []const f64, out: []f64) !ops.Route {
    const logits = try a.alloc(f64, c.experts);
    defer a.free(logits);
    for (logits, 0..) |*lg, e| lg.* = ops.f32r(ops.dot(m.router[e * n.len ..][0..n.len], n));
    const r = ops.route(logits, m.bias, c.top_k, c.routed_scale);
    const acc = try a.alloc(f64, n.len);
    defer a.free(acc);
    @memset(acc, 0);
    const y = try a.alloc(f64, n.len);
    defer a.free(y);
    for (r.ids[0..r.len], r.weights[0..r.len]) |id, wt| {
        const e = m.experts[id];
        try ops.mlp(a, y, e.gate, e.up, e.down, e.inter, n);
        for (acc, y) |*s, v| s.* += ops.f32r(v * wt);
    }
    for (out, acc) |*o, v| o.* = ops.bf16(v);
    if (m.shared) |sh| {
        try ops.mlp(a, y, sh.gate, sh.up, sh.down, sh.inter, n);
        for (out, y) |*o, v| o.* = ops.bf16(o.* + v);
    }
    return r;
}
