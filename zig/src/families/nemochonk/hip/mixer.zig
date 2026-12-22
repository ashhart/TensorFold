//! NemoChonk's mixers on HIP: Gated DeltaProduct on the DeltaNet recurrence, sparse MQA with the DSA indexer.
const hip = @import("hip");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const point = @import("probe.zig").mark;
const project = @import("project.zig").project;
const state = @import("state.zig");

const nc = hip.launches.nemochonk;
const ops = hip.ops;
const Ops = ops.Ops;
const Tensor = ops.Tensor;

fn act(o: Ops) ops.Kind {
    return if (o.bf16) .bf16 else .f16;
}

fn actTensor(o: Ops, n: usize) ops.Error!Tensor {
    return .{ .ptr = try o.arena.take(n * 2), .kind = act(o) };
}

/// GDP's update [rows, d] of x [rows, d]; the conv window (read `flip`, write the other) and recurrence advance.
pub fn gdp(o: Ops, g: weights.Gdp, c: *const config.Config, s: state.Gdp, flip: u1, x: Tensor, rows: usize) ops.Error!Tensor {
    const heads: usize = c.gdp_heads;
    const taps: usize = c.gdp_conv;
    const widths = [3]usize{ c.gdpQDim(), c.gdpKDim(), c.gdpVDim() };
    const parts = [3]weights.Projection{ g.q, g.k, g.v };
    // the fused conv weight and window order their channels q | k | v; each part runs at its offset
    var conv: [3]u64 = undefined;
    var at: usize = 0;
    for (parts, widths, &conv) |p, width, *out| {
        const raw = try project(o, x, p, rows, false);
        point("gdp.qkv");
        out.* = try o.arena.of(f32, rows * width);
        const window = (taps - 1) * at * 4;
        try o.convPrefill(raw, g.conv + at * taps * 4, s.conv[flip] + window, out.*, s.conv[1 - flip] + window, rows, width, taps, null);
        point("gdp.conv");
        at += width;
    }
    const z = try project(o, x, g.z, rows, false);
    point("gdp.z");
    const a = try project(o, x, g.decay, rows, true);
    const b = try project(o, x, g.beta, rows, true);
    point("gdp.decay+beta");
    const steps = rows * nc.gdp_steps;
    const q = try o.arena.of(f32, steps * heads * nc.gdp_dk);
    const k = try o.arena.of(f32, steps * heads * nc.gdp_dk);
    const v = try o.arena.of(f32, steps * heads * nc.gdp_dv);
    const gate = try o.arena.of(f32, steps * heads);
    const beta = try o.arena.of(f32, steps * heads);
    try nc.gdpPrep(o.l, conv[0], conv[1], conv[2], a.ptr, b.ptr, g.a_log, g.dt_bias, q, k, v, gate, beta, rows, heads, @backingInt(act(o)), o.stream);
    point("gdp.prep");
    const y = try o.arena.of(f32, steps * heads * nc.gdp_dv);
    try o.gatedDelta(q, k, v, gate, beta, s.rec, y, steps, heads, heads, nc.gdp_dk, nc.gdp_dv, null);
    point("gdp.delta");
    const out = try actTensor(o, rows * heads * nc.gdp_dv);
    try nc.gdpOut(o.l, y, z.ptr, @backingInt(z.kind), g.o_norm, out.ptr, @backingInt(out.kind), rows, heads, c.norm_eps, o.stream);
    point("gdp.out");
    const y_o = try project(o, out, g.o, rows, false);
    point("gdp.o_proj");
    return y_o;
}

/// Sparse MQA's update of x [rows, d] at pos0..: keys join the caches, a query reads its causal keys or the indexer's.
pub fn dsa(o: Ops, m: weights.Dsa, c: *const config.Config, s: state.Dsa, kv: c_int, pos0: usize, x: Tensor, rows: usize) ops.Error!Tensor {
    const kind: c_int = @backingInt(act(o));
    const q = try project(o, x, m.q, rows, false);
    const k = try project(o, x, m.k, rows, false);
    const v = try project(o, x, m.v, rows, false);
    point("dsa.qkv");
    const ki_raw = try project(o, x, m.wk, rows, false);
    point("dsa.wk");
    const ki = try actTensor(o, rows * nc.index_dim);
    try nc.layerNorm(o.l, ki_raw.ptr, @backingInt(ki_raw.kind), m.k_norm_w, m.k_norm_b, ki.ptr, kind, rows, nc.index_dim, c.ix_norm_eps, o.stream);
    try nc.kvPut(o.l, k.ptr, @backingInt(k.kind), s.k, s.k_scale, kv, rows, nc.head, pos0, o.stream);
    try nc.kvPut(o.l, v.ptr, @backingInt(v.kind), s.v, s.v_scale, kv, rows, nc.head, pos0, o.stream);
    try nc.kvPut(o.l, ki.ptr, kind, s.ki, s.ki_scale, kv, rows, nc.index_dim, pos0, o.stream);
    point("dsa.kv");
    const kv_len = pos0 + rows;
    var scores: u64 = 0;
    if (kv_len > nc.topk) {
        const q_in = try actTensor(o, rows * c.hidden);
        try nc.layerNorm(o.l, x.ptr, @backingInt(x.kind), m.q_norm_w, m.q_norm_b, q_in.ptr, kind, rows, c.hidden, c.ix_norm_eps, o.stream);
        const qi = try project(o, q_in, m.wq, rows, false);
        const wi = try project(o, x, m.weights, rows, false);
        scores = try o.arena.of(f32, rows * kv_len);
        const wscale = 1 / @sqrt(@as(f32, @floatFromInt(nc.index_heads * nc.index_dim)));
        try nc.indexScore(o.l, qi.ptr, @backingInt(qi.kind), wi.ptr, @backingInt(wi.kind), wscale, s.ki, s.ki_scale, kv, scores, rows, kv_len, pos0, o.stream);
    }
    point("dsa.index");
    const list = try o.arena.of(i32, rows * nc.topk);
    const count = try o.arena.of(i32, rows);
    try nc.select(o.l, scores, kv_len, list, count, rows, pos0, o.stream);
    point("dsa.select");
    const att = try actTensor(o, rows * c.attn_heads * nc.head);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(nc.head)));
    const cache: nc.Kv = .{ .k = s.k, .k_scale = s.k_scale, .v = s.v, .v_scale = s.v_scale, .kind = kv };
    try nc.attend(o.l, q.ptr, @backingInt(q.kind), cache, list, count, att.ptr, kind, rows, c.attn_heads, scale, o.stream);
    point("dsa.attend");
    const y = try project(o, att, m.o, rows, false);
    point("dsa.o_proj");
    return y;
}
