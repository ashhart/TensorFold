//! Opt-in float32 activation admission, backbone, KDA, HC, dense/MoE MLP, head and replay for GLM-5.3-Flash.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const st = @import("state.zig");
const pipes32 = @import("pipes32.zig");
const lin32 = @import("linear32.zig");
const mla32 = @import("mla32.zig");
const draw32 = @import("draw32.zig");
const trace = @import("forward_trace.zig");
const Ref = wts.Ref;
const Pipes = pipes32.Pipes;

pub const HcArgs = extern struct { rows: u32, hidden: u32, slices: u32, sinkhorn: u32, eps: f32, hc_eps: f32 };
pub const KdaArgs = extern struct { rows: u32, proj_stride: u32, heads: u32, dim: u32, taps: u32, lower_bound: f32, eps: f32 };

fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

fn groups(n: u32, per: u32) usize {
    return (n + per - 1) / per;
}

/// Refuse unsupported runtime combinations for opt-in float32 activations before allocating or building those paths.
pub fn admitConfig(c: *const cfg.Config, has_ep: bool, has_vision: bool, external_drafter: bool) !void {
    if (!c.isF32()) return;
    if (has_ep or c.tp > 1 or c.byRows() or c.own[1] - c.own[0] != c.experts) {
        std.log.err("glm: float32 activations do not support speed-up mode (EP/TP)", .{});
        return error.UnsupportedFloat32Combination;
    }
    if (has_vision) {
        std.log.err("glm: float32 activations do not support --vision", .{});
        return error.UnsupportedFloat32Combination;
    }
    if (external_drafter) {
        std.log.err("glm: float32 activations do not support external --drafter (DFlash2); built-in MTP stays available", .{});
        return error.UnsupportedFloat32Combination;
    }
    if (c.exl3 or c.tfq_align) {
        std.log.err("glm: float32 activations support MLX affine checkpoints only (EXL3/TFQ refused)", .{});
        return error.UnsupportedFloat32Combination;
    }
}

/// Normalize GLM_DRAFT_VOCAB: 0 or >vocab maps to full; positive f32 requests <4 are refused before rounding down.
pub fn normalizeDraftVocab(c: *const cfg.Config, req: u32) !u32 {
    if (req == 0 or req > c.vocab) return c.vocab - (c.vocab % 4);
    if (c.isF32() and req < 4) return error.InvalidDraftVocabulary;
    return req - (req % 4);
}

fn checkSingle(name: []const u8, q: wts.Affine) !void {
    if (q.more != 0) {
        std.log.err("glm: float32 activations do not support split stacks on {s}", .{name});
        return error.UnsupportedFloat32Format;
    }
    try checkAffine(name, q);
}

fn checkAffine(name: []const u8, q: wts.Affine) !void {
    if (q.fp8) {
        std.log.err("glm: float32 activations do not support FP8 matrix {s}", .{name});
        return error.UnsupportedFloat32Format;
    }
    if (q.n == 0 or q.k == 0 or q.more > q.runs.len) {
        std.log.err("glm: float32 activations require valid affine matrix {s}", .{name});
        return error.UnsupportedFloat32Format;
    }
    var end: u32 = 0;
    for (0..@as(usize, q.more) + 1) |ri| {
        const r = q.run(ri);
        const ok_bits = r.bits == 2 or r.bits == 3 or r.bits == 4 or r.bits == 5 or r.bits == 6 or r.bits == 8;
        const ok_group = r.group == 32 or r.group == 64 or r.group == 128;
        if (r.n == 0 or r.row != end or r.n > q.n - end or !ok_bits or !ok_group or q.k % r.group != 0 or (q.k * r.bits) % 32 != 0) {
            std.log.err("glm: float32 activations refuse {s} run {d} (row={d}, n={d}, {d}-bit/g{d}, K={d})", .{ name, ri, r.row, r.n, r.bits, r.group, q.k });
            return error.UnsupportedFloat32Format;
        }
        end += r.n;
    }
    if (end != q.n) {
        std.log.err("glm: float32 activations require contiguous runs covering {s} (end={d}, n={d})", .{ name, end, q.n });
        return error.UnsupportedFloat32Format;
    }
}

fn checkLayer(l: wts.Layer) !void {
    switch (l.attn) {
        .kda => |k| {
            try checkAffine("kda.in_proj", k.in_proj);
            try checkAffine("kda.f_b", k.f_b);
            try checkAffine("kda.g_b", k.g_b);
            try checkAffine("kda.o_proj", k.o_proj);
        },
        .mla => |m| {
            try checkAffine("mla.x_proj", m.x_proj);
            try checkAffine("mla.qr_proj", m.qr_proj);
            try checkAffine("mla.o_proj", m.o_proj);
            if (m.absorbed) |pair| {
                try checkSingle("mla.embed_q", pair[0]);
                try checkSingle("mla.unembed_out", pair[1]);
            } else try checkSingle("mla.kv_b", m.kv_b);
        },
    }
    switch (l.mlp) {
        .dense => |d| {
            try checkAffine("dense.gate_up", d.gate_up);
            try checkAffine("dense.down", d.down);
        },
        .moe => |m| {
            if (m.tfq3 != null) {
                std.log.err("glm: float32 activations do not support TFQ3 MoE layers", .{});
                return error.UnsupportedFloat32Format;
            }
            try checkSingle("moe.gate", m.gate);
            try checkSingle("moe.up", m.up);
            try checkSingle("moe.down", m.down);
            try checkAffine("moe.sh_gate_up", m.sh_gate_up);
            try checkAffine("moe.sh_down", m.sh_down);
        },
    }
}

/// Validate every actually loaded weight matrix (including MTP and draft_head) for MLX affine f32 execution.
pub fn admitWeights(w: *const wts.Weights, c: *const cfg.Config) !void {
    if (!c.isF32()) return;
    if (w.has_tfq3) {
        std.log.err("glm: float32 activations do not support TFQ3 checkpoints", .{});
        return error.UnsupportedFloat32Format;
    }
    try checkSingle("embed", w.embed);
    try checkAffine("lm_head", w.head);
    if (w.draft_head) |dh| try checkAffine("draft_head", dh);
    for (0..c.run) |i| try checkLayer(w.layers[i]);
    if (w.mtp) |m| {
        if (m.eh_bf16 == null) try checkAffine("mtp.eh_proj", m.eh_proj);
        try checkLayer(w.layers[c.layers]);
    }
}

pub fn boundary(x: anytype, e: mtl.ComputeEncoder, rows: u32, pending: bool, hc: ?wts.Hc, norm: ?Ref) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    x.moe_branch = false;
    if (pending) {
        e.setPipeline(p.hc_expand);
        bind(e, 0, .{ sc.x[x.xi], sc.branch, sc.post, sc.comb, sc.x[1 - x.xi] });
        e.setValue([2]u32{ c.hidden, rows }, 5);
        e.dispatchGroups(mtl.Size.of(groups(c.hidden, 256), rows, 1), mtl.Size.of(256, 1, 1));
        x.xi = 1 - x.xi;
    }
    const h = hc orelse return;
    std.debug.assert(c.hidden >= 256 and c.hidden % 256 == 0);
    const slices: u32 = (4 * c.hidden) / 1024;
    const args = HcArgs{ .rows = rows, .hidden = c.hidden, .slices = slices, .sinkhorn = c.sinkhorn, .eps = c.eps, .hc_eps = c.hc_eps };
    e.setPipeline(p.hc_mix);
    bind(e, 0, .{ sc.x[x.xi], h.fnp, sc.mixes });
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(slices, rows, 1), mtl.Size.of(256, 1, 1));
    e.setPipeline(p.hc_split);
    bind(e, 0, .{ sc.x[x.xi], sc.mixes, h.scale, h.base, norm.?, sc.normed, sc.post, sc.comb });
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(rows, 2, 1), mtl.Size.of(256, 1, 1));
}

pub fn kdaStep(p: *const Pipes, c: *const cfg.Config, sc: *const st.Scratch, e: mtl.ComputeEncoder, L: *st.Kda, w: *const wts.Kda, proj: Ref, rows: u32, y: Ref) void {
    const cur = L.cur;
    const W = c.kdaWidth();
    const f_buf = sc.gu;
    const g_buf = sc.gu.at(@as(usize, st.max_rows) * W * 4);
    if (rows > 0) {
        lin32.affine(p, e, w.f_b, proj.at(@as(usize, 3 * W) * 4), c.kdaProj(), f_buf, W, rows);
        lin32.affine(p, e, w.g_b, proj.at(@as(usize, 3 * W + c.kda_dim) * 4), c.kdaProj(), g_buf, W, rows);
    }
    e.setPipeline(p.kda_step);
    bind(e, 0, .{ proj, L.cs[cur], w.conv_w, f_buf, g_buf, w.a, w.dt_bias, L.st[cur], w.o_norm, y, L.st[1 - cur], L.cs[1 - cur] });
    e.setValue(KdaArgs{ .rows = rows, .proj_stride = c.kdaProj(), .heads = c.kda_heads, .dim = c.kda_dim, .taps = c.conv, .lower_bound = c.lower_bound, .eps = c.eps }, 12);
    e.dispatchGroups(mtl.Size.of(c.kda_heads, 1, 1), mtl.Size.of(256, 1, 1));
}

fn kda(x: anytype, e: mtl.ComputeEncoder, ki: usize, w: *const wts.Kda, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    const proj = x.s.kda[ki].proj;
    lin32.affine(p, e, w.in_proj, sc.normed, c.hidden, proj, c.kdaProj(), rows);
    if (x.segs.len > 0) {
        for (x.segs) |g| {
            kdaStep(p, c, sc, e, &g.s.kda[ki], w, proj.at(@as(usize, g.row0) * c.kdaProj() * 4), g.rows, sc.y.at(@as(usize, g.row0) * c.kdaWidth() * 4));
        }
    } else {
        kdaStep(p, c, sc, e, &x.s.kda[ki], w, proj, rows, sc.y);
    }
    lin32.affine(p, e, w.o_proj, sc.y, c.kdaWidth(), sc.branch, c.hidden, rows);
}

fn denseMlp(p: *const Pipes, c: *const cfg.Config, sc: *const st.Scratch, e: mtl.ComputeEncoder, w: *const wts.Dense, x_in: Ref, rows: u32) void {
    lin32.affine(p, e, w.gate_up, x_in, c.hidden, sc.gu, 2 * c.dense_inter, rows);
    lin32.swiglu(p, e, sc.gu, sc.actd, rows, c.dense_inter, 2 * c.dense_inter, c.dense_inter, c.swiglu_limit);
    lin32.affine(p, e, w.down, sc.actd, c.dense_inter, sc.branch, c.hidden, rows);
}

pub fn moe(x: anytype, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    const N = c.moe_inter;
    lin32.affine(p, e, w.sh_gate_up, x_in, c.hidden, sc.gu, 2 * N, rows);
    lin32.swiglu(p, e, sc.gu, sc.acts, rows, N, 2 * N, N, c.swiglu_limit);
    lin32.affine(p, e, w.sh_down, sc.acts, N, sc.ys, c.hidden, rows);
    lin32.routerLogits(p, e, x_in, w.router, sc.logits_r, rows, c.experts, c.hidden);
    lin32.routeSelect(p, e, sc.logits_r, w.bias, sc.pick, sc.wts, rows, c.experts, c.topk, c.norm_topk, c.routed_scale);
    lin32.moeGateUp(p, e, x_in, sc.pick, w.gate, w.up, sc.act, rows, c.topk, c.experts, c.swiglu_limit);
    lin32.moeDown(p, e, sc.act, sc.pick, w.down, sc.ye, rows, c.topk, c.experts);
    lin32.moeCombine(p, e, sc.ys, sc.ye, sc.wts, sc.branch, rows, c.hidden, c.topk);
}

/// Complete float32 backbone over a 1..16-row window: embedding, HC, KDA/MLA, dense/MoE, final mean and norm.
pub fn backbone(x: anytype, pass: anytype, ids: Ref, rows: u32, pos: u32) void {
    const e = pass.enc;
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    const D = c.hidden;
    lin32.embed(p, e, x.w.embed, ids, sc.h, rows, D);
    e.setPipeline(p.streams);
    bind(e, 0, .{ sc.h, sc.x[0] });
    e.setValue([2]u32{ D, rows }, 2);
    e.dispatchGroups(mtl.Size.of(groups(D, 256), rows, 1), mtl.Size.of(256, 1, 1));
    x.xi = 0;
    const plane = @as(usize, rows) * D * 4;
    trace.snap(x, e, sc.h, plane);
    var pending = false;
    var ki: usize = 0;
    var mi: usize = 0;
    for (0..c.run) |li| {
        const L = &x.w.layers[li];
        const hcs = L.hc.?;
        boundary(x, e, rows, pending, hcs[0], L.in_norm);
        trace.snap(x, e, sc.normed, plane);
        switch (L.attn) {
            .kda => |*a| {
                kda(x, e, ki, a, rows);
                ki += 1;
            },
            .mla => |*a| {
                mla32.mla(x, e, mi, a, sc.normed, rows, pos);
                mi += 1;
            },
        }
        trace.snap(x, e, sc.branch, plane);
        boundary(x, e, rows, true, hcs[1], L.post_norm);
        trace.snap(x, e, sc.normed, plane);
        switch (L.mlp) {
            .dense => |*d| denseMlp(p, c, sc, e, d, sc.normed, rows),
            .moe => |*m| moe(x, e, m, sc.normed, rows),
        }
        trace.snap(x, e, sc.branch, plane);
        pending = true;
    }
    boundary(x, e, rows, true, null, null);
    e.setPipeline(p.stream_mean);
    bind(e, 0, .{ sc.x[x.xi], sc.raw });
    e.setValue([2]u32{ D, rows }, 2);
    e.dispatchGroups(mtl.Size.of(groups(D, 256), rows, 1), mtl.Size.of(256, 1, 1));
    lin32.rms(p, e, sc.raw, x.w.norm, sc.hidden, rows, D, D, D, c.eps);
    trace.snap(x, e, sc.hidden, plane);
}

/// Float32 LM head over `vocab` tokens, optional grammar mask, and greedy/sampled draw.
pub fn headWith(x: anytype, e: mtl.ComputeEncoder, hw: wts.Affine, in: Ref, logits: Ref, picks: Ref, rows: u32, vocab: u32, greedy: bool) void {
    const p = &x.k.f32.?;
    lin32.affineSlice(p, e, hw, in, x.c.hidden, logits, vocab, rows, vocab);
    draw32.maskAndDraw(e, p, if (greedy) null else x.masks, logits.buf, logits.off, picks.buf, picks.off, if (greedy) null else x.draws, rows, vocab, vocab);
}

/// Replay `keep` of `rows` from the entry KDA state (preserving entry state across caller's flip when `keep == 0`).
pub fn keepKdaAt(x: anytype, e: mtl.ComputeEncoder, row0: u32, rows: u32, keep: u32) void {
    if (keep >= rows) return;
    const c = x.c;
    const p = &x.k.f32.?;
    var ki: usize = 0;
    for (0..c.run) |li| {
        const a = switch (x.w.layers[li].attn) {
            .kda => |*a| a,
            .mla => continue,
        };
        kdaStep(p, c, x.sc, e, &x.s.kda[ki], a, x.s.kda[ki].proj.at(@as(usize, row0) * c.kdaProj() * 4), keep, x.sc.y);
        ki += 1;
    }
}
