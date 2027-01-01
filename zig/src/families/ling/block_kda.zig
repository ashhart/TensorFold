//! Ling's KDA mixer on CUDA: seven projections in their loaded formats feeding the shared KDA chain, then o_proj.
const std = @import("std");
const cuda = @import("cuda");
const graph = @import("graph.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");

const kda = graph.kda;
const Ops = graph.Ops;

/// One sequence's rows of a forward: rows row0 .. row0 + rows on `st` from its position.
pub const Seg = struct { st: *state.State, row0: usize, rows: usize };

/// Where segment `sg`'s projection rows and saves go: the State's window rows, or the Buffers' prompt rows.
fn place(b: *const state.Buffers, sg: Seg, li: usize) struct { p: u64, k: u64, v: u64, g: u64, b: u64 } {
    const st = sg.st;
    if (!b.prompt) {
        const s = st.saves(li);
        return .{ .p = s.p, .k = s.k, .v = s.v, .g = s.g, .b = s.b };
    }
    const n = st.heads * kda.dk;
    const r = sg.row0;
    return .{ .p = b.kp + r * st.stride * 2, .k = b.saves.k + r * n * 4, .v = b.saves.v + r * n * 2, .g = b.saves.g + r * n * 4, .b = b.saves.b + r * st.heads * 4 };
}

/// Block on b.normed into b.y for KDA layer `li`; prompt rows commit their states and conv windows.
pub fn block(o: Ops, b: *const state.Buffers, a: weights.Kda, c: *const @import("config.zig").Config, li: usize, segs: []const Seg, rows: usize) !void {
    const D: usize = c.hidden;
    const H: usize = c.kda_heads;
    const n = H * kda.dk;
    const ps = segs[0].st.stride;
    if (a.qkv) |qkv| {
        if (rows == 1) {
            try o.mm(qkv, b.normed, D, 1, place(b, segs[0], li).p);
        } else {
            try o.mm(qkv, b.normed, D, rows, b.tmp);
            const w3 = 3 * n;
            for (segs) |sg| try o.copy(b.tmp + sg.row0 * w3 * 2, w3 * 2, place(b, sg, li).p, ps * 2, sg.rows, w3 * 2);
        }
        if (rows == 1) {
            try o.mm(a.b, b.normed, D, 1, place(b, segs[0], li).p + 3 * n * 2);
        } else {
            try o.mm(a.b, b.normed, D, rows, b.tmp);
            const bn = a.b.outputs();
            for (segs) |sg| try o.copy(b.tmp + sg.row0 * bn * 2, bn * 2, place(b, sg, li).p + 3 * n * 2, ps * 2, sg.rows, bn * 2);
        }
    } else for ([_]weights.Proj{ a.q, a.k, a.v, a.b }, [_]usize{ 0, n, 2 * n, 3 * n }) |w, col0| {
        if (rows == 1) { // one row is its own columns: no copy
            try o.mm(w, b.normed, D, 1, place(b, segs[0], li).p + col0 * 2);
            continue;
        }
        try o.mm(w, b.normed, D, rows, b.tmp);
        const w_n = w.outputs();
        for (segs) |sg| try o.copy(b.tmp + sg.row0 * w_n * 2, w_n * 2, place(b, sg, li).p + col0 * 2, ps * 2, sg.rows, w_n * 2);
    }
    const fg_fused = a.fg != null;
    if (a.fg) |fg| {
        try o.mm(fg, b.normed, D, rows, b.ka);
    } else {
        try o.mm(a.f, b.normed, D, rows, b.ka);
        try o.mm(a.g, b.normed, D, rows, b.kg);
    }
    const fg_stride = if (fg_fused) 2 * n else n;
    for (segs) |sg| {
        const st = sg.st;
        const at = place(b, sg, li);
        const cur = st.cur[li];
        const ch: kda.Chain = .{
            .p = at.p,
            .p_stride = ps,
            .b_off = 3 * n,
            .a = b.ka + sg.row0 * fg_stride * 2,
            .a_stride = fg_stride,
            .g = if (fg_fused) b.ka + (sg.row0 * fg_stride + n) * 2 else b.kg + sg.row0 * n * 2,
            .g_stride = fg_stride,
            .conv_state = st.convAt(li),
            .conv_w = a.conv,
            .state_in = st.recAt(cur, li),
            .a_log = a.a_log,
            .dt_bias = a.dt_bias,
            .norm_w = a.o_norm,
            .eps = c.eps,
            .lower = c.lower_bound,
            .heads = H,
        };
        const sv: kda.Saves = .{ .out = b.saves.out + sg.row0 * n * 2, .state_out = st.recAt(1 - cur, li), .k = at.k, .v = at.v, .g = at.g, .b = at.b };
        const wide: ?kda.Wide = if (if (b.prompt) sg.rows >= kda.wide_rows else o.kda_wide) .{ .q = b.wide.q + sg.row0 * n * 4, .y = b.wide.y + sg.row0 * n * 2 } else null;
        try kda.chain(&o.m.kda, o.s, ch, sg.rows, sv, wide);
        if (!b.prompt) continue;
        try graph.glue.convShift(o.set(), o.s, st.convAt(li), at.p, sg.rows, sg.rows * ps, ps, 1, 3 * n);
        st.cur[li] = 1 - cur; // a prompt keeps every row: the layer commits now
    }
    try o.mm(a.o, b.saves.out, n, rows, b.y);
}

/// Window commit of `keep` rows across KDA layers: replay states when rows drop, plus conv windows.
pub fn commit(o: Ops, st: *state.State, keep: usize) !void {
    if (st.kda_layers == 0) return;
    const cur = st.cur[0];
    for (st.cur) |x| if (x != cur) return error.KdaLayersOutOfStep;
    const h = st.heads;
    if (keep < st.pending) try kda.replayLayers(&o.m.kda, o.s, .{
        .state_in = st.recAt(cur, 0),
        .state_stride = st.rec_layer / 4,
        .k = st.save_k,
        .v = st.save_v,
        .g = st.save_g,
        .b = st.save_b,
        .kv_stride = state.window_rows * h * kda.dk,
        .b_stride = state.window_rows * h,
        .state_out = st.recAt(1 - cur, 0),
    }, keep, h, st.kda_layers);
    for (st.cur) |*x| x.* = 1 - x.*;
    try graph.glue.convShift(o.set(), o.s, st.conv, st.proj, keep, state.window_rows * st.stride, st.stride, st.kda_layers, st.convWidth());
}
