//! Inkling 2 Mini attention projection routing and exact dense6 dispatch.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const glue = @import("glue.zig");
const dense_mma = @import("dense.zig");
const state = @import("state.zig");
const model_file = @import("model.zig");
const Model = model_file.Model;
const Ref = state.Ref;

pub const Route = enum { mma, tiled, dense6 };

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn attnWidths(w: *const model_file.LayerWeights) [6]u32 {
    const weights = [6]ck.Tensor{ w.attn.wq, w.attn.wr, w.attn.sink, w.attn.gate, w.attn.wk, w.attn.wv };
    var n_dims: [6]u32 = undefined;
    for (weights, 0..) |t, i| {
        n_dims[i] = @intCast(t.shape[t.rank - 2]);
        std.debug.assert(t.shape[t.rank - 1] == state.hidden);
    }
    return n_dims;
}

/// Matches `forward.project`: `mma` on pre-M5, `tiled` on M5+ tensor-unit GPUs, and fused `dense6` for matvec rows.
pub fn route(has_mma: bool, has_tiled: bool, rows: usize, n_dims: [6]u32, k: u32) Route {
    if (rows == 0 or rows > std.math.maxInt(u32)) return .dense6;
    const r32: u32 = @intCast(rows);
    if (has_mma) {
        for (n_dims) |n| if (!dense_mma.Mma.serves(.{ .rows = r32, .n = n, .k = k, .ldy = n })) return .dense6;
        return .mma;
    }
    if (has_tiled) {
        for (n_dims) |n| if (!dense_mma.Tiled.serves(.{ .rows = r32, .n = n, .k = k, .ldy = n })) return .dense6;
        return .tiled;
    }
    return .dense6;
}

fn dense(m: *const Model, e: mtl.ComputeEncoder, w: *const model_file.LayerWeights, s: *state.Scratch, knorm: Ref, vnorm: Ref, rows: usize) void {
    const weights = [6]ck.Tensor{ w.attn.wq, w.attn.wr, w.attn.sink, w.attn.gate, w.attn.wk, w.attn.wv };
    var w_refs: [6]Ref = undefined;
    const n_dims = attnWidths(w);
    for (weights, 0..) |t, i| w_refs[i] = r(t);
    glue.dense6(&m.glue, e, at(s.q_norm, 0), knorm, vnorm, w_refs, n_dims, .{
        at(s.q_raw, 0), at(s.rel_raw, 0), at(s.sink, 0), at(s.gate, 0), at(s.k_raw, 0), at(s.v_raw, 0),
    }, @intCast(rows), state.hidden);
}

/// Dispatches attention projections via `projectOne` when `mma`/`tiled` serves every weight, else fused `dense6`.
pub fn dispatch(
    m: anytype,
    e: anytype,
    w: *const model_file.LayerWeights,
    s: anytype,
    knorm: Ref,
    vnorm: Ref,
    rows: usize,
    comptime projectOne: anytype,
    comptime projectDense6: anytype,
) Route {
    const chosen = route(m.dense_mma != null, m.dense_tiled != null, rows, attnWidths(w), state.hidden);
    switch (chosen) {
        .mma, .tiled => {
            projectOne(m, e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
            projectOne(m, e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
            projectOne(m, e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
            projectOne(m, e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
            projectOne(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
            projectOne(m, e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
        },
        .dense6 => projectDense6(m, e, w, s, knorm, vnorm, rows),
    }
    return chosen;
}

/// Uses the existing matrix prompt route or one exact dense6 dispatch for all six projections.
pub fn project(m: *const Model, e: mtl.ComputeEncoder, w: *const model_file.LayerWeights, s: *state.Scratch, knorm: Ref, vnorm: Ref, rows: usize, comptime projectOne: anytype) void {
    _ = dispatch(m, e, w, s, knorm, vnorm, rows, projectOne, dense);
}
