//! Opt-in reset encoders sharing the production model's existing pipelines.
const std = @import("std");
const mtl = @import("metal");
const batch = @import("inkling2_glue_plan").reset_batch;
const model_file = @import("model.zig");
const Model = model_file.Model;
const state = @import("state.zig");
const layer_plan = @import("../plan.zig");
const glue = @import("glue.zig");
const Ref = @import("inkling2_metal_ref").Ref;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

/// Gather each row's second completed block into the dense bank without changing the other reset copies.
pub fn copyBF16Rows(m: anytype, e: anytype, from: Ref, to: Ref, rows: usize) void {
    const a = batch.copyArgs(rows);
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.copy_bf16_rows)]);
    inline for (.{ from, to }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(a, 2);
    e.dispatchThreads(mtl.Size.of(a.count, 1, 1), mtl.Size.of(256, 1, 1));
}

/// One `(role,row)` grid keeps each role's existing query and each row's independent reduction.
pub fn cachedAR(m: anytype, e: anytype, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize) void {
    const lp = m.weight_plan.at(v.layer);
    const q = m.weights.attn_queries[v.layer - 1];
    std.debug.assert(lp.attn_queries > 0 and lp.attn_queries <= 3);
    glue.cachedArRows(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), at(s.block_inv_rms, 0), at(q.buffer, q.offset), at(s.ar, 0), lp.attn_sources, lp.attn_queries, batch.cachedArRows(rows));
}

pub fn cachedAttention(m: anytype, e: anytype, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize) void {
    const lp = m.weight_plan.at(v.layer);
    const q = m.weights.attn_queries[v.layer - 1];
    if (m.batch_reset) cachedAR(m, e, s, v, rows) else for (0..lp.attn_queries) |role| {
        const query = at(q.buffer, q.offset + role * state.hidden * 4);
        for (0..rows) |i| glue.cachedAr(&m.glue, e, at(s.blocks, i * state.block_slots * state.hidden * 2), at(s.partial, i * state.hidden * 4), at(s.block_inv_rms, i * state.block_slots * 4), query, at(s.ar, (role * rows + i) * state.hidden * 4), lp.attn_sources, 1);
    }
}
