//! Fused BF16 router + TFP6 MoE dispatch helper for Qwen4 GPU graph ops.
const moe = @import("moe_quant.zig");

/// Run router GEMM + top-k routing + TFP6 shared/routed experts in one fused path when eligible.
pub fn routedFusedRouter(o: anytype, layer: usize, x: anytype) !?@TypeOf(x) {
    const l = o.model.layers[layer];
    if (o.trace != null or o.profile != null or l.dense != null) return null;
    const rm = l.router orelse return null;
    const srm = l.shared_router orelse return null;
    if (x.kind != .bf16 or (x.offset & 7) != 0 or x.width != rm.params.k) return null;
    if (!o.gpu.canFuseRouter(rm, srm, x.rows)) return null;

    try o.at(.router);
    const logits = try o.scratch.take(x.rows, @intCast(rm.params.n), .bf16);
    const shared_gate = try o.scratch.take(x.rows, @intCast(srm.params.n), .bf16);
    try o.at(.shared_expert);
    const shared = try o.scratch.take(x.rows, x.width, .bf16);
    const sh_act = try o.scratch.take(x.rows, o.model.c.intermediate, .bf16);
    try o.gpu.sharedExpertForward(layer, x, sh_act, shared);

    const y = try o.scratch.take(x.rows, x.width, .bf16);
    const top = o.model.c.top_k;
    const picks = try o.scratch.take(x.rows, top, .i32);
    const weights = try o.scratch.take(x.rows, top, .bf16);
    const expert_out = try o.scratch.take(x.rows, top * x.width, .bf16);
    const acts = try o.scratch.take(x.rows, top * o.model.c.intermediate, .bf16);
    try moe.geometry(o.model.c);
    try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
    try moe.shape(logits, x.rows, moe.experts, .bf16);
    try moe.shape(shared_gate, x.rows, 1, .bf16);
    try moe.shape(shared, x.rows, x.width, .bf16);
    try o.at(.experts);
    try o.gpu.expertsForwardWithRouter(layer, rm, srm, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
    return y;
}
