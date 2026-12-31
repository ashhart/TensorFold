//! ModelOpt NVFP4 forward pass for Muse-Glimmer-1.5-30B: lane decode rows, prompt GEMM prefill rows, BF16 activations.
const std = @import("std");
const cuda = @import("cuda");
const fwd = @import("cuda_forward.zig");
pub const nv = @import("cuda_nvfp4.zig");
const wts = @import("cuda_weights.zig");
const layout = @import("cuda_layout.zig");

const Engine = fwd.Engine;
const Chain = fwd.Chain;
const Proj = cuda.qlinear.Weight;

/// The engine's NVFP4 state: the kernels, the lane's slice partials (for decode rounds up to `rows`), the row ids.
pub const Nv = struct { ops: ?*const nv.Ops = null, part: u64 = 0, rows: usize = 0, iota: u64 = 0 };

/// Lane slice partials the widest decode round (at most `rows`, capped at the logit rows) takes over every projection.
fn partBytes(ops: *const nv.Ops, nw: *const nv.Nvfp4Weights, rows: usize) usize {
    var part: usize = ops.partBytes(rows, nw.lm_head);
    const ly = nw.layers[0];
    for ([_]Proj{ ly.q_proj, ly.k_proj, ly.v_proj, ly.gate_proj, ly.o_proj, ly.mlp_gate_proj, ly.mlp_up_proj, ly.mlp_down_proj }) |w| {
        part = @max(part, ops.partBytes(rows, w));
    }
    return part;
}

/// Device scratch attach() adds over the dense scratch: lane partials and the row id table.
pub fn scratchBytes(ops: *const nv.Ops, w: *const wts.Weights, max_batch_rows: usize) u64 {
    const nw = &(w.nvfp4 orelse return 0);
    return partBytes(ops, nw, @min(max_batch_rows, layout.max_logit_rows)) + max_batch_rows * @sizeOf(u32);
}

/// Allocate the lane's slice partials for the engine's widest decode round, and the row id table.
pub fn attach(e: *Engine, ops: *const nv.Ops) !void {
    const nw = &(e.w.nvfp4 orelse return error.UnsupportedDtype);
    e.nv.rows = @min(e.max_batch_rows, e.max_logit_rows);
    e.nv.part = try e.allocBuf(partBytes(ops, nw, e.nv.rows));
    const iota = try e.gpa.alloc(u32, e.max_batch_rows);
    defer e.gpa.free(iota);
    for (iota, 0..) |*v, i| v.* = @intCast(i);
    e.nv.iota = try e.allocBuf(iota.len * @sizeOf(u32));
    try e.d.check(e.d.api.cuMemcpyHtoD_v2(e.nv.iota, iota.ptr, iota.len * @sizeOf(u32)), "cuMemcpyHtoD");
    e.nv.ops = ops;
}

fn proj(e: *const Engine, ops: *const nv.Ops, w: Proj, x: u64, out: u64, rows: u32) !void {
    const in: cuda.qlinear.Rows = .{ .x = x, .part = e.nv.part };
    if (e.prompt_pass) return ops.linear().prompt(e.s, w, in, out, rows);
    return ops.linear().decode(e.s, w, in, out, rows);
}

fn projMany(e: *const Engine, ops: *const nv.Ops, ws: []const Proj, x: u64, outs: []const u64, rows: u32) !void {
    if (e.prompt_pass) {
        for (ws, outs) |w, out| try proj(e, ops, w, x, out, rows);
        return;
    }
    try ops.decodeMany(e.s, ws, .{ .x = x, .part = e.nv.part }, outs, rows);
}

/// Output columns from which a target decode call can fuse its K slices: o and down, never the grouped q and gate.
const fused_split_columns: usize = 6656;
/// The widest pass that fuses its K slices; 64-row tiles keep the cluster.
const fused_split_rows: usize = 32;

/// One target pass's fuse_split_n: the narrowest fused call must still put two 64-column blocks on every SM.
fn fusedSplit(rows: usize, sms: usize) usize {
    return if (rows <= fused_split_rows and fused_split_columns / 64 >= 2 * sms) fused_split_columns else 0;
}

/// One batched NVFP4 pass over `chains`: prompt rows by the prompt GEMM, decode and verify rows by the lane.
pub fn run(e: *Engine, chains: []const Chain, total_rows: usize, emit_from: usize, emit_count: usize, write_taps: bool, kv_only_final_layer: bool) !void {
    var own = (e.nv.ops orelse return error.BuiltWithoutKernels).*; // the drafter keeps the original
    own.lane.fuse_split_n = fusedSplit(total_rows, own.prompt.sms);
    const ops = &own;
    const nw = &(e.w.nvfp4 orelse return error.UnsupportedDtype);
    if (!e.prompt_pass and total_rows > e.nv.rows) return error.BadWindow;
    const cfg = &e.w.config;
    const dt = cfg.dtype;
    const elem: u64 = dt.byteSize();
    const rows: u32 = @intCast(total_rows);
    const h: u32 = @intCast(cfg.hidden);
    const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
    const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
    const inter: u32 = @intCast(cfg.intermediate);
    const vocab: u32 = @intCast(cfg.vocab);
    const rms_eps: f32 = @floatCast(cfg.rms_norm_eps);
    const post_eps: f32 = @floatCast(cfg.post_norm_eps);
    const qk_scale: f32 = @floatCast(cfg.qk_scale_factor);
    const q_row: u64 = @as(u64, q_dim) * elem;
    const kv_row: u64 = @as(u64, kv_dim) * elem;

    // the NVFP4 rows dequantized to bf16, then the BF16 path's weightless embed RMSNorm over them in row order
    try ops.embedRows(e.s, e.sc.ids, nw.embed, e.sc.sublayer, rows, h);
    try e.ops.launchEmbed(e.s, rows, e.sc.sublayer, e.nv.iota, e.sc.residual, h, rows, rms_eps, dt);
    try e.applyVisionOverrides(chains);
    try e.ops.launchCenteredRmsNorm(e.s, rows, e.sc.residual, true, nw.layers[0].input_layernorm, e.sc.normed, h, rms_eps, dt);

    layer_loop: for (nw.layers, 0..) |ly, li| {
        const is_last = li + 1 == nw.layers.len;
        const qkvg = [_]Proj{ ly.q_proj, ly.k_proj, ly.v_proj, ly.gate_proj };
        try projMany(e, ops, &qkvg, e.sc.normed, &.{ e.sc.q, e.sc.k, e.sc.v, e.sc.gate }, rows);
        const kv_slots = e.kv.slotsForLayer(li);
        const ring_win = e.kv.ringWindowForLayer(li);
        const is_full = cfg.isFull(li);
        const theta = if (is_full) 0.0 else cfg.layer_theta[li];
        var off: u64 = 0;
        for (chains) |c| {
            const c_rows: u32 = @intCast(c.tokens.len);
            const k_cache = e.kv.kPtr(c.slot, li);
            const v_cache = e.kv.vPtr(c.slot, li);
            const q_ptr = e.sc.q + off * q_row;
            const p_ptr = e.sc.positions + off * @sizeOf(i64);
            if (e.active_tree) {
                // Siblings share a position, not a slot: norm and rotate Q and K in place, then store K and V by row.
                const k_ptr = e.sc.k + off * kv_row;
                const v_ptr = e.sc.v + off * kv_row;
                try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.heads), 0, @intCast(cfg.head_dim), kv_slots, ring_win, theta, qk_scale, rms_eps, dt);
                try e.ops.launchRopeKvWrite(e.s, c_rows, k_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.kv_heads), 0, @intCast(cfg.head_dim), kv_slots, ring_win, theta, 1.0, rms_eps, dt);
                try ops.writeKvRows(e.s, c_rows, k_ptr, v_ptr, k_cache, v_cache, e.sc.tree_base_dev, kv_slots, ring_win, kv_dim);
            } else {
                try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, e.sc.k + off * kv_row, e.sc.v + off * kv_row, k_cache, v_cache, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, theta, qk_scale, rms_eps, dt);
            }
            if (is_last and kv_only_final_layer) break :layer_loop;
            try e.launchAttention(c_rows, q_ptr, k_cache, v_cache, e.sc.gate + off * q_row, e.sc.attn_out + off * q_row, p_ptr, kv_slots, ring_win, is_full);
            off += c_rows;
        }

        try proj(e, ops, ly.o_proj, e.sc.attn_out, e.sc.sublayer, rows);
        try e.ops.launchPostNormResidual(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, ly.pre_feedforward_layernorm, e.sc.normed, h, post_eps, rms_eps, true, dt);
        const gu = [_]Proj{ ly.mlp_gate_proj, ly.mlp_up_proj };
        try projMany(e, ops, &gu, e.sc.normed, &.{ e.sc.mlp_gate, e.sc.mlp_up }, rows);
        try e.ops.launchSwiglu(e.s, e.sc.mlp_gate, e.sc.mlp_up, e.sc.mlp_act, @as(u64, total_rows) * inter, dt);
        try proj(e, ops, ly.mlp_down_proj, e.sc.mlp_act, e.sc.sublayer, rows);

        const next_w = if (is_last) nw.final_norm else nw.layers[li + 1].input_layernorm;
        if (e.q4_ops) |q4_ops| {
            const cv_ptr: u64 = if (e.cvec) |cv| cv.dirPtr(li) else 0;
            const cv_scale: f32 = if (e.cvec) |cv| cv.scale else 0.0;
            var tap_ptr: u64 = 0;
            var ntaps: u32 = 0;
            var tap_idx: i32 = -1;
            if (e.drafter) |dr| if (total_rows <= dr.max_ctx_rows) if (dr.c.tapIndexOf(li)) |ti| {
                if (write_taps) tap_ptr = dr.taps_buf;
                ntaps = dr.c.ntaps;
                tap_idx = ti;
            };
            if (cv_ptr != 0 or tap_idx >= 0) {
                try q4_ops.launchPostNormResidualFused(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, cv_ptr, cv_scale, tap_ptr, ntaps, tap_idx, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
                continue;
            }
        }
        try e.ops.launchPostNormResidual(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
    }

    if (emit_count == 0) return;
    const emit: u32 = @intCast(emit_count);
    const in: cuda.qlinear.Rows = .{ .x = e.sc.normed + @as(u64, emit_from) * @as(u64, h) * elem, .part = e.nv.part };
    if (e.prompt_pass) {
        try ops.linear().promptF32(e.s, nw.lm_head, in, e.sc.logits, emit);
    } else {
        try ops.linear().decodeF32(e.s, nw.lm_head, in, e.sc.logits, emit);
    }
    try e.ops.launchLogitSoftcap(e.s, e.sc.logits, @as(u64, emit_count) * vocab, @floatCast(cfg.output_multiplier), @floatCast(cfg.final_logit_softcapping));
    try e.ops.launchArgmaxF32(e.s, emit, e.sc.logits, e.sc.pick_tokens, e.sc.pick_nonfinite, vocab);
}
