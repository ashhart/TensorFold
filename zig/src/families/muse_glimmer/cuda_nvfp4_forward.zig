//! ModelOpt NVFP4 forward pass for Muse-Glimmer-1.5-30B: lane decode rows, prompt GEMM prefill rows, BF16 activations.
const std = @import("std");
const cuda = @import("cuda");
const fwd = @import("cuda_forward.zig");
pub const nv = @import("cuda_nvfp4.zig");
const wts = @import("cuda_weights.zig");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const tp = @import("cuda_tp.zig");
const prefill_plan = @import("cuda_prefill_plan.zig");

const Engine = fwd.Engine;
const Chain = fwd.Chain;
const Proj = cuda.qlinear.Weight;

/// The engine's NVFP4 state: kernels, lane partials (decode rounds up to `rows`), row ids, --tp's join buffers.
pub const Nv = struct { ops: ?*const nv.Ops = null, part: u64 = 0, rows: usize = 0, iota: u64 = 0, tp: ?*tp.Link = null, block: u64 = 0, wide: u64 = 0, tap_mask: u64 = 0 };

/// Lane slice partials the widest decode round (at most `rows`, capped at the logit rows) takes over every projection.
fn partBytes(ops: *const nv.Ops, nw: *const nv.Nvfp4Weights, head: bool, rows: usize) usize {
    var part: usize = if (head) ops.partBytes(rows, nw.lm_head) else 0;
    const ly = nw.layers[0];
    for ([_]Proj{ ly.q_proj, ly.k_proj, ly.v_proj, ly.gate_proj, ly.o_proj, ly.mlp_gate_proj, ly.mlp_up_proj, ly.mlp_down_proj }) |w| {
        part = @max(part, ops.partBytes(rows, w));
    }
    return part;
}

/// Each of --tp's two join buffers: `rows` rows as wide as the widest the ranks join (0 on one GPU).
fn joinBytes(cfg: *const cfg_mod.Config, rows: usize) u64 {
    if (cfg.tp.world == 1) return 0;
    const inputs = cfg.tp.world * @max(cfg.heads * cfg.head_dim, cfg.intermediate);
    return @as(u64, rows) * @max(inputs, cfg.hidden) * cfg.dtype.byteSize();
}

/// Device scratch attach() adds over the dense scratch: lane partials, the row id table and --tp's join buffers.
pub fn scratchBytes(ops: *const nv.Ops, w: *const wts.Weights, max_batch_rows: usize) u64 {
    const nw = &(w.nvfp4 orelse return 0);
    const cfg = &w.config;
    return partBytes(ops, nw, cfg.tp.rank == 0, @min(max_batch_rows, layout.max_logit_rows)) + max_batch_rows * @sizeOf(u32) + 2 * joinBytes(cfg, max_batch_rows);
}

/// Allocate the lane's slice partials for the engine's widest decode round, the row ids, and --tp's join buffers.
pub fn attach(e: *Engine, ops: *const nv.Ops, link: ?*tp.Link) !void {
    const nw = &(e.w.nvfp4 orelse return error.UnsupportedDtype);
    const cfg = &e.w.config;
    if ((link != null) != (cfg.tp.world > 1)) return error.UnsupportedTp;
    if (link != null and e.q4_ops == null) return error.BuiltWithoutKernels;
    e.nv.rows = @min(e.max_batch_rows, e.max_logit_rows);
    e.nv.part = try e.allocBuf(partBytes(ops, nw, cfg.tp.rank == 0, e.nv.rows));
    if (link != null) for ([_]*u64{ &e.nv.block, &e.nv.wide }) |b| {
        b.* = try e.allocBuf(joinBytes(cfg, e.max_batch_rows));
    };
    e.nv.tp = link;
    const iota = try e.gpa.alloc(u32, e.max_batch_rows);
    defer e.gpa.free(iota);
    for (iota, 0..) |*v, i| v.* = @intCast(i);
    e.nv.iota = try e.allocBuf(iota.len * @sizeOf(u32));
    try e.d.check(e.d.api.cuMemcpyHtoD_v2(e.nv.iota, iota.ptr, iota.len * @sizeOf(u32)), "cuMemcpyHtoD");
    if (supportsPrefill(ops.prompt.capability, &e.w.config)) try e.prefill_mma.load(e.ops.attn_mod);
    e.nv.ops = ops;
}

fn proj(e: *const Engine, ops: *const nv.Ops, w: Proj, x: u64, out: u64, rows: u32) !void {
    const in: cuda.qlinear.Rows = .{ .x = x, .part = e.nv.part };
    if (e.prompt_pass) return ops.linear().prompt(e.s, w, in, out, rows);
    return ops.linear().decode(e.s, w, in, out, rows);
}

/// The rows o or down reads: `x`, with the ranks' columns (`width` bytes a rank) joined at --tp.
fn joinIn(e: *const Engine, x: u64, width: u64, rows: u32) !u64 {
    const t = e.nv.tp orelse return x;
    try t.join(x, e.nv.block, e.nv.wide, width, rows);
    return e.nv.wide;
}

/// Bytes of one o or down output row this rank computes.
fn outWidth(e: *const Engine, world: usize) u64 {
    return e.w.config.hidden / world * e.w.config.dtype.byteSize();
}

/// Where o or down writes: the sublayer rows, or this rank's place among the columns joinOut joins at --tp.
fn outAt(e: *const Engine, rows: u32) u64 {
    const t = e.nv.tp orelse return e.sc.sublayer;
    return (if (rows == 1) e.sc.sublayer else e.nv.block) + t.rank() * rows * outWidth(e, t.world());
}

/// The ranks' o or down columns side by side in the sublayer rows; each was summed whole on its own rank.
fn joinOut(e: *const Engine, rows: u32) !void {
    const t = e.nv.tp orelse return;
    try t.join(outAt(e, rows), e.nv.block, e.sc.sublayer, outWidth(e, t.world()), rows);
}

/// Bitmask of layers where rank 0's drafter taps fire at `total_rows`: every rank picks the same post-norm path.
pub fn drafterTapMask(e: *const Engine, total_rows: usize) u64 {
    const dr = e.drafter orelse return 0;
    if (total_rows > dr.max_ctx_rows) return 0;
    var mask: u64 = 0;
    for (0..@min(e.w.config.layers, 64)) |li| {
        if (dr.c.tapIndexOf(li) != null) mask |= @as(u64, 1) << @intCast(li);
    }
    return mask;
}

/// Whether layer `li` uses the fused post-norm residual kernel (cvec, local drafter tap, or rank 0's tap mask).
pub fn useFusedPostNorm(cv_ptr: u64, tap_idx: i32, tap_mask: u64, li: usize) bool {
    return cv_ptr != 0 or tap_idx >= 0 or (li < 64 and (tap_mask & (@as(u64, 1) << @intCast(li))) != 0);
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

/// Rank 0's step to the others, then the pass; a failure past the step stops every rank, as the others wait in it.
pub fn stepped(e: *Engine, t: *tp.Link, chains: []const Chain, total_rows: usize, emit_from: usize, emit_count: usize, options: prefill_plan.ForwardOptions) !void {
    try t.forward(chains, emit_from, emit_count, e.prompt_pass, options.write_taps, options.kv_only_final_layer, drafterTapMask(e, total_rows));
    return e.pass(chains, total_rows, emit_from, emit_count, options) catch |err| {
        cuda.tp_watch.fatal(@errorName(err));
        return err;
    };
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
        for (chains, 0..) |c, ci| {
            const c_rows: u32 = @intCast(c.tokens.len);
            const k_cache = e.kv.kPtr(c.slot, li);
            const v_cache = e.kv.vPtr(c.slot, li);
            const q_ptr = e.sc.q + off * q_row;
            const p_ptr = e.sc.positions + off * @sizeOf(i64);
            // a lone tree's captured pass carries the engine's flag, a shared pass each chain's own parents
            const is_tree = e.active_tree or c.parents != null;
            const base_dev = e.sc.tree_base_dev + ci * @sizeOf(i64);
            if (is_tree) {
                // Siblings share a position, not a slot: norm and rotate Q and K in place, then store K and V by row.
                const k_ptr = e.sc.k + off * kv_row;
                const v_ptr = e.sc.v + off * kv_row;
                try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.heads), 0, @intCast(cfg.head_dim), kv_slots, ring_win, theta, qk_scale, rms_eps, dt);
                try e.ops.launchRopeKvWrite(e.s, c_rows, k_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.kv_heads), 0, @intCast(cfg.head_dim), kv_slots, ring_win, theta, 1.0, rms_eps, dt);
                try ops.writeKvRows(e.s, c_rows, k_ptr, v_ptr, k_cache, v_cache, base_dev, kv_slots, ring_win, kv_dim);
            } else {
                try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, e.sc.k + off * kv_row, e.sc.v + off * kv_row, k_cache, v_cache, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, theta, qk_scale, rms_eps, dt);
            }
            if (is_last and kv_only_final_layer) break :layer_loop;
            try e.launchAttentionOver(if (is_tree) .{ e.sc.tree_masks + off * @sizeOf(u16), base_dev } else .{ 0, 0 }, c_rows, q_ptr, k_cache, v_cache, e.sc.gate + off * q_row, e.sc.attn_out + off * q_row, p_ptr, kv_slots, ring_win, is_full);
            off += c_rows;
        }

        try proj(e, ops, ly.o_proj, try joinIn(e, e.sc.attn_out, q_row, rows), outAt(e, rows), rows);
        try joinOut(e, rows);
        try e.ops.launchPostNormResidual(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, ly.pre_feedforward_layernorm, e.sc.normed, h, post_eps, rms_eps, true, dt);
        const gu = [_]Proj{ ly.mlp_gate_proj, ly.mlp_up_proj };
        try projMany(e, ops, &gu, e.sc.normed, &.{ e.sc.mlp_gate, e.sc.mlp_up }, rows);
        try e.ops.launchSwiglu(e.s, e.sc.mlp_gate, e.sc.mlp_up, e.sc.mlp_act, @as(u64, total_rows) * inter, dt);
        try proj(e, ops, ly.mlp_down_proj, try joinIn(e, e.sc.mlp_act, @as(u64, inter) * elem, rows), outAt(e, rows), rows);
        try joinOut(e, rows);

        const next_w = if (is_last) nw.final_norm else nw.layers[li + 1].input_layernorm;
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
        if (useFusedPostNorm(cv_ptr, tap_idx, e.nv.tap_mask, li)) {
            const q4_ops = e.q4_ops orelse return error.BuiltWithoutKernels;
            try q4_ops.launchPostNormResidualFused(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, cv_ptr, cv_scale, tap_ptr, ntaps, tap_idx, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
            continue;
        }
        try e.ops.launchPostNormResidual(e.s, rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
    }

    // logits are rank 0's alone: it holds the lm_head, samples and drafts
    if (emit_count == 0 or (if (e.nv.tp) |t| t.rank() != 0 else false)) return;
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

/// Optional prompt-only entries. Older fatbins keep the generic one-split kernel.
pub const Prefill = struct {
    full: ?cuda.Function = null,
    sliding: ?cuda.Function = null,

    pub fn load(self: *Prefill, mod: cuda.Module) !void {
        self.full = try mod.optionalFunction("tf_mg_gqa_prefill_full");
        self.sliding = try mod.optionalFunction("tf_mg_gqa_prefill_sliding");
    }

    pub fn select(self: *const Prefill, window: u32) ?cuda.Function {
        return switch (window) {
            0 => self.full,
            2048 => self.sliding,
            else => null,
        };
    }
};

/// The entries hold one GPU's whole head layout, so a --tp rank keeps the generic kernel whatever its share.
fn supportsPrefill(sm: u32, cfg: *const cfg_mod.Config) bool {
    return sm == 121 and cfg.tp.world == 1 and cfg.quant == .modelopt_nvfp4 and cfg.dtype == .bf16 and
        cfg.heads == 32 and cfg.kv_heads == 2 and cfg.head_dim == 128;
}

test "Muse prompt MMA requires the SM 121 NVFP4 target, one GPU and the exact head layout" {
    const whole: cfg_mod.Config = .{
        .layers = 52,
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .intermediate = 19968,
        .vocab = 202048,
        .max_position = 131072,
        .sliding_window = 2048,
        .quant = .modelopt_nvfp4,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 1,
        .output_multiplier = 1,
        .final_logit_softcapping = 20,
    };
    try std.testing.expect(supportsPrefill(121, &whole));
    for ([_]u32{ 80, 110, 120, 122 }) |sm| try std.testing.expect(!supportsPrefill(sm, &whole));
    var cfg = whole;
    for (std.enums.values(cfg_mod.Quant)) |q| {
        cfg.quant = q;
        try std.testing.expectEqual(q == .modelopt_nvfp4, supportsPrefill(121, &cfg));
    }
    cfg = whole;
    cfg.dtype = .fp16;
    try std.testing.expect(!supportsPrefill(121, &cfg));
    inline for (.{ "heads", "kv_heads", "head_dim" }) |field| {
        cfg = whole;
        @field(cfg, field) *= 2;
        try std.testing.expect(!supportsPrefill(121, &cfg));
    }
    for ([_]u32{ 0, 1 }) |rank| {
        const place: cfg_mod.Tp = .{ .rank = rank, .world = 2 };
        try std.testing.expect(!supportsPrefill(121, &(try whole.local(place))));
        // a rank whose share has the whole layout is refused for its world alone
        cfg = whole;
        cfg.tp = place;
        try std.testing.expect(!supportsPrefill(121, &cfg));
    }
}
