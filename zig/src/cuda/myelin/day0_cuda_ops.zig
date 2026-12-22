//! CUDA kernel dispatchers for Day-0 Universal Engine routing all 8 OpenKinds through Day0CudaTuner slots.
const abi = @import("../abi.zig");
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const launch = @import("../launch.zig");
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const dd = @import("day0_cuda_deltanet_kernels.zig");
const tuner_mod = @import("day0_cuda_tuner.zig");
const dm = @import("day0_cuda_model.zig");

pub const argmax_blocks: u32 = 256;

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Packs value arguments into `launch.Args` and launches `f` on `s`.
pub fn runKernel(f: Function, grid: abi.Dim3, block: abi.Dim3, shared: u32, s: Stream, vals: anytype) !void {
    var args: launch.Args = .{};
    inline for (vals) |v| args.add(v);
    try launch.launch(f, .{ .grid = grid, .block = block, .shared = shared }, s, &args);
}

pub fn embedToken(m: *const dm.Day0CudaModel, s: Stream, tok_id: u32, tok_dev: u64, out: u64) !void {
    if (m.embed.isQuant()) {
        const a: dq.QEmbedArgs = .{ .m = 1, .hidden = m.cfg.hidden, .bits = m.embed.bits, .group = m.embed.group };
        try runKernel(m.quant_mod.embed_quant, .{ .x = ceilDiv(m.cfg.hidden, 256), .y = 1 }, .{ .x = 256 }, 0, s, .{ m.embed.w.ptr, m.embed.scales.?.ptr, m.embed.biases.?.ptr, tok_dev, out, a });
        return;
    }
    try runKernel(m.core_mod.embed, .{ .x = ceilDiv(m.cfg.hidden, 256) }, .{ .x = 256 }, 0, s, .{ m.embed.w.ptr, out, tok_id, m.cfg.hidden });
}

pub fn embedRows(m: *const dm.Day0CudaModel, s: Stream, ids_dev: u64, rows: u32, out: u64) !void {
    if (m.embed.isQuant()) {
        const a: dq.QEmbedArgs = .{ .m = rows, .hidden = m.cfg.hidden, .bits = m.embed.bits, .group = m.embed.group };
        try runKernel(m.quant_mod.embed_quant, .{ .x = ceilDiv(m.cfg.hidden, 256), .y = rows }, .{ .x = 256 }, 0, s, .{ m.embed.w.ptr, m.embed.scales.?.ptr, m.embed.biases.?.ptr, ids_dev, out, a });
        return;
    }
    const a: dp.EmbedRowsArgs = .{ .m = rows, .hidden = m.cfg.hidden };
    try runKernel(m.prefill_mod.embed_rows, .{ .x = ceilDiv(m.cfg.hidden, 256), .y = rows }, .{ .x = 256 }, 0, s, .{ m.embed.w.ptr, ids_dev, out, a });
}

pub fn scaleBf16(m: *const dm.Day0CudaModel, s: Stream, buf: u64, total: u32, scale: f32) !void {
    const a: dk.ScaleArgs = .{ .total = total, .scale = scale };
    try runKernel(m.core_mod.scale_bf16, .{ .x = ceilDiv(total, 256) }, .{ .x = 256 }, 0, s, .{ buf, a });
}

pub fn addRes(m: *const dm.Day0CudaModel, s: Stream, h: u64, r: u64, ho: u64, total: u32, res_scale: f32) !void {
    if (res_scale == 1.0) {
        try runKernel(m.core_mod.add, .{ .x = ceilDiv(total, 256) }, .{ .x = 256 }, 0, s, .{ h, r, ho, total });
    } else {
        const a: dk.AddScaledArgs = .{ .total = total, .res_scale = res_scale };
        try runKernel(m.core_mod.add_scaled, .{ .x = ceilDiv(total, 256) }, .{ .x = 256 }, 0, s, .{ h, r, ho, a });
    }
}

pub fn norm(m: *const dm.Day0CudaModel, s: Stream, x: u64, w: u64, bias: ?u64, xo: u64, rows: u32, add_one: bool) !void {
    if (!add_one and bias == null and !m.is_layernorm) {
        const a: dk.NormArgs = .{ .hidden = m.cfg.hidden, .rows = rows, .eps = m.cfg.eps };
        try runKernel(m.core_mod.rms_norm, .{ .x = 1, .y = rows }, .{ .x = 256 }, 0, s, .{ x, w, xo, a });
    } else {
        const pb: u64 = bias orelse 0;
        const flags: u32 = (@as(u32, @intFromBool(add_one))) | (if (bias != null) @as(u32, 2) else 0);
        const a: dk.NormExtArgs = .{ .hidden = m.cfg.hidden, .rows = rows, .eps = m.cfg.eps, .res_scale = 1.0, .flags = flags };
        try runKernel(m.core_mod.rms_norm_ext, .{ .x = 1, .y = rows }, .{ .x = 256 }, 0, s, .{ x, w, pb, xo, a });
    }
}

pub fn fusedAddNorm(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, h: u64, r: u64, w: u64, bias: ?u64, ho: u64, xo: u64, rows: u32, add_one: bool, res_scale: f32) !void {
    if (!add_one and bias == null and !m.is_layernorm and res_scale == 1.0) {
        const n_bucket: u32 = if (rows == 1) 1 else 64;
        const choice = t.resolveDispatch(.{ .kind = .day0_add_norm, .k = m.cfg.hidden, .n = n_bucket }, m.core_mod.fused_add_norm);
        const blk = choice.launch.base.resolveBlock(256, 1, 1);
        const a: dk.NormArgs = .{ .hidden = m.cfg.hidden, .rows = rows, .eps = m.cfg.eps };
        try runKernel(choice.func, .{ .x = 1, .y = rows }, blk, choice.launch.base.smem_bytes, s, .{ h, r, w, ho, xo, a });
    } else {
        const pb: u64 = bias orelse 0;
        const flags: u32 = (@as(u32, @intFromBool(add_one))) | (if (bias != null) @as(u32, 2) else 0);
        const a: dk.NormExtArgs = .{ .hidden = m.cfg.hidden, .rows = rows, .eps = m.cfg.eps, .res_scale = res_scale, .flags = flags };
        try runKernel(m.core_mod.fused_add_norm_ext, .{ .x = 1, .y = rows }, .{ .x = 256 }, 0, s, .{ h, r, w, pb, ho, xo, a });
    }
}

pub fn linear(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, x: u64, w: *const dm.LinearWeight, y: u64, rows: u32) !void {
    const pb: u64 = if (w.bias) |b| b.ptr else 0;
    const has_b: u32 = if (w.bias != null) 1 else 0;
    if (w.isQuant()) {
        const ps = w.scales.?.ptr;
        const pz = w.biases.?.ptr;
        if (rows == 1) {
            const ch = t.resolveDispatch(.{ .kind = .day0_qmv, .k = w.in_dim, .n = w.out_dim, .bits = w.bits, .group = w.group }, m.quant_mod.qmv_affine);
            const blk = ch.launch.base.resolveBlock(128, 1, 1);
            const rpb = @max(1, (blk.x / 32) * ch.launch.cols_per_warp);
            const a: dq.QmvArgs = .{ .n = w.out_dim, .k = w.in_dim, .bits = w.bits, .group = w.group, .has_bias = has_b };
            try runKernel(ch.func, .{ .x = ceilDiv(w.out_dim, rpb) }, blk, ch.launch.base.smem_bytes, s, .{ x, w.w.ptr, ps, pz, pb, y, a });
        } else {
            const ch = t.resolveDispatch(.{ .kind = .day0_qmm, .k = w.in_dim, .n = w.out_dim, .bits = w.bits, .group = w.group }, m.quant_mod.qmm_affine);
            const blk = ch.launch.base.resolveBlock(128, 1, 1);
            const cpb = @max(1, (blk.x / 32) * ch.launch.cols_per_warp);
            const tm = @max(1, ch.launch.tile_m);
            const a: dq.QmmArgs = .{ .m = rows, .n = w.out_dim, .k = w.in_dim, .bits = w.bits, .group = w.group, .has_bias = has_b };
            try runKernel(ch.func, .{ .x = ceilDiv(w.out_dim, cpb), .y = ceilDiv(rows, tm) }, blk, ch.launch.base.smem_bytes, s, .{ x, w.w.ptr, ps, pz, pb, y, a });
        }
        return;
    }
    if (rows == 1) {
        const ch = t.resolveDispatch(.{ .kind = .day0_gemv, .k = w.in_dim, .n = w.out_dim }, m.core_mod.gemv_bf16);
        const blk = ch.launch.base.resolveBlock(128, 1, 1);
        const rpb = @max(1, (blk.x / 32) * ch.launch.cols_per_warp);
        const a: dk.GemvArgs = .{ .n = w.out_dim, .k = w.in_dim, .has_bias = has_b };
        try runKernel(ch.func, .{ .x = ceilDiv(w.out_dim, rpb) }, blk, ch.launch.base.smem_bytes, s, .{ x, w.w.ptr, pb, y, a });
    } else {
        const ch = t.resolveDispatch(.{ .kind = .day0_gemm, .k = w.in_dim, .n = w.out_dim }, m.prefill_mod.gemm_bf16);
        const blk = ch.launch.base.resolveBlock(128, 1, 1);
        const tm = @max(1, ch.launch.tile_m);
        const tn = @max(1, ch.launch.tile_n);
        const a: dp.GemmArgs = .{ .m = rows, .n = w.out_dim, .k = w.in_dim, .has_bias = has_b };
        try runKernel(ch.func, .{ .x = ceilDiv(w.out_dim, tn), .y = ceilDiv(rows, tm) }, blk, ch.launch.base.smem_bytes, s, .{ x, w.w.ptr, pb, y, a });
    }
}

pub fn actMul(m: *const dm.Day0CudaModel, s: Stream, g: u64, u: u64, out: u64, total: u32) !void {
    const a: dk.ActMulArgs = .{ .n = total, .act = @backingInt(m.cfg.act) };
    try runKernel(m.core_mod.act_mul, .{ .x = ceilDiv(total, 256) }, .{ .x = 256 }, 0, s, .{ g, u, out, a });
}

/// Fused BF16 Gate+Up+SwiGLU GEMV epilogue (0-ULP bit-identical to separate gate/up GEMV + SiLU mul).
pub fn fusedGateUpSilu(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, x: u64, wg: *const dm.LinearWeight, wu: *const dm.LinearWeight, out: u64) !void {
    const ch = t.resolveDispatch(.{ .kind = .day0_gate_up, .k = wg.in_dim, .n = wg.out_dim }, m.core_mod.fused_gate_up_silu);
    const blk = ch.launch.base.resolveBlock(64, 1, 1);
    const rpb = @max(1, (blk.x / 32) * ch.launch.cols_per_warp);
    const a: dk.GemvArgs = .{ .n = wg.out_dim, .k = wg.in_dim, .has_bias = 0 };
    try runKernel(ch.func, .{ .x = ceilDiv(wg.out_dim, rpb) }, blk, ch.launch.base.smem_bytes, s, .{ x, wg.w.ptr, wu.w.ptr, out, a });
}

pub fn qkNorm(m: *const dm.Day0CudaModel, s: Stream, x: u64, w: u64, heads: u32, head_dim: u32, rows: u32, full: bool) !void {
    const flags: u32 = @intFromBool(m.norm_add_one);
    if (full) {
        const a: dk.NormExtArgs = .{ .hidden = heads * head_dim, .rows = rows, .eps = m.cfg.eps, .res_scale = 1.0, .flags = flags };
        try runKernel(m.core_mod.rms_norm_ext, .{ .x = 1, .y = rows }, .{ .x = 256 }, 0, s, .{ x, w, @as(u64, 0), x, a });
    } else {
        const a: dq.QkNormArgs = .{ .heads = heads, .head_dim = head_dim, .rows = rows, .eps = m.cfg.eps, .flags = flags };
        try runKernel(m.quant_mod.qk_norm, .{ .x = heads, .y = rows }, .{ .x = 32 }, 0, s, .{ x, w, a });
    }
}

pub fn ropeKv(m: *const dm.Day0CudaModel, s: Stream, q: u64, k: u64, v: u64, kc: u64, vc: u64, inv_freq: u64, pos: u32, rows: u32, max_seq: u32, mscale: f32, no_rope: bool) !void {
    const half_d = m.cfg.head_dim / 2;
    const bx = @min(half_d, 128);
    const kv_fp16: u32 = @intFromBool(m.cfg.kv_dtype == .fp16);
    if (rows == 1) {
        const a: dk.RopeTblArgs = .{ .heads = m.cfg.heads, .kv_heads = m.cfg.kv_heads, .head_dim = m.cfg.head_dim, .rot_dim = m.cfg.rotDim(), .pos = pos, .max_seq = max_seq, .mscale = mscale, .no_rope = @intFromBool(no_rope), .kv_fp16 = kv_fp16 };
        try runKernel(m.core_mod.rope_kv_tbl, .{ .x = ceilDiv(half_d, bx), .y = m.cfg.heads + m.cfg.kv_heads }, .{ .x = bx }, 0, s, .{ q, k, v, kc, vc, inv_freq, a });
    } else {
        const a: dp.RopePrefillTblArgs = .{ .heads = m.cfg.heads, .kv_heads = m.cfg.kv_heads, .head_dim = m.cfg.head_dim, .rot_dim = m.cfg.rotDim(), .start_pos = pos, .m = rows, .max_seq = max_seq, .mscale = mscale, .no_rope = @intFromBool(no_rope), .kv_fp16 = kv_fp16 };
        try runKernel(m.prefill_mod.rope_kv_rows_tbl, .{ .x = ceilDiv(half_d, bx), .y = m.cfg.heads + m.cfg.kv_heads, .z = rows }, .{ .x = bx }, 0, s, .{ q, k, v, kc, vc, inv_freq, a });
    }
}

pub fn gqaAttn(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, q: u64, kc: u64, vc: u64, out: u64, pos: u32, rows: u32, max_seq: u32, window: u32) !void {
    const scale = m.cfg.effectiveAttnScale();
    const kv_fp16: u32 = @intFromBool(m.cfg.kv_dtype == .fp16);
    if (rows == 1) {
        const ch = t.resolveDispatch(.{ .kind = .day0_attn, .k = m.cfg.head_dim, .n = m.cfg.heads }, m.core_mod.gqa_attn);
        const a: dk.AttnArgs = .{ .heads = m.cfg.heads, .kv_heads = m.cfg.kv_heads, .head_dim = m.cfg.head_dim, .seq_len = pos + 1, .max_seq = max_seq, .scale = scale, .window = window, .softcap = m.cfg.attn_logit_softcapping, .kv_fp16 = kv_fp16 };
        try runKernel(ch.func, .{ .x = m.cfg.heads }, ch.launch.base.resolveBlock(128, 1, 1), ch.launch.base.smem_bytes, s, .{ q, kc, vc, out, a });
    } else {
        const ch = t.resolveDispatch(.{ .kind = .day0_prefill, .k = m.cfg.head_dim, .n = m.cfg.heads }, m.prefill_mod.gqa_prefill);
        const a: dp.AttnPrefillArgs = .{ .heads = m.cfg.heads, .kv_heads = m.cfg.kv_heads, .head_dim = m.cfg.head_dim, .start_pos = pos, .m = rows, .max_seq = max_seq, .scale = scale, .window = window, .softcap = m.cfg.attn_logit_softcapping, .kv_fp16 = kv_fp16 };
        try runKernel(ch.func, .{ .x = m.cfg.heads, .y = rows }, ch.launch.base.resolveBlock(128, 1, 1), ch.launch.base.smem_bytes, s, .{ q, kc, vc, out, a });
    }
}

pub fn splitQGate(m: *const dm.Day0CudaModel, s: Stream, qg: u64, q: u64, rows: u32) !void {
    const a: dk.SplitGateArgs = .{ .heads = m.cfg.heads, .head_dim = m.cfg.head_dim, .rows = rows, .mode = 0 };
    const bx = @min(m.cfg.head_dim, 128);
    try runKernel(m.core_mod.split_q_gate, .{ .x = ceilDiv(m.cfg.head_dim, bx), .y = m.cfg.heads, .z = rows }, .{ .x = bx }, 0, s, .{ qg, q, a });
}

pub fn applyAttnGate(m: *const dm.Day0CudaModel, s: Stream, out: u64, gate: u64, rows: u32, mode: u32) !void {
    const a: dk.SplitGateArgs = .{ .heads = m.cfg.heads, .head_dim = m.cfg.head_dim, .rows = rows, .mode = mode };
    const bx = @min(m.cfg.head_dim, 128);
    try runKernel(m.core_mod.apply_attn_gate, .{ .x = ceilDiv(m.cfg.head_dim, bx), .y = m.cfg.heads, .z = rows }, .{ .x = bx }, 0, s, .{ out, gate, a });
}

pub fn moeRoute(m: *const dm.Day0CudaModel, s: Stream, logits: u64, bias: u64, has_bias: bool, ids: u64, weights: u64) !void {
    const mc = m.cfg.moe.?;
    const flags: u32 = (@as(u32, @intFromBool(mc.norm_topk))) | (if (mc.sigmoid_router) @as(u32, 2) else 0);
    const a: dq.MoeRouteArgs = .{ .experts = mc.experts, .top_k = mc.top_k, .flags = flags, .scaling = mc.routed_scaling_factor, .logit_scale = m.cfg.output_multiplier, .has_bias = @intFromBool(has_bias) };
    try runKernel(m.quant_mod.moe_route, .{ .x = 1 }, .{ .x = 32 }, 0, s, .{ logits, bias, ids, weights, a });
}

pub fn moeLinear(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, x: u64, bank: *const dm.ExpertBank, ids: u64, y: u64, slot_idx: u32) !void {
    const a: dq.MoeLinearArgs = .{ .n = bank.out_dim, .k = bank.in_dim, .bits = bank.bits, .group = bank.group, .slot = slot_idx, .w_stride_elems = bank.w_stride_elems, .sb_stride_elems = bank.sb_stride_elems };
    if (bank.isQuant()) {
        try runKernel(m.quant_mod.moe_quant, .{ .x = ceilDiv(bank.out_dim, 4) }, .{ .x = 128 }, 0, s, .{ x, bank.w.ptr, bank.scales.?.ptr, bank.biases.?.ptr, ids, y, a });
    } else {
        const ch = t.resolveDispatch(.{ .kind = .day0_moe_bf16, .k = bank.in_dim, .n = bank.out_dim }, m.quant_mod.moe_bf16);
        const blk = ch.launch.base.resolveBlock(128, 1, 1);
        const rpb = @max(1, (blk.x / 32) * ch.launch.cols_per_warp);
        try runKernel(ch.func, .{ .x = ceilDiv(bank.out_dim, rpb) }, blk, ch.launch.base.smem_bytes, s, .{ x, bank.w.ptr, ids, y, a });
    }
}

pub fn moeAccum(m: *const dm.Day0CudaModel, s: Stream, res: u64, exp_out: u64, weights: u64, slot_idx: u32, first: bool) !void {
    const a: dq.MoeAccumArgs = .{ .hidden = m.cfg.hidden, .slot = slot_idx, .first = @intFromBool(first) };
    try runKernel(m.quant_mod.moe_accum, .{ .x = ceilDiv(m.cfg.hidden, 256) }, .{ .x = 256 }, 0, s, .{ res, exp_out, weights, a });
}

pub fn sharedGateAccum(m: *const dm.Day0CudaModel, s: Stream, res: u64, shared: u64, x: u64, gw: u64, rows: u32) !void {
    const a: dk.SharedGateAccumArgs = .{ .hidden = m.cfg.hidden, .rows = rows };
    try runKernel(m.core_mod.shared_gate_accum, .{ .x = 1, .y = rows }, .{ .x = 256 }, 0, s, .{ res, shared, x, gw, a });
}

pub fn gdnRun(m: *const dm.Day0CudaModel, t: *tuner_mod.Day0CudaTuner, s: Stream, w: *const dm.DeltaNetWeights, qkv_in: u64, qkv_act: u64, z: u64, a_in: u64, b_in: u64, y_rec: u64, out: u64, conv_st: u64, delta_st: u64, rows: u32) !void {
    const la = m.cfg.linear_attn.?;
    const dm_mod = m.deltanet_mod.?;
    const conv_dim = 2 * la.key_heads * la.key_dim + la.val_heads * la.val_dim;
    const pcb: u64 = if (w.conv_b) |b| b.ptr else 0;
    const ca: dd.ConvSiluArgs = .{ .m = rows, .conv_dim = conv_dim, .taps = la.conv_kernel, .has_bias = @intFromBool(w.conv_b != null) };
    try runKernel(dm_mod.conv_silu, .{ .x = ceilDiv(conv_dim, 256) }, .{ .x = 256 }, 0, s, .{ qkv_in, w.conv_w.ptr, pcb, conv_st, qkv_act, ca });

    const ch = t.resolveDispatch(.{ .kind = .day0_deltanet, .k = la.key_dim, .n = la.val_dim }, dm_mod.gdn_step);
    const blk = ch.launch.base.resolveBlock(32, 1, 1);
    const cols = @max(1, ch.launch.cols_per_warp);
    const sa: dd.GdnStepArgs = .{ .m = rows, .nk = la.key_heads, .nv = la.val_heads, .dk = la.key_dim, .dv = la.val_dim };
    try runKernel(ch.func, .{ .x = la.val_heads, .y = ceilDiv(la.val_dim, cols) }, blk, ch.launch.base.smem_bytes, s, .{ qkv_act, a_in, b_in, w.a_log.ptr, w.dt_bias.ptr, delta_st, y_rec, sa });

    const na: dd.GdnNormGateArgs = .{ .m = rows, .nv = la.val_heads, .dv = la.val_dim, .eps = m.cfg.eps };
    try runKernel(dm_mod.norm_gate, .{ .x = la.val_heads, .y = rows }, .{ .x = 32 }, 0, s, .{ y_rec, z, w.norm_w.ptr, out, na });
}

pub fn logitPost(m: *const dm.Day0CudaModel, s: Stream, logits: u64) !void {
    const scale = m.cfg.effectiveLogitScale();
    if (scale == 1.0 and m.cfg.final_logit_softcapping == 0.0) return;
    const a: dk.LogitPostArgs = .{ .vocab = m.cfg.vocab, .scale = scale, .softcap = m.cfg.final_logit_softcapping };
    try runKernel(m.core_mod.logit_post, .{ .x = ceilDiv(m.cfg.vocab, 256) }, .{ .x = 256 }, 0, s, .{ logits, a });
}

pub fn argmax(m: *const dm.Day0CudaModel, s: Stream, logits: u64, bvals: u64, bids: u64, out_id: u64) !void {
    const a: dk.ArgmaxArgs = .{ .vocab = m.cfg.vocab, .blocks = argmax_blocks };
    try runKernel(m.core_mod.argmax_stage1, .{ .x = argmax_blocks }, .{ .x = 256 }, 0, s, .{ logits, bvals, bids, a });
    try runKernel(m.core_mod.argmax_stage2, .{ .x = 1 }, .{ .x = 32 }, 0, s, .{ bvals, bids, out_id, a });
}
