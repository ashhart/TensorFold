//! Ergo's layer stack: 3:1 local/global attention, dense and MoE blocks, its norms.
const std = @import("std");
const model = @import("model.zig");
const ergo = @import("ergo.zig");
const gpu = @import("gpu.zig");
const kergo = @import("kernels_ergo.zig");
const kmoe = @import("kernels_moe.zig");
const kops = @import("kernels_ops.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const Model = model.Model;

fn castU32(value: usize) error{IntegerOverflow}!u32 {
    return std.math.cast(u32, value) orelse error.IntegerOverflow;
}

fn ceilDivChecked(n: u32, d: u32) error{IntegerOverflow}!u32 {
    const sum = std.math.add(u32, n, d - 1) catch return error.IntegerOverflow;
    return sum / d;
}

pub fn validateForward(self: *const Model, rows: u32, want_logits: bool, all_row_logits: bool) !void {
    const c = self.c;
    if (c.num_layers == 0) return error.NoLayers;
    if (rows == 0) return error.EmptyPrompt;

    const inter = try castU32(c.intermediate_size);
    const l_kv = try castU32(c.num_kv_heads);
    const top_k = try castU32(c.num_experts_per_tok);
    const moe_inter = try castU32(c.moe_intermediate_size);
    const n_heads = try castU32(c.num_heads);
    const h = try castU32(c.hidden_size);
    _ = try castU32(c.head_dim);
    _ = try castU32(c.n_routed_experts);
    _ = std.math.add(u32, n_heads, l_kv) catch return error.IntegerOverflow;
    _ = std.math.add(u32, self.pos, rows) catch return error.IntegerOverflow;

    if (self.w.layers.len == 0) return error.NoLayers;
    if (self.w.layers.len < c.num_layers or self.w.ergo_layers.len < c.num_layers or c.num_layers > c.layer_is_sliding.len) {
        return error.LayerCountMismatch;
    }

    for (0..c.num_layers) |li| {
        _ = std.math.mul(usize, li, self.kv_layer_stride) catch return error.IntegerOverflow;
        const lw = self.w.layers[li];
        const elw = self.w.ergo_layers[li];
        if (c.layer_is_sliding[li]) _ = try castU32(c.sliding_window);
        if (!lw.is_moe) {
            const n_elems = std.math.mul(u32, rows, inter) catch return error.IntegerOverflow;
            _ = try ceilDivChecked(n_elems, kergo.WG_SIZE);
        } else {
            const su = lw.moe.shared_up orelse return error.InvalidErgoLayer;
            const sh_elems = std.math.mul(u32, rows, su.n) catch return error.IntegerOverflow;
            _ = try ceilDivChecked(sh_elems, kergo.WG_SIZE);
            if (elw.tfq5_moe) |ml| {
                _ = try ceilDivChecked(ml.moe_inter, 128);
                _ = try ceilDivChecked(ml.hidden_size, 128);
            } else {
                const pairs = std.math.mul(u32, rows, top_k) catch return error.IntegerOverflow;
                const act_elems = std.math.mul(u32, pairs, moe_inter) catch return error.IntegerOverflow;
                _ = try ceilDivChecked(act_elems, kergo.WG_SIZE);
            }
        }
    }
    if (want_logits and !all_row_logits) {
        const row_mul = std.math.mul(usize, @as(usize, rows - 1), @as(usize, h)) catch return error.IntegerOverflow;
        _ = std.math.mul(usize, row_mul, 4) catch return error.IntegerOverflow;
    }
}

pub fn forwardErgoLayers(self: *const Model, enc: *gpu.Encoder, rows: u32, want_logits: bool, all_row_logits: bool) !void {
    try validateForward(self, rows, want_logits, all_row_logits);
    return forwardErgoLayersValidated(self, enc, rows, want_logits, all_row_logits);
}

pub fn forwardErgoLayersValidated(self: *const Model, enc: *gpu.Encoder, rows: u32, want_logits: bool, all_row_logits: bool) !void {
    const c = self.c;
    const ep = &self.p.ergo_pipes.?;
    const h: u32 = try castU32(c.hidden_size);
    const inter: u32 = try castU32(c.intermediate_size);
    const l_hd: u32 = try castU32(c.head_dim);
    const l_kv: u32 = try castU32(c.num_kv_heads);
    const top_k: u32 = try castU32(c.num_experts_per_tok);
    const moe_inter: u32 = try castU32(c.moe_intermediate_size);
    const n_heads: u32 = try castU32(c.num_heads);
    const n_experts: u32 = try castU32(c.n_routed_experts);
    const qk_groups = std.math.add(u32, n_heads, l_kv) catch return error.IntegerOverflow;
    const kv_len = std.math.add(u32, self.pos, rows) catch return error.IntegerOverflow;

    // Entry RMSNorm (eps=1e-12, BF16-rounded) leaving h_buf in lossless FP32.
    enc.setPipeline(ep.rms_norm_bf16);
    enc.setBuffer(self.h_buf, 0, 0);
    enc.setRef(self.w.layers[0].input_norm.ref, 1);
    enc.setBuffer(self.normed_buf, 0, 2);
    enc.setU32Pair(h, rows, 3);
    enc.setF32U32(c.rms_eps, @backingInt(self.w.layers[0].input_norm.dtype), 4);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();

    for (0..c.num_layers) |li| {
        const lw = self.w.layers[li];
        const elw = self.w.ergo_layers[li];
        const cache_off = std.math.mul(usize, li, self.kv_layer_stride) catch return error.IntegerOverflow;
        const k_cache_ref = self.k_cache_buf.view(cache_off);
        const v_cache_ref = self.v_cache_buf.view(cache_off);
        const is_local = c.layer_is_sliding[li];
        const l_sw: u32 = if (is_local) try castU32(c.sliding_window) else 0;

        // 1. Attention: wqkv -> QK-norm + interleaved RoPE (local) / NoPE (global) -> GQA -> wo
        _ = self.dispatchLinear(enc, self.normed_buf.view(0), elw.wqkv, self.ergo_qkv_buf.view(0), rows, false);
        enc.barrier();

        const qk_flags: u32 = (if (is_local) kergo.ERGO_QK_FLAG_IS_LOCAL else 0) | kergo.ERGO_QK_FLAG_ROUND_BF16;
        const qkp = kergo.ErgoQkRopeParams{
            .n_heads = n_heads,
            .n_kv_heads = l_kv,
            .head_dim = l_hd,
            .pos = self.pos,
            .rows = rows,
            .ring_size = 0,
            .flags = qk_flags,
            .norm_dtype = @backingInt(elw.q_norm.dtype),
            .rope_theta = @floatCast(c.rope_theta),
            .eps = c.rms_eps,
            .qk_scale = ergo.qkScale(is_local, c.global_attention_scale),
        };
        enc.setPipeline(ep.qk_norm_rope);
        enc.setBuffer(self.ergo_qkv_buf, 0, 0);
        enc.setBuffer(self.q_buf, 0, 1);
        enc.setRef(k_cache_ref, 2);
        enc.setRef(v_cache_ref, 3);
        enc.setRef(elw.q_norm.ref, 4);
        enc.setRef(elw.k_norm.ref, 5);
        enc.setRef(self.w.inv_freq, 6);
        enc.setValue(qkp, 7);
        enc.dispatchGroups(qk_groups, rows, 1);
        enc.barrier();

        const scale = ergo.attentionScale(c.head_dim, is_local, c.global_attention_scale);
        const ap = kops.AttnParams{
            .n_heads = n_heads,
            .n_kv_heads = l_kv,
            .head_dim = l_hd,
            .kv_len = kv_len,
            .max_seq = self.max_context,
            .sliding_window = l_sw,
            .scale = scale,
            .softcap = 0.0,
        };
        if (rows == 1) {
            enc.setPipeline(self.p.gqa_decode_attn.?);
            enc.setBuffer(self.q_buf, 0, 0);
            enc.setRef(k_cache_ref, 1);
            enc.setRef(v_cache_ref, 2);
            enc.setBuffer(self.act_buf, 0, 3);
            enc.setAddr(0, 4);
            enc.setValue(ap, 5);
            enc.setU32Pair(0, 0, 7);
            enc.dispatchGroups(n_heads, 1, 1);
        } else {
            enc.setPipeline(self.p.gqa_prefill_attn.?);
            enc.setBuffer(self.q_buf, 0, 0);
            enc.setRef(k_cache_ref, 1);
            enc.setRef(v_cache_ref, 2);
            enc.setBuffer(self.act_buf, 0, 3);
            enc.setAddr(0, 4);
            enc.setValue(ap, 5);
            enc.setU32Pair(self.pos, rows, 6);
            enc.setU32Pair(0, 0, 7);
            enc.dispatchGroups(n_heads, rows, 1);
        }
        enc.barrier();

        _ = self.dispatchLinear(enc, self.act_buf.view(0), elw.wo, self.delta_buf.view(0), rows, false);
        enc.barrier();

        // 2. Post-attention gated spherical ErgoResidual + pre-FFN RMSNorm (FP32 residual preserved!)
        const attn_rp = kergo.ErgoResidualNormParams{
            .hidden = h,
            .rows = rows,
            .eps = c.rms_eps,
            .flags = kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
            .post_w_dtype = @backingInt(lw.post_attn_norm.dtype),
            .next_w_dtype = @backingInt(lw.pre_ff_norm.?.dtype),
            .shared_scale_dtype = 2,
        };
        enc.setPipeline(ep.residual_norm);
        enc.setBuffer(self.delta_buf, 0, 0);
        enc.setBuffer(self.h_buf, 0, 1);
        enc.setRef(lw.post_attn_norm.ref, 2);
        enc.setRef(elw.post_attn_res.alpha, 3);
        enc.setRef(elw.post_attn_res.beta, 4);
        enc.setRef(lw.pre_ff_norm.?.ref, 5);
        enc.setBuffer(self.normed_buf, 0, 6);
        enc.setAddr(0, 7);
        enc.setAddr(0, 8);
        enc.setValue(attn_rp, 9);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        // 3. FFN: Layer 0 dense non-gated ReLU^2, Layers 1..63 Ergo MoE + BF16 shared expert
        if (!lw.is_moe) {
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), lw.up_proj.?, self.mlp_up_buf.view(0), rows, false);
            enc.barrier();

            const n_elems = std.math.mul(u32, rows, inter) catch return error.IntegerOverflow;
            enc.setPipeline(ep.relu2);
            enc.setBuffer(self.mlp_up_buf, 0, 0);
            enc.setBuffer(self.mlp_up_buf, 0, 1);
            enc.setU32Pair(n_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
            enc.dispatchGroups(try ceilDivChecked(n_elems, kergo.WG_SIZE), 1, 1);
            enc.barrier();

            _ = self.dispatchLinear(enc, self.mlp_up_buf.view(0), lw.down_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
        } else {
            const mw = lw.moe;
            const su = mw.shared_up.?;
            const sd = mw.shared_down.?;

            // 3a. Router logits + independent BF16 shared-expert up projection share one normed_buf input pass
            self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                .{ .lw = mw.gate_proj, .y_ref = self.moe_logits_buf.view(0) },
                .{ .lw = su, .y_ref = self.mlp_up_buf.view(0) },
            }, rows);
            enc.barrier();

            const rtp = kergo.ErgoRouterParams{
                .num_experts = n_experts,
                .top_k = top_k,
                .rows = rows,
                .bias_dtype = if (mw.gate_bias) |gb| @backingInt(gb.dtype) else 0,
                .routed_scaling_factor = c.routed_scaling_factor,
            };
            enc.setPipeline(ep.sigmoid_topk_router);
            enc.setBuffer(self.moe_logits_buf, 0, 0);
            enc.setAddr(if (mw.gate_bias) |gb| gb.ref.gpu_addr else 0, 1);
            enc.setBuffer(self.moe_ids_buf, 0, 2);
            enc.setBuffer(self.moe_weights_buf, 0, 3);
            enc.setValue(rtp, 4);
            enc.dispatchGroups(rows, 1, 1);

            const sh_elems = std.math.mul(u32, rows, su.n) catch return error.IntegerOverflow;
            enc.setPipeline(ep.relu2);
            enc.setBuffer(self.mlp_up_buf, 0, 0);
            enc.setBuffer(self.mlp_up_buf, 0, 1);
            enc.setU32Pair(sh_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
            enc.dispatchGroups(try ceilDivChecked(sh_elems, kergo.WG_SIZE), 1, 1);
            enc.barrier();

            // 3b. Routed experts overlapped with independent BF16 shared-expert down projection
            if (elw.tfq5_moe) |ml| {
                const store = &self.w.tfq5_store.?;
                const mp = ktfq5.Tfq5MoeParams{
                    .hidden = ml.hidden_size,
                    .inter = ml.moe_inter,
                    .orig_hidden = ml.orig_hidden,
                    .orig_inter = ml.orig_inter,
                    .num_experts = ml.num_experts,
                    .top_k = top_k,
                    .rows = rows,
                    .flags = ktfq5.TFQ5_MOE_FLAG_ROUND_BF16,
                    .eps = c.rms_eps,
                    .scale_dtype = @backingInt(elw.expert_output_norm.?.dtype),
                };
                const su_sv_addr: u64 = if (ml.su_sv_buf) |b| b.gpu_addr else 0;

                enc.setPipeline(ep.tfq5_moe_up_relu2.?);
                enc.setBuffer(ml.weights_buf, 0, 0);
                enc.setBuffer(ml.scales_buf, 0, 1);
                enc.setAddr(su_sv_addr, 2);
                enc.setBuffer(ml.metas_buf, 0, 3);
                enc.setBuffer(store.tables.lut_fp16_buf, 0, 4);
                enc.setBuffer(self.normed_buf, 0, 5);
                enc.setBuffer(self.moe_ids_buf, 0, 6);
                enc.setBuffer(self.moe_act_buf, 0, 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(try ceilDivChecked(ml.moe_inter, 128), top_k, rows);

                const sd_used_f16 = self.dispatchLinear(enc, self.mlp_up_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
                if (!sd_used_f16) enc.barrier();

                enc.setPipeline(ep.tfq5_moe_down.?);
                enc.setBuffer(ml.weights_buf, 0, 0);
                enc.setBuffer(ml.scales_buf, 0, 1);
                enc.setAddr(su_sv_addr, 2);
                enc.setBuffer(ml.metas_buf, 0, 3);
                enc.setBuffer(store.tables.lut_fp16_buf, 0, 4);
                enc.setBuffer(self.moe_act_buf, 0, 5);
                enc.setBuffer(self.moe_ids_buf, 0, 6);
                enc.setBuffer(self.moe_out_buf, 0, 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(try ceilDivChecked(ml.hidden_size, 128), top_k, rows);
                enc.barrier();
            } else {
                self.dispatchMoeExpert(enc, self.normed_buf.view(0), mw.fc1_or_gate, self.moe_ids_buf.view(0), self.moe_gate_buf.view(0), rows, top_k, 0);
                const sd_used_f16 = self.dispatchLinear(enc, self.mlp_up_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
                if (!sd_used_f16) enc.barrier();

                const pairs = std.math.mul(u32, rows, top_k) catch return error.IntegerOverflow;
                const act_elems = std.math.mul(u32, pairs, moe_inter) catch return error.IntegerOverflow;
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.moe_gate_buf, 0, 0);
                enc.setBuffer(self.moe_act_buf, 0, 1);
                enc.setU32Pair(act_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
                enc.dispatchGroups(try ceilDivChecked(act_elems, kergo.WG_SIZE), 1, 1);
                enc.barrier();

                self.dispatchMoeExpert(enc, self.moe_act_buf.view(0), mw.down, self.moe_ids_buf.view(0), self.moe_out_buf.view(0), rows, top_k, kmoe.MOE_GEMV_FLAG_PER_SLOT_X);
                enc.barrier();
            }

            // 3c. Per-expert output RMSNorm (eps=1e-12, BF16) BEFORE weighted top-8 FP32 sum
            const exp_norm = elw.expert_output_norm.?;
            const esp = kergo.ErgoExpertSumParams{
                .hidden = h,
                .num_experts = n_experts,
                .top_k = top_k,
                .rows = rows,
                .eps = c.rms_eps,
                .scale_dtype = @backingInt(exp_norm.dtype),
                .round_bf16 = 1,
            };
            enc.setPipeline(ep.expert_rmsnorm_sum);
            enc.setBuffer(self.moe_out_buf, 0, 0);
            enc.setRef(exp_norm.ref, 1);
            enc.setBuffer(self.moe_ids_buf, 0, 2);
            enc.setBuffer(self.moe_weights_buf, 0, 3);
            enc.setBuffer(self.delta_buf, 0, 4);
            enc.setValue(esp, 5);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();
        }

        // 4. Post-FFN Residual + Shared Output RMSNorm + next layer input_norm (or final_norm)
        const has_sh = lw.is_moe;
        const sh_flag: u32 = if (has_sh) kergo.ERGO_RES_FLAG_HAS_SHARED else 0;
        const sh_scale_addr: u64 = if (has_sh) elw.shared_output_norm.?.ref.gpu_addr else 0;
        const sh_scale_dt: u32 = if (has_sh) @backingInt(elw.shared_output_norm.?.dtype) else 2;

        if (li + 1 < c.num_layers) {
            const next_w = self.w.layers[li + 1].input_norm;
            const ffn_rp = kergo.ErgoResidualNormParams{
                .hidden = h,
                .rows = rows,
                .eps = c.rms_eps,
                .flags = sh_flag | kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
                .post_w_dtype = @backingInt(lw.post_ff_norm.?.dtype),
                .next_w_dtype = @backingInt(next_w.dtype),
                .shared_scale_dtype = sh_scale_dt,
            };
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.h_buf, 0, 1);
            enc.setRef(lw.post_ff_norm.?.ref, 2);
            enc.setRef(elw.post_ffn_res.alpha, 3);
            enc.setRef(elw.post_ffn_res.beta, 4);
            enc.setRef(next_w.ref, 5);
            enc.setBuffer(self.normed_buf, 0, 6);
            enc.setAddr(if (has_sh) self.moe_shared_out_buf.gpu_addr else 0, 7);
            enc.setAddr(sh_scale_addr, 8);
            enc.setValue(ffn_rp, 9);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();
            self.captureTapIfNeeded(enc, li, rows);
        } else if (want_logits) {
            const norm_rows: u32 = if (all_row_logits) rows else 1;
            const row_off: usize = if (all_row_logits) 0 else blk: {
                const row_mul = std.math.mul(usize, @as(usize, rows - 1), @as(usize, h)) catch return error.IntegerOverflow;
                break :blk std.math.mul(usize, row_mul, 4) catch return error.IntegerOverflow;
            };
            const ffn_rp = kergo.ErgoResidualNormParams{
                .hidden = h,
                .rows = norm_rows,
                .eps = c.rms_eps,
                .flags = sh_flag | kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
                .post_w_dtype = @backingInt(lw.post_ff_norm.?.dtype),
                .next_w_dtype = @backingInt(self.w.final_norm.dtype),
                .shared_scale_dtype = sh_scale_dt,
            };
            enc.setPipeline(ep.residual_norm);
            enc.setRef(self.delta_buf.view(row_off), 0);
            enc.setRef(self.h_buf.view(row_off), 1);
            enc.setRef(lw.post_ff_norm.?.ref, 2);
            enc.setRef(elw.post_ffn_res.alpha, 3);
            enc.setRef(elw.post_ffn_res.beta, 4);
            enc.setRef(self.w.final_norm.ref, 5);
            enc.setBuffer(self.normed_buf, 0, 6);
            enc.setAddr(if (has_sh) self.moe_shared_out_buf.view(row_off).gpu_addr else 0, 7);
            enc.setAddr(sh_scale_addr, 8);
            enc.setValue(ffn_rp, 9);
            enc.dispatchGroups(norm_rows, 1, 1);
            enc.barrier();
            if (self.taps_buf != null and all_row_logits) self.captureTapIfNeeded(enc, li, rows);
        }
    }
}

test "forwardErgoLayers: zero layers and missing layer tables refuse" {
    const weights = @import("weights.zig");
    var empty_layers = [_]weights.LayerWeights{};
    var one_layer = [_]weights.LayerWeights{.{}};
    var empty_ergo = [_]weights.ErgoLayerWeights{};
    var one_ergo = [_]weights.ErgoLayerWeights{.{}};
    var m: Model = undefined;
    var enc: gpu.Encoder = undefined;
    m.pos = 0;
    m.c.num_layers = 0;
    m.c.hidden_size = 128;
    m.c.intermediate_size = 256;
    m.c.head_dim = 64;
    m.c.num_kv_heads = 2;
    m.c.num_experts_per_tok = 2;
    m.c.moe_intermediate_size = 64;
    m.c.num_heads = 4;
    m.c.n_routed_experts = 8;
    m.c.sliding_window = 4;
    m.c.layer_is_sliding = @splat(false);
    m.w.layers = &empty_layers;
    m.w.ergo_layers = &empty_ergo;
    m.kv_layer_stride = 0;

    try std.testing.expectError(error.NoLayers, forwardErgoLayers(&m, &enc, 1, true, false));
    m.c.num_layers = 1;
    try std.testing.expectError(error.NoLayers, forwardErgoLayers(&m, &enc, 1, true, false));

    m.w.layers = &one_layer;
    try std.testing.expectError(error.LayerCountMismatch, forwardErgoLayers(&m, &enc, 1, true, false));
    m.w.ergo_layers = &one_ergo;
    m.c.num_layers = 2;
    try std.testing.expectError(error.LayerCountMismatch, forwardErgoLayers(&m, &enc, 1, true, false));
}

test "forwardErgoLayers: geometry and activation overflow refuse before encoding" {
    const weights = @import("weights.zig");
    var layers = [_]weights.LayerWeights{.{}};
    var ergo_layers = [_]weights.ErgoLayerWeights{.{}};
    var m: Model = undefined;
    var enc: gpu.Encoder = undefined;
    m.pos = 0;
    m.c.num_layers = 1;
    m.c.hidden_size = 128;
    m.c.intermediate_size = 256;
    m.c.head_dim = 64;
    m.c.num_kv_heads = 2;
    m.c.num_experts_per_tok = 2;
    m.c.moe_intermediate_size = 64;
    m.c.num_heads = 4;
    m.c.n_routed_experts = 8;
    m.c.sliding_window = 4;
    m.c.layer_is_sliding = @splat(false);
    m.w.layers = &layers;
    m.w.ergo_layers = &ergo_layers;
    m.kv_layer_stride = 0;

    const over_u32: usize = @as(usize, std.math.maxInt(u32)) + 1;
    const fields = [_]*usize{
        &m.c.hidden_size,
        &m.c.intermediate_size,
        &m.c.head_dim,
        &m.c.num_kv_heads,
        &m.c.num_experts_per_tok,
        &m.c.moe_intermediate_size,
        &m.c.num_heads,
        &m.c.n_routed_experts,
    };
    for (fields) |field| {
        const saved = field.*;
        field.* = over_u32;
        try std.testing.expectError(error.IntegerOverflow, forwardErgoLayers(&m, &enc, 1, false, false));
        field.* = saved;
    }

    m.c.num_heads = std.math.maxInt(u32);
    try std.testing.expectError(error.IntegerOverflow, forwardErgoLayers(&m, &enc, 1, false, false));
    m.c.num_heads = 4;

    m.c.layer_is_sliding[0] = true;
    m.c.sliding_window = over_u32;
    try std.testing.expectError(error.IntegerOverflow, forwardErgoLayers(&m, &enc, 1, false, false));
    m.c.layer_is_sliding[0] = false;
    m.c.sliding_window = 4;

    try std.testing.expectError(error.IntegerOverflow, forwardErgoLayers(&m, &enc, std.math.maxInt(u32), false, false));
    m.pos = std.math.maxInt(u32);
    try std.testing.expectError(error.IntegerOverflow, forwardErgoLayers(&m, &enc, 2, false, false));
}
