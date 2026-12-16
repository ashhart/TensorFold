//! Per-layer forward helpers: MLA attention and full attention.
const std = @import("std");
const model = @import("model.zig");
const model_params = @import("model_params.zig");
const mtl = @import("metal4.zig");
const w_mod = @import("weights.zig");
const AttnFlashParams = model_params.AttnFlashParams;
const AttnPrepParams = model_params.AttnPrepParams;
const Fwd = model.Fwd;
const GenFlashParams = model_params.GenFlashParams;
const GenPrepParams = model_params.GenPrepParams;
const MlaFlashParams = model_params.MlaFlashParams;
const MlaKvAParams = model_params.MlaKvAParams;
const MlaNormParams = model_params.MlaNormParams;
const MlaQPrepParams = model_params.MlaQPrepParams;
const MlaScatterParams = model_params.MlaScatterParams;
const Model = model.Model;
const Qwen35Decode1Params = model_params.Qwen35Decode1Params;
const Std128Decode1Params = model_params.Std128Decode1Params;
const Std128PrepParams = model_params.Std128PrepParams;

fn usesTfq3Scratch(lw: w_mod.LinearWeight) bool {
    return switch (lw) {
        .tfq3 => true,
        .concat => |cat| for (0..cat.count) |i| {
            if (cat.parts[i] == .tfq3) break true;
        } else false,
        else => false,
    };
}

/// An MLA attention layer.
pub fn layerMla(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const rows = f.rows;
    const is_tree = f.is_tree;
    _ = li;
    const k_ref = self.k_cache_buf.view(f.full_idx * self.kv_layer_stride);
    const v_ref = self.v_cache_buf.view(f.full_idx * self.kv_layer_stride);
    f.full_idx += 1;
    const ml = lw.mla;

    // 1. Overlap x -> kv_a and x -> q_a/q_proj while sums_buf holds normed_buf sums (disjoint outputs).
    const q_first = if (ml.has_q_lora) ml.q_a_proj else ml.q_proj;
    const q_dst = if (ml.has_q_lora) self.mla_q_raw_buf.view(0) else self.proj_big_buf.view(0);
    self.dispatchQk(enc, self.normed_buf.view(0), ml.kv_a_proj, self.sums_buf.view(0), self.mla_kv_a_buf.view(0), rows, 1);
    if (usesTfq3Scratch(ml.kv_a_proj) or usesTfq3Scratch(q_first)) enc.barrier();
    self.dispatchQk(enc, self.normed_buf.view(0), q_first, self.sums_buf.view(0), q_dst, rows, 1);
    enc.barrier();

    // 2. Q path: optional q_a_layernorm -> q_b_proj -> RoPE on q_pe into attn_q_buf
    if (ml.has_q_lora) {
        enc.setPipeline(self.p.mla_rms_norm_sums);
        enc.setBuffer(self.mla_q_raw_buf, 0, 0);
        enc.setRef(ml.q_a_bias orelse self.w.final_norm, 1);
        enc.setRef(ml.q_a_norm, 2);
        enc.setBuffer(self.mla_q_norm_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(MlaNormParams{
            .rows = rows,
            .dim = @intCast(c.q_lora_rank),
            .sums_stride = self.sums_stride,
            .has_bias = if (ml.q_a_bias != null) 1 else 0,
            .eps = c.rms_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchQk(enc, self.mla_q_norm_buf.view(0), ml.q_b_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
        enc.barrier();
    }

    enc.setPipeline(self.p.mla_q_rope);
    enc.setBuffer(self.proj_big_buf, 0, 0);
    enc.setBuffer(self.inv_freq_buf, 0, 1);
    enc.setBuffer(self.positions_buf, 0, 2);
    enc.setBuffer(self.attn_q_buf, 0, 3);
    enc.setValue(MlaQPrepParams{
        .rows = rows,
        .num_heads = @intCast(c.num_heads),
        .qk_nope_dim = @intCast(c.qk_nope_head_dim),
        .qk_rope_dim = @intCast(c.qk_rope_head_dim),
        .rope_interleaved = if (c.rope_interleaved) 1 else 0,
        .rope_mscale = c.rope_mscale,
    }, 4);
    enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    // 3. KV path: RMSNorm(kv_latent) + RoPE(k_pe) -> kv_b_proj -> scatter into K/V cache
    enc.setPipeline(self.p.mla_kv_a_norm_rope);
    enc.setBuffer(self.mla_kv_a_buf, 0, 0);
    enc.setRef(ml.kv_a_bias orelse self.w.final_norm, 1);
    enc.setRef(ml.kv_a_norm, 2);
    enc.setBuffer(self.inv_freq_buf, 0, 3);
    enc.setBuffer(self.positions_buf, 0, 4);
    enc.setBuffer(self.mla_kv_lat_buf, 0, 5);
    enc.setBuffer(self.mla_kpe_buf, 0, 6);
    enc.setBuffer(self.sums_buf, 0, 7);
    enc.setValue(MlaKvAParams{
        .rows = rows,
        .kv_lora_rank = @intCast(c.kv_lora_rank),
        .qk_rope_dim = @intCast(c.qk_rope_head_dim),
        .sums_stride = self.sums_stride,
        .has_bias = if (ml.kv_a_bias != null) 1 else 0,
        .rope_interleaved = if (c.rope_interleaved) 1 else 0,
        .eps = c.rms_eps,
        .rope_mscale = c.rope_mscale,
    }, 8);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    self.dispatchQk(enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
    enc.barrier();

    const kv_row_stride: u32 = @intCast(c.maxKvWidth());
    enc.setPipeline(self.p.mla_kv_b_scatter);
    enc.setBuffer(self.proj_big_buf, 0, 0);
    enc.setBuffer(self.mla_kpe_buf, 0, 1);
    enc.setBuffer(self.kv_slots_buf, 0, 2);
    enc.setRef(k_ref, 3);
    enc.setRef(v_ref, 4);
    enc.setValue(MlaScatterParams{
        .rows = rows,
        .num_heads = @intCast(c.num_heads),
        .qk_nope_dim = @intCast(c.qk_nope_head_dim),
        .qk_rope_dim = @intCast(c.qk_rope_head_dim),
        .v_dim = @intCast(c.v_head_dim),
        .kv_row_stride = kv_row_stride,
    }, 5);
    enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    // 4. MLA FlashAttention (distinct qk_dim and v_dim) + o_proj
    enc.setPipeline(self.p.mla_flash_attn);
    enc.setBuffer(self.attn_q_buf, 0, 0);
    enc.setRef(k_ref, 1);
    enc.setRef(v_ref, 2);
    enc.setBuffer(self.seq_lens_buf, 0, 3);
    enc.setBuffer(self.tree_masks_buf, 0, 4);
    enc.setBuffer(self.act_buf, 0, 5);
    enc.setBuffer(self.sums_buf, 0, 6);
    enc.setValue(MlaFlashParams{
        .rows = rows,
        .num_heads = @intCast(c.num_heads),
        .qk_dim = @intCast(c.mlaQHeadDim()),
        .v_dim = @intCast(c.v_head_dim),
        .kv_row_stride = kv_row_stride,
        .sums_stride = self.sums_stride,
        .base_pos = self.pos,
        .is_tree = if (is_tree) 1 else 0,
        .scale = c.mla_attn_scale,
    }, 7);
    enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    if (use_res_fusion) {
        self.dispatchQkOpt(enc, self.act_buf.view(0), ml.o_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
    } else {
        self.dispatchQk(enc, self.act_buf.view(0), ml.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
    }
    enc.barrier();
}

/// A full-attention layer: QKV, norms, RoPE, KV write, attention and the output projection.
pub fn layerAttention(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const attn_qkv_stride = f.attn_qkv_stride;
    const use_qmv_fused_1 = f.use_qmv_fused_1;
    const use_res_fusion = f.use_res_fusion;
    const norm_sums_stride = f.norm_sums_stride;
    const cur_max_seq = f.cur_max_seq;
    const rows = f.rows;
    const commit_immediately = f.commit_immediately;
    const is_tree = f.is_tree;
    const k_ref = self.k_cache_buf.view(f.full_idx * self.kv_layer_stride);
    const v_ref = self.v_cache_buf.view(f.full_idx * self.kv_layer_stride);
    f.full_idx += 1;

    self.dispatchQk(enc, self.normed_buf.view(0), lw.full.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
    enc.barrier();

    const l_hd = c.layerHeadDim(li);
    const l_kv = c.layerKvHeads(li);
    const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
    const l_qkv_stride: u32 = @intCast(c.layerQkvStride(li));
    const l_k_eq_v = c.layer_k_eq_v[li];
    const l_rope_dims: u32 = if (c.is_gemma4) @intCast(l_hd) else @intCast(c.rope_dims);
    const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) self.inv_freq_local_buf else self.inv_freq_buf;
    const scale: f32 = if (c.is_gemma4)
        1.0
    else if (c.query_pre_attn_scalar > 0.0)
        1.0 / @sqrt(c.query_pre_attn_scalar)
    else
        1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));

    if (c.arch == .qwen2_dense and l_hd == 128 and c.rope_dims == 128 and c.attn_softcap == 0.0 and !c.has_v_norm and !l_k_eq_v and !c.has_dual_rope and !c.is_gemma and !c.rope_interleaved) {
        const bias_ref = lw.full.qkv_bias orelse self.w.final_norm;
        if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree) {
            // Super-fused Bias + optional Q/K norm + RoPE + KV-store + Flash GQA in ONE dispatch!
            enc.setPipeline(self.p.attn_std128_decode_1);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(bias_ref, 1);
            enc.setBuffer(l_inv_freq, 0, 2);
            enc.setRef(k_ref, 3);
            enc.setRef(v_ref, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setValue(Std128Decode1Params{
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(l_kv),
                .qkv_stride = l_qkv_stride,
                .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
                .use_rope = if (c.use_rope) 1 else 0,
                .pos = self.pos,
                .scale = scale,
                .has_qk_norm = if (c.has_qk_norm) 1 else 0,
                .sliding_window = l_sw,
                .eps = c.rms_eps,
            }, 6);
            enc.setRef(lw.full.q_norm, 7);
            enc.setRef(lw.full.k_norm, 8);
            enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            enc.setPipeline(self.p.attn_std128_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(bias_ref, 1);
            enc.setBuffer(l_inv_freq, 0, 2);
            enc.setBuffer(self.positions_buf, 0, 3);
            enc.setBuffer(self.kv_slots_buf, 0, 4);
            enc.setBuffer(self.attn_q_buf, 0, 5);
            enc.setRef(k_ref, 6);
            enc.setRef(v_ref, 7);
            enc.setValue(Std128PrepParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(l_kv),
                .qkv_stride = l_qkv_stride,
                .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
                .use_rope = if (c.use_rope) 1 else 0,
                .has_qk_norm = if (c.has_qk_norm) 1 else 0,
                .eps = c.rms_eps,
            }, 8);
            enc.setRef(lw.full.q_norm, 9);
            enc.setRef(lw.full.k_norm, 10);
            enc.dispatchGroups(.{ .width = c.num_heads + l_kv, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const fp = AttnFlashParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(l_kv),
                .qkv_stride = l_qkv_stride,
                .sums_stride = norm_sums_stride,
                .scale = scale,
                .splits = 1,
                .base_pos = self.pos,
                .is_tree = if (is_tree) 1 else 0,
                .sliding_window = l_sw,
                .softcap = c.attn_softcap,
            };
            if (!is_tree and rows >= 16 and self.p.has_tensor_ops and self.p.attn_nax_hd128_prefill != null) {
                enc.setPipeline(self.p.attn_nax_hd128_prefill.?);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.act_buf, 0, 4);
                enc.setBuffer(self.sums_buf, 0, 5);
                enc.setValue(fp, 6);
                enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = c.num_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.p.attn_std128_flash);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.tree_masks_buf, 0, 4);
                enc.setBuffer(self.act_buf, 0, 5);
                enc.setBuffer(self.sums_buf, 0, 6);
                enc.setValue(fp, 7);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.barrier();
        }
    } else if (c.arch == .qwen2_dense or !c.attn_output_gate) {
        // Universal general-HD path (HD 64..512; optional Q/K/V norm, k_eq_v, bias, dual RoPE, sliding window, softcap)
        const bias_ref = lw.full.qkv_bias orelse self.w.final_norm;
        enc.setPipeline(self.p.attn_gen_rope_store);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setRef(bias_ref, 1);
        enc.setRef(lw.full.q_norm, 2);
        enc.setRef(lw.full.k_norm, 3);
        enc.setBuffer(l_inv_freq, 0, 4);
        enc.setBuffer(self.positions_buf, 0, 5);
        enc.setBuffer(self.kv_slots_buf, 0, 6);
        enc.setBuffer(self.attn_q_buf, 0, 7);
        enc.setRef(k_ref, 8);
        enc.setRef(v_ref, 9);
        enc.setValue(GenPrepParams{
            .rows = rows,
            .num_heads = @intCast(c.num_heads),
            .num_kv_heads = @intCast(l_kv),
            .head_dim = @intCast(l_hd),
            .rope_dims = l_rope_dims,
            .qkv_stride = l_qkv_stride,
            .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
            .has_qk_norm = if (c.has_qk_norm) 1 else 0,
            .use_rope = if (c.use_rope) 1 else 0,
            .has_v_norm = if (c.has_v_norm) 1 else 0,
            .k_eq_v = if (l_k_eq_v) 1 else 0,
            .rope_interleaved = if (c.rope_interleaved) 1 else 0,
            .eps = c.rms_eps,
        }, 10);
        enc.dispatchGroups(.{ .width = c.num_heads + l_kv, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.p.attn_gen_flash);
        enc.setBuffer(self.attn_q_buf, 0, 0);
        enc.setRef(k_ref, 1);
        enc.setRef(v_ref, 2);
        enc.setBuffer(self.seq_lens_buf, 0, 3);
        enc.setBuffer(self.tree_masks_buf, 0, 4);
        enc.setBuffer(self.act_buf, 0, 5);
        enc.setBuffer(self.sums_buf, 0, 6);
        enc.setValue(GenFlashParams{
            .rows = rows,
            .num_heads = @intCast(c.num_heads),
            .num_kv_heads = @intCast(l_kv),
            .head_dim = @intCast(l_hd),
            .sums_stride = norm_sums_stride,
            .base_pos = self.pos,
            .is_tree = if (is_tree) 1 else 0,
            .sliding_window = l_sw,
            .scale = scale,
            .softcap = c.attn_softcap,
        }, 7);
        enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else {
        if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree and (!Model.use_split_k or cur_max_seq <= 256)) {
            // Super-fused Q/K norm + partial RoPE + KV-store + Flash GQA + sigmoid(gate) in ONE dispatch!
            enc.setPipeline(self.p.attn_qwen35_decode_1);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(lw.full.q_norm, 1);
            enc.setRef(lw.full.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setRef(k_ref, 4);
            enc.setRef(v_ref, 5);
            enc.setBuffer(self.act_buf, 0, 6);
            enc.setValue(Qwen35Decode1Params{
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .qkv_stride = attn_qkv_stride,
                .pos = self.pos,
                .eps = c.rms_eps,
                .scale = scale,
            }, 7);
            enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            enc.setPipeline(self.p.attn_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(lw.full.q_norm, 1);
            enc.setRef(lw.full.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.positions_buf, 0, 4);
            enc.setBuffer(self.kv_slots_buf, 0, 5);
            enc.setBuffer(self.attn_q_buf, 0, 6);
            enc.setRef(k_ref, 7);
            enc.setRef(v_ref, 8);
            enc.setValue(AttnPrepParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .qkv_stride = attn_qkv_stride,
                .eps = c.rms_eps,
            }, 9);
            enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            if (rows == 1 and Model.use_split_k and cur_max_seq > 256 and !is_tree) {
                const splits: u32 = @min(Model.max_splits, @max(4, (cur_max_seq + 63) / 64));
                const fp = AttnFlashParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .qkv_stride = attn_qkv_stride,
                    .sums_stride = self.sums_stride,
                    .scale = scale,
                    .splits = splits,
                    .base_pos = self.pos,
                    .is_tree = 0,
                };
                enc.setPipeline(self.p.attn_flash_split);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.partial_acc_buf, 0, 4);
                enc.setBuffer(self.partial_ml_buf, 0, 5);
                enc.setValue(fp, 6);
                enc.dispatchGroups(.{ .width = splits, .height = c.num_heads, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.attn_merge_gate_sums);
                enc.setBuffer(self.partial_acc_buf, 0, 0);
                enc.setBuffer(self.partial_ml_buf, 0, 1);
                enc.setBuffer(self.proj_big_buf, 0, 2);
                enc.setBuffer(self.act_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(fp, 5);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            } else if (!is_tree and rows >= 16 and l_hd == 256 and c.attn_softcap == 0.0 and self.p.has_tensor_ops and self.p.attn_nax_hd256_prefill != null) {
                enc.setPipeline(self.p.attn_nax_hd256_prefill.?);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setRef(k_ref, 2);
                enc.setRef(v_ref, 3);
                enc.setBuffer(self.seq_lens_buf, 0, 4);
                enc.setBuffer(self.act_buf, 0, 5);
                enc.setBuffer(self.sums_buf, 0, 6);
                enc.setValue(AttnFlashParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .qkv_stride = attn_qkv_stride,
                    .sums_stride = self.sums_stride,
                    .scale = scale,
                    .splits = 1,
                    .base_pos = self.pos,
                    .is_tree = 0,
                    .sliding_window = l_sw,
                    .softcap = c.attn_softcap,
                }, 7);
                enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = c.num_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                enc.setPipeline(self.p.attn_flash_fused);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setRef(k_ref, 2);
                enc.setRef(v_ref, 3);
                enc.setBuffer(self.seq_lens_buf, 0, 4);
                enc.setBuffer(self.tree_masks_buf, 0, 5);
                enc.setBuffer(self.act_buf, 0, 6);
                enc.setBuffer(self.sums_buf, 0, 7);
                enc.setValue(AttnFlashParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .qkv_stride = attn_qkv_stride,
                    .sums_stride = self.sums_stride,
                    .scale = scale,
                    .splits = 1,
                    .base_pos = self.pos,
                    .is_tree = if (is_tree) 1 else 0,
                }, 8);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }
    }

    if (use_res_fusion) {
        self.dispatchQkOpt(enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
    } else {
        self.dispatchQk(enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
    }
    enc.barrier();
}
