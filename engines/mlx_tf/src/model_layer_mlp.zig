//! Per-layer forward helpers: the post-attention norm, MoE and dense MLPs, and the post-MLP norm with taps.
const std = @import("std");
const model = @import("model.zig");
const moe_fast = @import("model_layer_moe.zig");
const model_params = @import("model_params.zig");
const mtl = @import("metal4.zig");
const w_mod = @import("weights.zig");
const CopyParams = model_params.CopyParams;
const Fwd = model.Fwd;
const GateParams = model_params.GateParams;
const MlpActParams = model_params.MlpActParams;
const Model = model.Model;
const MoeExpertParams = model_params.MoeExpertParams;
const MoeBucketParams = model_params.MoeBucketParams;
const MoeGatherSumsParams = model_params.MoeGatherSumsParams;
const MoeQkParams = model_params.MoeQkParams;
const MoeSwigluCombineParams = model_params.MoeSwigluCombineParams;
const MoeSwigluParams = model_params.MoeSwigluParams;
const NormParams = model.NormParams;
const PostNormResParams = model_params.PostNormResParams;
const QkParams = model_params.QkParams;
const TopkParams = model_params.TopkParams;
const tap_layers = model.tap_layers;

/// The post-attention residual and norm (with group sums on multi-row).
pub fn postAttention(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    _ = li;
    postAttentionOn(self, f, enc, lw);
}

fn postAttentionOn(self: anytype, f: anytype, enc: anytype, lw: anytype) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const norm_sums_stride = f.norm_sums_stride;
    const rows = f.rows;
    // Post-attention residual + norm (+ sums on multi-row)
    if (c.has_post_norms) {
        enc.setPipeline(self.p.norm_res_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setBuffer(self.delta_buf, 0, 1);
        enc.setRef(lw.post_attn_norm, 2);
        enc.setRef(lw.layer_scalar, 3);
        enc.setRef(lw.pre_ff_norm, 4);
        enc.setBuffer(self.normed_buf, 0, 5);
        enc.setBuffer(self.sums_buf, 0, 6);
        enc.setValue(PostNormResParams{
            .rows = rows,
            .hidden = @intCast(c.hidden_size),
            .sums_stride = norm_sums_stride,
            .has_scalar = 0,
            .eps = c.rms_eps,
        }, 7);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else if (use_res_fusion and !(lw.kind == .short_conv and lw.short_conv.out_bias != null)) {
        self.dispatchRmsNorm1(enc, self.h_buf.view(0), lw.post_attn_norm, self.normed_buf.view(0));
    } else {
        enc.setPipeline(self.p.add_rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setBuffer(self.delta_buf, 0, 1);
        enc.setRef(lw.post_attn_norm, 2);
        enc.setBuffer(self.normed_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(NormParams{
            .rows = rows,
            .hidden = @intCast(c.hidden_size),
            .sums_stride = norm_sums_stride,
            .eps = c.rms_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();
}

/// A sparse SwiGLU MoE block, with the optional gated shared expert.
pub fn mlpMoe(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const rows = f.rows;
    _ = li;
    const mw = lw.swiglu_moe;
    if (moe_fast.tryFastDecode1(self, f, enc, mw)) return;
    // 1. Router logits overlapped with independent shared-expert gate+up & scalar gate
    enc.setPipeline(self.p.moe_gate_logits.?);
    enc.setBuffer(self.normed_buf, 0, 0);
    enc.setRef(mw.gate_weight, 1);
    enc.setBuffer(self.moe_logits_buf, 0, 2);
    enc.setValue(GateParams{
        .rows = rows,
        .hidden = @intCast(c.hidden_size),
        .n_experts = @intCast(c.n_routed_experts),
    }, 3);
    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    if (mw.has_shared) {
        self.dispatchQk(enc, self.normed_buf.view(0), mw.shared_gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
        if (mw.shared_gate_vec) |sgv| {
            enc.setPipeline(self.p.moe_shared_gate_scalar.?);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(sgv, 1);
            enc.setBuffer(self.moe_shared_gate_buf, 0, 2);
            enc.setValue(GateParams{
                .rows = rows,
                .hidden = @intCast(c.hidden_size),
                .n_experts = 1,
            }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
    }
    enc.barrier();

    // 2. Top-K selection overlapped with shared-expert SwiGLU activation + sums
    enc.setPipeline(self.p.moe_topk_select.?);
    enc.setBuffer(self.moe_logits_buf, 0, 0);
    enc.setRef(mw.gate_bias orelse self.w.final_norm, 1);
    enc.setBuffer(self.moe_inds_buf, 0, 2);
    enc.setBuffer(self.moe_weights_buf, 0, 3);
    enc.setValue(TopkParams{
        .rows = rows,
        .n_experts = @intCast(c.n_routed_experts),
        .top_k = @intCast(c.num_experts_per_tok),
        .norm_topk_prob = if (c.norm_topk_prob) 1 else 0,
        .routed_scaling_factor = c.routed_scaling_factor,
        .use_softmax = if (c.moe_use_sigmoid) 0 else 1,
        .has_e_bias = if (mw.gate_bias != null) 1 else 0,
        .n_group = @intCast(c.n_group),
        .topk_group = @intCast(c.topk_group),
    }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    if (mw.has_shared) {
        const sh_inter: u32 = mw.shared_gate_up.rowsOut() / 2;
        enc.setPipeline(self.p.gu_activate_sums);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setBuffer(self.act_buf, 0, 1);
        enc.setBuffer(self.sums_buf, 0, 2);
        enc.setValue(MlpActParams{
            .rows = rows,
            .inter = sh_inter,
            .sums_stride = self.sums_stride,
        }, 3);
        enc.dispatchGroups(.{ .width = sh_inter / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // 3. Top-K routed SwiGLU experts (gate+up overlapped with shared_down -> routed down)
    const gu_p = MoeSwigluParams{
        .rows = rows,
        .top_k = @intCast(c.num_experts_per_tok),
        .K = @intCast(c.hidden_size),
        .N = @intCast(c.moe_intermediate_size),
        .bits = mw.bits,
        .gs = mw.gs,
        .sb_dtype = @backingInt(mw.sb_dtype),
        .x_per_expert = 0,
        .code_stride = mw.gu_code_stride,
        .sb_stride = mw.gu_sb_stride,
    };
    const dn_p = MoeSwigluParams{
        .rows = rows,
        .top_k = @intCast(c.num_experts_per_tok),
        .K = @intCast(c.moe_intermediate_size),
        .N = @intCast(c.hidden_size),
        .bits = mw.bits,
        .gs = mw.gs,
        .sb_dtype = @backingInt(mw.sb_dtype),
        .x_per_expert = 1,
        .code_stride = mw.dn_code_stride,
        .sb_stride = mw.dn_sb_stride,
    };
    const max_bucket_experts = @import("model_prefill_layout.zig").moe_bucket_max_experts;
    const batched_pipes = self.p.moe_swiglu_qk64_batched != null and self.p.moe_expert_qk64_batched != null;
    const batched = mw.storage == .qk4 and Model.use_batched_moe and rows >= 4 and
        c.n_routed_experts <= max_bucket_experts and batched_pipes;
    const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
    const moe_sums_stride: u32 = ((total_slots + 15) / 16) * 16;
    const nax_moe = !batched and moe_fast.tryNaxBatched(self, f, enc, mw);
    if (nax_moe) {} else switch (mw.storage) {
        .qk4 => {
            if (batched) {
                enc.setPipeline(self.p.moe_bucket_tokens.?);
                enc.setBuffer(self.moe_inds_buf, 0, 0);
                enc.setBuffer(self.moe_offsets_buf, 0, 1);
                enc.setBuffer(self.moe_counts_buf, 0, 2);
                enc.setBuffer(self.moe_buckets_buf, 0, 3);
                enc.setValue(MoeBucketParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .n_experts = @intCast(c.n_routed_experts),
                }, 4);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.moe_gather_x_sums.?);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setBuffer(self.moe_buckets_buf, 0, 1);
                enc.setBuffer(self.moe_x_buf, 0, 2);
                enc.setBuffer(self.moe_sums_buf, 0, 3);
                enc.setValue(MoeGatherSumsParams{
                    .total_slots = total_slots,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .K = @intCast(c.hidden_size),
                    .sums_stride = moe_sums_stride,
                    .identity = 0,
                }, 4);
                enc.dispatchGroups(.{ .width = c.hidden_size / 64, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.moe_swiglu_qk64_batched.?);
                enc.setBuffer(self.moe_x_buf, 0, 0);
                enc.setRef(mw.gate_codes, 1);
                enc.setRef(mw.up_codes, 2);
                enc.setBuffer(self.moe_sums_buf, 0, 3);
                enc.setBuffer(self.moe_offsets_buf, 0, 4);
                enc.setBuffer(self.moe_counts_buf, 0, 5);
                enc.setBuffer(self.moe_act_buf, 0, 6);
                enc.setValue(MoeQkParams{
                    .total_slots = total_slots,
                    .n_experts = @intCast(c.n_routed_experts),
                    .K = @intCast(c.hidden_size),
                    .N = @intCast(c.moe_intermediate_size),
                    .G = @intCast(c.hidden_size / 64),
                    .sums_stride = @intCast(moe_sums_stride),
                    .apply_relu2 = 0,
                    .scatter_out = 0,
                    .expert_stride = mw.gu_code_stride,
                }, 7);
                enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.p.moe_swiglu_gu_qk4.?);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(mw.gate_codes, 1);
                enc.setRef(mw.up_codes, 2);
                enc.setBuffer(self.moe_inds_buf, 0, 3);
                enc.setBuffer(self.moe_act_buf, 0, 4);
                enc.setValue(gu_p, 5);
                enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
            }
        },
        .affine => {
            enc.setPipeline(self.p.moe_swiglu_gu_affine.?);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(mw.gate_codes, 1);
            enc.setRef(mw.gate_scales, 2);
            enc.setRef(mw.gate_biases, 3);
            enc.setRef(mw.up_codes, 4);
            enc.setRef(mw.up_scales, 5);
            enc.setRef(mw.up_biases, 6);
            enc.setBuffer(self.moe_inds_buf, 0, 7);
            enc.setBuffer(self.moe_act_buf, 0, 8);
            enc.setValue(gu_p, 9);
            enc.dispatchGroups(.{ .width = (c.moe_intermediate_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        },
        .bf16 => {
            enc.setPipeline(self.p.moe_swiglu_gu_bf16.?);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(mw.gate_codes, 1);
            enc.setRef(mw.up_codes, 2);
            enc.setBuffer(self.moe_inds_buf, 0, 3);
            enc.setBuffer(self.moe_act_buf, 0, 4);
            enc.setValue(gu_p, 5);
            enc.dispatchGroups(.{ .width = (c.moe_intermediate_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        },
    }
    if (mw.has_shared) {
        self.dispatchQk(enc, self.act_buf.view(0), mw.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), rows, 1);
    }
    enc.barrier();

    if (nax_moe) {} else switch (mw.storage) {
        .qk4 => {
            if (batched) {
                enc.setPipeline(self.p.moe_gather_x_sums.?);
                enc.setBuffer(self.moe_act_buf, 0, 0);
                enc.setBuffer(self.moe_buckets_buf, 0, 1);
                enc.setBuffer(self.moe_act_buf, 0, 2);
                enc.setBuffer(self.moe_sums_buf, 0, 3);
                enc.setValue(MoeGatherSumsParams{
                    .total_slots = total_slots,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .K = @intCast(c.moe_intermediate_size),
                    .sums_stride = moe_sums_stride,
                    .identity = 1,
                }, 4);
                enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 64, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.moe_expert_qk64_batched.?);
                enc.setBuffer(self.moe_act_buf, 0, 0);
                enc.setRef(mw.down_codes, 1);
                enc.setBuffer(self.moe_sums_buf, 0, 2);
                enc.setBuffer(self.moe_offsets_buf, 0, 3);
                enc.setBuffer(self.moe_counts_buf, 0, 4);
                enc.setBuffer(self.moe_buckets_buf, 0, 5);
                enc.setBuffer(self.moe_out_buf, 0, 6);
                enc.setValue(MoeQkParams{
                    .total_slots = total_slots,
                    .n_experts = @intCast(c.n_routed_experts),
                    .K = @intCast(c.moe_intermediate_size),
                    .N = @intCast(c.hidden_size),
                    .G = @intCast(c.moe_intermediate_size / 64),
                    .sums_stride = @intCast(moe_sums_stride),
                    .apply_relu2 = 0,
                    .scatter_out = 1,
                    .expert_stride = mw.dn_code_stride,
                }, 7);
                enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.p.moe_expert_qmv.?);
                enc.setBuffer(self.moe_act_buf, 0, 0);
                enc.setRef(mw.down_codes, 1);
                enc.setBuffer(self.moe_inds_buf, 0, 2);
                enc.setBuffer(self.moe_out_buf, 0, 3);
                enc.setValue(MoeExpertParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .K = @intCast(c.moe_intermediate_size),
                    .N = @intCast(c.hidden_size),
                    .G = @intCast(c.moe_intermediate_size / 64),
                    .apply_relu2 = 0,
                    .x_per_expert = 1,
                    .expert_stride = mw.dn_code_stride,
                }, 4);
                enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
            }
        },
        .affine => {
            enc.setPipeline(self.p.moe_swiglu_dn_affine.?);
            enc.setBuffer(self.moe_act_buf, 0, 0);
            enc.setRef(mw.down_codes, 1);
            enc.setRef(mw.down_scales, 2);
            enc.setRef(mw.down_biases, 3);
            enc.setBuffer(self.moe_inds_buf, 0, 4);
            enc.setBuffer(self.moe_out_buf, 0, 5);
            enc.setValue(dn_p, 6);
            enc.dispatchGroups(.{ .width = (c.hidden_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        },
        .bf16 => {
            enc.setPipeline(self.p.moe_swiglu_dn_bf16.?);
            enc.setBuffer(self.moe_act_buf, 0, 0);
            enc.setRef(mw.down_codes, 1);
            enc.setBuffer(self.moe_inds_buf, 0, 2);
            enc.setBuffer(self.moe_out_buf, 0, 3);
            enc.setValue(dn_p, 4);
            enc.dispatchGroups(.{ .width = (c.hidden_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        },
    }
    enc.barrier();

    // 4. Weighted expert combine (+ shared expert + optional residual add)
    enc.setPipeline(self.p.moe_combine_swiglu.?);
    enc.setBuffer(self.moe_out_buf, 0, 0);
    enc.setBuffer(self.moe_weights_buf, 0, 1);
    enc.setBuffer(self.moe_shared_out_buf, 0, 2);
    enc.setBuffer(self.moe_shared_gate_buf, 0, 3);
    enc.setBuffer(if (use_res_fusion) self.h_buf else self.delta_buf, 0, 4);
    enc.setValue(MoeSwigluCombineParams{
        .rows = rows,
        .hidden = @intCast(c.hidden_size),
        .top_k = @intCast(c.num_experts_per_tok),
        .has_shared = if (mw.has_shared) 1 else 0,
        .shared_gated = if (mw.shared_gate_vec != null) 1 else 0,
        .add_res = if (use_res_fusion) 1 else 0,
    }, 5);
    enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
}

/// A dense SwiGLU MLP block.
pub fn mlpDense(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const rows = f.rows;
    _ = li;
    // MLP gate+up -> SwiGLU (or GeGLU for Gemma) -> down
    if (use_res_fusion and !c.use_geglu and lw.gate_up.isQk4()) {
        const gu_qk = lw.gate_up.qk4;
        const small_inter = (c.intermediate_size <= 4096);
        enc.setPipeline(if (small_inter) self.p.qmv_1_silu_mul_sk4 else self.p.qmv_1_silu_mul);
        enc.setBuffer(self.normed_buf, 0, 0);
        enc.setRef(gu_qk.ref, 1);
        enc.setBuffer(self.act_buf, 0, 2);
        enc.setValue(QkParams{
            .M = 1,
            .K = @intCast(gu_qk.k),
            .N = @intCast(c.intermediate_size),
            .G = @intCast(gu_qk.groups()),
            .first_row = 0,
            .sums_stride = 0,
            .tile_first = 0,
        }, 3);
        if (small_inter) {
            enc.dispatchGroups(.{ .width = c.intermediate_size / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = c.intermediate_size / 32, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
        }
        enc.barrier();
    } else {
        self.dispatchQk(enc, self.normed_buf.view(0), lw.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, self.gu_parts);
        enc.barrier();

        enc.setPipeline(if (c.use_geglu) self.p.geglu_activate_sums else self.p.gu_activate_sums);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setBuffer(self.act_buf, 0, 1);
        enc.setBuffer(self.sums_buf, 0, 2);
        enc.setValue(MlpActParams{
            .rows = rows,
            .inter = @intCast(c.intermediate_size),
            .sums_stride = self.sums_stride,
        }, 3);
        enc.dispatchGroups(.{ .width = c.intermediate_size / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    if (use_res_fusion) {
        self.dispatchQkOpt(enc, self.act_buf.view(0), lw.down_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
    } else {
        self.dispatchQk(enc, self.act_buf.view(0), lw.down_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
    }
    enc.barrier();
}

/// The post-MLP residual and the next layer norm (or the final norm), with taps.
pub fn postMlp(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const norm_sums_stride = f.norm_sums_stride;
    const rows = f.rows;
    const want_logits = f.want_logits;
    const all_row_logits = f.all_row_logits;
    // Post-MLP residual + next layer norm (or final_norm)
    if (li + 1 < c.num_layers) {
        if (c.has_post_norms) {
            enc.setPipeline(self.p.norm_res_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(lw.post_ff_norm, 2);
            enc.setRef(lw.layer_scalar, 3);
            enc.setRef(self.w.layers[li + 1].input_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(PostNormResParams{
                .rows = rows,
                .hidden = @intCast(c.hidden_size),
                .sums_stride = norm_sums_stride,
                .has_scalar = if (lw.has_layer_scalar) 1 else 0,
                .eps = c.rms_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else if (use_res_fusion) {
            self.dispatchRmsNorm1(enc, self.h_buf.view(0), self.w.layers[li + 1].input_norm, self.normed_buf.view(0));
        } else {
            enc.setPipeline(self.p.add_rms_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(self.w.layers[li + 1].input_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(NormParams{
                .rows = rows,
                .hidden = @intCast(c.hidden_size),
                .sums_stride = norm_sums_stride,
                .eps = c.rms_eps,
            }, 5);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        // Capture hidden-state tap after specified layers for DFlash2 drafter
        if (self.taps_buf) |tb| {
            if (f.tap_cursor < tap_layers.len and tap_layers[f.tap_cursor] == li) {
                const u4_count: u32 = @intCast((@as(usize, rows) * c.hidden_size * 2) / 16);
                enc.setPipeline(self.p.copy_u4);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(tb, f.tap_cursor * self.taps_layer_stride, 1);
                enc.setValue(CopyParams{ .count = u4_count }, 2);
                enc.dispatchThreads(.{ .width = u4_count, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                f.tap_cursor += 1;
            }
        }
    } else if (want_logits) {
        const norm_rows: u32 = if (all_row_logits) rows else 1;
        const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
        if (c.has_post_norms) {
            enc.setPipeline(self.p.norm_res_norm_sums);
            enc.setBuffer(self.h_buf, h_off, 0);
            enc.setBuffer(self.delta_buf, h_off, 1);
            enc.setRef(lw.post_ff_norm, 2);
            enc.setRef(lw.layer_scalar, 3);
            enc.setRef(self.w.final_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(PostNormResParams{
                .rows = norm_rows,
                .hidden = @intCast(c.hidden_size),
                .sums_stride = if (norm_rows == 1 and Model.use_qmv_1) 0 else self.sums_stride,
                .has_scalar = if (lw.has_layer_scalar) 1 else 0,
                .eps = c.rms_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else if (use_res_fusion) {
            self.dispatchRmsNorm1(enc, self.h_buf.view(h_off), self.w.final_norm, self.normed_buf.view(0));
        } else {
            enc.setPipeline(self.p.add_rms_norm_sums);
            enc.setBuffer(self.h_buf, h_off, 0);
            enc.setBuffer(self.delta_buf, h_off, 1);
            enc.setRef(self.w.final_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(NormParams{
                .rows = norm_rows,
                .hidden = @intCast(c.hidden_size),
                .sums_stride = if (norm_rows == 1 and Model.use_qmv_1) 0 else self.sums_stride,
                .eps = c.rms_eps,
            }, 5);
            enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();
    }
}

test "postAttention adds short_conv delta_buf when out_bias is present under residual fusion" {
    const Pipe = enum { none, norm_res_norm_sums, rms_norm1, add_rms_norm_sums };
    const FakeBuf = struct {
        id: u32,
        fn view(self: @This(), off: usize) mtl.BufferRef {
            return .{ .buf_id = @ptrFromInt(self.id), .offset = off, .gpu_addr = 0, .ptr = @ptrFromInt(self.id) };
        }
    };
    const FakeEnc = struct {
        pipe: Pipe = .none,
        barriers: usize = 0,
        dispatches: usize = 0,
        fn setPipeline(self: *@This(), p: Pipe) void {
            self.pipe = p;
        }
        fn setBuffer(_: *@This(), _: FakeBuf, _: usize, _: u32) void {}
        fn setRef(_: *@This(), _: mtl.BufferRef, _: u32) void {}
        fn setValue(_: *@This(), _: anytype, _: u32) void {}
        fn dispatchGroups(self: *@This(), _: anytype, _: anytype) void {
            self.dispatches += 1;
        }
        fn barrier(self: *@This()) void {
            self.barriers += 1;
        }
    };
    const FakeModel = struct {
        p: struct { norm_res_norm_sums: Pipe = .norm_res_norm_sums, add_rms_norm_sums: Pipe = .add_rms_norm_sums } = .{},
        h_buf: FakeBuf = .{ .id = 1 },
        delta_buf: FakeBuf = .{ .id = 2 },
        normed_buf: FakeBuf = .{ .id = 3 },
        sums_buf: FakeBuf = .{ .id = 4 },
        fn dispatchRmsNorm1(_: *@This(), enc: *FakeEnc, _: mtl.BufferRef, _: mtl.BufferRef, _: mtl.BufferRef) void {
            enc.pipe = .rms_norm1;
            enc.dispatches += 1;
        }
    };
    const FakeFwd = struct {
        c: struct { has_post_norms: bool = false, hidden_size: usize = 64, rms_eps: f32 = 1e-5 } = .{},
        use_res_fusion: bool = true,
        norm_sums_stride: u32 = 0,
        rows: u32 = 1,
    };
    const FakeLayer = struct {
        kind: enum { full, short_conv },
        post_attn_norm: mtl.BufferRef,
        layer_scalar: mtl.BufferRef,
        pre_ff_norm: mtl.BufferRef,
        short_conv: struct { out_bias: ?mtl.BufferRef = null } = .{},
    };
    const ref = mtl.BufferRef{ .buf_id = @ptrFromInt(8), .offset = 0, .gpu_addr = 0, .ptr = @ptrFromInt(8) };
    var m = FakeModel{};
    var f = FakeFwd{};

    const sc_with_bias = FakeLayer{ .kind = .short_conv, .post_attn_norm = ref, .layer_scalar = ref, .pre_ff_norm = ref, .short_conv = .{ .out_bias = ref } };
    var enc = FakeEnc{};
    postAttentionOn(&m, &f, &enc, sc_with_bias);
    try std.testing.expectEqual(Pipe.add_rms_norm_sums, enc.pipe);
    try std.testing.expectEqual(@as(usize, 1), enc.barriers);

    const sc_no_bias = FakeLayer{ .kind = .short_conv, .post_attn_norm = ref, .layer_scalar = ref, .pre_ff_norm = ref, .short_conv = .{ .out_bias = null } };
    enc = .{};
    postAttentionOn(&m, &f, &enc, sc_no_bias);
    try std.testing.expectEqual(Pipe.rms_norm1, enc.pipe);

    const full_lw = FakeLayer{ .kind = .full, .post_attn_norm = ref, .layer_scalar = ref, .pre_ff_norm = ref };
    enc = .{};
    postAttentionOn(&m, &f, &enc, full_lw);
    try std.testing.expectEqual(Pipe.rms_norm1, enc.pipe);

    f.c.has_post_norms = true;
    enc = .{};
    postAttentionOn(&m, &f, &enc, sc_with_bias);
    try std.testing.expectEqual(Pipe.norm_res_norm_sums, enc.pipe);
}
