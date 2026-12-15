//! Fast single-token fused SwiGLU MoE and multi-row hardware NAX bucketed SwiGLU MoE dispatch.
const model = @import("model.zig");
const model_params = @import("model_params.zig");
const mtl = @import("metal4.zig");
const w_mod = @import("weights.zig");
const Fwd = model.Fwd;
const GateParams = model_params.GateParams;
const MlpActParams = model_params.MlpActParams;
const Model = model.Model;
const MoeBucketParams = model_params.MoeBucketParams;
const MoeDownCombineParams = model_params.MoeDownCombineParams;
const TopkParams = model_params.TopkParams;
const MoeGatherSumsParams = model_params.MoeGatherSumsParams;
const MoeQkParams = model_params.MoeQkParams;
const MoeSwigluParams = model_params.MoeSwigluParams;
const MoeSwigluQkParams = model_params.MoeSwigluQkParams;
const QkParams = model_params.QkParams;

/// Fused single-token qk4 SwiGLU MoE: router + top-K, dual-SG gate+up, fused down_proj + combine + residual.
pub fn tryFastDecode1(self: *Model, f: *Fwd, enc: *mtl.Encoder, mw: w_mod.SwigluMoeWeights) bool {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    if (f.rows != 1 or mw.storage != .qk4 or c.hidden_size % 64 != 0 or c.moe_intermediate_size % 64 != 0 or
        self.p.moe_swiglu_gu_qk4_dual == null or self.p.moe_down_combine_qk4 == null)
    {
        return false;
    }

    const fast_shared_qk4 = mw.has_shared and use_res_fusion and !c.use_geglu and mw.shared_gate_up.isQk4();
    enc.setPipeline(self.p.moe_gate_logits.?);
    enc.setBuffer(self.normed_buf, 0, 0);
    enc.setRef(mw.gate_weight, 1);
    enc.setBuffer(self.moe_logits_buf, 0, 2);
    enc.setValue(GateParams{
        .rows = 1,
        .hidden = @intCast(c.hidden_size),
        .n_experts = @intCast(c.n_routed_experts),
    }, 3);
    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    if (fast_shared_qk4) {
        const gu_qk = mw.shared_gate_up.qk4;
        const sh_inter: u32 = gu_qk.n / 2;
        const small_sh = (sh_inter <= 4096);
        enc.setPipeline(if (small_sh) self.p.qmv_1_silu_mul_sk4 else self.p.qmv_1_silu_mul);
        enc.setBuffer(self.normed_buf, 0, 0);
        enc.setRef(gu_qk.ref, 1);
        enc.setBuffer(self.act_buf, 0, 2);
        enc.setValue(QkParams{
            .M = 1,
            .K = @intCast(gu_qk.k),
            .N = @intCast(sh_inter),
            .G = @intCast(gu_qk.groups()),
            .first_row = 0,
            .sums_stride = 0,
            .tile_first = 0,
        }, 3);
        if (small_sh) {
            enc.dispatchGroups(.{ .width = sh_inter / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = sh_inter / 32, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
        }
        if (mw.shared_gate_vec) |sgv| {
            enc.setPipeline(self.p.moe_shared_gate_scalar.?);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(sgv, 1);
            enc.setBuffer(self.moe_shared_gate_buf, 0, 2);
            enc.setValue(GateParams{ .rows = 1, .hidden = @intCast(c.hidden_size), .n_experts = 1 }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
    }
    enc.barrier();

    const use_sg_topk = (c.n_routed_experts <= 128 and c.n_group <= 1 and self.p.moe_topk_select_sg != null);
    enc.setPipeline(if (use_sg_topk) self.p.moe_topk_select_sg.? else self.p.moe_topk_select.?);
    enc.setBuffer(self.moe_logits_buf, 0, 0);
    enc.setRef(mw.gate_bias orelse self.w.final_norm, 1);
    enc.setBuffer(self.moe_inds_buf, 0, 2);
    enc.setBuffer(self.moe_weights_buf, 0, 3);
    enc.setValue(TopkParams{
        .rows = 1,
        .n_experts = @intCast(c.n_routed_experts),
        .top_k = @intCast(c.num_experts_per_tok),
        .norm_topk_prob = if (c.norm_topk_prob) 1 else 0,
        .routed_scaling_factor = c.routed_scaling_factor,
        .use_softmax = if (c.moe_use_sigmoid) 0 else 1,
        .has_e_bias = if (mw.gate_bias != null) 1 else 0,
        .n_group = @intCast(c.n_group),
        .topk_group = @intCast(c.topk_group),
    }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = if (use_sg_topk) 32 else 128, .height = 1, .depth = 1 });
    if (fast_shared_qk4) {
        self.dispatchQk(enc, self.act_buf.view(0), mw.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), 1, 1);
    }
    enc.barrier();

    enc.setPipeline(self.p.moe_swiglu_gu_qk4_dual.?);
    enc.setBuffer(self.normed_buf, 0, 0);
    enc.setRef(mw.gate_codes, 1);
    enc.setRef(mw.up_codes, 2);
    enc.setBuffer(self.moe_inds_buf, 0, 3);
    enc.setBuffer(self.moe_act_buf, 0, 4);
    enc.setValue(MoeSwigluParams{
        .rows = 1,
        .top_k = @intCast(c.num_experts_per_tok),
        .K = @intCast(c.hidden_size),
        .N = @intCast(c.moe_intermediate_size),
        .bits = mw.bits,
        .gs = mw.gs,
        .sb_dtype = @backingInt(mw.sb_dtype),
        .x_per_expert = 0,
        .code_stride = mw.gu_code_stride,
        .sb_stride = mw.gu_sb_stride,
    }, 5);
    enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });

    if (!fast_shared_qk4 and mw.has_shared) {
        const sh_inter: u32 = mw.shared_gate_up.rowsOut() / 2;
        self.dispatchQk(enc, self.normed_buf.view(0), mw.shared_gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), 1, 1);
        enc.barrier();
        enc.setPipeline(self.p.gu_activate_sums);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setBuffer(self.act_buf, 0, 1);
        enc.setBuffer(self.sums_buf, 0, 2);
        enc.setValue(MlpActParams{ .rows = 1, .inter = sh_inter, .sums_stride = self.sums_stride }, 3);
        enc.dispatchGroups(.{ .width = sh_inter / 64, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
        self.dispatchQk(enc, self.act_buf.view(0), mw.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), 1, 1);
        if (mw.shared_gate_vec) |sgv| {
            enc.setPipeline(self.p.moe_shared_gate_scalar.?);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(sgv, 1);
            enc.setBuffer(self.moe_shared_gate_buf, 0, 2);
            enc.setValue(GateParams{ .rows = 1, .hidden = @intCast(c.hidden_size), .n_experts = 1 }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
    }
    enc.barrier();

    enc.setPipeline(self.p.moe_down_combine_qk4.?);
    enc.setBuffer(self.moe_act_buf, 0, 0);
    enc.setRef(mw.down_codes, 1);
    enc.setBuffer(self.moe_inds_buf, 0, 2);
    enc.setBuffer(self.moe_weights_buf, 0, 3);
    enc.setBuffer(self.moe_shared_out_buf, 0, 4);
    enc.setBuffer(self.moe_shared_gate_buf, 0, 5);
    enc.setBuffer(if (use_res_fusion) self.h_buf else self.delta_buf, 0, 6);
    enc.setValue(MoeDownCombineParams{
        .top_k = @intCast(c.num_experts_per_tok),
        .K = @intCast(c.moe_intermediate_size),
        .N = @intCast(c.hidden_size),
        .G = @intCast(c.moe_intermediate_size / 64),
        .has_shared = if (mw.has_shared) 1 else 0,
        .shared_gated = if (mw.shared_gate_vec != null) 1 else 0,
        .add_res = if (use_res_fusion) 1 else 0,
        .expert_stride = mw.dn_code_stride,
    }, 7);
    enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    return true;
}

/// Multi-row bucketed M5/M6 hardware NAX SwiGLU MoE (prefill + speculative tree verify).
pub fn tryNaxBatched(self: *Model, f: *Fwd, enc: *mtl.Encoder, mw: w_mod.SwigluMoeWeights) bool {
    const c = f.c;
    const rows = f.rows;
    if (rows <= 1 or mw.storage != .qk4 or !self.p.has_tensor_ops or
        c.n_routed_experts > 512 or c.hidden_size % 64 != 0 or c.moe_intermediate_size % 64 != 0 or
        self.p.moe_bucket_tokens == null or self.p.moe_gather_x_sums == null or
        self.p.moe_swiglu_gu_qk16_batched == null or self.p.moe_expert_qk16_batched == null)
    {
        return false;
    }

    const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
    const moe_sums_stride: u32 = ((total_slots + 15) / 16) * 16;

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

    enc.setPipeline(self.p.moe_swiglu_gu_qk16_batched.?);
    enc.setBuffer(self.moe_x_buf, 0, 0);
    enc.setRef(mw.gate_codes, 1);
    enc.setRef(mw.up_codes, 2);
    enc.setBuffer(self.moe_sums_buf, 0, 3);
    enc.setBuffer(self.moe_offsets_buf, 0, 4);
    enc.setBuffer(self.moe_counts_buf, 0, 5);
    enc.setBuffer(self.moe_act_buf, 0, 6);
    enc.setValue(MoeSwigluQkParams{
        .total_slots = total_slots,
        .n_experts = @intCast(c.n_routed_experts),
        .K = @intCast(c.hidden_size),
        .N = @intCast(c.moe_intermediate_size),
        .G = @intCast(c.hidden_size / 64),
        .sums_stride = @intCast(moe_sums_stride),
        .expert_stride = mw.gu_code_stride,
    }, 7);
    enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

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

    enc.setPipeline(self.p.moe_expert_qk16_batched.?);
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
    enc.barrier();
    return true;
}
