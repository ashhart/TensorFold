//! model: executeNemotronH in their own module.
const owner_mod = @import("model.zig");
const ArgmaxParams = owner_mod.ArgmaxParams;
const AttnFlashParams = owner_mod.AttnFlashParams;
const Buffer = owner_mod.Buffer;
const GateParams = owner_mod.GateParams;
const MambaConvParams = owner_mod.MambaConvParams;
const MambaNormParams = owner_mod.MambaNormParams;
const MambaSsmParams = owner_mod.MambaSsmParams;
const Model = owner_mod.Model;
const MoeBatchedParams = owner_mod.MoeBatchedParams;
const MoeBucketParams = owner_mod.MoeBucketParams;
const MoeCombineParams = owner_mod.MoeCombineParams;
const MoeExpertParams = owner_mod.MoeExpertParams;
const MoeGatherSumsParams = owner_mod.MoeGatherSumsParams;
const MoeQkParams = owner_mod.MoeQkParams;
const NormParams = owner_mod.NormParams;
const QkParams = owner_mod.QkParams;
const Relu2Params = owner_mod.Relu2Params;
const SharedRelu2Params = owner_mod.SharedRelu2Params;
const Std128Decode1Params = owner_mod.Std128Decode1Params;
const Std128PrepParams = owner_mod.Std128PrepParams;
const TopkParams = owner_mod.TopkParams;
const nowMs = owner_mod.nowMs;
const std = owner_mod.std;
const dispatchEmbed = owner_mod.Model.dispatchEmbed;
const dispatchQk = owner_mod.Model.dispatchQk;

pub const Methods = struct {
    pub fn executeNemotronH(
        self: *Model,
        rows: u32,
        want_logits: bool,
        commit_immediately: bool,
        all_row_logits: bool,
        need_full_logits: bool,
        is_tree: bool,
        t_start: f64,
        use_qmv_1: bool,
        use_fused_1: bool,
    ) !void {
        const c = self.c;
        const commit_every: usize = if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
        const mamba_inter: u32 = @intCast(c.mambaInterDim());
        const mamba_conv: u32 = @intCast(c.mambaConvDim());
        const mamba_in_stride: u32 = @intCast(c.mambaInProjOut());
        const attn_qkv_stride: u32 = @intCast(c.qProjOut() + 2 * c.kvProjOut());

        const use_qmv_fused_1 = (rows == 1 and use_qmv_1 and use_fused_1);
        const norm_sums_stride: u32 = if (rows == 1 and use_qmv_1) 0 else self.sums_stride;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Token embeddings -> h_buf + Layer 0 RMSNorm -> normed_buf (+ sums)
        self.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), rows);
        enc.barrier();

        enc.setPipeline(self.p.rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.w.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(NormParams{
            .rows = rows,
            .hidden = @intCast(c.hidden_size),
            .sums_stride = norm_sums_stride,
            .eps = c.rms_eps,
        }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 2. 52 single-mixer layers (Mamba-2 / Sparse MoE / NoPE GQA Attention)
        var mamba_idx: usize = 0;
        var full_idx: usize = 0;
        for (0..c.num_layers) |li| {
            const lw = self.w.layers[li];
            switch (lw.kind) {
                .mamba => {
                    const st_ref = self.mamba_state_buf.view(mamba_idx * self.mamba_state_stride);
                    const h_in_ref = self.mamba_hist_buf.view(mamba_idx * self.mamba_hist_stride);
                    const h_out_ref = self.mamba_hist_alt_buf.view(mamba_idx * self.mamba_hist_stride);
                    mamba_idx += 1;

                    self.dispatchQk(&enc, self.normed_buf.view(0), lw.mamba.in_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_conv_silu.?);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setRef(lw.mamba.conv_weight, 1);
                    enc.setRef(lw.mamba.conv_bias, 2);
                    enc.setRef(h_in_ref, 3);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 4);
                    enc.setRef(h_out_ref, 5);
                    enc.setValue(MambaConvParams{
                        .rows = rows,
                        .inter_dim = mamba_inter,
                        .conv_dim = mamba_conv,
                        .in_proj_stride = mamba_in_stride,
                        .commit_hist = if (commit_immediately) 1 else 0,
                    }, 6);
                    enc.dispatchThreads(.{ .width = mamba_conv, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_ssm_scan.?);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setRef(lw.mamba.a_log, 2);
                    enc.setRef(lw.mamba.dt_bias, 3);
                    enc.setRef(lw.mamba.d_skip, 4);
                    enc.setRef(st_ref, 5);
                    enc.setBuffer(self.mamba_ssm_out_buf, 0, 6);
                    enc.setValue(MambaSsmParams{
                        .rows = rows,
                        .num_heads = @intCast(c.mamba_num_heads),
                        .head_dim = @intCast(c.mamba_head_dim),
                        .n_groups = @intCast(c.mamba_n_groups),
                        .d_state = @intCast(c.ssm_state_size),
                        .conv_dim = mamba_conv,
                        .in_proj_stride = mamba_in_stride,
                        .dt_offset = mamba_inter + mamba_conv,
                        .commit_state = if (commit_immediately) 1 else 0,
                        .dt_min = c.dt_min,
                        .dt_max = c.dt_max,
                    }, 7);
                    enc.dispatchGroups(.{ .width = c.mamba_num_heads, .height = c.mamba_head_dim / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_norm_gate_sums.?);
                    enc.setBuffer(self.mamba_ssm_out_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setRef(lw.mamba.mamba_norm, 2);
                    enc.setBuffer(self.act_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(MambaNormParams{
                        .rows = rows,
                        .inter_dim = mamba_inter,
                        .n_groups = @intCast(c.mamba_n_groups),
                        .group_size = @intCast(c.mambaInterDim() / c.mamba_n_groups),
                        .in_proj_stride = mamba_in_stride,
                        .sums_stride = norm_sums_stride,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = c.mamba_n_groups, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    self.dispatchQk(&enc, self.act_buf.view(0), lw.mamba.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    enc.barrier();
                },
                .moe => {
                    // Overlap shared expert stages with independent router / top-k / bucketing stages.
                    const fused_shared_up = use_qmv_fused_1 and lw.moe.shared_up.isQk4();
                    if (fused_shared_up) {
                        const su_qk = lw.moe.shared_up.qk4;
                        enc.setPipeline(self.p.qmv_1_relu2.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(su_qk.ref, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(SharedRelu2Params{
                            .K = @intCast(su_qk.k),
                            .N = @intCast(su_qk.n),
                            .G = @intCast(su_qk.groups()),
                        }, 3);
                        enc.dispatchGroups(.{ .width = su_qk.tiles(), .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                    } else {
                        self.dispatchQk(&enc, self.normed_buf.view(0), lw.moe.shared_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    }

                    enc.setPipeline(self.p.moe_gate_logits.?);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(lw.moe.gate_weight, 1);
                    enc.setBuffer(self.moe_logits_buf, 0, 2);
                    enc.setValue(GateParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .n_experts = @intCast(c.n_routed_experts),
                    }, 3);
                    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.moe_topk_select.?);
                    enc.setBuffer(self.moe_logits_buf, 0, 0);
                    enc.setRef(lw.moe.gate_bias, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setValue(TopkParams{
                        .rows = rows,
                        .n_experts = @intCast(c.n_routed_experts),
                        .top_k = @intCast(c.num_experts_per_tok),
                        .norm_topk_prob = if (c.norm_topk_prob) 1 else 0,
                        .routed_scaling_factor = c.routed_scaling_factor,
                    }, 4);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    if (fused_shared_up) {
                        self.dispatchQk(&enc, self.act_buf.view(0), lw.moe.shared_down, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    } else {
                        enc.setPipeline(self.p.relu2_sums.?);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setBuffer(self.act_buf, 0, 1);
                        enc.setBuffer(self.sums_buf, 0, 2);
                        enc.setValue(Relu2Params{
                            .rows = rows,
                            .width = @intCast(c.moe_shared_intermediate_size),
                            .sums_stride = norm_sums_stride,
                        }, 3);
                        enc.dispatchGroups(.{ .width = c.moe_shared_intermediate_size / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    // Top-K routed experts: M5 tensor-unit batched GEMM (or SIMD batched fallback) on prefill, QMV on decode!
                    if (rows >= 4) {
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
                        if (!fused_shared_up) {
                            self.dispatchQk(&enc, self.act_buf.view(0), lw.moe.shared_down, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                        }
                        enc.barrier();

                        if ((if (Model.use_batched_moe) self.p.moe_expert_qk64_batched else null) orelse self.p.moe_expert_qk16_batched) |qk_moe_pso| {
                            const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
                            const moe_sums_stride: u32 = ((total_slots + 15) / 16) * 16;

                            // Gather bucketed X + group-64 sums for fc1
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

                            // M5 hardware tensor-unit fc1 + ReLU^2 -> moe_act_buf (contiguous bucketed order!)
                            enc.setPipeline(qk_moe_pso);
                            enc.setBuffer(self.moe_x_buf, 0, 0);
                            enc.setRef(lw.moe.fc1_experts, 1);
                            enc.setBuffer(self.moe_sums_buf, 0, 2);
                            enc.setBuffer(self.moe_offsets_buf, 0, 3);
                            enc.setBuffer(self.moe_counts_buf, 0, 4);
                            enc.setBuffer(self.moe_buckets_buf, 0, 5);
                            enc.setBuffer(self.moe_act_buf, 0, 6);
                            enc.setValue(MoeQkParams{
                                .total_slots = total_slots,
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.hidden_size),
                                .N = @intCast(c.moe_intermediate_size),
                                .G = @intCast(c.hidden_size / 64),
                                .sums_stride = @intCast(moe_sums_stride),
                                .apply_relu2 = 1,
                                .scatter_out = 0,
                                .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                            }, 7);
                            enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();

                            // In-place group-64 sums over moe_act_buf for fc2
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

                            // M5 hardware tensor-unit fc2 -> scatter directly to moe_out_buf[slot]!
                            enc.setPipeline(qk_moe_pso);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setRef(lw.moe.fc2_experts, 1);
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
                                .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                            }, 7);
                            enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        } else {
                            enc.setPipeline(self.p.moe_expert_qmm_batched.?);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(lw.moe.fc1_experts, 1);
                            enc.setBuffer(self.moe_offsets_buf, 0, 2);
                            enc.setBuffer(self.moe_counts_buf, 0, 3);
                            enc.setBuffer(self.moe_buckets_buf, 0, 4);
                            enc.setBuffer(self.moe_act_buf, 0, 5);
                            enc.setValue(MoeBatchedParams{
                                .top_k = @intCast(c.num_experts_per_tok),
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.hidden_size),
                                .N = @intCast(c.moe_intermediate_size),
                                .G = @intCast(c.hidden_size / 64),
                                .apply_relu2 = 1,
                                .x_per_expert = 0,
                                .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                            }, 6);
                            enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();

                            enc.setPipeline(self.p.moe_expert_qmm_batched.?);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setRef(lw.moe.fc2_experts, 1);
                            enc.setBuffer(self.moe_offsets_buf, 0, 2);
                            enc.setBuffer(self.moe_counts_buf, 0, 3);
                            enc.setBuffer(self.moe_buckets_buf, 0, 4);
                            enc.setBuffer(self.moe_out_buf, 0, 5);
                            enc.setValue(MoeBatchedParams{
                                .top_k = @intCast(c.num_experts_per_tok),
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.moe_intermediate_size),
                                .N = @intCast(c.hidden_size),
                                .G = @intCast(c.moe_intermediate_size / 64),
                                .apply_relu2 = 0,
                                .x_per_expert = 1,
                                .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                            }, 6);
                            enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else {
                        enc.setPipeline(self.p.moe_expert_qmv.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(lw.moe.fc1_experts, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_act_buf, 0, 3);
                        enc.setValue(MoeExpertParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .K = @intCast(c.hidden_size),
                            .N = @intCast(c.moe_intermediate_size),
                            .G = @intCast(c.hidden_size / 64),
                            .apply_relu2 = 1,
                            .x_per_expert = 0,
                            .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                        }, 4);
                        enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        if (!fused_shared_up) {
                            self.dispatchQk(&enc, self.act_buf.view(0), lw.moe.shared_down, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                        }
                        enc.barrier();

                        enc.setPipeline(self.p.moe_expert_qmv.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                        enc.setRef(lw.moe.fc2_experts, 1);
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
                            .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                        }, 4);
                        enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    enc.setPipeline(self.p.moe_combine_shared.?);
                    enc.setBuffer(self.moe_out_buf, 0, 0);
                    enc.setBuffer(self.moe_weights_buf, 0, 1);
                    enc.setBuffer(self.delta_buf, 0, 2);
                    enc.setValue(MoeCombineParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .top_k = @intCast(c.num_experts_per_tok),
                    }, 3);
                    enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                },
                .full => {
                    const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                    const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
                    full_idx += 1;

                    self.dispatchQk(&enc, self.normed_buf.view(0), lw.full.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();

                    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                    if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree) {
                        enc.setPipeline(self.p.attn_std128_decode_1);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(self.w.final_norm, 1);
                        enc.setBuffer(self.inv_freq_buf, 0, 2);
                        enc.setRef(k_ref, 3);
                        enc.setRef(v_ref, 4);
                        enc.setBuffer(self.act_buf, 0, 5);
                        enc.setValue(Std128Decode1Params{
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .has_bias = 0,
                            .use_rope = 0, // Nemotron-H uses NoPE!
                            .pos = self.pos,
                            .scale = scale,
                        }, 6);
                        enc.setRef(self.w.final_norm, 7);
                        enc.setRef(self.w.final_norm, 8);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(self.p.attn_std128_rope_store);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(self.w.final_norm, 1);
                        enc.setBuffer(self.inv_freq_buf, 0, 2);
                        enc.setBuffer(self.positions_buf, 0, 3);
                        enc.setBuffer(self.kv_slots_buf, 0, 4);
                        enc.setBuffer(self.attn_q_buf, 0, 5);
                        enc.setRef(k_ref, 6);
                        enc.setRef(v_ref, 7);
                        enc.setValue(Std128PrepParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .has_bias = 0,
                            .use_rope = 0, // Nemotron-H uses NoPE!
                        }, 8);
                        enc.setRef(self.w.final_norm, 9);
                        enc.setRef(self.w.final_norm, 10);
                        enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        const fp = AttnFlashParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .sums_stride = norm_sums_stride,
                            .scale = scale,
                            .splits = 1,
                            .base_pos = self.pos,
                            .is_tree = if (is_tree) 1 else 0,
                        };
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
                        enc.barrier();
                    }

                    self.dispatchQk(&enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    enc.barrier();
                },
                .linear, .short_conv => unreachable,
            }

            // Residual add + next layer RMSNorm (or final_norm)
            if (li + 1 < c.num_layers) {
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
                enc.barrier();
            } else if (want_logits) {
                const norm_rows: u32 = if (all_row_logits) rows else 1;
                const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
                enc.setPipeline(self.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, h_off, 0);
                enc.setBuffer(self.delta_buf, h_off, 1);
                enc.setRef(self.w.final_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{
                    .rows = norm_rows,
                    .hidden = @intCast(c.hidden_size),
                    .sums_stride = if (norm_rows == 1 and use_qmv_1) 0 else self.sums_stride,
                    .eps = c.rms_eps,
                }, 5);
                enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }

            if ((li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(self.fence);
                enc.end();
                cb.commit();
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(self.fence);
            }
        }

        // 3. LM Head + Argmax
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            if (logit_rows == 1 and use_qmv_fused_1 and !need_full_logits and self.w.lm_head.isQk4()) {
                const lm_qk = self.w.lm_head.qk4;
                const lm_tiles: u32 = @intCast(lm_qk.tiles());
                enc.setPipeline(self.p.qmv_1_argmax);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(lm_qk.ref, 1);
                enc.setBuffer(self.argmax_val_buf, 0, 2);
                enc.setBuffer(self.argmax_idx_buf, 0, 3);
                enc.setValue(QkParams{
                    .M = 1,
                    .K = @intCast(lm_qk.k),
                    .N = @intCast(c.vocab_size),
                    .G = @intCast(lm_qk.groups()),
                    .first_row = 0,
                    .sums_stride = 0,
                    .tile_first = 0,
                }, 4);
                enc.dispatchGroups(.{ .width = lm_tiles, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = 1 };
                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                self.dispatchQk(&enc, self.normed_buf.view(0), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
                enc.barrier();

                const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
                enc.setPipeline(self.p.argmax_stage1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.argmax_val_buf, 0, 1);
                enc.setBuffer(self.argmax_idx_buf, 0, 2);
                enc.setValue(ap, 3);
                enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        if (commit_immediately) {
            std.mem.swap(Buffer, &self.mamba_hist_buf, &self.mamba_hist_alt_buf);
        }
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }
};
