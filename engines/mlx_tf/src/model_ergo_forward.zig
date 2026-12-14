//! model: executeErgo in their own module.
const owner_mod = @import("model.zig");
const tfq5_mod = @import("tfq5.zig");
const ArgmaxParams = owner_mod.ArgmaxParams;
const ErgoAttnParams = owner_mod.ErgoAttnParams;
const ErgoEmbedParams = owner_mod.ErgoEmbedParams;
const ErgoExpertCombineParams = owner_mod.ErgoExpertCombineParams;
const ErgoQkRopeParams = owner_mod.ErgoQkRopeParams;
const ErgoResidualNormParams = owner_mod.ErgoResidualNormParams;
const ErgoRouterParams = owner_mod.ErgoRouterParams;
const Model = owner_mod.Model;
const Tfq5MoeParams = owner_mod.Tfq5MoeParams;
const ergo_mod = owner_mod.ergo_mod;
const nowMs = owner_mod.nowMs;
const dispatchQk = owner_mod.Model.dispatchQk;

pub const Methods = struct {
    pub fn executeErgo(
        self: *Model,
        rows: u32,
        want_logits: bool,
        all_row_logits: bool,
        t_start: f64,
    ) !void {
        const c = self.c;
        const ep = self.p.ergo.?;
        const commit_every: usize = if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
        const H: u32 = @intCast(c.hidden_size);
        const hd: u32 = @intCast(c.head_dim);
        const qkv_stride: u32 = @intCast(c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim);
        const local_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        // qk_scale: Q and K each, bf16, on global layers; inv_freq_buf: each row's fp32 cos/sin from cached inv_freq
        const qk_scale = ergo_mod.qkScale(c.global_attention_scale);
        ergo_mod.ropeTableWithInvFreq(
            self.inv_freq_buf.slice([2]f32, rows * hd / 2),
            self.positions_buf.slice(u32, rows),
            self.ergo_inv_freq[0 .. hd / 2],
        );

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        enc.setPipeline(ep.embed_norm); // 1. F32 embedding -> FP32 residual + layer 0 norm -> BF16 normed_buf
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.layers[0].ergo.attention_norm, 2);
        enc.setBuffer(self.ergo_res_buf, 0, 3);
        enc.setBuffer(self.normed_buf, 0, 4);
        enc.setValue(ErgoEmbedParams{
            .rows = rows,
            .hidden = H,
            .embed_dtype = @backingInt(self.w.embed.sb_dtype),
            .eps = c.rms_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        var local_idx: usize = 0; // 2. 64 layers: 48 local sliding-window RoPE + 16 global NoPE; L00 dense, then MoE
        var global_idx: usize = 0;
        var tap_cursor: usize = 0;

        for (0..c.num_layers) |li| {
            const el = self.w.layers[li].ergo;

            // 2a. ErgoAttention: wqkv -> QK RMSNorm + Interleaved RoPE (local) / NoPE (global) -> Flash GQA -> wo
            self.dispatchQk(&enc, self.normed_buf.view(0), el.wqkv, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
            enc.barrier();

            const k_ref = if (el.is_local)
                self.ergo_local_k_buf.view(local_idx * self.ergo_local_kv_stride)
            else
                self.k_cache_buf.view(global_idx * self.kv_layer_stride);
            const v_ref = if (el.is_local)
                self.ergo_local_v_buf.view(local_idx * self.ergo_local_kv_stride)
            else
                self.v_cache_buf.view(global_idx * self.kv_layer_stride);
            const ring_sz: u32 = if (el.is_local) self.ergo_local_ring_size else 0;
            if (el.is_local) local_idx += 1 else global_idx += 1;

            enc.setPipeline(ep.qk_norm_rope);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(el.q_norm, 1);
            enc.setRef(el.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.positions_buf, 0, 4);
            enc.setBuffer(self.kv_slots_buf, 0, 5);
            enc.setBuffer(self.attn_q_buf, 0, 6);
            enc.setRef(k_ref, 7);
            enc.setRef(v_ref, 8);
            enc.setValue(ErgoQkRopeParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .head_dim = hd,
                .qkv_stride = qkv_stride,
                .use_rope = if (el.is_local) 1 else 0,
                .ring_size = ring_sz,
                .eps = c.rms_eps,
                .qk_scale = if (el.is_local) 0 else qk_scale,
            }, 9);
            enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(ep.flash_attn);
            enc.setBuffer(self.attn_q_buf, 0, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setBuffer(self.seq_lens_buf, 0, 3);
            enc.setBuffer(self.act_buf, 0, 4);
            enc.setValue(ErgoAttnParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .ring_size = ring_sz,
                .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                .scale = local_scale, // global layers' scale is in Q and K (qk_scale)
            }, 5);
            enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchQk(&enc, self.act_buf.view(0), el.wo, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
            enc.barrier();

            // 2b. Fused Sublayer Boundary 1 (post_attention_norm -> spherical residual -> ffn_norm)
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.moe_shared_out_buf, 0, 1);
            enc.setRef(el.post_attention_norm, 2); // unused when has_shared == 0
            enc.setRef(el.post_attention_norm, 3);
            enc.setRef(el.post_attention_residual_scale, 4);
            enc.setRef(el.ffn_norm, 5);
            enc.setBuffer(self.ergo_res_buf, 0, 6);
            enc.setBuffer(self.normed_buf, 0, 7);
            enc.setValue(ErgoResidualNormParams{
                .rows = rows,
                .hidden = H,
                .has_shared = 0,
                .has_next_norm = 1,
                .eps = c.rms_eps,
            }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // 2c. Feed-Forward (L00 Dense ReLU^2 or L01..L63 TFQ5 2-proj MoE + BF16 Shared Expert)
            if (!el.is_moe) {
                self.dispatchQk(&enc, self.normed_buf.view(0), el.dense_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                const cnt: u32 = rows * @as(u32, @intCast(c.first_dense_intermediate_size));
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setValue(cnt, 2);
                enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchQk(&enc, self.proj_big_buf.view(0), el.dense_down, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                enc.barrier();
            } else {
                // Router overlapped with independent BF16 shared_up projection (disjoint outputs).
                enc.setPipeline(ep.router);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(el.gate_kernel_t, 1);
                enc.setRef(el.router_bias, 2);
                enc.setBuffer(self.moe_inds_buf, 0, 3);
                enc.setBuffer(self.moe_weights_buf, 0, 4);
                enc.setValue(ErgoRouterParams{
                    .rows = rows,
                    .hidden = H,
                    .n_experts = @intCast(c.n_routed_experts),
                    .top_k = @intCast(c.num_experts_per_tok),
                    .has_bias = 1,
                    .routed_scaling_factor = c.routed_scaling_factor,
                }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                self.dispatchQk(&enc, self.normed_buf.view(0), el.shared_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                const sh_cnt: u32 = rows * @as(u32, @intCast(c.moe_shared_intermediate_size));

                // Routed Experts (TFQ5 2-proj) overlapped with shared ReLU^2 and shared_down
                if (el.tfq5_moe) |ml| {
                    const tp5 = self.p.tfq5.?;
                    const up_p = Tfq5MoeParams{
                        .rows = rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_inter,
                        .k = ml.padded_hidden,
                        .orig_n = ml.moe_inter,
                        .orig_k = ml.hidden_size,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    const dn_p = Tfq5MoeParams{
                        .rows = rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_hidden,
                        .k = ml.padded_inter,
                        .orig_n = ml.hidden_size,
                        .orig_k = ml.moe_inter,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    if (rows >= 16 and ml.padded_hidden % 128 == 0 and ml.padded_inter % 128 == 0 and c.n_routed_experts <= 512) {
                        const max_tiles = tfq5_mod.moeMaxTiles(rows, @intCast(c.num_experts_per_tok), @intCast(c.n_routed_experts));
                        enc.setPipeline(tp5.moe_bucket_tokens);
                        enc.setBuffer(self.moe_inds_buf, 0, 0);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                        enc.setBuffer(self.moe_buckets_buf, 0, 2);
                        enc.setValue(tfq5_mod.MoeBucketParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .n_experts = @intCast(c.n_routed_experts),
                        }, 3);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                        enc.setPipeline(ep.relu2);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(sh_cnt, 2);
                        enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_up_relu2_batched_bf16);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.up_descs_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                        enc.setBuffer(self.moe_buckets_buf, 0, 9);
                        enc.setBuffer(self.moe_act_buf, 0, 10);
                        enc.setValue(up_p, 11);
                        enc.dispatchGroups(.{ .width = max_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                        self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), rows, 1);
                        enc.barrier();

                        enc.setPipeline(tp5.moe_down_batched_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                        enc.setBuffer(self.moe_buckets_buf, 0, 9);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 10);
                        enc.setValue(dn_p, 11);
                        enc.dispatchGroups(.{ .width = max_tiles, .height = ml.padded_hidden / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(tp5.moe_up_relu2_bf16);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.up_descs_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.moe_act_buf, 0, 9);
                        enc.setValue(up_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });

                        enc.setPipeline(ep.relu2);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(sh_cnt, 2);
                        enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_down_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                        enc.setValue(dn_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });

                        self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), rows, 1);
                        enc.barrier();
                    }

                    enc.setPipeline(ep.expert_combine_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.moe_inds_buf, 0, 1);
                    enc.setBuffer(self.moe_weights_buf, 0, 2);
                    enc.setRef(el.expert_output_norm, 3);
                    enc.setBuffer(self.delta_buf, 0, 4);
                    enc.setValue(ErgoExpertCombineParams{
                        .rows = rows,
                        .hidden = H,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    enc.setPipeline(ep.relu2);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setValue(sh_cnt, 2);
                    enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), rows, 1);
                    enc.barrier();
                }
            }

            // 2d. Fused Sublayer Boundary 2 (optional shared RMSNorm+add -> post_ffn_norm -> spherical residual -> next_norm)
            const has_next: bool = (li + 1 < c.num_layers) or want_logits;
            const next_w_ref = if (li + 1 < c.num_layers) self.w.layers[li + 1].ergo.attention_norm else self.w.final_norm;
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.moe_shared_out_buf, 0, 1);
            enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
            enc.setRef(el.post_ffn_norm, 3);
            enc.setRef(el.post_ffn_residual_scale, 4);
            enc.setRef(next_w_ref, 5);
            enc.setBuffer(self.ergo_res_buf, 0, 6);
            enc.setBuffer(self.normed_buf, 0, 7);
            enc.setValue(ErgoResidualNormParams{
                .rows = rows,
                .hidden = H,
                .has_shared = if (el.is_moe) 1 else 0,
                .has_next_norm = if (has_next) 1 else 0,
                .eps = c.rms_eps,
            }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            if (self.taps_buf) |tbuf| { // optional Ergo-dspark aux capture: post-layer bf16(residual) after layer l
                if (tap_cursor < self.ergo_tap_count and li == self.ergo_tap_layers[tap_cursor]) {
                    const cnt: u32 = rows * H;
                    enc.setPipeline(ep.f32_to_bf16);
                    enc.setBuffer(self.ergo_res_buf, 0, 0);
                    enc.setBuffer(tbuf, tap_cursor * self.taps_layer_stride, 1);
                    enc.setValue(cnt, 2);
                    enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    tap_cursor += 1;
                }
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

        // 3. LM Head (`output.weight`) + Argmax
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            const h_in_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
            self.dispatchQk(&enc, self.normed_buf.view(h_in_off), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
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

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }
};
