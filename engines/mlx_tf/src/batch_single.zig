//! batch: executeForkedSingleStream in their own module.
const owner_mod = @import("batch.zig");
const ArgmaxParams = owner_mod.ArgmaxParams;
const ForkBatchEngine = owner_mod.ForkBatchEngine;
const ForkFlashParams = owner_mod.ForkFlashParams;
const ForkPrepParams = owner_mod.ForkPrepParams;
const GdnConvParams = owner_mod.GdnConvParams;
const GdnHistCommitParams = owner_mod.GdnHistCommitParams;
const GdnNormParams = owner_mod.GdnNormParams;
const GdnScanParams = owner_mod.GdnScanParams;
const MlpActParams = owner_mod.MlpActParams;
const NormParams = owner_mod.NormParams;

pub fn selectSingleStreamGdnScratch(m: anytype) struct { buf: @TypeOf(m.gdn_prefill_buf), lay: @TypeOf(m.gdn_pf_vl) } {
    return .{ .buf = m.gdn_prefill_buf, .lay = m.gdn_pf_vl };
}

pub const Methods = struct {
    pub fn executeForkedSingleStream(self: *ForkBatchEngine, sid: usize, prefix_len: u32, rows: u32, want_logits: bool) !void {
        const m = self.m;
        if (rows == 0 or rows > m.max_rows) return error.BatchTooLarge;
        const c = m.c;
        const gdn_qkv_dim: u32 = @intCast(c.gdnQkvDim());
        const gdn_val_dim: u32 = @intCast(c.gdnValDim());
        const gdn_all_stride: u32 = @intCast(c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads);
        const attn_qkv_stride: u32 = @intCast(c.qProjOut() + 2 * c.kvProjOut());
        const suffix_stride_bf16: u32 = @intCast(self.suffix_stream_bytes / 2);

        const total_hist: u32 = 3 + rows;
        const hist_src0 = total_hist - 3;
        const hist_src1 = total_hist - 2;
        const hist_src2 = total_hist - 1;

        var cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        m.dispatchEmbed(&enc, m.tokens_buf.view(0), m.h_buf.view(0), rows);
        enc.barrier();

        enc.setPipeline(m.p.rms_norm_sums);
        enc.setBuffer(m.h_buf, 0, 0);
        enc.setRef(m.w.layers[0].input_norm, 1);
        enc.setBuffer(m.normed_buf, 0, 2);
        enc.setBuffer(m.sums_buf, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .hidden = @intCast(c.hidden_size), .sums_stride = m.sums_stride, .eps = c.rms_eps }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        var lin_idx: usize = 0;
        var full_idx: usize = 0;

        for (0..c.num_layers) |li| {
            const lw = m.w.layers[li];

            if (lw.kind == .linear) {
                const state_ref = self.gdn_states_buf.view(lin_idx * self.state_layer_stride + sid * m.gdn_state_stride);
                const hist_ref = self.gdn_hists_buf.view(lin_idx * self.hist_layer_stride + sid * m.gdn_hist_stride);
                const gdn_scratch = selectSingleStreamGdnScratch(m);
                const q_ref = gdn_scratch.buf.view(gdn_scratch.lay.q_off);
                const k_ref = gdn_scratch.buf.view(gdn_scratch.lay.k_off);
                const v_ref = gdn_scratch.buf.view(gdn_scratch.lay.v_off);
                const dec_ref = gdn_scratch.buf.view(gdn_scratch.lay.decay_off);
                const mix_ref = gdn_scratch.buf.view(gdn_scratch.lay.mix_off);
                const qkv_ref = gdn_scratch.buf.view(gdn_scratch.lay.qkv_off);
                lin_idx += 1;

                m.dispatchQkPub(&enc, m.normed_buf.view(0), lw.linear.in_proj_all, m.sums_buf.view(0), m.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                enc.setPipeline(m.p.gdn_conv.?);
                enc.setBuffer(m.proj_big_buf, 0, 0);
                enc.setRef(hist_ref, 1);
                enc.setRef(lw.linear.conv_weight, 2);
                enc.setRef(lw.linear.a_log, 3);
                enc.setRef(lw.linear.dt_bias, 4);
                enc.setBuffer(m.conv_windows_buf, 0, 5);
                enc.setValue(GdnConvParams{
                    .rows = rows,
                    .nk = @intCast(c.gdn_k_heads),
                    .nv = @intCast(c.gdn_v_heads),
                    .qkv_dim = gdn_qkv_dim,
                    .in_proj_stride = gdn_all_stride,
                    .b_offset = gdn_qkv_dim + gdn_val_dim,
                    .a_offset = gdn_qkv_dim + gdn_val_dim + @as(u32, @intCast(c.gdn_v_heads)),
                    .commit_single = if (rows == 1) 1 else 0,
                    .save_qkv = 0,
                }, 6);
                enc.setRef(q_ref, 7);
                enc.setRef(k_ref, 8);
                enc.setRef(v_ref, 9);
                enc.setRef(dec_ref, 10);
                enc.setRef(mix_ref, 11);
                enc.setRef(qkv_ref, 12);
                enc.dispatchGroups(.{ .width = 1, .height = 2 * c.gdn_k_heads + c.gdn_v_heads, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(m.p.gdn_scan_1.?);
                enc.setRef(q_ref, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setRef(dec_ref, 3);
                enc.setRef(mix_ref, 4);
                enc.setRef(state_ref, 5);
                enc.setBuffer(m.scan_steps_buf, 0, 6);
                enc.setValue(GdnScanParams{ .rows = rows, .nk = @intCast(c.gdn_k_heads), .nv = @intCast(c.gdn_v_heads), .commit_state = 1 }, 7);
                enc.setBuffer(m.gdn_scan_out_buf, 0, 8);
                enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });

                if (rows > 1) {
                    enc.setPipeline(m.p.gdn_commit_history.?);
                    enc.setBuffer(m.proj_big_buf, 0, 0);
                    enc.setRef(hist_ref, 1);
                    enc.setValue(GdnHistCommitParams{ .qkv_dim = gdn_qkv_dim, .in_proj_stride = gdn_all_stride, .src0 = hist_src0, .src1 = hist_src1, .src2 = hist_src2 }, 2);
                    enc.dispatchThreads(.{ .width = gdn_qkv_dim / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();

                enc.setPipeline(m.p.gdn_norm_gate_sums);
                enc.setBuffer(m.gdn_scan_out_buf, 0, 0);
                enc.setBuffer(m.proj_big_buf, 0, 1);
                enc.setRef(lw.linear.gdn_norm, 2);
                enc.setBuffer(m.act_buf, 0, 3);
                enc.setBuffer(m.sums_buf, 0, 4);
                enc.setValue(GdnNormParams{ .rows = rows, .nv = @intCast(c.gdn_v_heads), .dv = @intCast(c.gdn_v_dim), .in_proj_stride = gdn_all_stride, .z_offset = gdn_qkv_dim, .sums_stride = m.sums_stride, .eps = c.rms_eps }, 5);
                enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                m.dispatchQkPub(&enc, m.act_buf.view(0), lw.linear.out_proj, m.sums_buf.view(0), m.delta_buf.view(0), rows, 1);
                enc.barrier();
            } else {
                const k_pref = m.k_cache_buf.view(full_idx * m.kv_layer_stride);
                const v_pref = m.v_cache_buf.view(full_idx * m.kv_layer_stride);
                const k_suff = self.k_suffix_buf.view(full_idx * self.suffix_layer_stride);
                const v_suff = self.v_suffix_buf.view(full_idx * self.suffix_layer_stride);
                full_idx += 1;

                m.dispatchQkPub(&enc, m.normed_buf.view(0), lw.full.qkv_proj, m.sums_buf.view(0), m.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                enc.setPipeline(m.p.attn_qk_rope_store_forked);
                enc.setBuffer(m.proj_big_buf, 0, 0);
                enc.setRef(lw.full.q_norm, 1);
                enc.setRef(lw.full.k_norm, 2);
                enc.setBuffer(m.inv_freq_buf, 0, 3);
                enc.setBuffer(m.positions_buf, 0, 4);
                enc.setBuffer(m.kv_slots_buf, 0, 5);
                enc.setBuffer(self.row_streams_buf, 0, 6);
                enc.setBuffer(m.attn_q_buf, 0, 7);
                enc.setRef(k_suff, 8);
                enc.setRef(v_suff, 9);
                enc.setValue(ForkPrepParams{ .rows = rows, .num_heads = @intCast(c.num_heads), .num_kv_heads = @intCast(c.num_kv_heads), .qkv_stride = attn_qkv_stride, .suffix_stream_stride = suffix_stride_bf16, .eps = c.rms_eps }, 10);
                enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                enc.setPipeline(m.p.attn_flash_forked);
                enc.setBuffer(m.attn_q_buf, 0, 0);
                enc.setBuffer(m.proj_big_buf, 0, 1);
                enc.setRef(k_pref, 2);
                enc.setRef(v_pref, 3);
                enc.setRef(k_suff, 4);
                enc.setRef(v_suff, 5);
                enc.setBuffer(m.seq_lens_buf, 0, 6);
                enc.setBuffer(self.row_streams_buf, 0, 7);
                enc.setBuffer(m.act_buf, 0, 8);
                enc.setBuffer(m.sums_buf, 0, 9);
                enc.setValue(ForkFlashParams{ .rows = rows, .num_heads = @intCast(c.num_heads), .num_kv_heads = @intCast(c.num_kv_heads), .qkv_stride = attn_qkv_stride, .sums_stride = m.sums_stride, .prefix_len = prefix_len, .suffix_stream_stride = suffix_stride_bf16, .scale = scale }, 10);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                m.dispatchQkPub(&enc, m.act_buf.view(0), lw.full.o_proj, m.sums_buf.view(0), m.delta_buf.view(0), rows, 1);
                enc.barrier();
            }

            // MLP block
            enc.setPipeline(m.p.add_rms_norm_sums);
            enc.setBuffer(m.h_buf, 0, 0);
            enc.setBuffer(m.delta_buf, 0, 1);
            enc.setRef(lw.post_attn_norm, 2);
            enc.setBuffer(m.normed_buf, 0, 3);
            enc.setBuffer(m.sums_buf, 0, 4);
            enc.setValue(NormParams{ .rows = rows, .hidden = @intCast(c.hidden_size), .sums_stride = m.sums_stride, .eps = c.rms_eps }, 5);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            m.dispatchQkPub(&enc, m.normed_buf.view(0), lw.gate_up, m.sums_buf.view(0), m.proj_big_buf.view(0), rows, m.gu_parts);
            enc.barrier();

            enc.setPipeline(m.p.gu_activate_sums);
            enc.setBuffer(m.proj_big_buf, 0, 0);
            enc.setBuffer(m.act_buf, 0, 1);
            enc.setBuffer(m.sums_buf, 0, 2);
            enc.setValue(MlpActParams{ .rows = rows, .inter = @intCast(c.intermediate_size), .sums_stride = m.sums_stride }, 3);
            enc.dispatchGroups(.{ .width = c.intermediate_size / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            m.dispatchQkPub(&enc, m.act_buf.view(0), lw.down_proj, m.sums_buf.view(0), m.delta_buf.view(0), rows, 1);
            enc.barrier();

            if (li + 1 < c.num_layers) {
                enc.setPipeline(m.p.add_rms_norm_sums);
                enc.setBuffer(m.h_buf, 0, 0);
                enc.setBuffer(m.delta_buf, 0, 1);
                enc.setRef(m.w.layers[li + 1].input_norm, 2);
                enc.setBuffer(m.normed_buf, 0, 3);
                enc.setBuffer(m.sums_buf, 0, 4);
                enc.setValue(NormParams{ .rows = rows, .hidden = @intCast(c.hidden_size), .sums_stride = m.sums_stride, .eps = c.rms_eps }, 5);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            } else if (want_logits) {
                const last_off = @as(usize, rows - 1) * c.hidden_size * 2;
                enc.setPipeline(m.p.add_rms_norm_sums);
                enc.setBuffer(m.h_buf, last_off, 0);
                enc.setBuffer(m.delta_buf, last_off, 1);
                enc.setRef(m.w.final_norm, 2);
                enc.setBuffer(m.normed_buf, 0, 3);
                enc.setBuffer(m.sums_buf, 0, 4);
                enc.setValue(NormParams{ .rows = 1, .hidden = @intCast(c.hidden_size), .sums_stride = m.sums_stride, .eps = c.rms_eps }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }

            if ((li + 1) % m.commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(m.fence);
                enc.end();
                cb.commit();
                cb = m.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(m.fence);
            }
        }

        if (want_logits) {
            m.dispatchQkPub(&enc, m.normed_buf.view(0), m.w.lm_head, m.sums_buf.view(0), m.logits_buf.view(0), 1, 1);
            enc.barrier();

            const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = 1 };
            enc.setPipeline(m.p.argmax_stage1);
            enc.setBuffer(m.logits_buf, 0, 0);
            enc.setBuffer(m.argmax_val_buf, 0, 1);
            enc.setBuffer(m.argmax_idx_buf, 0, 2);
            enc.setValue(ap, 3);
            enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(m.p.argmax_stage2);
            enc.setBuffer(m.argmax_val_buf, 0, 0);
            enc.setBuffer(m.argmax_idx_buf, 0, 1);
            enc.setBuffer(m.out_tok_buf, 0, 2);
            enc.setBuffer(m.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        try m.ctx.waitIdle();
    }
};
