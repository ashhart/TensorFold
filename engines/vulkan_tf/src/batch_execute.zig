const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kops = @import("kernels_ops.zig");
const samp_mod = @import("sampler.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
const ceilDiv = kops.ceilDiv;

const WaveRunner = @import("batch.zig").WaveRunner;
const ForkRopeParams = @import("batch_shader_common.zig").ForkRopeParams;
const ForkAttnParams = @import("batch_shader_common.zig").ForkAttnParams;
const BatchGdnConvParams = @import("batch_shader_common.zig").BatchGdnConvParams;
const BatchGdnRecParams = @import("batch_shader_common.zig").BatchGdnRecParams;

pub const Methods = struct {
    pub fn executeForked(self: *WaveRunner, prefix_len: u32, rows: u32, single_stream_sid: ?usize, want_all_logits: bool, want_last_logit: bool) !void {
        const m = self.m;
        const c = m.c;
        const h: u32 = @intCast(c.hidden_size);
        const inter: u32 = @intCast(c.intermediate_size);
        const plus_one = m.w.norm_plus_one;
        const suffix_stream_elems: u32 = @intCast(self.suffix_stream_bytes / 2);

        const cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        enc.setPipeline(self.p.embed);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(m.w.embed.codes, 1);
        enc.setRef(m.w.embed.scales, 2);
        enc.setRef(m.w.embed.biases, 3);
        enc.setBuffer(m.h_buf, 0, 4);
        enc.setU32Pair(h, rows, 5);
        enc.setF32U32(c.embed_scale, 0, 6);
        enc.dispatchGroups(ceilDiv(h, kops.vec_wg_size), rows, 1);
        enc.barrier();

        self.dispatchRmsNorm(&enc, m.h_buf.view(0), m.w.layers[0].input_norm, m.normed_buf.view(0), h, rows, plus_one);
        enc.barrier();

        var full_idx: usize = 0;
        var lin_idx: usize = 0;

        for (0..c.num_layers) |li| {
            const lw = m.w.layers[li];

            if (lw.kind == .full) {
                const k_pref = m.k_cache_buf.view(full_idx * m.kv_layer_stride);
                const v_pref = m.v_cache_buf.view(full_idx * m.kv_layer_stride);
                const k_suff = self.k_suffix_buf.view(full_idx * self.suffix_layer_stride);
                const v_suff = self.v_suffix_buf.view(full_idx * self.suffix_layer_stride);
                full_idx += 1;

                const l_hd: u32 = @intCast(c.layerHeadDim(li));
                const l_kv: u32 = @intCast(c.layerKvHeads(li));
                const l_q_out: u32 = @intCast(c.layerQProjOut(li));
                const l_kv_out: u32 = @intCast(c.layerKvProjOut(li));
                const l_k_eq_v = c.layer_k_eq_v[li];
                const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
                const l_rope_dims: u32 = if (c.is_gemma4) l_hd else @intCast(c.rope_dims);
                const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) m.w.inv_freq_local else m.w.inv_freq;

                const qf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.full.q_proj, m.q_buf.view(0), rows, false);
                const kf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.full.k_proj, m.k_buf.view(0), rows, qf);
                if (lw.full.v_proj) |vp| {
                    _ = self.dispatchLinear(&enc, m.normed_buf.view(0), vp, m.v_buf.view(0), rows, qf or kf);
                }
                enc.barrier();

                if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) {
                    if (lw.full.q_bias) |qb| self.dispatchBiasAdd(&enc, m.q_buf.view(0), qb, l_q_out, rows);
                    if (lw.full.k_bias) |kb| self.dispatchBiasAdd(&enc, m.k_buf.view(0), kb, l_kv_out, rows);
                    if (!l_k_eq_v) {
                        if (lw.full.v_bias) |vb| self.dispatchBiasAdd(&enc, m.v_buf.view(0), vb, l_kv_out, rows);
                    }
                    enc.barrier();
                }

                var rope_flags: u32 = 0;
                if (c.rope_interleaved) rope_flags |= kops.ROPE_FLAG_INTERLEAVED;
                if (plus_one) rope_flags |= kops.ROPE_FLAG_NORM_PLUS_ONE;
                if (c.attn_output_gate) rope_flags |= kops.ROPE_FLAG_Q_STRIDED_GATE;
                if (c.has_v_norm) rope_flags |= kops.ROPE_FLAG_V_NORM;
                if (!c.use_rope) rope_flags |= kops.ROPE_FLAG_NO_ROPE;

                const norm_dt: u32 = if (lw.full.q_norm) |qn| @backingInt(qn.dtype) else 0;
                enc.setPipeline(self.p.rope_kv_forked.?);
                enc.setBuffer(m.q_buf, 0, 0);
                enc.setBuffer(m.k_buf, 0, 1);
                enc.setBuffer(if (l_k_eq_v) m.k_buf else m.v_buf, 0, 2);
                enc.setRef(k_suff, 3);
                enc.setRef(v_suff, 4);
                enc.setAddr(if (lw.full.q_norm) |qn| qn.ref.gpu_addr else 0, 5);
                enc.setAddr(if (lw.full.k_norm) |kn| kn.ref.gpu_addr else 0, 6);
                enc.setRef(l_inv_freq, 7);
                enc.setBuffer(self.positions_buf, 0, 8);
                enc.setBuffer(self.kv_slots_buf, 0, 9);
                enc.setBuffer(self.row_streams_buf, 0, 10);
                enc.setValue(ForkRopeParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .rope_dims = l_rope_dims,
                    .rows = rows,
                    .max_suffix = self.max_suffix,
                    .suffix_stream_elems = suffix_stream_elems,
                    .flags = rope_flags,
                    .eps = c.rms_eps,
                    .norm_dtype = norm_dt,
                    .rope_mscale = c.rope_mscale,
                }, 11);
                enc.dispatchGroups(@as(u32, @intCast(c.num_heads)) + l_kv, rows, 1);
                enc.barrier();

                const scale: f32 = if (c.is_gemma4)
                    1.0
                else if (c.query_pre_attn_scalar > 0.0)
                    1.0 / @sqrt(c.query_pre_attn_scalar)
                else
                    1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));
                const gate_addr: u64 = if (c.attn_output_gate) m.q_buf.gpu_addr + @as(u64, l_hd) * 4 else 0;
                const attn_flags: u32 = if (c.attn_output_gate) kops.ATTN_FLAG_Q_STRIDED_GATE else 0;

                enc.setPipeline(self.p.gqa_attn_forked.?);
                enc.setBuffer(m.q_buf, 0, 0);
                enc.setRef(k_pref, 1);
                enc.setRef(v_pref, 2);
                enc.setRef(k_suff, 3);
                enc.setRef(v_suff, 4);
                enc.setBuffer(self.seq_lens_buf, 0, 5);
                enc.setBuffer(self.row_streams_buf, 0, 6);
                enc.setBuffer(m.act_buf, 0, 7);
                enc.setAddr(gate_addr, 8);
                enc.setValue(ForkAttnParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .rows = rows,
                    .prefix_len = prefix_len,
                    .suffix_stream_elems = suffix_stream_elems,
                    .sliding_window = l_sw,
                    .flags = attn_flags,
                    .scale = scale,
                    .softcap = c.attn_softcap,
                }, 9);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                enc.barrier();

                _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.full.o_proj, m.delta_buf.view(0), rows, false);
                enc.barrier();
            } else if (lw.kind == .linear) {
                const qkv_dim: u32 = @intCast(c.gdnQkvDim());
                const nk: u32 = @intCast(c.gdn_k_heads);
                const nv: u32 = @intCast(c.gdn_v_heads);
                const dk: u32 = @intCast(c.gdn_k_dim);
                const dv: u32 = @intCast(c.gdn_v_dim);

                const f0 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_qkv, m.gdn_qkv_buf.view(0), rows, false);
                const f1 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_z, m.gdn_z_buf.view(0), rows, f0);
                const f2 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_a, m.gdn_a_buf.view(0), rows, f0 or f1);
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_b, m.gdn_b_buf.view(0), rows, f0 or f1 or f2);
                enc.barrier();

                if (single_stream_sid) |sid| {
                    const conv_ref = self.gdn_convs_buf.view(lin_idx * self.conv_layer_stride + sid * m.gdn_conv_stride);
                    const state_ref = self.gdn_states_buf.view(lin_idx * self.state_layer_stride + sid * m.gdn_state_stride);

                    enc.setPipeline(self.p.gdn_conv_single.?);
                    enc.setBuffer(m.gdn_qkv_buf, 0, 0);
                    enc.setRef(conv_ref, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 3);
                    enc.setU32Pair(qkv_dim, rows, 4);
                    enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_rec_single.?);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 0);
                    enc.setBuffer(m.gdn_a_buf, 0, 1);
                    enc.setBuffer(m.gdn_b_buf, 0, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(state_ref, 5);
                    enc.setBuffer(m.gdn_scan_out_buf, 0, 6);
                    enc.setValue(kops.GdnRecurrenceParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .seq_len = rows,
                        .qkv_stride = 0,
                        .a_stride = 0,
                        .b_stride = 0,
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    }, 7);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                    enc.barrier();
                } else {
                    const convs_layer = self.gdn_convs_buf.view(lin_idx * self.conv_layer_stride);
                    const states_layer = self.gdn_states_buf.view(lin_idx * self.state_layer_stride);

                    enc.setPipeline(self.p.gdn_conv_batched.?);
                    enc.setBuffer(m.gdn_qkv_buf, 0, 0);
                    enc.setRef(convs_layer, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 3);
                    enc.setBuffer(self.row_streams_buf, 0, 4);
                    enc.setValue(BatchGdnConvParams{
                        .qkv_dim = qkv_dim,
                        .rows = rows,
                        .conv_stream_elems = @intCast(m.gdn_conv_stride / 4),
                        .w_dtype = @backingInt(lw.linear.conv_weight.dtype),
                    }, 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, 256), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_rec_batched.?);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 0);
                    enc.setBuffer(m.gdn_a_buf, 0, 1);
                    enc.setBuffer(m.gdn_b_buf, 0, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(states_layer, 5);
                    enc.setBuffer(m.gdn_scan_out_buf, 0, 6);
                    enc.setBuffer(self.row_streams_buf, 0, 7);
                    enc.setValue(BatchGdnRecParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .rows = rows,
                        .state_stream_elems = @intCast(m.gdn_state_stride / 4),
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    }, 8);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, rows);
                    enc.barrier();
                }
                lin_idx += 1;

                enc.setPipeline(self.p.gdn_norm_gate.?);
                enc.setBuffer(m.gdn_scan_out_buf, 0, 0);
                enc.setBuffer(m.gdn_z_buf, 0, 1);
                enc.setRef(lw.linear.gdn_norm.ref, 2);
                enc.setBuffer(m.act_buf, 0, 3);
                enc.setValue(kops.GdnNormGateParams{
                    .nv = nv,
                    .dv = dv,
                    .seq_len = rows,
                    .z_stride = 0,
                    .w_dtype = @backingInt(lw.linear.gdn_norm.dtype),
                    .flags = 0,
                    .eps = c.rms_eps,
                }, 4);
                enc.dispatchGroups(nv, rows, 1);
                enc.barrier();

                _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.linear.out_proj, m.delta_buf.view(0), rows, false);
                enc.barrier();
            }

            if (c.has_post_norms) {
                self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_attn_norm, m.delta_buf.view(0), h, rows, plus_one);
                enc.barrier();
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), lw.pre_ff_norm.?, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
            } else {
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), lw.post_attn_norm, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
            }
            enc.barrier();

            if (lw.gate_up_proj) |gup| {
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), gup, m.mlp_gate_buf.view(0), rows, false);
                enc.barrier();
                const n_elems = rows * inter;
                enc.setPipeline(self.p.mlp_act);
                enc.setBuffer(m.mlp_gate_buf, 0, 0);
                enc.setBuffer(m.mlp_gate_buf, @as(usize, inter) * 4, 1);
                enc.setBuffer(m.act_buf, 0, 2);
                enc.setU32Pair(n_elems, inter, 3);
                enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                enc.barrier();
            } else {
                const gf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.gate_proj.?, m.mlp_gate_buf.view(0), rows, false);
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.up_proj.?, m.mlp_up_buf.view(0), rows, gf);
                enc.barrier();
                const n_elems = rows * inter;
                enc.setPipeline(self.p.mlp_act);
                enc.setBuffer(m.mlp_gate_buf, 0, 0);
                enc.setBuffer(m.mlp_up_buf, 0, 1);
                enc.setBuffer(m.act_buf, 0, 2);
                enc.setU32Pair(n_elems, 0, 3);
                enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                enc.barrier();
            }

            _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.down_proj, m.delta_buf.view(0), rows, false);
            enc.barrier();

            if (li + 1 < c.num_layers) {
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_ff_norm.?, m.delta_buf.view(0), h, rows, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), m.w.layers[li + 1].input_norm, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
                enc.barrier();
            } else if (want_all_logits) {
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_ff_norm.?, m.delta_buf.view(0), h, rows, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), m.w.final_norm, m.normed_buf.view(0), 0, h, rows, plus_one);
                enc.barrier();
            } else if (want_last_logit) {
                const last_off: usize = @as(usize, rows - 1) * @as(usize, h) * 4;
                const h_last = m.h_buf.view(last_off);
                const d_last = m.delta_buf.view(last_off);
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, d_last, lw.post_ff_norm.?, d_last, h, 1, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, h_last, d_last, m.w.final_norm, m.normed_buf.view(0), 0, h, 1, plus_one);
                enc.barrier();
            }
        }

        const logit_rows: u32 = if (want_all_logits) rows else if (want_last_logit) 1 else 0;
        if (logit_rows > 0) {
            _ = self.dispatchLinear(&enc, m.normed_buf.view(0), m.w.lm_head, self.batch_logits_buf.view(0), logit_rows, false);
            enc.barrier();

            const vocab: u32 = @intCast(c.vocab_size);
            if (c.final_logit_softcap > 0.0) {
                const total_l = logit_rows * vocab;
                enc.setPipeline(self.p.logit_softcap.?);
                enc.setBuffer(self.batch_logits_buf, 0, 0);
                enc.setU32Pair(total_l, 0, 1);
                enc.setF32U32(c.final_logit_softcap, 0, 2);
                enc.dispatchGroups(ceilDiv(total_l, kops.vec_wg_size), 1, 1);
                enc.barrier();
            }

            enc.setPipeline(self.p.argmax_f32);
            enc.setBuffer(self.batch_logits_buf, 0, 0);
            enc.setBuffer(self.out_toks_buf, 0, 1);
            enc.setU32Pair(vocab, logit_rows, 2);
            enc.dispatchGroups(1, logit_rows, 1);
        }

        enc.end();
        try cb.commit();
        try m.ctx.waitIdle();
    }
};
