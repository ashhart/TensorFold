//! The standard transformer stack: attention, GDN, Mamba, short conv, MLA and MoE layers.
const std = @import("std");
const model = @import("model.zig");
const gpu = @import("gpu.zig");
const kmoe = @import("kernels_moe.zig");
const kops = @import("kernels_ops.zig");
const Model = model.Model;
const ceilDiv = model.ceilDiv;

/// The standard transformer stack, layers 0..L-1, into `enc` (the Ergo stack is forwardErgoLayers).
pub fn forwardStackLayers(self: *const Model, enc: *gpu.Encoder, rows: u32, want_logits: bool, all_row_logits: bool, advance_pos: bool) void {
    const c = self.c;
    const h: u32 = @intCast(c.hidden_size);
    const inter: u32 = @intCast(c.intermediate_size);
    const plus_one = self.w.norm_plus_one;
    self.dispatchRmsNorm(enc, self.h_buf.view(0), self.w.layers[0].input_norm, self.normed_buf.view(0), h, rows, plus_one);
    enc.barrier();

    var full_idx: usize = 0;
    var lin_idx: usize = 0;
    var mamba_idx: usize = 0;
    var sc_idx: usize = 0;

    for (0..c.num_layers) |li| {
        const lw = self.w.layers[li];

        if (lw.kind == .full and c.use_mla) {
            const k_cache_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
            const v_cache_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
            full_idx += 1;

            const ml = lw.mla;
            const q_rank: u32 = @intCast(c.q_lora_rank);
            const mp = kmoe.MlaParams{
                .n_heads = @intCast(c.num_heads),
                .qk_nope_dim = @intCast(c.qk_nope_head_dim),
                .qk_rope_dim = @intCast(c.qk_rope_head_dim),
                .v_head_dim = @intCast(c.v_head_dim),
                .kv_lora_rank = @intCast(c.kv_lora_rank),
                .kv_len = self.pos + rows,
                .kv_row_stride = @intCast(c.maxKvWidth()),
                .seq_len = rows,
                .start_pos = self.pos,
                .flags = if (c.rope_interleaved) kmoe.MLA_FLAG_ROPE_INTERLEAVED else 0,
                .scale = c.mla_attn_scale,
                .rope_mscale = c.rope_mscale,
            };

            if (ml.has_q_lora) {
                self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                    .{ .lw = ml.q_a_proj, .y_ref = self.mla_q_raw_buf.view(0) },
                    .{ .lw = ml.kv_a_proj, .y_ref = self.mla_kv_a_buf.view(0) },
                }, rows);
                enc.barrier();

                // Overlap independent mla_kv_prep with q_a_bias (or q_a_norm when unbiased).
                enc.setPipeline(self.p.mla_kv_prep.?);
                enc.setBuffer(self.mla_kv_a_buf, 0, 0);
                enc.setAddr(if (ml.kv_a_bias) |kb| kb.ref.gpu_addr else 0, 1);
                enc.setRef(ml.kv_a_norm.ref, 2);
                enc.setRef(self.w.inv_freq, 3);
                enc.setBuffer(self.mla_kv_lat_buf, 0, 4);
                enc.setBuffer(self.mla_kpe_buf, 0, 5);
                enc.setAddr(0, 6);
                enc.setF32U32(c.rms_eps, @backingInt(ml.kv_a_norm.dtype), 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(rows, 1, 1);

                if (ml.q_a_bias) |qb| {
                    self.dispatchBiasAdd(enc, self.mla_q_raw_buf.view(0), qb, q_rank, rows);
                    enc.barrier();
                    self.dispatchRmsNorm(enc, self.mla_q_raw_buf.view(0), ml.q_a_norm, self.mla_q_norm_buf.view(0), q_rank, rows, false);
                    enc.barrier();
                } else {
                    self.dispatchRmsNorm(enc, self.mla_q_raw_buf.view(0), ml.q_a_norm, self.mla_q_norm_buf.view(0), q_rank, rows, false);
                    enc.barrier();
                }

                if (rows == 1) {
                    _ = self.dispatchLinear(enc, self.mla_q_norm_buf.view(0), ml.q_b_proj, self.q_buf.view(0), 1, false);
                    _ = self.dispatchLinear(enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.mla_kv_b_buf.view(0), 1, false);
                    enc.barrier();

                    enc.setPipeline(self.p.mla_q_rope.?);
                    enc.setBuffer(self.q_buf, 0, 0);
                    enc.setRef(self.w.inv_freq, 1);
                    enc.setValue(mp, 2);
                    enc.dispatchGroups(@intCast(c.num_heads), 1, 1);

                    enc.setPipeline(self.p.mla_kv_scatter.?);
                    enc.setBuffer(self.mla_kv_b_buf, 0, 0);
                    enc.setBuffer(self.mla_kpe_buf, 0, 1);
                    enc.setRef(k_cache_ref, 2);
                    enc.setRef(v_cache_ref, 3);
                    enc.setValue(mp, 4);
                    enc.dispatchGroups(@intCast(c.num_heads), 1, 1);
                    enc.barrier();
                } else {
                    _ = self.dispatchLinear(enc, self.mla_q_norm_buf.view(0), ml.q_b_proj, self.q_buf.view(0), rows, false);
                    enc.barrier();

                    enc.setPipeline(self.p.mla_q_rope.?);
                    enc.setBuffer(self.q_buf, 0, 0);
                    enc.setRef(self.w.inv_freq, 1);
                    enc.setValue(mp, 2);
                    enc.dispatchGroups(@intCast(c.num_heads), rows, 1);

                    _ = self.dispatchLinear(enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.mla_kv_b_buf.view(0), rows, false);
                    enc.barrier();

                    enc.setPipeline(self.p.mla_kv_scatter.?);
                    enc.setBuffer(self.mla_kv_b_buf, 0, 0);
                    enc.setBuffer(self.mla_kpe_buf, 0, 1);
                    enc.setRef(k_cache_ref, 2);
                    enc.setRef(v_cache_ref, 3);
                    enc.setValue(mp, 4);
                    enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                    enc.barrier();
                }
            } else {
                self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                    .{ .lw = ml.q_proj, .y_ref = self.q_buf.view(0) },
                    .{ .lw = ml.kv_a_proj, .y_ref = self.mla_kv_a_buf.view(0) },
                }, rows);
                enc.barrier();

                enc.setPipeline(self.p.mla_q_rope.?);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setRef(self.w.inv_freq, 1);
                enc.setValue(mp, 2);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);

                enc.setPipeline(self.p.mla_kv_prep.?);
                enc.setBuffer(self.mla_kv_a_buf, 0, 0);
                enc.setAddr(if (ml.kv_a_bias) |kb| kb.ref.gpu_addr else 0, 1);
                enc.setRef(ml.kv_a_norm.ref, 2);
                enc.setRef(self.w.inv_freq, 3);
                enc.setBuffer(self.mla_kv_lat_buf, 0, 4);
                enc.setBuffer(self.mla_kpe_buf, 0, 5);
                enc.setAddr(0, 6);
                enc.setF32U32(c.rms_eps, @backingInt(ml.kv_a_norm.dtype), 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(rows, 1, 1);
                enc.barrier();

                _ = self.dispatchLinear(enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.mla_kv_b_buf.view(0), rows, false);
                enc.barrier();

                enc.setPipeline(self.p.mla_kv_scatter.?);
                enc.setBuffer(self.mla_kv_b_buf, 0, 0);
                enc.setBuffer(self.mla_kpe_buf, 0, 1);
                enc.setRef(k_cache_ref, 2);
                enc.setRef(v_cache_ref, 3);
                enc.setValue(mp, 4);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                enc.barrier();
            }

            enc.setPipeline(self.p.mla_decode_attn.?);
            enc.setBuffer(self.q_buf, 0, 0);
            enc.setRef(k_cache_ref, 1);
            enc.setRef(v_cache_ref, 2);
            enc.setBuffer(self.act_buf, 0, 3);
            enc.setValue(mp, 4);
            enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), ml.o_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
        } else if (lw.kind == .full) {
            const fi = full_idx;
            const k_cache_ref = self.k_cache_buf.view(fi * self.kv_layer_stride);
            const v_cache_ref = self.v_cache_buf.view(fi * self.kv_layer_stride);
            full_idx += 1;

            const l_hd: u32 = @intCast(c.layerHeadDim(li));
            const l_kv: u32 = @intCast(c.layerKvHeads(li));
            const l_q_out: u32 = @intCast(c.layerQProjOut(li));
            const l_kv_out: u32 = @intCast(c.layerKvProjOut(li));
            const l_k_eq_v = c.layer_k_eq_v[li];
            const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
            const l_rope_dims: u32 = if (c.is_gemma4) l_hd else @intCast(c.rope_dims);
            const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) self.w.inv_freq_local else self.w.inv_freq;

            if (lw.full.v_proj) |vp| {
                self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                    .{ .lw = lw.full.q_proj, .y_ref = self.q_buf.view(0) },
                    .{ .lw = lw.full.k_proj, .y_ref = self.k_buf.view(0) },
                    .{ .lw = vp, .y_ref = self.v_buf.view(0) },
                }, rows);
            } else {
                self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                    .{ .lw = lw.full.q_proj, .y_ref = self.q_buf.view(0) },
                    .{ .lw = lw.full.k_proj, .y_ref = self.k_buf.view(0) },
                }, rows);
            }
            enc.barrier();

            if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) {
                if (lw.full.q_bias) |qb| self.dispatchBiasAdd(enc, self.q_buf.view(0), qb, l_q_out, rows);
                if (lw.full.k_bias) |kb| self.dispatchBiasAdd(enc, self.k_buf.view(0), kb, l_kv_out, rows);
                if (!l_k_eq_v) {
                    if (lw.full.v_bias) |vb| self.dispatchBiasAdd(enc, self.v_buf.view(0), vb, l_kv_out, rows);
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
            const rp = kops.RopeParams{
                .n_heads = @intCast(c.num_heads),
                .n_kv_heads = l_kv,
                .head_dim = l_hd,
                .rope_dims = l_rope_dims,
                .pos = self.pos,
                .seq_len = rows,
                .max_seq = self.max_context,
                .flags = rope_flags,
                .rope_theta = @floatCast(c.rope_theta),
                .eps = c.rms_eps,
                .norm_dtype = norm_dt,
                .rope_mscale = c.rope_mscale,
            };

            enc.setPipeline(self.p.rope_kv_write.?);
            enc.setBuffer(self.q_buf, 0, 0);
            enc.setBuffer(self.k_buf, 0, 1);
            enc.setBuffer(if (l_k_eq_v) self.k_buf else self.v_buf, 0, 2);
            enc.setRef(k_cache_ref, 3);
            enc.setRef(v_cache_ref, 4);
            enc.setAddr(if (lw.full.q_norm) |qn| qn.ref.gpu_addr else 0, 5);
            enc.setAddr(if (lw.full.k_norm) |kn| kn.ref.gpu_addr else 0, 6);
            enc.setValue(rp, 7);
            enc.setRef(l_inv_freq, 8);
            enc.dispatchGroups(@as(u32, @intCast(c.num_heads)) + l_kv, rows, 1);
            enc.barrier();

            const scale: f32 = if (c.is_gemma4)
                1.0
            else if (c.query_pre_attn_scalar > 0.0)
                1.0 / @sqrt(c.query_pre_attn_scalar)
            else
                1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));
            const gate_addr: u64 = if (c.attn_output_gate) self.q_buf.gpu_addr + @as(u64, l_hd) * 4 else 0;
            const attn_flags: u32 = if (c.attn_output_gate) kops.ATTN_FLAG_Q_STRIDED_GATE else 0;

            if (rows == 1) {
                const ap = kops.AttnParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .kv_len = self.pos + rows,
                    .max_seq = self.max_context,
                    .sliding_window = l_sw,
                    .scale = scale,
                    .softcap = c.attn_softcap,
                };
                enc.setPipeline(self.p.gqa_decode_attn.?);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setRef(k_cache_ref, 1);
                enc.setRef(v_cache_ref, 2);
                enc.setBuffer(self.act_buf, 0, 3);
                enc.setAddr(gate_addr, 4);
                enc.setValue(ap, 5);
                enc.setU32Pair(attn_flags, 0, 7);
                enc.dispatchGroups(@intCast(c.num_heads), 1, 1);
            } else {
                const ap = kops.AttnParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .kv_len = self.pos + rows,
                    .max_seq = self.max_context,
                    .sliding_window = l_sw,
                    .scale = scale,
                    .softcap = c.attn_softcap,
                };
                enc.setPipeline(self.p.gqa_prefill_attn.?);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setRef(k_cache_ref, 1);
                enc.setRef(v_cache_ref, 2);
                enc.setBuffer(self.act_buf, 0, 3);
                enc.setAddr(gate_addr, 4);
                enc.setValue(ap, 5);
                enc.setU32Pair(self.pos, rows, 6);
                enc.setU32Pair(attn_flags, 0, 7);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
            }
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), lw.full.o_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
        } else if (lw.kind == .linear) {
            const li_lin = lin_idx;
            const conv_state_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
            const rec_state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
            lin_idx += 1;

            const qkv_dim: u32 = @intCast(c.gdnQkvDim());
            const nk: u32 = @intCast(c.gdn_k_heads);
            const nv: u32 = @intCast(c.gdn_v_heads);
            const dk: u32 = @intCast(c.gdn_k_dim);
            const dv: u32 = @intCast(c.gdn_v_dim);

            const save_gdn = !advance_pos and self.verify_gdn_qkv_buf != null and rows <= self.verify_gdn_max_rows;
            const qkv_ref = if (save_gdn) self.verify_gdn_qkv_buf.?.view(li_lin * self.verify_gdn_qkv_stride) else self.gdn_qkv_buf.view(0);
            const a_ref = if (save_gdn) self.verify_gdn_a_buf.?.view(li_lin * self.verify_gdn_ab_stride) else self.gdn_a_buf.view(0);
            const b_ref = if (save_gdn) self.verify_gdn_b_buf.?.view(li_lin * self.verify_gdn_ab_stride) else self.gdn_b_buf.view(0);

            self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                .{ .lw = lw.linear.in_proj_qkv, .y_ref = qkv_ref },
                .{ .lw = lw.linear.in_proj_z, .y_ref = self.gdn_z_buf.view(0) },
                .{ .lw = lw.linear.in_proj_a, .y_ref = a_ref },
                .{ .lw = lw.linear.in_proj_b, .y_ref = b_ref },
            }, rows);
            enc.barrier();

            enc.setPipeline(self.p.gdn_conv1d_silu.?);
            enc.setRef(qkv_ref, 0);
            enc.setRef(conv_state_ref, 1);
            enc.setRef(lw.linear.conv_weight.ref, 2);
            enc.setBuffer(self.gdn_qkv_conv_buf, 0, 3);
            enc.setU32Pair(qkv_dim, rows, 4);
            enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
            enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
            enc.barrier();

            const grp = kops.GdnRecurrenceParams{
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
            };
            enc.setPipeline(self.p.gdn_recurrence.?);
            enc.setBuffer(self.gdn_qkv_conv_buf, 0, 0);
            enc.setRef(a_ref, 1);
            enc.setRef(b_ref, 2);
            enc.setRef(lw.linear.a_log, 3);
            enc.setRef(lw.linear.dt_bias.ref, 4);
            enc.setRef(rec_state_ref, 5);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 6);
            enc.setValue(grp, 7);
            enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
            enc.barrier();

            const gnp = kops.GdnNormGateParams{
                .nv = nv,
                .dv = dv,
                .seq_len = rows,
                .z_stride = 0,
                .w_dtype = @backingInt(lw.linear.gdn_norm.dtype),
                .flags = 0,
                .eps = c.rms_eps,
            };
            enc.setPipeline(self.p.gdn_norm_gate.?);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
            enc.setBuffer(self.gdn_z_buf, 0, 1);
            enc.setRef(lw.linear.gdn_norm.ref, 2);
            enc.setBuffer(self.act_buf, 0, 3);
            enc.setValue(gnp, 4);
            enc.dispatchGroups(nv, rows, 1);
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), lw.linear.out_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
        } else if (lw.kind == .mamba) {
            const m_conv_ref = self.mamba_conv_state_buf.view(mamba_idx * self.mamba_conv_stride);
            const m_ssm_ref = self.mamba_ssm_state_buf.view(mamba_idx * self.mamba_ssm_stride);
            mamba_idx += 1;

            const ml = lw.mamba;
            const conv_dim: u32 = @intCast(c.mambaConvDim());
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), ml.in_proj, self.mamba_in_buf.view(0), rows, false);
            enc.barrier();

            const m2p = kmoe.Mamba2Params{
                .seq_len = rows,
                .num_heads = @intCast(c.mamba_num_heads),
                .head_dim = @intCast(c.mamba_head_dim),
                .n_groups = @intCast(c.mamba_n_groups),
                .ssm_state_size = @intCast(c.ssm_state_size),
                .in_proj_stride = @intCast(c.mambaInProjOut()),
                .conv_dim = conv_dim,
                .flags = 0,
                .dt_min = c.dt_min,
                .dt_max = c.dt_max,
                .eps = c.rms_eps,
                .conv_w_dtype = @backingInt(ml.conv_weight.dtype),
                .dt_bias_dtype = if (ml.dt_bias) |d| @backingInt(d.dtype) else 2,
                .d_skip_dtype = if (ml.d_skip) |d| @backingInt(d.dtype) else 2,
                .norm_w_dtype = if (ml.mamba_norm) |d| @backingInt(d.dtype) else 2,
                .a_log_dtype = 0,
            };

            enc.setPipeline(self.p.mamba2_conv_silu.?);
            enc.setBuffer(self.mamba_in_buf, 0, 0);
            enc.setRef(ml.conv_weight.ref, 1);
            enc.setAddr(if (ml.conv_bias) |cb_w| cb_w.ref.gpu_addr else 0, 2);
            enc.setRef(m_conv_ref, 3);
            enc.setBuffer(self.mamba_conv_out_buf, 0, 4);
            enc.setValue(m2p, 5);
            enc.dispatchGroups(ceilDiv(conv_dim, kmoe.VEC_WG_SIZE), 1, 1);
            enc.barrier();

            enc.setPipeline(self.p.mamba2_scan_norm.?);
            enc.setBuffer(self.mamba_conv_out_buf, 0, 0);
            enc.setBuffer(self.mamba_in_buf, 0, 1);
            enc.setRef(ml.a_log, 2);
            enc.setAddr(if (ml.dt_bias) |d| d.ref.gpu_addr else 0, 3);
            enc.setAddr(if (ml.d_skip) |d| d.ref.gpu_addr else 0, 4);
            enc.setAddr(if (ml.mamba_norm) |d| d.ref.gpu_addr else 0, 5);
            enc.setRef(m_ssm_ref, 6);
            enc.setBuffer(self.act_buf, 0, 7);
            enc.setValue(m2p, 8);
            enc.dispatchGroups(@intCast(c.mamba_n_groups), 1, 1);
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), ml.out_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
        } else if (lw.kind == .short_conv) {
            const sc_state_ref = self.short_conv_state_buf.view(sc_idx * self.short_conv_stride);
            sc_idx += 1;

            const sc = lw.short_conv;
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), sc.in_proj, self.short_conv_in_buf.view(0), rows, false);
            enc.barrier();

            const scp = kmoe.ShortConvParams{
                .seq_len = rows,
                .hidden = h,
                .l_cache = @intCast(c.conv_l_cache),
                .flags = 0,
                .in_bias_dtype = if (sc.in_bias) |ib| @backingInt(ib.dtype) else 2,
                .conv_w_dtype = @backingInt(sc.conv_weight.dtype),
                .conv_bias_dtype = if (sc.conv_bias) |cb_w| @backingInt(cb_w.dtype) else 2,
            };
            enc.setPipeline(self.p.short_conv_step.?);
            enc.setBuffer(self.short_conv_in_buf, 0, 0);
            enc.setAddr(if (sc.in_bias) |ib| ib.ref.gpu_addr else 0, 1);
            enc.setRef(sc.conv_weight.ref, 2);
            enc.setAddr(if (sc.conv_bias) |cb_w| cb_w.ref.gpu_addr else 0, 3);
            enc.setRef(sc_state_ref, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setValue(scp, 6);
            enc.dispatchGroups(ceilDiv(h, kmoe.VEC_WG_SIZE), 1, 1);
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), sc.out_proj, self.delta_buf.view(0), rows, false);
            enc.barrier();
            if (sc.out_bias) |ob| {
                self.dispatchBiasAdd(enc, self.delta_buf.view(0), ob, h, rows);
                enc.barrier();
            }
        } else if (lw.kind == .moe) {
            self.dispatchMoeBlock(enc, lw.moe, rows);
        }

        // Nemotron-H layers each contain one mixer (Mamba-2, MoE, or NoPE GQA) with a single residual add.
        if (c.arch != .nemotron_h) {
            if (c.has_post_norms) {
                self.dispatchRmsNorm(enc, self.delta_buf.view(0), lw.post_attn_norm, self.delta_buf.view(0), h, rows, plus_one);
                enc.barrier();
                self.dispatchAddRmsNorm(enc, self.h_buf.view(0), self.delta_buf.view(0), lw.pre_ff_norm.?, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
            } else {
                self.dispatchAddRmsNorm(enc, self.h_buf.view(0), self.delta_buf.view(0), lw.post_attn_norm, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
            }
            enc.barrier();

            if (lw.is_moe) {
                self.dispatchMoeBlock(enc, lw.moe, rows);
            } else {
                if (lw.gate_up_proj) |gup| {
                    _ = self.dispatchLinear(enc, self.normed_buf.view(0), gup, self.mlp_gate_buf.view(0), rows, false);
                    enc.barrier();
                    const n_elems = rows * inter;
                    enc.setPipeline(self.p.mlp_act);
                    enc.setBuffer(self.mlp_gate_buf, 0, 0);
                    enc.setBuffer(self.mlp_gate_buf, @as(usize, inter) * 4, 1);
                    enc.setBuffer(self.act_buf, 0, 2);
                    enc.setU32Pair(n_elems, inter, 3);
                    enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                    enc.barrier();
                } else {
                    self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                        .{ .lw = lw.gate_proj.?, .y_ref = self.mlp_gate_buf.view(0) },
                        .{ .lw = lw.up_proj.?, .y_ref = self.mlp_up_buf.view(0) },
                    }, rows);
                    enc.barrier();
                    const n_elems = rows * inter;
                    enc.setPipeline(self.p.mlp_act);
                    enc.setBuffer(self.mlp_gate_buf, 0, 0);
                    enc.setBuffer(self.mlp_up_buf, 0, 1);
                    enc.setBuffer(self.act_buf, 0, 2);
                    enc.setU32Pair(n_elems, 0, 3);
                    enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                    enc.barrier();
                }

                _ = self.dispatchLinear(enc, self.act_buf.view(0), lw.down_proj, self.delta_buf.view(0), rows, false);
                enc.barrier();
            }
        }

        // Post-layer residual add + next layer input_norm or final_norm (+ DFlash2 tap capture).
        if (li + 1 < c.num_layers) {
            if (c.has_post_norms and c.arch != .nemotron_h) {
                self.dispatchRmsNorm(enc, self.delta_buf.view(0), lw.post_ff_norm.?, self.delta_buf.view(0), h, rows, plus_one);
                enc.barrier();
            }
            self.dispatchAddRmsNorm(enc, self.h_buf.view(0), self.delta_buf.view(0), self.w.layers[li + 1].input_norm, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
            enc.barrier();
            self.captureTapIfNeeded(enc, li, rows);
        } else if (want_logits) {
            const norm_rows: u32 = if (all_row_logits) rows else 1;
            const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * @as(usize, h) * 4;
            const h_src = self.h_buf.view(h_off);
            const d_src = self.delta_buf.view(h_off);
            if (c.has_post_norms and c.arch != .nemotron_h) {
                self.dispatchRmsNorm(enc, d_src, lw.post_ff_norm.?, d_src, h, norm_rows, plus_one);
                enc.barrier();
            }
            const write_sum: u64 = if (self.taps_buf != null and all_row_logits) self.h_buf.gpu_addr else 0;
            self.dispatchAddRmsNorm(enc, h_src, d_src, self.w.final_norm, self.normed_buf.view(0), write_sum, h, norm_rows, plus_one);
            enc.barrier();
            if (write_sum != 0) self.captureTapIfNeeded(enc, li, rows);
        }
    }
}
