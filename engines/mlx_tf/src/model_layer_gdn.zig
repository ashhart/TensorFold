//! Per-layer forward helpers: Gated DeltaNet linear attention and LFM2 short conv.
const std = @import("std");
const model = @import("model.zig");
const model_params = @import("model_params.zig");
const mtl = @import("metal4.zig");
const w_mod = @import("weights.zig");
const AddBiasParams = model_params.AddBiasParams;
const Fwd = model.Fwd;
const GdnConvParams = model_params.GdnConvParams;
const GdnFusedStepParams = model_params.GdnFusedStepParams;
const GdnHistCommitParams = model_params.GdnHistCommitParams;
const GdnNormParams = model_params.GdnNormParams;
const GdnScanParams = model_params.GdnScanParams;
const LfmConvParams = model_params.LfmConvParams;
const Model = model.Model;

fn envTruthy(val: ?[]const u8) bool {
    const sl = val orelse return false;
    return sl.len > 0 and !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false");
}

/// Opt-in gate for ChunkWY/NAX GDN prefill (`MLX_TF_CHUNK_GDN=1`); `MLX_TF_SEQ_GDN` forces exact sequential.
pub fn chunkGdnEnabled(chunk_env: ?[]const u8, seq_env: ?[]const u8) bool {
    if (envTruthy(seq_env)) return false;
    return envTruthy(chunk_env);
}

/// Returns true only when ChunkWY/NAX prefill is explicitly opted in and shape/pipelines qualify.
pub fn shouldUseChunkGdn(
    rows: u32,
    commit_immediately: bool,
    scan_slots: usize,
    k_dim: usize,
    v_dim: usize,
    has_kernels: bool,
    chunk_env: ?[]const u8,
    seq_env: ?[]const u8,
) bool {
    return rows >= 32 and commit_immediately and scan_slots == 0 and
        k_dim == 128 and v_dim == 128 and has_kernels and
        chunkGdnEnabled(chunk_env, seq_env);
}

fn readChunkGdnEnv() bool {
    const chunk_env: ?[]const u8 = if (std.c.getenv("MLX_TF_CHUNK_GDN")) |v| std.mem.span(v) else null;
    const seq_env: ?[]const u8 = if (std.c.getenv("MLX_TF_SEQ_GDN")) |v| std.mem.span(v) else null;
    return chunkGdnEnabled(chunk_env, seq_env);
}

/// A linear-attention (Gated DeltaNet) layer: projections, conv, scan and gated norm.
pub fn layerGdn(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const gdn_qkv_dim = f.gdn_qkv_dim;
    const gdn_val_dim = f.gdn_val_dim;
    const gdn_all_stride = f.gdn_all_stride;
    const use_fused_gdn_1 = f.use_fused_gdn_1;
    const use_qmv_fused_1 = f.use_qmv_fused_1;
    const norm_sums_stride = f.norm_sums_stride;
    const hist_src0 = f.hist_src0;
    const hist_src1 = f.hist_src1;
    const hist_src2 = f.hist_src2;
    const scan_pso = f.scan_pso;
    const rows = f.rows;
    const commit_immediately = f.commit_immediately;
    const scan_slots = f.scan_slots;
    _ = li;
    const state_ref = self.gdn_state_buf.view(f.lin_idx * self.gdn_state_stride);
    const hist_ref = self.gdn_hist_buf.view(f.lin_idx * self.gdn_hist_stride);
    const hist_alt_ref = self.gdn_hist_alt_buf.view(f.lin_idx * self.gdn_hist_stride);
    const prefill = commit_immediately and !self.tape_capture;
    const gdn_buf = if (prefill) self.gdn_prefill_buf else self.gdn_verify_buf;
    const gdn_lay = if (prefill) self.gdn_pf_vl else self.gdn_vl;
    const vbase = if (prefill) 0 else f.lin_idx * gdn_lay.layer_stride;
    const q_ref = gdn_buf.view(vbase + gdn_lay.q_off);
    const k_ref = gdn_buf.view(vbase + gdn_lay.k_off);
    const v_ref = gdn_buf.view(vbase + gdn_lay.v_off);
    const dec_ref = gdn_buf.view(vbase + gdn_lay.decay_off);
    const mix_ref = gdn_buf.view(vbase + gdn_lay.mix_off);
    const qkv_save_ref = gdn_buf.view(vbase + gdn_lay.qkv_off);
    f.lin_idx += 1;

    self.dispatchQk(enc, self.normed_buf.view(0), lw.linear.in_proj_all, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
    enc.barrier();

    if (use_fused_gdn_1) {
        const gdn_fp = GdnFusedStepParams{
            .nk = @intCast(c.gdn_k_heads),
            .nv = @intCast(c.gdn_v_heads),
            .qkv_dim = gdn_qkv_dim,
            .in_proj_stride = gdn_all_stride,
            .z_offset = gdn_qkv_dim,
            .b_offset = gdn_qkv_dim + gdn_val_dim,
            .a_offset = gdn_qkv_dim + gdn_val_dim + @as(u32, @intCast(c.gdn_v_heads)),
            .sums_stride = self.sums_stride,
            .write_sums = if (Model.use_qmv_1) 0 else 1,
            .eps = c.rms_eps,
        };
        if (c.gdn_v_heads >= 32) {
            // Super-fused SRAM-resident GDN step: conv + scan + norm_gate in 1 dispatch!
            enc.setPipeline(self.p.gdn_fused_step_1.?);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(hist_ref, 1);
            enc.setRef(hist_alt_ref, 2);
            enc.setRef(lw.linear.conv_weight, 3);
            enc.setRef(lw.linear.a_log, 4);
            enc.setRef(lw.linear.dt_bias, 5);
            enc.setRef(lw.linear.gdn_norm, 6);
            enc.setRef(state_ref, 7);
            enc.setBuffer(self.act_buf, 0, 8);
            enc.setBuffer(self.sums_buf, 0, 9);
            enc.setValue(gdn_fp, 10);
            enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            // High-occupancy 4x-split GDN conv+scan for nv < 32 (64 TGs -> all 40 cores lit up!)
            enc.setPipeline(self.p.gdn_conv_scan_split_1.?);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(hist_ref, 1);
            enc.setRef(hist_alt_ref, 2);
            enc.setRef(lw.linear.conv_weight, 3);
            enc.setRef(lw.linear.a_log, 4);
            enc.setRef(lw.linear.dt_bias, 5);
            enc.setRef(state_ref, 6);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 7);
            enc.setValue(gdn_fp, 8);
            enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p.gdn_norm_gate_sums);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
            enc.setBuffer(self.proj_big_buf, 0, 1);
            enc.setRef(lw.linear.gdn_norm, 2);
            enc.setBuffer(self.act_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(GdnNormParams{
                .rows = 1,
                .nv = @intCast(c.gdn_v_heads),
                .dv = @intCast(c.gdn_v_dim),
                .in_proj_stride = gdn_all_stride,
                .z_offset = gdn_qkv_dim,
                .sums_stride = norm_sums_stride,
                .eps = c.rms_eps,
            }, 5);
            enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    } else {
        enc.setPipeline(self.p.gdn_conv.?);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setRef(hist_ref, 1);
        enc.setRef(lw.linear.conv_weight, 2);
        enc.setRef(lw.linear.a_log, 3);
        enc.setRef(lw.linear.dt_bias, 4);
        enc.setBuffer(self.conv_windows_buf, 0, 5);
        enc.setValue(GdnConvParams{
            .rows = rows,
            .nk = @intCast(c.gdn_k_heads),
            .nv = @intCast(c.gdn_v_heads),
            .qkv_dim = gdn_qkv_dim,
            .in_proj_stride = gdn_all_stride,
            .b_offset = gdn_qkv_dim + gdn_val_dim,
            .a_offset = gdn_qkv_dim + gdn_val_dim + @as(u32, @intCast(c.gdn_v_heads)),
            .commit_single = if (commit_immediately and rows == 1) 1 else 0,
            .save_qkv = if (!commit_immediately or self.tape_capture) 1 else 0,
        }, 6);
        enc.setRef(q_ref, 7);
        enc.setRef(k_ref, 8);
        enc.setRef(v_ref, 9);
        enc.setRef(dec_ref, 10);
        enc.setRef(mix_ref, 11);
        enc.setRef(qkv_save_ref, 12);
        enc.dispatchGroups(.{ .width = 1, .height = 2 * c.gdn_k_heads + c.gdn_v_heads, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        if (self.tape_capture and scan_slots == 0) {
            const corr_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.corr_off);
            enc.setPipeline(self.p.gdn_scan_record_corr.?);
            enc.setRef(q_ref, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setRef(dec_ref, 3);
            enc.setRef(mix_ref, 4);
            enc.setRef(state_ref, 5);
            enc.setBuffer(self.scan_steps_buf, 0, 6);
            enc.setValue(GdnScanParams{
                .rows = rows,
                .nk = @intCast(c.gdn_k_heads),
                .nv = @intCast(c.gdn_v_heads),
                .commit_state = if (commit_immediately) 1 else 0,
            }, 7);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
            enc.setRef(corr_ref, 9);
            enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });
        } else if (shouldUseChunkGdn(
            rows,
            commit_immediately,
            scan_slots,
            c.gdn_k_dim,
            c.gdn_v_dim,
            self.p.gdn_chunk_wy_nax != null and self.p.gdn_chunk_recur_nax != null and self.gdn_chunk_scr_buf != null,
            if (readChunkGdnEnv()) "1" else null,
            null,
        )) {
            const gcl = model.gdnChunkNaxLayout(@intCast(c.gdn_k_heads), @intCast(c.gdn_v_heads), rows);
            const scr = self.gdn_chunk_scr_buf.?;
            enc.setPipeline(self.p.gdn_chunk_wy_nax.?);
            enc.setRef(q_ref, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setRef(dec_ref, 3);
            enc.setRef(mix_ref, 4);
            enc.setBuffer(scr, 0, 5);
            enc.setValue(gcl.params, 6);
            enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = gcl.params.nc, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p.gdn_chunk_recur_nax.?);
            enc.setRef(state_ref, 0);
            enc.setBuffer(scr, 0, 1);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 2);
            enc.setValue(gcl.params, 3);
            enc.dispatchGroups(.{ .width = 4, .height = c.gdn_v_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(scan_pso.?);
            enc.setRef(q_ref, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setRef(dec_ref, 3);
            enc.setRef(mix_ref, 4);
            enc.setRef(state_ref, 5);
            enc.setBuffer(self.scan_steps_buf, 0, 6);
            enc.setValue(GdnScanParams{
                .rows = rows,
                .nk = @intCast(c.gdn_k_heads),
                .nv = @intCast(c.gdn_v_heads),
                .commit_state = if (commit_immediately) 1 else 0,
            }, 7);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
            enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });
        }

        if (commit_immediately and rows > 1) {
            enc.setPipeline(self.p.gdn_commit_history.?);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(hist_ref, 1);
            enc.setValue(GdnHistCommitParams{
                .qkv_dim = gdn_qkv_dim,
                .in_proj_stride = gdn_all_stride,
                .src0 = hist_src0,
                .src1 = hist_src1,
                .src2 = hist_src2,
            }, 2);
            enc.dispatchThreads(.{ .width = gdn_qkv_dim / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        enc.barrier();

        enc.setPipeline(self.p.gdn_norm_gate_sums);
        enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
        enc.setBuffer(self.proj_big_buf, 0, 1);
        enc.setRef(lw.linear.gdn_norm, 2);
        enc.setBuffer(self.act_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(GdnNormParams{
            .rows = rows,
            .nv = @intCast(c.gdn_v_heads),
            .dv = @intCast(c.gdn_v_dim),
            .in_proj_stride = gdn_all_stride,
            .z_offset = gdn_qkv_dim,
            .sums_stride = self.sums_stride,
            .eps = c.rms_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    if (use_qmv_fused_1) {
        self.dispatchQkOpt(enc, self.act_buf.view(0), lw.linear.out_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
    } else {
        self.dispatchQk(enc, self.act_buf.view(0), lw.linear.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
    }
    enc.barrier();
}

/// An LFM2 short-conv layer.
pub fn layerShortConv(self: *Model, f: *Fwd, enc: *mtl.Encoder, li: usize, lw: w_mod.LayerWeights) void {
    const c = f.c;
    const use_res_fusion = f.use_res_fusion;
    const rows = f.rows;
    const commit_immediately = f.commit_immediately;
    _ = li;
    const sc = lw.short_conv;
    const hist_ref = self.lfm_hist_buf.view(f.lfm_conv_idx * self.lfm_hist_stride);
    f.lfm_conv_idx += 1;

    self.dispatchQk(enc, self.normed_buf.view(0), sc.in_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
    enc.barrier();

    enc.setPipeline(self.p.lfm2_short_conv_sums);
    enc.setBuffer(self.proj_big_buf, 0, 0);
    enc.setRef(sc.in_bias orelse self.w.final_norm, 1);
    enc.setRef(sc.conv_weight, 2);
    enc.setRef(sc.conv_bias orelse self.w.final_norm, 3);
    enc.setRef(hist_ref, 4);
    enc.setBuffer(self.act_buf, 0, 5);
    enc.setBuffer(self.sums_buf, 0, 6);
    enc.setValue(LfmConvParams{
        .rows = rows,
        .hidden = @intCast(c.hidden_size),
        .l_cache = @intCast(c.conv_l_cache),
        .sums_stride = self.sums_stride,
        .has_in_bias = if (sc.in_bias != null) 1 else 0,
        .has_conv_bias = if (sc.conv_bias != null) 1 else 0,
        .commit_hist = if (commit_immediately) 1 else 0,
    }, 7);
    enc.dispatchGroups(.{ .width = c.hidden_size / 64, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    if (use_res_fusion and sc.out_bias == null) {
        self.dispatchQkOpt(enc, self.act_buf.view(0), sc.out_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
    } else {
        self.dispatchQk(enc, self.act_buf.view(0), sc.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
        if (sc.out_bias) |ob| {
            enc.barrier();
            enc.setPipeline(self.p.add_bias_bf16);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setRef(ob, 1);
            enc.setValue(AddBiasParams{ .rows = rows, .cols = @intCast(c.hidden_size) }, 2);
            enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
        }
        if (use_res_fusion and sc.out_bias != null) {
            // Fall through cleanly: we must add delta_buf to h_buf if use_res_fusion expects h_buf updated!
            // Handled below by forcing add_rms_norm_sums when sc.out_bias != null.
        }
    }
    enc.barrier();
}
