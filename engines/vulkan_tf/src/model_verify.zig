//! Speculative verify: the verify forward, committing kept rows, and replaying recurrent states.
const model = @import("model.zig");
const kops = @import("kernels_ops.zig");
const std = @import("std");
const Buffer = model.Buffer;
const BufferRef = model.BufferRef;
const Model = model.Model;
const align256 = model.align256;
const ceilDiv = model.ceilDiv;
const transferToComputeBarrier = model.transferToComputeBarrier;

pub fn forwardVerify(self: *Model, tokens: []const u32, out_argmax: []u32) !void {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > self.max_rows or out_argmax.len < tokens.len) return error.BatchTooLarge;
    if (@as(usize, self.pos) + tokens.len > self.max_context) return error.ContextLengthExceeded;

    const need_vbuf = @as(usize, tokens.len) * self.c.vocab_size * 4;
    if (self.verify_logits_buf == null or self.verify_logits_buf.?.len < need_vbuf) {
        self.verify_logits_buf = try self.allocDevScratch(need_vbuf);
    }

    try self.ensureVerifyRecurrentBufs(@intCast(tokens.len));
    _ = try self.forwardInternal(tokens, true, true, false);
    try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(out_argmax[0..tokens.len]));
}

pub fn commitVerified(self: *Model, kept_rows: []const u32, last_tokens: []const u32, out_taps: []BufferRef) !usize {
    const keep_len: u32 = @intCast(kept_rows.len);
    const has_gdn = self.gdn_state_buf.len > 0;
    const has_other_rec = self.mamba_ssm_state_buf.len > 0 or self.short_conv_state_buf.len > 0;
    const has_rec = has_gdn or has_other_rec;

    if (has_rec and kept_rows.len < last_tokens.len) {
        if (has_gdn and !has_other_rec and self.verify_gdn_qkv_buf != null and self.verify_snap_gdn_conv != null and self.verify_snap_gdn_state != null) {
            try self.replayGdnStateSingleCb(kept_rows);
            self.pos += keep_len;
        } else {
            try self.restoreRecurrentState();
            if (kept_rows.len > 0) {
                var accepted_toks: [128]u32 = undefined;
                const n_acc = @min(kept_rows.len, accepted_toks.len);
                for (0..n_acc) |i| accepted_toks[i] = last_tokens[kept_rows[i]];
                _ = try self.forwardInternal(accepted_toks[0..n_acc], false, false, true);
            }
        }
    } else {
        self.pos += keep_len;
    }
    return self.tapRefs(out_taps);
}

pub fn ensureSnapBuf(self: *Model, slot: *?Buffer, src: Buffer) !void {
    if (src.len == 0) return;
    if (slot.* == null or slot.*.?.len < src.len) {
        slot.* = try self.allocDevScratch(src.len);
    }
}

pub fn ensureVerifyRecurrentBufs(self: *Model, rows: u32) !void {
    try self.ensureSnapBuf(&self.verify_snap_gdn_conv, self.gdn_conv_buf);
    try self.ensureSnapBuf(&self.verify_snap_gdn_state, self.gdn_state_buf);
    try self.ensureSnapBuf(&self.verify_snap_mamba_conv, self.mamba_conv_state_buf);
    try self.ensureSnapBuf(&self.verify_snap_mamba_ssm, self.mamba_ssm_state_buf);
    try self.ensureSnapBuf(&self.verify_snap_sc, self.short_conv_state_buf);

    const n_lin = self.c.numLinearLayers();
    if (n_lin > 0 and (self.verify_gdn_qkv_buf == null or self.verify_gdn_max_rows < rows)) {
        const cap_r: u32 = @max(rows, 16);
        self.verify_gdn_qkv_stride = align256(@as(usize, cap_r) * self.c.gdnQkvDim() * 4);
        self.verify_gdn_ab_stride = align256(@as(usize, cap_r) * self.c.gdn_v_heads * 4);
        self.verify_gdn_qkv_buf = try self.allocDevScratch(n_lin * self.verify_gdn_qkv_stride);
        self.verify_gdn_a_buf = try self.allocDevScratch(n_lin * self.verify_gdn_ab_stride);
        self.verify_gdn_b_buf = try self.allocDevScratch(n_lin * self.verify_gdn_ab_stride);
        self.verify_gdn_max_rows = cap_r;
    }
}

pub fn replayGdnStateSingleCb(self: *Model, kept_rows: []const u32) !void {
    const c = self.c;
    const keep_len: u32 = @intCast(kept_rows.len);
    const qkv_dim: u32 = @intCast(c.gdnQkvDim());
    const nk: u32 = @intCast(c.gdn_k_heads);
    const nv: u32 = @intCast(c.gdn_v_heads);
    const dk: u32 = @intCast(c.gdn_k_dim);
    const dv: u32 = @intCast(c.gdn_v_dim);
    const gdn_val_bytes: usize = c.gdnValDim() * 4;

    var is_contig = true;
    for (kept_rows, 0..) |kr, idx| {
        if (kr != idx) {
            is_contig = false;
            break;
        }
    }

    const cb = self.ctx.beginCommandBuffer();
    cb.copyBuffer(self.gdn_conv_buf, 0, self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf.len);
    cb.copyBuffer(self.gdn_state_buf, 0, self.verify_snap_gdn_state.?, 0, self.gdn_state_buf.len);

    if (keep_len > 0) {
        transferToComputeBarrier(self.ctx, cb.handle);
        var enc = cb.beginCompute();
        const qkv_all = self.verify_gdn_qkv_buf.?;
        const a_all = self.verify_gdn_a_buf.?;
        const b_all = self.verify_gdn_b_buf.?;

        if (is_contig) {
            // Pass 1: run conv1d_silu in-place across all linear layers in parallel (zero intra-pass barriers).
            var li_lin: usize = 0;
            for (self.w.layers) |lw| {
                if (lw.kind != .linear) continue;
                const qkv_ref = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                const conv_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
                enc.setPipeline(self.p.gdn_conv1d_silu.?);
                enc.setRef(qkv_ref, 0);
                enc.setRef(conv_ref, 1);
                enc.setRef(lw.linear.conv_weight.ref, 2);
                enc.setRef(qkv_ref, 3);
                enc.setU32Pair(qkv_dim, keep_len, 4);
                enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                li_lin += 1;
            }
            enc.barrier();

            // Pass 2: run gdn_recurrence in parallel waves using disjoint slices of gdn_scan_out_buf.
            const wave_cap: usize = @max(@as(usize, 1), @as(usize, self.max_rows) / @as(usize, keep_len));
            const slot_bytes: usize = @as(usize, keep_len) * gdn_val_bytes;
            li_lin = 0;
            var in_wave: usize = 0;
            for (self.w.layers) |lw| {
                if (lw.kind != .linear) continue;
                if (in_wave >= wave_cap) {
                    enc.barrier();
                    in_wave = 0;
                }
                const qkv_ref = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                const a_ref = a_all.view(li_lin * self.verify_gdn_ab_stride);
                const b_ref = b_all.view(li_lin * self.verify_gdn_ab_stride);
                const state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
                const grp = kops.GdnRecurrenceParams{
                    .nk = nk,
                    .nv = nv,
                    .dk = dk,
                    .dv = dv,
                    .seq_len = keep_len,
                    .qkv_stride = 0,
                    .a_stride = 0,
                    .b_stride = 0,
                    .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                    .flags = 0,
                };
                enc.setPipeline(self.p.gdn_recurrence.?);
                enc.setRef(qkv_ref, 0);
                enc.setRef(a_ref, 1);
                enc.setRef(b_ref, 2);
                enc.setRef(lw.linear.a_log, 3);
                enc.setRef(lw.linear.dt_bias.ref, 4);
                enc.setRef(state_ref, 5);
                enc.setBuffer(self.gdn_scan_out_buf, in_wave * slot_bytes, 6);
                enc.setValue(grp, 7);
                enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                li_lin += 1;
                in_wave += 1;
            }
        } else {
            var li_lin: usize = 0;
            for (self.w.layers) |lw| {
                if (lw.kind != .linear) continue;
                const qkv_base = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                const a_base = a_all.view(li_lin * self.verify_gdn_ab_stride);
                const b_base = b_all.view(li_lin * self.verify_gdn_ab_stride);
                const conv_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
                const state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
                for (kept_rows) |kr| {
                    const qkv_row = qkv_base.at(@as(usize, kr) * @as(usize, qkv_dim) * 4);
                    const a_row = a_base.at(@as(usize, kr) * @as(usize, nv) * 4);
                    const b_row = b_base.at(@as(usize, kr) * @as(usize, nv) * 4);
                    enc.setPipeline(self.p.gdn_conv1d_silu.?);
                    enc.setRef(qkv_row, 0);
                    enc.setRef(conv_ref, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(self.gdn_qkv_conv_buf, 0, 3);
                    enc.setU32Pair(qkv_dim, 1, 4);
                    enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                    enc.barrier();

                    const grp = kops.GdnRecurrenceParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .seq_len = 1,
                        .qkv_stride = 0,
                        .a_stride = 0,
                        .b_stride = 0,
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    };
                    enc.setPipeline(self.p.gdn_recurrence.?);
                    enc.setBuffer(self.gdn_qkv_conv_buf, 0, 0);
                    enc.setRef(a_row, 1);
                    enc.setRef(b_row, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(state_ref, 5);
                    enc.setBuffer(self.gdn_scan_out_buf, 0, 6);
                    enc.setValue(grp, 7);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                    enc.barrier();
                }
                li_lin += 1;
            }
        }
        enc.end();
    }
    try cb.commit();
    try self.ctx.waitIdle();
}

pub fn restoreRecurrentState(self: *Model) !void {
    const cb = self.ctx.beginCommandBuffer();
    if (self.gdn_conv_buf.len > 0 and self.verify_snap_gdn_conv != null) cb.copyBuffer(self.gdn_conv_buf, 0, self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf.len);
    if (self.gdn_state_buf.len > 0 and self.verify_snap_gdn_state != null) cb.copyBuffer(self.gdn_state_buf, 0, self.verify_snap_gdn_state.?, 0, self.gdn_state_buf.len);
    if (self.mamba_conv_state_buf.len > 0 and self.verify_snap_mamba_conv != null) cb.copyBuffer(self.mamba_conv_state_buf, 0, self.verify_snap_mamba_conv.?, 0, self.mamba_conv_state_buf.len);
    if (self.mamba_ssm_state_buf.len > 0 and self.verify_snap_mamba_ssm != null) cb.copyBuffer(self.mamba_ssm_state_buf, 0, self.verify_snap_mamba_ssm.?, 0, self.mamba_ssm_state_buf.len);
    if (self.short_conv_state_buf.len > 0 and self.verify_snap_sc != null) cb.copyBuffer(self.short_conv_state_buf, 0, self.verify_snap_sc.?, 0, self.short_conv_state_buf.len);
    try cb.commit();
    try self.ctx.waitIdle();
}
