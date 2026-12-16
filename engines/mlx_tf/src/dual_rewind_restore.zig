//! dual_rewind: rewindTo planning and conv history restore.
const owner_mod = @import("dual_rewind.zig");
const DualRewindEngine = owner_mod.DualRewindEngine;
const Error = owner_mod.Error;
const GdnRewindParams = owner_mod.GdnRewindParams;
const RewindPolicy = owner_mod.RewindPolicy;
const RewindReport = owner_mod.RewindReport;
const nowMs = owner_mod.nowMs;
const std = owner_mod.std;

pub fn clampDecay(alpha_f: f32) f64 {
    if (!std.math.isFinite(alpha_f)) return 1e-12;
    return std.math.clamp(@as(f64, alpha_f), 1e-12, 1.0);
}

pub fn buildRewindParams(nk: usize, nv: usize, cur_pos: u32, target_pos: u32) Error!GdnRewindParams {
    const nk_u32 = std.math.cast(u32, nk) orelse return error.InvalidRewindConfig;
    const nv_u32 = std.math.cast(u32, nv) orelse return error.InvalidRewindConfig;
    if (nk_u32 == 0 or nv_u32 == 0) return error.InvalidRewindConfig;
    return .{ .nk = nk_u32, .nv = nv_u32, .cur_pos = cur_pos, .target_pos = target_pos };
}

pub fn planRewindHeads(
    n_lin: usize,
    nv: usize,
    cur_pos: u32,
    target_pos: u32,
    tape_len: u32,
    has_anchor: bool,
    anchor_pos: u32,
    policy: RewindPolicy,
    base_window: u32,
    decay_bytes: []const u8,
    dec_layer_stride: usize,
    modes: []u32,
    starts: []u32,
) Error!RewindReport {
    if (n_lin == 0 or nv == 0) return error.InvalidRewindConfig;
    if (target_pos == 0 or target_pos >= cur_pos or cur_pos > tape_len) return error.InvalidRewindRange;
    const total_heads = std.math.mul(usize, n_lin, nv) catch return error.InvalidRewindConfig;
    if (modes.len < total_heads or starts.len < total_heads) return error.BufferTooSmall;

    const row_bytes = std.math.mul(usize, nv, @sizeOf(f32)) catch return error.InvalidRewindConfig;
    const need_layer_bytes = std.math.mul(usize, @as(usize, cur_pos), row_bytes) catch return error.BufferTooSmall;
    if (dec_layer_stride < need_layer_bytes) return error.BufferTooSmall;
    const last_layer_off = std.math.mul(usize, n_lin - 1, dec_layer_stride) catch return error.BufferTooSmall;
    const need_decay_bytes = std.math.add(usize, last_layer_off, need_layer_bytes) catch return error.BufferTooSmall;
    if (decay_bytes.len < need_decay_bytes) return error.BufferTooSmall;

    const delta = cur_pos - target_pos;
    var rep = RewindReport{ .heads_total = total_heads };

    // Effective fp32 rounding unit for c_t-Inverse, and target error certificate for Certified mode.
    const log_u: f64 = @log(@as(f64, 5.0e-7));
    const log_tol: f64 = @log(@as(f64, 5.0e-5));
    const log_ext_target: f64 = -11.5;
    const eff_window: u32 = switch (policy) {
        .dual_rewind_minimax, .dual_rewind_certified => @max(base_window, delta *| 2),
        else => base_window,
    };

    var total_steps: u64 = 0;
    for (0..n_lin) |li| {
        const layer_off = li * dec_layer_stride;
        const dec_slice = decay_bytes[layer_off..][0..need_layer_bytes];
        for (0..nv) |h| {
            const idx = li * nv + h;
            const start_w: u32 = if (target_pos > eff_window) target_pos - eff_window else 0;
            var head_steps: u32 = 0;

            switch (policy) {
                .tail_replay_only => {
                    modes[idx] = 1;
                    starts[idx] = start_w;
                    head_steps = target_pos - start_w;
                    rep.heads_forward += 1;
                },
                .sm_inverse_only => {
                    modes[idx] = 2;
                    starts[idx] = 0;
                    head_steps = delta;
                    rep.heads_backward += 1;
                },
                .ct_inverse_only => {
                    modes[idx] = 0;
                    starts[idx] = 0;
                    head_steps = delta;
                    rep.heads_backward += 1;
                },
                .replay_ssm_tape => {
                    if (has_anchor and target_pos >= anchor_pos) {
                        modes[idx] = 3;
                        starts[idx] = anchor_pos;
                        head_steps = target_pos - anchor_pos;
                    } else {
                        modes[idx] = 1;
                        starts[idx] = 0;
                        head_steps = target_pos;
                    }
                    rep.heads_forward += 1;
                },
                .dual_rewind_fixed_w, .dual_rewind_minimax, .dual_rewind_certified => {
                    var log_err_back: f64 = log_u;
                    for (target_pos..cur_pos) |t| {
                        const off = (t * nv + h) * 4;
                        const alpha_f: f32 = @bitCast(std.mem.readInt(u32, dec_slice[off..][0..4], .little));
                        log_err_back += -@log(clampDecay(alpha_f));
                    }

                    var opt_start = target_pos;
                    var acc_log: f64 = 0.0;
                    while (opt_start > start_w) {
                        opt_start -= 1;
                        const off = (@as(usize, opt_start) * nv + h) * 4;
                        const alpha_f: f32 = @bitCast(std.mem.readInt(u32, dec_slice[off..][0..4], .little));
                        acc_log += @log(clampDecay(alpha_f));
                        if (acc_log <= -14.0) break;
                    }
                    const log_err_fwd: f64 = if (opt_start == 0) -100.0 else acc_log;

                    if (policy == .dual_rewind_certified) {
                        if (log_err_back <= log_err_fwd and log_err_back <= log_tol) {
                            modes[idx] = 0;
                            starts[idx] = 0;
                            head_steps = delta;
                            rep.heads_backward += 1;
                        } else if (log_err_fwd <= log_tol) {
                            modes[idx] = 1;
                            starts[idx] = opt_start;
                            head_steps = target_pos - opt_start;
                            rep.heads_forward += 1;
                        } else {
                            while (opt_start > 0 and acc_log > log_ext_target) {
                                opt_start -= 1;
                                const off = (@as(usize, opt_start) * nv + h) * 4;
                                const alpha_f: f32 = @bitCast(std.mem.readInt(u32, dec_slice[off..][0..4], .little));
                                acc_log += @log(clampDecay(alpha_f));
                            }
                            modes[idx] = 1;
                            starts[idx] = opt_start;
                            head_steps = target_pos - opt_start;
                            rep.heads_forward += 1;
                            rep.heads_extended += 1;
                        }
                    } else {
                        if (log_err_back <= log_err_fwd) {
                            modes[idx] = 0;
                            starts[idx] = 0;
                            head_steps = delta;
                            rep.heads_backward += 1;
                        } else {
                            modes[idx] = 1;
                            starts[idx] = opt_start;
                            head_steps = target_pos - opt_start;
                            rep.heads_forward += 1;
                        }
                    }
                },
            }
            total_steps += head_steps;
            if (head_steps > rep.max_steps) rep.max_steps = head_steps;
        }
    }
    rep.avg_steps = @as(f64, @floatFromInt(total_steps)) / @as(f64, @floatFromInt(rep.heads_total));
    return rep;
}

pub fn restoreConvHistory(
    n_lin: usize,
    qkv_dim: usize,
    target_pos: u32,
    tape_len: u32,
    tape_qkv: []const u8,
    qkv_layer_stride: usize,
    gdn_hist: []u8,
    hist_stride: usize,
) Error!void {
    if (n_lin == 0 or qkv_dim == 0) return error.InvalidRewindConfig;
    if (target_pos > tape_len) return error.InvalidRewindRange;
    const qkv_row_bytes = std.math.mul(usize, qkv_dim, 2) catch return error.InvalidRewindConfig;
    const hist_need = std.math.mul(usize, qkv_row_bytes, 3) catch return error.BufferTooSmall;
    if (hist_stride < hist_need) return error.BufferTooSmall;
    const tape_need = std.math.mul(usize, @as(usize, target_pos), qkv_row_bytes) catch return error.BufferTooSmall;
    if (qkv_layer_stride < tape_need) return error.BufferTooSmall;
    const last_hist_off = std.math.mul(usize, n_lin - 1, hist_stride) catch return error.BufferTooSmall;
    if (gdn_hist.len < (std.math.add(usize, last_hist_off, hist_need) catch return error.BufferTooSmall)) {
        return error.BufferTooSmall;
    }
    const last_tape_off = std.math.mul(usize, n_lin - 1, qkv_layer_stride) catch return error.BufferTooSmall;
    if (tape_qkv.len < (std.math.add(usize, last_tape_off, tape_need) catch return error.BufferTooSmall)) {
        return error.BufferTooSmall;
    }

    for (0..n_lin) |li| {
        const dst = gdn_hist[li * hist_stride ..][0..hist_need];
        const src_base = tape_qkv[li * qkv_layer_stride ..][0..tape_need];
        for (0..3) |slot| {
            const back = 3 - slot;
            if (target_pos >= back) {
                const t: usize = target_pos - back;
                @memcpy(dst[slot * qkv_row_bytes ..][0..qkv_row_bytes], src_base[t * qkv_row_bytes ..][0..qkv_row_bytes]);
            } else {
                @memset(dst[slot * qkv_row_bytes ..][0..qkv_row_bytes], 0);
            }
        }
    }
}

pub const Methods = struct {
    pub fn rewindTo(
        self: *DualRewindEngine,
        target_pos: u32,
        policy: RewindPolicy,
        base_window: u32,
    ) !RewindReport {
        const m = self.m;
        const cur_pos = m.pos;
        const pipe = m.p.gdn_rewind_dual orelse return error.MissingRewindPipeline;
        if (self.tape_len > self.max_tape) return error.TapeOverflow;
        try @import("owner_lifecycle.zig").admitStaging(m);

        const t0 = nowMs();
        const rp = try buildRewindParams(self.nk, self.nv, cur_pos, target_pos);
        const total_heads = std.math.mul(usize, self.n_lin, self.nv) catch return error.InvalidRewindConfig;
        const head_bytes = std.math.mul(usize, total_heads, @sizeOf(u32)) catch return error.BufferTooSmall;
        if (self.head_mode_buf.len < head_bytes or self.head_start_buf.len < head_bytes) return error.BufferTooSmall;
        const modes = self.head_mode_buf.slice(u32, total_heads);
        const starts = self.head_start_buf.slice(u32, total_heads);

        var rep = try planRewindHeads(
            self.n_lin,
            self.nv,
            cur_pos,
            target_pos,
            self.tape_len,
            self.has_anchor,
            self.anchor_pos,
            policy,
            base_window,
            self.tape_decay_buf.ptr[0..self.tape_decay_buf.len],
            self.dec_layer_stride,
            modes,
            starts,
        );

        var cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);

        for (0..self.n_lin) |li| {
            enc.setBuffer(self.tape_k_buf, li * self.k_layer_stride, 0);
            enc.setBuffer(self.tape_v_buf, li * self.v_layer_stride, 1);
            enc.setBuffer(self.tape_decay_buf, li * self.dec_layer_stride, 2);
            enc.setBuffer(self.tape_mix_buf, li * self.mix_layer_stride, 3);
            enc.setBuffer(self.tape_corr_buf, li * self.corr_layer_stride, 4);
            enc.setBuffer(self.head_mode_buf, li * self.nv * 4, 5);
            enc.setBuffer(self.head_start_buf, li * self.nv * 4, 6);
            enc.setBuffer(self.anchor_state_buf, li * m.gdn_state_stride, 7);
            enc.setBuffer(m.gdn_state_buf, li * m.gdn_state_stride, 8);
            enc.setValue(rp, 9);
            enc.dispatchGroups(.{ .width = 1, .height = 32, .depth = self.nv }, .{ .width = 32, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        try m.ctx.waitIdle();

        try restoreConvHistory(
            self.n_lin,
            self.qkv_dim,
            target_pos,
            self.tape_len,
            self.tape_qkv_buf.ptr[0..self.tape_qkv_buf.len],
            self.qkv_layer_stride,
            m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len],
            m.gdn_hist_stride,
        );

        m.pos = target_pos;
        rep.rewind_ms = nowMs() - t0;
        return rep;
    }
};

test "dual_rewind_restore: non-finite and >1.0 decays cannot spoof backward inverse error" {
    const a = std.testing.allocator;
    const n_lin: usize = 1;
    const nv: usize = 2;
    const tape_len: u32 = 16;
    const dec_stride: usize = @as(usize, tape_len) * nv * 4;
    const dec_buf = try a.alloc(u8, n_lin * dec_stride);
    defer a.free(dec_buf);

    for (0..tape_len) |t| {
        const h0: f32 = if (t == 12) std.math.inf(f32) else 0.999;
        const h1: f32 = if (t == 12) 1e10 else if (t == 13) 0.001 else 0.999;
        std.mem.writeInt(u32, dec_buf[(t * nv + 0) * 4 ..][0..4], @bitCast(h0), .little);
        std.mem.writeInt(u32, dec_buf[(t * nv + 1) * 4 ..][0..4], @bitCast(h1), .little);
    }

    var modes: [2]u32 = undefined;
    var starts: [2]u32 = undefined;
    const rep_cert = try planRewindHeads(n_lin, nv, 14, 12, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts);
    try std.testing.expectEqual(@as(usize, 0), rep_cert.heads_backward);
    try std.testing.expectEqual(@as(usize, 2), rep_cert.heads_forward);
    try std.testing.expectEqual(@as(u32, 1), modes[0]);
    try std.testing.expectEqual(@as(u32, 1), modes[1]);
    try std.testing.expect(std.math.isFinite(rep_cert.avg_steps));

    for ([_]RewindPolicy{ .dual_rewind_minimax, .dual_rewind_fixed_w }) |pol| {
        const rep = try planRewindHeads(n_lin, nv, 14, 12, tape_len, false, 0, pol, 2, dec_buf, dec_stride, &modes, &starts);
        try std.testing.expectEqual(@as(u32, 1), modes[0]);
        try std.testing.expect(std.math.isFinite(rep.avg_steps));
    }

    // Valid contractive decays remain bit-identical to @max(alpha_f, 1e-12), while non-finite and >1 clamp safely.
    for ([_]f32{ 0.0, 1e-15, 1e-12, 0.05, 0.5, 0.999, 1.0 }) |v| {
        try std.testing.expectEqual(@as(f64, @max(@as(f64, v), 1e-12)), clampDecay(v));
    }
    try std.testing.expectEqual(@as(f64, 1e-12), clampDecay(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f64, 1e-12), clampDecay(std.math.inf(f32)));
    try std.testing.expectEqual(@as(f64, 1e-12), clampDecay(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(f64, 1.0), clampDecay(2.5));

    // buildRewindParams rejects zero or u32-overflowing nk/nv before any Metal encoder is opened.
    try std.testing.expectError(error.InvalidRewindConfig, buildRewindParams(0, 8, 14, 12));
    try std.testing.expectError(error.InvalidRewindConfig, buildRewindParams(8, 0, 14, 12));
    if (@bitSizeOf(usize) > 32) {
        const big: usize = @as(usize, std.math.maxInt(u32)) + 1;
        try std.testing.expectError(error.InvalidRewindConfig, buildRewindParams(big, 8, 14, 12));
        try std.testing.expectError(error.InvalidRewindConfig, buildRewindParams(8, big, 14, 12));
    }
    const ok_rp = try buildRewindParams(128, 32, 14, 12);
    try std.testing.expectEqual(@as(u32, 128), ok_rp.nk);
    try std.testing.expectEqual(@as(u32, 32), ok_rp.nv);
}
