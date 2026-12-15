//! dual_rewind: rewindTo in their own module.
const owner_mod = @import("dual_rewind.zig");
const DualRewindEngine = owner_mod.DualRewindEngine;
const GdnRewindParams = owner_mod.GdnRewindParams;
const RewindPolicy = owner_mod.RewindPolicy;
const RewindReport = owner_mod.RewindReport;
const nowMs = owner_mod.nowMs;
const std = owner_mod.std;

pub const Methods = struct {
    pub fn rewindTo(
        self: *DualRewindEngine,
        target_pos: u32,
        policy: RewindPolicy,
        base_window: u32,
    ) !RewindReport {
        const m = self.m;
        const cur_pos = m.pos;
        const delta = cur_pos - target_pos;
        std.debug.assert(target_pos > 0 and target_pos < cur_pos and cur_pos <= self.tape_len);
        try @import("owner_lifecycle.zig").admitStaging(m);

        const t0 = nowMs();
        var rep = RewindReport{ .heads_total = self.n_lin * self.nv };

        const modes = self.head_mode_buf.slice(u32, self.n_lin * self.nv);
        const starts = self.head_start_buf.slice(u32, self.n_lin * self.nv);

        // Effective fp32 rounding unit for c_t-Inverse, and target error certificate for Certified mode
        const log_u: f64 = @log(@as(f64, 5.0e-7));
        const log_tol: f64 = @log(@as(f64, 5.0e-5)); // ~ -9.9035 (matches stationary r=2 fp32 bound u^(2/3))
        const log_ext_target: f64 = -11.5; // exp(-11.5) ~ 1.0e-5 extra margin when extending non-stationary heads
        const eff_window: u32 = switch (policy) {
            .dual_rewind_minimax, .dual_rewind_certified => @max(base_window, 2 * delta),
            else => base_window,
        };

        var total_steps: u64 = 0;

        for (0..self.n_lin) |li| {
            const dec_ptr: [*]const f32 = @ptrCast(@alignCast(self.tape_decay_buf.ptr + li * self.dec_layer_stride));

            for (0..self.nv) |h| {
                const idx = li * self.nv + h;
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
                        // ReplaySSM-style periodic anchor replay: load checkpoint S_{anchor_pos} and forward-replay [anchor_pos .. target_pos)
                        if (self.has_anchor and target_pos >= self.anchor_pos) {
                            modes[idx] = 3;
                            starts[idx] = self.anchor_pos;
                            head_steps = target_pos - self.anchor_pos;
                        } else {
                            modes[idx] = 1;
                            starts[idx] = 0;
                            head_steps = target_pos;
                        }
                        rep.heads_forward += 1;
                    },
                    .dual_rewind_fixed_w, .dual_rewind_minimax, .dual_rewind_certified => {
                        // Theorem 2 (Singularity-free!): log E_back = log(u) - sum_{t=P}^{T-1} log(alpha_t)
                        var log_err_back: f64 = log_u;
                        for (target_pos..cur_pos) |t| {
                            const alpha: f64 = @max(dec_ptr[t * self.nv + h], 1e-12);
                            log_err_back += -@log(alpha);
                        }

                        // Theorem 2 (Forward tail): walk backward from P-1 down to start_w, early-stopping at -14.0
                        var opt_start = target_pos;
                        var acc_log: f64 = 0.0;
                        while (opt_start > start_w) {
                            opt_start -= 1;
                            acc_log += @log(@max(dec_ptr[opt_start * self.nv + h], 1e-12));
                            if (acc_log <= -14.0) break; // exp(-14) < 8.3e-7 (below fp32 precision!)
                        }
                        const log_err_fwd: f64 = if (opt_start == 0) -100.0 else acc_log;

                        if (policy == .dual_rewind_certified) {
                            // Runtime error certificate handles non-stationary decay (kappa << 1: pre-remember / post-flush)!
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
                                // Non-stationary head detected! Both fixed paths exceed eps_tol.
                                // Adaptively extend ONLY this head backward until prod alpha_t <= eps_tol or t = 0 (bit-exact!).
                                while (opt_start > 0 and acc_log > log_ext_target) {
                                    opt_start -= 1;
                                    acc_log += @log(@max(dec_ptr[opt_start * self.nv + h], 1e-12));
                                }
                                modes[idx] = 1;
                                starts[idx] = opt_start;
                                head_steps = target_pos - opt_start;
                                rep.heads_forward += 1;
                                rep.heads_extended += 1;
                            }
                        } else {
                            if (log_err_back <= log_err_fwd) {
                                modes[idx] = 0; // Singularity-free Backward c_t-Inverse!
                                starts[idx] = 0;
                                head_steps = delta;
                                rep.heads_backward += 1;
                            } else {
                                modes[idx] = 1; // Exact Zero-Start Forward Tail-Replay!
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

        // Dispatch ONE single Metal command buffer across all linear layers!
        var cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(m.p.gdn_rewind_dual.?);

        const rp = GdnRewindParams{
            .nk = @intCast(self.nk),
            .nv = @intCast(self.nv),
            .cur_pos = cur_pos,
            .target_pos = target_pos,
        };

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

        // Exact 3-tap conv history restoration from tape_qkv [target_pos - 3, target_pos - 2, target_pos - 1]
        const qkv_row_bytes = self.qkv_dim * 2;
        for (0..self.n_lin) |li| {
            const dst = m.gdn_hist_buf.ptr + li * m.gdn_hist_stride;
            const src_base = self.tape_qkv_buf.ptr + li * self.qkv_layer_stride;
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

        // Zero-copy KV cache rewind!
        m.pos = target_pos;
        rep.rewind_ms = nowMs() - t0;
        return rep;
    }
};
