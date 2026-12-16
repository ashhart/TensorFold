//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const zs = @import("cuda_zero_slice.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;

const dims = wt.dims;
const experts_n = wt.experts_n;

/// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, prequantized: bool, planned: bool) !void {
    const s = self.s;
    if (native.exl3) |*el| {
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        var handled = false;
        if (comptime @hasDecl(cuda, "thor_exl3_prefill")) {
            if (n >= cuda.thor_exl3_prefill.Prefill.minMoeRows() and s.exl3_moe_pf != 0) {
                if (self.k.thor_exl3_prefill) |*pf| {
                    if (cuda.thor_exl3_prefill.Prefill.supportsMoe(el.layer, n)) {
                        const y16 = @import("cuda_thor_pass.zig").wantsY16Exl3(self, native.world, n);
                        try pf.runMoe(self.stream, self.k.router, plan, el.layer, s.mixed, dims, picks, n, s.slots, el.layer.experts, s.y, s.exl3_moe_pf, y16);
                        if (y16) self.y16 = true;
                        handled = true;
                    }
                }
            }
        }
        if (!handled) {
            const ek = if (self.k.exl3_experts) |*ex| ex else return error.UnsupportedQuantization;
            if (s.exl3_moe == 0 or s.exl3_moe_rows == 0) return error.Exl3Scratch;
            var r0: usize = 0;
            while (r0 < n) {
                const take = @min(s.exl3_moe_rows, n - r0);
                const fused_sc = try cuda.exl3_experts.fusedScratch(s.exl3_moe, el.layer, take, s.slots);
                const x_chunk = s.mixed + r0 * dims * 2;
                const p_chunk = picks + r0 * s.slots * 4;
                const y_chunk = s.y + r0 * s.slots * dims * 4;
                const tile_sz: usize = if (take >= 64 and el.layer.codebook == .mul1) 32 else 16;
                try ek.runWith(self.stream, el.layer, x_chunk, dims, .bf16, p_chunk, 0, take, 0, fused_sc, y_chunk, .{
                    .router = &self.k.router,
                    .plan = plan,
                    .tile = tile_sz,
                });
                r0 += take;
            }
        }
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    if (native.tfq5) |*tl| {
        const tk = if (self.k.tfq5) |*t| t else return error.UnsupportedQuantization;
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, .swiglu_plain, false, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    if (native.tfq3) |*tl| {
        const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    const owned = &native.experts;
    // the rank's experts and one skip id past them (the shared slot at world 1; every other rank's pick at --tp)
    const e = owned.count + 1;
    const skip: i32 = @intCast(owned.count);
    const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
    const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
    if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
    const side = try shared.fork(self, native, n);
    // Dual-resident 3.25-bpw Had-64 QTIP LUT4 decode MoE (`n <= TF_THOR_QTIP_MAX_N`, default 64).
    // Keeps prefill (`n > max_n`) 100% on TensorFold's `1,032 TF` tcgen05 NVFP4 W4A4 path!
    if (comptime @hasDecl(cuda, "thor_qtip")) {
        if (native.qtip) |*ql| {
            const max_n = cuda.thor_qtip.maxNFromEnv();
            if (native.world == 1 and n <= max_n and s.slots >= 2) {
                try cuda.thor_qtip.runLayer(self.stream, self.k.router, plan, ql, s.mixed, picks, s.y, n, s.slots);
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
                return;
            }
        }
    }
    const shared_split = @import("cuda_shared_split.zig");
    const prompt_side: ?shared_split.PromptSide = if (side == null and owned.format == .nvfp4 and self.k.thor != null)
        try shared_split.forkPrompt(self, native, n)
    else
        null;
    var prompt_side_joined = false;
    var sh_already_ran = false;
    errdefer if (prompt_side) |ps| if (!prompt_side_joined) {
        self.stream.wait(ps.side.join) catch {};
    };
    switch (owned.format) {
        .nvfp4 => {
            const view = owned.view();
            const use_w4 = if (self.k.thor) |*th| th.takesW4A4(view, n, s.slots) else false;
            const use_exp = !use_w4 and (if (self.k.thor) |*th| th.takesExp(view, n) else false);
            const use_b36 = !use_w4 and !use_exp and (if (self.k.thor) |*th| th.takesB36_32(view, n) else false);
            if (use_w4 or use_exp) {
                const pt = if (use_w4) self.k.thor.?.w4_tile else self.k.thor.?.exp_tile;
                if (!planned) try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                const items = cuda.grouped.maxItems(pairs, e, pt);
                const use_v13 = use_w4 and self.k.thor.?.hasW4A4V13();
                const use_v12 = use_w4 and self.k.thor.?.hasW4A4V12();
                const fused_sum = use_w4 and self.k.thor.?.hasW4A4Sum() and
                    @import("cuda_thor_pass.zig").wantsMoeFusedSum(self, native.world, n, pt, view);
                if (fused_sum) {
                    const thor_pass = @import("cuda_thor_pass.zig");
                    const moe_bf16 = use_v12 and thor_pass.wantsMoeFusedSumBf16For(self, n);
                    const skip_memset = use_v12 and thor_pass.skipsMoeFusedSumMemset(self, n);
                    if (!skip_memset) {
                        const clear_bytes = n * dims * (if (moe_bf16) @as(usize, 2) else 4);
                        try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, clear_bytes, self.stream.handle), "cuMemsetD8Async");
                    }
                    const thor_hc_mod = @import("cuda_thor_hc.zig");
                    const v18_det_active = use_v12 and moe_bf16 and thor_pass.wantsMoeFusedSumV18Det(self);
                    const v17_pair_active = !v18_det_active and use_v12 and moe_bf16 and thor_pass.wantsMoeFusedSumL2PairV17(self);
                    const mf_layer: ?usize = if (comptime @hasField(@TypeOf(self.*), "moe_fold_hc_layer")) self.moe_fold_hc_layer else null;
                    // V19 Combiner Hook #3 (`TF_THOR_V19_MOE_FOLD_COLS=1`, default OFF):
                    // Keeps optimal C=4 (`tile_cols=512`) and B=1/B=2 (<=16 MiB L2) across BOTH `V18_MOE_S2_DET` (`v4f32`/`v4f16`)
                    // AND `V17_L2_MOE_PAIR` (`f16`/`f32`) with full CUDA Graph capture (`l2det_graphs`) and ZERO `Y_sum` DRAM writes!
                    if (mf_layer != null and thor_hc_mod.v19MoeFoldColsWanted() and (n & 127) == 0 and side == null and native.world == 1 and (v18_det_active or v17_pair_active)) {
                        const th_exp = &self.k.thor.?;
                        const cg_outer_ok = if (v18_det_active) !th_exp.v18_s2_cg_outer else !th_exp.v17_l2_moe_cg_outer;
                        const fold_fmt_opt: ?thor_hc_mod.MoeFoldFmt = if (v18_det_active)
                            (if (th_exp.v18_s2_mode == .v4f16) .f16 else .f32)
                        else switch (th_exp.v17_l2_moe_mode) {
                            .f16 => .f16,
                            .f32 => .f32,
                            else => null,
                        };
                        if (cg_outer_ok and fold_fmt_opt != null) {
                            const fold_fmt = fold_fmt_opt.?;
                            const req_b = thor_hc_mod.v18MoeFoldHcBandsWanted();
                            const elem_b: usize = if (v18_det_active) th_exp.v18_s2_mode.elemBytes() else th_exp.v17_l2_moe_mode.elemBytes();
                            const base_pl = if (v18_det_active)
                                cuda.thor_experts.Thor.s2DetV18Plan(n, view.dims, th_exp.v18_s2_mode, th_exp.v18_s2_tile_mb, th_exp.v18_s2_bands, th_exp.v18_s2_cg)
                            else
                                cuda.thor_experts.Thor.l2PairV17Plan(n, view.dims, th_exp.v17_l2_moe_mode, th_exp.v17_l2_moe_bands, th_exp.v17_l2_moe_cg);
                            const tile_cols = base_pl.cg_cols;
                            const cols_ok = tile_cols >= 256 and (tile_cols & 255) == 0 and (8 % (tile_cols >> 8)) == 0;
                            const bands_v19: ?usize = if (cols_ok)
                                cuda.thor_experts.Thor.moeFoldHcBands(n, view.dims, tile_cols, elem_b, req_b, base_pl.bands)
                            else
                                null;
                            if (bands_v19) |mf_bands| {
                                if (cuda.thor_experts.Thor.equalBandRows128(n, mf_bands)) {
                                    const th_hc_opt = self.k.thor_hc;
                                    const k_ok = if (th_hc_opt) |th_hc| th_hc.hasV19MoeFoldCols(fold_fmt) else false;
                                    var sh_ok = (prompt_side != null and prompt_side.?.sh_bf16);
                                    if (k_ok and !sh_ok and prompt_side == null and thor_pass.wantsSharedBf16(self, self.stream, native.world, n)) {
                                        try shared_split.run(self, native, n);
                                        sh_already_ran = true;
                                        sh_ok = self.shared_direct and th_hc_opt.?.peekSharedBf16();
                                    }
                                    if (k_ok and sh_ok) {
                                        if (thor_pass.prepareMoeFoldHc(self, mf_layer.?, n)) |mf_plan| {
                                            const max_b_rows = (n + mf_bands - 1) / mf_bands;
                                            const rinv_off = std.mem.alignForward(
                                                usize,
                                                thor_hc_mod.down_tile_bytes + thor_hc_mod.up_tile_bytes + thor_hc_mod.actBytes(mf_plan.th.v19_hc_strip),
                                                256,
                                            );
                                            const rinv_fits = rinv_off + max_b_rows * wt.streams * 4 <= s.cap * wt.wide * 2;
                                            if (rinv_fits) {
                                                const rinv_band: u64 = s.hc_up + rinv_off;
                                                var nx_wd: u64 = 0;
                                                var nx_wu: u64 = 0;
                                                if (mf_plan.next) |nx| {
                                                    const rw = try mf_plan.th.preResolveWeights(self.stream, nx.down, nx.up, nx.hc_w.n_down, s.hc_up);
                                                    nx_wd = rw.wd;
                                                    nx_wu = rw.wu;
                                                }
                                                const pss_n_val = @import("cuda_batch.zig").pss_n;
                                                const key_words = [_]u64{
                                                    0x5631_3943_4F4C_5331,
                                                    s.h,
                                                    s.pss,
                                                    rinv_band,
                                                    s.inj,
                                                    s.shared_out,
                                                    s.mixed,
                                                    s.xsm,
                                                    s.hc_up,
                                                    @as(u64, @intFromEnum(fold_fmt)),
                                                    @as(u64, mf_plan.th.v19_hc_strip),
                                                    @as(u64, mf_plan.th.v19_hc_fast_sigmoid) | (@as(u64, @intFromBool(mf_plan.th.v19_hc_bar_ticks)) << 8),
                                                    if (mf_plan.next) |nx| nx.hc_w.scale.ptr else 0,
                                                    nx_wd,
                                                    nx_wu,
                                                    if (mf_plan.next) |nx| @as(u64, nx.hc_w.n_down) else 0,
                                                    if (mf_plan.next) |nx| nx.inj_out else 0,
                                                    if (mf_plan.next) |nx| nx.qa.qout.out_q else 0,
                                                    if (mf_plan.next) |nx| nx.qa.qout.out_sf else 0,
                                                    if (mf_plan.next) |nx| @as(u64, @intFromEnum(nx.qa.qout.mode)) else 0,
                                                };
                                                const key_bytes = std.mem.sliceAsBytes(&key_words);
                                                const ext_h0 = std.hash.Wyhash.hash(0x9E37_79B9_7F4A_7C15, key_bytes) | 1;
                                                const ext_h1 = std.hash.Wyhash.hash(0xBF58_476D_1CE4_E5B9, key_bytes) | 1;

                                                const CbCtxV19 = struct {
                                                    th_hc: thor_hc_mod.ThorHc,
                                                    mf_plan: thor_pass.MoeFoldHcPlan,
                                                    h: u64,
                                                    pss: u64,
                                                    rinv_band: u64,
                                                    inj: u64,
                                                    wts: u64,
                                                    sh: u64,
                                                    mixed: u64,
                                                    xsm: u64,
                                                    hc_up: u64,
                                                    is_v18_det: bool,
                                                    fmt: thor_hc_mod.MoeFoldFmt,
                                                    do_disc: bool,
                                                };
                                                var cb_ctx: CbCtxV19 = .{
                                                    .th_hc = mf_plan.th,
                                                    .mf_plan = mf_plan,
                                                    .h = s.h,
                                                    .pss = s.pss,
                                                    .rinv_band = rinv_band,
                                                    .inj = s.inj,
                                                    .wts = s.wts,
                                                    .sh = s.shared_out,
                                                    .mixed = s.mixed,
                                                    .xsm = s.xsm,
                                                    .hc_up = s.hc_up,
                                                    .is_v18_det = v18_det_active,
                                                    .fmt = fold_fmt,
                                                    .do_disc = if (v18_det_active) th_exp.v18_s2_discard else th_exp.v17_l2_discard,
                                                };
                                                const onReadyV19 = struct {
                                                    fn call(c: *CbCtxV19, desc: cuda.thor_experts.Thor.V18BandReadyDesc) anyerror!bool {
                                                        const inv_scale: f32 = if (c.is_v18_det) blk_sc: {
                                                            const eff_sh: u5 = if (desc.q_shift > 0) desc.q_shift else desc.mode.defaultShift();
                                                            break :blk_sc 1.0 / @as(f32, @floatFromInt(@as(u32, 1) << eff_sh));
                                                        } else 1.0;
                                                        const do_zero = !desc.is_final_epoch;
                                                        const do_discard = desc.is_final_epoch and c.do_disc;
                                                        const pss_arg: u64 = if (c.mf_plan.next != null) c.pss else (c.pss + desc.row_lo * pss_n_val * 4);
                                                        const rinv_arg: u64 = if (c.mf_plan.next != null) c.rinv_band else 0;
                                                        try c.th_hc.writebackMoeFoldColsV19(
                                                            desc.stream,
                                                            c.fmt,
                                                            c.h,
                                                            pss_arg,
                                                            rinv_arg,
                                                            c.inj,
                                                            desc.scratch_ptr,
                                                            inv_scale,
                                                            c.wts,
                                                            c.sh,
                                                            desc.row_lo,
                                                            desc.band_rows,
                                                            desc.col_lo,
                                                            desc.tile_cols,
                                                            do_zero,
                                                            do_discard,
                                                        );
                                                        if (desc.band_complete) {
                                                            if (c.mf_plan.next) |nx| {
                                                                try c.th_hc.runBandReadoutFromHRinvV19(
                                                                    desc.stream,
                                                                    c.h,
                                                                    c.rinv_band,
                                                                    nx.hc_w.scale.ptr,
                                                                    nx.down,
                                                                    nx.up,
                                                                    nx.hc_w.n_down,
                                                                    nx.inj_out,
                                                                    c.mixed,
                                                                    c.xsm,
                                                                    nx.qa.qout,
                                                                    desc.row_lo,
                                                                    desc.band_rows,
                                                                    c.hc_up,
                                                                );
                                                            }
                                                        }
                                                        return true;
                                                    }
                                                }.call;
                                                const sh_ev: ?cuda.Event = if (!sh_already_ran) (if (prompt_side) |ps| ps.side.join else null) else null;
                                                try th_exp.runW4A4SumV12ModeWithConsumerV19Cols(
                                                    self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots,
                                                    items, skip, prequantized, mf_bands, sh_ev, ext_h0, ext_h1, &cb_ctx, onReadyV19,
                                                );
                                                thor_pass.finishMoeFoldHcPrequant(self, mf_plan, n);
                                                prompt_side_joined = true;
                                                self.pending = null;
                                                self.pending_f32 = false;
                                                self.pending_moe_bf16 = false;
                                                self.shared_direct = false;
                                                self.y16 = false;
                                                thor_pass.setSharedBf16(self, false);
                                                self.moe_fold_hc_wb_done = true;
                                                self.moe_fold_hc_next_readout_done = (mf_plan.next != null);
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (mf_layer != null and thor_hc_mod.v18MoeFoldHcWanted() and side == null and native.world == 1 and (v18_det_active or v17_pair_active)) {
                        const th_exp = &self.k.thor.?;
                        const v17_direct_fmt: ?thor_hc_mod.MoeFoldFmt = if (v17_pair_active) switch (th_exp.v17_l2_moe_mode) {
                            .f16 => .f16,
                            .f32 => .f32,
                            else => null,
                        } else null;
                        const req_b = thor_hc_mod.v18MoeFoldHcBandsWanted();
                        const bands_opt: ?usize = if (v18_det_active) blk_b: {
                            const base_pl = cuda.thor_experts.Thor.s2DetV18Plan(n, view.dims, th_exp.v18_s2_mode, th_exp.v18_s2_tile_mb, th_exp.v18_s2_bands, th_exp.v18_s2_cg);
                            break :blk_b cuda.thor_experts.Thor.moeFoldHcBands(n, view.dims, base_pl.cg_cols, th_exp.v18_s2_mode.elemBytes(), req_b, base_pl.bands);
                        } else if (v17_direct_fmt != null) blk_b: {
                            break :blk_b cuda.thor_experts.Thor.moeFoldHcBands(n, view.dims, view.dims, th_exp.v17_l2_moe_mode.elemBytes(), req_b, 1);
                        } else null;
                        if (bands_opt) |mf_bands| {
                            const th_hc_opt = self.k.thor_hc;
                            const k_ok = if (th_hc_opt) |th_hc| (if (v18_det_active) th_hc.hasWbMoeSumBf16() else th_hc.hasV18MoeFold(v17_direct_fmt.?)) else false;
                            var sh_ok = (prompt_side != null and prompt_side.?.sh_bf16);
                            if (k_ok and !sh_ok and prompt_side == null and thor_pass.wantsSharedBf16(self, self.stream, native.world, n)) {
                                try shared_split.run(self, native, n);
                                sh_already_ran = true;
                                sh_ok = self.shared_direct and th_hc_opt.?.peekSharedBf16();
                            }
                            if (k_ok and sh_ok) {
                                if (thor_pass.prepareMoeFoldHc(self, mf_layer.?, n)) |mf_plan| {
                                    const pss_n_val = @import("cuda_batch.zig").pss_n;
                                    const CbCtx = struct {
                                        th_hc: thor_hc_mod.ThorHc,
                                        th_exp: *const cuda.thor_experts.Thor,
                                        mf_plan: thor_pass.MoeFoldHcPlan,
                                        h: u64,
                                        pss: u64,
                                        inj: u64,
                                        wts: u64,
                                        sh: u64,
                                        mixed: u64,
                                        xsm: u64,
                                        hc_up: u64,
                                        slots: usize,
                                        sh_wait: ?cuda.Event,
                                        sh_waited: bool,
                                        is_v18_det: bool,
                                        v17_fmt: thor_hc_mod.MoeFoldFmt,
                                        v17_discard: bool,
                                        v18_discard: bool,
                                    };
                                    var cb_ctx: CbCtx = .{
                                        .th_hc = mf_plan.th,
                                        .th_exp = th_exp,
                                        .mf_plan = mf_plan,
                                        .h = s.h,
                                        .pss = s.pss,
                                        .inj = s.inj,
                                        .wts = s.wts,
                                        .sh = s.shared_out,
                                        .mixed = s.mixed,
                                        .xsm = s.xsm,
                                        .hc_up = s.hc_up,
                                        .slots = s.slots,
                                        .sh_wait = if (prompt_side) |ps| ps.side.join else null,
                                        .sh_waited = sh_already_ran or prompt_side == null,
                                        .is_v18_det = v18_det_active,
                                        .v17_fmt = v17_direct_fmt orelse .f16,
                                        .v17_discard = th_exp.v17_l2_discard,
                                        .v18_discard = th_exp.v18_s2_discard,
                                    };
                                    const onReady = struct {
                                        fn call(c: *CbCtx, desc: cuda.thor_experts.Thor.V18BandReadyDesc) anyerror!bool {
                                            if (c.is_v18_det) {
                                                try c.th_exp.launchV18DetFoldEpoch(desc, c.wts, c.slots, !desc.is_final_epoch, c.v18_discard, true);
                                                if (!desc.band_complete) return true;
                                                if (!c.sh_waited) {
                                                    if (c.sh_wait) |ev| try desc.stream.wait(ev);
                                                    c.sh_waited = true;
                                                }
                                                if (c.mf_plan.next) |nx| {
                                                    try c.th_hc.runBandMoeSumBf16AndReadoutV18(
                                                        desc.stream, c.h, nx.hc_w.scale.ptr, nx.down, nx.up, nx.hc_w.n_down,
                                                        c.inj, desc.out_sum_bf16, c.wts, c.sh, nx.inj_out, c.mixed, c.xsm,
                                                        nx.qa.qout, desc.row_lo, desc.band_rows, c.hc_up,
                                                    );
                                                } else {
                                                    try c.th_hc.writebackMoeSumMode(
                                                        desc.stream,
                                                        c.h + desc.row_lo * wt.wide * 2,
                                                        c.pss + desc.row_lo * pss_n_val * 4,
                                                        c.inj + desc.row_lo * wt.streams * 2,
                                                        desc.out_sum_bf16 + desc.row_lo * dims * 2,
                                                        c.wts + desc.row_lo * c.slots * 4,
                                                        c.sh + desc.row_lo * dims * 2,
                                                        desc.band_rows,
                                                        true,
                                                        true,
                                                    );
                                                }
                                                return true;
                                            }
                                            if (!c.sh_waited) {
                                                if (c.sh_wait) |ev| try desc.stream.wait(ev);
                                                c.sh_waited = true;
                                            }
                                            const do_zero = desc.band_idx + 1 < desc.bands;
                                            const do_discard = (!do_zero) and c.v17_discard;
                                            if (c.mf_plan.next) |nx| {
                                                try c.th_hc.runBandFoldAndReadoutV18(
                                                    desc.stream, c.v17_fmt, c.h, nx.hc_w.scale.ptr, nx.down, nx.up, nx.hc_w.n_down,
                                                    c.inj, desc.scratch_ptr, 1.0, c.wts, c.sh, nx.inj_out, c.mixed, c.xsm,
                                                    nx.qa.qout, desc.row_lo, desc.band_rows, do_zero, do_discard, c.hc_up,
                                                );
                                            } else {
                                                try c.th_hc.writebackMoeFoldV18(
                                                    desc.stream, c.v17_fmt, c.h, c.pss, c.inj, desc.scratch_ptr, 1.0,
                                                    c.wts, c.sh, desc.row_lo, desc.band_rows, do_zero, do_discard,
                                                );
                                            }
                                            return true;
                                        }
                                    }.call;
                                    try th_exp.runW4A4SumV12ModeWithConsumer(
                                        self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots,
                                        items, skip, prequantized, mf_bands, &cb_ctx, onReady,
                                    );
                                    if (!cb_ctx.sh_waited) {
                                        if (cb_ctx.sh_wait) |ev| try self.stream.wait(ev);
                                        cb_ctx.sh_waited = true;
                                    }
                                    thor_pass.finishMoeFoldHcPrequant(self, mf_plan, n);
                                    prompt_side_joined = true;
                                    self.pending = null;
                                    self.pending_f32 = false;
                                    self.pending_moe_bf16 = false;
                                    self.shared_direct = false;
                                    self.y16 = false;
                                    thor_pass.setSharedBf16(self, false);
                                    self.moe_fold_hc_wb_done = true;
                                    self.moe_fold_hc_next_readout_done = (mf_plan.next != null);
                                    return;
                                }
                            }
                        }
                    }
                    const fold_shared = use_v12 and moe_bf16 and (thor_pass.wantsMoeFusedSumV18Det(self) or thor_pass.wantsMoeFusedSumL2PairV17(self)) and
                        prompt_side != null and prompt_side.?.sh_bf16 and shared_split.v17DeferFoldEnabled();
                    if (fold_shared) {
                        try self.k.thor.?.runW4A4SumV12ModeFold(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip, prequantized, moe_bf16, s.shared_out, prompt_side.?.side.join);
                        prompt_side_joined = true;
                        self.shared_direct = false;
                        thor_pass.setSharedBf16(self, false);
                    } else if (use_v12) {
                        try self.k.thor.?.runW4A4SumV12Mode(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip, prequantized, moe_bf16);
                    } else {
                        try self.k.thor.?.runW4A4Sum(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip);
                    }
                    self.pending_f32 = true;
                    self.pending_moe_bf16 = moe_bf16;
                    self.y16 = false;
                } else {
                    const y16 = @import("cuda_thor_pass.zig").wantsY16(self, native.world, n, pt, view);
                    if (use_w4) {
                        if (use_v13 and y16) {
                            try self.k.thor.?.runW4A4Y16V13(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                        } else if (use_v12 and y16 and self.k.thor.?.hasW4A4Y16V12()) {
                            try self.k.thor.?.runW4A4Y16V12(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                        } else {
                            try self.k.thor.?.runW4A4(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, y16);
                        }
                    } else {
                        try self.k.thor.?.runExp(self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, view, plan, s.moe_act, items, skip, false);
                        try self.k.thor.?.runExp(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip, y16);
                    }
                    if (y16) self.y16 = true;
                }
            } else {
                const pt: usize = if (use_b36) 32 else nvfp4_tile.size(self.k, n);
                try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                const items = cuda.grouped.maxItems(pairs, e, pt);
                try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, view, plan, s.moe_act, items, skip);
                if (@import("cuda_thor_pass.zig").wantsY16(self, native.world, n, pt, view)) {
                    try self.k.thor.?.runY16(self.stream, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip, pt);
                    self.y16 = true;
                } else try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip);
            }
        },
        .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots),
        else => return error.UnsupportedQuantization,
    }
    if (side != null) {
        try shared.join(self, side, native, n);
    } else if (prompt_side) |ps| {
        if (!prompt_side_joined) {
            try self.stream.wait(ps.side.join);
            prompt_side_joined = true;
        }
    } else if (!sh_already_ran) {
        try shared_split.run(self, native, n);
    }
    if (native.world != 1) {
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// `picks` as this rank's expert ids into `out`: its own experts from 0, every other id (and the shared slot) `count`.
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(self.k.ep_picks, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n + 1;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}
