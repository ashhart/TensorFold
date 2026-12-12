//! AGX Thor (sm_110) prompt-pass dispatch helpers: keeps cuda_batch.zig concise while gating all Thor kernels on
//! compute capability 11.0, full head geometry, unpaged caches, standard 11 MoE slots, and TF_THOR_* kill switches.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const gdn = @import("cuda_gdn.zig");
const gdn_fused = @import("cuda_gdn_fused.zig");
const taps = @import("cuda_batch_taps.zig");
const thor_hc = @import("cuda_thor_hc.zig");
const thor_scores = @import("cuda_thor_scores.zig");
const thor_select = @import("cuda_thor_select.zig");
const kv_nvfp4 = @import("cuda_kv_nvfp4.zig");
const Heads = @import("cuda_heads.zig").Heads;

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;

fn isPrompt(pass: anytype) bool {
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    return if (@hasField(T, "hooks")) pass.hooks.prompt else false;
}

/// Whether Thor's hyper-connection writebacks and/or readouts own this call (prompt passes only; decode/verify keeps C1 bits).
pub fn hcActive(pass: anytype, n: usize) bool {
    if (!isPrompt(pass) or !@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    return pass.k.thor_hc != null and n >= thor_hc.min_rows and pass.s.slots == wt.slots;
}

/// Pending MoE fused-sum output writeback via thor_hc (handles any n >= 1, including n = 1 at head() and PLE layers).
pub fn writebackMoeSum(pass: anytype, r0: usize, n: usize, h: u64, pss: u64, inj: u64, moe_f32: u64, wts: u64) !bool {
    const th = pass.k.thor_hc orelse return false;
    if (!thor_hc.is_d8 or !isPrompt(pass) or n == 0 or pass.s.slots != wt.slots or th.wb_moe_sum == null) return false;
    const sh_bf16 = th.takeSharedBf16();
    const shared: u64 = if (pass.shared_direct) pass.s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
    pass.pending_f32 = false;
    pass.shared_direct = false;
    pass.y16 = false;
    try th.writebackMoeSum(pass.stream, h, pss, inj, moe_f32, wts, shared, n, sh_bf16 and shared != 0);
    return true;
}

/// Pending MoE output writeback via thor_hc when active; returns true if handled.
pub fn writebackMoe(pass: anytype, r0: usize, n: usize, h: u64, pss: u64, inj: u64, y: u64, wts: u64) !bool {
    if (pass.pending_f32) {
        return writebackMoeSum(pass, r0, n, h, pss, inj, pass.s.moe_f32 + r0 * dims * 4, wts);
    }
    const th = pass.k.thor_hc orelse return false;
    if (!isPrompt(pass) or n < thor_hc.min_rows or pass.s.slots != wt.slots) return false;
    const sh_bf16 = th.takeSharedBf16();
    const shared: u64 = if (pass.shared_direct) pass.s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
    const y16 = pass.y16;
    pass.shared_direct = false;
    pass.y16 = false;
    try th.writebackMoe(pass.stream, h, pss, inj, y, wts, shared, n, y16, sh_bf16 and shared != 0);
    return true;
}

/// Post-GDN/attn slices writeback via thor_hc when active; returns true if handled.
pub fn writebackSlices(pass: anytype, stride: usize, n: usize, count: usize, zero: bool) !bool {
    const th = pass.k.thor_hc orelse return false;
    if (!isPrompt(pass) or n < thor_hc.min_rows or pass.s.slots != wt.slots) return false;
    const s = pass.s;
    const br_bf16 = th.takePartBf16();
    try th.writebackSlices(pass.stream, s.h, s.pss, s.part, s.inj, stride, n, count, zero, br_bf16);
    return true;
}

/// Widen routed slots from bf16 to fp32 in place when another reader of `s.y` precedes thor_hc.writebackMoe.
pub fn settleY16(pass: anytype, r0: usize, n: usize) !void {
    if (!pass.y16) return;
    pass.y16 = false;
    const y = pass.s.y + r0 * pass.s.slots * dims * 4;
    if (pass.k.thor_hc) |th| return th.widenY16(pass.stream, y, n);
    if (dims == 2048) {
        const glue = pass.tri.own orelse return error.NativeGlueRequired;
        return glue.y16WidenD8(pass.stream, y, n, pass.s.slots);
    }
    return error.NativeGlueRequired;
}

/// Scatter shared_out into `s.y`'s last slot when another reader of `s.y` precedes thor_hc.writebackMoe.
pub fn settleShared(pass: anytype, r0: usize, n: usize) !void {
    if (!pass.shared_direct) return;
    pass.shared_direct = false;
    if (pass.k.thor_hc) |th| {
        if (th.takeSharedBf16()) {
            return th.scatterSh16(pass.stream, pass.s.shared_out + r0 * dims * 2, pass.s.y + r0 * pass.s.slots * dims * 4, n);
        }
    }
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    try glue.sharedScatter(pass.stream, pass.s.shared_out + r0 * dims * 4, pass.s.y + r0 * pass.s.slots * dims * 4, n, dims, pass.s.slots);
}

/// Whether 1-rank prompt out-projection writes s.part directly as lossless BF16 for thor_hc writeback.
pub fn wantsPartBf16(pass: anytype, lw: anytype, n: usize) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (!@hasField(T, "zero_slices") or !pass.zero_slices) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    const th = pass.k.thor_hc orelse return false;
    if (!th.bf16_br or n < thor_hc.min_rows or pass.s.slots != wt.slots) return false;
    if (lw.dense_cut != null) return false;
    return lw.out.exl3 != null or lw.out.native != null;
}

pub fn setPartBf16(pass: anytype, v: bool) void {
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc")) return;
    if (pass.k.thor_hc) |th| th.setPartBf16(v);
}

/// Whether 1-rank prompt shared expert down writes s.shared_out directly as BF16 for thor_hc writeback.
pub fn wantsSharedBf16(pass: anytype, st: cuda.Stream, world: usize, n: usize) bool {
    if (!thor_hc.is_d8 or !wantsSharedDirect(pass, st, world, n)) return false;
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (!@hasField(T, "hooks") or !@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    const th = pass.k.thor_hc orelse return false;
    if (!th.bf16_br) return false;
    if (pass.hooks.keep != null or pass.hooks.moe_add != null) return false;
    if (@hasField(T, "m") and @hasField(@TypeOf(pass.m), "pocket") and pass.m.pocket != null) return false;
    return true;
}

/// Copy row `r` of `s.shared_out` to row 0 at BF16 or FP32 stride (preserving `sh_bf16` for subsequent `settleShared`).
pub fn copyLastShared(pass: anytype, r: usize) !void {
    const sh_bf16 = if (@hasField(@TypeOf(pass.k.*), "thor_hc"))
        if (pass.k.thor_hc) |th| th.isSharedBf16() else false
    else
        false;
    const stride: usize = if (sh_bf16) dims * 2 else dims * 4;
    try pass.copy(pass.s.shared_out, pass.s.shared_out + r * stride, stride);
}

pub fn setSharedBf16(pass: anytype, v: bool) void {
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc")) return;
    if (pass.k.thor_hc) |th| th.setSharedBf16(v);
}

/// Default L2-hot 3-kernel strip height (wb -> down_mx8 -> upmix_d8): 1280 rows = 20.0 MiB H_strip (< 32 MiB Thor L2; 20 CTAs = 1 exact wave on Thor's 20 SMs).
/// Override via TF_THOR_HC_WB_STRIP=0 (off) or 768/1024/1280 (rounded down to 128-row tiles).
pub const default_wb_strip_rows: usize = 1280;

pub fn wbStripRows() usize {
    const raw = std.c.getenv("TF_THOR_HC_WB_STRIP") orelse return default_wb_strip_rows;
    const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return default_wb_strip_rows;
    if (v == 0) return 0;
    return @max(@as(usize, 256), v & ~@as(usize, 127));
}

fn hcCanRun(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) ?struct { th: thor_hc.ThorHc, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight } {
    const th = pass.k.thor_hc orelse return null;
    if (!isPrompt(pass)) return null;
    const down = hc_w.down.native orelse return null;
    const up = hc_w.up.native orelse return null;
    const down_ok = down.mode == .bf16 or (thor_hc.is_d8 and down.mode == .mxfp8 and down.scale == 1.0) or (thor_hc.is_d8 and down.mode == .rht4 and down.row_scales != 0 and th.tile_rht4 != null);
    const up_ok = up.mode == .bf16 or (thor_hc.is_d8 and up.mode == .mxfp8 and up.scale == 1.0) or (thor_hc.is_d8 and up.mode == .rht4 and up.row_scales != 0 and th.tile_rht4 != null);
    if (!down_ok or !up_ok) return null;
    if (!std.meta.eql(keep, parts.HcKeep{}) or pass.s.slots != wt.slots) return null;
    if (!thor_hc.ThorHc.takes(n, pass.s.cap * wide * 2)) return null;
    return .{ .th = th, .down = down, .up = up };
}

/// Track F2 GDN prompt dispatch: emit direct MXFP8 into `thor_lane`'s `PrequantPool` whenever `out_proj` is
/// cached MXFP8 (zero BF16 `s.gout` write + zero standalone `quant_mxfp8`), else fallback to `tg.launchCuts`.
pub fn gdnLaunch(pass: anytype, tg: anytype, fallback: cuda.Function, lw: anytype, in: gdn_fused.In, n: usize, out: u64, xs: u64, qk: u64) !void {
    const cuts_clear = in.cuts[0].row == 0 and in.cuts[1].row == 0;
    if (tg.supportsMx8() and cuts_clear and n >= 64 and pass.m.collective == null and lw.dense_cut == null and lw.out.exl3 == null) {
        if (lw.out.native) |out_w| {
            if (out_w.k == gdn.value_dim) {
                if (cuda.thor_lane.tryAcquireWeightMxfp8(pass.stream, n, out_w)) |sl| {
                    try tg.launchMx8(pass.stream, in, n, sl.x_q, sl.x_sf);
                    cuda.thor_lane.publishPrequantGlobal(pass.stream, out, gdn.value_dim, n, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
                    return;
                }
            }
        }
    }
    try tg.launchCuts(fallback, pass.stream, in, n, out, xs, qk);
}

const QuantAcquire = struct {
    qout: thor_hc.QuantOut = .{},
    kind: cuda.thor_lane.ActKind = .bf16,
    uses: u8 = 0,
};

fn resolveUpmixEmit(th: thor_hc.ThorHc, kind: cuda.thor_lane.ActKind, need_bf16: bool) thor_hc.UpmixEmit {
    if (!th.v13_f3) return .bf16;
    if (th.v13_upmix_emit) |forced| {
        return switch (forced) {
            .bf16 => .bf16,
            .rht4 => if (kind == .nvfp4_rht4 and !need_bf16 and th.upmix_256_rht4 != null)
                .rht4
            else if (kind == .nvfp4_rht4 and th.upmix_256_dual_rht4 != null)
                .dual_rht4
            else
                .bf16,
            .dual_rht4 => if (kind == .nvfp4_rht4 and th.upmix_256_dual_rht4 != null) .dual_rht4 else .bf16,
            .mx8 => if (kind == .mx8 and !need_bf16 and th.upmix_256_mx8 != null)
                .mx8
            else if (kind == .mx8 and th.upmix_256_dual_mx8 != null)
                .dual_mx8
            else
                .bf16,
            .dual_mx8 => if (kind == .mx8 and th.upmix_256_dual_mx8 != null) .dual_mx8 else .bf16,
        };
    }
    return switch (kind) {
        .nvfp4_rht4 => if (need_bf16)
            (if (th.upmix_256_dual_rht4 != null) .dual_rht4 else .bf16)
        else if (th.upmix_256_rht4 != null)
            .rht4
        else
            .bf16,
        .mx8 => if (need_bf16)
            (if (th.upmix_256_dual_mx8 != null) .dual_mx8 else .bf16)
        else if (th.upmix_256_mx8 != null)
            .mx8
        else
            .bf16,
        else => .bf16,
    };
}

fn acquireUpmixForProj(stream: cuda.Stream, th: thor_hc.ThorHc, next_proj: wt.Q4, n: usize, need_bf16: bool) QuantAcquire {
    if (!th.v13_f3 or next_proj.exl3 != null) return .{};
    const w = next_proj.native orelse return .{};
    if (w.k != dims) return .{};
    const wq = cuda.thor_lane.tryAcquireWeightQuantGlobal(stream, n, w) orelse return .{};
    const mode = resolveUpmixEmit(th, wq.kind, need_bf16);
    if (mode == .bf16) return .{};
    return .{
        .qout = .{ .mode = mode, .out_q = wq.slice.x_q, .out_sf = wq.slice.x_sf, .act_gs = cuda.thor_lane.nvfp4_act_gs },
        .kind = wq.kind,
        .uses = 1,
    };
}

fn acquireUpmixForShared(stream: cuda.Stream, th: thor_hc.ThorHc, lw: anytype, n: usize, reserve_bank: bool) QuantAcquire {
    if (!th.v13_f3) return .{};
    const ne = lw.native_experts orelse return .{};
    if (ne.split_shared or ne.world != 1) return .{};
    if (ne.shared[0].exl3 != null or ne.shared[1].exl3 != null) return .{};
    const w0 = ne.shared[0].native orelse return .{};
    const w1 = ne.shared[1].native orelse return .{};
    if (w0.k != dims or w1.k != dims) return .{};
    const wq = (if (reserve_bank)
        cuda.thor_lane.reserveWeightPairQuantGlobal(stream, n, w0, w1)
    else
        cuda.thor_lane.tryAcquireWeightPairQuantGlobal(stream, n, w0, w1)) orelse return .{};
    // Always emit Dual BF16+quant before MoE because `route_rows` reads BF16 `s.mixed` while `shared_gate`+`shared_up` consume `PrequantPool`.
    const mode = resolveUpmixEmit(th, wq.kind, true);
    if (mode == .bf16) {
        if (reserve_bank) cuda.thor_lane.clearReservedGlobal();
        return .{};
    }
    return .{
        .qout = .{ .mode = mode, .out_q = wq.slice.x_q, .out_sf = wq.slice.x_sf, .act_gs = cuda.thor_lane.nvfp4_act_gs },
        .kind = wq.kind,
        .uses = 2,
    };
}

/// L2-hot 3-kernel strip pipeline (wb_{mode0,moe_sum,moe8,moe16} -> attn_hc.down_mx8 -> attn_hc.upmix_256[_quant])
/// keeping H_strip (<=20 MiB) hot in L2 and optionally publishing pre-quantized `s.mixed` straight to `thor_lane`.
pub fn wbAndReadoutMoe(pass: anytype, hc_w: wt.HcW, next_proj: wt.Q4, n: usize, keep: parts.HcKeep) !bool {
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const pss_row_bytes: usize = @import("cuda_batch.zig").pss_n * 4;
    const inj_out = if (hc_w.has_inj == 1) s.inj else s.dummy;
    const need_bf16 = taps.on() and taps.plan.mode == .mixed;
    if (pass.pending == null) {
        if (ok.th.canPingPong(ok.down)) {
            pass.shared_direct = false;
            pass.y16 = false;
            pass.y8 = false;
            ok.th.setSharedBf16(false);
            const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
            try ok.th.runPingPongQuant(pass.stream, .mode0, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
            if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
            return true;
        }
        if (ok.th.canStripFuse(ok.down)) {
            pass.shared_direct = false;
            pass.y16 = false;
            pass.y8 = false;
            ok.th.setSharedBf16(false);
            try ok.th.runStripFused(pass.stream, .mode0, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, n, s.hc_up);
            return true;
        }
        if (ok.th.wb_mode0 == null) return false;
        pass.shared_direct = false;
        pass.y16 = false;
        pass.y8 = false;
        ok.th.setSharedBf16(false);
        const strip = wbStripRows();
        const step = if (strip > 0) strip else n;
        const prep = try ok.th.prepare(pass.stream, ok.down, ok.up, hc_w.n_down, s.hc_up);
        var pinned = false;
        var r0: usize = 0;
        while (r0 < n) {
            const m = @min(step, n - r0);
            const h_s = s.h + r0 * wide * 2;
            const pss_s = s.pss + r0 * pss_row_bytes;
            const inj_out_s = if (hc_w.has_inj == 1) s.inj + r0 * streams * 2 else s.dummy;
            if (ok.th.l2_pin and m * wide * 2 <= 20 << 20) {
                ok.th.setL2Window(pass.stream, h_s, m * wide * 2);
                pinned = true;
            }
            try ok.th.writebackMode0(pass.stream, h_s, pss_s, m);
            try ok.th.runPrepared(pass.stream, prep, h_s, pss_s, hc_w.scale.ptr, hc_w.n_down, inj_out_s, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m);
            r0 += m;
        }
        if (pinned) ok.th.setL2Window(pass.stream, 0, 0);
        return true;
    }
    if (pass.pending_f32) {
        if (ok.th.canPingPong(ok.down)) {
            const sh_direct = pass.shared_direct;
            const sh_bf16 = ok.th.takeSharedBf16();
            pass.pending = null;
            pass.pending_f32 = false;
            pass.shared_direct = false;
            pass.y16 = false;
            pass.y8 = false;
            const sh_ptr: u64 = if (sh_direct) s.shared_out else 0;
            const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
            try ok.th.runPingPongQuant(pass.stream, .{ .moe_sum = .{ .inj_in = s.inj, .moe_f32 = s.moe_f32, .wts = s.wts, .sh = sh_ptr, .sh_bf16 = sh_bf16 and sh_direct } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
            if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
            return true;
        }
        if (ok.th.wb_moe_sum == null) return false;
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.pending_f32 = false;
        pass.shared_direct = false;
        pass.y16 = false;
        pass.y8 = false;
        const strip = wbStripRows();
        const step = if (strip > 0) strip else n;
        const prep = try ok.th.prepare(pass.stream, ok.down, ok.up, hc_w.n_down, s.hc_up);
        var pinned = false;
        var r0: usize = 0;
        while (r0 < n) {
            const m = @min(step, n - r0);
            const h_s = s.h + r0 * wide * 2;
            const pss_s = s.pss + r0 * pss_row_bytes;
            const inj_s = s.inj + r0 * streams * 2;
            const moe_s = s.moe_f32 + r0 * dims * 4;
            const wts_s = s.wts + r0 * s.slots * 4;
            const sh_s: u64 = if (sh_direct) s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
            const inj_out_s = if (hc_w.has_inj == 1) inj_s else s.dummy;
            if (ok.th.l2_pin and m * wide * 2 <= 20 << 20) {
                ok.th.setL2Window(pass.stream, h_s, m * wide * 2);
                pinned = true;
            }
            try ok.th.writebackMoeSum(pass.stream, h_s, pss_s, inj_s, moe_s, wts_s, sh_s, m, sh_bf16 and sh_direct);
            try ok.th.runPrepared(pass.stream, prep, h_s, pss_s, hc_w.scale.ptr, hc_w.n_down, inj_out_s, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m);
            r0 += m;
        }
        if (pinned) ok.th.setL2Window(pass.stream, 0, 0);
        return true;
    }
    if (pass.y8 and ok.th.canPingPong(ok.down) and ok.th.wb_moe8_rinv != null) {
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.shared_direct = false;
        pass.y16 = false;
        pass.y8 = false;
        const sh_ptr: u64 = if (sh_direct) s.shared_out else 0;
        const y8_lay = cuda.thor_experts.Thor.y8Layout(s.y, n * s.slots, dims);
        const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
        try ok.th.runPingPongQuant(pass.stream, .{ .moe8 = .{ .inj_in = s.inj, .y8_codes = y8_lay.codes, .y8_scales = y8_lay.scales, .wts = s.wts, .sh = sh_ptr, .sh_bf16 = sh_bf16 and sh_direct } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
        if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
        return true;
    }
    if (pass.y16 and ok.th.canPingPong(ok.down)) {
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.shared_direct = false;
        pass.y16 = false;
        pass.y8 = false;
        const sh_ptr: u64 = if (sh_direct) s.shared_out else 0;
        const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
        try ok.th.runPingPongQuant(pass.stream, .{ .moe16 = .{ .inj_in = s.inj, .y = s.y, .wts = s.wts, .sh = sh_ptr, .sh_bf16 = sh_bf16 and sh_direct } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
        if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
        return true;
    }
    if (pass.y16 and ok.th.canStripFuse(ok.down)) {
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.shared_direct = false;
        pass.y16 = false;
        pass.y8 = false;
        const sh_ptr: u64 = if (sh_direct) s.shared_out else 0;
        try ok.th.runStripFused(pass.stream, .{ .moe16 = .{ .inj_in = s.inj, .y = s.y, .wts = s.wts, .sh = sh_ptr, .sh_bf16 = sh_bf16 and sh_direct } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, n, s.hc_up);
        return true;
    }
    const strip = wbStripRows();
    if (strip == 0) return false;
    const y16 = pass.y16;
    const sh_direct = pass.shared_direct;
    const sh_bf16 = ok.th.takeSharedBf16();
    pass.pending = null;
    pass.shared_direct = false;
    pass.y16 = false;
    pass.y8 = false;
    const prep = try ok.th.prepare(pass.stream, ok.down, ok.up, hc_w.n_down, s.hc_up);
    var pinned = false;
    var r0: usize = 0;
    while (r0 < n) {
        const m = @min(strip, n - r0);
        const h_s = s.h + r0 * wide * 2;
        const pss_s = s.pss + r0 * pss_row_bytes;
        const inj_s = s.inj + r0 * streams * 2;
        const y_s = s.y + r0 * s.slots * dims * 4;
        const wts_s = s.wts + r0 * s.slots * 4;
        const sh_s: u64 = if (sh_direct) s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
        const inj_out_s = if (hc_w.has_inj == 1) inj_s else s.dummy;
        if (ok.th.l2_pin and m * wide * 2 <= 20 << 20) {
            ok.th.setL2Window(pass.stream, h_s, m * wide * 2);
            pinned = true;
        }
        try ok.th.writebackMoe(pass.stream, h_s, pss_s, inj_s, y_s, wts_s, sh_s, m, y16, sh_bf16 and sh_direct);
        try ok.th.runPrepared(pass.stream, prep, h_s, pss_s, hc_w.scale.ptr, hc_w.n_down, inj_out_s, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m);
        r0 += m;
    }
    if (pinned) ok.th.setL2Window(pass.stream, 0, 0);
    return true;
}

/// Track F3 Sub-Layer A eligibility: L2-coupled strip ring (`out_proj -> wb_slices_bf16_rinv -> mlp_hc.down_64_s2 -> upmix_256_dual_*`)
/// eliminating the 128 MiB `s.part` DRAM round-trip across all 40 layers on 1-rank prompts!
pub fn canSublayerA(pass: anytype, lw: anytype, n: usize, keep: parts.LayerKeep, unread_tail: bool) bool {
    if (unread_tail or !isPrompt(pass)) return false;
    if (pass.m.collective != null or lw.dense_cut != null) return false;
    if (keep.mix_branch != 0 or keep.gated != 0) return false;
    if (lw.out.exl3 != null) return false;
    const out_w = lw.out.native orelse return false;
    if (!lw.heads.eql(.full) or out_w.k != wt.out_k or out_w.n != dims) return false;
    const th = pass.k.thor_hc orelse return false;
    if (!th.v13_sublayer_a or th.pingpong_rows == 0 or n < 2 * th.pingpong_rows) return false;
    if (@import("cuda_batch_hc.zig").fuses(pass, lw.mlp_hc, n, keep.mlp_hc)) return false;
    const ok = hcCanRun(pass, lw.mlp_hc, n, keep.mlp_hc) orelse return false;
    if (!ok.th.canPingPong(ok.down)) return false;
    const tl = pass.k.native_lane.thor orelse return false;
    if (!tl.takesOut(pass.stream, th.pingpong_rows, out_w, wt.out_k, .bf16)) return false;
    // part_ring = 2 * (2 * pingpong_rows) * dims * 2 fits inside first slice of s.part without touching zero slice.
    const ring_bytes = 2 * (2 * th.pingpong_rows) * dims * 2;
    return ring_bytes <= pass.s.cap * dims * 4;
}

/// Execute Track F3 Sub-Layer A coupled ring: consumes Bank 0 prequant (`out_proj`) strip-by-strip via `tl.run`,
/// streams through L2-pinned 10 MiB `part_ring` in `s.part`, and publishes Bank 1 `upmix_256_dual_*` (2-use for shared_gate+up).
pub fn runSublayerA(pass: anytype, lw: anytype, out_x: u64, n: usize) !void {
    const th = pass.k.thor_hc.?;
    const tl = pass.k.native_lane.thor.?;
    const out_w = lw.out.native.?;
    const down = lw.mlp_hc.down.native.?;
    const up = lw.mlp_hc.up.native.?;
    const s = pass.s;
    const inj_out = if (lw.mlp_hc.has_inj == 1) s.inj else s.dummy;
    const qa = acquireUpmixForShared(pass.stream, th, lw, n, true);
    errdefer if (qa.uses > 0) cuda.thor_lane.clearReservedGlobal();
    const EmitCtx = struct {
        tl: *cuda.thor_lane.Thor,
        x: u64,
        w: cuda.qmmf.Weight,
    };
    const emit = struct {
        fn f(ctx: EmitCtx, st: cuda.Stream, r0: usize, m: usize, pslot: u64) !void {
            try ctx.tl.run(st, ctx.x + r0 * wt.out_k * 2, wt.out_k, m, ctx.w, pslot, .bf16);
        }
    }.f;
    try th.runSublayerACoupled(
        pass.stream,
        s.h,
        lw.mlp_hc.scale.ptr,
        down,
        up,
        lw.mlp_hc.n_down,
        s.inj,
        inj_out,
        s.part,
        s.mixed,
        s.xsm,
        qa.qout,
        n,
        s.hc_up,
        EmitCtx{ .tl = tl, .x = out_x, .w = out_w },
        emit,
    );
    if (qa.uses > 0) {
        cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
    }
}

/// L2-hot 3-kernel strip pipeline (wb_slices -> mlp_hc.down_mx8 -> mlp_hc.upmix_256[_dual]) keeping H_strip (<=20 MiB) hot in L2.
pub fn wbAndReadoutSlices(pass: anytype, lw: anytype, stride: usize, n: usize, count: usize, zero: bool, keep: parts.HcKeep) !bool {
    const hc_w = lw.mlp_hc;
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    if (ok.th.canPingPong(ok.down)) {
        const br_bf16 = ok.th.takePartBf16();
        const inj_out = if (hc_w.has_inj == 1) s.inj else s.dummy;
        const qa = acquireUpmixForShared(pass.stream, ok.th, lw, n, false);
        try ok.th.runPingPongQuant(pass.stream, .{ .slices = .{ .br = s.part, .inj_in = s.inj, .rs = stride, .world = count, .zero = zero, .br_bf16 = br_bf16 } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
        if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
        return true;
    }
    if (ok.th.canStripFuse(ok.down)) {
        const br_bf16 = ok.th.takePartBf16();
        const inj_out = if (hc_w.has_inj == 1) s.inj else s.dummy;
        try ok.th.runStripFused(pass.stream, .{ .slices = .{ .br = s.part, .inj_in = s.inj, .rs = stride, .world = count, .zero = zero, .br_bf16 = br_bf16 } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, n, s.hc_up);
        return true;
    }
    const strip = wbStripRows();
    if (strip == 0) return false;
    const pss_row_bytes: usize = @import("cuda_batch.zig").pss_n * 4;
    const br_bf16 = ok.th.takePartBf16();
    const prep = try ok.th.prepare(pass.stream, ok.down, ok.up, hc_w.n_down, s.hc_up);
    var pinned = false;
    var r0: usize = 0;
    while (r0 < n) {
        const m = @min(strip, n - r0);
        const h_s = s.h + r0 * wide * 2;
        const pss_s = s.pss + r0 * pss_row_bytes;
        const inj_s = s.inj + r0 * streams * 2;
        const br_s = s.part + r0 * dims * (if (br_bf16) @as(usize, 2) else 4);
        const inj_out = if (hc_w.has_inj == 1) inj_s else s.dummy;
        if (ok.th.l2_pin and m * wide * 2 <= 20 << 20) {
            ok.th.setL2Window(pass.stream, h_s, m * wide * 2);
            pinned = true;
        }
        try ok.th.writebackSlices(pass.stream, h_s, pss_s, br_s, inj_s, stride, m, count, zero, br_bf16);
        try ok.th.runPrepared(pass.stream, prep, h_s, pss_s, hc_w.scale.ptr, hc_w.n_down, inj_out, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m);
        r0 += m;
    }
    if (pinned) ok.th.setL2Window(pass.stream, 0, 0);
    return true;
}

/// Prompt HC read-out via thor_hc when active; returns true if handled.
pub fn readoutHc(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize, keep: parts.HcKeep) !bool {
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const h = s.h + r0 * wide * 2;
    const pss = s.pss + r0 * @import("cuda_batch.zig").pss_n * 4;
    const inj = if (hc_w.has_inj == 1) s.inj + r0 * streams * 2 else s.dummy;
    try ok.th.run(pass.stream, h, pss, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n, s.hc_up);
    return true;
}

/// Whether routed NVFP4 down projection writes fused weighted-sum s.moe_f32 [n, 2048] directly.
/// Empirically verified on Thor sm_110a: tpu=1 REDG wins net for n <= 16384 (8 MiB slice fits L2), while streaming y16
/// wins by ~2.5 ms/layer at n=32768 (16 MiB+ REDG evicts L2). Explicit TF_THOR_MOE_FUSED_SUM=1/0 overrides.
pub fn wantsMoeFusedSum(pass: anytype, world: usize, n: usize, pt: usize, l: cuda.experts.Layer) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    const raw_env = if (std.c.getenv("TF_THOR_MOE_FUSED_SUM")) |v| std.mem.span(v) else null;
    if (raw_env) |v| {
        if (!thor_hc.wanted(v)) return false;
    } else {
        if (n > 16384) return false;
    }
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (!@hasField(T, "hooks") or !@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    const th = pass.k.thor_hc orelse return false;
    if (th.wb_moe_sum == null) return false;
    const t = pass.k.thor orelse return false;
    // Window #10 silicon proof: v12 native pre-packed DN_Y16 + GRAPH2 S=640 moe16 beats BandedSUM net at BOTH 16K and 32K.
    if (comptime @hasDecl(@TypeOf(t), "hasW4A4Y16V12")) if (raw_env == null and t.hasW4A4Y16V12()) return false;
    if (@hasField(@TypeOf(t), "down_w4_sum") and t.down_w4_sum == null) return false;
    if (pass.hooks.keep != null or pass.hooks.moe_add != null) return false;
    if (@hasField(T, "m") and @hasField(@TypeOf(pass.m), "pocket") and pass.m.pocket != null) return false;
    return world == 1 and n >= 512 and pass.s.slots == wt.slots and pt >= 64 and cuda.thor_experts.Thor.takes(l, .down_f32);
}

/// Whether routed NVFP4 down projection writes opt-in MXFP8 Y8 slots (TF_THOR_V13_MOE_Y8=1, default off).
/// Strictly gated on layers followed directly by `wbAndReadoutMoe` (excludes PLE boundary and last layer before head()).
pub fn wantsY8(pass: anytype, layer: usize, world: usize, n: usize, pt: usize, l: cuda.experts.Layer) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    const t = pass.k.thor orelse return false;
    if (!t.hasW4A4V13() or !cuda.thor_experts.Thor.moeY8Wanted()) return false;
    if (world != 1 or n < thor_hc.min_rows or pass.s.slots != wt.slots or pt < 64) return false;
    if (pass.hooks.keep != null or pass.hooks.moe_add != null) return false;
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (@hasField(T, "m") and @hasField(@TypeOf(pass.m), "pocket") and pass.m.pocket != null) return false;
    if (layer + 1 >= pass.m.layers.len or layer + 1 == wt.ple_layer) return false;
    if (!cuda.thor_experts.Thor.takes(l, .down_f32)) return false;
    const th = pass.k.thor_hc orelse return false;
    if (th.wb_moe8_rinv == null or th.wb_moe8_shbf16_rinv == null) return false;
    const next_hc = pass.m.layers[layer + 1].attn_hc;
    const ok = hcCanRun(pass, next_hc, n, .{}) orelse return false;
    return ok.th.canPingPong(ok.down);
}

/// Whether routed NVFP4 down projection writes V_Y16 bf16 slots directly for writeback (prompt passes only).
pub fn wantsY16(pass: anytype, world: usize, n: usize, pt: usize, l: cuda.experts.Layer) bool {
    if (!isPrompt(pass)) return false;
    const t = pass.k.thor orelse return false;
    const ok_wb = if (pass.k.thor_hc) |th| th.slots == .bf16 else (dims == 2048 and pass.k.thor_moe_slots == .bf16 and pass.tri.writebackOwned());
    return ok_wb and t.y16 != null and world == 1 and n >= thor_hc.min_rows and pass.s.slots == wt.slots and (pt >= 64 or (pt == 32 and t.b36_32 != null)) and cuda.thor_experts.Thor.takes(l, .down_f32);
}

/// Whether routed EXL3 prefill down projection writes V_Y16 bf16 slots directly for writeback (prompt passes only).
pub fn wantsY16Exl3(pass: anytype, world: usize, n: usize) bool {
    if (!isPrompt(pass)) return false;
    const ok_wb = if (pass.k.thor_hc) |th| th.slots == .bf16 else (dims == 2048 and pass.k.thor_moe_slots == .bf16 and pass.tri.writebackOwned());
    return ok_wb and world == 1 and n >= thor_hc.min_rows and pass.s.slots == wt.slots;
}

/// Whether shared expert down skips scatter so writeback reads s.shared_out directly (prompt passes only).
pub fn wantsSharedDirect(pass: anytype, st: cuda.Stream, world: usize, n: usize) bool {
    if (!isPrompt(pass)) return false;
    const ok_lean = if (pass.k.thor_hc) |th| th.lean else (dims == 2048 and pass.k.thor_hc_lean and pass.tri.writebackOwned());
    return ok_lean and st.handle == pass.stream.handle and world == 1 and n >= thor_hc.min_rows and pass.s.slots == wt.slots;
}

/// Prompt/decode indexer block scores: tcgen05 for prompts, coalesced bit-exact warp-sum for NVFP4 decode; returns true if handled.
pub fn scores(pass: anytype, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, m: usize, blocks: usize, n: usize, h: Heads, pg: anytype) !bool {
    if (pass.k.thor_scores) |ts| if (n >= thor_scores.min_rows and pg.pt == 0 and h.eql(.full)) {
        try ts.run(pass.stream, iq, pooled, pos, sc, nb, m, blocks);
        return true;
    };
    if (pass.seq.kv_nvfp4 and m <= 4 and h.eql(.full)) if (pass.k.kv_nvfp4) |kv4| {
        try kv4.qsaScoresDec(pass.stream, iq, pooled, pos, sc, nb, m, blocks, pg);
        return true;
    };
    return false;
}

/// QSA block selection: bit-exact thor radix select for prompts and long-context NVFP4 decode, else fn_qsa_select.
pub fn select(pass: anytype, a: *cuda.Args, n: usize, m: usize, blocks: usize) !void {
    if (pass.k.thor_select) |ts| if (n >= thor_select.min_rows or (pass.seq.kv_nvfp4 and blocks >= kv_nvfp4.decode_select_min_blocks)) {
        return ts.run(pass.stream, a, m, blocks);
    };
    try cuda.launch.launch(pass.k.select, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, pass.stream, a);
}

/// Split-KV attention chunks: native sm_110a NVFP4 when seq.kv_nvfp4 is active, else BF16 glue.
pub fn attnChunks(pass: anytype, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, m: usize, h: Heads, chunks: usize, qsa: bool, pg: anytype) !void {
    if (pass.seq.kv_nvfp4) {
        return pass.k.kv_nvfp4.?.attnChunks(pass.stream, q, kc, vc, pos, po, pm, pl, ids, nk, sparse, m, h, chunks, qsa, pg);
    }
    return pass.tri.attnChunks(q, kc, vc, pos, po, pm, pl, ids, nk, sparse, m, h, chunks, qsa, pg);
}

/// Prompt fused attention dispatch: NVFP4 tcgen05/fused when seq.kv_nvfp4, else FA4/thor_attn/portable BF16.
pub fn attnFused(pass: anytype, ai: usize, q0: u64, kc: u64, vc: u64, p0: u64, o0: u64, g0: usize, gm: usize, h: Heads, pg: anytype) !void {
    const s = pass.s;
    if (pass.k.attn_prof) |pf| try pf.begin(pass.stream);
    var path: []const u8 = "fused";
    if (pass.seq.kv_nvfp4) {
        const keys = pass.pos0 + g0 + gm;
        if (pass.k.thor_attn != null and h.eql(.full) and try pass.k.thor_attn.?.runKv4(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, keys, pass.seq.cap, pg)) {
            path = "thor_kv4";
        } else {
            try pass.k.kv_nvfp4.?.attnFused(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h, pg);
            path = "kv4_fused";
        }
        if (pass.k.attn_prof) |pf| try pf.end(pass.stream, ai, pass.pos0 + g0, gm, path);
        return;
    }
    var fu_ok = false;
    if (pass.k.fa4_union) |*fu| {
        const keys = pass.pos0 + g0 + gm;
        const why: ?[]const u8 = if (pg.pt != 0) "paged cache" else if (!h.eql(.full)) "split heads" else fu.refusal(gm, keys, pass.seq.cap);
        if (why) |r| std.debug.print("FA4U-FALLBACK ai={d} pos={d} rows={d} keys={d} cap={d} reason={s}\n", .{ ai, pass.pos0 + g0, gm, keys, pass.seq.cap, r }) else fu_ok = true;
    }
    if (fu_ok) {
        try pass.k.fa4_union.?.run(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, pass.seq.cap);
        path = "fa4u";
    } else if (pass.k.thor_attn != null and pg.pt == 0 and h.eql(.full)) {
        try pass.k.thor_attn.?.run(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, pass.pos0 + g0 + gm, pass.seq.cap);
        path = "thor";
    } else try pass.tri.attnFused(q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h, pg);
    if (pass.k.attn_prof) |pf| try pf.end(pass.stream, ai, pass.pos0 + g0, gm, path);
}
