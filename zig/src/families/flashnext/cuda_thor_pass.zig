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
    const moe_bf16 = if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 else false;
    const has_fn = if (moe_bf16) th.wb_moe_sum_bf16 != null else th.wb_moe_sum != null;
    if (!thor_hc.is_d8 or !isPrompt(pass) or n == 0 or pass.s.slots != wt.slots or !has_fn) return false;
    const sh_bf16 = th.takeSharedBf16();
    const shared: u64 = if (pass.shared_direct) pass.s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
    pass.pending_f32 = false;
    if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 = false;
    pass.shared_direct = false;
    pass.y16 = false;
    try th.writebackMoeSumMode(pass.stream, h, pss, inj, moe_f32, wts, shared, n, sh_bf16 and shared != 0, moe_bf16);
    return true;
}

/// Pending MoE output writeback via thor_hc when active; returns true if handled.
pub fn writebackMoe(pass: anytype, r0: usize, n: usize, h: u64, pss: u64, inj: u64, y: u64, wts: u64) !bool {
    if (pass.pending_f32) {
        const moe_bf16 = if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 else false;
        const moe_stride: usize = if (moe_bf16) dims * 2 else dims * 4;
        return writebackMoeSum(pass, r0, n, h, pss, inj, pass.s.moe_f32 + r0 * moe_stride, wts);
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
    // Decode `fn_hc_writeback_norm_moe_d8_lean` reads FP32 (`const float* SH`); BF16 shared_out is prompt-only.
    if (!thor_hc.is_d8 or !isPrompt(pass) or !wantsSharedDirect(pass, st, world, n)) return false;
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
/// cached MXFP8 (zero BF16 `s.gout` write + zero standalone `quant_mxfp8`), including prompt-cached prefills with
/// 1 or 2 marks (`launchCutsMx8` runs 128-row-aligned bulk via `launchMx8` + tiny tail `quantMx8At`), else `launchCuts`.
pub fn gdnLaunch(pass: anytype, tg: anytype, fallback: cuda.Function, lw: anytype, in: gdn_fused.In, n: usize, out: u64, xs: u64, qk: u64, compact: ?@import("cuda_thor_gdn.zig").CompactCut) !void {
    const cuts_clear = in.cuts[0].row == 0 and in.cuts[1].row == 0;
    if (tg.supportsMx8() and (cuts_clear or tg.cuts_on) and n >= 64 and pass.m.collective == null and lw.dense_cut == null and lw.out.exl3 == null) {
        if (lw.out.native) |out_w| {
            if (out_w.k == gdn.value_dim) {
                if (cuda.thor_lane.tryAcquireWeightMxfp8(pass.stream, n, out_w)) |sl| {
                    if (cuts_clear) {
                        try tg.launchMx8(pass.stream, in, n, sl.x_q, sl.x_sf);
                    } else {
                        const qfn = struct {
                            fn call(_: void, st: cuda.Stream, x: u64, ldx: usize, m: usize, k: usize, oq: u64, osf: u64) !void {
                                return cuda.thor_lane.quantMx8AtGlobal(st, x, ldx, m, k, oq, osf);
                            }
                        }.call;
                        try tg.launchCutsMx8(fallback, pass.stream, in, n, out, xs, qk, sl.x_q, sl.x_sf, compact, {}, qfn);
                    }
                    cuda.thor_lane.publishPrequantGlobal(pass.stream, out, gdn.value_dim, n, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
                    return;
                }
            }
        }
    }
    try tg.launchCuts(fallback, pass.stream, in, n, out, xs, qk, compact);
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

fn acquireUpmixForShared(stream: cuda.Stream, th: thor_hc.ThorHc, lw: anytype, n: usize) QuantAcquire {
    if (!th.v13_f3) return .{};
    const ne = lw.native_experts orelse return .{};
    if (ne.split_shared or ne.world != 1) return .{};
    if (ne.shared[0].exl3 != null or ne.shared[1].exl3 != null) return .{};
    const w0 = ne.shared[0].native orelse return .{};
    const w1 = ne.shared[1].native orelse return .{};
    if (w0.k != dims or w1.k != dims) return .{};
    const wq = cuda.thor_lane.tryAcquireWeightPairQuantGlobal(stream, n, w0, w1) orelse return .{};
    // Always emit Dual BF16+quant before MoE because `route_rows` reads BF16 `s.mixed` while `shared_gate`+`shared_up` consume `PrequantPool`.
    const mode = resolveUpmixEmit(th, wq.kind, true);
    if (mode == .bf16) return .{};
    return .{
        .qout = .{ .mode = mode, .out_q = wq.slice.x_q, .out_sf = wq.slice.x_sf, .act_gs = cuda.thor_lane.nvfp4_act_gs },
        .kind = wq.kind,
        .uses = 2,
    };
}

/// V15-P2a: check whether this layer's `taps.capture(pass, layer, n)` actually consumes BF16 `s.mixed`.
/// Eliminates dead `dual_rht4`/`dual_mx8` BF16 writes on the 35/40 non-tapped layers (-4.99 GB writes, ~-20 ms @ 32K).
/// Gate: `TF_THOR_V15_NEED_BF16_FIX=1` (or master `TF_THOR_V15=1`, with `TF_THOR_V15_NEED_BF16_FIX=0` override).
fn v15NeedBf16FixOn() bool {
    const spec = if (std.c.getenv("TF_THOR_V15_NEED_BF16_FIX")) |v| std.mem.span(v) else null;
    const master = if (std.c.getenv("TF_THOR_V15")) |v| std.mem.span(v) else null;
    return thor_hc.v13MasterFlag(spec, master);
}

/// Exact layer-aware check matching `cuda_batch_taps.zig::capture(pass, layer, n)`.
/// Only returns true when `taps.plan.mode == .mixed`, taps are active for `pass.lanes.len`,
/// and `layer - 1` is in `taps.plan.layers[0..taps.plan.n]`.
fn layerNeedsMixedTap(pass: anytype, hc_w: wt.HcW) bool {
    if (!taps.on() or taps.plan.mode != .mixed) return false;
    const PassT = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (comptime @hasField(PassT, "lanes")) {
        if (pass.lanes.len > 0 and !taps.activeForLanes(pass.lanes.len)) return false;
    }
    // In `cuda_batch.zig`, `pass.pending` holds `layer - 1` on every layer except `layer == 0`
    // (where `taps.capture` is a no-op) and `layer == wt.ple_layer` (where PLE cleared `pending` right before).
    const prev_layer: usize = if (pass.pending) |p| p else blk: {
        if (wt.ple_layer == 0) return false;
        if (comptime @hasField(PassT, "m")) {
            const ModelT = switch (@typeInfo(@FieldType(PassT, "m"))) {
                .pointer => |p| p.child,
                else => @FieldType(PassT, "m"),
            };
            if (comptime @hasField(ModelT, "layers")) {
                if (wt.ple_layer < pass.m.layers.len and pass.m.layers[wt.ple_layer].attn_hc.scale.ptr == hc_w.scale.ptr) {
                    break :blk wt.ple_layer - 1;
                }
                return false;
            }
        }
        break :blk wt.ple_layer - 1;
    };
    return std.mem.indexOfScalar(u32, taps.plan.layers[0..taps.plan.n], @intCast(prev_layer)) != null;
}

/// V18 Combiner AxB direct `MoeFold -> hc_wb_moe_sum (+ next attn_hc readout)` execution plan.
pub const MoeFoldHcNext = struct {
    hc_w: wt.HcW,
    down: cuda.qmmf.Weight,
    up: cuda.qmmf.Weight,
    inj_out: u64,
    qa: QuantAcquire,
};

pub const MoeFoldHcPlan = struct {
    th: thor_hc.ThorHc,
    next: ?MoeFoldHcNext,
};

/// Validates all safety/alignment/taps/PLE guards for `TF_THOR_V18_MOE_FOLD_HC=1` on `cur_layer`.
/// Returns `next = null` on writeback-only layers (L0 before `ple_layer=1`, or final L39);
/// returns `next = MoeFoldHcNext` on L1..L38 so each completed band fuses straight into `layers[cur_layer + 1].attn_hc`.
pub fn prepareMoeFoldHc(pass: anytype, cur_layer: usize, n: usize) ?MoeFoldHcPlan {
    if ((!thor_hc.v18MoeFoldHcWanted() and !thor_hc.v19MoeFoldColsWanted()) or !isPrompt(pass)) return null;
    if (pass.m.collective != null or pass.s.slots != wt.slots) return null;
    if (n < cuda.thor_experts.Thor.v161_l2sum_min_rows) return null;
    const th = pass.k.thor_hc orelse return null;
    if (th.i8HRows() > 0) return null;
    if (taps.on() and taps.plan.mode != .mixed) return null;
    if (!thor_hc.ThorHc.takes(n, pass.s.cap * wide * 2)) return null;

    const next_layer = cur_layer + 1;
    if (next_layer < pass.m.layers.len and next_layer != wt.ple_layer) {
        const next_lw = &pass.m.layers[next_layer];
        const hc_mod = @import("cuda_batch_hc.zig");
        if (hc_mod.fuses(pass, next_lw.attn_hc, n, .{})) return null;
        const ok = hcCanRun(pass, next_lw.attn_hc, n, .{}) orelse return null;
        if (!ok.th.canPingPong(ok.down)) return null;
        const PassT = switch (@typeInfo(@TypeOf(pass))) {
            .pointer => |p| p.child,
            else => @TypeOf(pass),
        };
        const lanes_len: usize = if (comptime @hasField(PassT, "lanes")) pass.lanes.len else 0;
        const tap_mixed = taps.on() and taps.plan.mode == .mixed and (lanes_len == 0 or taps.activeForLanes(lanes_len));
        const need_bf16 = if (v15NeedBf16FixOn())
            (tap_mixed and std.mem.indexOfScalar(u32, taps.plan.layers[0..taps.plan.n], @intCast(cur_layer)) != null)
        else
            tap_mixed;
        const qa = acquireUpmixForProj(pass.stream, ok.th, next_lw.proj, n, need_bf16);
        const inj_out = if (next_lw.attn_hc.has_inj == 1) pass.s.inj else pass.s.dummy;
        return .{
            .th = ok.th,
            .next = .{
                .hc_w = next_lw.attn_hc,
                .down = ok.down,
                .up = ok.up,
                .inj_out = inj_out,
                .qa = qa,
            },
        };
    }
    return .{ .th = th, .next = null };
}

pub fn finishMoeFoldHcPrequant(pass: anytype, plan: MoeFoldHcPlan, n: usize) void {
    if (plan.next) |nx| {
        if (nx.qa.uses > 0) {
            cuda.thor_lane.publishPrequantGlobal(pass.stream, pass.s.mixed, dims, n, dims, nx.qa.qout.out_q, nx.qa.qout.out_sf, nx.qa.kind, nx.qa.uses);
        }
    }
}

/// L2-hot 3-kernel strip pipeline (wb_{mode0,moe_sum,moe16} -> attn_hc.down_mx8 -> attn_hc.upmix_256[_quant])
/// keeping H_strip (<=20 MiB) hot in L2 and optionally publishing pre-quantized `s.mixed` straight to `thor_lane`.
pub fn wbAndReadoutMoe(pass: anytype, hc_w: wt.HcW, next_proj: wt.Q4, n: usize, keep: parts.HcKeep) !bool {
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const pss_row_bytes: usize = @import("cuda_batch.zig").pss_n * 4;
    const inj_out = if (hc_w.has_inj == 1) s.inj else s.dummy;
    const need_bf16 = if (v15NeedBf16FixOn())
        layerNeedsMixedTap(pass, hc_w)
    else
        (taps.on() and taps.plan.mode == .mixed);
    if (pass.pending == null) {
        if (ok.th.canPingPong(ok.down)) {
            pass.shared_direct = false;
            pass.y16 = false;
            ok.th.setSharedBf16(false);
            const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
            try ok.th.runPingPongQuant(pass.stream, .mode0, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
            if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
            return true;
        }
        if (ok.th.canStripFuse(ok.down)) {
            pass.shared_direct = false;
            pass.y16 = false;
            ok.th.setSharedBf16(false);
            try ok.th.runStripFused(pass.stream, .mode0, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, n, s.hc_up);
            return true;
        }
        if (ok.th.wb_mode0 == null) return false;
        pass.shared_direct = false;
        pass.y16 = false;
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
        const moe_bf16 = if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 else false;
        if (ok.th.canPingPong(ok.down) and (!moe_bf16 or ok.th.hasWbMoeSumBf16())) {
            const sh_direct = pass.shared_direct;
            const sh_bf16 = ok.th.takeSharedBf16();
            pass.pending = null;
            pass.pending_f32 = false;
            if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 = false;
            pass.shared_direct = false;
            pass.y16 = false;
            const sh_ptr: u64 = if (sh_direct) s.shared_out else 0;
            const qa = acquireUpmixForProj(pass.stream, ok.th, next_proj, n, need_bf16);
            try ok.th.runPingPongQuant(pass.stream, .{ .moe_sum = .{ .inj_in = s.inj, .moe_f32 = s.moe_f32, .wts = s.wts, .sh = sh_ptr, .sh_bf16 = sh_bf16 and sh_direct, .moe_bf16 = moe_bf16 } }, s.h, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed, s.xsm, qa.qout, n, s.hc_up);
            if (qa.uses > 0) cuda.thor_lane.publishPrequantGlobal(pass.stream, s.mixed, dims, n, dims, qa.qout.out_q, qa.qout.out_sf, qa.kind, qa.uses);
            return true;
        }
        if (if (moe_bf16) ok.th.wb_moe_sum_bf16 == null else ok.th.wb_moe_sum == null) return false;
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.pending_f32 = false;
        if (@hasField(@TypeOf(pass.*), "pending_moe_bf16")) pass.pending_moe_bf16 = false;
        pass.shared_direct = false;
        pass.y16 = false;
        const strip = wbStripRows();
        const step = if (strip > 0) strip else n;
        const prep = try ok.th.prepare(pass.stream, ok.down, ok.up, hc_w.n_down, s.hc_up);
        const moe_stride: usize = if (moe_bf16) dims * 2 else dims * 4;
        var pinned = false;
        var r0: usize = 0;
        while (r0 < n) {
            const m = @min(step, n - r0);
            const h_s = s.h + r0 * wide * 2;
            const pss_s = s.pss + r0 * pss_row_bytes;
            const inj_s = s.inj + r0 * streams * 2;
            const moe_s = s.moe_f32 + r0 * moe_stride;
            const wts_s = s.wts + r0 * s.slots * 4;
            const sh_s: u64 = if (sh_direct) s.shared_out + r0 * dims * (if (sh_bf16) @as(usize, 2) else 4) else 0;
            const inj_out_s = if (hc_w.has_inj == 1) inj_s else s.dummy;
            if (ok.th.l2_pin and m * wide * 2 <= 20 << 20) {
                ok.th.setL2Window(pass.stream, h_s, m * wide * 2);
                pinned = true;
            }
            try ok.th.writebackMoeSumMode(pass.stream, h_s, pss_s, inj_s, moe_s, wts_s, sh_s, m, sh_bf16 and sh_direct, moe_bf16);
            try ok.th.runPrepared(pass.stream, prep, h_s, pss_s, hc_w.scale.ptr, hc_w.n_down, inj_out_s, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m);
            r0 += m;
        }
        if (pinned) ok.th.setL2Window(pass.stream, 0, 0);
        return true;
    }
    if (pass.y16 and ok.th.canPingPong(ok.down)) {
        const sh_direct = pass.shared_direct;
        const sh_bf16 = ok.th.takeSharedBf16();
        pass.pending = null;
        pass.shared_direct = false;
        pass.y16 = false;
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

/// L2-hot 3-kernel strip pipeline (wb_slices -> mlp_hc.down_mx8 -> mlp_hc.upmix_256[_dual]) keeping H_strip (<=20 MiB) hot in L2.
pub fn wbAndReadoutSlices(pass: anytype, lw: anytype, stride: usize, n: usize, count: usize, zero: bool, keep: parts.HcKeep) !bool {
    const hc_w = lw.mlp_hc;
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    if (ok.th.canPingPong(ok.down)) {
        const br_bf16 = ok.th.takePartBf16();
        const inj_out = if (hc_w.has_inj == 1) s.inj else s.dummy;
        const qa = acquireUpmixForShared(pass.stream, ok.th, lw, n);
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
/// Empirically verified on Thor sm_110a: V15 `SHIP_c2a0` defaults to DN_Y16_v13 + wb_moe16; opt-in V15-P1
/// (`TF_THOR_V15_MOE_DN_SUM=1`), V15.1 single-band (`TF_THOR_V151_MOE_DN_SUM_B1=1` FP32 /
/// `TF_THOR_V151_MOE_DN_SUM_BF16=1` native BF16x2 REDG), or V16.1 L2-resident 16 MiB FP32->BF16 scratch tile
/// (`TF_THOR_V161_MOE_DN_L2SUM=1`, `n >= 2048`) activates fused DN_SUM across prompt prefills (incl. 32K).
/// Explicit `TF_THOR_MOE_FUSED_SUM=0` still acts as a hard kill switch.
pub fn wantsMoeFusedSum(pass: anytype, world: usize, n: usize, pt: usize, l: cuda.experts.Layer) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (!@hasField(T, "hooks") or !@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    const v151_b1_on = if (@hasField(@TypeOf(t), "v151_dn_sum_b1_on")) t.v151_dn_sum_b1_on else false;
    const v18_s2det_on = wantsMoeFusedSumV18Det(pass) and n >= cuda.thor_experts.Thor.v161_l2sum_min_rows;
    const v17_l2pair_on = !v18_s2det_on and wantsMoeFusedSumL2PairV17(pass) and n >= cuda.thor_experts.Thor.v161_l2sum_min_rows;
    const v162_l2sum_det_on = !v18_s2det_on and !v17_l2pair_on and wantsMoeFusedSumL2Det(pass) and n >= cuda.thor_experts.Thor.v161_l2sum_min_rows;
    const v161_l2sum_on = !v18_s2det_on and !v17_l2pair_on and !v162_l2sum_det_on and wantsMoeFusedSumL2(pass) and n >= cuda.thor_experts.Thor.v161_l2sum_min_rows;
    const v151_bf16_on = if (@hasField(@TypeOf(t), "v151_dn_sum_bf16_on"))
        (t.v151_dn_sum_bf16_on and t.hasW4A4SumBf16V151() and th.hasWbMoeSumBf16())
    else
        false;
    const moe_bf16_on = v18_s2det_on or v17_l2pair_on or v162_l2sum_det_on or v161_l2sum_on or v151_bf16_on;
    const v15_env = if (std.c.getenv("TF_THOR_V15_MOE_DN_SUM")) |v| std.mem.span(v) else null;
    const v15_master = if (std.c.getenv("TF_THOR_V15")) |v| std.mem.span(v) else null;
    const v15_on = thor_hc.v13MasterFlag(v15_env, v15_master) or v151_b1_on or moe_bf16_on;
    const raw_env = if (std.c.getenv("TF_THOR_MOE_FUSED_SUM")) |v| std.mem.span(v) else null;
    if (v15_on) {
        if (raw_env) |v| {
            if (!thor_hc.wanted(v)) return false;
        }
    } else if (raw_env) |v| {
        if (!thor_hc.wanted(v)) return false;
    } else {
        if (n > 16384) return false;
    }
    if (if (moe_bf16_on) !th.hasWbMoeSumBf16() else th.wb_moe_sum == null) return false;
    // Window #10 silicon proof: v12 native pre-packed DN_Y16 + GRAPH2 S=640 moe16 beats un-synchronized BandedSUM.
    // Under V16.1 (`TF_THOR_V161_MOE_DN_L2SUM=1`), a single <= 16 MiB L2-resident FP32 tile eliminates 85.9 GB y16
    // bounce with strictly lossless exact FP32 accumulation + L2-hot BF16 flush into wb_moe_sum_bf16!
    if (comptime @hasDecl(@TypeOf(t), "hasW4A4Y16V12")) if (!v15_on and raw_env == null and t.hasW4A4Y16V12()) return false;
    if (@hasField(@TypeOf(t), "down_w4_sum") and t.down_w4_sum == null) return false;
    if (pass.hooks.keep != null or pass.hooks.moe_add != null) return false;
    if (@hasField(T, "m") and @hasField(@TypeOf(pass.m), "pocket") and pass.m.pocket != null) return false;
    return world == 1 and n >= 512 and pass.s.slots == wt.slots and pt >= 64 and cuda.thor_experts.Thor.takes(l, .down_f32);
}

/// True when V16.2 strictly deterministic Q23.40 int64 L2-resident scratch tile -> BF16 flush+zero DN_SUM
/// (`TF_THOR_V162_L2SUM_DET=1`) is opted in and both its V16.2 kernels and `tf_thor_hc_wb_moe_sum_bf16*_d8` are loaded.
/// True when V17 Zero-Y16 deterministic Q14.17 int32 L2-resident striped MoE S2 (`TF_THOR_V17_L2_MOE_PAIR=1`)
/// is opted in and both its V17 kernels and `tf_thor_hc_wb_moe_sum_bf16*_d8` are loaded.
/// True when V18 Track 1 100% deterministic W-resident-SMEM 128-bit vector L2-folded MoE S2
/// (`TF_THOR_V18_MOE_S2_DET=1`) is opted in and both its V18 kernels and `tf_thor_hc_wb_moe_sum_bf16*_d8` are loaded.
pub fn wantsMoeFusedSumV18Det(pass: anytype) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc") or !@hasField(@TypeOf(pass.k.*), "thor")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    if (!@hasField(@TypeOf(t), "v18_s2_det_on")) return false;
    return t.v18_s2_det_on and t.hasW4A4S2DetV18() and th.hasWbMoeSumBf16();
}

pub fn wantsMoeFusedSumL2PairV17(pass: anytype) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc") or !@hasField(@TypeOf(pass.k.*), "thor")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    if (!@hasField(@TypeOf(t), "v17_l2_moe_pair_on")) return false;
    return t.v17_l2_moe_pair_on and t.hasW4A4L2PairV17() and th.hasWbMoeSumBf16();
}

pub fn wantsMoeFusedSumL2Det(pass: anytype) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc") or !@hasField(@TypeOf(pass.k.*), "thor")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    if (!@hasField(@TypeOf(t), "v162_dn_l2sum_det_on")) return false;
    return t.v162_dn_l2sum_det_on and t.hasW4A4SumL2DetV162() and th.hasWbMoeSumBf16();
}

/// True when V16.1 L2-resident <= 16 MiB FP32 scratch tile -> BF16 flush+zero DN_SUM (`TF_THOR_V161_MOE_DN_L2SUM=1`)
/// is opted in and both its V16.1 kernels and `tf_thor_hc_wb_moe_sum_bf16*_d8` are loaded in the fatbins.
pub fn wantsMoeFusedSumL2(pass: anytype) bool {
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc") or !@hasField(@TypeOf(pass.k.*), "thor")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    if (!@hasField(@TypeOf(t), "v161_dn_l2sum_on")) return false;
    return t.v161_dn_l2sum_on and t.hasW4A4SumL2V161() and th.hasWbMoeSumBf16();
}

/// Row-checked BF16 MoE-sum predicate: enforces `n >= Thor.v161_l2sum_min_rows` for both V16.2 L2SUM_DET and V16.1 L2SUM
/// so smaller passes (`512 <= n < 2048`) never mismatch FP32 fused-sum vs BF16 L2-sum.
pub fn wantsMoeFusedSumBf16For(pass: anytype, n: usize) bool {
    if (n >= cuda.thor_experts.Thor.v161_l2sum_min_rows and (wantsMoeFusedSumV18Det(pass) or wantsMoeFusedSumL2PairV17(pass) or wantsMoeFusedSumL2Det(pass) or wantsMoeFusedSumL2(pass))) return true;
    if (!thor_hc.is_d8 or !isPrompt(pass)) return false;
    if (!@hasField(@TypeOf(pass.k.*), "thor_hc") or !@hasField(@TypeOf(pass.k.*), "thor")) return false;
    const th = pass.k.thor_hc orelse return false;
    const t = pass.k.thor orelse return false;
    if (!@hasField(@TypeOf(t), "v151_dn_sum_bf16_on")) return false;
    return t.v151_dn_sum_bf16_on and t.hasW4A4SumBf16V151() and th.hasWbMoeSumBf16();
}

/// True when V16.2/V16.1 L2-resident BF16 DN_SUM or V15.1 single-band native BF16x2 REDG DN_SUM is requested.
pub fn wantsMoeFusedSumBf16(pass: anytype) bool {
    return wantsMoeFusedSumBf16For(pass, cuda.thor_experts.Thor.v161_l2sum_min_rows);
}

/// True when `cuda_moe_native.zig` may skip `cuMemsetD8Async(s.moe_f32, 0, n*dims*2)` because V16.2 `L2SUM_DET`'s
/// `i64_tile_to_bf16_zero_v162` deterministically overwrites 100% of every `[n, dims]` BF16 element (saves 5.4 GB/40L!).
pub fn skipsMoeFusedSumMemset(pass: anytype, n: usize) bool {
    return n >= cuda.thor_experts.Thor.v161_l2sum_min_rows and (wantsMoeFusedSumV18Det(pass) or wantsMoeFusedSumL2PairV17(pass) or wantsMoeFusedSumL2Det(pass));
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

/// V16.4-L3b: Direct shared-expert writeback in decode (`TF_THOR_V164_SHARED_DIRECT=1`, default OFF = V16.3 invariant).
/// Eliminates `fn_shared_scatter` (38/40 layers) by letting `fn_hc_writeback_norm_moe_d8_lean` read FP32 `s.shared_out`
/// directly after `shared.join` (`pass.stream.wait(x.join)`); Layer 0 & Layer 39 settle cleanly via `settleShared`.
pub const v164_shared_direct_env = "TF_THOR_V164_SHARED_DIRECT";

pub fn v164SharedDirectEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v164SharedDirectEnabled() bool {
    const raw = if (std.c.getenv(v164_shared_direct_env)) |v| std.mem.span(v) else null;
    return v164SharedDirectEnabledFor(raw);
}

/// Whether shared expert down skips scatter so writeback reads `s.shared_out` directly.
/// Prompt passes keep exact V16.3 gating; decode passes opt in via `decode_direct` (`TF_THOR_V164_SHARED_DIRECT=1`)
/// on `pass.stream` or `s.side.?.stream` (strictly synchronized by `shared.join` before any writeback runs).
pub fn wantsSharedDirectWith(pass: anytype, st: cuda.Stream, world: usize, n: usize, decode_direct: bool) bool {
    if (world != 1 or n == 0 or pass.s.slots != wt.slots) return false;
    if (isPrompt(pass)) {
        const ok_lean = if (pass.k.thor_hc) |th| th.lean else (dims == 2048 and pass.k.thor_hc_lean and pass.tri.writebackOwned());
        const on_main = st.handle == pass.stream.handle;
        const ss = @import("cuda_shared_split.zig");
        const on_side = if ((ss.v17AsyncDeferEnabled() or ss.v18SharedOverlapEnabled()) and @hasField(@TypeOf(pass.s.*), "side"))
            if (pass.s.side) |x| st.handle == x.stream.handle else false
        else
            false;
        return ok_lean and (on_main or on_side) and n >= thor_hc.min_rows;
    }
    if (!decode_direct or dims != 2048) return false;
    if (pass.tri.own == null or !pass.tri.writebackOwned()) return false;
    if (@hasField(@TypeOf(pass.k.*), "forms") and !pass.k.forms.hc_fuse) return false;
    const min_rows: usize = if (@hasField(@TypeOf(pass.k.*), "hc_fuse_min")) pass.k.hc_fuse_min else 64;
    if (n < min_rows) return false;
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    if (@hasField(T, "hooks")) {
        if (@hasField(@TypeOf(pass.hooks), "keep") and pass.hooks.keep != null) return false;
        if (@hasField(@TypeOf(pass.hooks), "moe_add") and pass.hooks.moe_add != null) return false;
    }
    const on_main = st.handle == pass.stream.handle;
    const on_side = if (@hasField(@TypeOf(pass.s.*), "side"))
        if (pass.s.side) |x| st.handle == x.stream.handle else false
    else
        false;
    return on_main or on_side;
}

/// Whether shared expert down skips scatter so writeback reads s.shared_out directly.
pub fn wantsSharedDirect(pass: anytype, st: cuda.Stream, world: usize, n: usize) bool {
    return wantsSharedDirectWith(pass, st, world, n, v164SharedDirectEnabled());
}

pub const ScoresOutcome = enum { unhandled, fp32, bf16 };

/// Prompt/decode indexer block scores: tcgen05 (BF16 when paired with thor_select_bf16 on unpaged caches, else FP32)
/// for prompts, coalesced bit-exact warp-sum for NVFP4 decode.
pub fn scores(pass: anytype, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, m: usize, blocks: usize, n: usize, h: Heads, pg: anytype) !ScoresOutcome {
    if (pass.k.thor_scores) |ts| if (n >= thor_scores.min_rows and pg.pt == 0 and h.eql(.full)) {
        const use_bf16 = ts.hasBf16() and
            n >= thor_select.min_rows and
            if (pass.k.thor_select) |sel| sel.hasBf16() else false;
        if (use_bf16) {
            try ts.runBf16(pass.stream, iq, pooled, pos, sc, nb, m, blocks);
            return .bf16;
        }
        try ts.run(pass.stream, iq, pooled, pos, sc, nb, m, blocks);
        return .fp32;
    };
    if (pass.seq.kv_nvfp4 and m <= 4 and h.eql(.full)) if (pass.k.kv_nvfp4) |kv4| {
        try kv4.qsaScoresDec(pass.stream, iq, pooled, pos, sc, nb, m, blocks, pg);
        return .fp32;
    };
    return .unhandled;
}

/// QSA block selection: BF16 radix select ONLY when `scores_bf16 == true` (unpaged `tf_thor_scores_bf16` ran),
/// else bit-exact FP32 thor radix select for prompts and long-context NVFP4 decode, else fn_qsa_select.
pub fn select(pass: anytype, a: *cuda.Args, n: usize, m: usize, blocks: usize, scores_bf16: bool) !void {
    if (pass.k.thor_select) |ts| {
        if (scores_bf16 and ts.hasBf16()) return ts.runBf16(pass.stream, a, m, blocks);
        if (n >= thor_select.min_rows or (pass.seq.kv_nvfp4 and blocks >= kv_nvfp4.decode_select_min_blocks)) {
            return ts.run(pass.stream, a, m, blocks);
        }
    }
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

test "V16.2 L2SUM_DET pass gating, row-checked BF16 predicate, zero-memset skip & strict OFF invariance" {
    const FakeThorHc = struct {
        wb_bf16: bool = true,
        pub fn hasWbMoeSumBf16(self: @This()) bool {
            return self.wb_bf16;
        }
    };
    const FakeThor = struct {
        v162_dn_l2sum_det_on: bool = false,
        v161_dn_l2sum_on: bool = false,
        v151_dn_sum_bf16_on: bool = false,
        has_det: bool = true,
        has_l2: bool = true,
        has_bf16: bool = false,
        pub fn hasW4A4SumL2DetV162(self: @This()) bool {
            return self.has_det;
        }
        pub fn hasW4A4SumL2V161(self: @This()) bool {
            return self.has_l2;
        }
        pub fn hasW4A4SumBf16V151(self: @This()) bool {
            return self.has_bf16;
        }
    };
    const FakeK = struct {
        thor_hc: ?FakeThorHc = .{},
        thor: ?FakeThor = .{},
    };
    const FakePass = struct {
        hooks: struct { prompt: bool = true } = .{},
        k: *FakeK,
    };

    var fk: FakeK = .{};
    const pass: FakePass = .{ .k = &fk };
    if (thor_hc.is_d8) {
        // Strict OFF invariance: all predicates return false when flags are OFF.
        try std.testing.expect(!wantsMoeFusedSumL2Det(pass));
        try std.testing.expect(!wantsMoeFusedSumBf16For(pass, 32768));
        try std.testing.expect(!skipsMoeFusedSumMemset(pass, 32768));

        // V16.1 L2SUM alone: BF16 only for n >= 2048 (fixes n < 2048 mismatch!), does NOT skip memset.
        fk.thor.?.v161_dn_l2sum_on = true;
        try std.testing.expect(!wantsMoeFusedSumL2Det(pass));
        try std.testing.expect(wantsMoeFusedSumBf16For(pass, 2048));
        try std.testing.expect(!wantsMoeFusedSumBf16For(pass, 1024));
        try std.testing.expect(!skipsMoeFusedSumMemset(pass, 32768));

        // V16.2 L2SUM_DET ON: activates BF16 + zero-memset skip for n >= 2048, stays OFF for n < 2048 or decode!
        fk.thor.?.v161_dn_l2sum_on = false;
        fk.thor.?.v162_dn_l2sum_det_on = true;
        try std.testing.expect(wantsMoeFusedSumL2Det(pass));
        try std.testing.expect(wantsMoeFusedSumBf16For(pass, 2048));
        try std.testing.expect(wantsMoeFusedSumBf16For(pass, 32768));
        try std.testing.expect(!wantsMoeFusedSumBf16For(pass, 1024));
        try std.testing.expect(skipsMoeFusedSumMemset(pass, 2048));
        try std.testing.expect(skipsMoeFusedSumMemset(pass, 32768));
        try std.testing.expect(!skipsMoeFusedSumMemset(pass, 1024));

        // Decode pass (prompt=false) stays strictly OFF.
        const dec_pass: FakePass = .{ .hooks = .{ .prompt = false }, .k = &fk };
        try std.testing.expect(!wantsMoeFusedSumL2Det(dec_pass));
        try std.testing.expect(!skipsMoeFusedSumMemset(dec_pass, 32768));

        // Missing kernel or missing wb_moe_sum_bf16 fails closed.
        fk.thor.?.has_det = false;
        try std.testing.expect(!wantsMoeFusedSumL2Det(pass));
        try std.testing.expect(!skipsMoeFusedSumMemset(pass, 32768));
        fk.thor.?.has_det = true;
        fk.thor_hc.?.wb_bf16 = false;
        try std.testing.expect(!wantsMoeFusedSumL2Det(pass));
        try std.testing.expect(!skipsMoeFusedSumMemset(pass, 32768));
    }
}

test "V16.4-L3b TF_THOR_V164_SHARED_DIRECT decode gating, side-stream acceptance, FP32-only invariant, and OFF invariance" {
    const t = std.testing;
    const env = @import("sys").env;
    try t.expect(!v164SharedDirectEnabledFor(null));
    try t.expect(!v164SharedDirectEnabledFor(""));
    try t.expect(!v164SharedDirectEnabledFor("0"));
    try t.expect(!v164SharedDirectEnabledFor("false"));
    try t.expect(v164SharedDirectEnabledFor("1"));
    try t.expect(v164SharedDirectEnabledFor(" true "));
    try t.expect(v164SharedDirectEnabledFor("ON"));

    const FakeSide = struct { stream: cuda.Stream };
    const FakeState = struct {
        slots: usize = wt.slots,
        side: ?FakeSide = null,
    };
    const FakeThorHc = struct {
        lean: bool = true,
        bf16_br: bool = true,
    };
    const FakeK = struct {
        thor_hc: ?FakeThorHc = .{},
        thor_hc_lean: bool = true,
        hc_fuse_min: usize = 1,
        forms: struct { hc_fuse: bool = true } = .{},
    };
    const FakeTri = struct {
        own: ?*const u8 = null,
        wb_owned: bool = true,
        pub fn writebackOwned(self: @This()) bool {
            return self.wb_owned;
        }
    };
    const FakeHooks = struct {
        prompt: bool = false,
        keep: ?*const u8 = null,
        moe_add: ?*const u8 = null,
    };
    const FakePass = struct {
        stream: cuda.Stream,
        s: *FakeState,
        k: *FakeK,
        tri: FakeTri,
        hooks: FakeHooks = .{},
    };

    const s_main: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    const s_side: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x2000) };
    const s_other: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x3000) };
    var dummy_own: u8 = 0;
    var st_buf: FakeState = .{ .side = .{ .stream = s_side } };
    var fk: FakeK = .{};
    var p: FakePass = .{
        .stream = s_main,
        .s = &st_buf,
        .k = &fk,
        .tri = .{ .own = &dummy_own, .wb_owned = true },
        .hooks = .{ .prompt = false },
    };

    if (dims == 2048) {
        // 1. Default OFF invariance: decode ALWAYS returns false on both main and side stream.
        try t.expect(!wantsSharedDirectWith(&p, s_main, 1, 192, false));
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 256, false));

        // 2. Decode ON: accepts both main stream and synchronized side stream across C32/C64/drain rows.
        try t.expect(wantsSharedDirectWith(&p, s_main, 1, 128, true));
        try t.expect(wantsSharedDirectWith(&p, s_side, 1, 192, true));
        try t.expect(wantsSharedDirectWith(&p, s_side, 1, 256, true));
        try t.expect(wantsSharedDirectWith(&p, s_side, 1, 1, true));

        // 3. Rejects unknown stream, world > 1, n == 0, hooks active, hc_fuse off, or missing native glue.
        try t.expect(!wantsSharedDirectWith(&p, s_other, 1, 256, true));
        try t.expect(!wantsSharedDirectWith(&p, s_side, 2, 256, true));
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 0, true));
        p.hooks.keep = &dummy_own;
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 256, true));
        p.hooks.keep = null;
        p.hooks.moe_add = &dummy_own;
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 256, true));
        p.hooks.moe_add = null;
        fk.forms.hc_fuse = false;
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 256, true));
        fk.forms.hc_fuse = true;
        p.tri.own = null;
        try t.expect(!wantsSharedDirectWith(&p, s_side, 1, 256, true));
        p.tri.own = &dummy_own;

        // 4. Live env check: wantsSharedDirect enables decode while wantsSharedBf16 stays STRICTLY false in decode!
        const old = if (std.c.getenv(v164_shared_direct_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer {
            if (old) |v| {
                _ = env.setenv(v164_shared_direct_env, v, 1);
                t.allocator.free(v);
            } else _ = env.unsetenv(v164_shared_direct_env);
        }
        try t.expectEqual(@as(c_int, 0), env.setenv(v164_shared_direct_env, "1", 1));
        try t.expect(wantsSharedDirect(&p, s_side, 1, 256));
        try t.expect(!wantsSharedBf16(&p, s_side, 1, 256));
        try t.expect(!wantsSharedBf16(&p, s_main, 1, 256));

        // Prompt pass keeps V16.3 rules (main stream only, n >= thor_hc.min_rows, allows BF16 when bf16_br=true).
        p.hooks.prompt = true;
        try t.expect(!wantsSharedDirect(&p, s_side, 1, 512));
        try t.expect(!wantsSharedDirect(&p, s_main, 1, 64));
        try t.expect(wantsSharedDirect(&p, s_main, 1, thor_hc.min_rows));
        if (thor_hc.is_d8) try t.expect(wantsSharedBf16(&p, s_main, 1, thor_hc.min_rows));
    }
}
