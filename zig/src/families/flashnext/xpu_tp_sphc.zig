//! Opt-in TP=2 sequence-parallel hyper-connection sublayers (`XPU_TP_SP_HC=1`) for Flash Next XPU prefill.
const std = @import("std");
const ze = @import("ze");
const tp_mod = @import("xpu_tp");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");

pub const min_rows: usize = 64;
pub const wg_sp: u32 = 256;

pub const Kernels = struct {
    rs_wbn_f32: ze.H,
    rs_wb_only_f32: ze.H,
    stream_mean: ze.H,
};

pub const Conds = struct {
    enabled: bool,
    tp: usize,
    rows: usize,
    save_prompt_streams: bool,
    logits_all: bool,
    paired_partials: bool,
    reduces_attention: bool,
    kernels: bool,
    fits: bool,
};

pub fn eligibleArgs(c: Conds) bool {
    return c.enabled and c.tp == 2 and c.rows >= min_rows and !c.save_prompt_streams and !c.logits_all and
        !c.paired_partials and c.reduces_attention and c.kernels and c.fits;
}

pub fn eligible(r: anytype, rows: usize, save_prompt_streams: bool, logits_all: bool) bool {
    return eligibleArgs(.{
        .enabled = r.tp_sp_hc,
        .tp = r.tp,
        .rows = rows,
        .save_prompt_streams = save_prompt_streams,
        .logits_all = logits_all,
        .paired_partials = r.shp.pairedPartials(),
        .reduces_attention = r.shp.reducesAttention(),
        .kernels = r.devs[0].kf_sphc != null and r.devs[1].kf_sphc != null,
        .fits = r.comm.spFits(rows, r.shp.model.hidden),
    });
}

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg_sp, 1, 1));
    try d.g.indirect(k);
    return k;
}

/// Whether `send_buf`, `rs_buf`, and `mixed` need uncompressed allocations for TP=2 posted P2P copies.
pub fn needsPeerUncompressed(tp_sp_hc: bool, tp: usize, shp: ld.TpShape) bool {
    return tp_sp_hc and tp == 2 and !shp.pairedPartials() and shp.reducesAttention() and shp.model.format != .tfq;
}

/// Loads SP HC kernels on TP=2 MLX Q4/FP8 (unpaired) ranks and makes peer `mixed` buffers P2P-resident.
pub fn loadRunner(r: anytype) !void {
    r.tp_sp_hc = true;
    if (!needsPeerUncompressed(true, r.tp, r.shp) or !r.comm.peer_uncompressed) return;
    const mixed_bytes = r.chunk_cap * r.shp.model.hidden * 2;
    for (0..2) |rk| {
        const d = &r.devs[rk];
        d.kf_sphc = .{
            .rs_wbn_f32 = try loadOne(d, d.base_mod, "fn_hc_rs_wbn_f32"),
            .rs_wb_only_f32 = try loadOne(d, d.base_mod, "fn_hc_rs_writeback_only_f32"),
            .stream_mean = try loadOne(d, d.base_mod, "fn_hc_stream_mean"),
        };
        try d.g.makeResident(r.acts[1 - rk].mixed, mixed_bytes);
        r.gpus[rk] = d.g;
    }
}

/// Returns a shallow copy of `a` offset to start at row `row0` for slice-local HC readouts.
pub fn spActs(a: anytype, shp: ld.TpShape, row0: usize) @TypeOf(a.*) {
    var s = a.*;
    s.h = ld.off(a.h, row0 * shp.model.wide() * 2);
    s.norm = ld.off(a.norm, row0 * shp.model.wide() * 2);
    s.act = ld.off(a.act, row0 * shp.model.low * 2);
    s.inj = ld.off(a.inj, row0 * ld.streams * 2);
    s.mixed = ld.off(a.mixed, row0 * shp.model.hidden * 2);
    return s;
}

fn reduceScatter(r: anytype, rows: usize) !tp_mod.RsSlices {
    return r.comm.reduceScatterPushF32(r.gpus[0..2], r.lists[0..2], rows, r.shp.model.hidden);
}

fn gatherMixed(r: anytype, rows: usize) !void {
    const bufs = [2]*anyopaque{ r.acts[0].mixed, r.acts[1].mixed };
    try r.comm.allGatherBf16Direct(r.gpus[0..2], r.lists[0..2], &bufs, rows, r.shp.model.hidden);
}

fn readoutRs(r: anytype, rows: usize, l: usize, mlp: bool) !void {
    const rsl = try reduceScatter(r, rows);
    for (0..2) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        const lw = &r.weights[rk].layers[l];
        const hc = if (mlp) lw.mlp_hc else lw.attn_hc;
        const sl = tp_mod.spSlice(rows, rk);
        const ks = d.kf_sphc orelse return error.SpHcUnavailable;
        var sa = spActs(a, r.shp, sl.row0);
        try d.launch(ks.rs_wbn_f32, .{ .x = 4, .y = @intCast(sl.n) }, .{
            sa.h, rsl.mine[rk], rsl.peer[rk], sa.inj, hc.scale, sa.norm, ld.eps, @as(i32, @intCast(rk)),
        });
        try ops.hcReadoutPostNorm(d, &sa, hc, sl.n);
    }
}

/// Starts layer `l >= 1` under SP HC: branch-free slice readout (l=1 after PLE) or fused RS readout, then AG mixed.
pub fn layerStart(r: anytype, rows: usize, l: usize, pending_br: i32) !void {
    if (pending_br == 0) {
        try r.comm.barrierEvents(r.gpus[0..2], r.lists[0..2]);
        for (0..2) |rk| {
            const sl = tp_mod.spSlice(rows, rk);
            var sa = spActs(&r.acts[rk], r.shp, sl.row0);
            try ops.hcReadout(&r.devs[rk], &sa, r.weights[rk].layers[l].attn_hc, sa.h, r.acts[rk].dummy, r.acts[rk].dummy, 0, sl.n);
        }
    } else {
        try readoutRs(r, rows, l, false);
    }
    try gatherMixed(r, rows);
}

/// Finishes layer `l` attention under SP HC: ReduceScatter attention partials + MLP HC readout on slices + AG mixed.
pub fn layerAttnFinish(r: anytype, rows: usize, l: usize) !void {
    try readoutRs(r, rows, l, true);
    try gatherMixed(r, rows);
}

/// Captures a DFlash2 tap at layer `l` under SP HC, supporting both `mixed` (already gathered) and `mean` taps.
pub fn captureDFlashTap(r: anytype, taps: *anyopaque, rows: usize, tap_idx: usize, row0: usize) !void {
    const df = r.df orelse return;
    if (df.tap_mixed) {
        return df.captureTap(&r.devs[0], r.acts[0].h, r.acts[0].mixed, taps, rows, tap_idx, row0);
    }
    if (row0 >= rows) return;
    const sl0 = tp_mod.spSlice(rows, 0);
    const sl1 = tp_mod.spSlice(rows, 1);
    if (row0 < sl0.n) {
        try df.captureTap(&r.devs[0], r.acts[0].h, r.acts[0].mixed, taps, sl0.n, tap_idx, row0);
    }
    const r1_start = @max(row0, sl1.row0);
    const r1_cnt = rows - r1_start;
    if (r1_cnt > 0) {
        const d1 = &r.devs[1];
        const ks = d1.kf_sphc orelse return error.SpHcUnavailable;
        const hidden = r.shp.model.hidden;
        try d1.launch(ks.stream_mean, .{ .x = @intCast(r1_cnt), .y = @intCast(hidden / 256) }, .{
            r.acts[1].h, r.acts[1].branch, @as(i32, @intCast(r1_start)),
        });
        const stage = try r.comm.pushToRank0(r.gpus[0..2], r.lists[0..2], r.acts[1].branch, r1_cnt * hidden * 2);
        const dst = ld.off(taps, r1_start * df.cfg.ntaps * hidden * 2);
        try r.devs[0].launch(df.k.tap_copy, .{ .x = @intCast(r1_cnt), .y = @intCast(hidden / 256) }, .{
            stage, dst, @as(i32, @intCast(tap_idx)), @as(i32, @intCast(df.cfg.ntaps)), @as(i32, 0),
        });
    }
}

/// Finalizes the last layer's MoE writeback on slices and broadcasts row `rows - 1` from rank 1 to rank 0.
pub fn finish(r: anytype, s: anytype, rows: usize) !void {
    const rsl = try reduceScatter(r, rows);
    const wide = r.shp.model.wide();
    const hidden = r.shp.model.hidden;
    for (0..2) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        const sl = tp_mod.spSlice(rows, rk);
        const ks = d.kf_sphc orelse return error.SpHcUnavailable;
        try d.launch(ks.rs_wb_only_f32, .{ .x = @intCast(sl.n), .y = @intCast(hidden / 256) }, .{
            ld.off(a.h, sl.row0 * wide * 2), rsl.mine[rk], rsl.peer[rk], ld.off(a.inj, sl.row0 * ld.streams * 2), @as(i32, @intCast(rk)),
        });
    }
    const wb = wide * 2;
    const last = ld.off(r.acts[1].h, (rows - 1) * wb);
    try r.devs[1].copy(s.ranks[1].last_streams, last, wb);
    const dsts = [2]*anyopaque{ s.ranks[0].last_streams, ld.off(r.acts[0].h, (rows - 1) * wb) };
    try r.comm.broadcastRowBf16(r.gpus[0..2], r.lists[0..2], last, &dsts, wb);
}
