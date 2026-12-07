//! Bit-exact fast QSA radix select and MoE control dispatch/scratch for Flash Next XPU.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");

pub const qsa_parts: usize = 16;
pub const qsa_bins: usize = 2048;
pub const index_ratio: usize = 4;
pub const index_top: usize = 512;

pub const Kernels = struct {
    route_topk: ze.H,
    moe_compact: ze.H,
    moe_combine: ze.H,
    qsa_hist: ze.H,
    qsa_collect: ze.H,
    qsa_refine: ze.H,
    qsa_emit: ze.H,
};

pub const QsaScratch = struct {
    hist: *anyopaque,
    cand: *anyopaque,
    cnt: *anyopaque,
    win: *anyopaque,
    meta: *anyopaque,
    offs: *anyopaque,
};

pub fn loadKernels(d: anytype) !Kernels {
    const m = try d.g.module(if (d.model.layers == 40) &kbin.flashnext35_ctrlfast else &kbin.flashnext_ctrlfast);
    return .{
        .route_topk = try loadOne(d, m, "fn_route_topk_fast", 16),
        .moe_compact = try loadOne(d, m, "fn_moe_compact_fast", 256),
        .moe_combine = try loadOne(d, m, "fn_moe_combine_fast", 64),
        .qsa_hist = try loadOne(d, m, "fn_qsa_fast_hist", 256),
        .qsa_collect = try loadOne(d, m, "fn_qsa_fast_collect", 256),
        .qsa_refine = try loadOne(d, m, "fn_qsa_fast_refine", 256),
        .qsa_emit = try loadOne(d, m, "fn_qsa_fast_emit", 256),
    };
}

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
    try d.g.indirect(k);
    return k;
}

pub fn allocQsa(d: anytype, tile_rows: usize, nb_max: usize) !QsaScratch {
    const cs = (nb_max + qsa_parts - 1) / qsa_parts;
    return .{
        .hist = try d.allocZero(tile_rows * qsa_bins * 4),
        .cand = try d.allocZero(tile_rows * qsa_parts * cs * 4),
        .cnt = try d.allocZero(tile_rows * qsa_parts * 2 * 4),
        .win = try d.allocZero(tile_rows * 2 * 4),
        .meta = try d.allocZero(tile_rows * 4 * 4),
        .offs = try d.allocZero(tile_rows * qsa_parts * 2 * 4),
    };
}

/// Router top-k, MoE compact and combine: the fast kernels when loaded (compact up to 16 rows), else main's.
pub fn moeKernels(d: anytype, rows: usize) struct { route_topk: ze.H, moe_compact: ze.H, moe_combine: ze.H } {
    const kf = d.kf_ctrl orelse return .{ .route_topk = d.k.route_topk, .moe_compact = d.k.moe_compact, .moe_combine = d.k.moe_combine };
    return .{ .route_topk = kf.route_topk, .moe_compact = if (rows <= 16) kf.moe_compact else d.k.moe_compact, .moe_combine = kf.moe_combine };
}

/// Bit-exact QSA top-512 select: with the fast kernels, 4-launch radix past 512 blocks; else the stock select.
pub fn qsaSelect(d: anytype, q_fast: ?QsaScratch, sc: *anyopaque, pos0: usize, rows: usize, ids: *anyopaque, nkr: *anyopaque, spr: *anyopaque, nb_max: i32) !void {
    const pos0_i: i32 = @intCast(pos0);
    const complete_max = (pos0 + rows) / index_ratio;
    if (d.kf_ctrl != null and q_fast != null and complete_max > index_top) {
        const kf = d.kf_ctrl.?;
        const q = q_fast.?;
        const parts: u32 = @intCast(qsa_parts);
        const r_u: u32 = @intCast(rows);
        try d.launch(kf.qsa_hist, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.hist, nb_max });
        try d.launch(kf.qsa_collect, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.hist, q.cand, q.cnt, q.win, nb_max });
        try d.launch(kf.qsa_refine, .{ .x = r_u }, .{ pos0_i, q.hist, q.cand, q.cnt, q.win, q.meta, q.offs, nb_max });
        try d.launch(kf.qsa_emit, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.meta, q.offs, ids, nkr, spr, nb_max });
        return;
    }
    try d.launch(d.k.qsa_select, .{ .x = @intCast(rows) }, .{ sc, pos0_i, ids, nkr, spr, nb_max });
}
