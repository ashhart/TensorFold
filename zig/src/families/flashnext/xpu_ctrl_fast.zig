//! Bit-exact fast QSA single-launch SLM top-512 select and MoE control dispatch for Flash Next XPU.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");

pub const qsa_bins: usize = 2048;
pub const index_ratio: usize = 4;
pub const index_top: usize = 512;

pub const Kernels = struct {
    route_topk: ze.H,
    moe_compact: ze.H,
    moe_combine: ze.H,
    qsa_topk512: ze.H,
};

pub fn loadKernels(d: anytype) !Kernels {
    const m = try d.g.module(if (d.model.layers == 40) &kbin.flashnext35_ctrlfast else &kbin.flashnext_ctrlfast);
    return .{
        .route_topk = try loadOne(d, m, "fn_route_topk_fast", 16),
        .moe_compact = try loadOne(d, m, "fn_moe_compact_fast", 256),
        .moe_combine = try loadOne(d, m, "fn_moe_combine_fast", 64),
        .qsa_topk512 = try loadOne(d, m, "fn_qsa_topk512_select", 256),
    };
}

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
    try d.g.indirect(k);
    return k;
}

/// Router top-k, MoE compact and combine: the fast kernels when loaded (compact up to 16 rows), else main's.
pub fn moeKernels(d: anytype, rows: usize) struct { route_topk: ze.H, moe_compact: ze.H, moe_combine: ze.H } {
    const kf = d.kf_ctrl orelse return .{ .route_topk = d.k.route_topk, .moe_compact = d.k.moe_compact, .moe_combine = d.k.moe_combine };
    return .{ .route_topk = kf.route_topk, .moe_compact = if (rows <= 16) kf.moe_compact else d.k.moe_compact, .moe_combine = kf.moe_combine };
}

/// Bit-exact QSA top-512 select: single-launch SLM selector past 512 blocks when fast kernels loaded, else stock.
pub fn qsaSelect(d: anytype, sc: *anyopaque, pos0: usize, rows: usize, ids: *anyopaque, nkr: *anyopaque, spr: *anyopaque, nb_max: i32) !void {
    const pos0_i: i32 = @intCast(pos0);
    const complete_max = (pos0 + rows) / index_ratio;
    if (d.kf_ctrl) |kf| if (complete_max > index_top) {
        try d.launch(kf.qsa_topk512, .{ .x = @intCast(rows) }, .{ sc, pos0_i, ids, nkr, spr, nb_max });
        return;
    };
    try d.launch(d.k.qsa_select, .{ .x = @intCast(rows) }, .{ sc, pos0_i, ids, nkr, spr, nb_max });
}
