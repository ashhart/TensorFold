//! Opt-in 256-GRF BF16 Q4-G32 prefill GEMMs (`TF_XPU_FAST_PREFILL=1`) for Flash Next XPU rows > 16.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const geometry = @import("xpu_shape.zig");
const environment = @import("sys").environment;

pub const tile_rows: usize = 64;
pub const moe_rows: usize = 64;
pub const chunk_groups: usize = 2;
pub const qmm_swizzle: usize = 8;

pub const qmm_tiles: usize = 8;
pub const hc_upmix_tiles: usize = 2;
pub const moe_up_tiles: usize = 4;
pub const moe_down_tiles: usize = 8;
pub const sh_up_tiles: usize = 4;

pub const wg_qmm: u32 = 16 * qmm_tiles;
pub const wg_hc_upmix: u32 = 16 * 4 * hc_upmix_tiles;
pub const wg_hc_upmix_128: u32 = 256;
pub const wg_router_v2: u32 = 256;
pub const wg_moe_up: u32 = 16 * 2 * moe_up_tiles;
pub const wg_moe_down: u32 = 16 * moe_down_tiles;
pub const wg_sh_up: u32 = 16 * 2 * sh_up_tiles;
pub const wg_compact: u32 = 256;
pub const wg_gather_bf16: u32 = 64;
pub const wg_combine_128: u32 = 128;

pub fn hcDownTilesPerWg(low: usize) usize {
    return (low / 16 + 1 + 2) / 3;
}

pub fn wgHcDown(low: usize) u32 {
    return @intCast(16 * hcDownTilesPerWg(low));
}

pub fn rowTiles(rows: usize) u32 {
    return @intCast((rows + tile_rows - 1) / tile_rows);
}

pub fn qmmX(n: usize) u32 {
    return @intCast(((n + 15) / 16 + qmm_tiles - 1) / qmm_tiles);
}

pub const QmmTile = struct { col: usize, row: usize };

pub fn qmmTile(nx: usize, ny: usize, gx: usize, gy: usize) QmmTile {
    const id = gy * nx + gx;
    const band = id / (qmm_swizzle * nx);
    const rows = @min(qmm_swizzle, ny - band * qmm_swizzle);
    const in = id - band * qmm_swizzle * nx;
    return .{ .col = in / rows, .row = band * qmm_swizzle + in % rows };
}

pub fn hcDownX(n_down: usize, per_wg: usize) u32 {
    return @intCast(((n_down + 15) / 16 + per_wg - 1) / per_wg);
}

pub fn hcUpmixX(up_n: usize) u32 {
    return @intCast(up_n / 64 / hc_upmix_tiles);
}

pub fn hcUpmixPre128X(up_n: usize) u32 {
    return @intCast(up_n / 256);
}

pub fn hcUpmixPre128Y(rows: usize) u32 {
    return @intCast((rows + 31) / 32);
}

pub fn routerV2X(experts: usize) u32 {
    return @intCast((experts / 16 + 1 + 3) / 4);
}

pub fn routerV2Y(rows: usize) u32 {
    return @intCast((rows + 127) / 128);
}

pub fn moeUpX(moe_w: usize) u32 {
    return @intCast(moe_w / 16 / moe_up_tiles);
}

pub fn moeDownX(dims: usize) u32 {
    return @intCast(dims / 16 / moe_down_tiles);
}

pub fn shUpX(sh_w: usize) u32 {
    return @intCast((sh_w / 16 + sh_up_tiles - 1) / sh_up_tiles);
}

pub fn moeGroups(rows: usize, topk: usize, local_e: usize) u32 {
    const pairs = rows * @min(topk, local_e);
    return @intCast(@min(pairs, local_e + pairs / moe_rows));
}

pub fn moePairs(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(rows * @min(topk, local_e));
}

pub fn expGrp64(le: usize, m: usize, p0: usize) u32 {
    return @intCast((le << 23) | (m << 16) | p0);
}

pub const Kernels = struct {
    qmm_bf16: ze.H,
    qmm_f32: ze.H,
    hc_down: ze.H,
    hc_upmix: ze.H,
    moe_up: ze.H,
    moe_down: ze.H,
    sh_up: ze.H,
    moe_compact64: ze.H,
    moe_gather_bf16: ze.H,
    router_v2: ze.H,
    moe_combine_128: ze.H,
    hcd_tiles: usize,
};

pub fn enabledFrom(raw: ?[]const u8) !bool {
    return environment.value(bool, "TF_XPU_FAST_PREFILL", raw, false);
}

pub fn enabled() !bool {
    return environment.read(bool, "TF_XPU_FAST_PREFILL", false);
}

/// Only load BF16 Q4-G32 prefill kernels when opted in and checkpoint is MLX Q4 (never FP8 or TFQ).
pub fn shouldLoad(opt_in: bool, model: geometry.Shape) bool {
    return opt_in and model.format == .mlx_q4;
}

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
    try d.g.indirect(k);
    return k;
}

pub fn loadIfEnabled(d: anytype, opt_in: bool) !void {
    if (!shouldLoad(opt_in, d.model)) return;
    const is35 = d.model.layers == 40;
    const m = try d.g.module(if (is35) &kbin.flashnext35_prefillfast else &kbin.flashnext_prefillfast);
    d.kf_prefill = .{
        .qmm_bf16 = try loadOne(d, m, "fn_qmm_bf16_fast", wg_qmm),
        .qmm_f32 = try loadOne(d, m, "fn_qmm_f32_fast", wg_qmm),
        .hc_down = try loadOne(d, m, "fn_hc_down_wide_fast", wgHcDown(d.model.low)),
        .hc_upmix = try loadOne(d, d.base_mod, "fn_hc_upmix_pre128", wg_hc_upmix_128),
        .moe_up = try loadOne(d, m, "fn_moe_up_dpas_fast", wg_moe_up),
        .moe_down = try loadOne(d, m, "fn_moe_down_dpas_fast", wg_moe_down),
        .sh_up = try loadOne(d, m, "fn_moe_sh_up_dpas_fast", wg_sh_up),
        .moe_compact64 = try loadOne(d, m, "fn_moe_compact64", wg_compact),
        .moe_gather_bf16 = try loadOne(d, m, "fn_moe_gather_bf16", wg_gather_bf16),
        .router_v2 = try loadOne(d, m, "fn_router_dpas_v2", wg_router_v2),
        .moe_combine_128 = try loadOne(d, d.base_mod, "fn_moe_combine_128", wg_combine_128),
        .hcd_tiles = hcDownTilesPerWg(d.model.low),
    };
}

pub fn linear(d: anytype, q: anytype, x: *anyopaque, y: *anyopaque, rows: usize, f32_out: bool) !bool {
    const kp = d.kf_prefill orelse return false;
    if (rows <= 16) return false;
    const kern = if (f32_out) kp.qmm_f32 else kp.qmm_bf16;
    try d.launch(kern, .{ .x = qmmX(q.n), .y = rowTiles(rows) }, .{
        q.w.?, q.s.?, q.b.?, x, y, @as(i32, @intCast(q.k)), @as(i32, @intCast(q.n)), @as(i32, @intCast(rows)),
    });
    return true;
}

pub fn hcReadout(d: anytype, a: anytype, hc: anytype, rows: usize) !bool {
    const kp = d.kf_prefill orelse return false;
    if (rows <= 16) return false;
    const r_i: i32 = @intCast(rows);
    const ndn_i: i32 = @intCast(hc.n_down);
    const yt = rowTiles(rows);
    try d.launch(kp.hc_down, .{ .x = hcDownX(hc.n_down, kp.hcd_tiles), .y = yt }, .{
        a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj,
    });
    try d.launch(kp.hc_upmix, .{ .x = hcUpmixPre128X(hc.up.n), .y = hcUpmixPre128Y(rows) }, .{
        a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i,
    });
    return true;
}

pub fn moeRank(d: anytype, a: anytype, lw: anytype, shp: anytype, rk: usize, rows: usize, out_f32: *anyopaque) !bool {
    const kp = d.kf_prefill orelse return false;
    if (rows <= 16 or a.sh_out_second != null) return false;
    const r_i: i32 = @intCast(rows);
    const first_e: i32 = @intCast(rk * shp.local_e);
    const local_e: i32 = @intCast(shp.local_e);
    const sh_w_i: i32 = @intCast(shp.sh_w);
    const has_sh = shp.sh_w > 0;

    try d.launch(kp.router_v2, .{ .x = routerV2X(d.model.experts), .y = routerV2Y(rows) }, .{
        a.mixed, lw.router, a.router_l, r_i,
    });
    try d.launch(d.k.route_topk, .{ .x = @intCast(rows) }, .{ a.router_l, a.picks, a.wts });
    try d.launch(kp.moe_compact64, .{ .x = 1 }, .{ a.picks, a.active, a.exp_grp, a.n_act, a.row_list, r_i, first_e, local_e });

    const groups = moeGroups(rows, d.model.topk, shp.local_e);
    const pairs = moePairs(rows, d.model.topk, shp.local_e);
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    try d.launch(kp.moe_gather_bf16, .{ .x = pairs }, .{ a.mixed, a.active, a.n_act, a.moe_down });
    try d.launch(kp.moe_up, .{ .x = moeUpX(d.model.expert_width), .y = groups }, .{
        a.moe_down, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
    });
    try d.launch(kp.moe_down, .{ .x = moeDownX(d.model.hidden), .y = groups }, .{
        a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
    });
    if (has_sh) {
        try d.launch(kp.sh_up, .{ .x = shUpX(shp.sh_w), .y = rowTiles(rows) }, .{
            a.mixed, lw.shared_gate.w.?, lw.shared_gate.s.?, lw.shared_gate.b.?, lw.shared_up.w.?, lw.shared_up.s.?, lw.shared_up.b.?, a.sh_act, sh_w_i, r_i,
        });
        _ = try linear(d, lw.shared_down.first, a.sh_act, a.sh_out, rows, true);
    }
    try d.launch(kp.moe_combine_128, .{ .x = @intCast(d.model.hidden / 256), .y = @intCast(rows) }, .{
        a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(has_sh)), r_i,
    });
    return true;
}
