//! Opt-in fast BF16 Q4-G32 1..16-row decode/verify kernels (`TF_XPU_FAST_Q4=1`) for Flash Next XPU.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const geometry = @import("xpu_shape.zig");
const environment = @import("sys").environment;

pub const max_rows: usize = 16;
pub const target_subgroups: usize = 2048;

pub const hc_down_ks: usize = 32;
pub const hc_upmix_ks: usize = 2;
pub const sh_up_ks: usize = 16;
pub const router_ks: usize = 32;
pub const moe_up_ks: usize = 8;
pub const moe_down_ks: usize = 4;

pub const wg_hc_down: u32 = hc_down_ks * 16;
pub const wg_hc_upmix: u32 = 4 * hc_upmix_ks * 16;
pub const wg_sh_up: u32 = 2 * sh_up_ks * 16;
pub const wg_router: u32 = router_ks * 16;
pub const wg_qmv: u32 = 128;
pub const wg_moe_up: u32 = 2 * moe_up_ks * 16;
pub const wg_moe_down: u32 = moe_down_ks * 16;

pub const fuse_wg_topk_compact_1: u32 = 16;
pub const fuse_wg_topk_compact_mr: u32 = 256;
pub const fuse_wg_up_all: u32 = 256;
pub const fuse_wg_down_combine_mr: u32 = 512;

pub fn fuseWgDownCombine1(topk: usize) u32 {
    return @intCast((topk + 1) * 4 * 16);
}

pub const Q4FastKernels = struct {
    hc_down_1: ze.H,
    hc_down_mr: ze.H,
    hc_upmix_1: ze.H,
    hc_upmix_mr: ze.H,
    sh_up_1: ze.H,
    sh_up_mr: ze.H,
    router_1: ze.H,
    router_mr: ze.H,
    qmv1_bf16: ze.H,
    qmv1_f32: ze.H,
    qmv16_bf16: ze.H,
    qmv16_f32: ze.H,
    moe_up_1: ze.H,
    moe_up_mr: ze.H,
    moe_down_1: ze.H,
    moe_down_mr: ze.H,
};

pub const FuseKernels = struct {
    topk_compact_1: ze.H,
    topk_compact_mr: ze.H,
    up_all_1: ze.H,
    up_all_mr: ze.H,
    down_combine_1: ze.H,
    down_combine_mr: ze.H,
};

pub fn enabledFrom(raw: ?[]const u8) !bool {
    return environment.value(bool, "TF_XPU_FAST_Q4", raw, false);
}

pub fn enabled() !bool {
    return environment.read(bool, "TF_XPU_FAST_Q4", false);
}

/// Only load Q4-G32 fast kernels when explicitly opted in and the checkpoint is MLX Q4 (never FP8 or TFQ).
pub fn shouldLoad(opt_in: bool, model: geometry.Shape) bool {
    return opt_in and model.format == .mlx_q4;
}

pub fn batch(dims: usize) usize {
    return dims / 32 / 16;
}

pub fn hcDownTiles(n_down: usize) u32 {
    return @intCast((n_down + 15) / 16);
}

pub fn hcUpmixTiles(up_n: usize) u32 {
    return @intCast(up_n / 64);
}

pub fn shUpTiles(sh_w: usize) u32 {
    return @intCast(sh_w / 16);
}

pub fn routerTiles(experts_n: usize) u32 {
    return @intCast((experts_n + 1 + 15) / 16);
}

pub fn moePairs(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(rows * @min(topk, local_e));
}

pub fn moeExperts(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(@min(rows * topk, local_e));
}

pub const Qmv = struct {
    ks: u32,
    x: u32,
};

pub fn qmvPlan(k: usize, n: usize) Qmv {
    const groups = k / 32;
    const tiles = (n + 15) / 16;
    var ks: usize = 1;
    while (ks < 8 and tiles * ks < target_subgroups and groups % (ks * 2) == 0 and groups / (ks * 2) >= 2) ks *= 2;
    const per_wg = 8 / ks;
    return .{ .ks = @intCast(ks), .x = @intCast((tiles + per_wg - 1) / per_wg) };
}

pub const Kernel = enum { hc_down, hc_upmix, sh_up, router, qmv, moe_up, moe_down };

pub fn slmBytes(k: Kernel, multi: bool) usize {
    const subgroups: usize = switch (k) {
        .hc_down => hc_down_ks,
        .hc_upmix => 4 * hc_upmix_ks,
        .sh_up => 2 * sh_up_ks,
        .router => router_ks,
        .qmv => wg_qmv / 16,
        .moe_up => 2 * moe_up_ks,
        .moe_down => moe_down_ks,
    };
    const rows: usize = if (multi) max_rows else 1;
    const ids: usize = if (multi and k == .moe_up) 32 * 4 else 0;
    return subgroups * rows * 16 * 4 + ids;
}

pub const MoePlan = struct {
    fused_route: bool,
    up_all: bool,
    down_combine: bool,
};

pub fn moePlan(rows: usize, fast: bool, fuse: bool, shared: bool) MoePlan {
    const fused_route = fuse and rows >= 1 and rows <= max_rows;
    const up_all = fused_route and fast and shared;
    return .{ .fused_route = fused_route, .up_all = up_all, .down_combine = up_all and rows == 1 };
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
    const mq = try d.g.module(if (is35) &kbin.flashnext35_q4fast else &kbin.flashnext_q4fast);
    d.kf_q4 = .{
        .hc_down_1 = try loadOne(d, mq, "fn_hc_down_1_fast", wg_hc_down),
        .hc_down_mr = try loadOne(d, mq, "fn_hc_down_mr", wg_hc_down),
        .hc_upmix_1 = try loadOne(d, mq, "fn_hc_upmix_1_fast", wg_hc_upmix),
        .hc_upmix_mr = try loadOne(d, mq, "fn_hc_upmix_mr", wg_hc_upmix),
        .sh_up_1 = try loadOne(d, mq, "fn_moe_sh_up_1_fast", wg_sh_up),
        .sh_up_mr = try loadOne(d, mq, "fn_moe_sh_up_mr", wg_sh_up),
        .router_1 = try loadOne(d, mq, "fn_router_1_fast", wg_router),
        .router_mr = try loadOne(d, mq, "fn_router_mr", wg_router),
        .qmv1_bf16 = try loadOne(d, mq, "fn_qmv1_bf16_fast", wg_qmv),
        .qmv1_f32 = try loadOne(d, mq, "fn_qmv1_f32_fast", wg_qmv),
        .qmv16_bf16 = try loadOne(d, mq, "fn_qmv16_bf16_fast", wg_qmv),
        .qmv16_f32 = try loadOne(d, mq, "fn_qmv16_f32_fast", wg_qmv),
        .moe_up_1 = try loadOne(d, mq, "fn_moe_up_1_fast", wg_moe_up),
        .moe_up_mr = try loadOne(d, mq, "fn_moe_up_mr", wg_moe_up),
        .moe_down_1 = try loadOne(d, mq, "fn_moe_down_1_fast", wg_moe_down),
        .moe_down_mr = try loadOne(d, mq, "fn_moe_down_mr", wg_moe_down),
    };
    const mf = try d.g.module(if (is35) &kbin.flashnext35_fusefast else &kbin.flashnext_fusefast);
    d.kf_fuse = .{
        .topk_compact_1 = try loadOne(d, mf, "fn_route_topk_compact_1_fast", fuse_wg_topk_compact_1),
        .topk_compact_mr = try loadOne(d, mf, "fn_route_topk_compact_mr_fast", fuse_wg_topk_compact_mr),
        .up_all_1 = try loadOne(d, mf, "fn_moe_up_all_1_fast", fuse_wg_up_all),
        .up_all_mr = try loadOne(d, mf, "fn_moe_up_all_mr_fast", fuse_wg_up_all),
        .down_combine_1 = try loadOne(d, mf, "fn_moe_down_combine_1_fast", fuseWgDownCombine1(d.model.topk)),
        .down_combine_mr = try loadOne(d, mf, "fn_moe_down_combine_mr_fast", fuse_wg_down_combine_mr),
    };
}

pub fn linear(d: anytype, q: anytype, x: *anyopaque, y: *anyopaque, rows: usize, f32_out: bool) !bool {
    const kf = d.kf_q4 orelse return false;
    if (rows > max_rows) return false;
    const plan = qmvPlan(q.k, q.n);
    const k_i: i32 = @intCast(q.k);
    const n_i: i32 = @intCast(q.n);
    const ks: i32 = @intCast(plan.ks);
    if (rows == 1) {
        const kern = if (f32_out) kf.qmv1_f32 else kf.qmv1_bf16;
        try d.launch(kern, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, ks });
    } else {
        const kern = if (f32_out) kf.qmv16_f32 else kf.qmv16_bf16;
        try d.launch(kern, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, @as(i32, @intCast(rows)), ks });
    }
    return true;
}

pub fn hcReadout(d: anytype, a: anytype, hc: anytype, rows: usize) !bool {
    const kf = d.kf_q4 orelse return false;
    if (rows > max_rows) return false;
    const ndn_i: i32 = @intCast(hc.n_down);
    const r_i: i32 = @intCast(rows);
    const down_args = .{ a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, ndn_i, hc.has_inj };
    const up_args = .{ a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed };
    if (rows == 1) {
        try d.launch(kf.hc_down_1, .{ .x = hcDownTiles(hc.n_down) }, down_args);
        try d.launch(kf.hc_upmix_1, .{ .x = hcUpmixTiles(hc.up.n) }, up_args);
    } else {
        try d.launch(kf.hc_down_mr, .{ .x = hcDownTiles(hc.n_down) }, down_args ++ .{r_i});
        try d.launch(kf.hc_upmix_mr, .{ .x = hcUpmixTiles(hc.up.n) }, up_args ++ .{r_i});
    }
    return true;
}

pub fn moeRank(d: anytype, a: anytype, lw: anytype, shp: anytype, rk: usize, rows: usize, out_f32: *anyopaque) !bool {
    const kf = d.kf_q4 orelse return false;
    if (rows > max_rows or a.sh_out_second != null) return false;
    const r_i: i32 = @intCast(rows);
    const first_e: i32 = @intCast(rk * shp.local_e);
    const local_e: i32 = @intCast(shp.local_e);
    const sh_w_i: i32 = @intCast(shp.sh_w);
    const rt = routerTiles(d.model.experts);
    if (rows == 1) {
        try d.launch(kf.router_1, .{ .x = rt }, .{ a.mixed, lw.router, a.router_l });
    } else {
        try d.launch(kf.router_mr, .{ .x = rt }, .{ a.mixed, lw.router, a.router_l, r_i });
    }
    const plan = moePlan(rows, true, d.kf_fuse != null, shp.sh_w > 0);
    const route = .{ a.router_l, a.picks, a.wts, a.active, a.exp_grp, a.n_act, a.row_list };
    if (plan.fused_route) {
        const fu = d.kf_fuse.?;
        if (rows == 1) {
            try d.launch(fu.topk_compact_1, .{ .x = 1 }, route ++ .{ first_e, local_e });
        } else {
            try d.launch(fu.topk_compact_mr, .{ .x = 1 }, route ++ .{ r_i, first_e, local_e });
        }
    } else {
        try d.launch(d.k.route_topk, .{ .x = @intCast(rows) }, .{ a.router_l, a.picks, a.wts });
        try d.launch(d.k.moe_compact, .{ .x = 1 }, .{ a.picks, a.active, a.exp_grp, a.n_act, a.row_list, r_i, first_e, local_e });
    }
    if (plan.down_combine) {
        try moeFused1(d, a, lw, shp, d.kf_fuse.?, out_f32);
        return true;
    }
    if (plan.up_all) try moeUpAllMr(d, a, lw, shp, d.kf_fuse.?, rows);
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    if (plan.up_all) {
        const experts = moeExperts(rows, d.model.topk, shp.local_e);
        try d.launch(kf.moe_down_mr, .{ .x = @intCast(d.model.hidden / 16), .y = experts }, .{
            a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
        });
    } else if (rows == 1) {
        const pairs = moePairs(rows, d.model.topk, shp.local_e);
        try d.launch(kf.moe_up_1, .{ .x = @intCast(d.model.expert_width / 16), .y = pairs }, .{
            a.mixed, a.active, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
        });
        try d.launch(kf.moe_down_1, .{ .x = @intCast(d.model.hidden / 16), .y = pairs }, .{
            a.moe_act, a.active, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
        });
    } else {
        const experts = moeExperts(rows, d.model.topk, shp.local_e);
        try d.launch(kf.moe_up_mr, .{ .x = @intCast(d.model.expert_width / 16), .y = experts }, .{
            a.mixed, a.active, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
        });
        try d.launch(kf.moe_down_mr, .{ .x = @intCast(d.model.hidden / 16), .y = experts }, .{
            a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
        });
    }
    if (shp.sh_w > 0) {
        if (!plan.up_all) {
            const sh_args = .{ a.mixed, lw.shared_gate.w.?, lw.shared_gate.s.?, lw.shared_gate.b.?, lw.shared_up.w.?, lw.shared_up.s.?, lw.shared_up.b.?, a.sh_act, sh_w_i };
            if (rows == 1) {
                try d.launch(kf.sh_up_1, .{ .x = shUpTiles(shp.sh_w) }, sh_args);
            } else {
                try d.launch(kf.sh_up_mr, .{ .x = shUpTiles(shp.sh_w) }, sh_args ++ .{r_i});
            }
        }
        _ = try linear(d, lw.shared_down.first, a.sh_act, a.sh_out, rows, true);
    }
    try d.launch(d.k.moe_combine, .{ .x = @intCast(d.model.hidden / 256), .y = @intCast(rows) }, .{
        a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(shp.sh_w > 0)), r_i,
    });
    return true;
}

fn moeFused1(d: anytype, a: anytype, lw: anytype, shp: anytype, fu: FuseKernels, out_f32: *anyopaque) !void {
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const sd = lw.shared_down.first;
    const plan = qmvPlan(sd.k, sd.n);
    const sh_up = .{ sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, @as(i32, @intCast(shp.sh_w)) };
    const sh_down = .{ a.sh_act, sd.w.?, sd.s.?, sd.b.?, out_f32, @as(i32, @intCast(sd.k)), @as(i32, @intCast(plan.ks)), @as(i32, 1) };
    const routed_up = .{ gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act };
    const routed_down = .{ a.row_list, a.wts, down.w.?, down.s.?, down.b.? };
    const up_tiles: u32 = @intCast(@max(d.model.expert_width, shp.sh_w) / 16);
    const pairs = moePairs(1, d.model.topk, shp.local_e);
    try d.launch(fu.up_all_1, .{ .x = up_tiles, .y = pairs + 1 }, .{ a.mixed, a.active, a.n_act } ++ routed_up ++ sh_up);
    try d.launch(fu.down_combine_1, .{ .x = @intCast(d.model.hidden / 16) }, .{ a.moe_act, a.active, a.n_act } ++ routed_down ++ sh_down);
}

fn moeUpAllMr(d: anytype, a: anytype, lw: anytype, shp: anytype, fu: FuseKernels, rows: usize) !void {
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const sh_up = .{ sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, @as(i32, @intCast(shp.sh_w)) };
    const routed_up = .{ gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act };
    const up_tiles: u32 = @intCast(@max(d.model.expert_width, shp.sh_w) / 16);
    const experts = moeExperts(rows, d.model.topk, shp.local_e);
    try d.launch(fu.up_all_mr, .{ .x = up_tiles, .y = experts + 1 }, .{ a.mixed, a.active, a.exp_grp, a.n_act } ++ routed_up ++ sh_up ++ .{@as(i32, @intCast(rows))});
}
