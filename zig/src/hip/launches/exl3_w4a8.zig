//! Opt-in EXL3 W4A8 INT8 WMMA prefill & grouped MoE launches (exl3_w4a8.hip, gfx1201 only, KL-gated).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const launch = @import("../launch.zig");
const pre = @import("exl3_prefill.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const widths = exl3.widths;
pub const moe_tile: usize = 256;
pub const dense_bm: usize = 256;
pub const max_group: usize = 4;
pub const route_segs: usize = 128;

/// Opt-in EXL3 W4A8 INT8 prefill mode (off by default; bound once at Launcher.load).
pub const Mode = enum { off, moe, on };

/// Load-time bound EXL3 prefill adapter: routes eligible prefill matmuls to W4A8 INT8 WMMA on gfx1201 only.
pub const Adapter = struct {
    mode: Mode = .off,
    wmma12: bool = false,

    pub fn bind(want: Mode, has_wmma12: bool) Adapter {
        return .{ .mode = if (has_wmma12) want else .off, .wmma12 = has_wmma12 };
    }

    pub fn moeInt8(a: Adapter) bool {
        return a.mode != .off;
    }

    pub fn denseInt8(a: Adapter) bool {
        return a.mode == .on;
    }
};

/// Conservative R9700 INT8 WMMA budget per launch to stay safely under the 1.000 ms MES gang quantum.
pub const sub_ms_target: f64 = 0.70;
const est_tops: f64 = 160.0;
const est_tops_moe: f64 = 175.0;
const est_bw_gbs: f64 = 420.0;

pub const Fns = struct {
    rot_in_group: Function,
    moe_rot_in: Function,
    moe_rot_in_tok: Function,
    quant_rows: Function,
    silu_rot_in: Function,
    moe_silu_rot_in: Function,
    route_hist: Function,
    route_scan: Function,
    route_scatter: Function,
    moe_gateup: [widths.len]Function,
    moe_gateup_split: [widths.len]Function,
    moe_down: [widths.len]Function,
    dense: [widths.len]Function,
    dense_group: [widths.len]Function,
    acc: @import("exl3_w4a8_rot.zig").AccFns,

    pub fn load(mod: Module) Error!Fns {
        var f: Fns = .{
            .rot_in_group = try mod.function("tf_exl3_w4a8_rot_in_group"),
            .moe_rot_in = try mod.function("tf_exl3_w4a8_moe_rot_in"),
            .moe_rot_in_tok = try mod.function("tf_exl3_w4a8_moe_rot_in_tok"),
            .quant_rows = try mod.function("tf_exl3_w4a8_quant_rows"),
            .silu_rot_in = try mod.function("tf_exl3_w4a8_silu_rot_in"),
            .moe_silu_rot_in = try mod.function("tf_exl3_w4a8_moe_silu_rot_in"),
            .route_hist = try mod.function("tf_exl3_w4a8_route_hist"),
            .route_scan = try mod.function("tf_exl3_w4a8_route_scan"),
            .route_scatter = try mod.function("tf_exl3_w4a8_route_scatter"),
            .moe_gateup = undefined,
            .moe_gateup_split = undefined,
            .moe_down = undefined,
            .dense = undefined,
            .dense_group = undefined,
            .acc = try @import("exl3_w4a8_rot.zig").AccFns.load(mod),
        };
        inline for (widths, 0..) |k2, i| {
            f.moe_gateup[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_moe_gateup_k{d}", .{k2}));
            f.moe_gateup_split[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_moe_gateup_split_k{d}", .{k2}));
            f.moe_down[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_moe_down_k{d}", .{k2}));
            f.dense[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_dense_k{d}", .{k2}));
            f.dense_group[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_dense_group_k{d}", .{k2}));
        }
        return f;
    }
};

pub fn estimateMs(flops: f64, bytes: f64) f64 {
    return @max(flops / (est_tops * 1e9), bytes / (est_bw_gbs * 1e6));
}

pub fn subMsRowSlice(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    if (rows <= dense_bm) return rows;
    const f_r: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_r * f_n * f_k;
    const bytes = f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateMs(flops, bytes);
    const max_rows = most_yz * dense_bm;
    if (est <= target_ms) return @min(rows, max_rows);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    return @min(max_rows, @max(dense_bm, cdiv(cdiv(rows, slices), dense_bm) * dense_bm));
}

pub fn subMsNBlockSlice(rows: usize, n_blocks: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    if (n_blocks <= 1) return n_blocks;
    const f_r: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_blocks * 128);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_r * f_n * f_k;
    const bytes = f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateMs(flops, bytes);
    if (est <= target_ms) return n_blocks;
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    return @max(1, cdiv(n_blocks, slices));
}

pub fn subMsItemSlice(max_items: usize, pairs: usize, n: usize, k: usize, halves: u32, mats: usize, out_bytes: usize, target_ms: f64) usize {
    if (max_items <= 1) return max_items;
    const f_p: f64 = @floatFromInt(pairs);
    const f_n: f64 = @floatFromInt(n);
    const f_k: f64 = @floatFromInt(k);
    const f_m: f64 = @floatFromInt(mats);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_m * f_p * f_n * f_k;
    const active_e: f64 = @floatFromInt(@min(max_items, 257));
    const bytes = f_m * f_p * f_k + active_e * f_m * f_n * f_k * (f_h / 16.0) + f_p * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = @max(flops / (est_tops_moe * 1e9), bytes / (est_bw_gbs * 1e6));
    if (est <= target_ms) return @min(max_items, most_yz);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    const eff_items = @min(max_items, cdiv(pairs, moe_tile) + 128);
    return @min(most_yz, @max(1, cdiv(eff_items, slices)));
}

pub const RotGroupArgs = extern struct {
    x: u64,
    x_kind: c_int,
    suh: [max_group]u64,
    xq: [max_group]u64,
    x_scale: [max_group]u64,
    x_sum: [max_group]u64,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
};

pub const MoeRotInArgs = extern struct {
    x: u64,
    x_kind: c_int,
    items: u64,
    item_count: u64,
    members: u64,
    suh_g: u64,
    suh_u: u64,
    xg_q: u64,
    xg_scale: u64,
    xg_sum: u64,
    xu_q: u64,
    xu_scale: u64,
    xu_sum: u64,
    k: c_int,
    x_div: c_int,
    item_start: c_int,
};

pub const DenseMat = extern struct {
    xq: u64,
    x_scale: u64,
    x_sum: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    y: u64,
    y_kind: c_int,
    n: c_int,
};

pub const DenseArgs = extern struct {
    mat: DenseMat,
    m: c_int,
    k: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
};

pub const DenseGroupArgs = extern struct {
    mats: [max_group]DenseMat,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
};

pub const MoeGateUpArgs = extern struct {
    xg_q: u64,
    xg_scale: u64,
    xg_sum: u64,
    xu_q: u64,
    xu_scale: u64,
    xu_sum: u64,
    tg_base: u64,
    tu_base: u64,
    tg_ptrs: u64,
    tu_ptrs: u64,
    stride_e: i64,
    stride_k: i64,
    stride_nb: i64,
    items: u64,
    item_count: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k: c_int,
    n: c_int,
    limit: f32,
    act_mode: c_int,
    item_start: c_int,
};

pub const MoeDownArgs = extern struct {
    xd_q: u64,
    xd_scale: u64,
    xd_sum: u64,
    td_base: u64,
    td_ptrs: u64,
    stride_e: i64,
    stride_k: i64,
    stride_nb: i64,
    items: u64,
    item_count: u64,
    members: u64,
    svh_d: u64,
    y: u64,
    y_kind: c_int,
    k: c_int,
    d: c_int,
    item_start: c_int,
};

pub fn rotInGroup(l: *const Launcher, args: RotGroupArgs, row_count: usize, s: S) Error!void {
    if (args.count < 1 or args.count > max_group or row_count == 0) return invalid("exl3 w4a8 rot_in_group");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), 128) or args.x_kind < 0 or args.x_kind > 2)
        return invalid("exl3 w4a8 rot_in_group shape");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.rot_in_group, dim(row_count, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Sub-1 ms chunked `rotInGroup` (prevents MES cliff at M=8K/32K).
pub fn rotInGroupSubMs(l: *const Launcher, args: RotGroupArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    const cnt: usize = @intCast(args.count);
    const x_b: f64 = if (args.x_kind == 0) 4.0 else 2.0;
    const bytes = @as(f64, @floatFromInt(m_total)) * @as(f64, @floatFromInt(k)) * (x_b + @as(f64, @floatFromInt(cnt)));
    const est = estimateMs(0, bytes);
    const slice = if (est <= sub_ms_target or m_total <= 256)
        m_total
    else
        @max(256, cdiv(m_total, @as(usize, @intFromFloat(@ceil(est / sub_ms_target)))));
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = m_total;
    while (r < r_end) : (r += slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        try rotInGroup(l, cur, @min(slice, r_end - r), s);
        launches += 1;
    }
    return launches;
}

/// Scratch bytes required by `moeRouteFast` (`route_segs * experts * 4`).
pub fn routeScratchBytes(experts: usize) usize {
    return route_segs * experts * @sizeOf(i32);
}

/// Parallel 128-WG deterministic MoE route (bit-exact with `pre.moeRoute`; emits optional `inv_pos[p] = dst`).
pub fn moeRouteFastInv(
    l: *const Launcher,
    pick: u64,
    pairs: usize,
    experts: usize,
    tile: usize,
    scratch: u64,
    members: u64,
    inv_pos: u64,
    items: u64,
    item_count: u64,
    max_items: usize,
    s: S,
) Error!void {
    if (pairs == 0 or experts == 0 or tile == 0 or max_items == 0 or experts > 512 or experts * 12 + 64 > 64 * 1024)
        return invalid("exl3 w4a8 moe_route_fast");
    var a1: Args = .{};
    try a1.add(pick);
    try a1.add(@as(c_int, @intCast(pairs)));
    try a1.add(@as(c_int, @intCast(experts)));
    try a1.add(scratch);
    try l.go(l.exl3_w4a8.route_hist, dim(route_segs, 1, 1), dim(256, 1, 1), @intCast(experts * 4), s, &a1);
    var a2: Args = .{};
    try a2.add(scratch);
    try a2.add(@as(c_int, @intCast(experts)));
    try a2.add(@as(c_int, @intCast(tile)));
    try a2.add(items);
    try a2.add(item_count);
    try a2.add(@as(c_int, @intCast(max_items)));
    try l.go(l.exl3_w4a8.route_scan, dim(1, 1, 1), dim(256, 1, 1), @intCast(3 * experts * 4), s, &a2);
    var a3: Args = .{};
    try a3.add(pick);
    try a3.add(@as(c_int, @intCast(pairs)));
    try a3.add(@as(c_int, @intCast(experts)));
    try a3.add(scratch);
    try a3.add(members);
    try a3.add(inv_pos);
    try l.go(l.exl3_w4a8.route_scatter, dim(route_segs, 1, 1), dim(256, 1, 1), @intCast((experts + 512) * 4), s, &a3);
}

pub fn moeRouteFast(l: *const Launcher, pick: u64, pairs: usize, experts: usize, tile: usize, scratch: u64, members: u64, items: u64, item_count: u64, max_items: usize, s: S) Error!void {
    return moeRouteFastInv(l, pick, pairs, experts, tile, scratch, members, 0, items, item_count, max_items, s);
}

pub fn moeRotIn(l: *const Launcher, args: MoeRotInArgs, item_slice: usize, s: S) Error!void {
    if (!exl3.fits(1, @intCast(args.k), 128) or args.x_kind < 0 or args.x_kind > 2 or item_slice == 0)
        return invalid("exl3 w4a8 moe_rot_in");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_rot_in, dim(4, item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeRotInSubMs(l: *const Launcher, args: MoeRotInArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const f_p: f64 = @floatFromInt(pairs);
    const f_k: f64 = @floatFromInt(@as(usize, @intCast(args.k)));
    const mats: f64 = if (args.xu_q != 0) 2.0 else 1.0;
    const bytes = f_p * f_k * (mats + 0.15);
    const est = estimateMs(0, bytes);
    const raw_slice = if (est <= sub_ms_target or max_items <= 1) max_items else @max(1, cdiv(max_items, @as(usize, @intFromFloat(@ceil(est / sub_ms_target)))));
    const slice = @min(most_yz, raw_slice);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        var cur = args;
        cur.item_start = @intCast(start);
        try moeRotIn(l, cur, @min(slice, stop - start), s);
        launches += 1;
    }
    return launches;
}

pub fn quantRows(l: *const Launcher, src: u64, src_kind: c_int, dst_q: u64, dst_scale: u64, dst_sum: u64, rows: usize, n: usize, s: S) Error!void {
    if (!exl3.fits(rows, n, 128) or src_kind < 0 or src_kind > 2) return invalid("exl3 w4a8 quant_rows");
    var a: Args = .{};
    try a.add(src);
    try a.add(src_kind);
    try a.add(dst_q);
    try a.add(dst_scale);
    try a.add(dst_sum);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3_w4a8.quant_rows, dim(cdiv(rows, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Sub-1 ms chunked `quantRows` (prevents MES cliff at M=32K MoE pairs).
pub fn quantRowsSubMs(l: *const Launcher, src: u64, src_kind: c_int, dst_q: u64, dst_scale: u64, dst_sum: u64, rows: usize, n: usize, s: S) Error!usize {
    const src_b: usize = if (src_kind == 0) 4 else 2;
    const bytes = @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(src_b + 1));
    const est = estimateMs(0, bytes);
    const slice = if (est <= sub_ms_target or rows <= 1024)
        rows
    else
        @max(1024, cdiv(rows, @as(usize, @intFromFloat(@ceil(est / sub_ms_target)))));
    var launches: usize = 0;
    var r: usize = 0;
    while (r < rows) : (r += slice) {
        const cur = @min(slice, rows - r);
        try quantRows(l, src + r * n * src_b, src_kind, dst_q + r * n, dst_scale + r * 4, dst_sum + r * 4, cur, n, s);
        launches += 1;
    }
    return launches;
}

pub fn siluRotIn(l: *const Launcher, gate: u64, up: u64, src_kind: c_int, suh: u64, dst_q: u64, dst_scale: u64, dst_sum: u64, rows: usize, n: usize, s: S) Error!void {
    if (!exl3.fits(rows, n, 128) or src_kind < 0 or src_kind > 2) return invalid("exl3 w4a8 silu_rot_in");
    var a: Args = .{};
    try a.add(gate);
    try a.add(up);
    try a.add(src_kind);
    try a.add(suh);
    try a.add(dst_q);
    try a.add(dst_scale);
    try a.add(dst_sum);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3_w4a8.silu_rot_in, dim(cdiv(rows, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Sub-1 ms chunked `siluRotIn` (fuses shared expert `silu_mul` + `rot_in_group` into one barrier-free launch).
pub fn siluRotInSubMs(l: *const Launcher, gate: u64, up: u64, src_kind: c_int, suh: u64, dst_q: u64, dst_scale: u64, dst_sum: u64, rows: usize, n: usize, s: S) Error!usize {
    const src_b: usize = if (src_kind == 0) 4 else 2;
    const bytes = @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(2 * src_b + 1));
    const est = estimateMs(0, bytes);
    const slice = if (est <= sub_ms_target or rows <= 1024)
        rows
    else
        @max(1024, cdiv(rows, @as(usize, @intFromFloat(@ceil(est / sub_ms_target)))));
    var launches: usize = 0;
    var r: usize = 0;
    while (r < rows) : (r += slice) {
        const cur = @min(slice, rows - r);
        try siluRotIn(l, gate + r * n * src_b, up + r * n * src_b, src_kind, suh, dst_q + r * n, dst_scale + r * 4, dst_sum + r * 4, cur, n, s);
        launches += 1;
    }
    return launches;
}

pub fn moeGateUp(l: *const Launcher, halves: u32, args: MoeGateUpArgs, item_slice: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 moe_gateup width");
    if (!exl3.fits(1, @intCast(args.k), @intCast(args.n)) or item_slice == 0)
        return invalid("exl3 w4a8 moe_gateup");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_gateup[wi], dim(@as(usize, @intCast(args.n)) / 128, item_slice, 1), dim(512, 1, 1), 0, s, &a);
}

pub fn moeGateUpSubMs(l: *const Launcher, halves: u32, args: MoeGateUpArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const slice = subMsItemSlice(max_items, pairs, @intCast(args.n), @intCast(args.k), halves, 2, 2, sub_ms_target);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        const cnt = @min(slice, stop - start);
        var cur = args;
        cur.item_start = @intCast(start);
        try moeGateUp(l, halves, cur, cnt, s);
        launches += 1;
    }
    return launches;
}

pub fn moeDown(l: *const Launcher, halves: u32, args: MoeDownArgs, item_slice: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 moe_down width");
    const d: usize = @intCast(args.d);
    if (!exl3.fits(1, @intCast(args.k), d) or (args.y_kind != 0 and args.y_kind != 2) or item_slice == 0)
        return invalid("exl3 w4a8 moe_down");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_down[wi], dim(d / 128, item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeDownSubMs(l: *const Launcher, halves: u32, args: MoeDownArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const out_b: usize = if (args.y_kind == 0) 4 else 2;
    const slice = subMsItemSlice(max_items, pairs, @intCast(args.d), @intCast(args.k), halves, 1, out_b, sub_ms_target);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        const cnt = @min(slice, stop - start);
        var cur = args;
        cur.item_start = @intCast(start);
        try moeDown(l, halves, cur, cnt, s);
        launches += 1;
    }
    return launches;
}

pub fn dense(l: *const Launcher, halves: u32, args: DenseArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 dense width");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.mat.n)) or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 w4a8 dense");
    if (args.mat.y_kind != 0 and args.mat.y_kind != 2) return invalid("exl3 w4a8 dense kind");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.dense[wi], dim(nb_count, cdiv(@as(usize, @intCast(args.m_count)), dense_bm), 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseSubMs(l: *const Launcher, halves: u32, args: DenseArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n_blocks: usize = @as(usize, @intCast(args.mat.n)) / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.mat.y_kind == 0) 4 else 2;
    const m_slice = subMsRowSlice(m_total, n_blocks * 128, k, halves, out_b, sub_ms_target);
    const nb_slice = subMsNBlockSlice(m_slice, n_blocks, k, halves, out_b, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        const cur_m = @min(m_slice, r_end - r);
        var nb: usize = @intCast(args.nb0);
        const nb_end = nb + n_blocks;
        while (nb < nb_end) : (nb += nb_slice) {
            var cur = args;
            cur.nb0 = @intCast(nb);
            cur.m0 = @intCast(r);
            cur.m_count = @intCast(cur_m);
            try dense(l, halves, cur, @min(nb_slice, nb_end - nb), s);
            launches += 1;
        }
    }
    return launches;
}

pub fn denseGroup(l: *const Launcher, halves: u32, args: DenseGroupArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 dense_group width");
    if (args.count < 1 or args.count > max_group or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 w4a8 dense_group");
    const m: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    for (0..@intCast(args.count)) |i| {
        if (!exl3.fits(m, k, @intCast(args.mats[i].n))) return invalid("exl3 w4a8 dense_group shape");
        if (args.mats[i].y_kind != 0 and args.mats[i].y_kind != 2) return invalid("exl3 w4a8 dense_group kind");
    }
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.dense_group[wi], dim(nb_count, cdiv(@as(usize, @intCast(args.m_count)), dense_bm), 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseGroupSubMs(l: *const Launcher, halves: u32, args: DenseGroupArgs, s: S) Error!usize {
    var n_total: usize = 0;
    for (0..@intCast(args.count)) |i| n_total += @intCast(args.mats[i].n);
    const nb_total = n_total / 128;
    const m_total: usize = @intCast(args.m_count);
    const m_slice = subMsRowSlice(m_total, n_total, @intCast(args.k), halves, 2, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        try denseGroup(l, halves, cur, nb_total, s);
        launches += 1;
    }
    return launches;
}

test "exl3 w4a8: ABI sizes, 257-expert route LDS, and mul1_u24 exact identity" {
    _ = @import("exl3_w4a8_rot.zig");
    try std.testing.expect(@sizeOf(MoeRotInArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeGateUpArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeDownArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(RotGroupArgs) <= Args.max_bytes);
    try std.testing.expect(pre.moeRouteSharedBytes(257) <= 64 * 1024);
    try std.testing.expectEqual(@as(usize, 257 + (8192 * 9) / moe_tile), pre.moeCapacity(8192 * 9, 257, moe_tile));
    const cap_32k9 = pre.moeCapacity(32768 * 9, 256, moe_tile);
    try std.testing.expect(subMsItemSlice(cap_32k9, 32768 * 9, 512, 2048, 8, 2, 2, sub_ms_target) <= most_yz);
    try std.testing.expect(subMsItemSlice(most_yz + 100, 128, 128, 128, 8, 1, 2, 1e9) <= most_yz);
    // Exhaustive check across all 65,536 16-bit trellis states: mul1_u24 == w * 0x83DCD12D and uint8 error bound.
    var max_err: f64 = 0;
    var sum_sq: f64 = 0;
    const k_scale: f64 = 0.00676727294921875;
    const k_bias: f64 = -10.3828125;
    const k_w8_s: f64 = 4.0 * k_scale;
    const k_w8_b: f64 = 1024.0 * k_scale + k_bias - 0.5 * k_scale;
    for (0..65536) |wi| {
        const w: u32 = @intCast(wi);
        const exact = w *% 0x83DCD12D;
        const lo = (w *% 0x00DCD12D);
        const hi = (w *% 0x83);
        const mul_u24 = lo +% (hi << 24);
        try std.testing.expectEqual(exact, mul_u24);
        const bsum: u32 = (exact & 0xff) + ((exact >> 8) & 0xff) + ((exact >> 16) & 0xff) + ((exact >> 24) & 0xff);
        const q: u32 = (bsum + 2) >> 2;
        try std.testing.expect(q <= 255);
        const w_fp16: f64 = @floatCast(@as(f16, @floatCast(@mulAdd(f64, @as(f64, @floatFromInt(1024 + bsum)), k_scale, k_bias))));
        const w_u8: f64 = k_w8_s * @as(f64, @floatFromInt(q)) + k_w8_b;
        const err = @abs(w_fp16 - w_u8);
        max_err = @max(max_err, err);
        sum_sq += err * err;
    }
    const rms = @sqrt(sum_sq / 65536.0);
    // Bounded 2-LSB quantization (1021 mul1 levels -> 256 uint8 levels: NOT lossless, max <= 0.016, RMS < 0.009).
    try std.testing.expect(max_err < 0.018);
    try std.testing.expect(rms < 0.009);
}
