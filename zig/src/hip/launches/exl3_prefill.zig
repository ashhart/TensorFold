//! EXL3 prefill and grouped MoE launches (exl3_moe.hip, exl3_dense.hip), with sub-1 ms MES launch slicing.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const launch = @import("../launch.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const widths = exl3.widths;
pub const moe_tile: usize = 128;
pub const dense_bm: usize = 256;
pub const gateup_bm: usize = 128;
pub const max_group: usize = 4;

/// Conservative R9700 budget per launch to stay safely under the 1.000 ms MES gang quantum.
pub const sub_ms_target: f64 = 0.78;
const est_tflops: f64 = 78.0;
const est_dense_tflops: f64 = 115.0;
const est_bw_gbs: f64 = 480.0;

pub const Fns = struct {
    moe_route: Function,
    moe_rot_in: Function,
    moe_combine: Function,
    moe_gateup: [widths.len]Function,
    moe_down: [widths.len]Function,
    rot_in_group: Function,
    dense: [widths.len]Function,
    dense_group: [widths.len]Function,
    dense_gateup: [widths.len]Function,

    pub fn load(moe_mod: Module, dense_mod: Module) Error!Fns {
        var f: Fns = .{
            .moe_route = try moe_mod.function("tf_exl3_moe_route"),
            .moe_rot_in = try moe_mod.function("tf_exl3_moe_rot_in"),
            .moe_combine = try moe_mod.function("tf_exl3_moe_combine"),
            .moe_gateup = undefined,
            .moe_down = undefined,
            .rot_in_group = try dense_mod.function("tf_exl3_rot_in_group"),
            .dense = undefined,
            .dense_group = undefined,
            .dense_gateup = undefined,
        };
        inline for (widths, 0..) |k2, i| {
            f.moe_gateup[i] = try moe_mod.function(std.fmt.comptimePrint("tf_exl3_moe_gateup_k{d}", .{k2}));
            f.moe_down[i] = try moe_mod.function(std.fmt.comptimePrint("tf_exl3_moe_down_k{d}", .{k2}));
            f.dense[i] = try dense_mod.function(std.fmt.comptimePrint("tf_exl3_dense_k{d}", .{k2}));
            f.dense_group[i] = try dense_mod.function(std.fmt.comptimePrint("tf_exl3_dense_group_k{d}", .{k2}));
            f.dense_gateup[i] = try dense_mod.function(std.fmt.comptimePrint("tf_exl3_dense_gateup_k{d}", .{k2}));
        }
        return f;
    }
};

/// Upper bound on compact items emitted by `moeRoute` for `pairs` routed pairs across `experts` experts.
pub fn moeCapacity(pairs: usize, experts: usize, tile: usize) usize {
    if (pairs == 0 or experts == 0 or tile == 0) return 0;
    return @min(pairs, experts) + pairs / tile;
}

/// Dynamic LDS bytes required by `tf_exl3_moe_route` for `experts` experts.
pub fn moeRouteSharedBytes(experts: usize) u32 {
    const segs: usize = if (experts <= 320) 64 else 16;
    const seg_u16 = segs * experts;
    const seg_i32 = (seg_u16 + 1) / 2;
    return @intCast((3 * experts + seg_i32 + 2 * 256) * 4);
}

/// Conservative estimated wall time (ms) for a GEMM of `flops` FLOPs and `bytes` DRAM bytes.
pub fn estimateMs(flops: f64, bytes: f64) f64 {
    const compute_ms = flops / (est_tflops * 1e9);
    const bw_ms = bytes / (est_bw_gbs * 1e6);
    return @max(compute_ms, bw_ms);
}

/// Conservative estimated wall time (ms) for a dense GEMM of `flops` FLOPs and `bytes` DRAM bytes.
fn estimateDenseMs(flops: f64, bytes: f64) f64 {
    return @max(flops / (est_dense_tflops * 1e9), bytes / (est_bw_gbs * 1e6));
}

/// Number of row slices (each a multiple of `bm`) keeping each dense launch within `target_ms`.
pub fn subMsRowSlice(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, bm: usize, target_ms: f64) usize {
    if (rows <= bm) return rows;
    const f_rows: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_rows * f_n * f_k;
    const bytes = f_rows * f_k * 2.0 + f_n * f_k * (f_h / 16.0) + f_rows * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateDenseMs(flops, bytes);
    const max_rows = most_yz * bm;
    if (est <= target_ms) return @min(rows, max_rows);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    const raw = cdiv(rows, slices);
    return @min(max_rows, @max(bm, cdiv(raw, bm) * bm));
}

/// Number of 128-col N-blocks per slice keeping wide projections (e.g. lm_head) within `target_ms`.
pub fn subMsNBlockSlice(rows: usize, n_blocks: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    if (n_blocks <= 1) return n_blocks;
    const f_rows: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_blocks * 128);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_rows * f_n * f_k;
    const bytes = f_rows * f_k * 2.0 + f_n * f_k * (f_h / 16.0) + f_rows * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateDenseMs(flops, bytes);
    if (est <= target_ms) return n_blocks;
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    return @max(1, cdiv(n_blocks, slices));
}

/// Item count per slice keeping a grouped MoE launch within `target_ms`.
pub fn subMsItemSlice(max_items: usize, pairs: usize, n: usize, k: usize, halves: u32, mats: usize, target_ms: f64) usize {
    if (max_items <= 1) return max_items;
    const f_p: f64 = @floatFromInt(pairs);
    const f_n: f64 = @floatFromInt(n);
    const f_k: f64 = @floatFromInt(k);
    const f_m: f64 = @floatFromInt(mats);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_m * f_p * f_n * f_k;
    const active_e: f64 = @floatFromInt(@min(max_items, 256));
    const bytes = f_p * f_k * 2.0 * f_m + active_e * f_m * f_n * f_k * (f_h / 16.0) + f_p * f_n * 2.0;
    const est = estimateMs(flops, bytes);
    if (est <= target_ms) return @min(max_items, most_yz);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    return @min(most_yz, @max(1, cdiv(max_items, slices)));
}

pub const MoeGateUpArgs = extern struct {
    xg: u64,
    xu: u64,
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
    xd: u64,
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
    wts: u64 = 0,
    y_kind: c_int,
    k: c_int,
    d: c_int,
    x_div: c_int = 1,
    item_start: c_int,
};

pub const RotGroupArgs = extern struct {
    x: u64,
    x_kind: c_int,
    suh: [max_group]u64,
    xh: [max_group]u64,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
};

pub const DenseMat = extern struct {
    xh: u64,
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

pub const DenseGateUpArgs = extern struct {
    xg: u64,
    xu: u64,
    tg: u64,
    tu: u64,
    stride_k: i64,
    stride_nb: i64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    m: c_int,
    k: c_int,
    n: c_int,
    limit: f32,
    act_mode: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
};

/// Stable-sorts `pairs` routed pairs by expert into `members` and emits compact items (e, first, count <= tile).
pub fn moeRoute(l: *const Launcher, pick: u64, pairs: usize, experts: usize, tile: usize, members: u64, items: u64, item_count: u64, capacity: usize, s: S) Error!void {
    if (pairs == 0 or experts == 0 or experts > 512 or tile == 0 or capacity == 0) return invalid("exl3 moe_route");
    const lds = moeRouteSharedBytes(experts);
    if (lds > 64 * 1024) return invalid("exl3 moe_route lds");
    var a: Args = .{};
    try a.add(pick);
    try a.add(@as(c_int, @intCast(pairs)));
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(@as(c_int, @intCast(tile)));
    try a.add(members);
    try a.add(items);
    try a.add(item_count);
    try a.add(@as(c_int, @intCast(capacity)));
    try l.go(l.exl3_prefill.moe_route, dim(1, 1, 1), dim(256, 1, 1), lds, s, &a);
}

/// Rotates `x` into sorted `out0` (and `out1` when `suh1 != 0`) for `item_slice` items from `item_start`.
pub fn moeRotIn(l: *const Launcher, x: u64, x_kind: c_int, items: u64, item_count: u64, members: u64, suh0: u64, suh1: u64, out0: u64, out1: u64, k: usize, x_div: usize, item_start: usize, item_slice: usize, s: S) Error!void {
    if (!exl3.fits(1, k, 128) or x_kind < 0 or x_kind > 2 or x_div == 0 or item_slice == 0)
        return invalid("exl3 moe_rot_in");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(items);
    try a.add(item_count);
    try a.add(members);
    try a.add(suh0);
    try a.add(suh1);
    try a.add(out0);
    try a.add(out1);
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(x_div)));
    try a.add(@as(c_int, @intCast(item_start)));
    try l.go(l.exl3_prefill.moe_rot_in, dim(cdiv(k / 128, 4), item_slice, 1), dim(128, 1, 1), 0, s, &a);
}

/// `moeRotIn` split across item slices so each launch stays under `sub_ms_target`. Returns launch count.
pub fn moeRotInSubMs(l: *const Launcher, x: u64, x_kind: c_int, items: u64, item_count: u64, members: u64, suh0: u64, suh1: u64, out0: u64, out1: u64, k: usize, x_div: usize, max_items: usize, pairs: usize, s: S) Error!usize {
    const f_p: f64 = @floatFromInt(pairs);
    const f_k: f64 = @floatFromInt(k);
    const outs: f64 = if (suh1 != 0) 2.0 else 1.0;
    const bytes = f_p * f_k * (2.0 + 2.0 * outs);
    const est = estimateMs(0, bytes);
    const slices: usize = if (est <= sub_ms_target) 1 else @intFromFloat(@ceil(est / sub_ms_target));
    const slice = @min(most_yz, @max(1, cdiv(max_items, slices)));
    var launches: usize = 0;
    var start: usize = 0;
    while (start < max_items) : (start += slice) {
        try moeRotIn(l, x, x_kind, items, item_count, members, suh0, suh1, out0, out1, k, x_div, start, @min(slice, max_items - start), s);
        launches += 1;
    }
    return launches;
}

/// Fused grouped MoE gate + up + SwiGLU + down rot_in for `item_slice` items starting at `args.item_start`.
pub fn moeGateUp(l: *const Launcher, halves: u32, args: MoeGateUpArgs, item_slice: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 moe_gateup width");
    if (!exl3.fits(1, @intCast(args.k), @intCast(args.n)) or item_slice == 0) return invalid("exl3 moe_gateup");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_prefill.moe_gateup[wi], dim(@as(usize, @intCast(args.n)) / 128, item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

/// `moeGateUp` split across item slices so each launch stays under `sub_ms_target`. Returns launch count.
pub fn moeGateUpSubMs(l: *const Launcher, halves: u32, args: MoeGateUpArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const slice = subMsItemSlice(max_items, pairs, @intCast(args.n), @intCast(args.k), halves, 2, sub_ms_target);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        var cur = args;
        cur.item_start = @intCast(start);
        try moeGateUp(l, halves, cur, @min(slice, stop - start), s);
        launches += 1;
    }
    return launches;
}

/// Grouped MoE down projection + output rotation + scatter to `y[members[pos]]` for `item_slice` items.
pub fn moeDown(l: *const Launcher, halves: u32, args: MoeDownArgs, item_slice: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 moe_down width");
    const d: usize = @intCast(args.d);
    if (!exl3.fits(1, @intCast(args.k), d) or (args.y_kind != 0 and args.y_kind != 2) or item_slice == 0)
        return invalid("exl3 moe_down");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_prefill.moe_down[wi], dim(cdiv(d, 256), item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

/// `moeDown` split across item slices so each launch stays under `sub_ms_target`. Returns launch count.
pub fn moeDownSubMs(l: *const Launcher, halves: u32, args: MoeDownArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const slice = subMsItemSlice(max_items, pairs, @intCast(args.d), @intCast(args.k), halves, 1, sub_ms_target);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        var cur = args;
        cur.item_start = @intCast(start);
        try moeDown(l, halves, cur, @min(slice, stop - start), s);
        launches += 1;
    }
    return launches;
}

/// Deterministic slot-order reduction of routed `y` plus optional `shared` output.
pub fn moeCombine(l: *const Launcher, y: u64, y_kind: c_int, wts: u64, shared: u64, out: u64, out_kind: c_int, rows: usize, top_k: usize, wts_stride: usize, d: usize, s: S) Error!void {
    if (rows == 0 or top_k == 0 or wts_stride < top_k or d == 0) return invalid("exl3 moe_combine");
    if ((y_kind != 0 and y_kind != 2) or (out_kind < 0 or out_kind > 2)) return invalid("exl3 moe_combine kind");
    var a: Args = .{};
    try a.add(y);
    try a.add(y_kind);
    try a.add(wts);
    try a.add(shared);
    try a.add(out);
    try a.add(out_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(top_k)));
    try a.add(@as(c_int, @intCast(wts_stride)));
    try a.add(@as(c_int, @intCast(d)));
    try l.go(l.exl3_prefill.moe_combine, dim(cdiv(d, 256 * 4), rows, 1), dim(256, 1, 1), 0, s, &a);
}

/// `moeCombine` split across row slices so each launch stays under `sub_ms_target`. Returns launch count.
pub fn moeCombineSubMs(l: *const Launcher, y: u64, y_kind: c_int, wts: u64, shared: u64, out: u64, out_kind: c_int, rows: usize, top_k: usize, wts_stride: usize, d: usize, s: S) Error!usize {
    const y_b: usize = if (y_kind == 0) 4 else 2;
    const o_b: usize = if (out_kind == 0) 4 else 2;
    const bytes = @as(f64, @floatFromInt(rows * d)) * (@as(f64, @floatFromInt(top_k * y_b + o_b)) + if (shared != 0) @as(f64, 4.0) else 0.0);
    const est = estimateMs(0, bytes);
    const slices: usize = if (est <= sub_ms_target or rows <= 1) 1 else @intFromFloat(@ceil(est / sub_ms_target));
    const slice = @min(most_yz, @max(1, cdiv(rows, slices)));
    var launches: usize = 0;
    var r: usize = 0;
    while (r < rows) : (r += slice) {
        const cnt = @min(slice, rows - r);
        try moeCombine(l, y + r * wts_stride * d * y_b, y_kind, wts + r * wts_stride * 4, if (shared != 0) shared + r * d * 4 else 0, out + r * d * o_b, out_kind, cnt, top_k, wts_stride, d, s);
        launches += 1;
    }
    return launches;
}

/// Rotates `x` once against `count` (1..4) `suh` vectors in one launch.
pub fn rotInGroup(l: *const Launcher, args: RotGroupArgs, row_count: usize, s: S) Error!void {
    if (args.count < 1 or args.count > max_group or row_count == 0) return invalid("exl3 rot_in_group");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), 128) or args.x_kind < 0 or args.x_kind > 2)
        return invalid("exl3 rot_in_group shape");
    var a: Args = .{};
    try a.add(args);
    const k: usize = @intCast(args.k);
    try l.go(l.exl3_prefill.rot_in_group, dim(cdiv(k / 128, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// `rotInGroup` split across row slices so each launch stays under `sub_ms_target`. Returns launch count.
pub fn rotInGroupSubMs(l: *const Launcher, args: RotGroupArgs, s: S) Error!usize {
    const m: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    const cnt_g: usize = @intCast(args.count);
    const x_b: usize = if (args.x_kind == 0) 4 else 2;
    const bytes = @as(f64, @floatFromInt(m * k)) * @as(f64, @floatFromInt(x_b + cnt_g * 2));
    const est = estimateMs(0, bytes);
    const slices: usize = if (est <= sub_ms_target or m <= 1) 1 else @intFromFloat(@ceil(est / sub_ms_target));
    const slice = @min(most_yz, @max(1, cdiv(m, slices)));
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    while (r < m) : (r += slice) {
        const cnt = @min(slice, m - r);
        var cur = args;
        cur.m0 = @intCast(r);
        try rotInGroup(l, cur, cnt, s);
        launches += 1;
    }
    return launches;
}

/// M-tiled dense EXL3 GEMM over `[args.m0, args.m0 + args.m_count)` and `nb_count` 128-col blocks from `args.nb0`.
pub fn dense(l: *const Launcher, halves: u32, args: DenseArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 dense width");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.mat.n)) or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 dense");
    if (args.mat.y_kind != 0 and args.mat.y_kind != 2) return invalid("exl3 dense kind");
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_prefill.dense[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `dense` split along M first (keeping full N-grid for out_proj), then N for wide projections (e.g. lm_head).
pub fn denseSubMs(l: *const Launcher, halves: u32, args: DenseArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.mat.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.mat.y_kind == 0) 4 else 2;
    const m_slice = subMsRowSlice(m_total, n, k, halves, out_b, dense_bm, sub_ms_target);
    const nb_slice = subMsNBlockSlice(@min(m_slice, m_total), n_blocks, k, halves, out_b, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        const cur_m = @min(m_slice, r_end - r);
        var nb: usize = @intCast(args.nb0);
        const nb_end = nb + n_blocks;
        while (nb < nb_end) : (nb += nb_slice) {
            const cur_nb = @min(nb_slice, nb_end - nb);
            var cur = args;
            cur.nb0 = @intCast(nb);
            cur.m0 = @intCast(r);
            cur.m_count = @intCast(cur_m);
            try dense(l, halves, cur, cur_nb, s);
            launches += 1;
        }
    }
    return launches;
}

/// Up to 4 dense EXL3 projections sharing K in one launch (e.g. GDN qkv+z, QSA q+k+v+index).
pub fn denseGroup(l: *const Launcher, halves: u32, args: DenseGroupArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 dense_group width");
    if (args.count < 1 or args.count > max_group or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 dense_group");
    const k: usize = @intCast(args.k);
    const m: usize = @intCast(args.m);
    for (0..@intCast(args.count)) |i| {
        if (!exl3.fits(m, k, @intCast(args.mats[i].n))) return invalid("exl3 dense_group shape");
        if (args.mats[i].y_kind != 0 and args.mats[i].y_kind != 2) return invalid("exl3 dense_group kind");
    }
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_prefill.dense_group[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `denseGroup` split along M so each launch stays under `sub_ms_target`. Returns launch count.
pub fn denseGroupSubMs(l: *const Launcher, halves: u32, args: DenseGroupArgs, s: S) Error!usize {
    var n_total: usize = 0;
    for (0..@intCast(args.count)) |i| n_total += @intCast(args.mats[i].n);
    const nb_total = n_total / 128;
    const m_total: usize = @intCast(args.m_count);
    const m_slice = subMsRowSlice(m_total, n_total, @intCast(args.k), halves, 2, dense_bm, sub_ms_target);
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

/// Fused dense gate + up + SwiGLU + down rot_in (e.g. shared expert) over `nb_count` 128-col blocks.
pub fn denseGateUp(l: *const Launcher, halves: u32, args: DenseGateUpArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 dense_gateup width");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)) or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 dense_gateup");
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), gateup_bm);
    try l.go(l.exl3_prefill.dense_gateup[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `denseGateUp` split along M so each launch stays under `sub_ms_target`. Returns launch count.
pub fn denseGateUpSubMs(l: *const Launcher, halves: u32, args: DenseGateUpArgs, s: S) Error!usize {
    const n: usize = @intCast(args.n);
    const m_total: usize = @intCast(args.m_count);
    const m_slice = subMsRowSlice(m_total, 2 * n, @intCast(args.k), halves, 2, gateup_bm, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        try denseGateUp(l, halves, cur, n / 128, s);
        launches += 1;
    }
    return launches;
}

test "exl3 prefill: ABI sizes, route LDS, capacities, and sub-1 ms splitting math" {
    try std.testing.expect(@sizeOf(MoeGateUpArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeDownArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseGroupArgs) <= Args.max_bytes);
    try std.testing.expectEqual(@as(u32, 37888), moeRouteSharedBytes(256));
    try std.testing.expect(moeRouteSharedBytes(512) <= 64 * 1024);
    try std.testing.expectEqual(@as(usize, 256 + 128), moeCapacity(2048 * 8, 256, 128));
    // Qwen4 GDN out_proj at M=2048 fits in 1 launch; GDN qkv+z splits cleanly into sub-1 ms slices
    try std.testing.expectEqual(@as(usize, 2048), subMsRowSlice(2048, 2048, 4096, 12, 2, dense_bm, sub_ms_target));
    const gdn_slice = subMsRowSlice(2048, 8192 + 4096, 2048, 12, 2, dense_bm, sub_ms_target);
    try std.testing.expect(gdn_slice < 2048 and gdn_slice % dense_bm == 0);
    // Qwen4 lm_head at M=2048 slices N-blocks so every launch stays well under 1 ms
    const head_nb = subMsNBlockSlice(2048, 248320 / 128, 2048, 16, 4, sub_ms_target);
    try std.testing.expect(head_nb > 0 and head_nb < 248320 / 128);
    // Qwen4 MoE GateUp at M=2048 and M=32K x 9 slots stays within both sub-1 ms and grid.y <= 65535
    const gu_slice = subMsItemSlice(512, 2048 * 8, 512, 2048, 8, 2, sub_ms_target);
    try std.testing.expect(gu_slice > 0 and gu_slice <= 512);
    const cap_32k9 = moeCapacity(32768 * 9, 256, moe_tile);
    const gu_32k9 = subMsItemSlice(cap_32k9, 32768 * 9, 512, 2048, 8, 2, sub_ms_target);
    try std.testing.expect(gu_32k9 > 0 and gu_32k9 <= most_yz);
    try std.testing.expect(subMsItemSlice(most_yz + 100, 128, 128, 128, 8, 1, 1e9) <= most_yz);
}
