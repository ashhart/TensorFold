//! High-throughput EXL3 W4A8 INT8 256x128 dense, grouped, and fused-HC launches (exl3_w4a8_ptw1.hip, gfx1201).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const launch = @import("../launch.zig");
const w4a8 = @import("exl3_w4a8.zig");
const exl3_pre = @import("exl3_prefill.zig");
const fus = @import("exl3_dense_fused.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const widths = exl3.widths;
pub const dense_bm: usize = 256;
pub const max_group: usize = w4a8.max_group;
pub const sub_ms_target: f64 = w4a8.sub_ms_target;
const est_tops: f64 = 165.0;
const est_tops_wide: f64 = 215.0;
const est_tflops_f16_wide: f64 = 135.0;
const est_bw_gbs: f64 = 450.0;

pub const Fns = struct {
    dense: [widths.len]Function,
    dense_group: [widths.len]Function,
    dense_hc: [widths.len]Function,
    prepack: [widths.len]Function,
    prepack_nb_group: [widths.len]Function,
    prepack_f16_nb_group: [widths.len]Function,
    dense_pre: Function,
    dense_group_pre: Function,
    dense_hc_pre: Function,
    dense_wide: Function,
    dense_group_wide: Function,
    dense_hc_wide: Function,
    dense_nb128: Function,
    dense_group_nb128: Function,
    f16_dense_group_wide: Function,

    pub fn load(mod: Module) Error!Fns {
        var f: Fns = .{
            .dense = undefined,
            .dense_group = undefined,
            .dense_hc = undefined,
            .prepack = undefined,
            .prepack_nb_group = undefined,
            .prepack_f16_nb_group = undefined,
            .dense_pre = try mod.function("tf_exl3_w4a8_ptw1_dense_pre"),
            .dense_group_pre = try mod.function("tf_exl3_w4a8_ptw1_dense_group_pre"),
            .dense_hc_pre = try mod.function("tf_exl3_w4a8_ptw1_dense_hc_pre"),
            .dense_wide = try mod.function("tf_exl3_w4a8_ptw1_dense_wide"),
            .dense_group_wide = try mod.function("tf_exl3_w4a8_ptw1_dense_group_wide"),
            .dense_hc_wide = try mod.function("tf_exl3_w4a8_ptw1_dense_hc_wide"),
            .dense_nb128 = try mod.function("tf_exl3_w4a8_ptw1_dense_nb128"),
            .dense_group_nb128 = try mod.function("tf_exl3_w4a8_ptw1_dense_group_nb128"),
            .f16_dense_group_wide = try mod.function("tf_exl3_f16_dense_group_wide"),
        };
        inline for (widths, 0..) |k2, i| {
            f.dense[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_ptw1_dense_k{d}", .{k2}));
            f.dense_group[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_ptw1_dense_group_k{d}", .{k2}));
            f.dense_hc[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_ptw1_dense_hc_k{d}", .{k2}));
            f.prepack[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_prepack_k{d}", .{k2}));
            f.prepack_nb_group[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_w4a8_prepack_nb_group_k{d}", .{k2}));
            f.prepack_f16_nb_group[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_f16_prepack_nb_group_k{d}", .{k2}));
        }
        return f;
    }
};

pub const PrepackGroupArgs = extern struct {
    t: [max_group]u64,
    q: [max_group]u64,
    stride_k: [max_group]i64,
    n_nb: [max_group]c_int,
    n_k32: c_int,
    count: c_int,
};

pub const PrepackF16GroupArgs = extern struct {
    t: [max_group]u64,
    b: [max_group]u64,
    stride_k: [max_group]i64,
    n_nb: [max_group]c_int,
    n_k16: c_int,
    count: c_int,
};

pub const DenseHcArgs = extern struct {
    xq: u64,
    x_scale: u64,
    x_sum: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    h: u64,
    inject: u64,
    part_sq: u64,
    kind: c_int,
    streams: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

fn estimateMs(flops: f64, bytes: f64) f64 {
    return @max(flops / (est_tops * 1e9), bytes / (est_bw_gbs * 1e6));
}

pub fn subMsRowSlice(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    const max_rows = most_yz * dense_bm;
    if (rows <= dense_bm) return rows;
    const f_r: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_r * f_n * f_k;
    const bytes = f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateMs(flops, bytes);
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

pub fn dense(l: *const Launcher, halves: u32, args: w4a8.DenseArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 ptw1 dense width");
    try denseFn(l, l.exl3_w4a8_ptw1.dense[wi], args, nb_count, s);
}

fn denseFn(l: *const Launcher, fn_h: Function, args: w4a8.DenseArgs, nb_count: usize, s: S) Error!void {
    if (args.m <= 0 or args.k <= 0 or args.mat.n <= 0 or args.m_count <= 0 or args.m0 < 0 or args.nb0 < 0 or nb_count == 0)
        return invalid("exl3 w4a8 ptw1 dense");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.mat.n)))
        return invalid("exl3 w4a8 ptw1 dense");
    if (@rem(args.k, 32) != 0 or (args.mat.y_kind != 0 and args.mat.y_kind != 2))
        return invalid("exl3 w4a8 ptw1 dense kind");
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(fn_h, dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `denseSubMs` over B prepacked by `prepack` (uint8 frags in the K2=16 tile layout).
pub fn denseSubMs(l: *const Launcher, halves: u32, pre: bool, args: w4a8.DenseArgs, s: S) Error!usize {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 ptw1 dense width");
    const fn_h = if (pre) l.exl3_w4a8_ptw1.dense_pre else l.exl3_w4a8_ptw1.dense[wi];
    if (args.m <= 0 or args.k <= 0 or args.mat.n <= 0 or args.m_count <= 0 or args.m0 < 0 or args.nb0 < 0)
        return invalid("exl3 w4a8 ptw1 dense");
    const m_total: usize = @intCast(args.m_count);
    const n_blocks: usize = @as(usize, @intCast(args.mat.n)) / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.mat.y_kind == 0) 4 else 2;
    const m_slice = subMsRowSlice(m_total, n_blocks * 128, k, halves, out_b, sub_ms_target);
    const nb_slice = subMsNBlockSlice(@min(m_slice, m_total), n_blocks, k, halves, out_b, sub_ms_target);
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
            try denseFn(l, fn_h, cur, @min(nb_slice, nb_end - nb), s);
            launches += 1;
        }
    }
    return launches;
}

/// The group's 128-column block count, or error.Invalid without logging (the launcher logs once).
pub fn validateDenseGroup(halves: u32, args: w4a8.DenseGroupArgs) Error!usize {
    if (exl3.widthIndex(halves) == null) return error.Invalid;
    if (args.count < 1 or args.count > max_group or args.m <= 0 or args.m_count <= 0 or args.m0 < 0 or
        args.k <= 0 or @rem(args.k, 32) != 0)
        return error.Invalid;
    const m: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    var n_total: usize = 0;
    for (0..@intCast(args.count)) |i| {
        if (args.mats[i].n <= 0 or !exl3.fits(m, k, @intCast(args.mats[i].n)))
            return error.Invalid;
        if (args.mats[i].y_kind != 0 and args.mats[i].y_kind != 2)
            return error.Invalid;
        n_total += @intCast(args.mats[i].n);
    }
    const nb_total = n_total / 128;
    if (nb_total == 0) return error.Invalid;
    return nb_total;
}

fn denseGroupFnSubMs(l: *const Launcher, fn_h: Function, halves: u32, args: w4a8.DenseGroupArgs, s: S) Error!usize {
    const nb_total = validateDenseGroup(halves, args) catch return invalid("exl3 w4a8 ptw1 dense_group");
    const n_total = nb_total * 128;
    const k: usize = @intCast(args.k);
    const m_total: usize = @intCast(args.m_count);
    const m_slice = subMsRowSlice(m_total, n_total, k, halves, 2, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        const m_blocks = cdiv(@as(usize, @intCast(cur.m_count)), dense_bm);
        try l.go(fn_h, dim(nb_total, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

pub fn denseGroupSubMs(l: *const Launcher, halves: u32, pre: bool, args: w4a8.DenseGroupArgs, s: S) Error!usize {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 ptw1 dense_group width");
    const fn_h = if (pre) l.exl3_w4a8_ptw1.dense_group_pre else l.exl3_w4a8_ptw1.dense_group[wi];
    return denseGroupFnSubMs(l, fn_h, halves, args, s);
}

fn denseHcFnSubMs(l: *const Launcher, fn_h: Function, halves: u32, args: DenseHcArgs, s: S) Error!usize {
    if (args.m <= 0 or args.k <= 0 or args.n <= 0 or args.m_count <= 0 or args.m0 < 0 or
        !exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)))
        return invalid("exl3 w4a8 ptw1 dense_hc shape");
    if (@rem(args.k, 32) != 0 or args.streams <= 0 or args.streams > 8 or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 w4a8 ptw1 dense_hc mode");
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = @as(usize, @intCast(args.streams)) * 4;
    const m_slice = subMsRowSlice(m_total, n, k, halves, out_b, sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        const m_blocks = cdiv(@as(usize, @intCast(cur.m_count)), dense_bm);
        try l.go(fn_h, dim(n_blocks, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

pub fn denseHcSubMs(l: *const Launcher, halves: u32, pre: bool, args: DenseHcArgs, s: S) Error!usize {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 ptw1 dense_hc width");
    const fn_h = if (pre) l.exl3_w4a8_ptw1.dense_hc_pre else l.exl3_w4a8_ptw1.dense_hc[wi];
    return denseHcFnSubMs(l, fn_h, halves, args, s);
}

/// Decodes a stored [k/16, n/16] trellis into `q` (k * n bytes): uint8 B frags, 256 B a tile, in the K2=16 layout.
pub fn prepack(l: *const Launcher, halves: u32, t: u64, q: u64, k: usize, n: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 prepack width");
    if (k == 0 or n == 0 or k % 16 != 0 or n % 128 != 0) return invalid("exl3 w4a8 prepack shape");
    const tiles: i64 = @intCast((k / 16) * (n / 16));
    var a: Args = .{};
    try a.add(t);
    try a.add(q);
    try a.add(tiles);
    try l.go(l.exl3_w4a8_ptw1.prepack[wi], dim(cdiv(@as(usize, @intCast(tiles)), 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Strides (32-bit words) of a prepacked [k/16, n/16] B: 64 words a tile.
pub fn prepackedStrides(n: usize) struct { stride_k: i64, stride_nb: i64 } {
    return .{ .stride_k = @intCast((n / 16) * 64), .stride_nb = 8 * 64 };
}

/// Decodes 1..4 stored trellises into N-block-major [N/128, K/32, 8, 32, 4] uint8 B fragments in one launch.
pub fn prepackNbGroup(l: *const Launcher, halves: u32, args: PrepackGroupArgs, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 prepack_nb_group width");
    if (args.count < 1 or args.count > max_group or args.n_k32 <= 0)
        return invalid("exl3 w4a8 prepack_nb_group");
    var total_nb: usize = 0;
    for (0..@intCast(args.count)) |i| {
        if (args.n_nb[i] <= 0) return invalid("exl3 w4a8 prepack_nb_group nb");
        total_nb += @intCast(args.n_nb[i]);
    }
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8_ptw1.prepack_nb_group[wi], dim(@as(usize, @intCast(args.n_k32)), total_nb, 1), dim(256, 1, 1), 0, s, &a);
}

fn subMsRowSliceWide(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, grid_x: usize, wave_wgs: usize) usize {
    const max_rows = most_yz * dense_bm;
    if (rows <= dense_bm) return rows;
    const f_r: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_r * f_n * f_k;
    const bytes = f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = @max(flops / (est_tops_wide * 1e9), bytes / (est_bw_gbs * 1e6));
    if (est <= sub_ms_target) return @min(rows, max_rows);
    const slices: usize = @intFromFloat(@ceil(est / sub_ms_target));
    const raw_tiles = cdiv(cdiv(rows, slices), dense_bm);
    const aligned_tiles = if (grid_x > 0 and wave_wgs > 0) blk: {
        const step_m = wave_wgs / std.math.gcd(grid_x, wave_wgs);
        break :blk if (raw_tiles >= step_m) (raw_tiles / step_m) * step_m else raw_tiles;
    } else raw_tiles;
    return @min(max_rows, @max(dense_bm, aligned_tiles * dense_bm));
}

/// Wide prepacked-B dense launch (256x256 BK=64 512T, or 256x128 BK=32 256T 2-WG/CU for K<=512) on N-block-major B.
pub fn denseWideSubMs(l: *const Launcher, halves: u32, args: w4a8.DenseArgs, s: S) Error!usize {
    if (exl3.widthIndex(halves) == null) return invalid("exl3 w4a8 ptw1 dense_wide width");
    if (args.m <= 0 or args.k <= 0 or args.mat.n <= 0 or args.m_count <= 0 or args.m0 < 0 or args.nb0 < 0)
        return invalid("exl3 w4a8 ptw1 dense_wide");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.mat.n)) or @rem(args.k, 64) != 0)
        return invalid("exl3 w4a8 ptw1 dense_wide shape");
    if (args.mat.y_kind != 0 and args.mat.y_kind != 2) return invalid("exl3 w4a8 ptw1 dense_wide kind");
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.mat.n);
    const k: usize = @intCast(args.k);
    const use_2wg = k <= 512;
    const grid_x = if (use_2wg) n / 128 else cdiv(n / 128, 2);
    const wave_wgs: usize = if (use_2wg) 128 else 64;
    const threads: usize = if (use_2wg) 256 else 512;
    const fn_h = if (use_2wg) l.exl3_w4a8_ptw1.dense_nb128 else l.exl3_w4a8_ptw1.dense_wide;
    const out_b: usize = if (args.mat.y_kind == 0) 4 else 2;
    const m_slice = subMsRowSliceWide(m_total, n, k, halves, out_b, grid_x, wave_wgs);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        try l.go(fn_h, dim(grid_x, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(threads, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

/// Wide prepacked-B grouped dense launch (1..4 mats, 256x256 BK=64 512T or 256x128 BK=32 256T) on N-block-major B.
pub fn denseGroupWideSubMs(l: *const Launcher, halves: u32, args: w4a8.DenseGroupArgs, s: S) Error!usize {
    const nb_total = validateDenseGroup(halves, args) catch return invalid("exl3 w4a8 ptw1 dense_group_wide");
    if (@rem(args.k, 64) != 0) return invalid("exl3 w4a8 ptw1 dense_group_wide k");
    var pairs_total: usize = 0;
    for (0..@intCast(args.count)) |i| pairs_total += cdiv(@as(usize, @intCast(args.mats[i].n)) / 128, 2);
    const m_total: usize = @intCast(args.m_count);
    const k: usize = @intCast(args.k);
    const use_2wg = k <= 512;
    const grid_x = if (use_2wg) nb_total else pairs_total;
    const wave_wgs: usize = if (use_2wg) 128 else 64;
    const threads: usize = if (use_2wg) 256 else 512;
    const fn_h = if (use_2wg) l.exl3_w4a8_ptw1.dense_group_nb128 else l.exl3_w4a8_ptw1.dense_group_wide;
    const m_slice = subMsRowSliceWide(m_total, nb_total * 128, k, halves, 2, grid_x, wave_wgs);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        try l.go(fn_h, dim(grid_x, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(threads, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

/// `denseHcSubMs` on the wide 256x256 BK=64 core: `args.t` is the `prepackNbGroup` B of one projection.
pub fn denseHcWideSubMs(l: *const Launcher, args: DenseHcArgs, s: S) Error!usize {
    if (args.m <= 0 or args.k <= 0 or args.n <= 0 or args.m_count <= 0 or args.m0 < 0 or args.nb0 != 0 or
        !exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)))
        return invalid("exl3 w4a8 ptw1 dense_hc_wide shape");
    if (@rem(args.k, 64) != 0 or @rem(args.n, 128) != 0 or args.streams <= 0 or args.streams > 8 or
        (args.kind != 1 and args.kind != 2))
        return invalid("exl3 w4a8 ptw1 dense_hc_wide mode");
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.n);
    const grid_x = cdiv(n / 128, 2);
    const out_b: usize = @as(usize, @intCast(args.streams)) * 4;
    const m_slice = subMsRowSliceWide(m_total, n, @intCast(args.k), 16, out_b, grid_x, 64);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        try l.go(l.exl3_w4a8_ptw1.dense_hc_wide, dim(grid_x, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(512, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

/// Decodes 1..4 stored trellises into N-block-major [N/128, K/16, 8, 32] exact f16x8 B fragments in one launch.
pub fn prepackF16NbGroup(l: *const Launcher, halves: u32, args: PrepackF16GroupArgs, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 f16 prepack_nb_group width");
    if (args.count < 1 or args.count > max_group or args.n_k16 <= 0)
        return invalid("exl3 f16 prepack_nb_group");
    var total_nb: usize = 0;
    for (0..@intCast(args.count)) |i| {
        if (args.n_nb[i] <= 0) return invalid("exl3 f16 prepack_nb_group nb");
        total_nb += @intCast(args.n_nb[i]);
    }
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8_ptw1.prepack_f16_nb_group[wi], dim(@as(usize, @intCast(args.n_k16)), total_nb, 1), dim(256, 1, 1), 0, s, &a);
}

/// Exact FP16 prepacked-B grouped dense launch (256x256 BK=32 512T) on N-block-major f16x8 B.
pub fn f16DenseGroupWideSubMs(l: *const Launcher, halves: u32, args: exl3_pre.DenseGroupArgs, s: S) Error!usize {
    if (exl3.widthIndex(halves) == null) return invalid("exl3 f16 dense_group_wide width");
    if (args.count < 1 or args.count > max_group or args.m <= 0 or args.m_count <= 0 or args.m0 < 0 or
        args.k <= 0 or @rem(args.k, 32) != 0)
        return invalid("exl3 f16 dense_group_wide");
    const m: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    var n_total: usize = 0;
    var pairs_total: usize = 0;
    for (0..@intCast(args.count)) |i| {
        if (args.mats[i].n <= 0 or !exl3.fits(m, k, @intCast(args.mats[i].n))) return invalid("exl3 f16 dense_group_wide shape");
        if (args.mats[i].y_kind != 0 and args.mats[i].y_kind != 2) return invalid("exl3 f16 dense_group_wide kind");
        const ni: usize = @intCast(args.mats[i].n);
        n_total += ni;
        pairs_total += cdiv(ni / 128, 2);
    }
    const m_total: usize = @intCast(args.m_count);
    const m_slice = f16WideRowSlice(m_total, n_total, k, 2);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        try l.go(l.exl3_w4a8_ptw1.f16_dense_group_wide, dim(pairs_total, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(512, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

/// Rows a launch of the exact FP16 wide core takes so its estimate (`out_bytes` an output) stays within sub_ms_target.
fn f16WideRowSlice(m_total: usize, n_total: usize, k: usize, out_bytes: usize) usize {
    const f_r: f64 = @floatFromInt(m_total);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const flops = 2.0 * f_r * f_n * f_k;
    const bytes = f_r * f_k * 2.0 + f_n * f_k * 2.0 + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = @max(flops / (est_tflops_f16_wide * 1e9), bytes / (est_bw_gbs * 1e6));
    const max_rows = most_yz * dense_bm;
    if (m_total <= dense_bm or est <= sub_ms_target) return @min(m_total, max_rows);
    const slices: usize = @intFromFloat(@ceil(est / sub_ms_target));
    return @min(max_rows, @max(dense_bm, cdiv(cdiv(m_total, slices), dense_bm) * dense_bm));
}

/// `exl3_fused.denseFused` on the exact FP16 wide core: `args.t` is the `prepackF16NbGroup` B of one projection.
pub fn denseFusedWideSubMs(l: *const Launcher, args: fus.DenseFusedArgs, s: S) Error!usize {
    try fus.validateDenseFused(args);
    if (@rem(args.k, 32) != 0 or @rem(args.n, 128) != 0) return invalid("exl3 dense_fused_wide shape");
    const n: usize = @intCast(args.n);
    const out_b: usize = if (args.epi_mode == @backingInt(fus.EpiMode.hc_write))
        @as(usize, @intCast(args.streams)) * 4
    else if (args.kind == 0) 4 else 2;
    const m_total: usize = @intCast(args.m_count);
    // power-of-two row slices keep whole waves of the 256-row tiles (5632-row slices measured slower than 4096 at 32K)
    const est_slice = f16WideRowSlice(m_total, n, @intCast(args.k), out_b);
    const m_slice = if (est_slice < m_total) std.math.floorPowerOfTwo(usize, est_slice) else est_slice;
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var a: Args = .{};
        try a.add(cur);
        try l.go(l.exl3_fused.dense_fused_wide, dim(cdiv(n / 128, 2), cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(512, 1, 1), 0, s, &a);
        launches += 1;
    }
    return launches;
}

test "exl3 w4a8 ptw1: ABI size, sub-ms row slicing, and denseGroupSubMs validation" {
    try std.testing.expect(@sizeOf(DenseHcArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(PrepackGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(PrepackF16GroupArgs) <= Args.max_bytes);
    const s8k_gdn = subMsRowSlice(8192, 12288, 2048, 12, 2, sub_ms_target);
    try std.testing.expect(s8k_gdn >= 256 and s8k_gdn <= 2560 and s8k_gdn % 256 == 0);
    try std.testing.expectEqual(@as(usize, 2048), subMsRowSliceWide(8192, 12288, 2048, 16, 2, 48, 64));
    try std.testing.expectEqual(@as(usize, 4096), subMsRowSliceWide(8192, 8192, 2048, 16, 2, 32, 64));
    try std.testing.expect(subMsRowSlice(most_yz * dense_bm + 1024, 128, 128, 12, 2, 1e9) <= most_yz * dense_bm);
    const good_mat: w4a8.DenseMat = .{
        .xq = 0,
        .x_scale = 0,
        .x_sum = 0,
        .t = 0,
        .stride_k = 0,
        .stride_nb = 0,
        .svh = 0,
        .y = 0,
        .y_kind = 2,
        .n = 128,
    };
    const base: w4a8.DenseGroupArgs = .{
        .mats = .{ good_mat, good_mat, good_mat, good_mat },
        .count = 2,
        .m = 256,
        .k = 256,
        .m0 = 0,
        .m_count = 256,
        .nb0 = 0,
    };
    try std.testing.expectEqual(@as(usize, 2), try validateDenseGroup(12, base));
    try std.testing.expectError(error.Invalid, validateDenseGroup(5, base));
    var bad = base;
    bad.count = 0;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.count = max_group + 1;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.m = 0;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.m_count = 0;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.k = 16;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.mats[1].n = 64;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
    bad = base;
    bad.mats[1].y_kind = 1;
    try std.testing.expectError(error.Invalid, validateDenseGroup(12, bad));
}
