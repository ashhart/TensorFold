//! Prefill and prepack HIP launches for EXL3-INT8 (mul24 = 0x00DCD12D).

const Launcher = @import("../launches.zig").Launcher;
const launch = @import("../launch.zig");
const util = @import("util.zig");
const types = @import("exl3_mul24_types.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

const dense_bm: usize = 256;
const moe_tile: usize = 256;
const sub_ms_target: f64 = 0.70;
const est_tops: f64 = 160.0;
const est_tops_moe: f64 = 175.0;
const est_bw_gbs: f64 = 420.0;

fn widthIdx(halves: u32) ?usize {
    return switch (halves) {
        8 => 0,
        12 => 1,
        else => null,
    };
}

fn estimateMs(flops: f64, bytes: f64) f64 {
    return @max(flops / (est_tops * 1e9), bytes / (est_bw_gbs * 1e6));
}

fn subMsRowSlice(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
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

fn subMsNBlockSlice(rows: usize, n_blocks: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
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

fn subMsItemSlice(max_items: usize, pairs: usize, n: usize, k: usize, halves: u32, mats: usize, out_bytes: usize, target_ms: f64) usize {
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

pub fn prepackNbGroup(l: *const Launcher, halves: u32, args: types.PrepackGroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var tot_nb: usize = 0;
    for (0..@intCast(args.count)) |i| tot_nb += @intCast(args.n_nb[i]);
    if (tot_nb == 0 or args.n_k32 <= 0) return invalid("exl3_mul24 prepack");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_mul24.prepack_nb_group[wi], dim(@as(usize, @intCast(args.n_k32)), tot_nb, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn prepackF16NbGroup(l: *const Launcher, halves: u32, args: types.PrepackF16GroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var tot_nb: usize = 0;
    for (0..@intCast(args.count)) |i| tot_nb += @intCast(args.n_nb[i]);
    if (tot_nb == 0 or args.n_k16 <= 0) return invalid("exl3_mul24 prepack_f16");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_mul24.prepack_f16_nb_group[wi], dim(@as(usize, @intCast(args.n_k16)), tot_nb, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseWideSubMs(l: *const Launcher, halves: u32, a: types.DenseArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m_total: usize = @intCast(a.m_count);
    const n: usize = @intCast(a.mat.n);
    const k: usize = @intCast(a.k);
    const nb = n / 128;
    const use_nb128 = (cdiv(m_total, dense_bm) * cdiv(nb, 2)) < 128;
    const m_slice = subMsRowSlice(m_total, n, k, halves, 2, sub_ms_target * 2.0);
    const gx = if (use_nb128) nb else cdiv(nb, 2);
    const tpb: usize = if (use_nb128) 256 else 512;
    const fn_h = if (use_nb128) l.exl3_mul24.dense_i8_nb128 else l.exl3_mul24.dense_i8_wide;
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(fn_h, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn denseGroupWideSubMs(l: *const Launcher, halves: u32, a: types.DenseGroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m_total: usize = @intCast(a.m_count);
    const k: usize = @intCast(a.k);
    var tot_nb: usize = 0;
    var tot_wide_x: usize = 0;
    for (0..@intCast(a.count)) |i| {
        const nb = @as(usize, @intCast(a.mats[i].n)) / 128;
        tot_nb += nb;
        tot_wide_x += cdiv(nb, 2);
    }
    const use_nb128 = (cdiv(m_total, dense_bm) * tot_wide_x) < 128;
    const m_slice = subMsRowSlice(m_total, tot_nb * 128, k, halves, 2, sub_ms_target * 2.0);
    const gx = if (use_nb128) tot_nb else tot_wide_x;
    const tpb: usize = if (use_nb128) 256 else 512;
    const fn_h = if (use_nb128) l.exl3_mul24.dense_i8_group_nb128 else l.exl3_mul24.dense_i8_group_wide;
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(fn_h, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn denseHcWideSubMs(l: *const Launcher, halves: u32, a: types.DenseHcArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m_total: usize = @intCast(a.m_count);
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const out_b: usize = @as(usize, @intCast(a.streams)) * 4;
    const m_slice = subMsRowSlice(m_total, n, k, halves, out_b, sub_ms_target * 2.0);
    const gx = cdiv(n / 128, 2);
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.dense_hc_i8_wide, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn denseF16SubMs(l: *const Launcher, halves: u32, a: types.DenseF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.n);
    const nb_tot = n / 128;
    const row_step = subMsRowSlice(m, n, k, halves, 2, sub_ms_target);
    const nb_step = subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_f16[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

pub fn denseI8SubMs(l: *const Launcher, halves: u32, a: types.DenseArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.mat.n);
    const nb_tot = n / 128;
    const row_step = subMsRowSlice(m, n, k, halves, 2, sub_ms_target);
    const nb_step = subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_i8[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

pub fn moeGuF16SubMs(l: *const Launcher, halves: u32, a: types.MoeGuF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, n, k, halves, 2, 2, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_f16[wi], dim(n / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeDnF16SubMs(l: *const Launcher, halves: u32, a: types.MoeDnF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, d, k, halves, 1, 4, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_f16[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeGuI8SubMs(l: *const Launcher, halves: u32, a: types.MoeGateUpArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, n, k, halves, 2, 2, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_i8[wi], dim(n / 128, ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeGuFusedI8SubMs(l: *const Launcher, halves: u32, a: types.MoeGateUpArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, n, k, halves, 2, 2, sub_ms_target);
    const fn_h = if (halves == 8) l.exl3_mul24.moe_gu_fused_i8_k8 else l.exl3_mul24.moe_gu_i8[wi];
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        const gx = if (halves == 8) 2 * cdiv(n / 128, 2) else n / 128;
        try l.go(fn_h, dim(gx, ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeRotInTokSubMs(l: *const Launcher, a: types.MoeRotInTokArgs, s: S) Error!usize {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const top_k: usize = @intCast(a.top_k);
    const mats: usize = if (a.xu_q != 0) 2 else 1;
    const bytes_per_tok = @as(f64, @floatFromInt(k * (2 + mats * top_k)));
    const est_ms = estimateMs(0, @as(f64, @floatFromInt(m)) * bytes_per_tok);
    const raw_step = if (est_ms <= sub_ms_target or m <= 1024)
        m
    else
        @max(512, cdiv(m, @as(usize, @intFromFloat(@ceil(est_ms / sub_ms_target)))));
    var launches: usize = 0;
    var m0: usize = 0;
    while (m0 < m) : (m0 += raw_step) {
        var cur = a;
        cur.m0 = @intCast(m0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_rot_in_tok, dim(@min(raw_step, m - m0), 1, 1), dim(128, 1, 1), 0, s, &args);
        launches += 1;
    }
    return launches;
}

pub fn moeDnI8SubMs(l: *const Launcher, halves: u32, a: types.MoeDownArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, d, k, halves, 1, 4, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_i8[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeGuSplitI8SubMs(l: *const Launcher, halves: u32, a: types.MoeGateUpSplitArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, n, k, halves, 2, 4, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_split_i8[wi], dim(2 * cdiv(n / 128, 2), ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeSiluRotInBf16SubMs(l: *const Launcher, a: types.MoeSiluRotArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const n: usize = @intCast(a.n);
    const step = subMsItemSlice(cap, pairs, n, 128, 8, 1, 5, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_silu_rot_in_bf16, dim(ic, 1, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeDnI8QSubMs(l: *const Launcher, halves: u32, a: types.MoeDownArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, d, k, halves, 1, 4, sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_i8_q[wi], dim(cdiv(d / 128, 2), ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeDnAccI8SubMs(l: *const Launcher, halves: u32, a: types.MoeDownAccArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const cur_nb: usize = @intCast(a.nb_slice);
    const k: usize = @intCast(a.k);
    const step = subMsItemSlice(cap, pairs, cur_nb * 128, k, halves, 1, 1, sub_ms_target);
    var start: usize = @intCast(a.item_start);
    const stop = start + cap;
    while (start < stop) : (start += step) {
        var cur = a;
        cur.item_start = @intCast(start);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_acc_i8[wi], dim(cdiv(cur_nb, 2), @min(step, stop - start), 1), dim(512, 1, 1), 0, s, &args);
    }
}
