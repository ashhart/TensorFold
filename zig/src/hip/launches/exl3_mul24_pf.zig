//! Prefill and prepack HIP launches for exact-activation FP16 EXL3 mul24 (0x00DCD12D).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const launch = @import("../launch.zig");
const util = @import("util.zig");
const types = @import("exl3_mul24_types.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const most_yz: usize = launch.most_yz;

fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}

const dense_bm: usize = 256;
const moe_tile: usize = 128;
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

fn alignedKind(addr: u64, kind: c_int) bool {
    return addr % (if (kind == 0) @as(u64, 16) else @as(u64, 8)) == 0;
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
    const bytes = 2.0 * f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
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
    const bytes = 2.0 * f_r * f_k + f_n * f_k * (f_h / 16.0) + f_r * f_n * @as(f64, @floatFromInt(out_bytes));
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
    const bytes = 2.0 * f_m * f_p * f_k + active_e * f_m * f_n * f_k * (f_h / 16.0) + f_p * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = @max(flops / (est_tops_moe * 1e9), bytes / (est_bw_gbs * 1e6));
    if (est <= target_ms) return @min(max_items, most_yz);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    const eff_items = @min(max_items, cdiv(pairs, moe_tile) + 128);
    return @min(most_yz, @max(1, cdiv(eff_items, slices)));
}

pub fn prepackF16NbGroup(l: *const Launcher, halves: u32, args: types.PrepackF16GroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    if (args.count <= 0 or args.count > types.max_group or args.n_k16 <= 0) return invalid("exl3_mul24 prepack_f16");
    var tot_nb: usize = 0;
    for (0..@intCast(args.count)) |i| {
        if (args.n_nb[i] <= 0 or args.stride_k[i] < 0 or @rem(args.stride_k[i], 4) != 0)
            return invalid("exl3_mul24 prepack_f16 shape");
        if (args.t[i] == 0 or args.b[i] == 0) return invalid("exl3_mul24 prepack_f16 ptr");
        if (args.t[i] % 16 != 0 or args.b[i] % 16 != 0) return invalid("exl3_mul24 prepack_f16 align");
        tot_nb = std.math.add(usize, tot_nb, @intCast(args.n_nb[i])) catch return invalid("exl3_mul24 prepack_f16 nb");
    }
    if (tot_nb == 0 or tot_nb > most_yz) return invalid("exl3_mul24 prepack_f16");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_mul24.prepack_f16_nb_group[wi], dim(@as(usize, @intCast(args.n_k16)), tot_nb, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseF16SubMs(l: *const Launcher, halves: u32, a: types.DenseF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    if (a.m <= 0 or a.k <= 0 or @rem(a.k, 16) != 0 or a.n <= 0 or @rem(a.n, 128) != 0)
        return invalid("exl3_mul24 dense_f16 shape");
    if (a.y_kind < 0 or a.y_kind > 2) return invalid("exl3_mul24 dense_f16 kind");
    if (a.stride_k < 0 or a.stride_nb < 0 or @rem(a.stride_k, 4) != 0 or @rem(a.stride_nb, 4) != 0)
        return invalid("exl3_mul24 dense_f16 stride");
    if (a.xh == 0 or a.t == 0 or a.svh == 0 or a.y == 0) return invalid("exl3_mul24 dense_f16 ptr");
    if (a.xh % 16 != 0 or a.t % 16 != 0 or a.svh % 8 != 0 or !alignedKind(a.y, a.y_kind))
        return invalid("exl3_mul24 dense_f16 align");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.n);
    const nb_tot = n / 128;
    const out_bytes: usize = if (a.y_kind == 0) 4 else 2;
    const row_step = subMsRowSlice(m, n, k, halves, out_bytes, sub_ms_target);
    const nb_step = subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, out_bytes, sub_ms_target);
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

pub fn moeGuF16SubMs(l: *const Launcher, halves: u32, a: types.MoeGuF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    if (cap == 0 or a.k <= 0 or @rem(a.k, 16) != 0 or a.n <= 0 or @rem(a.n, 128) != 0)
        return invalid("exl3_mul24 moe_gu_f16 shape");
    if (a.act_mode < 0 or a.act_mode > 3) return invalid("exl3_mul24 moe_gu_f16 act");
    if (a.stride_e < 0 or a.stride_k < 0 or a.stride_nb < 0) return invalid("exl3_mul24 moe_gu_f16 stride");
    if (@rem(a.stride_e, 4) != 0 or @rem(a.stride_k, 4) != 0 or @rem(a.stride_nb, 4) != 0)
        return invalid("exl3_mul24 moe_gu_f16 stride");
    if (a.xg == 0 or a.items == 0 or a.item_count == 0 or a.svh_g == 0 or a.svh_u == 0 or a.suh_d == 0 or a.xd == 0)
        return invalid("exl3_mul24 moe_gu_f16 ptr");
    if ((a.tg_ptrs == 0 and a.tg_base == 0) or (a.tu_ptrs == 0 and a.tu_base == 0))
        return invalid("exl3_mul24 moe_gu_f16 weight");
    if (a.xg % 16 != 0 or (a.xu != 0 and a.xu % 16 != 0)) return invalid("exl3_mul24 moe_gu_f16 align");
    if ((a.tg_base != 0 and a.tg_base % 16 != 0) or (a.tu_base != 0 and a.tu_base % 16 != 0))
        return invalid("exl3_mul24 moe_gu_f16 align");
    if ((a.tg_ptrs != 0 and a.tg_ptrs % 8 != 0) or (a.tu_ptrs != 0 and a.tu_ptrs % 8 != 0))
        return invalid("exl3_mul24 moe_gu_f16 align");
    if (a.items % 4 != 0 or a.item_count % 4 != 0 or a.svh_g % 8 != 0 or a.svh_u % 8 != 0 or a.suh_d % 8 != 0 or a.xd % 8 != 0)
        return invalid("exl3_mul24 moe_gu_f16 align");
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
    if (cap == 0 or a.k <= 0 or @rem(a.k, 16) != 0 or a.d <= 0 or @rem(a.d, 128) != 0)
        return invalid("exl3_mul24 moe_dn_f16 shape");
    if (a.y_kind < 0 or a.y_kind > 2) return invalid("exl3_mul24 moe_dn_f16 kind");
    if (a.stride_e < 0 or a.stride_k < 0 or a.stride_nb < 0) return invalid("exl3_mul24 moe_dn_f16 stride");
    if (@rem(a.stride_e, 4) != 0 or @rem(a.stride_k, 4) != 0 or @rem(a.stride_nb, 4) != 0)
        return invalid("exl3_mul24 moe_dn_f16 stride");
    if (a.xd == 0 or a.items == 0 or a.item_count == 0 or a.members == 0 or a.svh_d == 0 or a.y == 0)
        return invalid("exl3_mul24 moe_dn_f16 ptr");
    if (a.td_ptrs == 0 and a.td_base == 0) return invalid("exl3_mul24 moe_dn_f16 weight");
    if (a.xd % 16 != 0 or (a.td_base != 0 and a.td_base % 16 != 0) or (a.td_ptrs != 0 and a.td_ptrs % 8 != 0))
        return invalid("exl3_mul24 moe_dn_f16 align");
    if (a.items % 4 != 0 or a.item_count % 4 != 0 or a.members % 4 != 0 or a.svh_d % 8 != 0 or !alignedKind(a.y, a.y_kind))
        return invalid("exl3_mul24 moe_dn_f16 align");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const out_bytes: usize = if (a.y_kind == 0) 4 else 2;
    const step = subMsItemSlice(cap, pairs, d, k, halves, 1, out_bytes, sub_ms_target);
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
