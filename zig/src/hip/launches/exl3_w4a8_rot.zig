//! Fused gfx12 BF16 WMMA MoE router + exact top-k + softmax + shared gate launcher (exl3_moe_router.hpp).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const runtime = @import("../runtime.zig");
const exl3 = @import("exl3.zig");
const w4a8 = @import("exl3_w4a8.zig");
const launch = @import("../launch.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const MoeGateUpSplitArgs = extern struct {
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
    g_out: u64,
    u_out: u64,
    k: c_int,
    n: c_int,
    item_start: c_int,
};

pub const MoeSiluRotArgs = extern struct {
    g_in: u64,
    u_in: u64,
    items: u64,
    item_count: u64,
    suh_d: u64,
    dst_q: u64,
    dst_scale: u64,
    dst_sum: u64,
    n: c_int,
    limit: f32,
    act_mode: c_int,
    item_start: c_int,
};

/// moe_combine_hc arguments, beside the routed MoE launchers that feed it.
pub const MoeCombineHcArgs = extern struct {
    y: u64,
    y_kind: c_int,
    wts: u64,
    shared: u64,
    h: u64,
    inject: u64,
    part_sq: u64,
    kind: c_int,
    m: c_int,
    top_k: c_int,
    wts_stride: c_int,
    d: c_int,
    streams: c_int,
    m0: c_int,
    shared_kind: c_int = 0,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub fn moeGateUpSplit(l: *const Launcher, halves: u32, args: MoeGateUpSplitArgs, item_slice: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 w4a8 moe_gateup_split width");
    if (!exl3.fits(1, @intCast(args.k), @intCast(args.n)) or item_slice == 0)
        return invalid("exl3 w4a8 moe_gateup_split");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_gateup_split[wi], dim(2 * (@as(usize, @intCast(args.n)) / 128), item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeGateUpSplitSubMs(l: *const Launcher, halves: u32, args: MoeGateUpSplitArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const slice = w4a8.subMsItemSlice(max_items, pairs, @intCast(args.n), @intCast(args.k), halves, 2, 4, w4a8.sub_ms_target);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        const cnt = @min(slice, stop - start);
        var cur = args;
        cur.item_start = @intCast(start);
        try moeGateUpSplit(l, halves, cur, cnt, s);
        launches += 1;
    }
    return launches;
}

pub fn moeSiluRotIn(l: *const Launcher, args: MoeSiluRotArgs, item_slice: usize, s: S) Error!void {
    if (!exl3.fits(1, @intCast(args.n), 128) or item_slice == 0) return invalid("exl3 w4a8 moe_silu_rot_in");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_silu_rot_in, dim(cdiv(w4a8.moe_tile, 8), item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeSiluRotInSubMs(l: *const Launcher, args: MoeSiluRotArgs, max_items: usize, pairs: usize, s: S) Error!usize {
    const bytes = @as(f64, @floatFromInt(pairs)) * @as(f64, @floatFromInt(@as(usize, @intCast(args.n)))) * 5.0;
    const est = w4a8.estimateMs(0, bytes);
    const raw_slice = if (est <= w4a8.sub_ms_target or max_items <= 1) max_items else @max(1, cdiv(max_items, @as(usize, @intFromFloat(@ceil(est / w4a8.sub_ms_target)))));
    const slice = @min(most_yz, raw_slice);
    var launches: usize = 0;
    var start: usize = @intCast(args.item_start);
    const stop = start + max_items;
    while (start < stop) : (start += slice) {
        var cur = args;
        cur.item_start = @intCast(start);
        try moeSiluRotIn(l, cur, @min(slice, stop - start), s);
        launches += 1;
    }
    return launches;
}

pub const MoeRotInTokArgs = extern struct {
    x: u64,
    pick: u64,
    inv_pos: u64,
    suh_g: u64,
    suh_u: u64,
    xg_q: u64,
    xg_scale: u64,
    xg_sum: u64,
    xu_q: u64,
    xu_scale: u64,
    xu_sum: u64,
    m: c_int,
    k: c_int,
    experts: c_int,
    pick_stride: c_int,
    top_k: c_int,
    m0: c_int,
};

/// error.Invalid, silent, unless the token-outer rot_in shape is launchable.
pub fn validateRotInTok(args: MoeRotInTokArgs, row_count: usize) Error!void {
    if (args.m <= 0 or row_count == 0 or args.k <= 0 or args.k > 2048 or @rem(args.k, 128) != 0) return error.Invalid;
    if (args.experts <= 0 or args.top_k <= 0 or args.pick_stride < args.top_k or args.inv_pos == 0) return error.Invalid;
}

pub fn moeRotInTok(l: *const Launcher, args: MoeRotInTokArgs, row_count: usize, s: S) Error!void {
    validateRotInTok(args, row_count) catch return invalid("exl3 w4a8 moe_rot_in_tok");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.moe_rot_in_tok, dim(row_count, 1, 1), dim(64, 1, 1), 0, s, &a);
}

pub fn moeRotInTokSubMs(l: *const Launcher, args: MoeRotInTokArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m);
    const k: usize = @intCast(args.k);
    const tk: usize = @intCast(args.top_k);
    const mats: f64 = if (args.xu_q != 0) 2.0 else 1.0;
    const bytes = @as(f64, @floatFromInt(m_total * tk * k)) * (mats + 0.25);
    const est = w4a8.estimateMs(0, bytes);
    const raw_slice = if (est <= w4a8.sub_ms_target or m_total <= 256)
        m_total
    else
        @max(256, cdiv(m_total, @as(usize, @intFromFloat(@ceil(est / w4a8.sub_ms_target)))));
    const slice = @min(most_yz, raw_slice);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = m_total;
    while (r < r_end) : (r += slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        try moeRotInTok(l, cur, @min(slice, r_end - r), s);
        launches += 1;
    }
    return launches;
}

pub const AccFns = struct {
    moe_down_acc_k8: Function,
    moe_down_acc_k10: Function,
    moe_combine_hc_i32: Function,

    pub fn load(mod: Module) Error!AccFns {
        return .{
            .moe_down_acc_k8 = try mod.function("tf_exl3_w4a8_moe_down_acc_k8"),
            .moe_down_acc_k10 = try mod.function("tf_exl3_w4a8_moe_down_acc_k10"),
            .moe_combine_hc_i32 = try mod.function("tf_exl3_w4a8_moe_combine_hc_i32"),
        };
    }
};

pub const MoeDownAccArgs = extern struct {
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
    wts: u64,
    svh_d: u64,
    acc: u64,
    ovf_log: u64,
    ovf_row: u64,
    ovf_count: u64,
    k: c_int,
    d: c_int,
    m: c_int,
    top_k: c_int,
    wts_stride: c_int,
    nb0: c_int,
    nb_slice: c_int,
    item_start: c_int,
    slice_idx: c_int = 0,
};

pub const MoeCombineI32Args = extern struct {
    acc: u64,
    ovf_log: u64,
    ovf_row: u64,
    ovf_count: u64,
    wts: u64,
    shared: u64,
    h: u64,
    inject: u64,
    part_sq: u64,
    shared_kind: c_int,
    kind: c_int,
    m: c_int,
    top_k: c_int,
    wts_stride: c_int,
    d: c_int,
    streams: c_int,
    nb0: c_int,
    nb_slice: c_int,
    m0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
    slice_idx: c_int = 0,
};

pub const moe_ovf_cap: usize = 262144;

pub fn moeAccNbSlice(rows: usize, d: usize) usize {
    const nb_tot = d / 128;
    if (rows <= 2048) return nb_tot;
    if (rows <= 8192) return @min(nb_tot, 8);
    return @min(nb_tot, 2);
}

pub const MoeAccSlab = struct {
    acc_off: usize,
    row_off: usize,
    count_off: usize,
    zero_bytes: usize,
    log_off: usize,
    total_bytes: usize,
    nb_slice: usize,
    n_slices: usize,
};

pub fn moeAccSlabLayout(rows: usize, d: usize) MoeAccSlab {
    const nb_tot = d / 128;
    const nb_slice = moeAccNbSlice(rows, d);
    const n_slices = cdiv(nb_tot, nb_slice);
    const acc_bytes = rows * nb_slice * 128 * @sizeOf(i32);
    const row_off = std.mem.alignForward(usize, acc_bytes, 256);
    const row_bytes = rows * nb_slice;
    const count_off = std.mem.alignForward(usize, row_off + row_bytes, 256);
    const count_bytes = n_slices * @sizeOf(u32);
    const zero_bytes = count_off + count_bytes;
    const log_off = std.mem.alignForward(usize, zero_bytes, 256);
    const log_bytes = moe_ovf_cap * 16;
    return .{
        .acc_off = 0,
        .row_off = row_off,
        .count_off = count_off,
        .zero_bytes = zero_bytes,
        .log_off = log_off,
        .total_bytes = log_off + log_bytes,
        .nb_slice = nb_slice,
        .n_slices = n_slices,
    };
}

pub fn moeDownAcc(l: *const Launcher, halves: u32, args: MoeDownAccArgs, item_slice: usize, s: S) Error!void {
    const func = switch (halves) {
        8 => l.exl3_w4a8.acc.moe_down_acc_k8,
        10 => l.exl3_w4a8.acc.moe_down_acc_k10,
        else => return invalid("exl3 w4a8 moe_down_acc width"),
    };
    if (!exl3.fits(1, @intCast(args.k), @intCast(args.d)) or item_slice == 0 or args.nb_slice <= 0)
        return invalid("exl3 w4a8 moe_down_acc");
    var a: Args = .{};
    try a.add(args);
    try l.go(func, dim(@as(usize, @intCast(args.nb_slice)), item_slice, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeCombineHcI32(l: *const Launcher, args: MoeCombineI32Args, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.d <= 0 or @rem(args.d, 128) != 0)
        return invalid("exl3 w4a8 moe_combine_hc_i32");
    if (args.streams <= 0 or args.streams > 8 or args.nb_slice <= 0)
        return invalid("exl3 w4a8 moe_combine_hc_i32 shape");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_w4a8.acc.moe_combine_hc_i32, dim(cdiv(@as(usize, @intCast(args.nb_slice)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// L3-pinned nb-sliced split int32/int64 atomic moe_down interleaved with slim combine_hc (zeroes acc+meta only).
pub fn moeDownCombineI32SubMs(
    l: *const Launcher,
    halves: u32,
    down: MoeDownAccArgs,
    comb: MoeCombineI32Args,
    max_items: usize,
    pairs: usize,
    s: S,
) Error!usize {
    const rows: usize = @intCast(down.m);
    const d: usize = @intCast(down.d);
    const nb_tot = d / 128;
    const slab = moeAccSlabLayout(rows, d);
    const nb_slice = slab.nb_slice;
    if (s != util.counting and slab.zero_bytes != 0)
        try runtime.check(l.r.api.hipMemsetAsync(@ptrFromInt(down.acc), 0, slab.zero_bytes, s));
    var launches: usize = 0;
    var nb0: usize = 0;
    var slice_idx: usize = 0;
    while (nb0 < nb_tot) : ({
        nb0 += nb_slice;
        slice_idx += 1;
    }) {
        const cur = @min(nb_slice, nb_tot - nb0);
        const islice = w4a8.subMsItemSlice(max_items, pairs, cur * 128, @intCast(down.k), halves, 1, 1, w4a8.sub_ms_target);
        var start: usize = @intCast(down.item_start);
        const stop = start + max_items;
        while (start < stop) : (start += islice) {
            var da = down;
            da.nb0 = @intCast(nb0);
            da.nb_slice = @intCast(cur);
            da.item_start = @intCast(start);
            da.slice_idx = @intCast(slice_idx);
            try moeDownAcc(l, halves, da, @min(islice, stop - start), s);
            launches += 1;
        }
        const comb_bytes = @as(f64, @floatFromInt(rows * cur * 128)) * (2.0 * @as(f64, @floatFromInt(comb.streams)) * 2.0 + 6.0);
        const comb_est = w4a8.estimateMs(0, comb_bytes);
        const raw_r = if (comb_est <= w4a8.sub_ms_target or rows <= 256)
            rows
        else
            @max(256, cdiv(rows, @as(usize, @intFromFloat(@ceil(comb_est / w4a8.sub_ms_target)))));
        const rslice = @min(most_yz, raw_r);
        var r: usize = 0;
        while (r < rows) : (r += rslice) {
            var ca = comb;
            ca.nb0 = @intCast(nb0);
            ca.nb_slice = @intCast(cur);
            ca.m0 = @intCast(r);
            ca.slice_idx = @intCast(slice_idx);
            try moeCombineHcI32(l, ca, @min(rslice, rows - r), s);
            launches += 1;
        }
    }
    return launches;
}

test "exl3 router: ABI sizes and sub-ms token-outer rot_in / bf16 router guards" {
    const counting = util.counting;
    try std.testing.expect(@sizeOf(MoeGateUpSplitArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeSiluRotArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeRotInTokArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeDownAccArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeCombineI32Args) <= Args.max_bytes);
    var l: Launcher = undefined;
    try std.testing.expectError(error.Invalid, validateRotInTok(.{
        .x = 1,
        .pick = 1,
        .inv_pos = 0,
        .suh_g = 1,
        .suh_u = 1,
        .xg_q = 1,
        .xg_scale = 1,
        .xg_sum = 1,
        .xu_q = 1,
        .xu_scale = 1,
        .xu_sum = 1,
        .m = 64,
        .k = 2048,
        .experts = 256,
        .pick_stride = 8,
        .top_k = 8,
        .m0 = 0,
    }, 64));
    const n8k = try moeRotInTokSubMs(&l, .{
        .x = 1,
        .pick = 1,
        .inv_pos = 1,
        .suh_g = 1,
        .suh_u = 1,
        .xg_q = 1,
        .xg_scale = 1,
        .xg_sum = 1,
        .xu_q = 1,
        .xu_scale = 1,
        .xu_sum = 1,
        .m = 8192,
        .k = 2048,
        .experts = 256,
        .pick_stride = 8,
        .top_k = 8,
        .m0 = 0,
    }, counting);
    const n32k = try moeRotInTokSubMs(&l, .{
        .x = 1,
        .pick = 1,
        .inv_pos = 1,
        .suh_g = 1,
        .suh_u = 1,
        .xg_q = 1,
        .xg_scale = 1,
        .xg_sum = 1,
        .xu_q = 1,
        .xu_scale = 1,
        .xu_sum = 1,
        .m = 32768,
        .k = 2048,
        .experts = 256,
        .pick_stride = 8,
        .top_k = 8,
        .m0 = 0,
    }, counting);
    try std.testing.expect(n8k >= 1 and n32k > n8k);
}
