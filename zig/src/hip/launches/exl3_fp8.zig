//! Opt-in gfx12 FP8 WMMA launches for EXL3 dense, grouped, and fused-epilogue prefill GEMMs (exl3_dense_fp8.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const launch = @import("../launch.zig");
const pre = @import("exl3_prefill.zig");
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
pub const max_group: usize = 4;
const est_fp8_tflops: f64 = 175.0;
const est_bw_gbs: f64 = 480.0;

/// Opt-in EXL3 FP8 WMMA prefill mode (off by default; bound once at Launcher.load on gfx1201).
pub const Mode = enum { off, dense, on };

/// Load-time bound EXL3 FP8 prefill adapter: routes eligible prefill projections to FP8 WMMA on gfx1201 only.
pub const Adapter = struct {
    mode: Mode = .off,

    pub fn bind(want: Mode, has_wmma12: bool) Adapter {
        return .{ .mode = if (has_wmma12) want else .off };
    }

    /// Fused dense mixer projections (GDN/QSA in_proj and out_proj+HC) where fused FP8 beats FP16 and unfused W4A8.
    pub fn denseFp8(a: Adapter) bool {
        return a.mode != .off;
    }

    /// Standalone hidden dense EXL3 prefill projections outside the fused mixer path (excluding lm_head).
    pub fn allDenseFp8(a: Adapter) bool {
        return a.mode == .on;
    }
};

pub const Fns = struct {
    rot_in_group: Function,
    quant_xh_group: Function,
    dense: [widths.len]Function,
    dense_group: [widths.len]Function,
    dense_fused: [widths.len]Function,

    pub fn load(mod: Module) Error!Fns {
        var f: Fns = .{
            .rot_in_group = try mod.function("tf_exl3_rot_in_group_fp8"),
            .quant_xh_group = try mod.function("tf_exl3_quant_xh_group_fp8"),
            .dense = undefined,
            .dense_group = undefined,
            .dense_fused = undefined,
        };
        inline for (widths, 0..) |k2, i| {
            f.dense[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_dense_fp8_k{d}", .{k2}));
            f.dense_group[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_dense_group_fp8_k{d}", .{k2}));
            f.dense_fused[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_dense_fused_fp8_k{d}", .{k2}));
        }
        return f;
    }
};

pub const RotGroupArgs = extern struct {
    x: u64,
    x_kind: c_int,
    suh: [max_group]u64,
    xh_fp8: [max_group]u64,
    xa_blk: [max_group]u64,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
};

pub const QuantGroupArgs = extern struct {
    xh: [max_group]u64,
    xh_fp8: [max_group]u64,
    xa_blk: [max_group]u64,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
};

pub const DenseMat = extern struct {
    xh_fp8: u64,
    xa_blk: u64,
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

pub const DenseFusedArgs = extern struct {
    xh_fp8: u64,
    xa_blk: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    rinv: u64,
    out: u64,
    aux: u64,
    row_gate: u64,
    part_sq: u64,
    kind: c_int,
    epi_mode: c_int,
    streams: c_int,
    gate_stride: c_int,
    gate_off: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

fn estimateFp8Ms(flops: f64, bytes: f64) f64 {
    return @max(flops / (est_fp8_tflops * 1e9), bytes / (est_bw_gbs * 1e6));
}

pub fn subMsRowSlice(rows: usize, n_total: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    if (rows <= dense_bm) return rows;
    const f_rows: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_total);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_rows * f_n * f_k;
    const bytes = f_rows * f_k + f_n * f_k * (f_h / 16.0) + f_rows * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateFp8Ms(flops, bytes);
    const max_rows = most_yz * dense_bm;
    if (est <= target_ms) return @min(rows, max_rows);
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    const raw = cdiv(rows, slices);
    return @min(max_rows, @max(dense_bm, cdiv(raw, dense_bm) * dense_bm));
}

pub fn subMsNBlockSlice(rows: usize, n_blocks: usize, k: usize, halves: u32, out_bytes: usize, target_ms: f64) usize {
    if (n_blocks <= 1) return n_blocks;
    const f_rows: f64 = @floatFromInt(rows);
    const f_n: f64 = @floatFromInt(n_blocks * 128);
    const f_k: f64 = @floatFromInt(k);
    const f_h: f64 = @floatFromInt(halves);
    const flops = 2.0 * f_rows * f_n * f_k;
    const bytes = f_rows * f_k + f_n * f_k * (f_h / 16.0) + f_rows * f_n * @as(f64, @floatFromInt(out_bytes));
    const est = estimateFp8Ms(flops, bytes);
    if (est <= target_ms) return n_blocks;
    const slices: usize = @intFromFloat(@ceil(est / target_ms));
    return @max(1, cdiv(n_blocks, slices));
}

pub fn rotInGroup(l: *const Launcher, args: RotGroupArgs, row_count: usize, s: S) Error!void {
    if (args.count < 1 or args.count > max_group or row_count == 0) return invalid("exl3 fp8 rot_in_group");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), 128) or args.x_kind < 0 or args.x_kind > 2)
        return invalid("exl3 fp8 rot_in_group shape");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fp8.rot_in_group, dim(row_count, 1, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn quantXhGroup(l: *const Launcher, args: QuantGroupArgs, row_count: usize, s: S) Error!void {
    if (args.count < 1 or args.count > max_group or row_count == 0) return invalid("exl3 fp8 quant_xh");
    if (args.m <= 0 or args.k <= 0 or @rem(args.k, 128) != 0) return invalid("exl3 fp8 quant_xh shape");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fp8.quant_xh_group, dim(row_count, @as(usize, @intCast(args.count)), 1), dim(256, 1, 1), 0, s, &a);
}

pub fn dense(l: *const Launcher, halves: u32, args: DenseArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 fp8 dense width");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.mat.n)) or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 fp8 dense");
    if (@rem(args.k, 32) != 0 or (args.mat.y_kind != 0 and args.mat.y_kind != 2)) return invalid("exl3 fp8 dense kind");
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_fp8.dense[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseSubMs(l: *const Launcher, halves: u32, args: DenseArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.mat.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.mat.y_kind == 0) 4 else 2;
    const m_slice = subMsRowSlice(m_total, n, k, halves, out_b, pre.sub_ms_target);
    const nb_slice = subMsNBlockSlice(@min(m_slice, m_total), n_blocks, k, halves, out_b, pre.sub_ms_target);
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

pub fn denseGroup(l: *const Launcher, halves: u32, args: DenseGroupArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 fp8 dense_group width");
    if (args.count < 1 or args.count > max_group or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 fp8 dense_group");
    const k: usize = @intCast(args.k);
    const m: usize = @intCast(args.m);
    if (k % 32 != 0) return invalid("exl3 fp8 dense_group k");
    for (0..@intCast(args.count)) |i| {
        if (!exl3.fits(m, k, @intCast(args.mats[i].n))) return invalid("exl3 fp8 dense_group shape");
        if (args.mats[i].y_kind != 0 and args.mats[i].y_kind != 2) return invalid("exl3 fp8 dense_group kind");
    }
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_fp8.dense_group[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseGroupSubMs(l: *const Launcher, halves: u32, args: DenseGroupArgs, s: S) Error!usize {
    var n_total: usize = 0;
    for (0..@intCast(args.count)) |i| n_total += @intCast(args.mats[i].n);
    const nb_total = n_total / 128;
    const m_total: usize = @intCast(args.m_count);
    const m_slice = subMsRowSlice(m_total, n_total, @intCast(args.k), halves, 2, pre.sub_ms_target);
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

pub fn denseFused(l: *const Launcher, halves: u32, args: DenseFusedArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 fp8 dense_fused width");
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)) or args.m_count <= 0 or nb_count == 0)
        return invalid("exl3 fp8 dense_fused shape");
    if (@rem(args.k, 32) != 0 or args.epi_mode < 0 or args.epi_mode > 2 or args.kind < 0 or args.kind > 2)
        return invalid("exl3 fp8 dense_fused mode");
    if (args.epi_mode == @backingInt(fus.EpiMode.hc_write) and (args.streams <= 0 or args.streams > 8 or args.kind == 0))
        return invalid("exl3 fp8 dense_fused hc");
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_fp8.dense_fused[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseFusedSubMs(l: *const Launcher, halves: u32, args: DenseFusedArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.epi_mode == @backingInt(fus.EpiMode.hc_write))
        @as(usize, @intCast(args.streams)) * 4
    else if (args.kind == 0) 4 else 2;
    const m_slice = subMsRowSlice(m_total, n, k, halves, out_b, pre.sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        try denseFused(l, halves, cur, n_blocks, s);
        launches += 1;
    }
    return launches;
}

test "exl3 fp8: ABI sizes fit launch args, adapter binding, and sub-ms row slicing" {
    try std.testing.expect(@sizeOf(RotGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(QuantGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseFusedArgs) <= Args.max_bytes);
    try std.testing.expect(!Adapter.bind(.off, true).denseFp8());
    try std.testing.expect(Adapter.bind(.dense, true).denseFp8() and !Adapter.bind(.dense, true).allDenseFp8());
    try std.testing.expect(Adapter.bind(.on, true).denseFp8() and Adapter.bind(.on, true).allDenseFp8());
    try std.testing.expect(!Adapter.bind(.on, false).denseFp8() and !Adapter.bind(.on, false).allDenseFp8());
    const slice = subMsRowSlice(8192, 12288, 2048, 12, 2, pre.sub_ms_target);
    try std.testing.expect(slice >= dense_bm and slice < 8192 and slice % dense_bm == 0);
}
