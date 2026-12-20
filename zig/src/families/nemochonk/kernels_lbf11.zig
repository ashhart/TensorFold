//! LBF11 (100% bit-exact lossless 11.2-bit BF16, memcmp == 0) Metal 4 pipelines and dispatch helpers.
const std = @import("std");
const mtl = @import("metal");

const abi = @import("kernels_abi.zig");
const lmh = @import("kernels_lbf11_lmh.zig");
pub const Ref = abi.Ref;
pub const Lbf11Weight = abi.Lbf11Weight;
pub const XMode = abi.XMode;

pub const Lbf11Args = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32 = 0.0,
    e_base: u32,
    base_pair: u32,
    flags: u32 = 0,
};

pub const Lbf11GateDownArgs = extern struct {
    K: u32,
    N_gate: u32,
    N_down: u32,
    rows: u32,
    e_base: u32,
    base_pair: u32,
};

pub const Lbf11SampleArgs = extern struct {
    inv_t: f32 = 0.0,
    _pad: u32 = 0,
    key_base: [16]u64 = @splat(0),
};

pub const TreeBeamArgs = extern struct {
    d: u32,
    bn_prev: u32,
    next_bn: u32,
    beam_w: u32,
    beam_w0: u32,
    stride_k: u32,
    v_short: u32,
    max_nodes: u32,
    has_lut: u32,
    node_prune: f32,
    stop_thresh: f32,
    verify_base_ms: f32 = 0.0,
    verify_slope_ms: f32 = 0.0,
};

pub const TreeStateHdr = extern struct {
    ncands: u32,
    flen: u32,
    qkv_cursor: u32,
    levels_used: u32,
    best_fp: f32,
    out_count: u32,
    frontier: [4]u32,
    out_tokens: [16]u32,
    out_parents: [16]i32,
};

pub const Lbf11Meta = extern struct {
    e_base: u32,
    base_pair: u32,
    total_esc: u32,
    n_waves: u32,
};

pub const rbs = [_]u32{ 1, 2, 3, 4, 5, 8, 12, 16 };
const wv_rbs = [_]u32{ 8, 12, 16 };

pub const Pipelines = struct {
    hist: mtl.Pipeline,
    find_base: mtl.Pipeline,
    count_rows: mtl.Pipeline,
    scan_blk: mtl.Pipeline,
    scan_top: mtl.Pipeline,
    scan_add: mtl.Pipeline,
    pack_rows: mtl.Pipeline,
    unpack_bf16: mtl.Pipeline,

    gemv_bf16: [8]mtl.Pipeline,
    gemv_f32: [8]mtl.Pipeline,
    xpack_wv: mtl.Pipeline,
    tree_wv_bf16: [2]mtl.Pipeline,
    tree_wv_f32: [2]mtl.Pipeline,
    gate_down: [8]mtl.Pipeline,
    lmhead: [8]mtl.Pipeline,
    lmhead_wv: [2]mtl.Pipeline,
    shortlist_top6: [6]mtl.Pipeline,
    shortlist_top6_reduce: mtl.Pipeline,

    // Intra-TG Split-K (SK=2,3,4) + Xf32/WV + Greedy Fast LMHead!
    sk2_bf: [8]mtl.Pipeline,
    sk2_xf: [5]mtl.Pipeline,
    sk2_wv: [3]mtl.Pipeline,
    sk2_wv_2r: [3]mtl.Pipeline,
    sk3_bf: [8]mtl.Pipeline,
    sk4_bf: [8]mtl.Pipeline,
    sk4_xf: [5]mtl.Pipeline,
    sk4_wv: [3]mtl.Pipeline,
    sk4_gd_bf: [8]mtl.Pipeline,
    sk4_gd_xf: [5]mtl.Pipeline,
    sk4_gd_wv: [3]mtl.Pipeline,
    lmh_g_bf: [5]mtl.Pipeline,
    lmh_g_xf: [5]mtl.Pipeline,
    lmh_g_wv: [3]mtl.Pipeline,
    gwo_onorm_wv: [2]mtl.Pipeline,

    nax_tree_bf16: ?mtl.Pipeline = null,
    nax_tree_f32: ?mtl.Pipeline = null,
    nax_w256_n16_f32: ?mtl.Pipeline = null,
    lmh_nax16: ?mtl.Pipeline = null,
    lmh_nax16_greedy: ?mtl.Pipeline = null,
    lmh_nax16_db32: ?mtl.Pipeline = null,
    tree_beam_init: mtl.Pipeline,
    tree_beam_step: mtl.Pipeline,
    tree_finalize: mtl.Pipeline,
    tap: mtl.Pipeline,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = undefined;
        p.hist = try mtl.Pipeline.init(device, lib, "nc_lbf11_hist", false);
        p.find_base = try mtl.Pipeline.init(device, lib, "nc_lbf11_find_base", false);
        p.count_rows = try mtl.Pipeline.init(device, lib, "nc_lbf11_count_rows", false);
        p.scan_blk = try mtl.Pipeline.init(device, lib, "nc_lbf11_scan_blk", false);
        p.scan_top = try mtl.Pipeline.init(device, lib, "nc_lbf11_scan_top", false);
        p.scan_add = try mtl.Pipeline.init(device, lib, "nc_lbf11_scan_add", false);
        p.pack_rows = try mtl.Pipeline.init(device, lib, "nc_lbf11_pack_rows", false);
        p.unpack_bf16 = try mtl.Pipeline.init(device, lib, "nc_lbf11_unpack_bf16", false);

        for (rbs, 0..) |rb, i| {
            var b: [64]u8 = undefined;
            p.gemv_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_gemv_bf16_r{d}", .{rb}), false);
            p.gemv_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_gemv_f32_r{d}", .{rb}), false);
            p.gate_down[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_gate_down_r{d}", .{rb}), false);
            p.lmhead[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_lmhead_argmax_r{d}", .{rb}), false);
            p.sk2_bf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk2_bf_bf16_r{d}", .{rb}), false);
            p.sk3_bf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk3_bf_bf16_r{d}", .{rb}), false);
            p.sk4_bf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_bf_bf16_r{d}", .{rb}), false);
            p.sk4_gd_bf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_gd_bf_r{d}", .{rb}), false);
        }
        for (0..5) |i| {
            var b: [64]u8 = undefined;
            const rb = i + 1;
            p.sk2_xf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk2_xf_bf16_r{d}", .{rb}), false);
            p.sk4_xf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_xf_bf16_r{d}", .{rb}), false);
            p.sk4_gd_xf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_gd_xf_r{d}", .{rb}), false);
            p.lmh_g_bf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_lmh_g_bf_r{d}", .{rb}), false);
            p.lmh_g_xf[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_lmh_g_xf_r{d}", .{rb}), false);
        }
        for (wv_rbs, 0..) |rb, i| {
            var b: [64]u8 = undefined;
            p.sk2_wv[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk2_wv_bf16_r{d}", .{rb}), false);
            p.sk2_wv_2r[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk2_wv_2r_bf16_r{d}", .{rb}), false);
            p.sk4_wv[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_wv_bf16_r{d}", .{rb}), false);
            p.sk4_gd_wv[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_sk4_gd_wv_r{d}", .{rb}), false);
            p.lmh_g_wv[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_lmh_g_wv_r{d}", .{rb}), false);
        }

        p.xpack_wv = try mtl.Pipeline.init(device, lib, "nc_lbf11_xpack_wv", false);
        for ([_]u32{ 12, 16 }, 0..) |rb, i| {
            var b: [64]u8 = undefined;
            p.tree_wv_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_tree_wv_bf16_r{d}", .{rb}), false);
            p.tree_wv_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_tree_wv_f32_r{d}", .{rb}), false);
            p.lmhead_wv[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_lmhead_wv_r{d}", .{rb}), false);
        }
        for (0..6) |i| {
            var b: [64]u8 = undefined;
            p.shortlist_top6[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_lbf11_shortlist_top6_r{d}", .{i + 1}), false);
        }
        p.shortlist_top6_reduce = try mtl.Pipeline.init(device, lib, "nc_lbf11_shortlist_top6_reduce", false);
        p.nax_tree_bf16 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_nax_tree_bf16");
        p.nax_tree_f32 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_nax_tree_f32");
        p.nax_w256_n16_f32 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_nax_w256_n16_f32");
        p.lmh_nax16 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_lmh_nax16_argmax");
        p.gwo_onorm_wv[0] = try mtl.Pipeline.init(device, lib, "nc_lbf11_gwo_onorm_wv_r1", false);
        p.gwo_onorm_wv[1] = try mtl.Pipeline.init(device, lib, "nc_lbf11_gwo_onorm_wv_r2", false);
        p.lmh_nax16_greedy = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_lmh_nax16_greedy");
        p.lmh_nax16_db32 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_lmh_nax16_db32");
        p.tree_beam_init = try mtl.Pipeline.init(device, lib, "nc_tree_beam_init", false);
        p.tree_beam_step = try mtl.Pipeline.init(device, lib, "nc_tree_beam_step", false);
        p.tree_finalize = try mtl.Pipeline.init(device, lib, "nc_tree_finalize", false);
        p.tap = try mtl.Pipeline.init(device, lib, "nc_tap", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.hist.deinit();
        p.find_base.deinit();
        p.count_rows.deinit();
        p.scan_blk.deinit();
        p.scan_top.deinit();
        p.scan_add.deinit();
        p.pack_rows.deinit();
        p.unpack_bf16.deinit();
        for (0..8) |i| {
            p.gemv_bf16[i].deinit();
            p.gemv_f32[i].deinit();
            p.gate_down[i].deinit();
            p.lmhead[i].deinit();
            p.sk2_bf[i].deinit();
            p.sk3_bf[i].deinit();
            p.sk4_bf[i].deinit();
            p.sk4_gd_bf[i].deinit();
        }
        for (0..5) |i| {
            p.sk2_xf[i].deinit();
            p.sk4_xf[i].deinit();
            p.sk4_gd_xf[i].deinit();
            p.lmh_g_bf[i].deinit();
            p.lmh_g_xf[i].deinit();
        }
        for (0..3) |i| {
            p.sk2_wv[i].deinit();
            p.sk2_wv_2r[i].deinit();
            p.sk4_wv[i].deinit();
            p.sk4_gd_wv[i].deinit();
            p.lmh_g_wv[i].deinit();
        }
        for (0..2) |i| {
            p.tree_wv_bf16[i].deinit();
            p.tree_wv_f32[i].deinit();
            p.lmhead_wv[i].deinit();
        }
        p.xpack_wv.deinit();
        for (0..6) |i| p.shortlist_top6[i].deinit();
        p.shortlist_top6_reduce.deinit();
        if (p.nax_tree_bf16) |pl| pl.deinit();
        if (p.nax_tree_f32) |pl| pl.deinit();
        if (p.nax_w256_n16_f32) |pl| pl.deinit();
        if (p.lmh_nax16) |pl| pl.deinit();
        for (0..2) |i| p.gwo_onorm_wv[i].deinit();
        if (p.lmh_nax16_greedy) |pl| pl.deinit();
        if (p.lmh_nax16_db32) |pl| pl.deinit();
        p.tree_beam_init.deinit();
        p.tree_beam_step.deinit();
        p.tree_finalize.deinit();
        p.tap.deinit();
    }

    pub fn rbIndex(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 5) return rows - 1;
        if (rows <= 8) return 5;
        if (rows <= 12) return 6;
        return 7;
    }
    pub fn wvIndex(rows: u32) usize {
        if (rows <= 8) return 0;
        if (rows <= 12) return 1;
        return 2;
    }
    /// A projection's accumulation split must be independent of verification width.
    pub fn selectSk(K: u32, N: u32, out_f32: bool) u32 {
        if (out_f32) return 1;
        const nw = ((K >> 3) + 31) >> 5;
        if (nw >= 12 and N >= 1024 and N <= 20480 and (nw % 4 == 0)) {
            if (N <= 12288) return 4;
            return 2;
        }
        if (nw >= 6 and N >= 1024 and N <= 20480 and (nw % 2 == 0)) return 2;
        return 1;
    }
    pub fn supportsOutWv(K: u32, N: u32) bool {
        return selectSk(K, N, false) > 1 and (N % 256 == 0);
    }
    pub fn usesAux(K: u32, N: u32, rows: u32, out_f32: bool, x_mode: XMode) bool {
        const sk = selectSk(K, N, out_f32);
        if (sk == 2 or sk == 4) {
            return (x_mode == .xf32 and rows <= 2) or (x_mode == .wv and rows >= 6 and rows <= 16);
        }
        return sk == 1 and x_mode == .wv and rows >= 9 and rows <= 16;
    }
    pub fn gateDownUsesAux(K: u32, rows: u32, x_mode: XMode) bool {
        const nw = ((K >> 3) + 31) >> 5;
        if (nw < 4 or (nw % 4 != 0)) return false;
        return (x_mode == .xf32 and rows <= 2) or (x_mode == .wv and rows >= 6 and rows <= 16);
    }
    pub fn bind5(e: mtl.ComputeEncoder, a0: Ref, a1: Ref, a2: Ref, a3: Ref, a4: Ref) void {
        e.setBuffer(a0.buf, a0.off, 0);
        e.setBuffer(a1.buf, a1.off, 1);
        e.setBuffer(a2.buf, a2.off, 2);
        e.setBuffer(a3.buf, a3.off, 3);
        e.setBuffer(a4.buf, a4.off, 4);
    }

    pub fn xpackWave(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, xp: Ref, a: Lbf11Args) void {
        const blocks = a.K >> 3;
        const n_waves = (blocks + 31) >> 5;
        const total = n_waves * a.rows * 32;
        e.setPipeline(p.xpack_wv);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(xp.buf, xp.off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of((total + 127) / 128, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn unpackBf16(p: *const Pipelines, e: mtl.ComputeEncoder, lw: Lbf11Weight, dst: Ref, K: u32, N: u32) void {
        const a = Lbf11Args{
            .K = K,
            .N = N,
            .rows = 1,
            .x_stride = K,
            .y_stride = N,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        e.setPipeline(p.unpack_bf16);
        e.setBuffer(lw.data.buf, lw.data.off, 0);
        e.setBuffer(lw.esc.buf, lw.esc.off, 1);
        e.setBuffer(lw.row_esc.buf, lw.row_esc.off, 2);
        e.setBuffer(dst.buf, dst.off, 3);
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn naxTree(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        lw: Lbf11Weight,
        y: Ref,
        out_f32: bool,
        K: u32,
        N: u32,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        const a = Lbf11Args{
            .K = K,
            .N = N,
            .rows = rows,
            .x_stride = x_stride,
            .y_stride = y_stride,
            .clamp_scale = 0.0,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        e.setPipeline(if (out_f32) p.nax_tree_f32.? else p.nax_tree_bf16.?);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((N + 63) / 64, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
    }

    /// Packed-only weights cannot use the raw BF16 path for larger batches.
    pub fn densePackedRows(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, lw: Lbf11Weight, y: Ref, out_f32: bool, a: abi.DenseArgs, xp_wv: ?Ref) void {
        const out_elem: usize = if (out_f32) 4 else 2;
        var row: u32 = 0;
        while (row < a.rows) : (row += @min(a.rows - row, 16)) {
            if (row != 0 and e.dispatchType() == .concurrent) e.barrier();
            const count = @min(a.rows - row, 16);
            const x_part = x.at(@as(usize, row) * a.x_stride * 2);
            const y_part = y.at(@as(usize, row) * a.y_stride * out_elem);
            p.denseEx(e, x_part, .bf16, lw, y_part, out_f32, false, a.K, a.N, count, a.x_stride, a.y_stride, a.clamp_scale, xp_wv);
        }
    }

    fn dispatchSk(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        x_mode: XMode,
        lw: Lbf11Weight,
        y: Ref,
        a: Lbf11Args,
        xp_wv: ?Ref,
        xf: *const [5]mtl.Pipeline,
        wv: *const [3]mtl.Pipeline,
        bf: *const [8]mtl.Pipeline,
        tg_th: u32,
        wv_2r: bool,
    ) void {
        const rows = a.rows;
        var grid_x = a.N;
        if (x_mode == .xf32 and rows <= 2) {
            e.setPipeline(xf[rows - 1]);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
        } else if (x_mode == .wv and rows >= 6 and rows <= 16) {
            e.setPipeline(wv[wvIndex(rows)]);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
            if (wv_2r) grid_x = (a.N + 1) / 2;
        } else if (x_mode == .bf16 and rows >= 8 and rows <= 16 and xp_wv != null) {
            const xp = xp_wv.?;
            p.xpackWave(e, x, xp, a);
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(wv[wvIndex(rows)]);
            bind5(e, xp, lw.data, lw.esc, lw.row_esc, y);
            if (wv_2r) grid_x = (a.N + 1) / 2;
        } else {
            e.setPipeline(bf[rbIndex(rows)]);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
        }
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(grid_x, 1, 1), mtl.Size.of(tg_th, 1, 1));
    }

    /// Extended LBF11 dense GEMV supporting Intra-TG Split-K (SK=2,3,4), Xf32, X_wv, and fused out_wv.
    pub fn denseEx(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        x_mode: XMode,
        lw: Lbf11Weight,
        y: Ref,
        out_f32: bool,
        out_wv: bool,
        K: u32,
        N: u32,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        clamp_scale: f32,
        xp_wv: ?Ref,
    ) void {
        const a = Lbf11Args{
            .K = K,
            .N = N,
            .rows = rows,
            .x_stride = x_stride,
            .y_stride = y_stride,
            .clamp_scale = clamp_scale,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
            .flags = if (out_wv) 1 else 0,
        };
        const sk = selectSk(K, N, out_f32);
        if (sk == 2) {
            p.dispatchSk(e, x, x_mode, lw, y, a, xp_wv, &p.sk2_xf, &p.sk2_wv_2r, &p.sk2_bf, 64, true);
            return;
        }
        if (sk == 3) {
            e.setPipeline(p.sk3_bf[rbIndex(rows)]);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(N, 1, 1), mtl.Size.of(96, 1, 1));
            return;
        }
        if (sk == 4) {
            p.dispatchSk(e, x, x_mode, lw, y, a, xp_wv, &p.sk4_xf, &p.sk4_wv, &p.sk4_bf, 128, false);
            return;
        }

        if (x_mode == .bf16 and out_f32 and N >= 131072 and (K & 63) == 0) if (p.nax_w256_n16_f32) |pl| {
            e.setPipeline(pl);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((N + 15) / 16, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        // Fallback SK=1 (tiny N, large N > 20480, or FP32 output)
        if (x_mode == .wv and rows >= 9 and rows <= 16) {
            const ti: usize = if (rows <= 12) 0 else 1;
            e.setPipeline(if (out_f32) p.tree_wv_f32[ti] else p.tree_wv_bf16[ti]);
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (x_mode == .bf16 and rows >= 9 and rows <= 16 and N > 12288) {
            if (xp_wv) |xp| {
                const ti: usize = if (rows <= 12) 0 else 1;
                p.xpackWave(e, x, xp, a);
                if (e.dispatchType() == .concurrent) e.barrier();
                e.setPipeline(if (out_f32) p.tree_wv_f32[ti] else p.tree_wv_bf16[ti]);
                bind5(e, xp, lw.data, lw.esc, lw.row_esc, y);
                e.setValue(a, 5);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        const idx = rbIndex(rows);
        e.setPipeline(if (out_f32) p.gemv_f32[idx] else p.gemv_bf16[idx]);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, y);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn dense(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        lw: Lbf11Weight,
        y: Ref,
        out_f32: bool,
        K: u32,
        N: u32,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        clamp_scale: f32,
        xp_wv: ?Ref,
    ) void {
        p.denseEx(e, x, .bf16, lw, y, out_f32, false, K, N, rows, x_stride, y_stride, clamp_scale, xp_wv);
    }

    pub fn gateDownEx(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        x_mode: XMode,
        lw: Lbf11Weight,
        y_gate: Ref,
        y_down: Ref,
        K: u32,
        N_gate: u32,
        N_down: u32,
        rows: u32,
    ) void {
        const a = Lbf11GateDownArgs{
            .K = K,
            .N_gate = N_gate,
            .N_down = N_down,
            .rows = rows,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        const nw = ((K >> 3) + 31) >> 5;
        if (nw >= 4 and (nw % 4 == 0)) {
            if (x_mode == .xf32 and rows <= 2) {
                e.setPipeline(p.sk4_gd_xf[rows - 1]);
            } else if (x_mode == .wv and rows >= 6 and rows <= 16) {
                e.setPipeline(p.sk4_gd_wv[wvIndex(rows)]);
            } else {
                e.setPipeline(p.sk4_gd_bf[rbIndex(rows)]);
            }
            bind5(e, x, lw.data, lw.esc, lw.row_esc, y_gate);
            e.setBuffer(y_down.buf, y_down.off, 5);
            e.setValue(a, 6);
            e.dispatchGroups(mtl.Size.of(N_gate + N_down, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(p.gate_down[rbIndex(rows)]);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, y_gate);
        e.setBuffer(y_down.buf, y_down.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((N_gate + N_down + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn gateDown(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        lw: Lbf11Weight,
        y_gate: Ref,
        y_down: Ref,
        K: u32,
        N_gate: u32,
        N_down: u32,
        rows: u32,
    ) void {
        p.gateDownEx(e, x, .bf16, lw, y_gate, y_down, K, N_gate, N_down, rows);
    }

    pub fn gwoOnormWv(p: *const Pipelines, e: mtl.ComputeEncoder, gdp_u_wv: Ref, head_ss: Ref, o_norm: Ref, lw: Lbf11Weight, y: Ref, rows: u32, K: u32, N: u32, eps: f32) void {
        const a = Lbf11Args{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N, .clamp_scale = eps, .e_base = lw.e_base, .base_pair = lw.base_pair };
        const ri: usize = if (rows <= 1) 0 else 1;
        e.setPipeline(p.gwo_onorm_wv[ri]);
        e.setBuffer(gdp_u_wv.buf, gdp_u_wv.off, 0);
        e.setBuffer(head_ss.buf, head_ss.off, 1);
        e.setBuffer(o_norm.buf, o_norm.off, 2);
        e.setBuffer(lw.data.buf, lw.data.off, 3);
        e.setBuffer(lw.esc.buf, lw.esc.off, 4);
        e.setBuffer(lw.row_esc.buf, lw.row_esc.off, 5);
        e.setBuffer(y.buf, y.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(N, 1, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn lmheadSampleEx(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, x_aux: ?Ref, x_mode: XMode, lw: Lbf11Weight, parts: Ref, out: Ref, join_n: mtl.Pipeline, rows: u32, K: u32, V: u32, xp_wv: ?Ref, sa: Lbf11SampleArgs) void {
        lmh.lmheadSampleEx(p, e, x, x_aux, x_mode, lw, parts, out, join_n, rows, K, V, xp_wv, sa);
    }
    pub fn lmheadArgmax(p: *const Pipelines, e: mtl.ComputeEncoder, join_n: mtl.Pipeline, x: Ref, lw: Lbf11Weight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32, xp_wv: ?Ref, sa: Lbf11SampleArgs) void {
        lmh.lmheadArgmax(p, e, join_n, x, lw, parts, out, rows, K, V, xp_wv, sa);
    }
    pub fn shortlistTop6(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, lw: Lbf11Weight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, rows: u32, K: u32, V_short: u32) void {
        lmh.shortlistTop6(p, e, x, lw, p_vals, p_ids, p_lse, out_ids, out_probs, rows, K, V_short);
    }
    pub fn treeBeamInit(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
        lmh.treeBeamInit(p, e, s_ids, s_probs, lut, st, d_ids, h_idx, anc, a);
    }
    pub fn treeBeamStep(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
        lmh.treeBeamStep(p, e, s_ids, s_probs, lut, st, d_ids, h_idx, anc, a);
    }
    pub fn treeFinalize(p: *const Pipelines, e: mtl.ComputeEncoder, st: Ref, a: TreeBeamArgs) void {
        lmh.treeFinalize(p, e, st, a);
    }
};
