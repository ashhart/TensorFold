//! LBF11 (100% bit-exact lossless 11.2-bit BF16, memcmp == 0) Metal 4 pipelines and dispatch helpers.
const std = @import("std");
const mtl = @import("metal");

const abi = @import("kernels_abi.zig");
pub const Ref = abi.Ref;
pub const Lbf11Weight = abi.Lbf11Weight;

pub const Lbf11Args = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32 = 0.0,
    e_base: u32,
    base_pair: u32,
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

    nax_tree_bf16: ?mtl.Pipeline = null,
    nax_tree_f32: ?mtl.Pipeline = null,
    lmh_nax16: ?mtl.Pipeline = null,
    tree_beam_init: mtl.Pipeline,
    tree_beam_step: mtl.Pipeline,
    tree_finalize: mtl.Pipeline,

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
        p.lmh_nax16 = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_lbf11_lmh_nax16_argmax");
        p.tree_beam_init = try mtl.Pipeline.init(device, lib, "nc_tree_beam_init", false);
        p.tree_beam_step = try mtl.Pipeline.init(device, lib, "nc_tree_beam_step", false);
        p.tree_finalize = try mtl.Pipeline.init(device, lib, "nc_tree_finalize", false);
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
        }
        p.xpack_wv.deinit();
        for (0..2) |i| {
            p.tree_wv_bf16[i].deinit();
            p.tree_wv_f32[i].deinit();
            p.lmhead_wv[i].deinit();
        }
        for (0..6) |i| p.shortlist_top6[i].deinit();
        p.shortlist_top6_reduce.deinit();
        if (p.nax_tree_bf16) |pl| pl.deinit();
        if (p.nax_tree_f32) |pl| pl.deinit();
        if (p.lmh_nax16) |pl| pl.deinit();
        p.tree_beam_init.deinit();
        p.tree_beam_step.deinit();
        p.tree_finalize.deinit();
    }

    fn rbIndex(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 5) return rows - 1;
        if (rows <= 8) return 5;
        if (rows <= 12) return 6;
        return 7;
    }

    fn bind5(e: mtl.ComputeEncoder, a0: Ref, a1: Ref, a2: Ref, a3: Ref, a4: Ref) void {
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
        const a = Lbf11Args{
            .K = K,
            .N = N,
            .rows = rows,
            .x_stride = x_stride,
            .y_stride = y_stride,
            .clamp_scale = clamp_scale,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        if (rows >= 9 and rows <= 16) {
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
        const a = Lbf11GateDownArgs{
            .K = K,
            .N_gate = N_gate,
            .N_down = N_down,
            .rows = rows,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        e.setPipeline(p.gate_down[rbIndex(rows)]);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, y_gate);
        e.setBuffer(y_down.buf, y_down.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((N_gate + N_down + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn lmheadArgmax(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        join_n: mtl.Pipeline,
        x: Ref,
        lw: Lbf11Weight,
        parts: Ref,
        out: Ref,
        rows: u32,
        K: u32,
        V: u32,
        xp_wv: ?Ref,
        sa: Lbf11SampleArgs,
    ) void {
        const a = Lbf11Args{
            .K = K,
            .N = V,
            .rows = rows,
            .x_stride = K,
            .y_stride = V,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        const nparts: u32 = if (V >= 131072) 4096 else 1024;
        if (rows >= 9 and rows <= 12) {
            if (xp_wv) |xp| {
                p.xpackWave(e, x, xp, a);
                if (e.dispatchType() == .concurrent) e.barrier();
                e.setPipeline(p.lmhead_wv[0]);
                bind5(e, xp, lw.data, lw.esc, lw.row_esc, parts);
                e.setValue(a, 5);
                e.setValue(sa, 6);
                e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
                if (e.dispatchType() == .concurrent) e.barrier();
                e.setPipeline(join_n);
                e.setBuffer(parts.buf, parts.off, 0);
                e.setBuffer(out.buf, out.off, 1);
                e.setValue(nparts, 2);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        if (rows >= 13 and rows <= 16) {
            if (p.lmh_nax16) |pl| {
                e.setPipeline(pl);
                bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
                e.setValue(a, 5);
                e.setValue(sa, 6);
                e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
                if (e.dispatchType() == .concurrent) e.barrier();
                e.setPipeline(join_n);
                e.setBuffer(parts.buf, parts.off, 0);
                e.setBuffer(out.buf, out.off, 1);
                e.setValue(nparts, 2);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        e.setPipeline(p.lmhead[rbIndex(rows)]);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
        e.setValue(a, 5);
        e.setValue(sa, 6);
        e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(join_n);
        e.setBuffer(parts.buf, parts.off, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(nparts, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn shortlistTop6(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        lw: Lbf11Weight,
        p_vals: Ref,
        p_ids: Ref,
        p_lse: Ref,
        out_ids: Ref,
        out_probs: Ref,
        rows: u32,
        K: u32,
        V_short: u32,
    ) void {
        const a = Lbf11Args{
            .K = K,
            .N = V_short,
            .rows = rows,
            .x_stride = K,
            .y_stride = V_short,
            .e_base = lw.e_base,
            .base_pair = lw.base_pair,
        };
        const ntg: u32 = if (rows == 1 or rows == 3 or rows == 6) 1024 else 512;
        const rb: usize = if (rows <= 1) 0 else @min(rows, 6) - 1;
        e.setPipeline(p.shortlist_top6[rb]);
        bind5(e, x, lw.data, lw.esc, lw.row_esc, p_vals);
        e.setBuffer(p_ids.buf, p_ids.off, 5);
        e.setBuffer(p_lse.buf, p_lse.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(p.shortlist_top6_reduce);
        bind5(e, p_vals, p_ids, p_lse, out_ids, out_probs);
        e.setValue(ntg, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }
    pub fn treeBeamInit(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
        e.setPipeline(p.tree_beam_init);
        bind5(e, s_ids, s_probs, lut, st, d_ids);
        e.setBuffer(h_idx.buf, h_idx.off, 5);
        e.setBuffer(anc.buf, anc.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn treeBeamStep(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
        e.setPipeline(p.tree_beam_step);
        bind5(e, s_ids, s_probs, lut, st, d_ids);
        e.setBuffer(h_idx.buf, h_idx.off, 5);
        e.setBuffer(anc.buf, anc.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn treeFinalize(p: *const Pipelines, e: mtl.ComputeEncoder, st: Ref, a: TreeBeamArgs) void {
        e.setPipeline(p.tree_finalize);
        e.setBuffer(st.buf, st.off, 0);
        e.setValue(a, 1);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    }
};
