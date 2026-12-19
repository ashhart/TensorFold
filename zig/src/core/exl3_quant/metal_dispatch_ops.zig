//! Metal compute encoder helpers for GEMM, Gram, refit, scaling, permutation, and g-search MSE kernels.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");

pub const FwhtArgs = extern struct { k: u32, n: u32, scale_mode: u32, pad: u32 = 0 };
pub const LdlqArgs = extern struct { k: u32, n: u32, block_k: u32, hat_row: u32, row_start: u32 = 0, pad: [3]u32 = .{ 0, 0, 0 } };
pub const RefitArgs = extern struct {
    k: u32,
    n: u32,
    k_orig: u32 = 0,
    n_orig: u32 = 0,
    write_hat: u32 = 0,
    pad: [3]u32 = .{ 0, 0, 0 },
};
pub const GsearchMseArgs = extern struct {
    n_cands: u32,
    n_groups: u32,
    m_per_g: u32,
    n_samp: u32,
    pad: [4]u32 = .{ 0, 0, 0, 0 },
};

comptime {
    if (@sizeOf(FwhtArgs) != 16) @compileError("FwhtArgs ABI size mismatch");
    if (@sizeOf(LdlqArgs) != 32) @compileError("LdlqArgs ABI size mismatch");
    if (@sizeOf(RefitArgs) != 32) @compileError("RefitArgs ABI size mismatch");
    if (@sizeOf(GsearchMseArgs) != 32) @compileError("GsearchMseArgs ABI size mismatch");
}

/// Buffer handle plus byte offset (256-byte aligned for Metal compute dispatches).
pub const BufSlice = struct { buf: mtl.Buffer, off: usize = 0 };

/// Encodes fused GPU sgemm computing H @ W_hat and H @ W_orig at arbitrary buffer offsets (uses M5 NAX when available).
pub fn encodeSgemmPairAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    h_f32: BufSlice,
    w_hat: BufSlice,
    w_orig: BufSlice,
    hw_hat: BufSlice,
    hw: BufSlice,
    k_pad: usize,
    n_pad: usize,
) void {
    enc.setPipeline(pipes.sgemm_nn_pair_nax orelse pipes.sgemm_nn_pair_64x64);
    enc.setBuffer(h_f32.buf, h_f32.off, 0);
    enc.setBuffer(w_hat.buf, w_hat.off, 1);
    enc.setBuffer(w_orig.buf, w_orig.off, 2);
    enc.setBuffer(hw_hat.buf, hw_hat.off, 3);
    enc.setBuffer(hw.buf, hw.off, 4);
    enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = 0, .hat_row = 0 }, 5);
    enc.dispatchGroups(.{ .width = n_pad / 64, .height = k_pad / 64 }, .{ .width = 256 });
}

/// Encodes fused GPU sgemm computing H @ W_hat and H @ W_orig in one kernel dispatch.
pub fn encodeSgemmPair(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    h_f32_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    w_orig_buf: mtl.Buffer,
    hw_hat_buf: mtl.Buffer,
    hw_buf: mtl.Buffer,
    k_pad: usize,
    n_pad: usize,
) void {
    encodeSgemmPairAt(pipes, enc, .{ .buf = h_f32_buf }, .{ .buf = w_hat_buf }, .{ .buf = w_orig_buf }, .{ .buf = hw_hat_buf }, .{ .buf = hw_buf }, k_pad, n_pad);
}

/// Encodes symmetric [k_pad, k_pad] Gram matrix G = W_hat @ W_hat^T (uses M5 NAX when available).
pub fn encodeGramWwtAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    w_hat: BufSlice,
    gram: BufSlice,
    k_pad: usize,
    n_pad: usize,
) void {
    enc.setPipeline(pipes.gram_wwt_nax orelse pipes.gram_wwt);
    enc.setBuffer(w_hat.buf, w_hat.off, 0);
    enc.setBuffer(gram.buf, gram.off, 1);
    enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = 0, .hat_row = 0 }, 2);
    enc.dispatchGroups(.{ .width = k_pad / 64, .height = k_pad / 64 }, .{ .width = 256 });
}

/// Encodes single-pass GPU column refit & metrics stats reduction into out_stats[6 * n_pad].
pub fn encodeRefitColStatsAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    w_orig: BufSlice,
    w_hat: BufSlice,
    hw_hat: BufSlice,
    hw: BufSlice,
    out_stats: BufSlice,
    k_pad: usize,
    n_pad: usize,
    k_orig: usize,
    n_orig: usize,
    has_hessian: bool,
) void {
    enc.setPipeline(pipes.refit_col_stats);
    enc.setBuffer(w_orig.buf, w_orig.off, 0);
    enc.setBuffer(w_hat.buf, w_hat.off, 1);
    enc.setBuffer(hw_hat.buf, hw_hat.off, 2);
    enc.setBuffer(hw.buf, hw.off, 3);
    enc.setBuffer(out_stats.buf, out_stats.off, 4);
    enc.setValue(RefitArgs{
        .k = @intCast(k_pad),
        .n = @intCast(n_pad),
        .k_orig = @intCast(k_orig),
        .n_orig = @intCast(n_orig),
        .write_hat = @intFromBool(has_hessian),
    }, 5);
    enc.dispatchGroups(.{ .width = (n_pad + 31) / 32 }, .{ .width = 256 });
}

/// Encodes in-place column scaling: w_hat[:, c] *= ratios[c] (and optionally hw_hat[:, c] *= ratios[c]).
pub fn encodeScaleColsAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    w_hat: BufSlice,
    hw_hat: BufSlice,
    ratios: BufSlice,
    k_pad: usize,
    n_pad: usize,
    scale_hw_hat: bool,
) void {
    enc.setPipeline(pipes.scale_cols_inplace);
    enc.setBuffer(w_hat.buf, w_hat.off, 0);
    enc.setBuffer(hw_hat.buf, hw_hat.off, 1);
    enc.setBuffer(ratios.buf, ratios.off, 2);
    enc.setValue(RefitArgs{
        .k = @intCast(k_pad),
        .n = @intCast(n_pad),
        .write_hat = @intFromBool(scale_hw_hat),
    }, 3);
    enc.dispatchGroups(.{ .width = (n_pad + 255) / 256, .height = (k_pad + 3) / 4 }, .{ .width = 256 });
}

/// Encodes in-place row scaling: w_hat[r, :] *= row_ratios[r].
pub fn encodeScaleRowsAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    w_hat: BufSlice,
    row_ratios: BufSlice,
    k_pad: usize,
    n_pad: usize,
) void {
    enc.setPipeline(pipes.scale_rows_inplace);
    enc.setBuffer(w_hat.buf, w_hat.off, 0);
    enc.setBuffer(row_ratios.buf, row_ratios.off, 1);
    enc.setValue(RefitArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad) }, 2);
    enc.dispatchGroups(.{ .width = (n_pad + 1023) / 1024, .height = k_pad }, .{ .width = 256 });
}

/// Encodes row dot-products rhs[r] = sum_c hw[r, c] * w_hat[r, c] for closed-form suh refit.
pub fn encodeSuhRhsRowsAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    hw: BufSlice,
    w_hat: BufSlice,
    rhs: BufSlice,
    k_pad: usize,
    n_pad: usize,
) void {
    enc.setPipeline(pipes.suh_rhs_rows);
    enc.setBuffer(hw.buf, hw.off, 0);
    enc.setBuffer(w_hat.buf, w_hat.off, 1);
    enc.setBuffer(rhs.buf, rhs.off, 2);
    enc.setValue(RefitArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad) }, 3);
    enc.dispatchGroups(.{ .width = k_pad }, .{ .width = 256 });
}

/// Encodes 16-row strip gather (invert=false: dst[s]=src[perm[s]]) or scatter (invert=true: dst[perm[s]]=src[s]).
pub fn encodePermRowsAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    src: BufSlice,
    dst: BufSlice,
    strip_perm: BufSlice,
    k_pad: usize,
    n_pad: usize,
    invert: bool,
) void {
    enc.setPipeline(pipes.perm_rows);
    enc.setBuffer(src.buf, src.off, 0);
    enc.setBuffer(dst.buf, dst.off, 1);
    enc.setBuffer(strip_perm.buf, strip_perm.off, 2);
    enc.setValue(RefitArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .write_hat = @intFromBool(invert) }, 3);
    enc.dispatchGroups(.{ .width = (n_pad + 31) / 32, .height = k_pad / params.tile_dim }, .{ .width = 256 });
}

/// Encodes per-128-col group scaling of w_rot in-place with optional simultaneous copy into t_buf.
pub fn encodeScaleGroupsCopyAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    w_rot: BufSlice,
    t_buf: BufSlice,
    g_scales: BufSlice,
    k_pad: usize,
    n_pad: usize,
    copy_to_t: bool,
) void {
    enc.setPipeline(pipes.scale_groups_copy);
    enc.setBuffer(w_rot.buf, w_rot.off, 0);
    enc.setBuffer(t_buf.buf, t_buf.off, 1);
    enc.setBuffer(g_scales.buf, g_scales.off, 2);
    enc.setValue(RefitArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .write_hat = @intFromBool(copy_to_t) }, 3);
    enc.dispatchGroups(.{ .width = (n_pad + 255) / 256, .height = (k_pad + 3) / 4 }, .{ .width = 256 });
}

/// Encodes GPU weighted per-(candidate, group) MSE reduction for g-scale search.
pub fn encodeGsearchMseAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    orig: BufSlice,
    q_out: BufSlice,
    tile_w: BufSlice,
    inv_g: BufSlice,
    out_mse: BufSlice,
    n_cands: usize,
    n_groups: usize,
    m_per_g: usize,
    n_samp: usize,
) void {
    enc.setPipeline(pipes.gsearch_mse);
    enc.setBuffer(orig.buf, orig.off, 0);
    enc.setBuffer(q_out.buf, q_out.off, 1);
    enc.setBuffer(tile_w.buf, tile_w.off, 2);
    enc.setBuffer(inv_g.buf, inv_g.off, 3);
    enc.setBuffer(out_mse.buf, out_mse.off, 4);
    enc.setValue(GsearchMseArgs{
        .n_cands = @intCast(n_cands),
        .n_groups = @intCast(n_groups),
        .m_per_g = @intCast(m_per_g),
        .n_samp = @intCast(n_samp),
    }, 5);
    enc.dispatchGroups(.{ .width = n_cands * n_groups }, .{ .width = 256 });
}
