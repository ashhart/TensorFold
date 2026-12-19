//! The drafter's dispatches: Q4 projections, the target head's vocab slices and the context projection.
const std = @import("std");
const drafter = @import("drafter.zig");
const gpu = @import("gpu.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const BufferRef = drafter.BufferRef;
const DFlashDrafter = drafter.DFlashDrafter;
const DflashPrepParams = drafter.DflashPrepParams;
const DispatchResult = drafter.DispatchResult;
const LinearWeight = drafter.LinearWeight;
const Pipeline = drafter.Pipeline;
const ceilDiv = drafter.ceilDiv;

pub fn dispatchQ4(self: *const DFlashDrafter, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_f16_ready: bool) DispatchResult {
    if (rows == 0) return .{};
    if (lw.kind == .qk4) {
        const tier = self.selectQk4Tier(rows);
        switch (tier) {
            .gemv => {
                enc.setPipeline(self.p_gemv_qk4);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), 1, 1);
                return .{};
            },
            .wmma_m16_v4, .wmma_m16 => {
                if (!x_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(self.p_f32_to_f16);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                const used_sk = self.dispatchWmmaQk4M16(enc, lw.w, y_ref, rows, lw.n, lw.k);
                return .{ .f16_ready = true, .used_splitk = used_sk };
            },
            .wmma_m64 => {
                if (!x_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(self.p_f32_to_f16);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p_gemm_wmma_qk4.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, lw.n, 3);
                enc.setU32Pair(lw.k, 0, 4);
                enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                return .{ .f16_ready = true };
            },
            .gemm_m8 => {
                enc.setPipeline(self.p_gemm_qk4_m8);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.setU32Pair(rows, 0, 4);
                enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                return .{};
            },
        }
    }
    if (rows == 1) {
        enc.setPipeline(self.p_gemv_q4);
        enc.setRef(x_ref, 0);
        enc.setRef(lw.w, 1);
        enc.setRef(lw.scales, 2);
        enc.setRef(lw.biases, 3);
        enc.setRef(y_ref, 4);
        enc.setU32Pair(lw.k, lw.n, 5);
        enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
        return .{};
    }
    if (rows >= 4 and self.p_gemm_wmma_q4 != null and (lw.k % 8) == 0) {
        if (!x_f16_ready) {
            const x_elems = rows * lw.k;
            enc.setPipeline(self.p_f32_to_f16);
            enc.setRef(x_ref, 0);
            enc.setBuffer(self.x_f16_buf, 0, 1);
            enc.setU32Pair(x_elems, 0, 2);
            enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
            enc.barrier();
        }
        enc.setPipeline(self.p_gemm_wmma_q4.?);
        enc.setBuffer(self.x_f16_buf, 0, 0);
        enc.setRef(lw.w, 1);
        enc.setRef(lw.scales, 2);
        enc.setRef(lw.biases, 3);
        enc.setRef(y_ref, 4);
        enc.setU32Pair(rows, lw.n, 5);
        enc.setU32Pair(lw.k, 0, 6);
        enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
        return .{ .f16_ready = true };
    }
    enc.setPipeline(self.p_gemm_q4);
    enc.setRef(x_ref, 0);
    enc.setRef(lw.w, 1);
    enc.setRef(lw.scales, 2);
    enc.setRef(lw.biases, 3);
    enc.setRef(y_ref, 4);
    enc.setU32Pair(lw.k, lw.n, 5);
    enc.setU32Pair(rows, 0, 6);
    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
    return .{};
}

pub fn dispatchTargetHeadSlice(
    self: *const DFlashDrafter,
    enc: *gpu.Encoder,
    x_ref: BufferRef,
    y_ref: BufferRef,
    rows: u32,
    row_start: u32,
    row_count: u32,
    x_f16_ready: bool,
) DispatchResult {
    if (rows == 0 or row_count == 0) return .{};
    const lm = self.target.w.lm_head;
    const k: usize = lm.k;
    const rs: usize = row_start;
    switch (lm.kind) {
        .q4 => {
            const w_row_bytes = (k / 8) * 4;
            const s_row_bytes = (k / lm.group_size) * 2;
            const w_ref = lm.w.at(rs * w_row_bytes);
            const s_ref = lm.scales.at(rs * s_row_bytes);
            const b_ref = lm.biases.at(rs * s_row_bytes);
            const wmma_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemm_wmma_q4 else self.p_head_wmma_q4;
            if (rows >= 4 and wmma_p != null and (lm.k % 8) == 0) {
                if (!x_f16_ready) {
                    const elems = rows * lm.k;
                    enc.setPipeline(self.p_f32_to_f16);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(wmma_p.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(s_ref, 2);
                enc.setRef(b_ref, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(rows, row_count, 5);
                enc.setU32Pair(lm.k, 0, 6);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return .{ .f16_ready = true };
            }
            const gemm_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemm_q4 else self.p_head_gemm_q4.?;
            const gemv_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemv_q4 else self.p_head_gemv_q4.?;
            if (rows == 1) {
                enc.setPipeline(gemv_p);
                enc.setRef(x_ref, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(s_ref, 2);
                enc.setRef(b_ref, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lm.k, row_count, 5);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG), 1, 1);
                return .{};
            }
            enc.setPipeline(gemm_p);
            enc.setRef(x_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(s_ref, 2);
            enc.setRef(b_ref, 3);
            enc.setRef(y_ref, 4);
            enc.setU32Pair(lm.k, row_count, 5);
            enc.setU32Pair(rows, 0, 6);
            enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
            return .{};
        },
        .bf16 => {
            const w_ref = lm.w.at(rs * k * 2);
            if (rows >= 4 and self.p_gemm_wmma_bf16 != null) {
                const cast_p = if (self.p_gemm_wmma_bf16_native) self.p_f32_to_bf16.? else self.p_f32_to_f16;
                if (!x_f16_ready or self.p_gemm_wmma_bf16_native) {
                    const elems = rows * lm.k;
                    enc.setPipeline(cast_p);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p_gemm_wmma_bf16.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, row_count, 3);
                enc.setU32Pair(lm.k, 0, 4);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return .{ .f16_ready = !self.p_gemm_wmma_bf16_native };
            }
            enc.setPipeline(self.p_gemv_bf16.?);
            const gx = ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG);
            for (0..rows) |r| {
                enc.setRef(x_ref.at(r * k * 4), 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref.at(r * @as(usize, row_count) * 4), 2);
                enc.setU32Pair(lm.k, row_count, 3);
                enc.dispatchGroups(gx, 1, 1);
            }
            return .{};
        },
        .f16 => {
            const w_ref = lm.w.at(rs * k * 2);
            if (!x_f16_ready) {
                const elems = rows * lm.k;
                enc.setPipeline(self.p_f32_to_f16);
                enc.setRef(x_ref, 0);
                enc.setBuffer(self.x_f16_buf, 0, 1);
                enc.setU32Pair(elems, 0, 2);
                enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                enc.barrier();
            }
            if (rows >= 4 and self.p_gemm_wmma_f16_nt != null) {
                enc.setPipeline(self.p_gemm_wmma_f16_nt.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, row_count, 3);
                enc.setU32Pair(lm.k, 0, 4);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            } else {
                enc.setPipeline(self.p_gemm_simd_f16.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, row_count, 3);
                enc.setU32Pair(lm.k, 1, 4);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            }
            return .{ .f16_ready = true };
        },
        .q8 => {
            const w_row_bytes = (k / 4) * 4;
            const s_row_bytes = (k / lm.group_size) * 2;
            const w_ref = lm.w.at(rs * w_row_bytes);
            const s_ref = lm.scales.at(rs * s_row_bytes);
            const b_ref = lm.biases.at(rs * s_row_bytes);
            if (rows >= 4 and self.p_gemm_wmma_q8 != null and (lm.k % 8) == 0) {
                if (!x_f16_ready) {
                    const elems = rows * lm.k;
                    enc.setPipeline(self.p_f32_to_f16);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p_gemm_wmma_q8.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(s_ref, 2);
                enc.setRef(b_ref, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(rows, row_count, 5);
                enc.setU32Pair(lm.k, 0, 6);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return .{ .f16_ready = true };
            }
            enc.setPipeline(self.p_gemv_q8.?);
            const gx = ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG);
            for (0..rows) |r| {
                enc.setRef(x_ref.at(r * k * 4), 0);
                enc.setRef(w_ref, 1);
                enc.setRef(s_ref, 2);
                enc.setRef(b_ref, 3);
                enc.setRef(y_ref.at(r * @as(usize, row_count) * 4), 4);
                enc.setU32Pair(lm.k, row_count, 5);
                enc.dispatchGroups(gx, 1, 1);
            }
            return .{};
        },
        .qk4 => {
            const w_row_bytes = (k / kpack.QK4_TILE_ELEMS) * kpack.QK4_TILE_BYTES;
            const w_ref = lm.w.at(rs * w_row_bytes);
            const tier = self.selectQk4Tier(rows);
            switch (tier) {
                .gemv => {
                    enc.setPipeline(self.p_gemv_qk4);
                    enc.setRef(x_ref, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lm.k, row_count, 3);
                    enc.dispatchGroups(ceilDiv(row_count, kpack.QK4_ROWS_PER_WG), 1, 1);
                    return .{};
                },
                .wmma_m16_v4, .wmma_m16 => {
                    if (!x_f16_ready) {
                        const elems = rows * lm.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    const used_sk = self.dispatchWmmaQk4M16(enc, w_ref, y_ref, rows, row_count, lm.k);
                    return .{ .f16_ready = true, .used_splitk = used_sk };
                },
                .wmma_m64 => {
                    if (!x_f16_ready) {
                        const elems = rows * lm.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p_gemm_wmma_qk4.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, row_count, 3);
                    enc.setU32Pair(lm.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(row_count, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                    return .{ .f16_ready = true };
                },
                .gemm_m8 => {
                    enc.setPipeline(self.p_gemm_qk4_m8);
                    enc.setRef(x_ref, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lm.k, row_count, 3);
                    enc.setU32Pair(rows, 0, 4);
                    enc.dispatchGroups(ceilDiv(row_count, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                    return .{};
                },
            }
        },
        .tfq3 => {
            const g = k / 32;
            const w_row_bytes = g * @as(usize, lm.bits) * 4;
            const s_row_bytes = g * 2;
            const sub = LinearWeight{
                .kind = .tfq3,
                .w = lm.w.at(rs * w_row_bytes),
                .scales = lm.scales.at(rs * s_row_bytes),
                .biases = lm.biases.at(rs * s_row_bytes),
                .n = row_count,
                .k = lm.k,
                .bits = lm.bits,
                .group_size = 32,
                .scale_is_bf16 = lm.scale_is_bf16,
                .fwht_rotated = lm.fwht_rotated,
            };
            return .{ .f16_ready = self.target.dispatchLinear(enc, x_ref, sub, y_ref, rows, false) };
        },
        .tfq5 => {
            var sub = lm;
            if (sub.tfq5_mat) |*mat| {
                if (rs > 0 or row_count != lm.n) {
                    const rb0 = rs / 128;
                    const nbc = @as(usize, mat.C) / 128;
                    const sub_r: u32 = ((row_count + 127) / 128) * 128;
                    if (!mat.isPerRowblkRate()) {
                        const w_off_words: usize = rb0 * nbc * 256 * @as(usize, mat.rate_x2);
                        mat.w_u32 = mat.w_u32.at(w_off_words * 4);
                    } else {
                        mat.rowblk_rates_u8 = mat.rowblk_rates_u8.at(rb0);
                        mat.rowblk_word_offs_u64 = mat.rowblk_word_offs_u64.at(rb0 * 8);
                    }
                    mat.scales_f16 = mat.scales_f16.at(rb0 * nbc * 2);
                    if (mat.hasSv()) mat.sv_f16 = mat.sv_f16.at(rs * 2);
                    mat.R = sub_r;
                    mat.orig_R = row_count;
                }
                sub.n = row_count;
            }
            return .{ .f16_ready = self.target.dispatchLinear(enc, x_ref, sub, y_ref, rows, false) };
        },
    }
}

pub fn encodeContextProject(self: *DFlashDrafter, enc: *gpu.Encoder, ring_slot: u32, first_pos: u32, rows: u32) void {
    const c = self.c;
    const tw = c.tapWidth();
    const tap_bf16 = self.ring_buf.view(@as(usize, ring_slot) * @as(usize, tw) * 2);

    const fc_wmma_qk4: ?Pipeline = if (self.fc.kind == .qk4 and rows >= 2)
        (if (rows <= 16) self.selectQk4M16Pipe() else self.p_gemm_wmma_qk4)
    else
        null;
    const use_fc_wmma_q4 = (self.fc.kind == .q4 and rows >= 4 and self.p_gemm_wmma_q4 != null and (tw % 8) == 0);
    if (fc_wmma_qk4 != null or use_fc_wmma_q4) {
        enc.setPipeline(self.p_bf16_to_f16_safe);
        enc.setRef(tap_bf16, 0);
        enc.setBuffer(self.x_f16_buf, 0, 1);
        enc.setU32Pair(rows, tw, 2);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        if (fc_wmma_qk4) |wp| {
            if (rows <= 16) {
                _ = self.dispatchWmmaQk4M16(enc, self.fc.w, self.ctx_h_buf.view(0), rows, self.fc.n, self.fc.k);
            } else {
                enc.setPipeline(wp);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(self.fc.w, 1);
                enc.setBuffer(self.ctx_h_buf, 0, 2);
                enc.setU32Pair(rows, self.fc.n, 3);
                enc.setU32Pair(self.fc.k, 0, 4);
                enc.dispatchGroups(ceilDiv(self.fc.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
            }
        } else {
            enc.setPipeline(self.p_gemm_wmma_q4.?);
            enc.setBuffer(self.x_f16_buf, 0, 0);
            enc.setRef(self.fc.w, 1);
            enc.setRef(self.fc.scales, 2);
            enc.setRef(self.fc.biases, 3);
            enc.setBuffer(self.ctx_h_buf, 0, 4);
            enc.setU32Pair(rows, self.fc.n, 5);
            enc.setU32Pair(self.fc.k, 0, 6);
            enc.dispatchGroups(ceilDiv(self.fc.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
        }
        enc.barrier();
    } else {
        const elems = rows * tw;
        enc.setPipeline(self.p_bf16_to_f32);
        enc.setRef(tap_bf16, 0);
        enc.setBuffer(self.ctx_tap_f32_buf, 0, 1);
        enc.setU32Pair(elems, 0, 2);
        enc.dispatchGroups(ceilDiv(elems, 256), 1, 1);
        enc.barrier();
        _ = self.dispatchQ4(enc, self.ctx_tap_f32_buf.view(0), self.fc, self.ctx_h_buf.view(0), rows, false);
        enc.barrier();
    }

    enc.setPipeline(self.p_rms_norm);
    enc.setBuffer(self.ctx_h_buf, 0, 0);
    enc.setRef(self.hidden_norm, 1);
    enc.setBuffer(self.ctx_normed_buf, 0, 2);
    enc.setU32Pair(c.hidden_size, rows, 3);
    enc.setF32U32(c.rms_eps, 0, 4);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();

    var ctx_f16_ready = false;
    for (self.layers) |l| {
        const kr = self.dispatchQ4(enc, self.ctx_normed_buf.view(0), l.k_proj, self.ctx_k_buf.view(0), rows, ctx_f16_ready);
        ctx_f16_ready = ctx_f16_ready or kr.f16_ready;
        if (kr.used_splitk) enc.barrier();
        const vr = self.dispatchQ4(enc, self.ctx_normed_buf.view(0), l.v_proj, self.ctx_v_buf.view(0), rows, ctx_f16_ready);
        ctx_f16_ready = ctx_f16_ready or vr.f16_ready;
        enc.barrier();

        enc.setPipeline(self.p_qk_rope_store);
        enc.setBuffer(self.ctx_k_buf, 0, 0);
        enc.setBuffer(self.ctx_k_buf, 0, 1);
        enc.setBuffer(self.ctx_v_buf, 0, 2);
        enc.setAddr(if (l.q_norm) |qn| qn.gpu_addr else 0, 3);
        enc.setAddr(if (l.k_norm) |kn| kn.gpu_addr else 0, 4);
        enc.setBuffer(self.inv_freq_buf, 0, 5);
        enc.setBuffer(self.q_block_buf, 0, 6);
        enc.setBuffer(l.k_ctx, 0, 7);
        enc.setBuffer(l.v_ctx, 0, 8);
        enc.setValue(DflashPrepParams{
            .rows = rows,
            .num_heads = c.num_heads,
            .num_kv_heads = c.num_kv_heads,
            .head_dim = c.head_dim,
            .is_ctx = 1,
            .base_pos = first_pos,
            .window = c.window_size,
            .has_q_norm = if (l.q_norm != null) 1 else 0,
            .has_k_norm = if (l.k_norm != null) 1 else 0,
            .eps = c.rms_eps,
        }, 9);
        enc.dispatchGroups(c.num_kv_heads, rows, 1);
        enc.barrier();
    }
}

pub fn dispatchWmmaQk4M16(self: *const DFlashDrafter, enc: *gpu.Encoder, w_ref: BufferRef, y_ref: BufferRef, rows: u32, n: u32, k: u32) bool {
    const split_k = self.chooseSplitK(rows, n, k);
    enc.setPipeline(self.selectQk4M16Pipe().?);
    enc.setBuffer(self.x_f16_buf, 0, 0);
    enc.setRef(w_ref, 1);
    if (split_k > 1) {
        enc.setBuffer(self.splitk_buf, 0, 2);
    } else {
        enc.setRef(y_ref, 2);
    }
    enc.setU32Pair(rows, n, 3);
    enc.setU32Pair(k, split_k, 4);
    enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), split_k);
    if (split_k > 1) {
        enc.barrier();
        const total_elems = rows * n;
        enc.setPipeline(self.p_splitk_reduce.?);
        enc.setBuffer(self.splitk_buf, 0, 0);
        enc.setRef(y_ref, 1);
        enc.setU32Pair(total_elems, split_k, 2);
        enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
        return true;
    }
    return false;
}
