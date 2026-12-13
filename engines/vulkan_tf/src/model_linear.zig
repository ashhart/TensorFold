//! Linear projections: one weight's dispatch by format and row regime, and fused groups.
const std = @import("std");
const model = @import("model.zig");
const gpu = @import("gpu.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const BufferRef = model.BufferRef;
const LinearWeight = model.LinearWeight;
const Model = model.Model;
const PendingSplitK = Model.PendingSplitK;
const LinearProj = Model.LinearProj;
const align256 = model.align256;
const ceilDiv = model.ceilDiv;
const gsIndex = model.gsIndex;
const tfq3BitIndex = model.tfq3BitIndex;

pub fn dispatchLinearGroup(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, projs: []const LinearProj, rows: u32) void {
    if (projs.len == 0) return;
    const m16_pipe = self.selectQk4M16Pipe();
    if (rows >= 2 and rows < 48 and m16_pipe != null and self.p.splitk_reduce != null and self.splitk_buf != null and self.x_f16_buf != null) {
        var all_qk4 = true;
        const k0 = projs[0].lw.k;
        for (projs) |pr| {
            if (pr.lw.kind != .qk4 or pr.lw.k != k0) {
                all_qk4 = false;
                break;
            }
        }
        if (all_qk4) {
            const xf16 = self.x_f16_buf.?;
            const sk_buf = self.splitk_buf.?;
            const x_elems = rows * k0;
            enc.setPipeline(self.p.f32_to_f16.?);
            enc.setRef(x_ref, 0);
            enc.setBuffer(xf16, 0, 1);
            enc.setU32Pair(x_elems, 0, 2);
            enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
            enc.barrier();

            var pending: [4]PendingSplitK = undefined;
            var n_pend: usize = 0;
            var sk_off: usize = 0;
            for (projs) |pr| {
                const sk = self.pickSplitK(pr.lw, rows);
                if (sk > 1) {
                    const need = align256(@as(usize, rows) * @as(usize, pr.lw.n) * @as(usize, sk) * 4);
                    if (n_pend > 0 and (n_pend == pending.len or sk_off + need > sk_buf.len)) {
                        enc.barrier();
                        for (pending[0..n_pend]) |pd| {
                            enc.setPipeline(self.p.splitk_reduce.?);
                            enc.setBuffer(sk_buf, pd.sk_off, 0);
                            enc.setRef(pd.y_ref, 1);
                            enc.setU32Pair(pd.total_elems, pd.split_k, 2);
                            enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                        }
                        enc.barrier();
                        n_pend = 0;
                        sk_off = 0;
                    }
                    enc.setPipeline(m16_pipe.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(pr.lw.w, 1);
                    enc.setBuffer(sk_buf, sk_off, 2);
                    enc.setU32Pair(rows, pr.lw.n, 3);
                    enc.setU32Pair(pr.lw.k, sk, 4);
                    enc.dispatchGroups(ceilDiv(pr.lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), sk);
                    pending[n_pend] = .{
                        .sk_off = sk_off,
                        .y_ref = pr.y_ref,
                        .total_elems = rows * pr.lw.n,
                        .split_k = sk,
                    };
                    n_pend += 1;
                    sk_off += need;
                } else {
                    enc.setPipeline(m16_pipe.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(pr.lw.w, 1);
                    enc.setRef(pr.y_ref, 2);
                    enc.setU32Pair(rows, pr.lw.n, 3);
                    enc.setU32Pair(pr.lw.k, 1, 4);
                    enc.dispatchGroups(ceilDiv(pr.lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
                }
            }
            if (n_pend > 0) {
                enc.barrier();
                for (pending[0..n_pend]) |pd| {
                    enc.setPipeline(self.p.splitk_reduce.?);
                    enc.setBuffer(sk_buf, pd.sk_off, 0);
                    enc.setRef(pd.y_ref, 1);
                    enc.setU32Pair(pd.total_elems, pd.split_k, 2);
                    enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                }
            }
            return;
        }
    }
    const XBufFmt = enum { none, f16, bf16 };
    var x_fmt: XBufFmt = .none;
    for (projs) |pr| {
        const want_bf16 = (pr.lw.kind == .bf16 and self.p.gemm_wmma_bf16_native);
        const ready = if (want_bf16) (x_fmt == .bf16) else (x_fmt == .f16);
        if (x_fmt != .none and !ready) enc.barrier();
        const used = self.dispatchLinear(enc, x_ref, pr.lw, pr.y_ref, rows, ready);
        if (used) x_fmt = if (want_bf16) .bf16 else .f16;
    }
}

pub fn dispatchLinear(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_is_f16_ready: bool) bool {
    if (rows == 1) {
        switch (lw.kind) {
            .f16 => {
                enc.setPipeline(self.p.gemv_f16.?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            },
            .bf16 => {
                enc.setPipeline(self.p.gemv_bf16.?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            },
            .qk4 => {
                enc.setPipeline(self.p.gemv_qk4.?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), 1, 1);
            },
            .tfq3 => {
                var in_ref = x_ref;
                if (lw.fwht_rotated) {
                    const xrot = self.tfq3_xrot_buf.?;
                    const n_blks = lw.k / kmath.FWHT_BLOCK_SIZE;
                    enc.setPipeline(self.p.fwht128.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(xrot, 0, 1);
                    enc.setU32Pair(n_blks, 0, 2);
                    enc.dispatchGroups(n_blks, 1, 1);
                    enc.barrier();
                    in_ref = xrot.view(0);
                }
                enc.setPipeline(self.p.gemv_tfq3[tfq3BitIndex(lw.bits).?].?);
                enc.setRef(in_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            },
            .tfq5 => {
                self.dispatchTfq5Gemv(enc, x_ref, lw, y_ref, 1);
            },
            .q4 => {
                const gi = gsIndex(lw.group_size).?;
                const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                enc.setPipeline(self.p.gemv_q4[gi][bi].?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            },
            .q8 => {
                const gi = gsIndex(lw.group_size).?;
                const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                enc.setPipeline(self.p.gemv_q8[gi][bi].?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            },
        }
        return false;
    }

    // Batched M > 1 prefill path using fused WMMA kernels (zero temp weight buffer).
    switch (lw.kind) {
        .qk4 => {
            const tier = self.selectQk4Tier(rows);
            switch (tier) {
                .wmma_128x64_v4 => {
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p.gemm_wmma_128x64_qk4_256_k64_v4.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
                    return true;
                },
                .wmma_m16_v4, .wmma_m16 => {
                    const m16_pipe = if (tier == .wmma_m16_v4) self.p.gemm_wmma_qk4_m16_v4.? else self.p.gemm_wmma_qk4_m16.?;
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    const split_k = self.pickSplitK(lw, rows);
                    if (split_k > 1) {
                        const sk_buf = self.splitk_buf.?;
                        enc.setPipeline(m16_pipe);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(lw.w, 1);
                        enc.setBuffer(sk_buf, 0, 2);
                        enc.setU32Pair(rows, lw.n, 3);
                        enc.setU32Pair(lw.k, split_k, 4);
                        enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), split_k);
                        enc.barrier();
                        const total_elems = rows * lw.n;
                        enc.setPipeline(self.p.splitk_reduce.?);
                        enc.setBuffer(sk_buf, 0, 0);
                        enc.setRef(y_ref, 1);
                        enc.setU32Pair(total_elems, split_k, 2);
                        enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                        enc.barrier();
                    } else {
                        enc.setPipeline(m16_pipe);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(lw.w, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(rows, lw.n, 3);
                        enc.setU32Pair(lw.k, 1, 4);
                        enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
                    }
                    return true;
                },
                .wmma_m64 => {
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p.gemm_wmma_qk4.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                    return true;
                },
                .gemm_m8 => {
                    enc.setPipeline(self.p.gemm_qk4_m8.?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.setU32Pair(rows, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                    return false;
                },
                .gemv, .gemv_loop => {
                    enc.setPipeline(self.p.gemv_qk4.?);
                    const x_stride: usize = @as(usize, lw.k) * 4;
                    const y_stride: usize = @as(usize, lw.n) * 4;
                    const gx = ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG);
                    for (0..rows) |r| {
                        enc.setRef(x_ref.at(r * x_stride), 0);
                        enc.setRef(lw.w, 1);
                        enc.setRef(y_ref.at(r * y_stride), 2);
                        enc.setU32Pair(lw.k, lw.n, 3);
                        enc.dispatchGroups(gx, 1, 1);
                    }
                    return false;
                },
            }
        },
        .tfq3 => {
            var in_ref = x_ref;
            if (lw.fwht_rotated) {
                const xrot = self.tfq3_xrot_buf.?;
                const n_blks = rows * (lw.k / kmath.FWHT_BLOCK_SIZE);
                enc.setPipeline(self.p.fwht128.?);
                enc.setRef(x_ref, 0);
                enc.setBuffer(xrot, 0, 1);
                enc.setU32Pair(n_blks, 0, 2);
                enc.dispatchGroups(n_blks, 1, 1);
                enc.barrier();
                in_ref = xrot.view(0);
            }
            enc.setPipeline(self.p.gemv_tfq3[tfq3BitIndex(lw.bits).?].?);
            const x_stride: usize = @as(usize, lw.k) * 4;
            const y_stride: usize = @as(usize, lw.n) * 4;
            const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
            for (0..rows) |r| {
                enc.setRef(in_ref.at(r * x_stride), 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref.at(r * y_stride), 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.dispatchGroups(gx, 1, 1);
            }
            return false;
        },
        .tfq5 => {
            self.dispatchTfq5Gemv(enc, x_ref, lw, y_ref, rows);
            return false;
        },
        .q4 => {
            const gi = gsIndex(lw.group_size).?;
            const bi: usize = if (lw.scale_is_bf16) 1 else 0;
            if (rows >= 4 and self.p.gemm_wmma_q4[gi][bi] != null and self.x_f16_buf != null and (lw.k % 8) == 0) {
                const xf16 = self.x_f16_buf.?;
                if (!x_is_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(self.p.f32_to_f16.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(xf16, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p.gemm_wmma_q4[gi][bi].?);
                enc.setBuffer(xf16, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(rows, lw.n, 5);
                enc.setU32Pair(lw.k, 0, 6);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return true;
            }
            enc.setPipeline(self.p.gemm_q4[gi][bi].?);
            enc.setRef(x_ref, 0);
            enc.setRef(lw.w, 1);
            enc.setRef(lw.scales, 2);
            enc.setRef(lw.biases, 3);
            enc.setRef(y_ref, 4);
            enc.setU32Pair(lw.k, lw.n, 5);
            enc.setU32Pair(rows, 0, 6);
            enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
            return false;
        },
        .f16 => {
            const xf16 = self.x_f16_buf.?;
            if (!x_is_f16_ready) {
                const x_elems = rows * lw.k;
                enc.setPipeline(self.p.f32_to_f16.?);
                enc.setRef(x_ref, 0);
                enc.setBuffer(xf16, 0, 1);
                enc.setU32Pair(x_elems, 0, 2);
                enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                enc.barrier();
            }
            if (rows >= 4 and self.p.gemm_wmma_f16_nt != null) {
                enc.setPipeline(self.p.gemm_wmma_f16_nt.?);
                enc.setBuffer(xf16, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, lw.n, 3);
                enc.setU32Pair(lw.k, 0, 4);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            } else {
                enc.setPipeline(self.p.gemm_simd_f16.?);
                enc.setBuffer(xf16, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, lw.n, 3);
                enc.setU32Pair(lw.k, 1, 4);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            }
            return true;
        },
        .bf16 => {
            const cast_pipe = if (self.p.gemm_wmma_bf16_native) self.p.f32_to_bf16 else self.p.f32_to_f16;
            if (rows >= 4 and self.p.gemm_wmma_bf16 != null and self.x_f16_buf != null and cast_pipe != null) {
                const x16 = self.x_f16_buf.?;
                if (!x_is_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(cast_pipe.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(x16, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p.gemm_wmma_bf16.?);
                enc.setBuffer(x16, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, lw.n, 3);
                enc.setU32Pair(lw.k, 0, 4);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return true;
            }
            enc.setPipeline(self.p.gemv_bf16.?);
            const x_stride: usize = @as(usize, lw.k) * 4;
            const y_stride: usize = @as(usize, lw.n) * 4;
            const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
            for (0..rows) |r| {
                enc.setRef(x_ref.at(r * x_stride), 0);
                enc.setRef(lw.w, 1);
                enc.setRef(y_ref.at(r * y_stride), 2);
                enc.setU32Pair(lw.k, lw.n, 3);
                enc.dispatchGroups(gx, 1, 1);
            }
            return false;
        },
        .q8 => {
            const gi = gsIndex(lw.group_size).?;
            const bi: usize = if (lw.scale_is_bf16) 1 else 0;
            if (rows >= 4 and self.p.gemm_wmma_q8[gi][bi] != null and self.x_f16_buf != null and (lw.k % 8) == 0) {
                const xf16 = self.x_f16_buf.?;
                if (!x_is_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(self.p.f32_to_f16.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(xf16, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                enc.setPipeline(self.p.gemm_wmma_q8[gi][bi].?);
                enc.setBuffer(xf16, 0, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(rows, lw.n, 5);
                enc.setU32Pair(lw.k, 0, 6);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                return true;
            }
            enc.setPipeline(self.p.gemv_q8[gi][bi].?);
            const x_stride: usize = @as(usize, lw.k) * 4;
            const y_stride: usize = @as(usize, lw.n) * 4;
            const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
            for (0..rows) |r| {
                enc.setRef(x_ref.at(r * x_stride), 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref.at(r * y_stride), 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.dispatchGroups(gx, 1, 1);
            }
            return false;
        },
    }
}
