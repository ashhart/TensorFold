//! Inkling2Model's functions, part 5 of 8: dispatchDenseSingleF16 to dispatchDenseSingle.
const gpu = @import("gpu.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kink2.ceilDiv;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const chooseSplitK = @import("inkling2.zig").chooseSplitK;
const dispatchF32ToF16 = Inkling2Model.dispatchF32ToF16;
const selectDense128K64Pipe = Inkling2Model.selectDense128K64Pipe;
const selectM16Pipe = Inkling2Model.selectM16Pipe;

pub fn dispatchDenseSingleF16(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_ref: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
    if (rows >= 256 and n >= 256 and self.cur_cfg.use_dense_128x128) {
        if (self.p.gemm_wmma_128x128_qk4_256_k32_v4) |pipe| {
            enc.setPipeline(pipe);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 0, 4);
            enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N128), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
            return;
        }
    }
    if (rows >= 128) {
        const pipe_opt: ?Pipeline = self.selectDense128K64Pipe() orelse self.p.gemm_wmma_128x64_qk4_256;
        if (pipe_opt) |pipe| {
            enc.setPipeline(pipe);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 0, 4);
            enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
            return;
        }
    }

    if (rows >= 48 and (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)) {
        const pipe = self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4.?;
        enc.setPipeline(pipe);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, 0, 4);
        enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
        return;
    }

    const m16_pipe = self.selectM16Pipe().?;
    const sk = if (self.p.splitk_reduce != null) @min(chooseSplitK(k, n, rows, self.splitk_buf.len), 2) else 1;
    if (sk > 1) {
        enc.setPipeline(m16_pipe);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_ref, 1);
        enc.setBuffer(self.splitk_buf, 0, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, sk, 4);
        enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), sk);
        enc.barrier();
        const total_elems = rows * n;
        enc.setPipeline(self.p.splitk_reduce.?);
        enc.setBuffer(self.splitk_buf, 0, 0);
        enc.setRef(y_ref, 1);
        enc.setU32Pair(total_elems, sk, 2);
        enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
    } else {
        enc.setPipeline(m16_pipe);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, 1, 4);
        enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
    }
}

pub fn dispatchDenseSingle(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
    if (self.use_tfq3) {
        if (rows == 1) {
            enc.setPipeline(self.p.gemv_qk3.?);
            enc.setRef(x_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(k, n, 3);
            enc.dispatchGroups(ceilDiv(n, 4), 1, 1);
            return;
        }

        if (self.use_wmma and self.p.gemm_wmma_qk3 != null) {
            self.dispatchF32ToF16(enc, x_ref, 0, rows * k);
            enc.barrier();
            const sk = if (rows <= 16 and self.p.splitk_reduce != null) chooseSplitK(k, n, rows, self.splitk_buf.len) else 1;
            if (sk > 1) {
                enc.setPipeline(self.p.gemm_wmma_qk3.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setBuffer(self.splitk_buf, 0, 2);
                enc.setU32Pair(rows, n, 3);
                enc.setU32Pair(k, sk, 4);
                enc.dispatchGroups(ceilDiv(n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), sk);
                enc.barrier();
                const total_elems = rows * n;
                enc.setPipeline(self.p.splitk_reduce.?);
                enc.setBuffer(self.splitk_buf, 0, 0);
                enc.setRef(y_ref, 1);
                enc.setU32Pair(total_elems, sk, 2);
                enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
            } else {
                enc.setPipeline(self.p.gemm_wmma_qk3.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, n, 3);
                enc.setU32Pair(k, 1, 4);
                enc.dispatchGroups(ceilDiv(n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), 1);
            }
            return;
        }

        enc.setPipeline(self.p.gemv_qk3.?);
        for (0..rows) |r| {
            enc.setRef(x_ref.at(r * @as(usize, k) * 4), 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref.at(r * @as(usize, n) * 4), 2);
            enc.setU32Pair(k, n, 3);
            enc.dispatchGroups(ceilDiv(n, 4), 1, 1);
        }
        return;
    }

    if (rows == 1) {
        const use_row2 = self.cur_cfg.use_gemv_row2;
        const pipe = if (use_row2) self.p.gemv_qk4_row2.? else self.p.gemv_qk4.?;
        const rows_per_wg: u32 = if (use_row2) kpack.QK4_ROW2_ROWS_PER_WG else kpack.QK4_ROWS_PER_WG;
        enc.setPipeline(pipe);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(k, n, 3);
        enc.dispatchGroups(ceilDiv(n, rows_per_wg), 1, 1);
        return;
    }

    if (rows >= 2 and rows <= 8 and self.cur_cfg.use_m8_burst) {
        enc.setPipeline(self.p.gemm_qk4_m8_burst.?);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(k, n, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(n, kprefill.MOE_GEMV_ROWS_PER_WG), ceilDiv(rows, kprefill.MOE_BUCKET_GEMV_TILE_M), 1);
        return;
    }

    const has_dense_128_k64 = self.selectDense128K64Pipe() != null;
    const has_wmma_tier = if (rows >= 128)
        (has_dense_128_k64 or self.p.gemm_wmma_128x64_qk4_256 != null or self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
    else if (rows >= 48)
        (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
    else
        (self.selectM16Pipe() != null);
    if (self.use_wmma and has_wmma_tier) {
        self.dispatchF32ToF16(enc, x_ref, 0, rows * k);
        enc.barrier();
        self.dispatchDenseSingleF16(enc, 0, w_ref, y_ref, rows, k, n);
        return;
    }

    enc.setPipeline(self.p.gemm_qk4_m8.?);
    enc.setRef(x_ref, 0);
    enc.setRef(w_ref, 1);
    enc.setRef(y_ref, 2);
    enc.setU32Pair(k, n, 3);
    enc.setU32Pair(rows, 0, 4);
    enc.dispatchGroups(ceilDiv(n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
}
