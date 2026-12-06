//! Inkling2Model's functions, part 6 of 8: dispatchAttnProjections to forwardChunk.
const gpu = @import("gpu.zig");
const kmath = @import("kernels_math.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const BufferRef = gpu.BufferRef;
const ceilDiv = kink2.ceilDiv;
const DYN_CONV_DIM = @import("inkling2.zig").DYN_CONV_DIM;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const KV_DIM = @import("inkling2.zig").KV_DIM;
const KV_FUSED_ROWS = @import("inkling2.zig").KV_FUSED_ROWS;
const LayerWeights = @import("inkling2.zig").LayerWeights;
const QGRS_STRIDE = @import("inkling2.zig").QGRS_STRIDE;
const align256 = @import("inkling2.zig").align256;
const chooseSplitK = @import("inkling2.zig").chooseSplitK;
const dispatchF16Proj = Inkling2Model.dispatchF16Proj;
const dispatchF32ToF16 = Inkling2Model.dispatchF32ToF16;
const dispatchFwht128 = Inkling2Model.dispatchFwht128;
const dispatchSplitKReduce = Inkling2Model.dispatchSplitKReduce;
const forwardChunkOpts = Inkling2Model.forwardChunkOpts;
const selectDense128K64Pipe = Inkling2Model.selectDense128K64Pipe;
const selectM16Pipe = Inkling2Model.selectM16Pipe;

pub fn dispatchAttnProjections(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    lw: *const LayerWeights,
    q_norm: BufferRef,
    k_norm: BufferRef,
    v_norm: BufferRef,
    k_raw_ref: BufferRef,
    v_raw_ref: BufferRef,
    rows: u32,
    gated: bool,
    is_global: bool,
    x_pre_f16: bool,
    pre_k_f16_off: usize,
    pre_v_f16_off: usize,
) void {
    const separate_kv = gated or is_global;

    if (self.use_tfq3) {
        const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
        const q_fwht = self.ar_buf.view(0);
        const k_fwht = if (separate_kv) self.ar_buf.view(row_h_bytes) else q_fwht;
        const v_fwht = if (separate_kv) self.ar_buf.view(2 * row_h_bytes) else q_fwht;

        self.dispatchFwht128(enc, q_norm, q_fwht, rows, HIDDEN_SIZE);
        if (separate_kv) {
            self.dispatchFwht128(enc, k_norm, k_fwht, rows, HIDDEN_SIZE);
            self.dispatchFwht128(enc, v_norm, v_fwht, rows, HIDDEN_SIZE);
        }
        enc.barrier();

        if (rows == 1) {
            enc.setPipeline(self.p.gemv_qk3.?);
            enc.setRef(q_fwht, 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, 0, 2);
            enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, 4), 1, 1);

            if (!separate_kv) {
                enc.setRef(q_fwht, 0);
                enc.setRef(lw.kv, 1);
                enc.setRef(k_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_FUSED_ROWS, 3);
                enc.dispatchGroups(ceilDiv(KV_FUSED_ROWS, 4), 1, 1);
            } else {
                enc.setRef(k_fwht, 0);
                enc.setRef(lw.wk, 1);
                enc.setRef(k_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

                enc.setRef(v_fwht, 0);
                enc.setRef(lw.wv, 1);
                enc.setRef(v_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

                if (is_global) {
                    enc.setPipeline(self.p.gemv_f16);
                    enc.setRef(k_norm, 0);
                    enc.setRef(lw.k_conv_proj, 1);
                    enc.setBuffer(self.k_dyn_proj_buf, 0, 2);
                    enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);

                    enc.setRef(v_norm, 0);
                    enc.setRef(lw.v_conv_proj, 1);
                    enc.setBuffer(self.v_dyn_proj_buf, 0, 2);
                    enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);
                }
            }
            enc.barrier();
            return;
        }

        const h_f16_stride: usize = align256(@as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2);
        const k_fwht_f16_off: usize = if (separate_kv) h_f16_stride else 0;
        const v_fwht_f16_off: usize = if (separate_kv) 2 * h_f16_stride else 0;
        const k_orig_f16_off: usize = 3 * h_f16_stride;
        const v_orig_f16_off: usize = 4 * h_f16_stride;

        if (self.use_wmma and self.p.gemm_wmma_qk3 != null) {
            const x_elems = rows * HIDDEN_SIZE;
            self.dispatchF32ToF16(enc, q_fwht, 0, x_elems);
            if (separate_kv) {
                self.dispatchF32ToF16(enc, k_fwht, k_fwht_f16_off, x_elems);
                self.dispatchF32ToF16(enc, v_fwht, v_fwht_f16_off, x_elems);
            }
            if (is_global) {
                self.dispatchF32ToF16(enc, k_norm, k_orig_f16_off, x_elems);
                self.dispatchF32ToF16(enc, v_norm, v_orig_f16_off, x_elems);
            }
            enc.barrier();

            const Pending = struct { sk_off: usize, y_ref: BufferRef, total_elems: u32, sk: u32 };
            var pend: [3]Pending = undefined;
            var n_pend: usize = 0;
            var sk_off: usize = 0;

            const jobs = [3]struct { x_off: usize, w_ref: BufferRef, y_ref: BufferRef, n: u32 }{
                .{ .x_off = 0, .w_ref = lw.qgrs, .y_ref = self.qgrs_buf.view(0), .n = QGRS_STRIDE },
                .{ .x_off = k_fwht_f16_off, .w_ref = lw.wk, .y_ref = k_raw_ref, .n = KV_DIM },
                .{ .x_off = v_fwht_f16_off, .w_ref = lw.wv, .y_ref = v_raw_ref, .n = KV_DIM },
            };

            for (jobs) |jb| {
                const sk = if (rows <= 16 and self.p.splitk_reduce != null) chooseSplitK(HIDDEN_SIZE, jb.n, rows, self.splitk_buf.len) else 1;
                const need = align256(@as(usize, rows) * @as(usize, jb.n) * @as(usize, sk) * 4);
                if (sk > 1 and sk_off + need <= self.splitk_buf.len) {
                    enc.setPipeline(self.p.gemm_wmma_qk3.?);
                    enc.setBuffer(self.x_f16_buf, jb.x_off, 0);
                    enc.setRef(jb.w_ref, 1);
                    enc.setBuffer(self.splitk_buf, sk_off, 2);
                    enc.setU32Pair(rows, jb.n, 3);
                    enc.setU32Pair(HIDDEN_SIZE, sk, 4);
                    enc.dispatchGroups(ceilDiv(jb.n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), sk);
                    pend[n_pend] = .{ .sk_off = sk_off, .y_ref = jb.y_ref, .total_elems = rows * jb.n, .sk = sk };
                    n_pend += 1;
                    sk_off += need;
                } else {
                    enc.setPipeline(self.p.gemm_wmma_qk3.?);
                    enc.setBuffer(self.x_f16_buf, jb.x_off, 0);
                    enc.setRef(jb.w_ref, 1);
                    enc.setRef(jb.y_ref, 2);
                    enc.setU32Pair(rows, jb.n, 3);
                    enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                    enc.dispatchGroups(ceilDiv(jb.n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), 1);
                }
            }
            if (is_global) {
                self.dispatchF16Proj(enc, k_orig_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                self.dispatchF16Proj(enc, v_orig_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            }
            if (n_pend > 0) {
                enc.barrier();
                for (pend[0..n_pend]) |pd| {
                    enc.setPipeline(self.p.splitk_reduce.?);
                    enc.setBuffer(self.splitk_buf, pd.sk_off, 0);
                    enc.setRef(pd.y_ref, 1);
                    enc.setU32Pair(pd.total_elems, pd.sk, 2);
                    enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                }
            }
            enc.barrier();
            return;
        }

        enc.setPipeline(self.p.gemv_qk3.?);
        for (0..rows) |r| {
            const h_off = r * @as(usize, HIDDEN_SIZE) * 4;
            enc.setRef(q_fwht.at(h_off), 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, r * @as(usize, QGRS_STRIDE) * 4, 2);
            enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, 4), 1, 1);

            enc.setRef(k_fwht.at(h_off), 0);
            enc.setRef(lw.wk, 1);
            enc.setRef(k_raw_ref.at(r * @as(usize, KV_DIM) * 4), 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

            enc.setRef(v_fwht.at(h_off), 0);
            enc.setRef(lw.wv, 1);
            enc.setRef(v_raw_ref.at(r * @as(usize, KV_DIM) * 4), 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);
        }
        if (is_global) {
            const x_elems = rows * HIDDEN_SIZE;
            self.dispatchF32ToF16(enc, k_norm, k_orig_f16_off, x_elems);
            self.dispatchF32ToF16(enc, v_norm, v_orig_f16_off, x_elems);
            enc.barrier();
            self.dispatchF16Proj(enc, k_orig_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            self.dispatchF16Proj(enc, v_orig_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
        }
        enc.barrier();
        return;
    }

    if (rows == 1) {
        const use_row2 = self.cur_cfg.use_gemv_row2;
        const qk4_gemv = if (use_row2) self.p.gemv_qk4_row2.? else self.p.gemv_qk4.?;
        const rows_per_wg: u32 = if (use_row2) kpack.QK4_ROW2_ROWS_PER_WG else kpack.QK4_ROWS_PER_WG;
        enc.setPipeline(qk4_gemv);
        enc.setRef(q_norm, 0);
        enc.setRef(lw.qgrs, 1);
        enc.setBuffer(self.qgrs_buf, 0, 2);
        enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
        enc.dispatchGroups(ceilDiv(QGRS_STRIDE, rows_per_wg), 1, 1);

        if (!separate_kv) {
            enc.setRef(q_norm, 0);
            enc.setRef(lw.kv, 1);
            enc.setRef(k_raw_ref, 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_FUSED_ROWS, 3);
            enc.dispatchGroups(ceilDiv(KV_FUSED_ROWS, rows_per_wg), 1, 1);
        } else {
            enc.setRef(k_norm, 0);
            enc.setRef(lw.wk, 1);
            enc.setRef(k_raw_ref, 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.dispatchGroups(ceilDiv(KV_DIM, rows_per_wg), 1, 1);

            enc.setRef(v_norm, 0);
            enc.setRef(lw.wv, 1);
            enc.setRef(v_raw_ref, 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.dispatchGroups(ceilDiv(KV_DIM, rows_per_wg), 1, 1);

            if (is_global) {
                enc.setPipeline(self.p.gemv_f16);
                enc.setRef(k_norm, 0);
                enc.setRef(lw.k_conv_proj, 1);
                enc.setBuffer(self.k_dyn_proj_buf, 0, 2);
                enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);

                enc.setRef(v_norm, 0);
                enc.setRef(lw.v_conv_proj, 1);
                enc.setBuffer(self.v_dyn_proj_buf, 0, 2);
                enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);
            }
        }
        enc.barrier();
        return;
    }

    const k_f16_off: usize = if (x_pre_f16) pre_k_f16_off else if (separate_kv) self.x_f16_stride else 0;
    const v_f16_off: usize = if (x_pre_f16) pre_v_f16_off else if (separate_kv) 2 * self.x_f16_stride else 0;

    if (rows >= 2 and rows <= 8 and self.cur_cfg.use_m8_burst) {
        const m_groups = ceilDiv(rows, kprefill.MOE_BUCKET_GEMV_TILE_M);
        enc.setPipeline(self.p.gemm_qk4_m8_burst.?);
        enc.setRef(q_norm, 0);
        enc.setRef(lw.qgrs, 1);
        enc.setBuffer(self.qgrs_buf, 0, 2);
        enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

        enc.setRef(k_norm, 0);
        enc.setRef(lw.wk, 1);
        enc.setRef(k_raw_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

        enc.setRef(v_norm, 0);
        enc.setRef(lw.wv, 1);
        enc.setRef(v_raw_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

        if (is_global) {
            const x_elems = rows * HIDDEN_SIZE;
            self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
            self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
            enc.barrier();
            self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
        }
        enc.barrier();
        return;
    }

    const dense_128_k64_pipe = self.selectDense128K64Pipe();
    const m16_pipe = self.selectM16Pipe();
    const use_m128 = (rows >= 128) and self.use_wmma and (dense_128_k64_pipe != null or self.p.gemm_wmma_128x64_qk4_256 != null);
    const use_m64 = !use_m128 and (rows >= 48) and self.use_wmma and (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null);
    const use_m16 = !use_m128 and !use_m64 and (rows < 48) and self.use_wmma and (m16_pipe != null);

    if (use_m16 or use_m64 or use_m128) {
        if (!x_pre_f16) {
            const x_elems = rows * HIDDEN_SIZE;
            self.dispatchF32ToF16(enc, q_norm, 0, x_elems);
            if (separate_kv) {
                self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
                self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
            }
            enc.barrier();
        }

        if (use_m16) {
            const kv_sk_stride: usize = align256(2 * @as(usize, rows) * @as(usize, KV_DIM) * 4);
            const use_kv_sk = self.cur_cfg.use_kv_sk and (2 * kv_sk_stride <= self.splitk_buf.len);
            const m_groups = ceilDiv(rows, kpack.WMMA_M16_TILE_M);

            enc.setPipeline(m16_pipe.?);
            enc.setBuffer(self.x_f16_buf, 0, 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, 0, 2);
            enc.setU32Pair(rows, QGRS_STRIDE, 3);
            enc.setU32Pair(HIDDEN_SIZE, 1, 4);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kpack.WMMA_TILE_N), m_groups, 1);

            if (use_kv_sk) {
                enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
                enc.setRef(lw.wk, 1);
                enc.setBuffer(self.splitk_buf, 0, 2);
                enc.setU32Pair(rows, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 2, 4);
                enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 2);

                enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
                enc.setRef(lw.wv, 1);
                enc.setBuffer(self.splitk_buf, kv_sk_stride, 2);
                enc.setU32Pair(rows, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 2, 4);
                enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 2);
            } else {
                enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
                enc.setRef(lw.wk, 1);
                enc.setRef(k_raw_ref, 2);
                enc.setU32Pair(rows, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 1);

                enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
                enc.setRef(lw.wv, 1);
                enc.setRef(v_raw_ref, 2);
                enc.setU32Pair(rows, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 1);
            }

            if (is_global) {
                self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            }
            if (use_kv_sk) {
                enc.barrier();
                const kv_elems = rows * KV_DIM;
                self.dispatchSplitKReduce(enc, 0, k_raw_ref, kv_elems, 2);
                self.dispatchSplitKReduce(enc, kv_sk_stride, v_raw_ref, kv_elems, 2);
            }
            enc.barrier();
            return;
        }

        const use_d128 = use_m128 and (rows >= 256) and self.cur_cfg.use_dense_128x128 and (self.p.gemm_wmma_128x128_qk4_256_k32_v4 != null);
        const qk4_pipe = if (use_d128)
            self.p.gemm_wmma_128x128_qk4_256_k32_v4.?
        else if (use_m128)
            (dense_128_k64_pipe orelse self.p.gemm_wmma_128x64_qk4_256.?)
        else
            (self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4.?);
        const tile_m: u32 = if (use_m128) kprefill.WMMA_TILE_M128 else kpack.WMMA_TILE_M;
        const tile_n: u32 = if (use_d128) kprefill.WMMA_TILE_N128 else kpack.WMMA_TILE_N;
        enc.setPipeline(qk4_pipe);
        enc.setBuffer(self.x_f16_buf, 0, 0);
        enc.setRef(lw.qgrs, 1);
        enc.setBuffer(self.qgrs_buf, 0, 2);
        enc.setU32Pair(rows, QGRS_STRIDE, 3);
        enc.setU32Pair(HIDDEN_SIZE, 0, 4);
        enc.dispatchGroups(ceilDiv(QGRS_STRIDE, tile_n), ceilDiv(rows, tile_m), 1);

        enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
        enc.setRef(lw.wk, 1);
        enc.setRef(k_raw_ref, 2);
        enc.setU32Pair(rows, KV_DIM, 3);
        enc.setU32Pair(HIDDEN_SIZE, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, tile_n), ceilDiv(rows, tile_m), 1);

        enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
        enc.setRef(lw.wv, 1);
        enc.setRef(v_raw_ref, 2);
        enc.setU32Pair(rows, KV_DIM, 3);
        enc.setU32Pair(HIDDEN_SIZE, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, tile_n), ceilDiv(rows, tile_m), 1);

        if (is_global) {
            self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
        }
        enc.barrier();
        return;
    }

    enc.setPipeline(self.p.gemm_qk4_m8.?);
    enc.setRef(q_norm, 0);
    enc.setRef(lw.qgrs, 1);
    enc.setBuffer(self.qgrs_buf, 0, 2);
    enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
    enc.setU32Pair(rows, 0, 4);
    enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

    enc.setRef(k_norm, 0);
    enc.setRef(lw.wk, 1);
    enc.setRef(k_raw_ref, 2);
    enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
    enc.setU32Pair(rows, 0, 4);
    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

    enc.setRef(v_norm, 0);
    enc.setRef(lw.wv, 1);
    enc.setRef(v_raw_ref, 2);
    enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
    enc.setU32Pair(rows, 0, 4);
    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

    if (is_global) {
        const x_elems = rows * HIDDEN_SIZE;
        self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
        self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
        enc.barrier();
        self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
        self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
    }
    enc.barrier();
}

pub fn forwardChunk(self: *Inkling2Model, tokens: []const u32, need_logits: bool) !void {
    const has_ds = (self.dspark_drafter != null);
    try self.forwardChunkOpts(tokens, .{
        .need_logits = need_logits,
        .capture_taps = has_ds,
        .absorb_taps = has_ds,
        .trace_conv = false,
        .all_logits = false,
    });
}
