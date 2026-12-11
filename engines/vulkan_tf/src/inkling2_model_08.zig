//! Inkling2Model's functions, part 8 of 8: chunkMoeBucketGemv to chunkMoeBucketedWmma.
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const ceilDiv = kink2.ceilDiv;
const FFN_INTERMEDIATE = @import("inkling2.zig").FFN_INTERMEDIATE;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const TOP_K = @import("inkling2.zig").TOP_K;
const packIndirectGridX = @import("inkling2.zig").packIndirectGridX;
const dispatchF32ToF16 = Inkling2Model.dispatchF32ToF16;
const dispatchF32ToF16Ref = Inkling2Model.dispatchF32ToF16Ref;
const dispatchFwht128 = Inkling2Model.dispatchFwht128;

pub fn chunkMoeBucketGemv(c: anytype) !void {
    const self = c.self;
    const rows = c.rows;
    const q_norm_ref = c.q_norm_ref;
    const cfg = c.cfg;
    const use_atomic_bgemv = c.use_atomic_bgemv;
    const use_bgemv_f16_act = c.use_bgemv_f16_act;
    const use_bgemv_m4 = c.use_bgemv_m4;
    const cb = c.cb;
    const enc = c.enc;
    const lw = c.lw;
    const ts_base = c.ts_base;
    const use_ind = cfg.use_indirect_moe;
    const bgemv_tile_m: u32 = if (use_bgemv_m4) kprefill.MOE_BUCKET_GEMV_TILE_M4 else kprefill.MOE_BUCKET_GEMV_TILE_M;
    const gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG);
    const dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
    const ind_packed: u32 = if (use_ind) packIndirectGridX(gu_gx, dn_gx) else 0;
    enc.*.setPipeline(self.p.moe_bucket_build_tiled.?);
    enc.*.setBuffer(self.route_ids_buf, 0, 0);
    enc.*.setBuffer(self.bucket_tok_buf, 0, 1);
    enc.*.setBuffer(self.inv_pos_buf, 0, 2);
    enc.*.setBuffer(self.tile_meta_buf, 0, 3);
    enc.*.setBuffer(self.total_tiles_buf, 0, 4);
    enc.*.setU32Pair(rows, TOP_K, 5);
    enc.*.setU32Pair(bgemv_tile_m, ind_packed, 6);
    if (use_atomic_bgemv) {
        enc.*.setBuffer(self.route_weights_buf, 0, 7);
        enc.*.setBuffer(self.bucket_wt_buf, 0, 8);
    } else {
        enc.*.setAddr(0, 7);
        enc.*.setAddr(0, 8);
    }
    enc.*.dispatchGroups(1, 1, 1);
    if (use_bgemv_f16_act) {
        self.dispatchF32ToF16(enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
    }
    if (use_ind) enc.*.indirectBarrier() else enc.*.barrier();

    const max_tiles = kprefill.maxBucketTilesTiled(rows, TOP_K, bgemv_tile_m);
    if (use_bgemv_f16_act) {
        enc.*.setPipeline(self.p.moe_bucket_gemv_gu_situ_f16_m4.?);
        enc.*.setBuffer(self.x_f16_buf, 0, 0);
        enc.*.setRef(lw.gu_exps, 1);
        enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
        enc.*.setBuffer(self.tile_meta_buf, 0, 3);
        enc.*.setBuffer(self.total_tiles_buf, 0, 4);
        enc.*.setBuffer(self.act_bucket_f16_buf, 0, 5);
    } else {
        enc.*.setPipeline(if (use_bgemv_m4) self.p.moe_bucket_gemv_gu_situ_m4.? else self.p.moe_bucket_gemv_gu_situ.?);
        enc.*.setRef(q_norm_ref, 0);
        enc.*.setRef(lw.gu_exps, 1);
        enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
        enc.*.setBuffer(self.tile_meta_buf, 0, 3);
        enc.*.setBuffer(self.total_tiles_buf, 0, 4);
        enc.*.setBuffer(self.moe_act_buf, 0, 5);
    }
    enc.*.setU32Pair(HIDDEN_SIZE, FFN_INTERMEDIATE, 6);
    if (use_ind) {
        enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
    } else {
        enc.*.dispatchGroups(gu_gx, max_tiles, 1);
    }
    if (use_atomic_bgemv) {
        const dense_words = rows * HIDDEN_SIZE;
        enc.*.setPipeline(self.p.zero_u32);
        enc.*.setBuffer(self.attn_dense_buf, 0, 0);
        enc.*.setU32Pair(dense_words, 0, 1);
        enc.*.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
    }
    enc.*.barrier();
    if (ts_base) |tb| cb.writeTimestamp(tb + 9);

    if (use_atomic_bgemv) {
        enc.*.setPipeline(self.p.moe_bucket_gemv_down_atomic.?);
        enc.*.setBuffer(self.moe_act_buf, 0, 0);
        enc.*.setRef(lw.down_exps, 1);
        enc.*.setBuffer(self.tile_meta_buf, 0, 2);
        enc.*.setBuffer(self.total_tiles_buf, 0, 3);
        enc.*.setBuffer(self.bucket_tok_buf, 0, 4);
        enc.*.setBuffer(self.bucket_wt_buf, 0, 5);
        enc.*.setBuffer(self.attn_dense_buf, 0, 6);
        enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 7);
        if (use_ind) {
            enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
        } else {
            enc.*.dispatchGroups(dn_gx, max_tiles, 1);
        }
        enc.*.barrier();
    } else if (use_bgemv_m4) {
        if (use_bgemv_f16_act) {
            enc.*.setPipeline(self.p.moe_bucket_gemv_down_f16_in_m4.?);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 0);
        } else {
            enc.*.setPipeline(self.p.moe_bucket_gemv_down_f16_m4.?);
            enc.*.setBuffer(self.moe_act_buf, 0, 0);
        }
        enc.*.setRef(lw.down_exps, 1);
        enc.*.setBuffer(self.tile_meta_buf, 0, 2);
        enc.*.setBuffer(self.total_tiles_buf, 0, 3);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 4);
        enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
        if (use_ind) {
            enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
        } else {
            enc.*.dispatchGroups(dn_gx, max_tiles, 1);
        }
        enc.*.barrier();

        enc.*.setPipeline(self.p.moe_unbucket_combine_f16.?);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
        enc.*.setBuffer(self.inv_pos_buf, 0, 1);
        enc.*.setBuffer(self.route_weights_buf, 0, 2);
        enc.*.setBuffer(self.attn_dense_buf, 0, 3);
        enc.*.setU32Pair(rows, HIDDEN_SIZE, 4);
        enc.*.setU32Pair(TOP_K, 0, 5);
        enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
        enc.*.barrier();
    } else {
        enc.*.setPipeline(self.p.moe_bucket_gemv_down.?);
        enc.*.setBuffer(self.moe_act_buf, 0, 0);
        enc.*.setRef(lw.down_exps, 1);
        enc.*.setBuffer(self.tile_meta_buf, 0, 2);
        enc.*.setBuffer(self.total_tiles_buf, 0, 3);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 4);
        enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
        if (use_ind) {
            enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
        } else {
            enc.*.dispatchGroups(dn_gx, max_tiles, 1);
        }
        enc.*.barrier();

        enc.*.setPipeline(self.p.moe_unbucket_combine.?);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
        enc.*.setBuffer(self.inv_pos_buf, 0, 1);
        enc.*.setBuffer(self.route_weights_buf, 0, 2);
        enc.*.setBuffer(self.attn_dense_buf, 0, 3);
        enc.*.setU32Pair(rows, HIDDEN_SIZE, 4);
        enc.*.setU32Pair(TOP_K, 0, 5);
        enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
        enc.*.barrier();
    }
    if (ts_base) |tb| cb.writeTimestamp(tb + 10);
}

pub fn chunkMoeBucketedWmma(c: anytype) !void {
    const self = c.self;
    const rows = c.rows;
    const q_norm_ref = c.q_norm_ref;
    const cfg = c.cfg;
    const k64_gu_pipe = c.k64_gu_pipe;
    const k64_dn_pipe = c.k64_dn_pipe;
    const cb = c.cb;
    const enc = c.enc;
    const lw = c.lw;
    const ts_base = c.ts_base;
    const ffn_is_f16 = c.ffn_is_f16;
    const router_wmma = c.router_wmma;
    if (self.use_tfq3) {
        self.dispatchFwht128(enc, q_norm_ref, q_norm_ref, rows, HIDDEN_SIZE);

        enc.*.setPipeline(self.p.moe_bucket_build.?);
        enc.*.setBuffer(self.route_ids_buf, 0, 0);
        enc.*.setBuffer(self.bucket_tok_buf, 0, 1);
        enc.*.setBuffer(self.inv_pos_buf, 0, 2);
        enc.*.setBuffer(self.tile_meta_buf, 0, 3);
        enc.*.setBuffer(self.total_tiles_buf, 0, 4);
        enc.*.setU32Pair(rows, TOP_K, 5);
        enc.*.dispatchGroups(1, 1, 1);
        enc.*.barrier();

        self.dispatchF32ToF16(enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
        enc.*.barrier();

        const max_tiles = kink2.maxBucketTiles(rows, TOP_K);
        enc.*.setPipeline(self.p.moe_wmma_gu_qk3.?);
        enc.*.setBuffer(self.x_f16_buf, 0, 0);
        enc.*.setRef(lw.gu_exps, 1);
        enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
        enc.*.setBuffer(self.tile_meta_buf, 0, 3);
        enc.*.setBuffer(self.total_tiles_buf, 0, 4);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 5);
        enc.*.setU32Pair(HIDDEN_SIZE, 2 * FFN_INTERMEDIATE, 6);
        enc.*.dispatchGroups(ceilDiv(2 * FFN_INTERMEDIATE, kink2.MOE_WMMA_TILE_N), max_tiles, 1);
        enc.*.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 9);

        const total_pairs = rows * TOP_K;
        enc.*.setPipeline(self.p.situ_f32.?);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
        enc.*.setBuffer(self.moe_act_buf, 0, 1);
        enc.*.setU32Pair(total_pairs, FFN_INTERMEDIATE, 2);
        enc.*.dispatchGroups(ceilDiv(total_pairs * FFN_INTERMEDIATE, kink2.VEC_WG_SIZE), 1, 1);
        enc.*.barrier();

        self.dispatchFwht128(enc, self.moe_act_buf.view(0), self.moe_act_buf.view(0), total_pairs, FFN_INTERMEDIATE);
        enc.*.barrier();

        self.dispatchF32ToF16Ref(enc, self.moe_act_buf.view(0), self.act_bucket_f16_buf.view(0), total_pairs * FFN_INTERMEDIATE);
        enc.*.barrier();

        enc.*.setPipeline(self.p.moe_wmma_down_qk3.?);
        enc.*.setBuffer(self.act_bucket_f16_buf, 0, 0);
        enc.*.setRef(lw.down_exps, 1);
        enc.*.setBuffer(self.tile_meta_buf, 0, 2);
        enc.*.setBuffer(self.total_tiles_buf, 0, 3);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 4);
        enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
        enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_WMMA_TILE_N), max_tiles, 1);
        enc.*.barrier();

        enc.*.setPipeline(self.p.moe_unbucket_combine.?);
        enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
        enc.*.setBuffer(self.inv_pos_buf, 0, 1);
        enc.*.setBuffer(self.route_weights_buf, 0, 2);
        enc.*.setBuffer(self.attn_dense_buf, 0, 3);
        enc.*.setU32Pair(rows, HIDDEN_SIZE, 4);
        enc.*.setU32Pair(TOP_K, 0, 5);
        enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
        enc.*.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 10);
    } else {
        if (!router_wmma and !ffn_is_f16.*) {
            self.dispatchF32ToF16(enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
        }

        const fused_tile_m = cfg.fused_tile_m;
        const tile_m = cfg.moe_tile_m;
        const use_dn_64x128 = cfg.use_dn_64x128;
        const use_atomic_dn_64x128 = cfg.use_atomic_dn_64x128;
        const use_dn_64x128_f16 = cfg.use_dn_64x128_f16;
        const use_dn_128x128_f16 = cfg.use_dn_128x128_f16;
        const use_dn_128x256_f16 = cfg.use_dn_128x256_f16;
        const use_par_bucket = cfg.use_par_bucket;
        const gu_gx: u32 = if (fused_tile_m != null)
            ceilDiv(FFN_INTERMEDIATE, if (cfg.use_gu_128x128_k32) kprefill.WMMA_TILE_N128 else kprefill.WMMA_TILE_N)
        else
            ceilDiv(2 * FFN_INTERMEDIATE, kink2.MOE_WMMA_TILE_N);
        const dn_tile_n: u32 = if (use_dn_128x256_f16)
            kprefill.WMMA_TILE_N256
        else if (use_dn_64x128 or use_dn_128x128_f16)
            kprefill.WMMA_TILE_N128
        else
            kink2.MOE_WMMA_TILE_N;
        const dn_gx: u32 = ceilDiv(HIDDEN_SIZE, dn_tile_n);
        const use_ind = cfg.use_indirect_moe and (use_par_bucket or self.p.moe_bucket_build_tiled != null);

        if (use_par_bucket) {
            const n_chunks = kprefill.MOE_BUCKET_PAR_CHUNKS;
            enc.*.setPipeline(self.p.moe_bucket_par_hist.?);
            enc.*.setBuffer(self.route_ids_buf, 0, 0);
            enc.*.setBuffer(self.bucket_chunk_cnt_buf, 0, 1);
            enc.*.setU32Pair(rows, TOP_K, 2);
            enc.*.setU32Pair(n_chunks, 0, 3);
            enc.*.dispatchGroups(n_chunks, 1, 1);
            enc.*.barrier();

            if (self.p.moe_bucket_par_scatter_meta != null and !self.ctx.caps.is_uma) {
                const sm_pipe = self.p.moe_bucket_par_scatter_meta.?;
                enc.*.setPipeline(sm_pipe);
                enc.*.setBuffer(self.route_ids_buf, 0, 0);
                enc.*.setBuffer(self.bucket_chunk_cnt_buf, 0, 1);
                enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
                enc.*.setBuffer(self.inv_pos_buf, 0, 3);
                enc.*.setBuffer(self.tile_meta_buf, 0, 4);
                enc.*.setBuffer(self.total_tiles_buf, 0, 5);
                enc.*.setU32Pair(rows, TOP_K, 6);
                enc.*.setU32Pair(n_chunks, tile_m, 7);
                enc.*.setU32Pair(if (use_ind) gu_gx else 0, if (use_ind) dn_gx else 0, 8);
                enc.*.dispatchGroups(n_chunks, 1, 1);
            } else {
                enc.*.setPipeline(self.p.moe_bucket_par_prefix.?);
                enc.*.setBuffer(self.bucket_chunk_cnt_buf, 0, 0);
                enc.*.setBuffer(self.bucket_chunk_off_buf, 0, 1);
                enc.*.setBuffer(self.tile_meta_buf, 0, 2);
                enc.*.setBuffer(self.total_tiles_buf, 0, 3);
                enc.*.setU32Pair(n_chunks, tile_m, 4);
                enc.*.setU32Pair(if (use_ind) gu_gx else 0, if (use_ind) dn_gx else 0, 5);
                enc.*.dispatchGroups(1, 1, 1);
                enc.*.barrier();

                enc.*.setPipeline(self.p.moe_bucket_par_scatter.?);
                enc.*.setBuffer(self.route_ids_buf, 0, 0);
                enc.*.setBuffer(self.bucket_chunk_off_buf, 0, 1);
                enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
                enc.*.setBuffer(self.inv_pos_buf, 0, 3);
                enc.*.setU32Pair(rows, TOP_K, 4);
                enc.*.setU32Pair(n_chunks, 0, 5);
                enc.*.dispatchGroups(n_chunks, 1, 1);
            }
        } else if (self.p.moe_bucket_build_tiled) |tb_pipe| {
            const ind_packed: u32 = if (use_ind) packIndirectGridX(gu_gx, dn_gx) else 0;
            enc.*.setPipeline(tb_pipe);
            enc.*.setBuffer(self.route_ids_buf, 0, 0);
            enc.*.setBuffer(self.bucket_tok_buf, 0, 1);
            enc.*.setBuffer(self.inv_pos_buf, 0, 2);
            enc.*.setBuffer(self.tile_meta_buf, 0, 3);
            enc.*.setBuffer(self.total_tiles_buf, 0, 4);
            enc.*.setU32Pair(rows, TOP_K, 5);
            enc.*.setU32Pair(tile_m, ind_packed, 6);
            if (use_atomic_dn_64x128) {
                enc.*.setBuffer(self.route_weights_buf, 0, 7);
                enc.*.setBuffer(self.bucket_wt_buf, 0, 8);
            } else {
                enc.*.setAddr(0, 7);
                enc.*.setAddr(0, 8);
            }
            enc.*.dispatchGroups(1, 1, 1);
        } else {
            enc.*.setPipeline(self.p.moe_bucket_build.?);
            enc.*.setBuffer(self.route_ids_buf, 0, 0);
            enc.*.setBuffer(self.bucket_tok_buf, 0, 1);
            enc.*.setBuffer(self.inv_pos_buf, 0, 2);
            enc.*.setBuffer(self.tile_meta_buf, 0, 3);
            enc.*.setBuffer(self.total_tiles_buf, 0, 4);
            enc.*.setU32Pair(rows, TOP_K, 5);
            enc.*.dispatchGroups(1, 1, 1);
        }
        if (use_ind) enc.*.indirectBarrier() else enc.*.barrier();

        const max_tiles = kprefill.maxBucketTilesTiled(rows, TOP_K, tile_m);
        if (fused_tile_m) |ftm| {
            const fused_pipe = if (ftm == kprefill.WMMA_TILE_M128)
                (if (cfg.use_gu_128x128_k32 and self.p.moe_wmma_128x128_gu_situ_f16_k32_v4 != null)
                    self.p.moe_wmma_128x128_gu_situ_f16_k32_v4.?
                else if (cfg.use_moe_128_k32 and self.p.moe_wmma_128x64_gu_situ_f16_k32_v4 != null)
                    self.p.moe_wmma_128x64_gu_situ_f16_k32_v4.?
                else
                    self.p.moe_wmma_128x64_gu_situ_f16.?)
            else
                (k64_gu_pipe orelse self.p.moe_wmma_64x64_gu_situ_f16.?);
            enc.*.setPipeline(fused_pipe);
            enc.*.setBuffer(self.x_f16_buf, 0, 0);
            enc.*.setRef(lw.gu_exps, 1);
            enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
            enc.*.setBuffer(self.tile_meta_buf, 0, 3);
            enc.*.setBuffer(self.total_tiles_buf, 0, 4);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 5);
            enc.*.setU32Pair(HIDDEN_SIZE, FFN_INTERMEDIATE, 6);
            if (use_ind) {
                enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
            } else {
                enc.*.dispatchGroups(gu_gx, max_tiles, 1);
            }
            if (use_atomic_dn_64x128) {
                const dense_words = rows * HIDDEN_SIZE;
                enc.*.setPipeline(self.p.zero_u32);
                enc.*.setBuffer(self.attn_dense_buf, 0, 0);
                enc.*.setU32Pair(dense_words, 0, 1);
                enc.*.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
            }
            enc.*.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 9);
        } else {
            const gu_pipe = switch (tile_m) {
                128 => self.p.moe_wmma_128x64_gu.?,
                64 => self.p.moe_wmma_64x64_gu.?,
                32 => self.p.moe_wmma_32x64_gu.?,
                else => self.p.moe_wmma_gu.?,
            };
            enc.*.setPipeline(gu_pipe);
            enc.*.setBuffer(self.x_f16_buf, 0, 0);
            enc.*.setRef(lw.gu_exps, 1);
            enc.*.setBuffer(self.bucket_tok_buf, 0, 2);
            enc.*.setBuffer(self.tile_meta_buf, 0, 3);
            enc.*.setBuffer(self.total_tiles_buf, 0, 4);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 5);
            enc.*.setU32Pair(HIDDEN_SIZE, 2 * FFN_INTERMEDIATE, 6);
            if (use_ind) {
                enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
            } else {
                enc.*.dispatchGroups(gu_gx, max_tiles, 1);
            }
            if (use_atomic_dn_64x128) {
                const dense_words = rows * HIDDEN_SIZE;
                enc.*.setPipeline(self.p.zero_u32);
                enc.*.setBuffer(self.attn_dense_buf, 0, 0);
                enc.*.setU32Pair(dense_words, 0, 1);
                enc.*.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
            }
            enc.*.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 9);

            const total_pairs = rows * TOP_K;
            enc.*.setPipeline(self.p.situ_to_f16.?);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 1);
            enc.*.setU32Pair(total_pairs, FFN_INTERMEDIATE, 2);
            enc.*.dispatchGroups(ceilDiv(total_pairs * FFN_INTERMEDIATE, kink2.VEC_WG_SIZE), 1, 1);
            enc.*.barrier();
        }

        if (use_atomic_dn_64x128) {
            enc.*.setPipeline(self.p.moe_wmma_64x128_down_atomic.?);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 0);
            enc.*.setRef(lw.down_exps, 1);
            enc.*.setBuffer(self.tile_meta_buf, 0, 2);
            enc.*.setBuffer(self.total_tiles_buf, 0, 3);
            enc.*.setBuffer(self.bucket_tok_buf, 0, 4);
            enc.*.setBuffer(self.bucket_wt_buf, 0, 5);
            enc.*.setBuffer(self.attn_dense_buf, 0, 6);
            enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 7);
            if (use_ind) {
                enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
            } else {
                enc.*.dispatchGroups(dn_gx, max_tiles, 1);
            }
            enc.*.barrier();
        } else if (use_dn_64x128_f16 or use_dn_128x128_f16) {
            const dn_f16_pipe = if (use_dn_128x256_f16 and self.p.moe_wmma_128x256_down_f16_k32_v4 != null)
                self.p.moe_wmma_128x256_down_f16_k32_v4.?
            else if (use_dn_128x128_f16)
                self.p.moe_wmma_128x128_down_f16_k32_v4.?
            else
                (k64_dn_pipe orelse self.p.moe_wmma_64x128_down_f16.?);
            enc.*.setPipeline(dn_f16_pipe);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 0);
            enc.*.setRef(lw.down_exps, 1);
            enc.*.setBuffer(self.tile_meta_buf, 0, 2);
            enc.*.setBuffer(self.total_tiles_buf, 0, 3);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 4);
            enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
            if (use_ind) {
                enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
            } else {
                enc.*.dispatchGroups(dn_gx, max_tiles, 1);
            }
            enc.*.barrier();

            enc.*.setPipeline(self.p.moe_unbucket_combine_f16.?);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
            enc.*.setBuffer(self.inv_pos_buf, 0, 1);
            enc.*.setBuffer(self.route_weights_buf, 0, 2);
            enc.*.setBuffer(self.attn_dense_buf, 0, 3);
            enc.*.setU32Pair(rows, HIDDEN_SIZE, 4);
            enc.*.setU32Pair(TOP_K, 0, 5);
            enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
            enc.*.barrier();
        } else {
            const dn_pipe = switch (tile_m) {
                128 => self.p.moe_wmma_128x64_down.?,
                64 => if (use_dn_64x128) self.p.moe_wmma_64x128_down.? else self.p.moe_wmma_64x64_down.?,
                32 => self.p.moe_wmma_32x64_down.?,
                else => self.p.moe_wmma_down.?,
            };
            enc.*.setPipeline(dn_pipe);
            enc.*.setBuffer(self.act_bucket_f16_buf, 0, 0);
            enc.*.setRef(lw.down_exps, 1);
            enc.*.setBuffer(self.tile_meta_buf, 0, 2);
            enc.*.setBuffer(self.total_tiles_buf, 0, 3);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 4);
            enc.*.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
            if (use_ind) {
                enc.*.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
            } else {
                enc.*.dispatchGroups(dn_gx, max_tiles, 1);
            }
            enc.*.barrier();

            enc.*.setPipeline(self.p.moe_unbucket_combine.?);
            enc.*.setBuffer(self.gu_bucket_buf, 0, 0);
            enc.*.setBuffer(self.inv_pos_buf, 0, 1);
            enc.*.setBuffer(self.route_weights_buf, 0, 2);
            enc.*.setBuffer(self.attn_dense_buf, 0, 3);
            enc.*.setU32Pair(rows, HIDDEN_SIZE, 4);
            enc.*.setU32Pair(TOP_K, 0, 5);
            enc.*.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
            enc.*.barrier();
        }
        if (ts_base) |tb| cb.writeTimestamp(tb + 10);
    }
}
