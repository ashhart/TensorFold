//! Inkling2Model's functions, part 7 of 8: forwardChunkOpts to forwardChunkOpts.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kink2 = @import("kernels_inkling2.zig");
const kdsp = @import("kernels_dspark.zig");
const Pipeline = gpu.Pipeline;
const ceilDiv = kink2.ceilDiv;
const ATTN_SPLIT_MAX_ROWS = @import("inkling2.zig").ATTN_SPLIT_MAX_ROWS;
const DispatchConfig = @import("inkling2.zig").DispatchConfig;
const DispatchEnv = @import("inkling2.zig").DispatchEnv;
const FFN_INTERMEDIATE = @import("inkling2.zig").FFN_INTERMEDIATE;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const KV_DIM = @import("inkling2.zig").KV_DIM;
const LOOP_START = @import("inkling2.zig").LOOP_START;
const NUM_EXPERTS = @import("inkling2.zig").NUM_EXPERTS;
const NUM_VISITS = @import("inkling2.zig").NUM_VISITS;
const Q_DIM = @import("inkling2.zig").Q_DIM;
const SWA_WINDOW = @import("inkling2.zig").SWA_WINDOW;
const TOP_K = @import("inkling2.zig").TOP_K;
const std = @import("inkling2.zig").std;
const visitSchedule = @import("inkling2.zig").visitSchedule;
const ForwardOpts = Inkling2Model.ForwardOpts;
const chunkMoeBucketGemv = Inkling2Model.chunkMoeBucketGemv;
const chunkMoeBucketedWmma = Inkling2Model.chunkMoeBucketedWmma;
const convHistRef = Inkling2Model.convHistRef;
const convTraceRef = Inkling2Model.convTraceRef;
const dispatchArgmax = Inkling2Model.dispatchArgmax;
const dispatchAttn = Inkling2Model.dispatchAttn;
const dispatchAttnProjections = Inkling2Model.dispatchAttnProjections;
const dispatchAttnRes = Inkling2Model.dispatchAttnRes;
const dispatchCaptureTap = Inkling2Model.dispatchCaptureTap;
const dispatchCopyRows = Inkling2Model.dispatchCopyRows;
const dispatchDenseSingle = Inkling2Model.dispatchDenseSingle;
const dispatchDenseSingleF16 = Inkling2Model.dispatchDenseSingleF16;
const dispatchF16WmmaSplitK = Inkling2Model.dispatchF16WmmaSplitK;
const dispatchF32ToF16 = Inkling2Model.dispatchF32ToF16;
const dispatchFwht128 = Inkling2Model.dispatchFwht128;
const dispatchLoopControlQkv = Inkling2Model.dispatchLoopControlQkv;
const dispatchLoopControlSingle = Inkling2Model.dispatchLoopControlSingle;
const dispatchRmsNorm = Inkling2Model.dispatchRmsNorm;
const dispatchRmsNormF16 = Inkling2Model.dispatchRmsNormF16;
const dispatchShortConv = Inkling2Model.dispatchShortConv;
const dispatchShortConvHistUpdate = Inkling2Model.dispatchShortConvHistUpdate;
const dispatchSplitKReduce = Inkling2Model.dispatchSplitKReduce;
const msgWeightsRef = Inkling2Model.msgWeightsRef;
const selectAttnPrefillPipe = Inkling2Model.selectAttnPrefillPipe;
const selectDense128K64Pipe = Inkling2Model.selectDense128K64Pipe;
const selectM16Pipe = Inkling2Model.selectM16Pipe;
const targetRefs = Inkling2Model.targetRefs;

pub fn forwardChunkOpts(self: *Inkling2Model, tokens: []const u32, opts: ForwardOpts) !void {
    if (tokens.len == 0) return error.EmptyPrompt;
    const rows: u32 = @intCast(tokens.len);
    if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;
    for (tokens) |t| {
        if (t >= self.w.vocab_size) return error.InvalidToken;
    }

    try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens));

    const pos0 = self.pos;
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
    const kv_v_off: usize = @as(usize, self.prefill_chunk_rows) * @as(usize, KV_DIM) * 4;
    const q_norm_ref = self.norm_buf.view(0);
    const k_norm_ref = self.norm_buf.view(row_h_bytes);
    const v_norm_ref = self.norm_buf.view(2 * row_h_bytes);

    const cfg = DispatchConfig.resolve(DispatchEnv.capture(), self.p.flags(), rows, pos0);
    self.cur_cfg = cfg;
    const has_dense_128_k64 = self.selectDense128K64Pipe() != null;
    const has_qk4_wmma_for_rows = if (rows >= 128)
        (has_dense_128_k64 or self.p.gemm_wmma_128x64_qk4_256 != null or self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
    else if (rows >= 48)
        (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
    else
        (self.selectM16Pipe() != null);
    const has_attn_prefill_wmma = self.selectAttnPrefillPipe() != null;
    const pre_f16 = (rows >= 2) and !self.use_tfq3 and self.use_wmma and !cfg.use_m8_burst and has_qk4_wmma_for_rows;
    const attn_out_f16 = pre_f16 and ((rows <= ATTN_SPLIT_MAX_ROWS) or (rows >= 16 and has_attn_prefill_wmma));
    const ffn_pre_f16 = (rows >= 16) and !self.use_tfq3 and self.use_wmma and (self.p.gemm_wmma_f16_nt != null) and (self.p.moe_bucket_build != null);
    const use_atomic_bgemv = cfg.use_atomic_bgemv;
    const use_bgemv_f16_act = !use_atomic_bgemv and cfg.use_bgemv_f16_act and
        (self.p.moe_bucket_gemv_gu_situ_f16_m4 != null) and
        (self.p.moe_bucket_gemv_down_f16_in_m4 != null) and
        (self.p.moe_unbucket_combine_f16 != null);
    const use_bgemv_m4 = cfg.use_bgemv_m4 or use_bgemv_f16_act;
    const has_bgemv_m8_down = use_atomic_bgemv or ((self.p.moe_bucket_gemv_down != null) and (self.p.moe_unbucket_combine != null));
    const use_bucket_gemv = !self.use_tfq3 and (rows >= 2 and rows <= 8) and
        (self.p.moe_bucket_build_tiled != null) and
        (use_bgemv_m4 or ((self.p.moe_bucket_gemv_gu_situ != null) and has_bgemv_m8_down));
    const moe_wmma_min_rows: u32 = if (self.use_tfq3) 16 else 9;
    const use_bucketed_wmma = !use_bucket_gemv and (rows >= moe_wmma_min_rows) and self.use_wmma and (self.p.moe_bucket_build != null);
    const k64_gu_pipe: ?Pipeline = if (!cfg.use_moe_k64)
        null
    else if (cfg.use_lds_v4 and self.p.moe_wmma_64x64_gu_situ_f16_k64_v4 != null)
        self.p.moe_wmma_64x64_gu_situ_f16_k64_v4
    else
        self.p.moe_wmma_64x64_gu_situ_f16_k64;
    const k64_dn_pipe: ?Pipeline = if (!cfg.use_moe_k64)
        null
    else if (cfg.use_lds_v4 and self.p.moe_wmma_64x128_down_f16_k64_v4 != null)
        self.p.moe_wmma_64x128_down_f16_k64_v4
    else
        self.p.moe_wmma_64x128_down_f16_k64;

    const prof_on = cfg.prof_on;
    const t_rec0: u64 = if (prof_on) os.nowNs() else 0;
    const cb = self.ctx.beginCommandBuffer();
    if (prof_on) cb.writeTimestamp(0);
    var enc = cb.beginCompute();

    enc.setPipeline(self.p.embed_norm);
    enc.setBuffer(self.tokens_buf, 0, 0);
    enc.setRef(self.w.token_embd, 1);
    enc.setRef(self.w.token_embd_norm, 2);
    enc.setBuffer(self.p_buf, 0, 3);
    enc.setU32Pair(rows, HIDDEN_SIZE, 4);
    enc.dispatchGroups(rows, 1, 1);
    if (opts.trace_conv) {
        self.dispatchCopyRows(&enc, self.conv_hist_buf.view(0), self.conv_hist_backup.?.view(0), NUM_VISITS, kdsp.CONV_VISIT_STRIDE_ELEMS, kdsp.CONV_VISIT_STRIDE_ELEMS, 0);
    }
    enc.barrier();
    if (prof_on) cb.writeTimestamp(1);

    for (0..NUM_VISITS) |vi| {
        const v = visitSchedule(vi);
        const lw = &self.w.layers[v.layer];
        const ts_base: ?u32 = if (!prof_on) null else if (vi == 1) 2 else if (vi == 5) 14 else if (vi == 18) 26 else if (vi == 23) 38 else null;
        if (ts_base) |tb| cb.writeTimestamp(tb);

        if (opts.capture_taps) {
            const tap_ch: ?u32 = switch (v.cache_slot) {
                5 => 0,
                23 => 1,
                41 => 2,
                else => null,
            };
            if (tap_ch) |ch| self.dispatchCaptureTap(&enc, self.p_buf.view(0), ch, rows);
        }

        if (vi == 18 or vi == 30) {
            enc.setPipeline(self.p.loop_messages);
            enc.setBuffer(self.blocks_buf, 0, 0);
            enc.setBuffer(self.p_buf, 0, 1);
            enc.setRef(self.w.all_loop_msg_queries, 2);
            enc.setBuffer(self.bank0_buf, 0, 3);
            enc.setBuffer(self.bank1_buf, 0, 4);
            enc.setBuffer(self.msg_weights_buf, 0, 5);
            enc.setU32Pair(rows, HIDDEN_SIZE, 6);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();

            self.dispatchCopyRows(&enc, self.prelude_buf.view(0), self.p_buf.view(0), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
            enc.barrier();
        }
        if (ts_base) |tb| cb.writeTimestamp(tb + 1);

        var k_in_norm = q_norm_ref;
        var v_in_norm = q_norm_ref;
        var pre_is_f16 = false;
        var pre_k_f16_off: usize = 0;
        var pre_v_f16_off: usize = 0;
        if (v.layer == 0) {
            if (pre_f16) {
                self.dispatchRmsNormF16(&enc, self.p_buf.view(0), lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                pre_is_f16 = true;
            } else {
                self.dispatchRmsNorm(&enc, self.p_buf.view(0), lw.q_inp_norm, q_norm_ref, rows);
            }
            enc.barrier();
        } else if (v.gated) {
            const n_q: u32 = if (v.is_global) 3 else 1;
            self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.ar_buf.view(0), rows, v.blocks_in, n_q, null, 0, false);
            enc.barrier();

            const core = v.layer - LOOP_START;
            const ctrls = self.w.loop_ctrls[core];
            const ar_q = self.ar_buf.view(0);
            const ar_k = self.ar_buf.view(if (v.is_global) row_h_bytes else 0);
            const ar_v = self.ar_buf.view(if (v.is_global) 2 * row_h_bytes else 0);
            const msg_w_q = self.msgWeightsRef(core, 0, rows);
            const msg_w_k = self.msgWeightsRef(core, 1, rows);
            const msg_w_v = self.msgWeightsRef(core, 2, rows);
            pre_is_f16 = self.dispatchLoopControlQkv(&enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, ctrls, lw, q_norm_ref, k_norm_ref, v_norm_ref, rows, pre_f16);
            pre_k_f16_off = self.x_f16_stride;
            pre_v_f16_off = 2 * self.x_f16_stride;
            k_in_norm = k_norm_ref;
            v_in_norm = v_norm_ref;
        } else if (v.is_global) {
            if (pre_f16) {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.x_f16_buf.view(0), rows, v.blocks_in, 3, lw.q_inp_norm, HIDDEN_SIZE, true);
                pre_is_f16 = true;
                pre_k_f16_off = row_h_f16_bytes;
                pre_v_f16_off = 2 * row_h_f16_bytes;
            } else {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.norm_buf.view(0), rows, v.blocks_in, 3, lw.q_inp_norm, HIDDEN_SIZE, false);
            }
            enc.barrier();
            k_in_norm = k_norm_ref;
            v_in_norm = v_norm_ref;
        } else {
            if (pre_f16) {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.x_f16_buf.view(0), rows, v.blocks_in, 1, lw.q_inp_norm, 0, true);
                pre_is_f16 = true;
            } else {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, q_norm_ref, rows, v.blocks_in, 1, lw.q_inp_norm, 0, false);
            }
            enc.barrier();
        }
        if (ts_base) |tb| cb.writeTimestamp(tb + 2);

        const k_raw_ref = self.kv_raw_buf.view(0);
        const v_raw_ref = if (rows == 1 and !v.gated and !v.is_global)
            self.kv_raw_buf.view(@as(usize, KV_DIM) * 4)
        else
            self.kv_raw_buf.view(kv_v_off);
        self.dispatchAttnProjections(&enc, lw, q_norm_ref, k_in_norm, v_in_norm, k_raw_ref, v_raw_ref, rows, v.gated, v.is_global, pre_is_f16, pre_k_f16_off, pre_v_f16_off);
        if (ts_base) |tb| cb.writeTimestamp(tb + 3);

        const k_dyn_addr: u64 = if (v.is_global) self.k_dyn_proj_buf.gpu_addr else 0;
        const v_dyn_addr: u64 = if (v.is_global) self.v_dyn_proj_buf.gpu_addr else 0;
        if (opts.trace_conv) {
            self.dispatchCopyRows(&enc, k_raw_ref, self.convTraceRef(v.cache_slot, 0), rows, KV_DIM, KV_DIM, 0);
            self.dispatchCopyRows(&enc, v_raw_ref, self.convTraceRef(v.cache_slot, 1), rows, KV_DIM, KV_DIM, 0);
        }
        const kv_need_hist = self.dispatchShortConv(&enc, k_raw_ref, lw.attn_k_conv, k_dyn_addr, self.convHistRef(v.cache_slot, 0), self.k_conv_buf.view(0), rows, KV_DIM, v.is_global);
        _ = self.dispatchShortConv(&enc, v_raw_ref, lw.attn_v_conv, v_dyn_addr, self.convHistRef(v.cache_slot, 1), self.v_conv_buf.view(0), rows, KV_DIM, v.is_global);
        enc.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 4);

        const ring: u32 = if (v.is_global) self.global_ring else self.local_ring;
        const k_cache = self.visit_k_cache[v.cache_slot];
        const v_cache = self.visit_v_cache[v.cache_slot];

        const use_attn_prep_prefill = cfg.use_attn_prep_prefill and (self.p.attn_prep_prefill != null);
        enc.setPipeline(if (use_attn_prep_prefill) self.p.attn_prep_prefill.? else self.p.attn_prep);
        enc.setBuffer(self.qgrs_buf, 0, 0);
        enc.setBuffer(self.k_conv_buf, 0, 1);
        enc.setBuffer(self.v_conv_buf, 0, 2);
        enc.setRef(lw.attn_q_clip, 3);
        enc.setRef(lw.attn_rel_clip, 4);
        enc.setBuffer(self.q_f16_buf, 0, 5);
        enc.setBuffer(self.r_f16_buf, 0, 6);
        enc.setRef(k_cache, 7);
        enc.setRef(v_cache, 8);
        enc.setU32Pair(rows, pos0, 9);
        enc.setU32Pair(ring, @intFromBool(v.is_global), 10);
        if (use_attn_prep_prefill) {
            enc.dispatchGroups(ceilDiv(40, kink2.ATTN_PREP_PREFILL_UNITS_PER_WG), rows, 1);
        } else {
            enc.dispatchGroups(40, rows, 1);
        }
        if (kv_need_hist) {
            self.dispatchShortConvHistUpdate(&enc, k_raw_ref, self.convHistRef(v.cache_slot, 0), rows, KV_DIM);
            self.dispatchShortConvHistUpdate(&enc, v_raw_ref, self.convHistRef(v.cache_slot, 1), rows, KV_DIM);
        }
        enc.barrier();

        const window: u32 = if (v.is_global) 0 else SWA_WINDOW;
        self.dispatchAttn(&enc, lw, k_cache, v_cache, rows, pos0, ring, window, attn_out_f16);
        if (ts_base) |tb| cb.writeTimestamp(tb + 5);

        if (attn_out_f16) {
            self.dispatchDenseSingleF16(&enc, 0, lw.o, self.attn_dense_buf.view(0), rows, Q_DIM, HIDDEN_SIZE);
        } else {
            if (self.use_tfq3) {
                self.dispatchFwht128(&enc, self.attn_out_buf.view(0), self.attn_out_buf.view(0), rows, Q_DIM);
                enc.barrier();
            }
            self.dispatchDenseSingle(&enc, self.attn_out_buf.view(0), lw.o, self.attn_dense_buf.view(0), rows, Q_DIM, HIDDEN_SIZE);
        }
        enc.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 6);

        const boundary_slot: u32 = if (v.boundary) (v.blocks_in + 1) else 0;
        if (opts.trace_conv) {
            self.dispatchCopyRows(&enc, self.attn_dense_buf.view(0), self.convTraceRef(v.cache_slot, 2), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
        }
        const use_conv_attn_prefill = (rows >= 64) and (self.p.short_conv_attn_partial_prefill != null) and (self.p.short_conv_hist_update != null);
        enc.setPipeline(if (use_conv_attn_prefill) self.p.short_conv_attn_partial_prefill.? else self.p.short_conv_attn_partial);
        enc.setBuffer(self.attn_dense_buf, 0, 0);
        enc.setRef(lw.attn_post_conv, 1);
        enc.setRef(self.convHistRef(v.cache_slot, 2), 2);
        enc.setBuffer(self.p_buf, 0, 3);
        enc.setBuffer(self.blocks_buf, 0, 4);
        enc.setBuffer(self.partial_buf, 0, 5);
        enc.setU32Pair(rows, HIDDEN_SIZE, 6);
        enc.setU32Pair(boundary_slot, 0, 7);
        if (use_conv_attn_prefill) {
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
        } else {
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), 1, 1);
        }
        enc.barrier();

        var ffn_is_f16 = false;
        if (v.gated) {
            self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.partial_buf.view(0), lw.ffn_res_query, self.ar_buf.view(0), rows, v.mlp_sources_blocks, 1, null, 0, false);
            if (use_conv_attn_prefill) {
                self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 2), rows, HIDDEN_SIZE);
            }
            enc.barrier();

            const core = v.layer - LOOP_START;
            ffn_is_f16 = self.dispatchLoopControlSingle(&enc, self.ar_buf.view(0), self.msgWeightsRef(core, 3, rows), self.w.loop_ctrls[core][3], lw.ffn_norm, q_norm_ref, rows, ffn_pre_f16);
        } else {
            const ffn_out_ref = if (ffn_pre_f16) self.x_f16_buf.view(0) else q_norm_ref;
            self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.partial_buf.view(0), lw.ffn_res_query, ffn_out_ref, rows, v.mlp_sources_blocks, 1, lw.ffn_norm, 0, ffn_pre_f16);
            if (use_conv_attn_prefill) {
                self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 2), rows, HIDDEN_SIZE);
            }
            enc.barrier();
            ffn_is_f16 = ffn_pre_f16;
        }
        if (ts_base) |tb| cb.writeTimestamp(tb + 7);

        const router_wmma = !self.use_tfq3 and rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null;
        if (router_wmma) {
            if (!ffn_is_f16) {
                self.dispatchF32ToF16(&enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
                enc.barrier();
            }
            if (self.dispatchF16WmmaSplitK(&enc, 0, lw.router_w, self.router_logits_buf.view(0), rows, HIDDEN_SIZE, NUM_EXPERTS, 4, 0)) {
                enc.barrier();
                self.dispatchSplitKReduce(&enc, 0, self.router_logits_buf.view(0), rows * NUM_EXPERTS, 4);
            }
        } else {
            enc.setPipeline(self.p.router_logits);
            enc.setRef(q_norm_ref, 0);
            enc.setRef(lw.router_w, 1);
            enc.setBuffer(self.router_logits_buf, 0, 2);
            enc.setU32Pair(rows, HIDDEN_SIZE, 3);
            enc.dispatchGroups(NUM_EXPERTS / 4, rows, 1);
        }
        enc.barrier();

        enc.setPipeline(self.p.router_topk);
        enc.setBuffer(self.router_logits_buf, 0, 0);
        enc.setRef(lw.router_bias, 1);
        enc.setBuffer(self.route_ids_buf, 0, 2);
        enc.setBuffer(self.route_weights_buf, 0, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 8);

        if (use_bucket_gemv) {
            try chunkMoeBucketGemv(.{ .self = self, .rows = rows, .q_norm_ref = q_norm_ref, .cfg = cfg, .use_atomic_bgemv = use_atomic_bgemv, .use_bgemv_f16_act = use_bgemv_f16_act, .use_bgemv_m4 = use_bgemv_m4, .cb = cb, .enc = &enc, .lw = lw, .ts_base = ts_base });
        } else if (use_bucketed_wmma) {
            try chunkMoeBucketedWmma(.{ .self = self, .rows = rows, .q_norm_ref = q_norm_ref, .cfg = cfg, .k64_gu_pipe = k64_gu_pipe, .k64_dn_pipe = k64_dn_pipe, .cb = cb, .enc = &enc, .lw = lw, .ts_base = ts_base, .ffn_is_f16 = &ffn_is_f16, .router_wmma = router_wmma });
        } else if (self.use_tfq3) {
            self.dispatchFwht128(&enc, q_norm_ref, q_norm_ref, rows, HIDDEN_SIZE);
            enc.barrier();

            enc.setPipeline(self.p.moe_gu_situ_qk3.?);
            enc.setRef(q_norm_ref, 0);
            enc.setRef(lw.gu_exps, 1);
            enc.setBuffer(self.route_ids_buf, 0, 2);
            enc.setBuffer(self.moe_act_buf, 0, 3);
            enc.setU32Pair(rows, HIDDEN_SIZE, 4);
            enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 5);
            enc.dispatchGroups(ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GEMV_ROWS_PER_WG), TOP_K, rows);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 9);

            self.dispatchFwht128(&enc, self.moe_act_buf.view(0), self.moe_act_buf.view(0), rows * TOP_K, FFN_INTERMEDIATE);
            enc.barrier();

            enc.setPipeline(self.p.moe_down_combine_qk3.?);
            enc.setBuffer(self.moe_act_buf, 0, 0);
            enc.setRef(lw.down_exps, 1);
            enc.setBuffer(self.route_ids_buf, 0, 2);
            enc.setBuffer(self.route_weights_buf, 0, 3);
            enc.setBuffer(self.attn_dense_buf, 0, 4);
            enc.setU32Pair(rows, HIDDEN_SIZE, 5);
            enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 6);
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_GEMV_ROWS_PER_WG), rows, 1);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 10);
        } else {
            enc.setPipeline(self.p.moe_gu_situ.?);
            enc.setRef(q_norm_ref, 0);
            enc.setRef(lw.gu_exps, 1);
            enc.setBuffer(self.route_ids_buf, 0, 2);
            enc.setBuffer(self.moe_act_buf, 0, 3);
            enc.setU32Pair(rows, HIDDEN_SIZE, 4);
            enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 5);
            enc.dispatchGroups(ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GU_GEMV_ROWS_PER_WG), TOP_K, rows);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 9);

            enc.setPipeline(self.p.moe_down_combine.?);
            enc.setBuffer(self.moe_act_buf, 0, 0);
            enc.setRef(lw.down_exps, 1);
            enc.setBuffer(self.route_ids_buf, 0, 2);
            enc.setBuffer(self.route_weights_buf, 0, 3);
            enc.setBuffer(self.attn_dense_buf, 0, 4);
            enc.setU32Pair(rows, HIDDEN_SIZE, 5);
            enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 6);
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_DOWN_GEMV_ROWS_PER_WG), rows, 1);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 10);
        }

        if (opts.trace_conv) {
            self.dispatchCopyRows(&enc, self.attn_dense_buf.view(0), self.convTraceRef(v.cache_slot, 3), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
        }
        const use_conv_mlp_prefill = (rows >= 64) and (self.p.short_conv_mlp_partial_prefill != null) and (self.p.short_conv_hist_update != null);
        enc.setPipeline(if (use_conv_mlp_prefill) self.p.short_conv_mlp_partial_prefill.? else self.p.short_conv_mlp_partial);
        enc.setBuffer(self.attn_dense_buf, 0, 0);
        enc.setRef(lw.ffn_post_conv, 1);
        enc.setRef(self.convHistRef(v.cache_slot, 3), 2);
        enc.setBuffer(self.partial_buf, 0, 3);
        enc.setBuffer(self.p_buf, 0, 4);
        enc.setU32Pair(rows, HIDDEN_SIZE, 5);
        if (use_conv_mlp_prefill) {
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
        } else {
            enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), 1, 1);
        }
        enc.barrier();
        if (ts_base) |tb| cb.writeTimestamp(tb + 11);
        if (use_conv_mlp_prefill) {
            self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 3), rows, HIDDEN_SIZE);
        }

        if (vi == LOOP_START - 1) {
            self.dispatchCopyRows(&enc, self.p_buf.view(0), self.prelude_buf.view(0), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
            enc.barrier();
        }
    }
    if (prof_on) cb.writeTimestamp(50);

    const need_final = opts.need_logits or opts.capture_taps or opts.all_logits;
    if (need_final) {
        const out_vocab = self.w.unpadded_vocab;
        if (opts.capture_taps or opts.all_logits) {
            self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), self.w.output_res_query, q_norm_ref, rows, 4, 1, self.w.output_norm, 0, false);
            enc.barrier();
            if (opts.capture_taps) {
                self.dispatchCaptureTap(&enc, q_norm_ref, 3, rows);
            }
        } else {
            const last_row: usize = @as(usize, rows) - 1;
            const last_blocks = self.blocks_buf.view(last_row * 4 * @as(usize, HIDDEN_SIZE) * 4);
            const last_p = self.p_buf.view(last_row * @as(usize, HIDDEN_SIZE) * 4);
            self.dispatchAttnRes(&enc, last_blocks, last_p, self.w.output_res_query, q_norm_ref, 1, 4, 1, self.w.output_norm, 0, false);
            enc.barrier();
        }

        if (opts.all_logits) {
            self.dispatchDenseSingle(&enc, q_norm_ref, self.w.output, self.verify_logits_buf.?.view(0), rows, HIDDEN_SIZE, out_vocab);
            enc.barrier();

            if (opts.softcap_all_logits) {
                const total_logits: u32 = rows * out_vocab;
                enc.setPipeline(self.p.softcap);
                enc.setBuffer(self.verify_logits_buf.?, 0, 0);
                enc.setU32Pair(total_logits, 0, 1);
                enc.dispatchGroups(ceilDiv(total_logits, kink2.VEC_WG_SIZE), 1, 1);
                enc.barrier();
            }

            self.dispatchArgmax(&enc, self.verify_logits_buf.?.view(0), self.out_tok_buf.view(0), out_vocab, rows);
        } else if (opts.need_logits) {
            const last_norm_ref = if (opts.capture_taps)
                q_norm_ref.at((@as(usize, rows) - 1) * @as(usize, HIDDEN_SIZE) * 4)
            else
                q_norm_ref;
            if (self.use_tfq3) {
                self.dispatchFwht128(&enc, last_norm_ref, last_norm_ref, 1, HIDDEN_SIZE);
                enc.barrier();
            }
            self.dispatchDenseSingle(&enc, last_norm_ref, self.w.output, self.logits_buf.view(0), 1, HIDDEN_SIZE, out_vocab);
            enc.barrier();

            self.dispatchArgmax(&enc, self.logits_buf.view(0), self.out_tok_buf.view(0), out_vocab, 1);
        } else if (opts.absorb_taps) {
            enc.barrier();
        }

        if (opts.absorb_taps) {
            self.dspark_drafter.?.absorb(&enc, self.taps_buf.?.view(0), pos0, rows, self.targetRefs());
        }
    }
    if (prof_on) cb.writeTimestamp(51);

    enc.end();
    const t_rec1: u64 = if (prof_on) os.nowNs() else 0;
    try cb.commit();
    try self.ctx.waitIdle();

    if (prof_on) {
        var ts: [56]u64 = @splat(0);
        self.ctx.readTimestampNs(0, 52, &ts) catch {};
        const us = struct {
            pub fn f(a_ns: u64, b_ns: u64) f64 {
                return if (b_ns >= a_ns) @as(f64, @floatFromInt(b_ns - a_ns)) / 1000.0 else 0.0;
            }
        }.f;
        var buf: [512]u8 = undefined;
        const s0 = std.fmt.bufPrint(&buf, "INK2_PROF rows={d} pos={d} total={d:.2}ms embed={d:.1}us visits48={d:.2}ms lm_head={d:.2}ms cpu_rec={d:.0}us\n", .{
            rows,
            pos0,
            us(ts[0], ts[51]) / 1000.0,
            us(ts[0], ts[1]),
            us(ts[1], ts[50]) / 1000.0,
            us(ts[50], ts[51]) / 1000.0,
            us(t_rec0, t_rec1),
        }) catch "";
        os.writeStderr(s0);
        const names = [_][]const u8{ "v1_loc_ung", "v5_glb_ung", "v18_loc_gat", "v23_glb_gat" };
        const bases = [_]u32{ 2, 14, 26, 38 };
        for (names, bases) |nm, tb| {
            const line = std.fmt.bufPrint(&buf, "  {s}: msg={d:.0} pre={d:.0} proj={d:.0} convKV={d:.0} attn={d:.0} o={d:.0} mid={d:.0} rtr={d:.0} gu={d:.0} dn={d:.0} post={d:.0} | tot={d:.0}us\n", .{
                nm,
                us(ts[tb], ts[tb + 1]),
                us(ts[tb + 1], ts[tb + 2]),
                us(ts[tb + 2], ts[tb + 3]),
                us(ts[tb + 3], ts[tb + 4]),
                us(ts[tb + 4], ts[tb + 5]),
                us(ts[tb + 5], ts[tb + 6]),
                us(ts[tb + 6], ts[tb + 7]),
                us(ts[tb + 7], ts[tb + 8]),
                us(ts[tb + 8], ts[tb + 9]),
                us(ts[tb + 9], ts[tb + 10]),
                us(ts[tb + 10], ts[tb + 11]),
                us(ts[tb], ts[tb + 11]),
            }) catch "";
            os.writeStderr(line);
        }
    }

    if (!opts.trace_conv) {
        self.pos += rows;
        self.has_logits = opts.need_logits;
        self.logits_softcapped = false;
    }
}
