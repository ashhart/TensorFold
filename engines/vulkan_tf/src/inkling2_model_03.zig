//! Inkling2Model's functions, part 3 of 8: buildTargetDistForVerifyRow to dispatchLoopNormPairF16.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kops = @import("kernels_ops.zig");
const kink2 = @import("kernels_inkling2.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const sampler = @import("sampler.zig");
const BufferRef = gpu.BufferRef;
const ceilDiv = kink2.ceilDiv;
const ATTN_MAX_SPLITS = @import("inkling2.zig").ATTN_MAX_SPLITS;
const ATTN_SPLIT_MAX_ROWS = @import("inkling2.zig").ATTN_SPLIT_MAX_ROWS;
const CONV_SITE_OFF_ATTN = @import("inkling2.zig").CONV_SITE_OFF_ATTN;
const CONV_SITE_OFF_K = @import("inkling2.zig").CONV_SITE_OFF_K;
const CONV_SITE_OFF_MLP = @import("inkling2.zig").CONV_SITE_OFF_MLP;
const CONV_SITE_OFF_V = @import("inkling2.zig").CONV_SITE_OFF_V;
const CONV_VISIT_STRIDE = @import("inkling2.zig").CONV_VISIT_STRIDE;
const ControllerWeights = @import("inkling2.zig").ControllerWeights;
const GATE_RANK = @import("inkling2.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const LayerWeights = @import("inkling2.zig").LayerWeights;
const NUM_HEADS = @import("inkling2.zig").NUM_HEADS;
const NUM_KV_HEADS = @import("inkling2.zig").NUM_KV_HEADS;
const RMS_EPS = @import("inkling2.zig").RMS_EPS;
const SpeculativeStepResult = @import("inkling2.zig").SpeculativeStepResult;
const computeOptimalDraftCountGamma = @import("inkling2.zig").computeOptimalDraftCountGamma;
const computeSafeReachEarlyExitThresh = @import("inkling2.zig").computeSafeReachEarlyExitThresh;
const selectDraftVerifyCountWithGamma = @import("inkling2.zig").selectDraftVerifyCountWithGamma;
const std = @import("inkling2.zig").std;
const useDsparkOverlap = @import("inkling2.zig").useDsparkOverlap;
const deinit = Inkling2Model.deinit;
const encodeConvRollback = Inkling2Model.encodeConvRollback;
const encodePendingDSparkCommit = Inkling2Model.encodePendingDSparkCommit;
const ensureGlobalKvCapacity = Inkling2Model.ensureGlobalKvCapacity;
const forwardChunkOpts = Inkling2Model.forwardChunkOpts;
const forwardSpeculativeStep = Inkling2Model.forwardSpeculativeStep;
const init = Inkling2Model.init;
const selectAttnPrefillPipe = Inkling2Model.selectAttnPrefillPipe;
const targetRefs = Inkling2Model.targetRefs;

pub fn buildTargetDistForVerifyRow(
    self: *Inkling2Model,
    row_idx: usize,
    greedy_id: u32,
    sampler_cfg: sampler.SamplingParams,
    counts_opt: ?*const std.AutoHashMap(u32, u32),
) !sampler.SparseDist {
    const out_vocab: usize = @intCast(self.w.unpadded_vocab);
    try self.ctx.download(
        self.verify_logits_buf.?,
        row_idx * out_vocab * 4,
        std.mem.sliceAsBytes(self.host_logits[0..out_vocab]),
    );

    if (counts_opt == null) {
        var g_id: u32 = if (greedy_id < self.w.unpadded_vocab) greedy_id else 0;
        var max_v: f32 = if (g_id < self.w.unpadded_vocab) self.host_logits[g_id] else -std.math.inf(f32);
        if (!std.math.isFinite(max_v)) {
            max_v = -std.math.inf(f32);
            for (self.host_logits[0..out_vocab], 0..) |v, idx| {
                if (std.math.isFinite(v) and v > max_v) {
                    max_v = v;
                    g_id = @intCast(idx);
                }
            }
        }
        return sampler.SparseDist.build(self.a, self.host_logits[0..out_vocab], g_id, max_v, sampler_cfg);
    }

    const counts = counts_opt.?;
    const rep = if (sampler_cfg.repetition_penalty > 0.0) sampler_cfg.repetition_penalty else 1.0;
    var adj_max: f32 = -std.math.inf(f32);
    var adj_greedy: u32 = if (greedy_id < self.w.unpadded_vocab) greedy_id else 0;
    for (self.host_logits[0..out_vocab], 0..) |*slot, idx| {
        var v = slot.*;
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= sampler_cfg.presence_penalty + sampler_cfg.frequency_penalty * @as(f32, @floatFromInt(cnt));
                slot.* = v;
            }
        }
        if (v > adj_max) {
            adj_max = v;
            adj_greedy = @intCast(idx);
        }
    }
    return sampler.SparseDist.build(self.a, self.host_logits[0..out_vocab], adj_greedy, adj_max, sampler_cfg);
}

pub fn forwardSpeculativeStepSampled(
    self: *Inkling2Model,
    anchor_tok: u32,
    draft_depth: u32,
    sampler_cfg: sampler.SamplingParams,
    rng: *sampler.Rng,
    recent: []const u32,
    out_tokens: []u32,
) !SpeculativeStepResult {
    if (self.dspark_drafter == null) return error.DSparkNotAttached;
    const has_penalties = recent.len > 0 and
        ((sampler_cfg.repetition_penalty != 1.0 and sampler_cfg.repetition_penalty > 0.0) or
            sampler_cfg.frequency_penalty != 0.0 or sampler_cfg.presence_penalty != 0.0);
    if (sampler_cfg.temperature <= 1e-6 and !has_penalties) {
        return self.forwardSpeculativeStep(anchor_tok, draft_depth, out_tokens);
    }
    if (out_tokens.len == 0) return error.InvalidConfig;
    const pos0 = self.pos;
    if (pos0 >= self.max_context) return error.ContextLengthExceeded;
    if (anchor_tok >= self.w.vocab_size) return error.InvalidToken;

    const rem_ctx: u32 = self.max_context - pos0;
    const max_out: u32 = @intCast(@min(out_tokens.len, @as(usize, kdsp.BLOCK_ROWS)));
    const max_emit: u32 = @min(rem_ctx, max_out);
    try self.ensureGlobalKvCapacity(pos0 + max_emit);
    const max_draft: u32 = if (max_emit > 1) @min(draft_depth, @min(kdsp.MAX_DRAFT_DEPTH, max_emit - 1)) else 0;

    const dspark_thresh_env = os.getEnv("VULKAN_TF_DSPARK_THRESH");
    const dspark_gamma_env = os.getEnv("VULKAN_TF_DSPARK_GAMMA");
    const use_dspark_overlap = useDsparkOverlap(os.getEnv("VULKAN_TF_DSPARK_OVERLAP"));
    const reach_thresh = computeSafeReachEarlyExitThresh(dspark_thresh_env, dspark_gamma_env);

    var draft_buf: [kdsp.MAX_DRAFT_DEPTH]u32 = @splat(0);
    var prob_buf: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(0.0);
    var draft_dists: [kdsp.MAX_DRAFT_DEPTH]sampler.SparseDist = @splat(.{});
    defer for (&draft_dists) |*sd| sd.deinit(self.a);

    var k: usize = 0;
    const is_df2 = self.dspark_drafter.?.isDflash2();
    if (self.pending_dspark_commit != null or max_draft > 0) {
        if (max_draft > 0) try self.dspark_drafter.?.prepareAnchor(anchor_tok);
        const refs = self.targetRefs();
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        if (use_dspark_overlap and self.pending_dspark_commit != null and max_draft > 0) {
            const pending = self.pending_dspark_commit.?;
            self.pending_dspark_commit = null;
            self.encodeConvRollback(&enc, pending);
            if (is_df2 and pending.count < pending.m) enc.barrier();
            self.dspark_drafter.?.encodeAbsorbAndDraftWithThresh(
                &enc,
                self.taps_buf.?.view(0),
                pending.pos0,
                pending.count,
                anchor_tok,
                pos0,
                max_draft,
                refs,
                reach_thresh,
            );
        } else {
            self.encodePendingDSparkCommit(&enc);
            if (max_draft > 0) {
                self.dspark_drafter.?.encodeDraftBlockWithThresh(&enc, anchor_tok, pos0, max_draft, refs, reach_thresh);
            }
        }
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        if (max_draft > 0) {
            switch (self.dspark_drafter.?) {
                .dflash2 => |*df2| {
                    k = try df2.readDraftedSampled(self.a, max_draft, sampler_cfg, rng, draft_buf[0..max_draft], draft_dists[0..max_draft]);
                },
                .dspark => |*ds| {
                    k = try ds.readDraftedTokensWithProbs(max_draft, draft_buf[0..max_draft], prob_buf[0..max_draft]);
                    for (0..k) |i| {
                        try draft_dists[i].cands.append(self.a, .{ .id = draft_buf[i], .prob = 1.0 });
                    }
                },
            }
        }
    }

    const verify_k: usize = if (is_df2) blk: {
        if (dspark_thresh_env != null or dspark_gamma_env != null) {
            var p_est: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(1.0);
            for (0..k) |i| {
                var max_q: f32 = 0.0;
                for (draft_dists[i].cands.items) |c| max_q = @max(max_q, c.prob);
                p_est[i] = 0.50 + 0.50 * @min(max_q, @as(f32, 1.0));
            }
            break :blk selectDraftVerifyCountWithGamma(p_est[0..k], dspark_thresh_env, dspark_gamma_env);
        }
        var p_est: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(1.0);
        for (0..k) |i| {
            var max_q: f32 = 0.0;
            for (draft_dists[i].cands.items) |c| max_q = @max(max_q, c.prob);
            p_est[i] = 0.50 + 0.50 * @min(max_q, @as(f32, 1.0));
        }
        break :blk @min(k, @max(@as(usize, 2), computeOptimalDraftCountGamma(p_est[0..k], 1.0)));
    } else selectDraftVerifyCountWithGamma(prob_buf[0..k], dspark_thresh_env, dspark_gamma_env);

    var verify_ids: [kdsp.BLOCK_ROWS]u32 = undefined;
    verify_ids[0] = anchor_tok;
    for (0..verify_k) |i| verify_ids[i + 1] = draft_buf[i];
    const m: usize = verify_k + 1;

    try self.forwardChunkOpts(verify_ids[0..m], .{
        .need_logits = false,
        .capture_taps = true,
        .absorb_taps = false,
        .trace_conv = true,
        .all_logits = true,
        .softcap_all_logits = true,
    });

    var t_next: [kdsp.BLOCK_ROWS]u32 = @splat(0);
    try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(t_next[0..m]));

    var counts_map = std.AutoHashMap(u32, u32).init(self.a);
    defer counts_map.deinit();
    if (has_penalties) {
        for (recent) |tid| {
            const gop = try counts_map.getOrPut(tid);
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }
    const counts_ptr: ?*const std.AutoHashMap(u32, u32) = if (has_penalties) &counts_map else null;

    var count: usize = 0;
    var matched: usize = 0;
    var all_matched = true;
    for (0..verify_k) |i| {
        var p_dist = try self.buildTargetDistForVerifyRow(i, t_next[i], sampler_cfg, counts_ptr);
        defer p_dist.deinit(self.a);

        const d_tok = draft_buf[i];
        const p_d = p_dist.probOf(d_tok);
        const q_d = draft_dists[i].probOf(d_tok);
        const accept = (p_d >= q_d) or (q_d > 0.0 and rng.nextF32() * q_d < p_d);
        if (accept) {
            out_tokens[count] = d_tok;
            count += 1;
            matched += 1;
            if (has_penalties) {
                const gop = try counts_map.getOrPut(d_tok);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        } else {
            const corr = sampler.sampleResidual(&p_dist, &draft_dists[i], rng);
            out_tokens[count] = corr;
            count += 1;
            all_matched = false;
            break;
        }
    }
    if (all_matched) {
        var bonus_dist = try self.buildTargetDistForVerifyRow(verify_k, t_next[verify_k], sampler_cfg, counts_ptr);
        defer bonus_dist.deinit(self.a);
        out_tokens[count] = bonus_dist.sample(rng);
        count += 1;
    }

    self.pos = pos0 + @as(u32, @intCast(count));
    self.has_logits = false;
    self.logits_softcapped = false;
    self.pending_dspark_commit = .{ .pos0 = pos0, .count = @intCast(count), .m = @intCast(m) };
    return .{ .count = count, .drafted = verify_k, .accepted = matched };
}

pub fn argmaxNext(self: *Inkling2Model) !u32 {
    if (!self.has_logits) return error.NoLogitsAvailable;
    var out_tok: u32 = 0;
    try self.ctx.download(self.out_tok_buf, 0, std.mem.asBytes(&out_tok));
    return out_tok;
}

pub fn sampleNext(
    self: *Inkling2Model,
    sampler_cfg: sampler.SamplingParams,
    rng: *sampler.Rng,
    recent: []const u32,
) !u32 {
    if (!self.has_logits) return error.NoLogitsAvailable;
    const has_penalties = recent.len > 0 and
        ((sampler_cfg.repetition_penalty != 1.0 and sampler_cfg.repetition_penalty > 0.0) or
            sampler_cfg.frequency_penalty != 0.0 or sampler_cfg.presence_penalty != 0.0);
    if (sampler_cfg.temperature <= 1e-6 and !has_penalties) {
        return self.argmaxNext();
    }

    if (!self.logits_softcapped) {
        const out_vocab = self.w.unpadded_vocab;
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(self.p.softcap);
        enc.setBuffer(self.logits_buf, 0, 0);
        enc.setU32Pair(out_vocab, 0, 1);
        enc.dispatchGroups(ceilDiv(out_vocab, kink2.VEC_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();
        self.logits_softcapped = true;
    }

    try self.ctx.download(self.logits_buf, 0, std.mem.sliceAsBytes(self.host_logits));
    if (!has_penalties) {
        return sampler.sampleF32(self.a, self.host_logits, sampler_cfg, rng, null);
    }

    var counts = std.AutoHashMap(u32, u32).init(self.a);
    defer counts.deinit();
    for (recent) |tid| {
        const gop = try counts.getOrPut(tid);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
    }
    return sampler.sampleF32(self.a, self.host_logits, sampler_cfg, rng, &counts);
}

pub fn convHistRef(self: *const Inkling2Model, slot: usize, site: usize) BufferRef {
    const site_off: usize = switch (site) {
        0 => CONV_SITE_OFF_K,
        1 => CONV_SITE_OFF_V,
        2 => CONV_SITE_OFF_ATTN,
        else => CONV_SITE_OFF_MLP,
    };
    return self.conv_hist_buf.view(slot * CONV_VISIT_STRIDE + site_off);
}

pub fn convTraceRef(self: *const Inkling2Model, slot: usize, site: usize) BufferRef {
    const site_elem_off: usize = switch (site) {
        0 => 0,
        1 => 1024,
        2 => 2048,
        else => 4352,
    };
    const visit_elems: usize = @as(usize, kdsp.BLOCK_ROWS) * @as(usize, kdsp.CONV_VISIT_SITE_COLS);
    const off_elems = slot * visit_elems + site_elem_off * @as(usize, kdsp.BLOCK_ROWS);
    return self.conv_trace_buf.?.view(off_elems * 4);
}

pub fn dispatchCaptureTap(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, ch: u32, rows: u32) void {
    enc.setPipeline(self.capture_tap_pipe.?);
    enc.setRef(src_ref, 0);
    enc.setBuffer(self.taps_buf.?, 0, 1);
    enc.setU32Pair(rows, HIDDEN_SIZE, 2);
    enc.setU32Pair(ch, 0, 3);
    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kdsp.VEC_WG_SIZE), rows, 1);
}

pub fn msgWeightsRef(self: *const Inkling2Model, core: usize, role: usize, rows: u32) BufferRef {
    const entry: usize = core * 4 + role;
    return self.msg_weights_buf.view(entry * @as(usize, rows) * 2 * 4);
}

pub fn dispatchCopyRows(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    src: BufferRef,
    dst: BufferRef,
    rows: u32,
    h_dim: u32,
    src_row_stride: u32,
    src_elem_off: u32,
) void {
    enc.setPipeline(self.p.copy_rows_f32);
    enc.setRef(src, 0);
    enc.setRef(dst, 1);
    enc.setU32Pair(rows, h_dim, 2);
    enc.setU32Pair(src_row_stride, src_elem_off, 3);
    enc.dispatchGroups(ceilDiv(h_dim, 256), rows, 1);
}

pub fn dispatchRmsNorm(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, out_ref: BufferRef, rows: u32) void {
    const pipe = if (self.cur_cfg.use_wave_rms and rows > 0 and rows <= 16 and self.p.rms_norm_wave != null)
        self.p.rms_norm_wave.?
    else
        self.p.rms_norm_f32;
    enc.setPipeline(pipe);
    enc.setRef(x_ref, 0);
    enc.setRef(w_ref, 1);
    enc.setRef(out_ref, 2);
    enc.setU32Pair(HIDDEN_SIZE, rows, 3);
    enc.setF32U32(RMS_EPS, 0, 4);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchRmsNormF16(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, out_f16_ref: BufferRef, rows: u32) void {
    const pipe = if (self.cur_cfg.use_wave_rms and rows > 0 and rows <= 16 and self.p.rms_norm_wave != null)
        self.p.rms_norm_wave.?
    else
        self.p.rms_norm_f32;
    enc.setPipeline(pipe);
    enc.setRef(x_ref, 0);
    enc.setRef(w_ref, 1);
    enc.setRef(out_f16_ref, 2);
    enc.setU32Pair(HIDDEN_SIZE, rows, 3);
    enc.setF32U32(RMS_EPS, kops.RMS_FLAG_OUT_F16, 4);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchRmsNormF16InOut(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_ref: BufferRef, w_ref: BufferRef, out_f16_ref: BufferRef, rows: u32) void {
    enc.setPipeline(self.p.rms_norm_f16_inout.?);
    enc.setRef(x_f16_ref, 0);
    enc.setRef(w_ref, 1);
    enc.setRef(out_f16_ref, 2);
    enc.setU32Pair(HIDDEN_SIZE, rows, 3);
    enc.setF32U32(RMS_EPS, 0, 4);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchAttnRes(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    blocks_ref: BufferRef,
    partial_ref: BufferRef,
    query_ref: BufferRef,
    out_ref: BufferRef,
    rows: u32,
    n_blocks: u32,
    n_queries: u32,
    norm_w: ?BufferRef,
    norm_w_stride: u32,
    out_f16: bool,
) void {
    enc.setPipeline(self.p.attn_res);
    enc.setRef(blocks_ref, 0);
    enc.setRef(partial_ref, 1);
    enc.setRef(query_ref, 2);
    enc.setRef(out_ref, 3);
    enc.setU32Pair(rows, HIDDEN_SIZE, 4);
    enc.setU32Pair(n_blocks, n_queries, 5);
    if (norm_w) |nw| {
        enc.setRef(nw, 6);
        enc.setU32Pair(if (out_f16) kink2.ATTN_RES_NORM_F16 else 1, norm_w_stride, 7);
    } else {
        enc.setAddr(0, 6);
        enc.setU32Pair(0, 0, 7);
    }
    enc.dispatchGroups(n_queries, rows, 1);
}

pub fn dispatchLoopNormPair(self: *const Inkling2Model, enc: *gpu.Encoder, h_ref: BufferRef, msg_w_ref: BufferRef, hm_out: BufferRef, rows: u32) void {
    enc.setPipeline(self.p.loop_norm_pair);
    enc.setRef(h_ref, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_ref, 3);
    enc.setRef(hm_out, 4);
    enc.setU32Pair(rows, HIDDEN_SIZE, 5);
    enc.dispatchGroups(2, rows, 1);
}

pub fn dispatchLoopCtrlDown(self: *const Inkling2Model, enc: *gpu.Encoder, hm_ref: BufferRef, down_w: BufferRef, zeta_out: BufferRef, rows: u32) void {
    enc.setPipeline(self.p.loop_ctrl_down);
    enc.setRef(hm_ref, 0);
    enc.setRef(down_w, 1);
    enc.setRef(zeta_out, 2);
    enc.setU32Pair(rows, 2 * HIDDEN_SIZE, 3);
    enc.dispatchGroups(GATE_RANK, rows, 1);
}

pub fn dispatchLoopCtrlApply(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    h_ref: BufferRef,
    msg_w_ref: BufferRef,
    zeta_ref: BufferRef,
    ctrl: ControllerWeights,
    out_ref: BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.p.loop_ctrl_apply);
    enc.setRef(h_ref, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_ref, 3);
    enc.setRef(zeta_ref, 4);
    enc.setRef(ctrl.forget, 5);
    enc.setRef(ctrl.gain, 6);
    enc.setRef(out_ref, 7);
    enc.setU32Pair(rows, HIDDEN_SIZE, 8);
    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, 16), rows, 1);
}

pub fn dispatchAttn(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    lw: *const LayerWeights,
    k_cache: BufferRef,
    v_cache: BufferRef,
    rows: u32,
    pos0: u32,
    ring: u32,
    swa: u32,
    out_f16: bool,
) void {
    if (rows >= 1 and rows <= ATTN_SPLIT_MAX_ROWS) {
        const kv_len: u32 = @min(pos0 + rows, if (swa > 0) swa else pos0 + rows);
        const use_multi = (rows >= 2) and (ring >= 16) and (kv_len >= 256) and (self.p.attn_decode_multi != null);
        const split_div: u32 = if (use_multi) 128 else 64;
        const num_splits: u32 = std.math.clamp(ceilDiv(kv_len, split_div), 1, ATTN_MAX_SPLITS);

        if (use_multi) {
            enc.setPipeline(self.p.attn_decode_multi.?);
            enc.setBuffer(self.q_f16_buf, 0, 0);
            enc.setBuffer(self.r_f16_buf, 0, 1);
            enc.setRef(k_cache, 2);
            enc.setRef(v_cache, 3);
            enc.setRef(lw.attn_rel_bias, 4);
            enc.setBuffer(self.attn_split_buf, 0, 5);
            enc.setU32Pair(pos0, ring, 6);
            enc.setU32Pair(swa, num_splits, 7);
            enc.setU32Pair(rows, 0, 8);
            enc.dispatchGroups(NUM_KV_HEADS, num_splits, 1);
        } else {
            enc.setPipeline(self.p.attn_decode);
            enc.setBuffer(self.q_f16_buf, 0, 0);
            enc.setBuffer(self.r_f16_buf, 0, 1);
            enc.setRef(k_cache, 2);
            enc.setRef(v_cache, 3);
            enc.setRef(lw.attn_rel_bias, 4);
            enc.setBuffer(self.attn_split_buf, 0, 5);
            enc.setU32Pair(pos0, ring, 6);
            enc.setU32Pair(swa, num_splits, 7);
            enc.dispatchGroups(NUM_KV_HEADS, num_splits, rows);
        }
        enc.barrier();

        enc.setPipeline(self.p.attn_decode_reduce);
        enc.setBuffer(self.attn_split_buf, 0, 0);
        enc.setBuffer(self.qgrs_buf, 0, 1);
        if (out_f16) {
            enc.setBuffer(self.x_f16_buf, 0, 2);
            enc.setU32Pair(num_splits | kink2.ATTN_DECODE_OUT_F16_BIT, 0, 3);
        } else {
            enc.setBuffer(self.attn_out_buf, 0, 2);
            enc.setU32Pair(num_splits, 0, 3);
        }
        enc.dispatchGroups(NUM_HEADS, 1, rows);
        enc.barrier();
        return;
    }

    if (rows >= 16 and self.use_wmma) {
        if (self.selectAttnPrefillPipe()) |attn_pipe| {
            enc.setPipeline(attn_pipe);
            enc.setBuffer(self.q_f16_buf, 0, 0);
            enc.setBuffer(self.r_f16_buf, 0, 1);
            enc.setRef(k_cache, 2);
            enc.setRef(v_cache, 3);
            enc.setRef(lw.attn_rel_bias, 4);
            enc.setBuffer(self.qgrs_buf, 0, 5);
            if (out_f16) {
                enc.setBuffer(self.x_f16_buf, 0, 6);
                enc.setU32Pair(rows, pos0, 7);
                enc.setU32Pair(ring, swa | kink2.ATTN_PREFILL_OUT_F16_BIT, 8);
            } else {
                enc.setBuffer(self.attn_out_buf, 0, 6);
                enc.setU32Pair(rows, pos0, 7);
                enc.setU32Pair(ring, swa, 8);
            }
            const attn_tile_m: u32 = if (self.cur_cfg.use_attn_bm64 and self.p.attn_prefill_wmma_bm64 != null)
                kink2.ATTN_PREFILL_BM64
            else
                kink2.ATTN_PREFILL_TILE_M;
            enc.dispatchGroups(NUM_HEADS, ceilDiv(rows, attn_tile_m), 1);
            enc.barrier();
            return;
        }
    }

    enc.setPipeline(self.p.attn);
    enc.setBuffer(self.q_f16_buf, 0, 0);
    enc.setBuffer(self.r_f16_buf, 0, 1);
    enc.setRef(k_cache, 2);
    enc.setRef(v_cache, 3);
    enc.setRef(lw.attn_rel_bias, 4);
    enc.setBuffer(self.qgrs_buf, 0, 5);
    enc.setBuffer(self.attn_out_buf, 0, 6);
    enc.setU32Pair(rows, pos0, 7);
    enc.setU32Pair(ring, swa, 8);
    enc.dispatchGroups(NUM_HEADS, rows, 1);
    enc.barrier();
}

pub fn dispatchLoopNormPairF16(self: *const Inkling2Model, enc: *gpu.Encoder, h_ref: BufferRef, msg_w_ref: BufferRef, hm_f16_out: BufferRef, rows: u32) void {
    enc.setPipeline(self.p.loop_norm_pair_f16.?);
    enc.setRef(h_ref, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_ref, 3);
    enc.setRef(hm_f16_out, 4);
    enc.setU32Pair(rows, HIDDEN_SIZE, 5);
    enc.dispatchGroups(2, rows, 1);
}
