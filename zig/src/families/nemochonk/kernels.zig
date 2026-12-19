//! Metal pipeline table and dispatch helpers for exact BF16 + native MXFP4 NemoChonk kernels.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const loader = @import("kernels_load.zig");
const lbf = @import("kernels_lbf11.zig");
pub const Lbf11SampleArgs = lbf.Lbf11SampleArgs;

pub const Ref = abi.Ref;
pub const WideArgs = abi.WideArgs;
pub const NormArgs = abi.NormArgs;
pub const RouteArgs = abi.RouteArgs;
pub const TopkPlanArgs = abi.TopkPlanArgs;
pub const DenseArgs = abi.DenseArgs;
pub const GateDownArgs = abi.GateDownArgs;
pub const ExpertPtrs = abi.ExpertPtrs;
pub const PlanArgs = abi.PlanArgs;
pub const PlanP4Args = abi.PlanP4Args;
pub const XpArgs = abi.XpArgs;
pub const XpSlabArgs = abi.XpSlabArgs;
pub const GdpSeg = abi.GdpSeg;
pub const seg_commit = abi.seg_commit;
pub const GdpArgs = abi.GdpArgs;
pub const GdpState = abi.GdpState;
pub const GdpWeights = abi.GdpWeights;
pub const GdpChunkArgs = abi.GdpChunkArgs;
pub const TreeGdpArgs = abi.TreeGdpArgs;
pub const DsaRow = abi.DsaRow;
pub const DsaArgs = abi.DsaArgs;
pub const DsaTreeArgs = abi.DsaTreeArgs;
pub const TreePickArgs = abi.TreePickArgs;
pub const DenseWeight = abi.DenseWeight;

pub const Kernels = struct {
    embed_wide: mtl.Pipeline,
    embed_single: mtl.Pipeline,
    wide_read_norm: mtl.Pipeline,
    wide_write_read: mtl.Pipeline,
    wide_write: mtl.Pipeline,
    gather_bf16_rows: mtl.Pipeline,
    tree_pick_draft_ids: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    add_rms_norm: mtl.Pipeline,
    layer_norm: mtl.Pipeline,
    p_concat2: mtl.Pipeline,
    mtp_prep: mtl.Pipeline,
    dual_rms_norm: mtl.Pipeline,
    router_topk: mtl.Pipeline,
    router_topk_plan: mtl.Pipeline,
    argmax_f32_part: mtl.Pipeline,
    argmax_f32_join: mtl.Pipeline,
    argmax_f32_join_n: mtl.Pipeline,

    // Exact BF16 uint4 roofline GEMV (r1..r5), gate+down, lmhead+argmax, shortlist top-4, NAX tree & prefill.
    bf16_gemv_bf16: [5]mtl.Pipeline,
    bf16_gemv_f32: [5]mtl.Pipeline,
    bf16_gate_down: [5]mtl.Pipeline,
    bf16_lmhead_argmax: [5]mtl.Pipeline,
    bf16_lmhead_tree: [3]mtl.Pipeline,
    lbf11: lbf.Pipelines,
    bf16_shortlist_top4: [4]mtl.Pipeline,
    bf16_shortlist_top4_reduce: mtl.Pipeline,
    bf16_shortlist_top8_r1: mtl.Pipeline,
    bf16_shortlist_top8_reduce: mtl.Pipeline,
    bf16_u4_tree_bf16: [3]mtl.Pipeline,
    bf16_u4_tree_f32: [3]mtl.Pipeline,
    bf16_u4_gate_down_tree: [3]mtl.Pipeline,
    bf16_nax_tree_bf16: ?mtl.Pipeline = null,
    bf16_nax_tree_f32: ?mtl.Pipeline = null,
    bf16_nax_64_bf16: ?mtl.Pipeline = null,
    bf16_nax_64_f32: ?mtl.Pipeline = null,
    bf16_nax_bf16: ?mtl.Pipeline = null,
    bf16_nax_f32: ?mtl.Pipeline = null,
    bf16_lmh_nax16_argmax: ?mtl.Pipeline = null,

    // Checkpoint native MXFP4 routed experts (Private contiguous slab + Shared fallback).
    xp_w1_r1: mtl.Pipeline,
    xp_w2_r1: mtl.Pipeline,
    xp_w1_r1_slab: mtl.Pipeline,
    xp_w2_r1_slab: mtl.Pipeline,
    xp_combine_norm_r1: mtl.Pipeline,
    route_plan: mtl.Pipeline,
    route_plan_p4: mtl.Pipeline,
    xp_gather_x: mtl.Pipeline,
    xp_w1_rp4: mtl.Pipeline,
    xp_w2_rp4: mtl.Pipeline,
    xp_w1_rp5_slab: mtl.Pipeline,
    xp_w2_rp5_slab: mtl.Pipeline,
    xp_w1_gemv4_slab: mtl.Pipeline,
    xp_w2_gemv2_slab: mtl.Pipeline,
    xp_w1_nax: ?mtl.Pipeline = null,
    xp_w2_nax: ?mtl.Pipeline = null,
    xp_w1_nax_slab: [5]?mtl.Pipeline = .{ null, null, null, null, null },
    xp_w2_nax_slab: [5]?mtl.Pipeline = .{ null, null, null, null, null },
    xp_combine_norm: mtl.Pipeline,

    // 3-Householder Gated Delta Product (decode, chunkwise NAX prefill, speculative tree).
    gdp_dec: mtl.Pipeline,
    gdp_dec4_commit: mtl.Pipeline,
    gdp_onorm_tail: mtl.Pipeline,
    gdp_conv: mtl.Pipeline,
    gdp_state: mtl.Pipeline,
    gdp_onorm: mtl.Pipeline,
    gdp_chunk_qkv: ?mtl.Pipeline = null,
    gdp_chunk_wy: ?mtl.Pipeline = null,
    gdp_chunk_recur_nax: ?mtl.Pipeline = null,
    gdp_tree_conv: mtl.Pipeline,
    gdp_tree_step: mtl.Pipeline,
    gdp_tree_onorm: mtl.Pipeline,
    gdp_tree_commit: mtl.Pipeline,

    // Exact BF16 NoPE DSA Sparse MQA (decode, NAX prefill, speculative tree).
    dsa_kv_ix_write: mtl.Pipeline,
    dsa_ix_scores: mtl.Pipeline,
    dsa_ix_topk: mtl.Pipeline,
    dsa_mqa_direct: mtl.Pipeline,
    dsa_mqa_nax: ?mtl.Pipeline = null,
    dsa_mqa_attend: mtl.Pipeline,
    dsa_mqa_merge: mtl.Pipeline,
    dsa_tree_mqa_split: mtl.Pipeline,
    dsa_tree_mqa_merge: mtl.Pipeline,
    dsa_tree_commit_kv: mtl.Pipeline,
    vis: loader.VisionPipelines,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
        return loader.init(device, lib);
    }

    pub fn deinit(k: *Kernels) void {
        loader.deinit(k);
    }

    fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
        inline for (refs, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
    }

    /// Exact native BF16 dense projection: NAX direct (128x128 / 64x64 / 16x64 tree) or roofline uint4 GEMV.
    pub fn denseWv(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, out_f32: bool, a: DenseArgs, xp_wv: ?Ref) void {
        if (a.rows <= 8 or (a.rows <= 12 and a.N > 12288) or (a.rows <= 16 and (a.N >= 65536 or w.raw_freed))) if (w.lbf11) |lw| {
            k.lbf11.dense(e, x, lw, y, out_f32, a.K, a.N, a.rows, a.x_stride, a.y_stride, a.clamp_scale, xp_wv);
            return;
        };
        k.denseRaw(e, x, w, y, out_f32, a);
    }

    pub fn dense(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, out_f32: bool, a: DenseArgs) void {
        k.denseWv(e, x, w, y, out_f32, a, null);
    }

    fn denseRaw(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, out_f32: bool, a: DenseArgs) void {
        if ((a.K % 64 == 0) and (a.N >= 64)) {
            if (a.rows >= 64) {
                if (if (out_f32) k.bf16_nax_f32 else k.bf16_nax_bf16) |p| {
                    e.setPipeline(p);
                    bind(e, .{ x, w.w, y });
                    e.setValue(a, 3);
                    e.dispatchGroups(mtl.Size.of((a.N + 127) / 128, (a.rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
                    return;
                }
            } else if (a.rows >= 17) {
                if (if (out_f32) k.bf16_nax_64_f32 else k.bf16_nax_64_bf16) |p| {
                    e.setPipeline(p);
                    bind(e, .{ x, w.w, y });
                    e.setValue(a, 3);
                    e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            } else if (a.rows >= 6) {
                if (a.N <= 12288 or a.rows <= 8) {
                    const ti: usize = if (a.rows <= 8) 0 else if (a.rows <= 12) 1 else 2;
                    e.setPipeline(if (out_f32) k.bf16_u4_tree_f32[ti] else k.bf16_u4_tree_bf16[ti]);
                    bind(e, .{ x, w.w, y });
                    e.setValue(a, 3);
                    e.dispatchGroups(mtl.Size.of((a.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
                if (if (out_f32) k.bf16_nax_tree_f32 else k.bf16_nax_tree_bf16) |p| {
                    e.setPipeline(p);
                    bind(e, .{ x, w.w, y });
                    e.setValue(a, 3);
                    e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            }
        }
        const rb: usize = if (a.rows <= 1) 0 else @min(a.rows, 5) - 1;
        e.setPipeline(if (out_f32) k.bf16_gemv_f32[rb] else k.bf16_gemv_bf16[rb]);
        bind(e, .{ x, w.w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// Fused exact BF16 router gate (F32) + down_proj (BF16) in 1 dispatch for decode (rows <= 5).
    pub fn gateDown(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y_gate: Ref, y_down: Ref, a: GateDownArgs) void {
        if (a.rows <= 16) if (w.lbf11) |lw| {
            k.lbf11.gateDown(e, x, lw, y_gate, y_down, a.K, a.N_gate, a.N_down, a.rows);
            return;
        };
        if (a.rows >= 6 and a.rows <= 16) {
            const ti: usize = if (a.rows <= 8) 0 else if (a.rows <= 12) 1 else 2;
            e.setPipeline(k.bf16_u4_gate_down_tree[ti]);
            bind(e, .{ x, w.w, y_gate, y_down });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((a.N_gate + a.N_down + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const rb: usize = if (a.rows <= 1) 0 else @min(a.rows, 5) - 1;
        e.setPipeline(k.bf16_gate_down[rb]);
        bind(e, .{ x, w.w, y_gate, y_down });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.N_gate + a.N_down + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn embedWide(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, tok_emb: Ref, streams: Ref, rows: u32, D: u32) void {
        e.setPipeline(k.embed_wide);
        bind(e, .{ ids, tok_emb, streams });
        e.setValue(D, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn embedSingle(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, tok_emb: Ref, out: Ref, rows: u32, D: u32) void {
        e.setPipeline(k.embed_single);
        bind(e, .{ ids, tok_emb, out });
        e.setValue(D, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn wideReadNorm(k: *const Kernels, e: mtl.ComputeEncoder, streams: Ref, rl1: Ref, nw1: Ref, out1: Ref, rl2: ?Ref, nw2: ?Ref, out2: ?Ref, args: WideArgs) void {
        var a = args;
        a.has_read2 = @intFromBool(rl2 != null);
        e.setPipeline(k.wide_read_norm);
        bind(e, .{ streams, rl1, nw1, out1, rl2 orelse rl1, nw2 orelse nw1, out2 orelse out1 });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn wideWriteRead(k: *const Kernels, e: mtl.ComputeEncoder, streams: Ref, upd: Ref, extra: ?Ref, wl: Ref, ret: Ref, rl1: Ref, nw1: Ref, out1: Ref, rl2: ?Ref, nw2: ?Ref, out2: ?Ref, args: WideArgs) void {
        var a = args;
        a.has_extra = @intFromBool(extra != null);
        a.has_read2 = @intFromBool(rl2 != null);
        e.setPipeline(k.wide_write_read);
        bind(e, .{ streams, upd, extra orelse upd, wl, ret, rl1, nw1, out1, rl2 orelse rl1, nw2 orelse nw1, out2 orelse out1 });
        e.setValue(a, 11);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn wideWrite(k: *const Kernels, e: mtl.ComputeEncoder, streams: Ref, upd: Ref, extra: ?Ref, wl: Ref, ret: Ref, args: WideArgs) void {
        var a = args;
        a.has_extra = @intFromBool(extra != null);
        e.setPipeline(k.wide_write);
        bind(e, .{ streams, upd, extra orelse upd, wl, ret });
        e.setValue(a, 5);
        e.dispatchThreads(mtl.Size.of(a.D, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: u32, a: NormArgs) void {
        e.setPipeline(k.rms_norm);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, res: Ref, upd: Ref, extra: ?Ref, w: Ref, y: Ref, args: WideArgs) void {
        var a = args;
        a.has_extra = @intFromBool(extra != null);
        e.setPipeline(k.add_rms_norm);
        bind(e, .{ res, upd, extra orelse upd, w, y });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn layerNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, a: NormArgs) void {
        e.setPipeline(k.layer_norm);
        bind(e, .{ x, w, b, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn concat2(k: *const Kernels, e: mtl.ComputeEncoder, a_in: Ref, b_in: Ref, out: Ref, rows: u32, D: u32) void {
        e.setPipeline(k.p_concat2);
        bind(e, .{ a_in, b_in, out });
        e.setValue(D, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mtpPrep(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, tok_emb: Ref, h_in: Ref, norm_e: Ref, norm_h: Ref, cat_out: Ref, rows: u32, a: NormArgs) void {
        e.setPipeline(k.mtp_prep);
        bind(e, .{ ids, tok_emb, h_in, norm_e, norm_h, cat_out });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dualRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w1: Ref, y1: Ref, w2: Ref, y2: Ref, rows: u32, a: NormArgs) void {
        e.setPipeline(k.dual_rms_norm);
        bind(e, .{ x, w1, y1, w2, y2 });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routeTopk(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, tids: Ref, tw: Ref, rows: u32, a: RouteArgs) void {
        e.setPipeline(k.router_topk);
        bind(e, .{ logits, bias, tids, tw });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routeTopkPlan(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, tids: Ref, tw: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, tiles: Ref, ind: Ref, a: TopkPlanArgs) void {
        e.setPipeline(k.router_topk_plan);
        bind(e, .{ logits, bias, tids, tw, slots, nslots, pairs, where, tiles, ind });
        e.setValue(a, 10);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
    }

    pub fn argmaxF32(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, parts: Ref, out: Ref, rows: u32, V: u32) void {
        e.setPipeline(k.argmax_f32_part);
        bind(e, .{ logits, parts });
        e.setValue(V, 2);
        e.dispatchGroups(mtl.Size.of(128, rows, 1), mtl.Size.of(256, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.argmax_f32_join);
        bind(e, .{ parts, out });
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// Fused exact BF16 LMHead + Argmax for 1..16 rows (ZERO FP32 logits buffer write/read!).
    pub fn lmheadSampleWv(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32, xp_wv: ?Ref, sa: Lbf11SampleArgs) void {
        if (rows <= 16) if (w.lbf11) |lw| {
            k.lbf11.lmheadArgmax(e, k.argmax_f32_join_n, x, lw, parts, out, rows, K, V, xp_wv, sa);
            return;
        };
        k.lmheadArgmaxRaw(e, x, w, parts, out, rows, K, V);
    }

    pub fn lmheadArgmaxWv(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32, xp_wv: ?Ref) void {
        k.lmheadSampleWv(e, x, w, parts, out, rows, K, V, xp_wv, .{});
    }

    pub fn lmheadArgmax(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32) void {
        k.lmheadArgmaxWv(e, x, w, parts, out, rows, K, V, null);
    }

    fn lmheadArgmaxRaw(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32) void {
        const a = DenseArgs{ .K = K, .N = V, .rows = rows, .x_stride = K, .y_stride = V };
        var nparts: u32 = if (V >= 131072) 2048 else 1024;
        if (rows >= 6 and rows <= 16) {
            const ti: usize = if (rows <= 8) 0 else if (rows <= 12) 1 else 2;
            nparts = 4096;
            e.setPipeline(k.bf16_lmhead_tree[ti]);
            bind(e, .{ x, w.w, parts });
            e.setValue(a, 3);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(k.argmax_f32_join_n);
            bind(e, .{ parts, out });
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        const rb: usize = if (rows <= 1) 0 else @min(rows, 5) - 1;
        e.setPipeline(k.bf16_lmhead_argmax[rb]);
        bind(e, .{ x, w.w, parts });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.argmax_f32_join_n);
        bind(e, .{ parts, out });
        e.setValue(nparts, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn lmheadArgmaxR1(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, K: u32, V: u32) void {
        k.lmheadArgmax(e, x, w, parts, out, 1, K, V);
    }

    /// Exact BF16 draft-head shortlist Top-4 (ids, softmax probs) for 1..4 parent rows in ONE 2-stage pass.
    pub fn shortlistTop4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, rows: u32, K: u32, V_short: u32) void {
        const a = DenseArgs{ .K = K, .N = V_short, .rows = rows, .x_stride = K, .y_stride = V_short };
        const ntg: u32 = 512;
        const rb: usize = if (rows <= 1) 0 else @min(rows, 4) - 1;
        e.setPipeline(k.bf16_shortlist_top4[rb]);
        bind(e, .{ x, w.w, p_vals, p_ids, p_lse });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.bf16_shortlist_top4_reduce);
        bind(e, .{ p_vals, p_ids, p_lse, out_ids, out_probs });
        e.setValue(ntg, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn shortlistTop8R1(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, K: u32, V_short: u32) void {
        const a = DenseArgs{ .K = K, .N = V_short, .rows = 1, .x_stride = K, .y_stride = V_short };
        const ntg: u32 = 512;
        e.setPipeline(k.bf16_shortlist_top8_r1);
        bind(e, .{ x, w.w, p_vals, p_ids, p_lse });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.bf16_shortlist_top8_reduce);
        bind(e, .{ p_vals, p_ids, p_lse, out_ids, out_probs });
        e.setValue(ntg, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn shortlistTop6(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, rows: u32, K: u32, V_short: u32) void {
        if (w.lbf11) |lw| {
            k.lbf11.shortlistTop6(e, x, lw, p_vals, p_ids, p_lse, out_ids, out_probs, rows, K, V_short);
            return;
        }
        if (rows <= 1) {
            k.shortlistTop8R1(e, x, w, p_vals, p_ids, p_lse, out_ids, out_probs, K, V_short);
        } else {
            k.shortlistTop4(e, x, w, p_vals, p_ids, p_lse, out_ids, out_probs, rows, K, V_short);
        }
    }

    pub fn gdpRound(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, gb: Ref, u_buf: Ref, o_norm: Ref, y: Ref, segs: Ref, nseg: u32, rows: u32, st: GdpState, w: GdpWeights, a: GdpArgs) void {
        e.setPipeline(k.gdp_conv);
        bind(e, .{ qkvg, gb, segs });
        e.setValue(st, 3);
        e.setValue(w, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.h_num, nseg, 1), mtl.Size.of(256, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_state);
        bind(e, .{ qkvg, gb, u_buf, segs });
        e.setValue(st, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.h_num, 64, nseg), mtl.Size.of(32, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_onorm);
        bind(e, .{ u_buf, o_norm, y });
        e.setValue(a.eps, 3);
        e.dispatchGroups(mtl.Size.of(a.h_num, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn gdpChunkNax(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, scr: Ref, u_buf: Ref, o_norm: Ref, y: Ref, st: GdpState, w: GdpWeights, ca: GdpChunkArgs) void {
        e.setPipeline(k.gdp_chunk_qkv.?);
        bind(e, .{ qkvg, scr });
        e.setValue(st, 2);
        e.setValue(w, 3);
        e.setValue(ca, 4);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_chunk_wy.?);
        e.setBuffer(scr.buf, scr.off, 0);
        e.setValue(ca, 1);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_chunk_recur_nax.?);
        bind(e, .{ qkvg, scr, u_buf });
        e.setValue(st, 3);
        e.setValue(ca, 4);
        e.dispatchGroups(mtl.Size.of(2, ca.h_num, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_onorm);
        bind(e, .{ u_buf, o_norm, y });
        e.setValue(ca.eps, 3);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn gdpDec(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, y: Ref, segs: Ref, nseg: u32, st: GdpState, w: GdpWeights, a: GdpArgs) void {
        e.setPipeline(k.gdp_dec);
        bind(e, .{ qkvg, y, segs });
        e.setValue(st, 3);
        e.setValue(w, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.h_num, nseg, 1), mtl.Size.of(512, 1, 1));
    }

    pub fn gdpDec4Commit(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, u_buf: Ref, o_norm: Ref, y: Ref, segs: Ref, st: GdpState, w: GdpWeights, a: GdpArgs) void {
        e.setPipeline(k.gdp_dec4_commit);
        bind(e, .{ qkvg, u_buf, segs });
        e.setValue(st, 3);
        e.setValue(w, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.gdp_onorm_tail);
        bind(e, .{ qkvg, u_buf, o_norm, y, segs });
        e.setValue(st, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn dsaKvIxWrite(k: *const Kernels, e: mtl.ComputeEncoder, qkv: Ref, kv: Ref, ln_w: Ref, ln_b: Ref, ix: Ref, mrows: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_kv_ix_write);
        bind(e, .{ qkv, kv, ln_w, ln_b, ix, mrows });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaIxScores(k: *const Kernels, e: mtl.ComputeEncoder, q_ix: Ref, w_ix: Ref, ix: Ref, mrows: Ref, scores: Ref, active_len: u32, a: DsaArgs) void {
        e.setPipeline(k.dsa_ix_scores);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 31) / 32, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn dsaIxTopk(k: *const Kernels, e: mtl.ComputeEncoder, scores: Ref, mrows: Ref, topk_idx: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_ix_topk);
        bind(e, .{ scores, mrows, topk_idx });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaMqaDirect(k: *const Kernels, e: mtl.ComputeEncoder, qkv: Ref, kv: Ref, mrows: Ref, topk_idx: Ref, out: Ref, a: DsaArgs) void {
        if (a.rows >= 32) if (k.dsa_mqa_nax) |p| {
            e.setPipeline(p);
            bind(e, .{ qkv, kv, mrows, topk_idx, out });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((a.rows + 1) / 2, (a.n_heads + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        e.setPipeline(k.dsa_mqa_direct);
        bind(e, .{ qkv, kv, mrows, topk_idx, out });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.rows, (a.n_heads + 15) / 16, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaMqaAttend(k: *const Kernels, e: mtl.ComputeEncoder, qkv: Ref, kv: Ref, mrows: Ref, topk_idx: Ref, partial: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_mqa_attend);
        bind(e, .{ qkv, kv, mrows, topk_idx, partial });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.splits, a.rows, (a.n_heads + 15) / 16), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaMqaMerge(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, out: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_mqa_merge);
        bind(e, .{ partial, out });
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.n_heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn gatherBf16Rows(k: *const Kernels, e: mtl.ComputeEncoder, src: Ref, ids: Ref, dst: Ref, rows: u32, K: u32) void {
        e.setPipeline(k.gather_bf16_rows);
        bind(e, .{ src, ids, dst });
        e.setValue(K, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn treePickDraftIds(k: *const Kernels, e: mtl.ComputeEncoder, short_ids: Ref, short_probs: Ref, lut: Ref, held_gpu: Ref, next_ids: Ref, alt_ids: Ref, alt_probs: Ref, a: TreePickArgs) void {
        e.setPipeline(k.tree_pick_draft_ids);
        bind(e, .{ short_ids, short_probs, lut, held_gpu, next_ids, alt_ids, alt_probs });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
    }

    pub fn gdpTreeConv(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, parents: Ref, t_qk: Ref, t_v: Ref, t_gb: Ref, conv_tree: Ref, st: GdpState, w: GdpWeights, a: TreeGdpArgs) void {
        e.setPipeline(k.gdp_tree_conv);
        bind(e, .{ qkvg, parents, t_qk, t_v, t_gb, conv_tree });
        e.setValue(st, 6);
        e.setValue(w, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.h_num, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn gdpTreeStep(k: *const Kernels, e: mtl.ComputeEncoder, t_qk: Ref, t_v: Ref, t_gb: Ref, qkvg: Ref, parents: Ref, s_comm: Ref, s_tree: Ref, gdp_u: Ref, a: TreeGdpArgs) void {
        e.setPipeline(k.gdp_tree_step);
        bind(e, .{ t_qk, t_v, t_gb, qkvg, parents, s_comm, s_tree, gdp_u });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.h_num, 64, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn gdpTreeOnorm(k: *const Kernels, e: mtl.ComputeEncoder, gdp_u: Ref, o_norm: Ref, y: Ref, a: TreeGdpArgs) void {
        e.setPipeline(k.gdp_tree_onorm);
        bind(e, .{ gdp_u, o_norm, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.h_num, a.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn gdpTreeCommit(k: *const Kernels, e: mtl.ComputeEncoder, s_tree: Ref, conv_tree: Ref, st: GdpState, a: TreeGdpArgs) void {
        e.setPipeline(k.gdp_tree_commit);
        bind(e, .{ s_tree, conv_tree });
        e.setValue(st, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.h_num, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaTreeMqaSplit(k: *const Kernels, e: mtl.ComputeEncoder, qkv: Ref, kv_cache: Ref, topk_idx: Ref, anc_mask: Ref, partial: Ref, a: DsaTreeArgs) void {
        e.setPipeline(k.dsa_tree_mqa_split);
        bind(e, .{ qkv, kv_cache, topk_idx, anc_mask, partial });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.splits, a.rows, (a.n_heads + 15) / 16), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaTreeMqaMerge(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, out: Ref, a: DsaTreeArgs) void {
        e.setPipeline(k.dsa_tree_mqa_merge);
        bind(e, .{ partial, out });
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.n_heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dsaTreeCommitKv(k: *const Kernels, e: mtl.ComputeEncoder, qkv: Ref, accept_ids: Ref, kv_cache: Ref, ix_ln_w: Ref, ix_ln_b: Ref, ix_cache: Ref, a: DsaTreeArgs) void {
        e.setPipeline(k.dsa_tree_commit_kv);
        bind(e, .{ qkv, accept_ids, kv_cache, ix_ln_w, ix_ln_b, ix_cache });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n_accept, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
