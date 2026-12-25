//! Per-layer KDA, MLA (+ Ling-3.3 CSA indexer), Dense, and lossless BF16/FP8 MoE encoders.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const Layer = @import("native_graph.zig").Layer;
const Linear = @import("native_graph.zig").Linear;
const State = @import("native_state.zig").State;
const Scratch = @import("native_scratch.zig").Scratch;
const Ref = kernels.Ref;

pub fn linearProjRows(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, in: Ref, w: Linear, out: Ref, rows_n: u32, K: u32, N: u32, x_stride: u32, y_stride: u32, f32_out: bool) void {
    if (rows_n <= 16 and (K & 255) == 0 and g.row_major_bf16) {
        k.bf16RowProj(e, in, .{ .buf = w.bf16 }, out, f32_out, .{ .rows = rows_n, .n = N, .k = K, .ldx = x_stride, .ldy = y_stride, .col_off = 0 });
        return;
    }
    if (g.row_major_bf16 and k.bf16_nax != null and x_stride == K) {
        k.bf16NaxGemm(e, in, .{ .buf = w.bf16 }, out, f32_out, .{ .rows = rows_n, .n = N, .k = K, .ldy = y_stride });
        return;
    }
    k.rows(e, in, .{ .buf = w.bf16 }, out, sc.ref("part"), f32_out, .{ .K = K, .N = N, .rows = rows_n, .x_stride = x_stride, .y_stride = y_stride });
}

fn encodeMlaAttention(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, a: *const @import("native_graph.zig").MlaWeights, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, angles_ref: Ref) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");
    const qw = c.mla_heads * c.qkDim();
    const ow = c.mla_heads * c.v_dim;
    const kv_w = c.kv_lora + c.rope_dim;
    const ma = kernels.MlaArgs{
        .cache = mla_cache_addr,
        .slot_keys = st.limits.max_ctx,
        .heads = c.mla_heads,
        .head0 = 0,
        .rows = rows_n,
        .q_stride = qw,
        .kv_stride = kv_w,
        .gate_stride = ow,
        .out_stride = ow,
        .eps = c.eps,
        .scale = sc.mlaScale(c),
    };
    const has_idx = a.indexer != null and st.csaArena(li) != null;
    const sparse_thresh: u32 = if (has_idx) (c.indexBudget() + 1) * c.index_compress_ratio else 0;
    const need_sparse = has_idx and (sc.max_pos + 1 >= sparse_thresh);
    const all_sparse = has_idx and (sc.min_pos + 1 >= sparse_thresh);
    const csa_a: kernels.CsaArgs = if (has_idx) blk: {
        const ca = st.csaArena(li).?;
        break :blk .{
            .mla_cache = mla_cache_addr,
            .idx_k_cache = ca.idx_k_cache.gpuAddress(),
            .idx_raw_k = ca.idx_raw_k.gpuAddress(),
            .idx_raw_g = ca.idx_raw_g.gpuAddress(),
            .idx_raw_cs = ca.idx_raw_cs.gpuAddress(),
            .slot_keys = st.limits.max_ctx,
            .max_blocks = st.max_blocks,
            .rows = rows_n,
            .ratio = c.index_compress_ratio,
            .budget = c.indexBudget(),
            .idx_heads = c.index_n_heads,
            .idx_dim = c.index_head_dim,
            .heads = c.mla_heads,
            .q_stride = qw,
            .max_scored_blocks = 0,
            .k_norm_layernorm = @intFromBool(c.index_k_norm_layernorm),
            .weighted_pooling = @intFromBool(c.index_weighted_pooling),
            .k_norm_eps = c.index_k_norm_eps,
            .mla_scale = sc.mlaScale(c),
        };
    } else undefined;

    if (c.q_lora > 0) {
        linearProjRows(k, g, sc, e, xin, a.qa.?, sc.ref("qa"), rows_n, H, c.q_lora, H, c.q_lora, false);
        linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
        if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
        if (has_idx) {
            const idx = &a.indexer.?;
            linearProjRows(k, g, sc, e, xin, idx.wk, sc.ref("csa_wk"), rows_n, H, c.index_head_dim, H, c.index_head_dim, false);
            if (idx.wk_gate) |wkg| linearProjRows(k, g, sc, e, xin, wkg, sc.ref("csa_wkg"), rows_n, H, c.index_head_dim, H, c.index_head_dim, false);
            if (need_sparse) linearProjRows(k, g, sc, e, xin, idx.weights_proj, sc.ref("csa_w"), rows_n, H, c.index_n_heads, H, c.index_n_heads, false);
        }
        e.barrier();
        k.rmsNorm(e, sc.ref("qa"), .{ .buf = a.qa_norm.? }, sc.ref("qan"), rows_n, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
        k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
        if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
        if (has_idx) {
            const idx = &a.indexer.?;
            k.csaUpdateKeys(e, sc.ref("csa_wk"), sc.ref("csa_wkg"), .{ .buf = idx.wk_gate_ape }, .{ .buf = idx.k_norm_w }, .{ .buf = idx.k_norm_b }, mrows_ref, sc.ref("csa_segs"), angles_ref, nseg, csa_a);
        }
        e.barrier();
        linearProjRows(k, g, sc, e, sc.ref("qan"), a.qb, sc.ref("q"), rows_n, c.q_lora, qw, c.q_lora, qw, false);
        k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
        if (need_sparse) {
            const idx = &a.indexer.?;
            linearProjRows(k, g, sc, e, sc.ref("qan"), idx.wq_b, sc.ref("csa_q"), rows_n, c.q_lora, c.index_n_heads * c.index_head_dim, c.q_lora, c.index_n_heads * c.index_head_dim, false);
        }
        e.barrier();
    } else {
        linearProjRows(k, g, sc, e, xin, a.qb, sc.ref("q"), rows_n, H, qw, H, qw, false);
        linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
        if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
        if (has_idx) {
            const idx = &a.indexer.?;
            linearProjRows(k, g, sc, e, xin, idx.wk, sc.ref("csa_wk"), rows_n, H, c.index_head_dim, H, c.index_head_dim, false);
            if (idx.wk_gate) |wkg| linearProjRows(k, g, sc, e, xin, wkg, sc.ref("csa_wkg"), rows_n, H, c.index_head_dim, H, c.index_head_dim, false);
            if (need_sparse) {
                linearProjRows(k, g, sc, e, xin, idx.weights_proj, sc.ref("csa_w"), rows_n, H, c.index_n_heads, H, c.index_n_heads, false);
                linearProjRows(k, g, sc, e, xin, idx.wq_b, sc.ref("csa_q"), rows_n, H, c.index_n_heads * c.index_head_dim, H, c.index_n_heads * c.index_head_dim, false);
            }
        }
        e.barrier();
        k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
        if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
        if (has_idx) {
            const idx = &a.indexer.?;
            k.csaUpdateKeys(e, sc.ref("csa_wk"), sc.ref("csa_wkg"), .{ .buf = idx.wk_gate_ape }, .{ .buf = idx.k_norm_w }, .{ .buf = idx.k_norm_b }, mrows_ref, sc.ref("csa_segs"), angles_ref, nseg, csa_a);
        }
        e.barrier();
        k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
        e.barrier();
    }

    if (k.mla_qlat_nax != null) {
        k.mlaQlatNax(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
    } else {
        k.mlaQlat(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
    }
    k.mlaRopeQ(e, sc.ref("q"), angles_ref, ma);
    if (need_sparse) k.csaRopeQ(e, sc.ref("csa_q"), angles_ref, csa_a);
    e.barrier();

    if (need_sparse and !all_sparse and rows_n <= 16) {
        // Split straddling verify batches at the CSA threshold so dense and sparse rows stay bit-invariant.
        const max_scored: u32 = ((sc.max_pos + 1) / c.index_compress_ratio + 3) / 4 * 4;
        var r0: u32 = 0;
        while (r0 < rows_n) {
            const is_sp = (sc.row_pos[r0] + 1 >= sparse_thresh);
            var r1: u32 = r0 + 1;
            while (r1 < rows_n and (sc.row_pos[r1] + 1 >= sparse_thresh) == is_sp) : (r1 += 1) {}
            const rc: u32 = r1 - r0;
            const q_sub = sc.ref("q").at(@as(usize, r0) * qw * 2);
            const qlat_sub = sc.ref("qlat").at(@as(usize, r0) * c.mla_heads * c.kv_lora * 4);
            const mr_sub = mrows_ref.at(@as(usize, r0) * @sizeOf(kernels.MlaRow));
            const olat_sub = sc.ref("olat").at(@as(usize, r0) * c.mla_heads * c.kv_lora * 4);
            if (is_sp) {
                var sub = csa_a;
                sub.rows = rc;
                sub.max_scored_blocks = max_scored;
                k.csaScore(e, sc.ref("csa_q").at(@as(usize, r0) * c.index_n_heads * c.index_head_dim * 2), sc.ref("csa_w").at(@as(usize, r0) * c.index_n_heads * 2), mr_sub, sc.ref("csa_scores"), sub);
                e.barrier();
                k.csaTopk(e, sc.ref("csa_scores"), mr_sub, sc.ref("csa_top_blocks").at(@as(usize, r0) * c.indexBudget() * 4), sc.ref("csa_top_counts").at(@as(usize, r0) * 4), sub);
                e.barrier();
                k.mlaSparseAttend(e, q_sub, qlat_sub, mr_sub, sc.ref("csa_top_blocks").at(@as(usize, r0) * c.indexBudget() * 4), sc.ref("csa_top_counts").at(@as(usize, r0) * 4), olat_sub, sub);
                e.barrier();
            } else {
                var sub_ma = ma;
                sub_ma.rows = rc;
                if (k.mla_decode_nax_v2 != null and k.mla_qpack_dec != null and k.mla_merge_v2 != null) {
                    k.mlaDecodeNaxV2(e, q_sub, qlat_sub, sc.ref("work_sc"), mr_sub, sc.ref("partial"), olat_sub, sub_ma, kernels.mla_splits_v2);
                    e.barrier();
                } else {
                    if (k.mla_decode_nax != null) k.mlaDecodeNax(e, q_sub, qlat_sub, mr_sub, sc.ref("partial"), sub_ma) else k.mlaAttend(e, q_sub, qlat_sub, mr_sub, sc.ref("partial"), sub_ma);
                    e.barrier();
                    k.mlaMerge(e, sc.ref("partial"), mr_sub, olat_sub, sub_ma);
                    e.barrier();
                }
            }
            r0 = r1;
        }
    } else if (need_sparse) {
        const max_scored: u32 = ((sc.max_pos + 1) / c.index_compress_ratio + 3) / 4 * 4;
        const chunk_r: u32 = @max(@as(u32, 1), @min(rows_n, sc.csa_scores_floats / @max(max_scored, 1)));
        var r0: u32 = 0;
        while (r0 < rows_n) : (r0 += chunk_r) {
            const rc = @min(chunk_r, rows_n - r0);
            var sub = csa_a;
            sub.rows = rc;
            sub.max_scored_blocks = max_scored;
            k.csaScore(e, sc.ref("csa_q").at(@as(usize, r0) * c.index_n_heads * c.index_head_dim * 2), sc.ref("csa_w").at(@as(usize, r0) * c.index_n_heads * 2), mrows_ref.at(@as(usize, r0) * @sizeOf(kernels.MlaRow)), sc.ref("csa_scores"), sub);
            e.barrier();
            k.csaTopk(e, sc.ref("csa_scores"), mrows_ref.at(@as(usize, r0) * @sizeOf(kernels.MlaRow)), sc.ref("csa_top_blocks").at(@as(usize, r0) * c.indexBudget() * 4), sc.ref("csa_top_counts").at(@as(usize, r0) * 4), sub);
            e.barrier();
        }
        k.mlaSparseAttend(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("csa_top_blocks"), sc.ref("csa_top_counts"), sc.ref("olat"), csa_a);
        e.barrier();
    } else if (k.mla_nax_v2 != null and k.mla_qpack_nax != null and nseg == 1 and rows_n > 16) {
        k.mlaAttendNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("work_sc"), mrows_ref, sc.ref("olat"), ma);
        e.barrier();
    } else if (k.mla_nax != null and nseg == 1 and rows_n > 16) {
        k.mlaAttendNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("olat"), ma);
        e.barrier();
    } else if (k.mla_decode_nax_v2 != null and k.mla_qpack_dec != null and k.mla_merge_v2 != null) {
        const n_splits: u32 = if (rows_n <= 64) kernels.mla_splits_v2 else kernels.mla_splits;
        k.mlaDecodeNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("work_sc"), mrows_ref, sc.ref("partial"), sc.ref("olat"), ma, n_splits);
        e.barrier();
    } else {
        if (k.mla_decode_nax != null) k.mlaDecodeNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma) else k.mlaAttend(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma);
        e.barrier();
        k.mlaMerge(e, sc.ref("partial"), mrows_ref, sc.ref("olat"), ma);
        e.barrier();
    }

    if (k.mla_uv_nax != null and rows_n > 16) {
        k.mlaUvNax(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
    } else if (k.mla_uv_nax_ks4 != null and rows_n <= 16) {
        k.mlaUvNaxKs4(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
    } else {
        k.mlaUv(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
    }
    e.barrier();
    linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, ow, H, ow, H, false);
    e.barrier();
}

pub fn encodeLayerPreMoe(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, angles_ref: Ref) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");

    switch (w.attn) {
        .kda => |*a| {
            const W = c.kda_heads * c.kda_dim;
            linearProjRows(k, g, sc, e, xin, a.qkv, sc.ref("proj"), rows_n, H, 3 * W, H, 3 * W, false);
            linearProjRows(k, g, sc, e, xin, a.f, sc.ref("f"), rows_n, H, W, H, W, false);
            linearProjRows(k, g, sc, e, xin, a.b, sc.ref("braw"), rows_n, H, c.kda_heads, H, c.kda_heads, false);
            linearProjRows(k, g, sc, e, xin, a.g, sc.ref("g2"), rows_n, H, W, H, W, false);
            e.barrier();
            const kda_a = kernels.KdaArgs{ .heads = c.kda_heads, .head0 = 0, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = st.limits.log_rows, .lower_bound = c.lower_bound, .eps = c.eps };
            if (sc.kda_fast_prefill) {
                if (rows_n >= 64 and k.kda_chunk_prep != null and k.kda_chunk_wy != null and k.kda_chunk_recur != null) {
                    k.kdaPrefillChunkNax(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.work_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                } else {
                    k.kdaPrefill(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.work_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                }
            } else {
                k.kdaDecodeVsplit(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.work_sc, rows_n, nseg, st.kdaState(li), a.ptrs, kda_a);
            }
            e.barrier();
            linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, W, H, W, H, false);
            e.barrier();
        },
        .mla => |*a| encodeMlaAttention(k, g, sc, st, e, li, a, mla_cache_addr, rows_n, nseg, mrows_ref, angles_ref),
    }

    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = w.post_norm }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    if (w.mlp == .moe) {
        const m = &w.mlp.moe;
        const lim = c.layerLimits(li);
        const fused_sh = g.row_major_bf16 and k.bf16_nax != null and rows_n > 16 and m.shared != null;
        linearProjRows(k, g, sc, e, xin, m.router, sc.ref("rlogits"), rows_n, H, c.experts, H, c.experts, true);
        if (m.shared) |sh| {
            if (fused_sh) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, sc.ref("dact"), .{ .rows = rows_n, .n = c.shared_inter, .k = H, .ldy = c.shared_inter, .limit = lim.shared });
            } else {
                linearProjRows(k, g, sc, e, xin, sh.gate, sc.ref("dgate"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
                linearProjRows(k, g, sc, e, xin, sh.up, sc.ref("dup"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
            }
        }
        e.barrier();
        const bias_ref: Ref = .{ .buf = m.bias orelse g.zero_bias };
        k.routeLing(e, sc.ref("rlogits"), bias_ref, sc.ref("tids"), sc.ref("tw"), .{ .rows = @intCast(rows_n), .ne = @intCast(c.experts), .topk = @intCast(c.topk), .ng = @intCast(c.n_group), .keep = @intCast(c.topk_group), .scale = c.routed_scale });
        if (m.shared != null and !fused_sh) k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.shared_inter, lim.shared);
        e.barrier();
    }
}

pub fn encodeLayerLocalMoe(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, li: u32, w: *const Layer, rows_n: u32) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");
    const lim = c.layerLimits(li);
    const nax_gu_ok = g.row_major_bf16 and k.bf16_nax != null and rows_n > 16;

    switch (w.mlp) {
        .dense => |*d| {
            if (nax_gu_ok) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, sc.ref("dact"), .{ .rows = rows_n, .n = c.dense_inter, .k = H, .ldy = c.dense_inter, .limit = lim.dense });
                e.barrier();
            } else {
                linearProjRows(k, g, sc, e, xin, d.gate, sc.ref("dgate"), rows_n, H, c.dense_inter, H, c.dense_inter, false);
                linearProjRows(k, g, sc, e, xin, d.up, sc.ref("dup"), rows_n, H, c.dense_inter, H, c.dense_inter, false);
                e.barrier();
                k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.dense_inter, lim.dense);
                e.barrier();
            }
            linearProjRows(k, g, sc, e, sc.ref("dact"), d.down, sc.ref("delta"), rows_n, c.dense_inter, H, c.dense_inter, H, false);
            e.barrier();
        },
        .moe => |*m| {
            if (m.shared) |sh| {
                linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                e.barrier();
            }
            switch (m.routed) {
                .bf16 => |bf| {
                    e.useResource(bf.slab, mtl.ResourceUsage.read);
                    k.bf16Moe(e, xin, .{ .buf = bf.desc }, sc.ref("tids"), sc.ref("tw"), sc.ref("bf16_act"), sc.ref("sh"), sc.ref("delta"), .{
                        .rows = rows_n,
                        .hidden = H,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .top_k = c.topk,
                        .has_shared = @intFromBool(m.shared != null),
                        .limit = lim.routed,
                    });
                },
                .fp8 => |fp8| {
                    k.fp8Moe(e, xin, fp8.slab, .{ .buf = fp8.desc }, sc.ref("tids"), sc.ref("tw"), sc.ref("bf16_act"), sc.ref("sh"), sc.ref("delta"), sc.fp8ScratchRows(c, rows_n), .{
                        .rows = rows_n,
                        .hidden = H,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .expert_lo = fp8.expert_lo,
                        .expert_hi = fp8.expert_hi,
                        .top_k = c.topk,
                        .has_shared = @intFromBool(m.shared != null),
                        .limit = lim.routed,
                    });
                },
            }
            e.barrier();
        },
    }
}

pub fn encodeLayer(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, next_in_norm: ?mtl.Buffer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, angles_ref: Ref) void {
    encodeLayerPreMoe(k, g, sc, st, e, li, w, mla_cache_addr, rows_n, nseg, mrows_ref, angles_ref);
    encodeLayerLocalMoe(k, g, sc, e, li, w, rows_n);
    if (next_in_norm) |next_w| {
        const H = g.c.hidden;
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = next_w }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = g.c.eps });
        e.barrier();
    }
}
