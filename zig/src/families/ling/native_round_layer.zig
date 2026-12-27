//! Row-invariant per-layer KDA, exact FP32 MLA (+ Ling-3.3 CSA), Dense, and BF16, FP8 and TFQ6 MoE encoders.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const Layer = @import("native_graph.zig").Layer;
const Linear = @import("native_graph.zig").Linear;
const State = @import("native_state.zig").State;
const Scratch = @import("native_scratch.zig").Scratch;
const DenseWeights = @import("native_graph.zig").DenseWeights;
const MoeWeights = @import("native_graph.zig").MoeWeights;
const tfq6_kernels = @import("native_kernels_tfq6.zig");
const tfq6 = @import("native_tfq6.zig");
const Ref = kernels.Ref;

pub const SparseRun = struct { start: u32, count: u32, is_sparse: bool };

/// Next contiguous run of rows with uniform dense/sparse eligibility at `sparse_thresh`.
pub fn nextSparseRun(mr: []const kernels.MlaRow, from: u32, sparse_thresh: u32) SparseRun {
    const is_sp = mr[from].pos + 1 >= sparse_thresh;
    var end: u32 = from + 1;
    while (end < mr.len and (mr[end].pos + 1 >= sparse_thresh) == is_sp) : (end += 1) {}
    return .{ .start = from, .count = end - from, .is_sparse = is_sp };
}

/// One matrix product of a step: `K` inputs and `N` outputs a row, rows that far apart in `x` and `y`.
pub const Proj = struct { x: Ref, w: Linear, y: Ref, K: u32, N: u32, f32_out: bool = false };

fn key(x: Ref, m: *const tfq6.Matrix) tfq6.Rotations.Key {
    const signs = if (m.at.su != null) @intFromPtr(m.buf.id) else 0;
    return .{ .x = @intFromPtr(x.buf.id), .x_off = x.off, .signs = signs, .su = m.at.su, .c = m.at.c, .orig_c = m.at.orig_c };
}

/// A step's independent products. TFQ6: rotate into slices of `rot`, barrier, decode side by side, barrier.
pub fn project(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, rows_n: u32, products: []const Proj) void {
    const rot = sc.ref("rot");
    const cap = rot.buf.length();
    var from: usize = 0;
    while (from < products.len) {
        var slices: tfq6.Rotations = .{};
        var out: usize = 0;
        var to = from;
        fit: while (to < products.len) : (to += 1) {
            const p = &products[to];
            if (p.w != .tfq6) continue;
            // a product joins the step whole: its parts are placed on a copy before anything is encoded
            const parts = p.w.tfq6.parts[0..p.w.tfq6.n];
            var with = slices;
            var fresh: [3]?usize = @splat(null);
            for (parts, fresh[0..parts.len]) |*m, *at| {
                const slot = with.place(key(p.x, m), rows_n, cap) orelse break :fit;
                if (slot.fresh) at.* = slot.at;
            }
            slices = with;
            for (parts, fresh[0..parts.len]) |*m, at| {
                if (at) |off| g.tfq6_pipes.?.rotateInput(e, m, p.x, rot.at(off), rows_n, p.K);
                out += m.at.r;
            }
        }
        // the scratch holds any one product (widestStep), so a step is cut only between products
        if (to == from) @panic("ling: the TFQ6 rotation scratch is smaller than one product");
        if (slices.n > 0) e.barrier();
        // a step too small to fill the cores splits each tile's blocks between simdgroups, with the same sums
        const split = slices.splits(rows_n, out, cap);
        var sums = rot.at(slices.used);
        for (products[from..to]) |*p| switch (p.w) {
            .bf16 => linearProjRows(k, g, sc, e, p.x, p.w, p.y, rows_n, p.K, p.N, p.K, p.N, p.f32_out),
            .tfq6 => |*t| {
                // the loader keeps FP32-output matrices (the router) out of TFQ6
                std.debug.assert(!p.f32_out);
                var col: usize = 0;
                for (t.parts[0..t.n]) |*m| {
                    const x = rot.at(slices.place(key(p.x, m), rows_n, cap).?.at);
                    if (split) g.tfq6_pipes.?.split(e, m, x, sums, rows_n) else g.tfq6_pipes.?.decode(e, m, x, p.y.at(col * 2), rows_n, p.N);
                    sums = sums.at(@as(usize, rows_n) * m.at.r * 4);
                    col += m.at.orig_r;
                }
            },
        };
        if (split) {
            e.barrier();
            sums = rot.at(slices.used);
            for (products[from..to]) |*p| if (p.w == .tfq6) {
                var col: usize = 0;
                for (p.w.tfq6.parts[0..p.w.tfq6.n]) |*m| {
                    g.tfq6_pipes.?.splitOut(e, m, sums, p.y.at(col * 2), rows_n, p.N);
                    sums = sums.at(@as(usize, rows_n) * m.at.r * 4);
                    col += m.at.orig_r;
                }
            };
        }
        if (slices.n > 0) e.barrier();
        from = to;
    }
}

fn stepOf(list: []const ?Linear) tfq6.Rotations.Step {
    var s: tfq6.Rotations.Step = .{};
    for (list) |w| if (w != null and w.? == .tfq6) for (w.?.tfq6.parts[0..w.?.tfq6.n]) |m| {
        s.cols += m.at.c;
        s.out += m.at.r;
    };
    return s;
}

fn layerWidest(w: *const Layer) tfq6.Rotations.Step {
    const attn = switch (w.attn) {
        .kda => |a| stepOf(&.{ a.qkv, a.f, a.b, a.g }),
        .mla => |a| stepOf(&.{ a.qa orelse a.qb, a.kva, a.g }),
    };
    const mlp: ?DenseWeights = switch (w.mlp) {
        .dense => |d| d,
        .moe => |m| m.shared,
    };
    return attn.widest(if (mlp) |d| stepOf(&.{ d.gate, d.up }) else .{});
}

/// The widest step `project` runs for this graph, inputs and outputs: sizes the `rot` scratch.
pub fn widestStep(g: *const Graph) tfq6.Rotations.Step {
    var most = g.tfq6.dense.widest;
    for (g.layers) |*w| most = most.widest(layerWidest(w));
    if (g.mtp) |*m| most = most.widest(layerWidest(&m.layer));
    return most;
}

/// The fused BF16 gate/up kernel reads both matrices as BF16 buffers.
fn bothBf16(d: DenseWeights) bool {
    return d.gate == .bf16 and d.up == .bf16;
}

pub fn linearProjRows(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, in: Ref, w: Linear, out: Ref, rows_n: u32, K: u32, N: u32, x_stride: u32, y_stride: u32, f32_out: bool) void {
    if (w == .tfq6) {
        // every caller's rows sit K and N apart, as `project` takes them
        std.debug.assert(x_stride == K and y_stride == N);
        return project(k, g, sc, e, rows_n, &.{.{ .x = in, .w = w, .y = out, .K = K, .N = N, .f32_out = f32_out }});
    }
    if (g.row_major_bf16 and k.bf16_nax != null and x_stride == K) {
        k.bf16NaxGemm(e, in, .{ .buf = w.bf16 }, out, f32_out, .{ .rows = rows_n, .n = N, .k = K, .ldy = y_stride });
        return;
    }
    if (g.row_major_bf16 and (K & 255) == 0) {
        k.bf16RowProj(e, in, .{ .buf = w.bf16 }, out, f32_out, .{ .rows = rows_n, .n = N, .k = K, .ldx = x_stride, .ldy = y_stride, .col_off = 0 });
        return;
    }
    k.rows(e, in, .{ .buf = w.bf16 }, out, f32_out, .{ .K = K, .N = N, .rows = rows_n, .x_stride = x_stride, .y_stride = y_stride });
}

fn encodeMlaAttention(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, a: *const @import("native_graph.zig").MlaWeights, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, mrows_attend_ref: Ref, angles_ref: Ref) void {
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
        const first = [3]Proj{ .{ .x = xin, .w = a.qa.?, .y = sc.ref("qa"), .K = H, .N = c.q_lora }, .{ .x = xin, .w = a.kva, .y = sc.ref("kv"), .K = H, .N = kv_w }, .{ .x = xin, .w = a.g orelse a.kva, .y = sc.ref("mgate"), .K = H, .N = c.mla_heads } };
        project(k, g, sc, e, rows_n, first[0..if (a.g != null) 3 else 2]);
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
        const first = [3]Proj{ .{ .x = xin, .w = a.qb, .y = sc.ref("q"), .K = H, .N = qw }, .{ .x = xin, .w = a.kva, .y = sc.ref("kv"), .K = H, .N = kv_w }, .{ .x = xin, .w = a.g orelse a.kva, .y = sc.ref("mgate"), .K = H, .N = c.mla_heads } };
        project(k, g, sc, e, rows_n, first[0..if (a.g != null) 3 else 2]);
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

    if (need_sparse) {
        // Partition batches at sparse_thresh so dense and sparse rows stay 0-ULP invariant across row counts.
        const base_row = mrows_ref.off / @sizeOf(kernels.MlaRow);
        const mr = mrows_ref.buf.slice(kernels.MlaRow, base_row + rows_n)[base_row..][0..rows_n];
        const max_scored: u32 = ((sc.max_pos + 1) / c.index_compress_ratio + 3) / 4 * 4;
        const score_chunk: u32 = @max(@as(u32, 1), sc.csa_scores_floats / @max(max_scored, 1));
        var r0: u32 = 0;
        while (r0 < rows_n) {
            const run = nextSparseRun(mr, r0, sparse_thresh);
            const is_sp = run.is_sparse;
            const rc: u32 = run.count;
            const q_sub = sc.ref("q").at(@as(usize, r0) * qw * 2);
            const qlat_sub = sc.ref("qlat").at(@as(usize, r0) * c.mla_heads * c.kv_lora * 4);
            const mr_sub = mrows_ref.at(@as(usize, r0) * @sizeOf(kernels.MlaRow));
            const olat_sub = sc.ref("olat").at(@as(usize, r0) * c.mla_heads * c.kv_lora * 4);
            if (is_sp) {
                var sr: u32 = 0;
                while (sr < rc) : (sr += score_chunk) {
                    const take = @min(score_chunk, rc - sr);
                    const ar = r0 + sr;
                    var sub = csa_a;
                    sub.rows = take;
                    sub.max_scored_blocks = max_scored;
                    k.csaScore(e, sc.ref("csa_q").at(@as(usize, ar) * c.index_n_heads * c.index_head_dim * 2), sc.ref("csa_w").at(@as(usize, ar) * c.index_n_heads * 2), mrows_ref.at(@as(usize, ar) * @sizeOf(kernels.MlaRow)), sc.ref("csa_scores"), sub);
                    e.barrier();
                    k.csaTopk(e, sc.ref("csa_scores"), mrows_ref.at(@as(usize, ar) * @sizeOf(kernels.MlaRow)), sc.ref("csa_top_blocks").at(@as(usize, ar) * c.indexBudget() * 4), sc.ref("csa_top_counts").at(@as(usize, ar) * 4), sub);
                    e.barrier();
                }
                var sp_a = csa_a;
                sp_a.rows = rc;
                k.csa_window.attend(k, e, sc.ref("csa_scores"), sc.csa_scores_floats, q_sub, qlat_sub, mr_sub, sc.ref("csa_top_blocks").at(@as(usize, r0) * c.indexBudget() * 4), sc.ref("csa_top_counts").at(@as(usize, r0) * 4), olat_sub, sp_a);
                e.barrier();
            } else {
                var sub_ma = ma;
                sub_ma.rows = rc;
                k.mlaAttend(e, q_sub, qlat_sub, mr_sub, sc.ref("partial"), sub_ma);
                e.barrier();
                k.mlaMerge(e, sc.ref("partial"), mr_sub, olat_sub, sub_ma);
                e.barrier();
            }
            r0 += rc;
        }
    } else {
        k.mlaAttend(e, sc.ref("q"), sc.ref("qlat"), mrows_attend_ref, sc.ref("partial"), ma);
        e.barrier();
        k.mlaMerge(e, sc.ref("partial"), mrows_attend_ref, sc.ref("olat"), ma);
        e.barrier();
    }

    k.mlaUv(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
    e.barrier();
    linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, ow, H, ow, H, false);
    e.barrier();
}

pub fn encodeLayerPreMoe(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, angles_ref: Ref) void {
    encodeLayerPreMoeOpts(k, g, sc, st, e, li, w, mla_cache_addr, rows_n, nseg, mrows_ref, mrows_ref, angles_ref, false);
}

fn encodeLayerPreMoeOpts(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, mrows_attend_ref: Ref, angles_ref: Ref, bidir: bool) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");

    switch (w.attn) {
        .kda => |*a| {
            const W = c.kda_heads * c.kda_dim;
            project(k, g, sc, e, rows_n, &.{
                .{ .x = xin, .w = a.qkv, .y = sc.ref("proj"), .K = H, .N = 3 * W },
                .{ .x = xin, .w = a.f, .y = sc.ref("f"), .K = H, .N = W },
                .{ .x = xin, .w = a.b, .y = sc.ref("braw"), .K = H, .N = c.kda_heads },
                .{ .x = xin, .w = a.g, .y = sc.ref("g2"), .K = H, .N = W },
            });
            e.barrier();
            const kda_a = kernels.KdaArgs{ .heads = c.kda_heads, .head0 = 0, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = st.limits.log_rows, .lower_bound = c.lower_bound, .eps = c.eps };
            if (bidir) {
                k.bikdaPreview(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), nseg, st.kdaState(li), a.bikda_ptrs.?, kda_a);
            } else if (sc.kda_fast_prefill) {
                k.kdaPrefill(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.work_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
            } else {
                k.kdaDecodeVsplit(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.work_sc, rows_n, nseg, st.kdaState(li), a.ptrs, kda_a);
            }
            e.barrier();
            linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, W, H, W, H, false);
            e.barrier();
        },
        .mla => |*a| encodeMlaAttention(k, g, sc, st, e, li, a, mla_cache_addr, rows_n, nseg, mrows_ref, mrows_attend_ref, angles_ref),
    }

    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = w.post_norm }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    if (w.mlp == .moe) {
        const m = &w.mlp.moe;
        const lim = c.layerLimits(li);
        const fused_sh = g.row_major_bf16 and k.bf16_nax != null and m.shared != null and bothBf16(m.shared.?);
        linearProjRows(k, g, sc, e, xin, m.router, sc.ref("rlogits"), rows_n, H, c.experts, H, c.experts, true);
        const beside = Beside.of(k, g, sc, m, rows_n, lim.shared);
        if (beside) |*b| b.rotate(e) else if (m.shared) |sh| {
            if (fused_sh) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, sc.ref("dact"), .{ .rows = rows_n, .n = c.shared_inter, .k = H, .ldy = c.shared_inter, .limit = lim.shared });
            } else {
                project(k, g, sc, e, rows_n, &.{ .{ .x = xin, .w = sh.gate, .y = sc.ref("dgate"), .K = H, .N = c.shared_inter }, .{ .x = xin, .w = sh.up, .y = sc.ref("dup"), .K = H, .N = c.shared_inter } });
            }
        }
        e.barrier();
        const bias_ref: Ref = .{ .buf = m.bias orelse g.zero_bias };
        k.routeLing(e, sc.ref("rlogits"), bias_ref, sc.ref("tids"), sc.ref("tw"), .{ .rows = @intCast(rows_n), .ne = @intCast(c.experts), .topk = @intCast(c.topk), .ng = @intCast(c.n_group), .keep = @intCast(c.topk_group), .scale = c.routed_scale });
        if (beside) |*b| b.products(e) else if (m.shared != null and !fused_sh) k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.shared_inter, lim.shared);
        e.barrier();
    }
}

/// A window's shared experts beside the routed ones: `rotate`, `products`, then a `step` in each of theirs.
const Beside = struct {
    k: *const kernels.Kernels,
    p: *const tfq6_kernels.Pipes,
    sc: *const Scratch,
    gate: *const tfq6.Matrix,
    up: *const tfq6.Matrix,
    down: *const tfq6.Matrix,
    rows: u32,
    limit: f32,
    /// Where gate's and up's rotated inputs lie in the rotation scratch; their sums follow at `used`.
    at: [2]usize,
    used: usize,

    /// Null when a matrix has another form, or a step is too wide for the split decoder.
    fn of(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, m: *const MoeWeights, rows_n: u32, limit: f32) ?Beside {
        const sh = if (m.shared) |*x| x else return null;
        if (m.routed != .tfq6) return null;
        inline for (.{ &sh.gate, &sh.up, &sh.down }) |w| if (w.* != .tfq6 or w.tfq6.n != 1) return null;
        const cap = sc.ref("rot").buf.length();
        const gate = &sh.gate.tfq6.parts[0];
        const up = &sh.up.tfq6.parts[0];
        const down = &sh.down.tfq6.parts[0];
        var first: tfq6.Rotations = .{};
        var last: tfq6.Rotations = .{};
        var at: [2]usize = undefined;
        for ([_]*const tfq6.Matrix{ gate, up }, &at) |w, *slot| slot.* = (first.place(key(sc.ref("xin"), w), rows_n, cap) orelse return null).at;
        _ = last.place(key(sc.ref("dact"), down), rows_n, cap) orelse return null;
        if (!first.splits(rows_n, gate.at.r + up.at.r, cap) or !last.splits(rows_n, down.at.r, cap)) return null;
        return .{ .k = k, .p = &g.tfq6_pipes.?, .sc = sc, .gate = gate, .up = up, .down = down, .rows = rows_n, .limit = limit, .at = at, .used = first.used };
    }

    /// Beside the router: the inputs of gate and up.
    fn rotate(b: *const Beside, e: mtl.ComputeEncoder) void {
        const rot = b.sc.ref("rot");
        b.p.rotateInput(e, b.gate, b.sc.ref("xin"), rot.at(b.at[0]), b.rows, b.gate.at.orig_c);
        if (b.at[1] != b.at[0]) b.p.rotateInput(e, b.up, b.sc.ref("xin"), rot.at(b.at[1]), b.rows, b.up.at.orig_c);
    }

    fn sums(b: *const Beside, up: bool) Ref {
        return b.sc.ref("rot").at(b.used + if (up) @as(usize, b.rows) * b.gate.at.r * 4 else 0);
    }

    /// Beside the choice of experts: the products of gate and up.
    fn products(b: *const Beside, e: mtl.ComputeEncoder) void {
        b.p.split(e, b.gate, b.sc.ref("rot").at(b.at[0]), b.sums(false), b.rows);
        b.p.split(e, b.up, b.sc.ref("rot").at(b.at[1]), b.sums(true), b.rows);
    }

    pub fn step(b: *const Beside, e: mtl.ComputeEncoder, at: u3) void {
        // the last product takes the scratch over once gate and up have left it
        const rot = b.sc.ref("rot");
        const out = rot.at(@as(usize, b.rows) * b.down.at.c * 4);
        switch (at) {
            0 => {
                b.p.splitOut(e, b.gate, b.sums(false), b.sc.ref("dgate"), b.rows, b.gate.at.orig_r);
                b.p.splitOut(e, b.up, b.sums(true), b.sc.ref("dup"), b.rows, b.up.at.orig_r);
            },
            1 => b.k.swigluOp(e, b.sc.ref("dgate"), b.sc.ref("dup"), b.sc.ref("dact"), b.rows * b.gate.at.orig_r, b.limit),
            2 => b.p.rotateInput(e, b.down, b.sc.ref("dact"), rot, b.rows, b.down.at.orig_c),
            3 => b.p.split(e, b.down, rot, out, b.rows),
            else => b.p.splitOut(e, b.down, out, b.sc.ref("sh"), b.rows, b.down.at.orig_r),
        }
    }
};

pub fn encodeLayerLocalMoe(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, li: u32, w: *const Layer, rows_n: u32, ep_f32_out: bool) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");
    const lim = c.layerLimits(li);
    const nax_gu_ok = g.row_major_bf16 and k.bf16_nax != null;

    switch (w.mlp) {
        .dense => |*d| {
            if (nax_gu_ok and bothBf16(d.*)) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, sc.ref("dact"), .{ .rows = rows_n, .n = c.dense_inter, .k = H, .ldy = c.dense_inter, .limit = lim.dense });
                e.barrier();
            } else {
                project(k, g, sc, e, rows_n, &.{ .{ .x = xin, .w = d.gate, .y = sc.ref("dgate"), .K = H, .N = c.dense_inter }, .{ .x = xin, .w = d.up, .y = sc.ref("dup"), .K = H, .N = c.dense_inter } });
                e.barrier();
                k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.dense_inter, lim.dense);
                e.barrier();
            }
            linearProjRows(k, g, sc, e, sc.ref("dact"), d.down, sc.ref("delta"), rows_n, c.dense_inter, H, c.dense_inter, H, false);
            e.barrier();
        },
        .moe => |*m| {
            const beside = Beside.of(k, g, sc, m, rows_n, lim.shared);
            if (m.shared) |sh| if (beside == null and m.routed != .exl3) {
                linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                e.barrier();
            };
            switch (m.routed) {
                .exl3 => |ex| {
                    const ex_sc = sc.exl3ScratchRows(c, rows_n);
                    k.exl3.prep(e, xin, ex.slab, .{ .buf = ex.gate }, .{ .buf = ex.up }, ex.nax_cb, sc.ref("tids"), ex_sc, rows_n, H, c.moe_inter, c.experts, c.topk, m.shared != null, lim.routed);
                    if (m.shared) |sh| {
                        linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                    }
                    k.exl3.body(e, .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, sc.ref("tids"), sc.ref("tw"), sc.ref("sh"), sc.ref("delta"), ex_sc, rows_n, H, c.moe_inter, c.experts, c.topk, m.shared != null, lim.routed);
                },
                .fitq2 => |fq| {
                    k.fitq2.encode(e, xin, fq, sc.ref("tids"), sc.ref("tw"), sc.ref("sh"), sc.ref("delta"), sc.fitq2ScratchRows(c, rows_n), rows_n, H, c.moe_inter, c.experts, c.topk, m.shared != null, lim.routed);
                },
                .bf16 => |bf| {
                    e.useResource(bf.slab, mtl.ResourceUsage.read);
                    k.bf16Moe(e, xin, .{ .buf = bf.desc }, sc.ref("tids"), sc.ref("tw"), sc.ref("bf16_act"), sc.ref("sh"), sc.ref("delta"), sc.fp8ScratchRows(c, rows_n), .{
                        .rows = rows_n,
                        .hidden = H,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .top_k = c.topk,
                        .has_shared = @intFromBool(m.shared != null),
                        .limit = lim.routed,
                    });
                },
                .tfq6 => |*x| {
                    const call: tfq6_kernels.Call = .{ .rows = rows_n, .hidden = H, .inter = c.moe_inter, .experts = c.experts, .topk = c.topk, .limit = lim.routed, .shared = m.shared != null };
                    tfq6_kernels.experts(&g.tfq6_pipes.?, e, x, xin, sc.ref("tids"), sc.ref("tw"), sc.ref("sh"), beside, sc.ref("delta"), sc.tfq6ScratchRows(c, rows_n), call);
                },
                .fp8 => |fp8| {
                    const out_ref = if (ep_f32_out) sc.ref("rdma_local") else sc.ref("delta");
                    const ep_mid: u32 = c.experts / 2;
                    k.fp8Moe(e, xin, fp8.slab, .{ .buf = fp8.desc }, sc.ref("tids"), sc.ref("tw"), sc.ref("bf16_act"), sc.ref("sh"), out_ref, sc.fp8ScratchRows(c, rows_n), .{
                        .rows = rows_n,
                        .hidden = H,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .expert_lo = fp8.expert_lo,
                        .expert_hi = fp8.expert_hi,
                        .top_k = c.topk,
                        .has_shared = if (ep_f32_out) 0 else @intFromBool(m.shared != null),
                        .limit = lim.routed,
                        .ep_mid = ep_mid,
                    }, ep_f32_out);
                },
            }
            e.barrier();
        },
    }
}

pub fn encodeLayerBidir(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, next_in_norm: ?mtl.Buffer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, mrows_attend_ref: Ref, angles_ref: Ref) void {
    encodeLayerPreMoeOpts(k, g, sc, st, e, li, w, mla_cache_addr, rows_n, nseg, mrows_ref, mrows_attend_ref, angles_ref, true);
    encodeLayerLocalMoe(k, g, sc, e, li, w, rows_n, false);
    if (next_in_norm) |next_w| {
        const H = g.c.hidden;
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = next_w }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = g.c.eps });
        e.barrier();
    }
}

pub fn encodeLayer(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, li: u32, w: *const Layer, next_in_norm: ?mtl.Buffer, mla_cache_addr: u64, rows_n: u32, nseg: u32, mrows_ref: Ref, angles_ref: Ref) void {
    encodeLayerPreMoe(k, g, sc, st, e, li, w, mla_cache_addr, rows_n, nseg, mrows_ref, angles_ref);
    encodeLayerLocalMoe(k, g, sc, e, li, w, rows_n, false);
    if (next_in_norm) |next_w| {
        const H = g.c.hidden;
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = next_w }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = g.c.eps });
        e.barrier();
    }
}

test "CSA dense/sparse partition handles >1024-row batches straddling sparse_thresh" {
    const t = std.testing;
    const sparse_thresh: u32 = 2064;
    // 2048-row second prefill chunk starting at pos 1024: rows [0..1039) dense, [1039..2048) sparse.
    var rows_2048: [2048]kernels.MlaRow = undefined;
    for (&rows_2048, 0..) |*r, idx| r.* = .{ .slot = 0, .pos = 1024 + @as(u32, @intCast(idx)) };
    const r_dense = nextSparseRun(&rows_2048, 0, sparse_thresh);
    try t.expectEqual(SparseRun{ .start = 0, .count = 1039, .is_sparse = false }, r_dense);
    const r_sparse = nextSparseRun(&rows_2048, r_dense.count, sparse_thresh);
    try t.expectEqual(SparseRun{ .start = 1039, .count = 1009, .is_sparse = true }, r_sparse);
    try t.expectEqual(@as(u32, 2048), r_dense.count + r_sparse.count);

    // 4096-row multi-segment batch alternating dense and sparse past index 1024.
    const rows_4096 = try t.allocator.alloc(kernels.MlaRow, 4096);
    defer t.allocator.free(rows_4096);
    for (rows_4096, 0..) |*r, idx| {
        const u: u32 = @intCast(idx);
        const pos: u32 = if (u < 1500) u else if (u < 2600) sparse_thresh + (u - 1500) else if (u < 3100) u - 2600 else sparse_thresh + 500 + (u - 3100);
        r.* = .{ .slot = u / 1500, .pos = pos };
    }
    const want = [_]SparseRun{
        .{ .start = 0, .count = 1500, .is_sparse = false },
        .{ .start = 1500, .count = 1100, .is_sparse = true },
        .{ .start = 2600, .count = 500, .is_sparse = false },
        .{ .start = 3100, .count = 996, .is_sparse = true },
    };
    var at: u32 = 0;
    var seg: usize = 0;
    while (at < rows_4096.len) : (seg += 1) {
        const got = nextSparseRun(rows_4096, at, sparse_thresh);
        try t.expectEqual(want[seg], got);
        for (rows_4096[got.start .. got.start + got.count]) |m| {
            try t.expectEqual(got.is_sparse, m.pos + 1 >= sparse_thresh);
        }
        at += got.count;
    }
    try t.expectEqual(want.len, seg);
    try t.expectEqual(@as(u32, 4096), at);
}
