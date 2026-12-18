//! Single-layer and linear/SwiGLU projection encoders for Ling native forward rounds.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const Layer = @import("native_graph.zig").Layer;
const Linear = @import("native_graph.zig").Linear;
const State = @import("native_state.zig").State;
const scratch = @import("native_round_scratch.zig");

const Ref = kernels.Ref;
const Scratch = scratch.Scratch;
const TapCapture = scratch.TapCapture;
const DfTapArgs = scratch.DfTapArgs;

pub fn linearProjRows(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    in: Ref,
    w: Linear,
    out: Ref,
    rows_n: u32,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    f32_out: bool,
) void {
    if (rows_n <= 16 and (K & 255) == 0) {
        const qa = kernels.QuantArgs{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldx = x_stride,
            .ldy = y_stride,
            .col_off = 0,
        };
        if (!f32_out) {
            switch (w.kind) {
                .q8 => {
                    k.q8Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .q4 => {
                    k.q4Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .q4_g64 => {
                    k.q4g64Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .none => {},
            }
        }
        if (g.row_major_bf16) {
            k.bf16RowProj(e, in, .{ .buf = w.bf16 }, out, f32_out, qa);
            return;
        }
    }
    if (!f32_out and rows_n > 16 and rows_n <= 64 and w.kind == .q4_g64 and k.canUseQ4g64Packed(N, K)) {
        k.q4g64Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, .{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldx = x_stride,
            .ldy = y_stride,
            .col_off = 0,
        });
        return;
    }
    if (g.row_major_bf16 and k.bf16_nax != null and x_stride == K) {
        k.bf16NaxGemm(e, in, .{ .buf = w.bf16 }, out, f32_out, .{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldy = y_stride,
        });
        return;
    }
    k.rows(e, in, .{ .buf = w.bf16 }, out, sc.ref("part"), f32_out, .{
        .K = K,
        .N = N,
        .rows = rows_n,
        .x_stride = x_stride,
        .y_stride = y_stride,
    });
}

pub fn linearProj(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    in: Ref,
    w: Linear,
    out: Ref,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    f32_out: bool,
) void {
    linearProjRows(k, g, sc, e, in, w, out, sc.rows, K, N, x_stride, y_stride, f32_out);
}

pub fn canGuSwiglu(k: *const kernels.Kernels, rows_n: u32, gate: Linear, up: Linear, K: u32, N: u32) bool {
    const use_ks4 = gate.kind != .q4_g64 and k.bf16_nax != null and rows_n >= 1 and rows_n <= 16 and N >= 2048 and (N & 31) == 0;
    return !use_ks4 and rows_n <= 16 and gate.kind != .none and gate.kind == up.kind and K >= 1024 and (K & 1023) == 0;
}

pub fn guSwigluRows(
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    in: Ref,
    gate: Linear,
    up: Linear,
    out: Ref,
    rows_n: u32,
    K: u32,
    N: u32,
    limit: f32,
) void {
    const qa = kernels.QuantArgs{
        .rows = rows_n,
        .n = N,
        .k = K,
        .ldx = K,
        .ldy = N,
        .col_off = 0,
        .limit = limit,
    };
    switch (gate.kind) {
        .q8 => k.q8GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .q4 => k.q4GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .q4_g64 => k.q4g64GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .none => unreachable,
    }
}

pub fn encodeLayer(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    e: mtl.ComputeEncoder,
    li: u32,
    w: *const Layer,
    next_in_norm: ?mtl.Buffer,
    mla_cache_addr: u64,
    rows_n: u32,
    nseg: u32,
    mrows_ref: Ref,
    angles_ref: Ref,
) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");

    // Pre-condition: `xin` already holds RMSNorm(x, w.in_norm) and a barrier has executed.

    // 1. Attention (KDA or MLA) -> delta
    switch (w.attn) {
        .kda => |*a| {
            const W = c.kda_heads * c.kda_dim;
            // All 4 input projections read `xin` and write disjoint buffers concurrently.
            linearProjRows(k, g, sc, e, xin, a.qkv, sc.ref("proj"), rows_n, H, 3 * W, H, 3 * W, false);
            linearProjRows(k, g, sc, e, xin, a.f, sc.ref("f"), rows_n, H, W, H, W, false);
            linearProjRows(k, g, sc, e, xin, a.b, sc.ref("braw"), rows_n, H, c.kda_heads, H, c.kda_heads, false);
            linearProjRows(k, g, sc, e, xin, a.g, sc.ref("g2"), rows_n, H, W, H, W, false);
            e.barrier();

            const kda_a = kernels.KdaArgs{
                .heads = c.kda_heads,
                .head0 = 0,
                .proj_stride = 3 * W,
                .gate_stride = W,
                .out_stride = W,
                .log_rows = st.limits.log_rows,
                .lower_bound = c.lower_bound,
                .eps = c.eps,
            };
            if (sc.kda_fast_prefill) {
                if (rows_n >= 64 and k.kda_chunk_prep != null and k.kda_chunk_wy != null and k.kda_chunk_recur != null and !(@import("sys").environment.read(bool, "TF_LING_NO_KDA_CHUNK", false) catch false)) {
                    k.kdaPrefillChunkNax(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                } else {
                    k.kdaPrefill(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                }
            } else {
                k.kdaDecodeVsplit(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, nseg, st.kdaState(li), a.ptrs, kda_a);
            }
            e.barrier();

            linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, W, H, W, H, false);
            e.barrier();
        },
        .mla => |*a| {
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

            if (c.q_lora > 0) {
                linearProjRows(k, g, sc, e, xin, a.qa.?, sc.ref("qa"), rows_n, H, c.q_lora, H, c.q_lora, false);
                linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
                if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
                e.barrier();

                k.rmsNorm(e, sc.ref("qa"), .{ .buf = a.qa_norm.? }, sc.ref("qan"), rows_n, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
                k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
                if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
                e.barrier();

                linearProjRows(k, g, sc, e, sc.ref("qan"), a.qb, sc.ref("q"), rows_n, c.q_lora, qw, c.q_lora, qw, false);
                k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
                e.barrier();
            } else {
                linearProjRows(k, g, sc, e, xin, a.qb, sc.ref("q"), rows_n, H, qw, H, qw, false);
                linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
                if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
                e.barrier();

                k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
                if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
                e.barrier();

                k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
                e.barrier();
            }

            // mlaQlat reads q[0..nope], mlaRopeQ rotates q[nope..qd] in place: disjoint slices.
            if (k.mla_qlat_nax != null) {
                k.mlaQlatNax(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
            } else {
                k.mlaQlat(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
            }
            k.mlaRopeQ(e, sc.ref("q"), angles_ref, ma);
            e.barrier();

            if (k.mla_nax_v2 != null and k.mla_qpack_nax != null and nseg == 1 and rows_n > 16) {
                k.mlaAttendNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("exl3_sc"), mrows_ref, sc.ref("olat"), ma);
                e.barrier();
            } else if (k.mla_nax != null and nseg == 1 and rows_n > 16) {
                k.mlaAttendNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("olat"), ma);
                e.barrier();
            } else if (k.mla_decode_nax_v2 != null and k.mla_qpack_dec != null and k.mla_merge_v2 != null) {
                const n_splits: u32 = if (rows_n <= 64) kernels.mla_splits_v2 else kernels.mla_splits;
                k.mlaDecodeNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("exl3_sc"), mrows_ref, sc.ref("partial"), sc.ref("olat"), ma, n_splits);
                e.barrier();
            } else {
                if (k.mla_decode_nax != null) {
                    k.mlaDecodeNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma);
                } else {
                    k.mlaAttend(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma);
                }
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
        },
    }

    // 2. Fused residual add + post-attention RMSNorm: x += delta; xin = rmsNorm(x, post_norm)
    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = w.post_norm }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    // 3. MLP (Dense or MoE) -> delta
    const lim = c.layerLimits(li);
    const nax_gu_ok = g.row_major_bf16 and k.bf16_nax != null and rows_n > 16;
    switch (w.mlp) {
        .dense => |*d| {
            if (canGuSwiglu(k, rows_n, d.gate, d.up, H, c.dense_inter)) {
                guSwigluRows(k, e, xin, d.gate, d.up, sc.ref("dact"), rows_n, H, c.dense_inter, lim.dense);
                e.barrier();
            } else if (nax_gu_ok) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, sc.ref("dact"), .{
                    .rows = rows_n,
                    .n = c.dense_inter,
                    .k = H,
                    .ldy = c.dense_inter,
                    .limit = lim.dense,
                });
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
            const fused_q_sh = if (m.shared) |sh| canGuSwiglu(k, rows_n, sh.gate, sh.up, H, c.shared_inter) else false;
            const fused_nax_sh = !fused_q_sh and nax_gu_ok and m.shared != null;
            const fused_sh = fused_q_sh or fused_nax_sh;
            linearProjRows(k, g, sc, e, xin, m.router, sc.ref("rlogits"), rows_n, H, c.experts, H, c.experts, true);
            if (m.shared) |sh| {
                if (fused_q_sh) {
                    guSwigluRows(k, e, xin, sh.gate, sh.up, sc.ref("dact"), rows_n, H, c.shared_inter, lim.shared);
                } else if (fused_nax_sh) {
                    k.bf16NaxGuSwiglu(e, xin, .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, sc.ref("dact"), .{
                        .rows = rows_n,
                        .n = c.shared_inter,
                        .k = H,
                        .ldy = c.shared_inter,
                        .limit = lim.shared,
                    });
                } else {
                    linearProjRows(k, g, sc, e, xin, sh.gate, sc.ref("dgate"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
                    linearProjRows(k, g, sc, e, xin, sh.up, sc.ref("dup"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
                }
            }
            e.barrier();

            const bias_ref: Ref = .{ .buf = m.bias orelse g.zero_bias };
            k.routeLing(e, sc.ref("rlogits"), bias_ref, sc.ref("tids"), sc.ref("tw"), .{
                .rows = @intCast(rows_n),
                .ne = @intCast(c.experts),
                .topk = @intCast(c.topk),
                .ng = @intCast(c.n_group),
                .keep = @intCast(c.topk_group),
                .scale = c.routed_scale,
            });
            if (m.shared != null and !fused_sh) {
                k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.shared_inter, lim.shared);
            }
            e.barrier();

            switch (m.routed) {
                .exl3 => |ex| {
                    // Prep (optional bucket + rot_gu_in), then launch shared_down concurrently with exl3_gu!
                    k.exl3MoePrep(
                        e,
                        xin,
                        ex.slab,
                        .{ .buf = ex.gate },
                        .{ .buf = ex.up },
                        ex.nax_cb,
                        sc.ref("tids"),
                        sc.exl3ScratchRows(c, rows_n),
                        rows_n,
                        H,
                        c.moe_inter,
                        c.experts,
                        c.topk,
                        m.shared != null,
                        lim.routed,
                    );
                    if (m.shared) |sh| {
                        linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                    }
                    k.exl3MoeBody(
                        e,
                        xin,
                        .{ .buf = ex.gate },
                        .{ .buf = ex.up },
                        .{ .buf = ex.down },
                        ex.nax_cb,
                        sc.ref("tids"),
                        sc.ref("tw"),
                        sc.ref("sh"),
                        sc.ref("delta"),
                        sc.exl3ScratchRows(c, rows_n),
                        rows_n,
                        H,
                        c.moe_inter,
                        c.experts,
                        c.topk,
                        m.shared != null,
                        lim.routed,
                    );
                },
                .bf16 => |bf| {
                    if (m.shared) |sh| {
                        linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                        e.barrier();
                    }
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
            }
            e.barrier();
        },
    }

    // 4. Fused residual add + next layer's pre-attention RMSNorm (when there is a next layer).
    if (next_in_norm) |next_w| {
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = next_w }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        e.barrier();
    }
}
