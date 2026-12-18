//! Per-stage Metal GPU timing breakdown for Ling native forward rounds.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const State = @import("native_state.zig").State;
const scratch = @import("native_round_scratch.zig");
const layer = @import("native_round_layer.zig");
const round = @import("native_round.zig");

const Ref = kernels.Ref;
const Scratch = scratch.Scratch;
const Segment = scratch.Segment;
const linearProj = layer.linearProj;
const linearProjRows = layer.linearProjRows;
const canGuSwiglu = layer.canGuSwiglu;
const guSwigluRows = layer.guSwigluRows;
const encodeLayer = layer.encodeLayer;
const encodeRange = round.encodeRange;
const encodeRangeFull = round.encodeRangeFull;

/// Measure exact per-stage Metal GPU timings (projected to full 72L model) for R=1 and R=8.
pub fn profileBreakdown(
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *Scratch,
    st: *State,
    toks: []const u32,
) !void {
    const c = &g.c;
    const H = c.hidden;
    const W = c.kda_heads * c.kda_dim;
    const kda_li: usize = 8; // L08: KDA + EXL3 3bpw-mcg core MoE (56 of 68 layers on 3bpw-mcg-sw4)
    const mla_li: usize = 7; // L07: MLA + EXL3 4bpw-mcg MoE
    const n_kda: f64 = @floatFromInt(c.countKind(.kda));
    const n_mla: f64 = @floatFromInt(c.countKind(.mla));
    const n_moe: f64 = @floatFromInt(g.layers.len - c.dense_layers);
    const n_dense: f64 = @floatFromInt(c.dense_layers);

    const Timer = struct {
        fn run(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var best: f64 = std.math.inf(f64);
            for (0..8) |it| {
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                body(ctx, e);
                e.end();
                cb.commit();
                cb.wait();
                const ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (it >= 3 and ms < best) best = ms;
            }
            return best;
        }
    };

    for ([_]u32{ 1, 4, 8 }) |rows_n| {
        if (rows_n > toks.len) continue;
        st.reset(0);
        try sc.load(st, &.{.{ .slot = 0, .rows = rows_n, .commit = false }}, toks[0..rows_n]);
        // Run one full forward so router picks & hidden states are realistic!
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, g.layers.len, .all, null, null, &.{});
            cb.commit();
            cb.wait();
        }
        // Re-populate sc.xin + router picks for L04 by running L0..L3 + L4 attn + router
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, kda_li, .none, null, null, &.{});
            cb.commit();
            cb.wait();
        }

        const Ctx = struct {
            k: *const kernels.Kernels,
            g: *const Graph,
            sc: *const Scratch,
            st: *const State,
            rows_n: u32,
            kda_li: usize,
            mla_li: usize,
        };
        const ctx = Ctx{ .k = k, .g = g, .sc = sc, .st = st, .rows_n = rows_n, .kda_li = kda_li, .mla_li = mla_li };

        const kda_in = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.qkv, x.sc.ref("proj"), x.rows_n, h, 3 * w, h, 3 * w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.f, x.sc.ref("f"), x.rows_n, h, w, h, w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.b, x.sc.ref("braw"), x.rows_n, h, x.g.c.kda_heads, h, x.g.c.kda_heads, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.g, x.sc.ref("g2"), x.rows_n, h, w, h, w, false);
            }
        }.f);

        const kda_scan = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const ka = kernels.KdaArgs{
                    .heads = x.g.c.kda_heads,
                    .head0 = 0,
                    .proj_stride = 3 * w,
                    .gate_stride = w,
                    .out_stride = w,
                    .log_rows = x.st.limits.log_rows,
                    .lower_bound = x.g.c.lower_bound,
                    .eps = x.g.c.eps,
                };
                x.k.kdaDecodeVsplit(e, x.sc.ref("proj"), x.sc.ref("f"), x.sc.ref("braw"), x.sc.ref("g2"), x.sc.ref("y"), x.sc.ref("kseg"), x.sc.exl3_sc, x.rows_n, 1, x.st.kdaState(@intCast(x.kda_li)), a.ptrs, ka);
            }
        }.f);

        const kda_o = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("y"), a.o, x.sc.ref("delta"), x.rows_n, w, h, w, h, false);
            }
        }.f);

        const add_norm = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.kda_li];
                const h = x.g.c.hidden;
                x.k.addRmsNorm(e, x.sc.ref("x"), x.sc.ref("delta"), .{ .buf = l.post_norm }, x.sc.ref("xin"), x.rows_n, .{ .D = h, .x_stride = h, .y_stride = h, .eps = x.g.c.eps });
            }
        }.f);

        const router_sh = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), m.router, x.sc.ref("rlogits"), x.rows_n, h, x.g.c.experts, h, x.g.c.experts, true);
                if (m.shared) |sh| guSwigluRows(x.k, e, x.sc.ref("xin"), sh.gate, sh.up, x.sc.ref("dact"), x.rows_n, h, x.g.c.shared_inter, lim.shared);
                e.barrier();
                const bias_ref: Ref = .{ .buf = m.bias orelse x.g.zero_bias };
                x.k.routeLing(e, x.sc.ref("rlogits"), bias_ref, x.sc.ref("tids"), x.sc.ref("tw"), .{
                    .rows = @intCast(x.rows_n),
                    .ne = @intCast(x.g.c.experts),
                    .topk = @intCast(x.g.c.topk),
                    .ng = @intCast(x.g.c.n_group),
                    .keep = @intCast(x.g.c.topk_group),
                    .scale = x.g.c.routed_scale,
                });
            }
        }.f);

        const exl3_prep = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                x.k.exl3MoePrep(e, x.sc.ref("xin"), ex.slab, .{ .buf = ex.gate }, .{ .buf = ex.up }, ex.nax_cb, x.sc.ref("tids"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const exl3_body = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const exl3_gu = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const sc_ex = x.sc.exl3ScratchRows(&x.g.c, x.rows_n);
                const pairs = x.rows_n * x.g.c.topk;
                const nargs = kernels.NaxArgs{ .rows = x.rows_n, .hidden = x.g.c.hidden, .num_experts = x.g.c.experts, .top_k = x.g.c.topk, .moe_inter = x.g.c.moe_inter, .use_buckets = @intFromBool(x.rows_n > 1) };
                const mi: usize = if (x.rows_n == 1) 0 else if (x.rows_n <= 8) 1 else 2;
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                e.setPipeline(x.k.nax.?.gu[@as(usize, ex.nax_cb - 1)][mi]);
                e.setBuffer(sc_ex.xrg.buf, sc_ex.xrg.off, 0);
                e.setBuffer(sc_ex.xru.buf, sc_ex.xru.off, 1);
                e.setBuffer(ex.gate, 0, 2);
                e.setBuffer(ex.up, 0, 3);
                e.setBuffer(x.sc.tids, 0, 4);
                e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 5);
                e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 6);
                e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 7);
                e.setBuffer(sc_ex.sg.buf, sc_ex.sg.off, 8);
                e.setBuffer(sc_ex.su.buf, sc_ex.su.off, 9);
                e.setBytes(std.mem.asBytes(&nargs), 10);
                e.dispatchGroups(mtl.Size.of(x.g.c.moe_inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
            }
        }.f);

        const exl3_dn = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const sc_ex = x.sc.exl3ScratchRows(&x.g.c, x.rows_n);
                const pairs = x.rows_n * x.g.c.topk;
                const nargs = kernels.NaxArgs{ .rows = x.rows_n, .hidden = x.g.c.hidden, .num_experts = x.g.c.experts, .top_k = x.g.c.topk, .moe_inter = x.g.c.moe_inter, .use_buckets = @intFromBool(x.rows_n > 1) };
                const mi: usize = if (x.rows_n == 1) 0 else if (x.rows_n <= 8) 1 else 2;
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                e.setPipeline(x.k.nax.?.down[@as(usize, ex.nax_cb - 1)][mi]);
                e.setBuffer(sc_ex.act.buf, sc_ex.act.off, 0);
                e.setBuffer(ex.down, 0, 1);
                e.setBuffer(x.sc.tids, 0, 2);
                e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 3);
                e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 4);
                e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 5);
                e.setBuffer(sc_ex.sd.buf, sc_ex.sd.off, 6);
                e.setBytes(std.mem.asBytes(&nargs), 7);
                e.dispatchGroups(mtl.Size.of(x.g.c.hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const mla_full = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.mla_li];
                encodeLayer(x.k, x.g, x.sc, x.st, e, @intCast(x.mla_li), l, null, x.st.mlaCache(@intCast(x.mla_li)), x.rows_n, 1, x.sc.ref("mrows"), x.sc.ref("angles"));
            }
        }.f);

        const dense_full = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const d = &x.g.layers[0].mlp.dense;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(0);
                guSwigluRows(x.k, e, x.sc.ref("xin"), d.gate, d.up, x.sc.ref("dact"), x.rows_n, h, x.g.c.dense_inter, lim.dense);
                e.barrier();
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), d.down, x.sc.ref("delta"), x.rows_n, x.g.c.dense_inter, h, x.g.c.dense_inter, h, false);
            }
        }.f);

        const lm_head_ms = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), x.g.lm_head, x.sc.ref("logits"), x.rows_n, x.g.c.hidden, x.g.c.vocab, x.g.c.hidden, x.g.c.vocab, false);
                e.barrier();
                x.k.greedy(e, x.sc.ref("logits"), x.sc.ref("tokens"), x.rows_n, x.g.c.vocab);
            }
        }.f);

        const bcount_val = sc.exl3ScratchRows(c, rows_n).bcount.buf.slice(u32, (sc.exl3ScratchRows(c, rows_n).bcount.off + 4) / 4)[sc.exl3ScratchRows(c, rows_n).bcount.off / 4];
        const mla_attn_est = @max(0.0, mla_full - (add_norm + router_sh + exl3_prep + exl3_body));
        const exl3_glue = @max(0.0, exl3_body - exl3_gu - exl3_dn);
        std.log.info(
            "PROFILE R={d} (buckets={d}/{d}): kda_in={d:.2}ms ({d:.1}us) kda_scan={d:.2}ms ({d:.1}us) kda_o={d:.2}ms ({d:.1}us) mla_attn={d:.2}ms dense={d:.2}ms addnorm={d:.2}ms rtr_sh={d:.2}ms exl3_prep={d:.2}ms exl3_gu={d:.2}ms exl3_dn={d:.2}ms exl3_glue={d:.2}ms lm_head={d:.2}ms | sum={d:.2}ms",
            .{
                rows_n,
                if (rows_n > 1) bcount_val else c.topk,
                rows_n * c.topk,
                kda_in * n_kda,
                kda_in * 1000.0,
                kda_scan * n_kda,
                kda_scan * 1000.0,
                kda_o * n_kda,
                kda_o * 1000.0,
                mla_attn_est * n_mla,
                dense_full * n_dense,
                add_norm * @as(f64, @floatFromInt(g.layers.len * 2)),
                router_sh * n_moe,
                exl3_prep * n_moe,
                exl3_gu * n_moe,
                exl3_dn * n_moe,
                exl3_glue * n_moe,
                lm_head_ms,
                kda_in * n_kda + kda_scan * n_kda + kda_o * n_kda + mla_attn_est * n_mla + dense_full * n_dense + add_norm * @as(f64, @floatFromInt(g.layers.len * 2)) + router_sh * n_moe + exl3_prep * n_moe + exl3_body * n_moe + lm_head_ms,
            },
        );
        _ = H;
        _ = W;
    }
    // Prefill breakdown at R=4096, 8192, 16384 (up to sc.rows_max).
    const PTimer = struct {
        fn run(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var best: f64 = std.math.inf(f64);
            for (0..4) |it| {
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                body(ctx, e);
                e.end();
                cb.commit();
                cb.wait();
                const ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (it >= 1 and ms < best) best = ms;
            }
            return best;
        }
    };
    for ([_]u32{ 4096, 8192, 16384 }) |prows| {
        if (prows > sc.rows_max) continue;
        var ptoks = std.heap.page_allocator.alloc(u32, prows) catch continue;
        defer std.heap.page_allocator.free(ptoks);
        for (0..prows) |i| ptoks[i] = toks[i % toks.len];
        st.reset(0);
        sc.load(st, &.{.{ .slot = 0, .rows = prows, .commit = true }}, ptoks) catch |err| {
            std.log.warn("PREFILL PROFILE R={d} sc.load failed: {any}", .{ prows, err });
            continue;
        };
        // Run L0..L8 once to populate realistic hidden states & router picks for L08.
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, kda_li, .none, null, null, &.{});
            cb.commit();
            cb.wait();
        }
        _ = PTimer;
        const Ptx = struct {
            k: *const kernels.Kernels,
            g: *const Graph,
            sc: *const Scratch,
            st: *const State,
            rows_n: u32,
            kda_li: usize,
            mla_li: usize,
        };
        const ptx = Ptx{ .k = k, .g = g, .sc = sc, .st = st, .rows_n = prows, .kda_li = kda_li, .mla_li = mla_li };

        const p_kda_in = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.qkv, x.sc.ref("proj"), x.rows_n, h, 3 * w, h, 3 * w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.f, x.sc.ref("f"), x.rows_n, h, w, h, w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.b, x.sc.ref("braw"), x.rows_n, h, x.g.c.kda_heads, h, x.g.c.kda_heads, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.g, x.sc.ref("g2"), x.rows_n, h, w, h, w, false);
            }
        }.f);

        const p_kda_chunk = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const ka = kernels.KdaArgs{
                    .heads = x.g.c.kda_heads,
                    .head0 = 0,
                    .proj_stride = 3 * w,
                    .gate_stride = w,
                    .out_stride = w,
                    .log_rows = x.st.limits.log_rows,
                    .lower_bound = x.g.c.lower_bound,
                    .eps = x.g.c.eps,
                };
                x.k.kdaPrefillChunkNax(e, x.sc.ref("proj"), x.sc.ref("f"), x.sc.ref("braw"), x.sc.ref("g2"), x.sc.ref("y"), x.sc.ref("kseg"), x.sc.exl3_sc, x.rows_n, x.st.kdaState(@intCast(x.kda_li)), a.ptrs, ka);
            }
        }.f);

        const p_kda_prep = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                const scr = Ref{ .buf = x.sc.exl3_sc, .off = 0 };
                e.setPipeline(x.k.kda_chunk_prep.?);
                e.setBuffer(x.sc.ref("proj").buf, x.sc.ref("proj").off, 0);
                e.setBuffer(x.sc.ref("f").buf, x.sc.ref("f").off, 1);
                e.setBuffer(x.sc.ref("braw").buf, x.sc.ref("braw").off, 2);
                e.setBuffer(x.sc.ref("kseg").buf, x.sc.ref("kseg").off, 3);
                e.setBuffer(scr.buf, scr.off, 4);
                const s = x.st.kdaState(@intCast(x.kda_li));
                e.setBytes(std.mem.asBytes(&s), 5);
                e.setBytes(std.mem.asBytes(&a.ptrs), 6);
                e.setBytes(std.mem.asBytes(&ca), 7);
                e.dispatchGroups(mtl.Size.of(x.g.c.kda_heads, ca.nc, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const p_kda_wy = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                e.setPipeline(x.k.kda_chunk_wy.?);
                e.setBuffer(x.sc.exl3_sc, 0, 0);
                e.setBytes(std.mem.asBytes(&ca), 1);
                e.dispatchGroups(mtl.Size.of(x.g.c.kda_heads, (ca.nc + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const p_kda_recur = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                const s = x.st.kdaState(@intCast(x.kda_li));
                e.setPipeline(x.k.kda_chunk_recur.?);
                e.setBuffer(x.sc.exl3_sc, 0, 0);
                e.setBuffer(x.sc.ref("kseg").buf, x.sc.ref("kseg").off, 1);
                e.setBytes(std.mem.asBytes(&s), 2);
                e.setBytes(std.mem.asBytes(&ca), 3);
                e.dispatchGroups(mtl.Size.of(8, x.g.c.kda_heads, 1), mtl.Size.of(64, 1, 1));
            }
        }.f);

        const p_kda_o = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("y"), a.o, x.sc.ref("delta"), x.rows_n, w, h, w, h, false);
            }
        }.f);

        const p_add_norm = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.kda_li];
                const h = x.g.c.hidden;
                x.k.addRmsNorm(e, x.sc.ref("x"), x.sc.ref("delta"), .{ .buf = l.post_norm }, x.sc.ref("xin"), x.rows_n, .{ .D = h, .x_stride = h, .y_stride = h, .eps = x.g.c.eps });
            }
        }.f);

        const p_rtr_sh = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), m.router, x.sc.ref("rlogits"), x.rows_n, h, x.g.c.experts, h, x.g.c.experts, true);
                if (m.shared) |sh| x.k.bf16NaxGuSwiglu(e, x.sc.ref("xin"), .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, x.sc.ref("dact"), .{ .rows = x.rows_n, .n = x.g.c.shared_inter, .k = h, .ldy = x.g.c.shared_inter, .limit = lim.shared });
                e.barrier();
                const bias_ref: Ref = .{ .buf = m.bias orelse x.g.zero_bias };
                x.k.routeLing(e, x.sc.ref("rlogits"), bias_ref, x.sc.ref("tids"), x.sc.ref("tw"), .{
                    .rows = @intCast(x.rows_n),
                    .ne = @intCast(x.g.c.experts),
                    .topk = @intCast(x.g.c.topk),
                    .ng = @intCast(x.g.c.n_group),
                    .keep = @intCast(x.g.c.topk_group),
                    .scale = x.g.c.routed_scale,
                });
            }
        }.f);

        const p_exl3_prep = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                x.k.exl3MoePrep(e, x.sc.ref("xin"), ex.slab, .{ .buf = ex.gate }, .{ .buf = ex.up }, ex.nax_cb, x.sc.ref("tids"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_exl3_body = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_exl3_body4 = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[4].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(4);
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_dense = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const d = &x.g.layers[0].mlp.dense;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(0);
                x.k.bf16NaxGuSwiglu(e, x.sc.ref("xin"), .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, x.sc.ref("dact"), .{ .rows = x.rows_n, .n = x.g.c.dense_inter, .k = h, .ldy = x.g.c.dense_inter, .limit = lim.dense });
                e.barrier();
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), d.down, x.sc.ref("delta"), x.rows_n, x.g.c.dense_inter, h, x.g.c.dense_inter, h, false);
            }
        }.f);

        const p_mla_full = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.mla_li];
                encodeLayer(x.k, x.g, x.sc, x.st, e, @intCast(x.mla_li), l, null, x.st.mlaCache(@intCast(x.mla_li)), x.rows_n, 1, x.sc.ref("mrows"), x.sc.ref("angles"));
            }
        }.f);

        const p_mla_attn = @max(0.0, p_mla_full - (p_add_norm + p_rtr_sh + p_exl3_prep + p_exl3_body4));
        const p_exl3_tot = p_exl3_body * 56.0 + p_exl3_body4 * 12.0;
        const p_sum = p_kda_in * n_kda + p_kda_chunk * n_kda + p_kda_o * n_kda + p_mla_attn * n_mla + p_dense * n_dense + p_add_norm * @as(f64, @floatFromInt(g.layers.len * 2)) + p_rtr_sh * n_moe + p_exl3_prep * n_moe + p_exl3_tot;
        std.log.info(
            "PREFILL PROFILE R={d}: kda_in={d:.1}ms kda_chunk={d:.1}ms (prep={d:.1} wy={d:.1} recur={d:.1}) kda_o={d:.1}ms mla_attn={d:.1}ms dense={d:.1}ms addnorm={d:.1}ms rtr_sh={d:.1}ms exl3_prep={d:.1}ms exl3_body={d:.1}ms (3bpw={d:.2}ms/L 4bpw={d:.2}ms/L) | sum={d:.1}ms ({d:.1} tok/s)",
            .{
                prows,
                p_kda_in * n_kda,
                p_kda_chunk * n_kda,
                p_kda_prep * n_kda,
                p_kda_wy * n_kda,
                p_kda_recur * n_kda,
                p_kda_o * n_kda,
                p_mla_attn * n_mla,
                p_dense * n_dense,
                p_add_norm * @as(f64, @floatFromInt(g.layers.len * 2)),
                p_rtr_sh * n_moe,
                p_exl3_prep * n_moe,
                p_exl3_tot,
                p_exl3_body,
                p_exl3_body4,
                p_sum,
                @as(f64, @floatFromInt(prows)) * 1000.0 / p_sum,
            },
        );
    }
    st.reset(0);
}
