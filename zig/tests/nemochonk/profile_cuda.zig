//! Per-component CUDA timing profiler and prefill MMA-vs-Seq parity check for exact BF16 + native MXFP4.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");
const st_mod = @import("selftest_cuda.zig");

const compareF32 = st_mod.compareF32;
const compareBf16ToF32 = st_mod.compareBf16ToF32;
const nowNs = st_mod.nowNs;

pub fn checkPrefillMmaParity(
    gpa: std.mem.Allocator,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    stream: cuda.Stream,
) !void {
    const rows: u32 = 64;
    const H: usize = model.c.hidden;
    const V: usize = model.c.vocab;
    var ptoks: [64]u32 = undefined;
    const seed = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
    for (&ptoks, 0..) |*t, i| t.* = seed[i % seed.len];
    const next_t = [_]u32{1046};

    sc.force_seq_gdp = true;
    sc.force_rp4_moe = true;
    try state.reset(0, stream.handle);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks, stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();

    const ref_h_bf = try gpa.alloc(u16, H);
    defer gpa.free(ref_h_bf);
    try sc.h_final.download((rows - 1) * H * 2, std.mem.sliceAsBytes(ref_h_bf));
    const ref_h = try gpa.alloc(f32, H);
    defer gpa.free(ref_h);
    for (ref_h_bf, 0..) |b, i| ref_h[i] = st_mod.bf16ToF32(b);
    const ref_l = try gpa.alloc(f32, V);
    defer gpa.free(ref_l);
    try sc.logits.download(0, std.mem.sliceAsBytes(ref_l));
    var ref_top1: u32 = 0;
    try sc.tokens.download(0, std.mem.asBytes(&ref_top1));

    state.advance(0, rows, true, rows);
    try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &next_t, stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();
    const ref_l2 = try gpa.alloc(f32, V);
    defer gpa.free(ref_l2);
    try sc.logits.download(0, std.mem.sliceAsBytes(ref_l2));
    var ref_top2: u32 = 0;
    try sc.tokens.download(0, std.mem.asBytes(&ref_top2));

    sc.force_seq_gdp = false;
    sc.force_rp4_moe = false;
    try state.reset(0, stream.handle);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks, stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();

    const mma_h_bf = try gpa.alloc(u16, H);
    defer gpa.free(mma_h_bf);
    try sc.h_final.download((rows - 1) * H * 2, std.mem.sliceAsBytes(mma_h_bf));
    const mma_l = try gpa.alloc(f32, V);
    defer gpa.free(mma_l);
    try sc.logits.download(0, std.mem.sliceAsBytes(mma_l));
    var mma_top1: u32 = 0;
    try sc.tokens.download(0, std.mem.asBytes(&mma_top1));

    state.advance(0, rows, true, rows);
    try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &next_t, stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();
    const mma_l2 = try gpa.alloc(f32, V);
    defer gpa.free(mma_l2);
    try sc.logits.download(0, std.mem.sliceAsBytes(mma_l2));
    var mma_top2: u32 = 0;
    try sc.tokens.download(0, std.mem.asBytes(&mma_top2));

    const ph = compareBf16ToF32(mma_h_bf, ref_h);
    const pl = compareF32(mma_l, ref_l);
    const pl2 = compareF32(mma_l2, ref_l2);
    std.debug.print("\n--- Prefill cuBLAS+ChunkGDP+DsaMMA vs Seq Parity (rows={d} + 1 decode) ---\n", .{rows});
    std.debug.print("  prefill_last: h_cos={d:.6} logits_cos={d:.6} max_abs={d:.4} top1={d} vs {d}\n", .{
        ph.cos, pl.cos, pl.max_abs, mma_top1, ref_top1,
    });
    std.debug.print("  after_state:  logits_cos={d:.6} max_abs={d:.4} top2={d} vs {d}\n", .{
        pl2.cos, pl2.max_abs, mma_top2, ref_top2,
    });
}

pub fn runComponentProfile(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    stream: cuda.Stream,
) !void {
    const c = &model.c;
    const H: u32 = c.hidden;
    const iters: u32 = 6;
    const x = nc.layer.Ctx{ .c = c, .m = model, .k = k, .st = state, .sc = sc };
    const toks16 = [16]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339, 1327, 24996, 11205, 1044, 1398, 1046, 1327 };

    std.debug.print("\n=== Per-Component GPU Profile (exact BF16 + native MXFP4, avg of {d} iters) ===\n", .{iters});
    for ([_]u32{ 1, 4, 8, 12, 16 }) |rows| {
        try state.reset(0, stream.handle);
        try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, toks16[0..rows], stream);
        try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = rows });
        try stream.synchronize();

        var t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                try k.dense(stream, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), false, .{
                    .K = H,
                    .N = c.gdpQkvgDbDim(),
                    .rows = rows,
                    .x_stride = H,
                    .y_stride = c.gdpQkvgDbDim(),
                });
                try k.dense(stream, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), false, .{
                    .K = c.gdpOutDim(),
                    .N = H,
                    .rows = rows,
                    .x_stride = c.gdpOutDim(),
                    .y_stride = H,
                });
            };
        }
        try stream.synchronize();
        const gdp_proj_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                const gw = nc.kernels.GdpWeights{
                    .conv_q = g.conv_q.ptr,
                    .conv_k = g.conv_k.ptr,
                    .conv_v = g.conv_v.ptr,
                    .A_log = g.A_log.ptr,
                    .dt_bias = g.dt_bias.ptr,
                    .o_norm = g.o_norm.ptr,
                };
                const ga = nc.kernels.GdpArgs{ .log_rows = state.limits.log_rows, .eps = c.norm_eps };
                if (sc.gdp_commit_nokept and rows <= 4) {
                    try k.gdpDec4Commit(stream, sc.ref("qkvg"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg"), state.gdpState(blk.spec.gdp_idx, sc.ref("gdp_chunk_scr").ptr), gw, ga);
                } else {
                    try k.gdpDec(stream, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, state.gdpState(blk.spec.gdp_idx, sc.ref("gdp_chunk_scr").ptr), gw, ga);
                }
            };
        }
        try stream.synchronize();
        const gdp_kern_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.mixer == .dsa) {
                const arena = state.dsa[blk.spec.dsa_idx];
                try nc.layer.runDsa(x, stream, &blk.mixer.dsa, arena.kv, arena.ix, sc.ref("mrows"), rows, sc.max_pos, blk.spec.use_sparse);
            };
        }
        try stream.synchronize();
        const dsa_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.ffn == .dense) try nc.layer.runDenseFfn(x, stream, &blk.ffn.dense, rows);
        }
        try stream.synchronize();
        const dffn_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                try k.gateDown(stream, sc.ref("x_shortcut"), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), .{ .K = H, .N_gate = c.experts, .N_down = c.latent, .rows = rows });
                try k.routeTopk(stream, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale });
                try k.dense(stream, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), false, .{ .K = c.latent, .N = H, .rows = rows, .x_stride = c.latent, .y_stride = H });
                if (m.shared_w1 == .exl3 and m.shared_w2 == .exl3) {
                    try nc.kernels_exl3.Ops.denseFfn(k, stream, sc.ref("x_ffn"), m.shared_w1.exl3, m.shared_w2.exl3, sc.ref("s_out"), sc.exl3Refs(), sc.ref("sh_act"), rows, c.clamp_scale);
                } else {
                    try k.dense(stream, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), false, .{ .K = H, .N = c.moe_inter, .rows = rows, .x_stride = H, .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale });
                    try k.dense(stream, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), false, .{ .K = c.moe_inter, .N = H, .rows = rows, .x_stride = c.moe_inter, .y_stride = H });
                }
            };
        }
        try stream.synchronize();
        const moe_dense_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                if (m.exl3_moe) |*em| {
                    try nc.kernels_exl3.Ops.routedMoeLocal(k, stream, sc.ref("lat_in"), sc.ref("tids"), sc.ref("tw"), em, sc.exl3MoeRefs(), rows, c.latent, c.experts, c.topk, c.clamp_scale);
                    try nc.kernels_exl3.Ops.rmsNormF32ToBf16(k.exl3Funcs().?, stream, sc.ref("lat_sum"), m.expert_norm, sc.ref("lat_norm"), rows, c.latent, 0, c.latent, c.norm_eps);
                    continue;
                }
                const tbl = nc.kernels.Ref.fromBuf(m.table.?);
                const up_a = nc.kernels.XpArgs{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = rows, .clamp_scale = c.clamp_scale };
                const dn_a = nc.kernels.XpArgs{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 };
                if (rows == 1) {
                    try k.xpW1R1(stream, sc.ref("lat_in"), tbl, sc.ref("tids"), sc.ref("xp_act"), up_a);
                    try k.xpW2R1(stream, sc.ref("xp_act"), tbl, sc.ref("tids"), sc.ref("xp_out"), dn_a);
                    try k.xpCombineNormR1(stream, sc.ref("xp_out"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = 1, .clamp_scale = c.norm_eps });
                } else if (rows <= 8) {
                    const pairs: u32 = rows * c.topk;
                    const max_slots: u32 = @min(pairs, c.experts);
                    try k.routePlan(stream, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{ .pairs = pairs, .experts = c.experts, .I = c.moe_inter, .L = c.latent });
                    try k.xpW1Rp4(stream, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, up_a, false);
                    try k.xpW2Rp4(stream, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, dn_a, false);
                    try k.xpCombineNorm(stream, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = c.norm_eps });
                } else {
                    const pairs: u32 = rows * c.topk;
                    const max_slots: u32 = @min(pairs, c.experts);
                    const max_m5: u32 = @min(c.experts, pairs / 5);
                    try k.routePlanBuckets(stream, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{ .pairs = pairs, .experts = c.experts, .I = c.moe_inter, .L = c.latent, .b_stride = sc.tiles_stride, .verify_mode = 1 });
                    try k.xpW1Rp4(stream, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, up_a, true);
                    try k.xpW1MmaBucket(stream, 0, sc.ref("lat_in"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_m5, up_a);
                    try k.xpW2Rp4(stream, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, dn_a, true);
                    try k.xpW2MmaBucket(stream, 0, sc.ref("xp_act"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("xp_out"), max_m5, dn_a);
                    try k.xpCombineNorm(stream, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = c.norm_eps });
                }
            };
        }
        try stream.synchronize();
        const moe_xp_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            if (rows == 1) {
                _ = try k.lmheadArgmaxR1(stream, sc.ref("h_final"), model.head.lm_head_lo, model.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), .{ .K = H, .N = c.vocab, .rows = 1, .x_stride = H, .y_stride = c.vocab });
            } else {
                _ = try k.lmheadArgmaxMr(stream, sc.ref("h_final"), model.head.lm_head_lo, model.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), .{ .K = H, .N = c.vocab, .rows = rows, .x_stride = H, .y_stride = c.vocab });
            }
        }
        try stream.synchronize();
        const head_fused_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        const sum = gdp_proj_ms + gdp_kern_ms + dsa_ms + dffn_ms + moe_dense_ms + moe_xp_ms + head_fused_ms;
        std.debug.print("  rows={d:>2}: gdp_proj={d:.2} gdp_kern={d:.2} dsa={d:.2} dffn={d:.2} moe_dn={d:.2} moe_xp={d:.2} head_fus={d:.2} | sum={d:.2} ms\n", .{
            rows, gdp_proj_ms, gdp_kern_ms, dsa_ms, dffn_ms, moe_dense_ms, moe_xp_ms, head_fused_ms, sum,
        });
    }

    if (model.mtp != null) {
        const mr = sc.h_mtp_mrows.slice(nc.kernels.DsaRow)[0..1];
        mr[0] = .{ .slot = 0, .pos = 10 };
        try sc.mtp_mrows.uploadAsync(0, std.mem.sliceAsBytes(mr), stream.handle);
        try stream.synchronize();
        var t0 = nowNs(io);
        for (0..iters) |_| {
            try nc.forward.encodeMtpEx(model, k, state, sc, stream, sc.ref("ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), null, 1, 10, .{});
        }
        try stream.synchronize();
        const mtp_body_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        if (model.head.draft_lm_head) |dh| {
            t0 = nowNs(io);
            for (0..iters) |_| {
                _ = try k.lmheadArgmaxR1(stream, sc.ref("mtp_h_out"), dh, null, model.head.draft_lut, sc.ref("argmax_part"), sc.ref("tokens"), .{ .K = H, .N = dh.rows(), .rows = 1, .x_stride = H, .y_stride = dh.rows() });
            }
            try stream.synchronize();
            const mtp_head_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  MTP r=1 (ASCII_32K LBF11): body={d:.2} + head={d:.2} = {d:.2} ms/step\n", .{
                mtp_body_ms, mtp_head_ms, mtp_body_ms + mtp_head_ms,
            });
        }
        for ([_]u32{ 65536, c.vocab }) |dv| {
            const w_hi: ?nc.kernels.DenseWeight = if (dv <= model.head.lm_head_lo.rows()) null else model.head.lm_head_hi;
            t0 = nowNs(io);
            for (0..iters) |_| {
                _ = try k.lmheadArgmaxR1(stream, sc.ref("mtp_h_out"), model.head.lm_head_lo, w_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), .{ .K = H, .N = dv, .rows = 1, .x_stride = H, .y_stride = dv });
            }
            try stream.synchronize();
            const mtp_head_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  MTP r=1 (draft_vocab={d:>6}): body={d:.2} + lbf11_head={d:.2} = {d:.2} ms/step\n", .{
                dv, mtp_body_ms, mtp_head_ms, mtp_body_ms + mtp_head_ms,
            });
        }
    }

    {
        const pf_rows: u32 = sc.rows_max;
        const ptoks = try gpa.alloc(u32, pf_rows);
        defer gpa.free(ptoks);
        const seed = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339, 1327, 24996, 11205 };
        for (ptoks, 0..) |*t, i| t.* = seed[i % seed.len];
        try state.reset(0, stream.handle);
        try sc.load(state, &.{.{ .slot = 0, .rows = pf_rows, .commit = true }}, ptoks, stream);
        try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
        try stream.synchronize();

        var t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.mixer == .gdp) {
            const g = &blk.mixer.gdp;
            try k.denseMat(stream, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), sc.ref("lbf11_tmp_a"), false, .{ .K = H, .N = c.gdpQkvgDbDim(), .rows = pf_rows, .x_stride = H, .y_stride = c.gdpQkvgDbDim() });
            try k.denseMat(stream, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), sc.ref("lbf11_tmp_a"), false, .{ .K = c.gdpOutDim(), .N = H, .rows = pf_rows, .x_stride = c.gdpOutDim(), .y_stride = H });
        };
        try stream.synchronize();
        const pf_gdp_proj = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.mixer == .gdp) {
            const g = &blk.mixer.gdp;
            const gw = nc.kernels.GdpWeights{ .conv_q = g.conv_q.ptr, .conv_k = g.conv_k.ptr, .conv_v = g.conv_v.ptr, .A_log = g.A_log.ptr, .dt_bias = g.dt_bias.ptr, .o_norm = g.o_norm.ptr };
            const ca = nc.round.gdpChunkArgs(pf_rows, 0, c.norm_eps, c.gdp_heads).args;
            try k.gdpChunkMma(stream, sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), state.gdpState(blk.spec.gdp_idx, sc.ref("gdp_chunk_scr").ptr), gw, ca);
        };
        try stream.synchronize();
        const pf_gdp_chk = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.mixer == .dsa) {
            const arena = state.dsa[blk.spec.dsa_idx];
            try nc.layer.runDsa(x, stream, &blk.mixer.dsa, arena.kv, arena.ix, sc.ref("mrows"), pf_rows, sc.max_pos, blk.spec.use_sparse);
        };
        try stream.synchronize();
        const pf_dsa = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.ffn == .dense) try nc.layer.runDenseFfn(x, stream, &blk.ffn.dense, pf_rows);
        try stream.synchronize();
        const pf_dffn = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.ffn == .moe) {
            const m = &blk.ffn.moe;
            try k.gateDown(stream, sc.ref("x_shortcut"), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), .{ .K = H, .N_gate = c.experts, .N_down = c.latent, .rows = pf_rows });
            try k.routeTopk(stream, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), pf_rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale });
            try k.denseMat(stream, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{ .K = c.latent, .N = H, .rows = pf_rows, .x_stride = c.latent, .y_stride = H });
            if (m.shared_w1 == .exl3 and m.shared_w2 == .exl3) {
                try nc.kernels_exl3.Ops.denseFfn(k, stream, sc.ref("x_ffn"), m.shared_w1.exl3, m.shared_w2.exl3, sc.ref("s_out"), sc.exl3Refs(), sc.ref("sh_act"), pf_rows, c.clamp_scale);
            } else {
                try k.denseMat(stream, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), sc.ref("lbf11_tmp_a"), false, .{ .K = H, .N = c.moe_inter, .rows = pf_rows, .x_stride = H, .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale });
                try k.denseMat(stream, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), sc.ref("lbf11_tmp_a"), false, .{ .K = c.moe_inter, .N = H, .rows = pf_rows, .x_stride = c.moe_inter, .y_stride = H });
            }
        };
        try stream.synchronize();
        const pf_moe_dn = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.ffn == .moe) {
            const m = &blk.ffn.moe;
            if (m.exl3_moe) |*em| {
                try nc.kernels_exl3.Ops.routedMoeLocal(k, stream, sc.ref("lat_in"), sc.ref("tids"), sc.ref("tw"), em, sc.exl3MoeRefs(), pf_rows, c.latent, c.experts, c.topk, c.clamp_scale);
                try nc.kernels_exl3.Ops.rmsNormF32ToBf16(k.exl3Funcs().?, stream, sc.ref("lat_sum"), m.expert_norm, sc.ref("lat_norm"), pf_rows, c.latent, 0, c.latent, c.norm_eps);
                continue;
            }
            const tbl = nc.kernels.Ref.fromBuf(m.table.?);
            const pairs: u32 = pf_rows * c.topk;
            const up_a = nc.kernels.XpArgs{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = pf_rows, .clamp_scale = c.clamp_scale };
            const dn_a = nc.kernels.XpArgs{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = pf_rows, .clamp_scale = 0.0 };
            const sb = @as(usize, sc.tiles_stride) * 16;
            const max_t = [3]u32{ @min(c.experts, pairs), @min(c.experts, pairs / 17), pairs / 33 };
            try k.routePlanBuckets(stream, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{ .pairs = pairs, .experts = c.experts, .I = c.moe_inter, .L = c.latent, .b_stride = sc.tiles_stride, .verify_mode = 0 });
            try k.xpGatherX(stream, sc.ref("lat_in"), sc.ref("pairs"), sc.ref("xp_out"), up_a);
            inline for (0..3) |b| try k.xpW1MmaBucket(stream, b, sc.ref("xp_out"), tbl, sc.ref("xp_tiles").at(b * sb), sc.ref("nslots"), null, sc.ref("xp_act"), max_t[b], up_a);
            inline for (0..3) |b| try k.xpW2MmaBucket(stream, b, sc.ref("xp_act"), tbl, sc.ref("xp_tiles").at(b * sb), sc.ref("nslots"), sc.ref("xp_out"), max_t[b], dn_a);
            try k.xpCombineNorm(stream, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = pf_rows, .clamp_scale = c.norm_eps });
        };
        try stream.synchronize();
        const pf_moe_xp = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        const pf_sum = pf_gdp_proj + pf_gdp_chk + pf_dsa + pf_dffn + pf_moe_dn + pf_moe_xp;
        std.debug.print("  prefill {d}: gdp_proj={d:.1} gdp_chk={d:.1} dsa={d:.1} dffn={d:.1} moe_dn={d:.1} moe_xp={d:.1} | sum={d:.1} ms\n", .{
            pf_rows, pf_gdp_proj, pf_gdp_chk, pf_dsa, pf_dffn, pf_moe_dn, pf_moe_xp, pf_sum,
        });
    }
}

pub fn runPrefillAndVerifySuite(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    graphs: *nc.forward.GraphCache,
    stream: cuda.Stream,
) !void {
    const seed = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339, 1327, 24996, 11205 };
    const max_len: u32 = 12288;
    const ptoks = try gpa.alloc(u32, max_len);
    defer gpa.free(ptoks);
    for (ptoks, 0..) |*t, i| t.* = seed[i % seed.len];

    std.debug.print("\n=== Prefill Suite (chunk={d}, max_ctx={d}) ===\n", .{ sc.rows_max, state.limits.max_ctx });
    // Warmup one chunk.
    try state.reset(0, stream.handle);
    try sc.load(state, &.{.{ .slot = 0, .rows = @min(sc.rows_max, 512), .commit = true }}, ptoks[0..@min(sc.rows_max, 512)], stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();

    for ([_]u32{ 2048, 4096, 12288 }) |plen| {
        if (plen > state.limits.max_ctx) continue;
        try state.reset(0, stream.handle);
        try stream.synchronize();
        const t0 = nowNs(io);
        var pos: u32 = 0;
        while (pos < plen) {
            const ch = @min(sc.rows_max, plen - pos);
            const is_last = (pos + ch == plen);
            try sc.load(state, &.{.{ .slot = 0, .rows = ch, .commit = true }}, ptoks[pos .. pos + ch], stream);
            try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = if (is_last) 1 else 0 });
            state.advance(0, ch, true, ch);
            pos += ch;
        }
        try stream.synchronize();
        const ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        std.debug.print("[MEASURED] Prefill {d:>5} tok (chunk={d}): {d:.1} ms ({d:.1} tok/s)\n", .{
            plen, sc.rows_max, ms, @as(f64, @floatFromInt(plen)) / (ms / 1e3),
        });
    }

    // 12K Sparse DSA breakdown on last chunk (pos = 12288 - chunk .. 12288, active_len = 12288).
    if (state.limits.max_ctx >= 12288) {
        const ch = sc.rows_max;
        state.streams[0].pos = 12288 - ch;
        state.streams[0].kept = 0;
        try sc.load(state, &.{.{ .slot = 0, .rows = ch, .commit = true }}, ptoks[0..ch], stream);
        try stream.synchronize();
        const x = nc.layer.Ctx{ .c = &model.c, .m = model, .k = k, .st = state, .sc = sc };
        var dsa_ms_tot: f64 = 0;
        const t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.mixer == .dsa) {
            const arena = state.dsa[blk.spec.dsa_idx];
            try nc.layer.runDsa(x, stream, &blk.mixer.dsa, arena.kv, arena.ix, sc.ref("mrows"), ch, sc.max_pos, blk.spec.use_sparse);
        };
        try stream.synchronize();
        dsa_ms_tot = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        std.debug.print("[MEASURED] 12K Last-Chunk ({d} rows, active=12288) 8x DSA total: {d:.1} ms\n", .{ ch, dsa_ms_tot });
    }

    std.debug.print("\n=== Target Verify Latency Sweep (72L + LMHead, Graphs={}) ===\n", .{graphs.enabled});
    const toks16 = [16]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339, 1327, 24996, 11205, 1044, 1398, 1046, 1327 };
    const iters: u32 = 8;
    for ([_]u32{ 1, 2, 3, 4, 5, 8, 12, 16 }) |rows| {
        graphs.deinit();
        try state.reset(0, stream.handle);
        try sc.load(state, &.{.{ .slot = 0, .rows = 16, .commit = true }}, &toks16, stream);
        try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
        try stream.synchronize();
        state.advance(0, 16, true, 16);

        // Warmup 2x (captures CUDA Graph when supported).
        for (0..2) |_| {
            if (rows == 1) {
                try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, toks16[0..1], stream);
                try graphs.runTargetDecode1(model, k, state, sc, stream, true, null, .{});
            } else {
                try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = false }}, toks16[0..rows], stream);
                try graphs.runVerifySingle(model, k, state, sc, stream, rows, true, null, .{});
            }
            try stream.synchronize();
            state.streams[0].pos = 16;
            state.streams[0].kept = 0;
        }
        const t0 = nowNs(io);
        for (0..iters) |_| {
            if (rows == 1) {
                try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, toks16[0..1], stream);
                try graphs.runTargetDecode1(model, k, state, sc, stream, true, null, .{});
            } else {
                try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = false }}, toks16[0..rows], stream);
                try graphs.runVerifySingle(model, k, state, sc, stream, rows, true, null, .{});
            }
            try stream.synchronize();
            state.streams[0].pos = 16;
            state.streams[0].kept = 0;
        }
        const ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
        std.debug.print("[MEASURED] Target Verify T={d:>2}: {d:.2} ms (graphed={})\n", .{ rows, ms, graphs.len > 0 });
    }
    graphs.deinit();
}
