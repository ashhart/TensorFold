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
    const x = nc.layer.Ctx{ .c = c, .k = k, .st = state, .sc = sc };
    const toks8 = [8]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046 };

    std.debug.print("\n=== Per-Component GPU Profile (exact BF16 + native MXFP4, avg of {d} iters) ===\n", .{iters});
    for ([_]u32{ 1, 3, 4, 5, 8 }) |rows| {
        try state.reset(0, stream.handle);
        try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, toks8[0..rows], stream);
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
                try k.gateDown(stream, sc.ref("x_shortcut"), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), .{ .K = H, .N_gate = c.experts, .N_down = c.latent, .rows = rows });
                try k.routeTopk(stream, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale });
                try k.dense(stream, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), false, .{ .K = c.latent, .N = H, .rows = rows, .x_stride = c.latent, .y_stride = H });
                try k.dense(stream, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), false, .{ .K = H, .N = c.moe_inter, .rows = rows, .x_stride = H, .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale });
                try k.dense(stream, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), false, .{ .K = c.moe_inter, .N = H, .rows = rows, .x_stride = c.moe_inter, .y_stride = H });
            };
        }
        try stream.synchronize();
        const moe_dense_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                const tbl = nc.kernels.Ref.fromBuf(m.table);
                if (rows == 1) {
                    try k.xpW1R1(stream, sc.ref("lat_in"), tbl, sc.ref("tids"), sc.ref("xp_act"), .{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = 1, .clamp_scale = c.clamp_scale });
                    try k.xpW2R1(stream, sc.ref("xp_act"), tbl, sc.ref("tids"), sc.ref("xp_out"), .{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = 1, .clamp_scale = 0.0 });
                    try k.xpCombineNormR1(stream, sc.ref("xp_out"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = 1, .clamp_scale = c.norm_eps });
                } else {
                    const pairs: u32 = rows * c.topk;
                    const max_slots: u32 = @min(pairs, c.experts);
                    try k.routePlan(stream, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{ .pairs = pairs, .experts = c.experts, .I = c.moe_inter, .L = c.latent });
                    try k.xpW1Rp4(stream, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, .{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = rows, .clamp_scale = c.clamp_scale });
                    try k.xpW2Rp4(stream, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, .{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 });
                    try k.xpCombineNorm(stream, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = c.norm_eps });
                }
            };
        }
        try stream.synchronize();
        const moe_xp_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            try k.dense(stream, sc.ref("h_final"), model.head.lm_head_lo, sc.ref("logits"), true, .{ .K = H, .N = model.head.lm_head_lo.rows(), .rows = rows, .x_stride = H, .y_stride = c.vocab });
            try k.dense(stream, sc.ref("h_final"), model.head.lm_head_hi, sc.ref("logits").at(@as(usize, model.head.lm_head_lo.rows()) * 4), true, .{ .K = H, .N = model.head.lm_head_hi.rows(), .rows = rows, .x_stride = H, .y_stride = c.vocab });
            try k.argmaxF32(stream, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), rows, c.vocab);
        }
        try stream.synchronize();
        const head_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        var head_fused_ms: f64 = 0;
        if (rows == 1) {
            t0 = nowNs(io);
            for (0..iters) |_| {
                _ = try k.lmheadArgmaxR1(stream, sc.ref("h_final"), model.head.lm_head_lo, model.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), .{ .K = H, .N = c.vocab, .rows = 1, .x_stride = H, .y_stride = c.vocab });
            }
            try stream.synchronize();
            head_fused_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
        }

        const sum = gdp_proj_ms + gdp_kern_ms + dsa_ms + dffn_ms + moe_dense_ms + moe_xp_ms + head_ms;
        std.debug.print("  rows={d}: gdp_proj={d:.2} gdp_kern={d:.2} dsa={d:.2} dffn={d:.2} moe_dn={d:.2} moe_xp={d:.2} head={d:.2} (fused_r1={d:.2}) | sum={d:.2} ms\n", .{
            rows, gdp_proj_ms, gdp_kern_ms, dsa_ms, dffn_ms, moe_dense_ms, moe_xp_ms, head_ms, head_fused_ms, sum,
        });
    }

    if (model.mtp != null) {
        const mr = sc.h_mtp_mrows.slice(nc.kernels.DsaRow)[0..1];
        mr[0] = .{ .slot = 0, .pos = 10 };
        try sc.mtp_mrows.uploadAsync(0, std.mem.sliceAsBytes(mr), stream.handle);
        try stream.synchronize();
        var t0 = nowNs(io);
        for (0..iters) |_| {
            try nc.forward.encodeMtpEx(model, k, state, sc, stream, sc.ref("ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), null, 1, 10);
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
        const pf_rows: u32 = 1024;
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
            const ca = nc.round.gdpChunkArgs(pf_rows, 0, c.norm_eps).args;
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
            try k.denseMat(stream, sc.ref("x_shortcut"), m.gate, sc.ref("rlogits"), sc.ref("lbf11_tmp_b"), true, .{ .K = H, .N = c.experts, .rows = pf_rows, .x_stride = H, .y_stride = c.experts });
            try k.routeTopk(stream, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), pf_rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale });
            try k.denseMat(stream, sc.ref("x_shortcut"), m.down_proj, sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), false, .{ .K = H, .N = c.latent, .rows = pf_rows, .x_stride = H, .y_stride = c.latent });
            try k.denseMat(stream, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{ .K = c.latent, .N = H, .rows = pf_rows, .x_stride = c.latent, .y_stride = H });
            try k.denseMat(stream, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), sc.ref("lbf11_tmp_a"), false, .{ .K = H, .N = c.moe_inter, .rows = pf_rows, .x_stride = H, .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale });
            try k.denseMat(stream, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), sc.ref("lbf11_tmp_a"), false, .{ .K = c.moe_inter, .N = H, .rows = pf_rows, .x_stride = c.moe_inter, .y_stride = H });
        };
        try stream.synchronize();
        const pf_moe_dn = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        for (model.blocks) |*blk| if (blk.ffn == .moe) {
            const m = &blk.ffn.moe;
            const tbl = nc.kernels.Ref.fromBuf(m.table);
            const pairs: u32 = pf_rows * c.topk;
            const max_tiles: u32 = @min(c.experts + pairs / 32 + 16, pairs);
            try k.routePlan(stream, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{ .pairs = pairs, .experts = c.experts, .I = c.moe_inter, .L = c.latent });
            try k.xpW1Mma(stream, sc.ref("lat_in"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_tiles, .{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = pf_rows, .clamp_scale = c.clamp_scale });
            try k.xpW2Mma(stream, sc.ref("xp_act"), tbl, sc.ref("xp_tiles"), sc.ref("nslots"), sc.ref("xp_out"), max_tiles, .{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = pf_rows, .clamp_scale = 0.0 });
            try k.xpCombineNorm(stream, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), .{ .K = c.latent, .N = c.latent, .topk = c.topk, .rows = pf_rows, .clamp_scale = c.norm_eps });
        };
        try stream.synchronize();
        const pf_moe_xp = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        const pf_sum = pf_gdp_proj + pf_gdp_chk + pf_dsa + pf_dffn + pf_moe_dn + pf_moe_xp;
        std.debug.print("  prefill 1024: gdp_proj={d:.1} gdp_chk={d:.1} dsa={d:.1} dffn={d:.1} moe_dn={d:.1} moe_xp={d:.1} | sum={d:.1} ms\n", .{
            pf_gdp_proj, pf_gdp_chk, pf_dsa, pf_dffn, pf_moe_dn, pf_moe_xp, pf_sum,
        });
    }
}
