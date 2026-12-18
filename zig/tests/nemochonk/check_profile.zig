//! Per-component decode and prefill micro-profiler for tf-nemochonk-check.
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");
const bench = @import("check_bench.zig");
const runCmd = bench.runCmd;
const nowNs = bench.nowNs;

pub fn runProfile(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    queue: mtl.Queue,
) !void {
    const H: usize = model.c.hidden;
    const c = &model.c;
    const iters: u32 = 5;
    std.debug.print("\n--- Per-Component Decode Profile (rows=1 vs rows=4, avg of {d} runs) ---\n", .{iters});

    for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |rows| {
        state.reset(0);
        const toks = [16]u32{ 1, 2599, 9056, 1398, 2599, 9056, 1398, 2599, 9056, 1398, 2599, 9056, 1398, 2599, 9056, 1398 };
        try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, toks[0..rows]);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = rows, .logits_only_argmax = true });
            enc.end();
            try runCmd(cb);
        }
        const x = nc.layer.Ctx{ .c = c, .k = k, .st = state, .sc = sc };

        var t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) nc.layer.runGdp(x, enc, blk.spec.gdp_idx, &blk.mixer.gdp);
            enc.end();
            try runCmd(cb);
        }
        const gdp_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .dsa) {
                const arena = state.dsa[blk.spec.dsa_idx];
                nc.layer.runDsa(x, enc, &blk.mixer.dsa, arena.kv, arena.ix, sc.ref("mrows"), rows, sc.max_pos, blk.spec.use_sparse);
            };
            enc.end();
            try runCmd(cb);
        }
        const dsa_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .dense) nc.layer.runDenseFfn(x, enc, &blk.ffn.dense, rows);
            enc.end();
            try runCmd(cb);
        }
        const dense_ffn_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .moe) nc.layer.runMoe(x, enc, &blk.ffn.moe, rows);
            enc.end();
            try runCmd(cb);
        }
        const moe_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            k.lmheadArgmax(enc, sc.ref("h_final"), model.head.lm_head, sc.ref("argmax_part"), sc.ref("tokens"), rows, @intCast(H), c.vocab);
            enc.end();
            try runCmd(cb);
        }
        const head_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = rows, .logits_only_argmax = true });
            enc.end();
            try runCmd(cb);
        }
        const full_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        var mtp_ms: f64 = 0;
        if (model.mtp != null and rows <= 5) {
            sc.mtp_mrows.slice(nc.kernels.DsaRow, 1)[0] = .{ .slot = 0, .pos = 0 };
            t0 = nowNs(io);
            for (0..iters) |_| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                nc.forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), sc.ref("tokens"), rows, rows - 1);
                enc.end();
                try runCmd(cb);
            }
            mtp_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
        }

        std.debug.print("  rows={d}: GDP({d})={d:.2}ms  DSA({d})={d:.2}ms  DenseFFN({d})={d:.2}ms  MoE({d})={d:.2}ms  LMHead={d:.2}ms  |  FullTarget={d:.2}ms  MTP(1+head)={d:.2}ms\n", .{
            rows, c.num_gdp, gdp_ms, c.num_dsa, dsa_ms, c.num_dense_ffn, dense_ffn_ms, c.num_moe, moe_ms, head_ms, full_ms, mtp_ms,
        });

        // Sub-breakdown
        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                k.denseWv(enc, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), false, .{ .K = @intCast(H), .N = c.gdpQkvgDbDim(), .rows = rows, .x_stride = @intCast(H), .y_stride = c.gdpQkvgDbDim() }, sc.ref("lbf11_xp"));
                k.denseWv(enc, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), false, .{ .K = c.gdpOutDim(), .N = @intCast(H), .rows = rows, .x_stride = c.gdpOutDim(), .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
            };
            enc.end();
            try runCmd(cb);
        }
        const gdp_proj_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                const gw = nc.kernels.GdpWeights{ .conv_q = g.conv_q.gpuAddress(), .conv_k = g.conv_k.gpuAddress(), .conv_v = g.conv_v.gpuAddress(), .A_log = g.A_log.gpuAddress(), .dt_bias = g.dt_bias.gpuAddress(), .o_norm = g.o_norm.gpuAddress() };
                k.gdpDec(enc, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, state.gdpState(blk.spec.gdp_idx), gw, .{ .log_rows = state.limits.log_rows, .eps = c.norm_eps, .h_num = c.gdp_heads, .decay_lower_bound = c.gdp_decay_lower_bound });
            };
            enc.end();
            try runCmd(cb);
        }
        const gdp_kern_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                k.denseWv(enc, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), false, .{ .K = @intCast(H), .N = c.moe_inter, .rows = rows, .x_stride = @intCast(H), .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale }, sc.ref("lbf11_xp"));
                k.denseWv(enc, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), false, .{ .K = c.moe_inter, .N = @intCast(H), .rows = rows, .x_stride = c.moe_inter, .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
            };
            enc.end();
            try runCmd(cb);
        }
        const moe_shared_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = nowNs(io);
        for (0..iters) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                if (rows <= 5) {
                    k.gateDown(enc, sc.ref("x_shortcut"), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), .{ .K = @intCast(H), .N_gate = c.experts, .N_down = c.latent, .rows = rows });
                } else {
                    k.denseWv(enc, sc.ref("x_shortcut"), m.gate, sc.ref("rlogits"), true, .{ .K = @intCast(H), .N = c.experts, .rows = rows, .x_stride = @intCast(H), .y_stride = c.experts }, sc.ref("lbf11_xp"));
                    k.denseWv(enc, sc.ref("x_shortcut"), m.down_proj, sc.ref("lat_in"), false, .{ .K = @intCast(H), .N = c.latent, .rows = rows, .x_stride = @intCast(H), .y_stride = c.latent }, sc.ref("lbf11_xp"));
                }
                k.routeTopk(enc, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale, .bias_on_logits = @intFromBool(c.router_bias_on_logits) });
                k.denseWv(enc, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), false, .{ .K = c.latent, .N = @intCast(H), .rows = rows, .x_stride = c.latent, .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
            };
            enc.end();
            try runCmd(cb);
        }
        const moe_dense_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        std.debug.print("    -> GDP split: proj={d:.2}ms  gdp_dec={d:.2}ms  |  MoE split: shared={d:.2}ms  gate+down+up={d:.2}ms  routed_xp~={d:.2}ms\n", .{
            gdp_proj_ms, gdp_kern_ms, moe_shared_ms, moe_dense_ms, moe_ms - moe_shared_ms - moe_dense_ms,
        });
    }

    // Profile PREFILL at chunk = sc.rows_max (e.g. 1024)!
    const pf_rows = sc.rows_max;
    std.debug.print("\n--- Per-Component Prefill Profile (1 chunk = {d} rows) ---\n", .{pf_rows});
    {
        const ptoks = try gpa.alloc(u32, pf_rows);
        defer gpa.free(ptoks);
        const seed = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
        for (ptoks, 0..) |*t, i| t.* = seed[i % seed.len];
        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = pf_rows, .commit = true }}, ptoks);
        const x = nc.layer.Ctx{ .c = c, .k = k, .st = state, .sc = sc };
        // Warm realistic activations & routing once!
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 0 });
            enc.end();
            try runCmd(cb);
        }
        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = pf_rows, .commit = true }}, ptoks);

        var t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                nc.layer.denseUnpack(k, enc, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), false, .{ .K = @intCast(H), .N = c.gdpQkvgDbDim(), .rows = pf_rows, .x_stride = @intCast(H), .y_stride = c.gdpQkvgDbDim() }, sc.ref("lbf11_xp"), sc.ref("lbf11_unpack"));
                k.denseWv(enc, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), false, .{ .K = c.gdpOutDim(), .N = @intCast(H), .rows = pf_rows, .x_stride = c.gdpOutDim(), .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
            };
            enc.end();
            try runCmd(cb);
        }
        const pf_gdp_proj = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                const gw = nc.kernels.GdpWeights{ .conv_q = g.conv_q.gpuAddress(), .conv_k = g.conv_k.gpuAddress(), .conv_v = g.conv_v.gpuAddress(), .A_log = g.A_log.gpuAddress(), .dt_bias = g.dt_bias.gpuAddress(), .o_norm = g.o_norm.gpuAddress() };
                const ca = nc.round.gdpChunkArgs(pf_rows, 0, c.norm_eps, c.gdp_heads, c.gdp_decay_lower_bound).args;
                k.gdpChunkNax(enc, sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), state.gdpState(blk.spec.gdp_idx), gw, ca);
            };
            enc.end();
            try runCmd(cb);
        }
        const pf_gdp_kern = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .dsa) {
                const arena = state.dsa[blk.spec.dsa_idx];
                nc.layer.runDsa(x, enc, &blk.mixer.dsa, arena.kv, arena.ix, sc.ref("mrows"), pf_rows, sc.max_pos, blk.spec.use_sparse);
            };
            enc.end();
            try runCmd(cb);
        }
        const pf_dsa = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .dense) nc.layer.runDenseFfn(x, enc, &blk.ffn.dense, pf_rows);
            enc.end();
            try runCmd(cb);
        }
        const pf_dffn = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .moe) {
                const m = &blk.ffn.moe;
                k.denseWv(enc, sc.ref("x_shortcut"), m.gate, sc.ref("rlogits"), true, .{ .K = @intCast(H), .N = c.experts, .rows = pf_rows, .x_stride = @intCast(H), .y_stride = c.experts }, sc.ref("lbf11_xp"));
                k.routeTopk(enc, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), pf_rows, .{ .experts = c.experts, .topk = c.topk, .routed_scale = c.routed_scale, .bias_on_logits = @intFromBool(c.router_bias_on_logits) });
                k.denseWv(enc, sc.ref("x_shortcut"), m.down_proj, sc.ref("lat_in"), false, .{ .K = @intCast(H), .N = c.latent, .rows = pf_rows, .x_stride = @intCast(H), .y_stride = c.latent }, sc.ref("lbf11_xp"));
                k.denseWv(enc, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), false, .{ .K = c.latent, .N = @intCast(H), .rows = pf_rows, .x_stride = c.latent, .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
                k.denseWv(enc, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), false, .{ .K = @intCast(H), .N = c.moe_inter, .rows = pf_rows, .x_stride = @intCast(H), .y_stride = c.moe_inter, .clamp_scale = c.clamp_scale }, sc.ref("lbf11_xp"));
                k.denseWv(enc, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), false, .{ .K = c.moe_inter, .N = @intCast(H), .rows = pf_rows, .x_stride = c.moe_inter, .y_stride = @intCast(H) }, sc.ref("lbf11_xp"));
            };
            enc.end();
            try runCmd(cb);
        }
        const pf_moe_dense = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.ffn == .moe) nc.layer.runMoe(x, enc, &blk.ffn.moe, pf_rows);
            enc.end();
            try runCmd(cb);
        }
        const pf_moe_all = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;

        var pf_g_qkv: f64 = 0;
        var pf_g_wy: f64 = 0;
        var pf_g_rec: f64 = 0;
        var pf_g_on: f64 = 0;
        const ca = nc.round.gdpChunkArgs(pf_rows, 0, model.c.norm_eps, c.gdp_heads, c.gdp_decay_lower_bound).args;
        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                enc.setPipeline(k.gdp_chunk_qkv.?);
                enc.setBuffer(sc.qkvg, 0, 0);
                enc.setBuffer(sc.gdp_chunk_scr, 0, 1);
                enc.setValue(state.gdpState(blk.spec.gdp_idx), 2);
                enc.setValue(nc.layer.gdpWeightsOf(g), 3);
                enc.setValue(ca, 4);
                enc.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
            };
            enc.end();
            try runCmd(cb);
        }
        pf_g_qkv = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                enc.setPipeline(k.gdp_chunk_wy.?);
                enc.setBuffer(sc.gdp_chunk_scr, 0, 0);
                enc.setValue(ca, 1);
                enc.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
            };
            enc.end();
            try runCmd(cb);
        }
        pf_g_wy = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                enc.setPipeline(k.gdp_chunk_recur_nax.?);
                enc.setBuffer(sc.qkvg, 0, 0);
                enc.setBuffer(sc.gdp_chunk_scr, 0, 1);
                enc.setBuffer(sc.gdp_u, 0, 2);
                enc.setValue(state.gdpState(blk.spec.gdp_idx), 3);
                enc.setValue(ca, 4);
                enc.dispatchGroups(mtl.Size.of(2, ca.h_num, 1), mtl.Size.of(128, 1, 1));
            };
            enc.end();
            try runCmd(cb);
        }
        pf_g_rec = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        t0 = nowNs(io);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            for (model.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                enc.setPipeline(k.gdp_onorm);
                enc.setBuffer(sc.gdp_u, 0, 0);
                enc.setBuffer(g.o_norm.buf, g.o_norm.off, 1);
                enc.setBuffer(sc.gdp_y, 0, 2);
                enc.setValue(ca.eps, 3);
                enc.dispatchGroups(mtl.Size.of(ca.h_num, ca.rows, 1), mtl.Size.of(32, 1, 1));
            };
            enc.end();
            try runCmd(cb);
        }
        pf_g_on = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
        std.debug.print("    -> GDP_nax split: qkv={d:.1}ms  wy={d:.1}ms  recur={d:.1}ms  onorm={d:.1}ms\n", .{ pf_g_qkv, pf_g_wy, pf_g_rec, pf_g_on });
        std.debug.print("  GDP_proj={d:.1}ms  GDP_nax={d:.1}ms  DSA({d})={d:.1}ms  DenseFFN({d})={d:.1}ms  MoE_dense={d:.1}ms  MoE_routed_nax~={d:.1}ms  |  Sum={d:.1}ms ({d:.0} tok/s)\n", .{
            pf_gdp_proj,
            pf_gdp_kern,
            c.num_dsa,
            pf_dsa,
            c.num_dense_ffn,
            pf_dffn,
            pf_moe_dense,
            pf_moe_all - pf_moe_dense,
            pf_gdp_proj + pf_gdp_kern + pf_dsa + pf_dffn + pf_moe_all,
            @as(f64, @floatFromInt(pf_rows)) / ((pf_gdp_proj + pf_gdp_kern + pf_dsa + pf_dffn + pf_moe_all) / 1e3),
        });
    }
}
