//! Prompt-stage profiler helper for `tf-glm-dsa-run` (split from `glm_dsa_run.zig` under the 600-line lean cap).
const std = @import("std");
const tf = @import("tensorfold");
const g = tf.glm_dsa;

fn timeCb(e: *g.engine.Engine, cb: @TypeOf(e.queue.commandBuffer())) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("profile GPU failure: {s}", .{msg});
        return error.GpuFailure;
    }
    return (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
}

pub fn profilePrompt(e: *g.engine.Engine, prompt: []const u32) !void {
    const mtl = @import("metal");
    const ly = g.layer;
    const lp = g.layer_prompt;
    const kn = g.kernels;
    const m = &e.m;
    const c = &m.c;
    const hid = c.hidden;
    const nh = c.localHeads();
    const R = g.gpu.max_rows;

    const rows: u32 = g.gpu.prompt_rows;
    try g.follow.begin(e, 0, prompt);
    var at: u32 = 0;
    while (at + rows <= prompt.len) : (at += rows) {
        _ = try g.follow.chunk(e, 0, at, rows, false);
    }
    const pos0: u32 = at - rows;
    const q = &e.q;
    var s0 = e.s;
    s0.rows = e.pass[0].rows;
    const t = kn.Ref{ .buf = q.rows };

    // Time each stage on L0 (full+dense), L1 (shared+dense), L3 (full+exl3_moe)
    var st_full: [8]f64 = @splat(0);
    var st_shared: [8]f64 = @splat(0);
    var st_dense_mlp: f64 = 0;
    var st_route: f64 = 0;
    var st_shared_mlp: f64 = 0;
    var st_exl3_rot: f64 = 0;
    var st_exl3_gu: f64 = 0;
    var st_exl3_sw: f64 = 0;
    var st_exl3_down: f64 = 0;
    var st_exl3_comb: f64 = 0;

    const L0 = &m.layers[0];
    const L1 = &m.layers[1];
    const L3 = &m.layers[3];
    const reps: usize = 2;
    for (0..reps) |_| {
        inline for (.{ .{ L0, &st_full }, .{ L1, &st_shared } }) |pair| {
            const L = pair[0];
            const dst = pair[1];
            const a0 = L.w.attn;
            const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .q_stride = nh * c.qHead(), .kvb_bf16 = @intFromBool(a0.kvb_bf16), .kv_fp8 = @intFromBool(L.kv_fp8), .kvb = a0.kvb_w, .kvb_scale = a0.kvb_s };
            var mp = ma;
            mp.q_stride = c.q_lora;
            const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .k_col = g.weights.wk_col, .w_col = g.weights.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s0.context, .kv_fp8 = @intFromBool(L.kv_fp8), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L.k.dense(L.groups[ly.Layer.x_g]), .{ .buf = q.proj }, rows, hid, g.weights.proj_width, true);
                enc.end();
                dst[0] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.prep(&m.K.k, enc, .{ .buf = q.proj }, L.k.at(a0.q_norm), L.k.at(a0.kv_norm), .{ .buf = m.K.inv }, t, mp, .{ .buf = q.q_resid }, .{ .buf = L.cache });
                if (L.w.full) kn.indexKey(&m.K.k, enc, .{ .buf = q.proj }, L.k.at(a0.k_norm), L.k.at(a0.k_bias), .{ .buf = m.K.inv }, t, ia, .{ .buf = L.index_cache.? });
                enc.end();
                dst[1] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.q_resid }, L.k.dense(L.groups[ly.Layer.q_b_g]), .{ .buf = q.qq }, rows, c.q_lora, nh * c.qHead(), true);
                if (L.w.full) kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.q_resid }, L.k.dense(L.groups[ly.Layer.wq_b_g]), .{ .buf = q.qidx }, rows, c.q_lora, c.i_heads * c.i_dim, true);
                enc.end();
                dst[2] += try timeCb(e, cb);
            }
            if (L.w.full) {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                var ik: u32 = 0;
                while (ik < rows) : (ik += R) {
                    var iak = ia;
                    iak.rows = @min(R, rows - ik);
                    const tk: kn.Ref = .{ .buf = q.rows, .off = @as(usize, ik) * @sizeOf(kn.Row) };
                    kn.indexTopk(&m.K.k, enc, .{ .buf = q.qidx, .off = @as(usize, ik) * c.i_heads * c.i_dim * 4 }, .{ .buf = q.proj, .off = @as(usize, ik) * g.weights.proj_width * 4 }, .{ .buf = L.index_cache.? }, tk, iak, .{ .buf = s0.score }, .{ .buf = m.K.inv }, .{ .buf = q.keys }, pos0 + ik + iak.rows - 1);
                    enc.barrier();
                }
                enc.end();
                dst[3] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.absorbPromptBf16(&m.K.k, enc, .{ .buf = q.qq }, L.k.bytes, t, ma, .{ .buf = q.qlat }, .{ .buf = q.qrope }, .{ .buf = m.K.inv });
                enc.end();
                dst[4] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.attendPromptBf16(&m.K.k, enc, .{ .buf = q.qlat }, .{ .buf = q.qrope }, t, .{ .buf = q.keys }, .{ .buf = L.cache }, ma, .{ .buf = q.olat });
                enc.end();
                dst[5] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.olat }, L.k.dense(L.groups[ly.Layer.uv_g]), .{ .buf = q.o }, rows, nh * c.kv_lora, nh * c.v_dim, true);
                enc.end();
                dst[6] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.o }, L.k.dense(L.groups[ly.Layer.o_g]), .{ .buf = q.y }, rows, nh * c.v_dim, hid, true);
                enc.end();
                dst[7] += try timeCb(e, cb);
            }
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = e.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            try lp.denseMlp(&m.K, L0, q, enc, c, rows, .{ .buf = q.x }, .{ .buf = q.y });
            enc.end();
            st_dense_mlp += try timeCb(e, cb);
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = e.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            try lp.route(&m.K, L3, &s0, q, enc, c, rows, .{ .buf = q.x });
            enc.end();
            st_route += try timeCb(e, cb);
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const inter = c.moe_inter;
            const cb = e.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L3.k.dense(L3.groups[ly.Layer.mlp_gate_g]), .{ .buf = q.gu }, rows, hid, 2 * inter, true);
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L3.k.dense(L3.groups[ly.Layer.mlp_up_g]), .{ .buf = q.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
            enc.barrier();
            kn.siluMul(&m.K.k, enc, .{ .buf = q.gu }, .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, .{ .buf = q.act }, rows);
            enc.barrier();
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.act }, L3.k.dense(L3.groups[ly.Layer.mlp_down_g]), .{ .buf = q.exl3_shared }, rows, inter, hid, true);
            enc.end();
            st_shared_mlp += try timeCb(e, cb);
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const exm = &(L3.exl3.?);
            const inter = c.moe_inter;
            const pairs: u32 = rows * c.topk;
            const gate_ref: kn.Ref = .{ .buf = q.gu, .off = 0 };
            const up_ref: kn.Ref = .{ .buf = q.gu, .off = @as(usize, g.gpu.prompt_rows) * c.topk * inter * 4 };
            const down_ref: kn.Ref = .{ .buf = q.z, .off = 0 };
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                exm.useResources(enc);
                kn.exl3GroupPrompt(&m.K.k, enc, .{ .buf = q.pick }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, .{ .buf = q.exl3_meta }, .{ .pairs = pairs, .cap = g.gpu.prompt_rows, .experts = c.experts, .gu_tiles = inter / 32, .down_tiles = hid / 32 });
                kn.exl3RotateInGu(&m.K.k, enc, .{ .buf = q.x }, .{ .buf = q.pick }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = q.exl3_rot_g }, .{ .buf = q.exl3_rot_u }, .{ .k = hid, .pairs = pairs, .topk = c.topk });
                enc.end();
                st_exl3_rot += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                exm.useResources(enc);
                kn.exl3MatmulGu2M5Prompt(&m.K.k, enc, .{ .buf = q.exl3_rot_g }, .{ .buf = q.exl3_rot_u }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, q.exl3_meta, gate_ref, up_ref, .{ .k = hid, .n = inter, .cap = g.gpu.prompt_rows, .experts = c.experts });
                enc.end();
                st_exl3_gu += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                exm.useResources(enc);
                kn.exl3SwigluRot(&m.K.k, enc, gate_ref, up_ref, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = exm.descs[2] }, .{ .buf = q.pick }, .{ .buf = q.exl3_rot_d }, .{ .inter = inter, .pairs = pairs });
                enc.end();
                st_exl3_sw += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                exm.useResources(enc);
                kn.exl3MatmulDownM5Prompt(&m.K.k, enc, .{ .buf = q.exl3_rot_d }, .{ .buf = exm.descs[2] }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, q.exl3_meta, down_ref, .{ .k = inter, .n = hid, .cap = g.gpu.prompt_rows, .experts = c.experts });
                enc.end();
                st_exl3_down += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                exm.useResources(enc);
                kn.exl3DownCombine(&m.K.k, enc, down_ref, .{ .buf = exm.descs[2] }, .{ .buf = q.pick }, .{ .buf = q.wts8 }, .{ .buf = q.exl3_shared }, .{ .buf = q.y }, .{ .hidden = hid, .rows = rows, .topk = c.topk });
                enc.end();
                st_exl3_comb += try timeCb(e, cb);
            }
        }
    }
    const r_f: f64 = @floatFromInt(reps);
    for (&st_full) |*v| v.* /= r_f;
    for (&st_shared) |*v| v.* /= r_f;
    st_dense_mlp /= r_f;
    st_route /= r_f;
    st_shared_mlp /= r_f;
    st_exl3_rot /= r_f;
    st_exl3_gu /= r_f;
    st_exl3_sw /= r_f;
    st_exl3_down /= r_f;
    st_exl3_comb /= r_f;

    var sum_f: f64 = 0;
    for (st_full) |v| sum_f += v;
    var sum_s: f64 = 0;
    for (st_shared) |v| sum_s += v;
    const exl3_tot = st_exl3_rot + st_exl3_gu + st_exl3_sw + st_exl3_down + st_exl3_comb;
    const tot78 = 21.0 * sum_f + 57.0 * sum_s + 3.0 * st_dense_mlp + 75.0 * (st_route + st_shared_mlp + exl3_tot);
    std.debug.print("\n=== PROMPT {d}-ROW PROFILE @ pos0={d} (ms/layer -> 78L proj) ===\n", .{ rows, pos0 });
    std.debug.print("  attn FULL  (x21): x_g={d:.2}({d:.0}) prep={d:.2}({d:.0}) qb+wqb={d:.2}({d:.0}) idxTopk={d:.2}({d:.0}) abs={d:.2}({d:.0}) att={d:.2}({d:.0}) uv={d:.2}({d:.0}) o={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_full[0], st_full[0] * 21, st_full[1], st_full[1] * 21, st_full[2], st_full[2] * 21, st_full[3], st_full[3] * 21, st_full[4], st_full[4] * 21, st_full[5], st_full[5] * 21, st_full[6], st_full[6] * 21, st_full[7], st_full[7] * 21, sum_f * 21,
    });
    std.debug.print("  attn SHRD  (x57): x_g={d:.2}({d:.0}) prep={d:.2}({d:.0}) qb={d:.2}({d:.0})     abs={d:.2}({d:.0}) att={d:.2}({d:.0}) uv={d:.2}({d:.0}) o={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_shared[0], st_shared[0] * 57, st_shared[1], st_shared[1] * 57, st_shared[2], st_shared[2] * 57, st_shared[4], st_shared[4] * 57, st_shared[5], st_shared[5] * 57, st_shared[6], st_shared[6] * 57, st_shared[7], st_shared[7] * 57, sum_s * 57,
    });
    std.debug.print("  dense_mlp(x3)={d:.2}({d:.0})  route(x75)={d:.2}({d:.0})  shared_mlp(x75)={d:.2}({d:.0})\n", .{
        st_dense_mlp, st_dense_mlp * 3, st_route, st_route * 75, st_shared_mlp, st_shared_mlp * 75,
    });
    std.debug.print("  exl3_moe  (x75): rot={d:.2}({d:.0}) gu2={d:.2}({d:.0}) swiglu={d:.2}({d:.0}) down={d:.2}({d:.0}) comb={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_exl3_rot, st_exl3_rot * 75, st_exl3_gu, st_exl3_gu * 75, st_exl3_sw, st_exl3_sw * 75, st_exl3_down, st_exl3_down * 75, st_exl3_comb, st_exl3_comb * 75, exl3_tot * 75,
    });
    std.debug.print("  TOTAL 78L ({d} rows): {d:.0} ms ({d:.1} tok/s prefill)\n", .{ rows, tot78, @as(f64, @floatFromInt(rows)) * 1000.0 / tot78 });
    g.follow.release(e, 0);
}
