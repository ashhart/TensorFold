//! Standalone Ling Metal evaluator: runs prompt token IDs, dumps FP32 logits and/or greedy generation + tok/s.
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");

fn usage() void {
    std.debug.print(
        \\Usage: tf-ling-eval <model_dir> --ids <comma-separated-u32> [--dump-logits <path>] [--gen <n>] [--context <n>]
        \\       tf-ling-eval <model_dir> --rollouts <in.jsonl> --dump-tfling <out_or_prefix> [--topk 64] [--context 8192] [--batch 512] [--shard-size 0] [--start 0] [--limit 0] [--taps 1,18,35,52,70]
        \\
    , .{});
}

fn runProfile(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const ling.kernels.Kernels) !void {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const H: u32 = 4096;
    const W: u32 = 8192;
    const E: u32 = 512;
    const topk: u32 = 8;
    const inter: u32 = 1280;
    const shared_i: u32 = 1280;
    const dense_i: u32 = 10240;
    const mla_heads: u32 = 64;
    const q_lora: u32 = 1536;
    const kv_lora: u32 = 512;
    const rope: u32 = 64;
    const vocab: u32 = 157184;
    const max_rows: u32 = 1536;
    const max_ctx: u32 = 34000;

    // Minimal full-width synthetic buffers (~4.5 GiB total, loads in < 1s)
    const x = try device.buffer(@as(usize, max_rows) * H * 2, opts);
    defer x.deinit();
    const y = try device.buffer(@as(usize, max_rows) * 3 * W * 2, opts);
    defer y.deinit();
    const f_buf = try device.buffer(@as(usize, max_rows) * W * 2, opts);
    defer f_buf.deinit();
    const braw = try device.buffer(@as(usize, max_rows) * 64 * 2, opts);
    defer braw.deinit();
    const g2 = try device.buffer(@as(usize, max_rows) * W * 2, opts);
    defer g2.deinit();
    const w_qkv = try device.buffer(@as(usize, 3 * W) * H * 2, opts);
    defer w_qkv.deinit();
    const w_qkv_q4 = try device.buffer(@as(usize, 3 * W) * H / 2, opts);
    defer w_qkv_q4.deinit();
    const w_qkv_sc = try device.buffer(@as(usize, 3 * W) * (H / 64) * 4, opts);
    defer w_qkv_sc.deinit();
    const w_o = try device.buffer(@as(usize, H) * W * 2, opts);
    defer w_o.deinit();
    const w_o_q4 = try device.buffer(@as(usize, H) * W / 2, opts);
    defer w_o_q4.deinit();
    const w_o_sc = try device.buffer(@as(usize, H) * (W / 64) * 4, opts);
    defer w_o_sc.deinit();
    const w_rtr = try device.buffer(@as(usize, E) * H * 2, opts);
    defer w_rtr.deinit();
    const rlogits = try device.buffer(@as(usize, max_rows) * E * 4, opts);
    defer rlogits.deinit();
    const bias = try device.buffer(@as(usize, E) * 4, opts);
    defer bias.deinit();
    const tids = try device.buffer(@as(usize, max_rows) * topk * 4, opts);
    defer tids.deinit();
    const tw = try device.buffer(@as(usize, max_rows) * topk * 4, opts);
    defer tw.deinit();
    const w_lm_q8 = try device.buffer(@as(usize, vocab) * H, opts);
    defer w_lm_q8.deinit();
    const w_lm_sc = try device.buffer(@as(usize, vocab) * (H / 64) * 4, opts);
    defer w_lm_sc.deinit();
    const logits = try device.buffer(@as(usize, 16) * vocab * 2, opts);
    defer logits.deinit();

    // KDA state & weights
    const kda_S = try device.buffer(@as(usize, W) * 128 * 4, opts);
    defer kda_S.deinit();
    const kda_conv = try device.buffer(3 * 3 * @as(usize, W) * 2, opts);
    defer kda_conv.deinit();
    const kda_log = try device.buffer(16 * 3 * @as(usize, W) * 4, opts);
    defer kda_log.deinit();
    const kda_cw = try device.buffer(@as(usize, W) * 4 * 4, opts);
    defer kda_cw.deinit();
    const kda_seg = try device.buffer(64, opts);
    defer kda_seg.deinit();

    // MLA cache & buffers
    const mla_cache = try device.buffer(@as(usize, max_ctx) * (kv_lora + rope) * 2, opts);
    defer mla_cache.deinit();
    const mla_q = try device.buffer(@as(usize, max_rows) * mla_heads * 192 * 2, opts);
    defer mla_q.deinit();
    const mla_qlat = try device.buffer(@as(usize, max_rows) * mla_heads * kv_lora * 4, opts);
    defer mla_qlat.deinit();
    const mla_olat = try device.buffer(@as(usize, max_rows) * mla_heads * kv_lora * 4, opts);
    defer mla_olat.deinit();
    const mla_kvb = try device.buffer(@as(usize, mla_heads) * 256 * kv_lora * 2, opts);
    defer mla_kvb.deinit();
    const mla_rows = try device.buffer(@as(usize, max_rows) * 8, opts);
    defer mla_rows.deinit();
    const mla_partial = try device.buffer(@as(usize, 16) * mla_heads * ling.kernels.mla_splits * (kv_lora + 2) * 4, opts);
    defer mla_partial.deinit();
    const w_sh_g = try device.buffer(@as(usize, shared_i) * H * 2, opts);
    defer w_sh_g.deinit();
    const w_sh_u = try device.buffer(@as(usize, shared_i) * H * 2, opts);
    defer w_sh_u.deinit();
    const w_sh_d = try device.buffer(@as(usize, H) * shared_i * 2, opts);
    defer w_sh_d.deinit();
    const w_sh_gq4 = try device.buffer(@as(usize, shared_i) * H / 2, opts);
    defer w_sh_gq4.deinit();
    const w_sh_gsc = try device.buffer(@as(usize, shared_i) * (H / 64) * 4, opts);
    defer w_sh_gsc.deinit();
    const w_sh_dq4 = try device.buffer(@as(usize, H) * shared_i / 2, opts);
    defer w_sh_dq4.deinit();
    const w_sh_dsc = try device.buffer(@as(usize, H) * (shared_i / 64) * 4, opts);
    defer w_sh_dsc.deinit();
    const sh_act = try device.buffer(@as(usize, max_rows) * shared_i * 2, opts);
    defer sh_act.deinit();

    // EXL3 512-expert synthetic slab (4.0 bpw mul1 pair-repacked: ~3.9 GiB = 1 exact Ling MoE layer!)
    const gu_t_b: usize = (H / 16) * (inter / 16) * 128; // 256 * 80 * 128 = 2,621,440
    const dn_t_b: usize = (inter / 16) * (H / 16) * 128;
    const per_e = (gu_t_b + 8192 + 2560) * 2 + (dn_t_b + 2560 + 8192);
    const exl3_slab = try device.buffer(per_e * E, opts);
    defer exl3_slab.deinit();
    const dg = try device.buffer(@as(usize, E) * @sizeOf(ling.kernels.Exl3ExpertDesc), opts);
    defer dg.deinit();
    const du = try device.buffer(@as(usize, E) * @sizeOf(ling.kernels.Exl3ExpertDesc), opts);
    defer du.deinit();
    const dd = try device.buffer(@as(usize, E) * @sizeOf(ling.kernels.Exl3ExpertDesc), opts);
    defer dd.deinit();
    const base_a = exl3_slab.gpuAddress();
    const dgs = dg.slice(ling.kernels.Exl3ExpertDesc, E);
    const dus = du.slice(ling.kernels.Exl3ExpertDesc, E);
    const dds = dd.slice(ling.kernels.Exl3ExpertDesc, E);
    for (0..E) |ei| {
        const eo = base_a + ei * per_e;
        dgs[ei] = .{ .trellis = eo, .su = eo + gu_t_b, .sv = eo + gu_t_b + 8192, .tile_k_stride = 256, .tile_n_stride = (H / 16) * 256, .halves = 8, .codebook = 2, .su_signs = 0, .sv_signs = 0, .reserved = 1 };
        const uo = eo + gu_t_b + 8192 + 2560;
        dus[ei] = .{ .trellis = uo, .su = uo + gu_t_b, .sv = uo + gu_t_b + 8192, .tile_k_stride = 256, .tile_n_stride = (H / 16) * 256, .halves = 8, .codebook = 2, .su_signs = 0, .sv_signs = 0, .reserved = 1 };
        const do_ = uo + gu_t_b + 8192 + 2560;
        dds[ei] = .{ .trellis = do_, .su = do_ + dn_t_b, .sv = do_ + dn_t_b + 2560, .tile_k_stride = 256, .tile_n_stride = (inter / 16) * 256, .halves = 8, .codebook = 2, .su_signs = 0, .sv_signs = 0, .reserved = 1 };
    }
    // Realistic uniform expert picks across 512 experts
    const tp = tids.slice(u32, max_rows * topk);
    const tws = tw.slice(f32, max_rows * topk);
    for (0..max_rows) |r| {
        for (0..topk) |s| {
            tp[r * topk + s] = @intCast((r * 73 + s * 61 + 17) % E);
            tws[r * topk + s] = 0.125;
        }
    }
    const P_max: usize = @as(usize, max_rows) * topk;
    const exl3_sc_buf = try device.buffer(P_max * (inter * 2 + H * 4 + inter * 4 + 32) + 4096, opts);
    defer exl3_sc_buf.deinit();

    // Fault physical DRAM pages (1 byte per 16 KiB page) so macOS VM cannot zero-page-dedupe weights!
    const touch_bufs = [_]struct { buf: mtl.Buffer, len: usize }{
        .{ .buf = exl3_slab, .len = per_e * E },
        .{ .buf = w_qkv, .len = @as(usize, 3 * W) * H * 2 },
        .{ .buf = w_qkv_q4, .len = @as(usize, 3 * W) * H / 2 },
        .{ .buf = w_o, .len = @as(usize, H) * W * 2 },
        .{ .buf = w_o_q4, .len = @as(usize, H) * W / 2 },
        .{ .buf = w_rtr, .len = @as(usize, E) * H * 2 },
        .{ .buf = w_lm_q8, .len = @as(usize, vocab) * H },
        .{ .buf = mla_cache, .len = @as(usize, max_ctx) * (kv_lora + rope) * 2 },
        .{ .buf = mla_kvb, .len = @as(usize, mla_heads) * 256 * kv_lora * 2 },
        .{ .buf = w_sh_g, .len = @as(usize, shared_i) * H * 2 },
        .{ .buf = w_sh_u, .len = @as(usize, shared_i) * H * 2 },
        .{ .buf = w_sh_d, .len = @as(usize, H) * shared_i * 2 },
    };
    for (touch_bufs) |tb| {
        const sl = tb.buf.slice(u8, tb.len);
        var off: usize = 0;
        while (off < tb.len) : (off += 16384) sl[off] = @truncate((off >> 14) ^ 0x5A);
    }

    // Make everything resident
    const all_b = [_]mtl.Buffer{ x, y, f_buf, braw, g2, w_qkv, w_qkv_q4, w_qkv_sc, w_o, w_o_q4, w_o_sc, w_rtr, rlogits, bias, tids, tw, w_lm_q8, w_lm_sc, logits, kda_S, kda_conv, kda_log, kda_cw, kda_seg, mla_cache, mla_q, mla_qlat, mla_olat, mla_kvb, mla_rows, mla_partial, w_sh_g, w_sh_u, w_sh_d, w_sh_gq4, w_sh_gsc, w_sh_dq4, w_sh_dsc, sh_act, exl3_slab, dg, du, dd, exl3_sc_buf };
    const rset = try device.residencySet(all_b.len);
    defer rset.deinit();
    for (all_b) |b| rset.add(b);
    rset.commit();
    queue.addResidencySet(rset);
    defer queue.removeResidencySet(rset);

    const kda_st = ling.kernels.KdaState{ .S = kda_S.gpuAddress(), .conv = kda_conv.gpuAddress(), .log_a = kda_log.gpuAddress(), .log_k = kda_log.gpuAddress(), .log_u = kda_log.gpuAddress(), .log_x = kda_log.gpuAddress() };
    const kda_wt = ling.kernels.KdaWeights{ .conv_q = kda_cw.gpuAddress(), .conv_k = kda_cw.gpuAddress(), .conv_v = kda_cw.gpuAddress(), .A_log = kda_cw.gpuAddress(), .dt_bias = kda_cw.gpuAddress(), .o_norm = kda_cw.gpuAddress() };

    _ = a;
    _ = dense_i;
    _ = q_lora;

    // Helper to time a kernel dispatch (1 warmup + 3 timed, min GPU ms)
    const Helper = struct {
        fn exSc(buf: mtl.Buffer, rows_n: u32) ling.kernels.Kernels.Exl3Scratch {
            const pairs: usize = @as(usize, rows_n) * topk;
            const act_b = std.mem.alignForward(usize, pairs * inter * 2, 16);
            const xrg = act_b;
            const xru = xrg + std.mem.alignForward(usize, pairs * H * 2, 16);
            const sg = xru + std.mem.alignForward(usize, pairs * H * 2, 16);
            const su = sg + std.mem.alignForward(usize, pairs * inter * 2, 16);
            const s1 = std.mem.alignForward(usize, pairs * H * 2, 16) * 2 + std.mem.alignForward(usize, pairs * inter * 2, 16) * 2;
            const s2 = std.mem.alignForward(usize, pairs * H * 2, 16);
            const bkt = act_b + @max(s1, s2);
            const bp = bkt + std.mem.alignForward(usize, pairs * 16, 16);
            const p2s = bp + std.mem.alignForward(usize, pairs * 4, 16);
            const bc = p2s + std.mem.alignForward(usize, pairs * 4, 16);
            return .{
                .act = .{ .buf = buf, .off = 0 },
                .xrg = .{ .buf = buf, .off = xrg },
                .xru = .{ .buf = buf, .off = xru },
                .sg = .{ .buf = buf, .off = sg },
                .su = .{ .buf = buf, .off = su },
                .sd = .{ .buf = buf, .off = act_b },
                .buckets = .{ .buf = buf, .off = bkt },
                .bpairs = .{ .buf = buf, .off = bp },
                .p2s = .{ .buf = buf, .off = p2s },
                .bcount = .{ .buf = buf, .off = bc },
            };
        }
    };

    const cases = [_]struct { label: []const u8, rows: u32, pos: u32 }{
        .{ .label = "DECODE r=1 pos=4K", .rows = 1, .pos = 4096 },
        .{ .label = "DECODE r=1 pos=32K", .rows = 1, .pos = 32768 },
        .{ .label = "DECODE r=4 pos=4K", .rows = 4, .pos = 4096 },
        .{ .label = "PREFILL r=1024 pos=4K", .rows = 1024, .pos = 4096 },
        .{ .label = "PREFILL r=1536 pos=4K", .rows = 1536, .pos = 4096 },
        .{ .label = "PREFILL r=1536 pos=32K", .rows = 1536, .pos = 32768 },
    };

    // Warm up GPU clocks before timing the first case
    for (0..6) |_| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        k.bf16NaxGemm(e, .{ .buf = x }, .{ .buf = w_qkv }, .{ .buf = y }, false, .{ .rows = 1024, .n = 3 * W, .k = H, .ldy = 3 * W });
        e.end();
        cb.commit();
        cb.wait();
    }

    for (cases) |tc| {
        const ks = kda_seg.slice(ling.kernels.KdaSeg, 1);
        ks[0] = .{ .first = 0, .rows = tc.rows, .kept = 0, .flags = ling.kernels.seg_commit, .slot = 0 };
        const mr = mla_rows.slice(ling.kernels.MlaRow, tc.rows);
        for (0..tc.rows) |r| mr[r] = .{ .slot = 0, .pos = tc.pos + @as(u32, @intCast(r)) };
        const ma = ling.kernels.MlaArgs{ .cache = mla_cache.gpuAddress(), .slot_keys = max_ctx, .heads = mla_heads, .head0 = 0, .rows = tc.rows, .q_stride = mla_heads * 192, .kv_stride = 576, .gate_stride = mla_heads * 128, .out_stride = mla_heads * 128, .eps = 1e-6, .scale = 0.088388 };

        var t_kda_proj: f64 = 0;
        var t_kda_mix: f64 = 0;
        var t_kda_o: f64 = 0;
        var t_rtr: f64 = 0;
        var t_shared: f64 = 0;
        var t_exl3: f64 = 0;
        var t_mla_attn: f64 = 0;
        var t_mla_qluv: f64 = 0;
        var t_lm: f64 = 0;

        for (0..4) |it| {
            // 1. KDA input projs (qkv + f + g = 5 * [8192, 4096])
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows <= 16) {
                    k.q4g64Proj(e, .{ .buf = x }, .{ .buf = w_qkv_q4 }, .{ .buf = w_qkv_sc }, .{ .buf = y }, .{ .rows = tc.rows, .n = 3 * W, .k = H, .ldx = H, .ldy = 3 * W, .col_off = 0 });
                    k.q4g64Proj(e, .{ .buf = x }, .{ .buf = w_qkv_q4 }, .{ .buf = w_qkv_sc }, .{ .buf = f_buf }, .{ .rows = tc.rows, .n = W, .k = H, .ldx = H, .ldy = W, .col_off = 0 });
                    k.q4g64Proj(e, .{ .buf = x }, .{ .buf = w_qkv_q4 }, .{ .buf = w_qkv_sc }, .{ .buf = g2 }, .{ .rows = tc.rows, .n = W, .k = H, .ldx = H, .ldy = W, .col_off = 0 });
                } else {
                    k.bf16NaxGemm(e, .{ .buf = x }, .{ .buf = w_qkv }, .{ .buf = y }, false, .{ .rows = tc.rows, .n = 3 * W, .k = H, .ldy = 3 * W });
                    k.bf16NaxGemm(e, .{ .buf = x }, .{ .buf = w_qkv }, .{ .buf = f_buf }, false, .{ .rows = tc.rows, .n = W, .k = H, .ldy = W });
                    k.bf16NaxGemm(e, .{ .buf = x }, .{ .buf = w_qkv }, .{ .buf = g2 }, false, .{ .rows = tc.rows, .n = W, .k = H, .ldy = W });
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_kda_proj += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 2. k3_kda (fast 3-stage zero-barrier parallel-V prefill for rows >= 16)
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                const kda_a = ling.kernels.KdaArgs{ .heads = 64, .head0 = 0, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = 16, .lower_bound = -5.0, .eps = 1e-6 };
                if (tc.rows >= 16) {
                    k.kdaPrefill(e, .{ .buf = y }, .{ .buf = f_buf }, .{ .buf = braw }, .{ .buf = g2 }, .{ .buf = f_buf }, .{ .buf = kda_seg }, exl3_sc_buf, tc.rows, kda_st, kda_wt, kda_a);
                } else {
                    k.kdaRound(e, .{ .buf = y }, .{ .buf = f_buf }, .{ .buf = braw }, .{ .buf = g2 }, .{ .buf = f_buf }, .{ .buf = kda_seg }, 1, kda_st, kda_wt, kda_a);
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_kda_mix += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 3. KDA o_proj ([4096, 8192])
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows <= 16) {
                    k.q4g64Proj(e, .{ .buf = f_buf }, .{ .buf = w_o_q4 }, .{ .buf = w_o_sc }, .{ .buf = x }, .{ .rows = tc.rows, .n = H, .k = W, .ldx = W, .ldy = H, .col_off = 0 });
                } else {
                    k.bf16NaxGemm(e, .{ .buf = f_buf }, .{ .buf = w_o }, .{ .buf = x }, false, .{ .rows = tc.rows, .n = H, .k = W, .ldy = H });
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_kda_o += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 4. Router
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows <= 16) {
                    k.bf16RowProj(e, .{ .buf = x }, .{ .buf = w_rtr }, .{ .buf = rlogits }, true, .{ .rows = tc.rows, .n = E, .k = H, .ldx = H, .ldy = E, .col_off = 0 });
                } else {
                    k.bf16NaxGemm(e, .{ .buf = x }, .{ .buf = w_rtr }, .{ .buf = rlogits }, true, .{ .rows = tc.rows, .n = E, .k = H, .ldy = E });
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_rtr += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 4b. Shared expert MLP (gate+up SwiGLU + down)
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows <= 16) {
                    k.q4g64GuSwiglu(e, .{ .buf = x }, .{ .buf = w_sh_gq4 }, .{ .buf = w_sh_gsc }, .{ .buf = w_sh_gq4 }, .{ .buf = w_sh_gsc }, .{ .buf = sh_act }, .{ .rows = tc.rows, .n = shared_i, .k = H, .ldx = H, .ldy = shared_i, .col_off = 0, .limit = 10.0 });
                    e.barrier();
                    k.q4g64Proj(e, .{ .buf = sh_act }, .{ .buf = w_sh_dq4 }, .{ .buf = w_sh_dsc }, .{ .buf = x }, .{ .rows = tc.rows, .n = H, .k = shared_i, .ldx = shared_i, .ldy = H, .col_off = 0 });
                } else {
                    k.bf16NaxGuSwiglu(e, .{ .buf = x }, .{ .buf = w_sh_g }, .{ .buf = w_sh_u }, .{ .buf = sh_act }, .{ .rows = tc.rows, .n = shared_i, .k = H, .ldy = shared_i, .limit = 10.0 });
                    e.barrier();
                    k.bf16NaxGemm(e, .{ .buf = sh_act }, .{ .buf = w_sh_d }, .{ .buf = x }, false, .{ .rows = tc.rows, .n = H, .k = shared_i, .ldy = H });
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_shared += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 5. EXL3 MoE (full 512-expert layer!) + sub-stage breakdown on last iter
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                k.exl3Moe(e, .{ .buf = x }, exl3_slab, .{ .buf = dg }, .{ .buf = du }, .{ .buf = dd }, 2, .{ .buf = tids }, .{ .buf = tw }, .{ .buf = x }, .{ .buf = x }, Helper.exSc(exl3_sc_buf, tc.rows), tc.rows, H, inter, E, topk, true, 10.0);
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_exl3 += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            if ((tc.rows == 1 or tc.rows == 1536) and tc.pos == 4096 and it == 3) {
                const sc_ex = Helper.exSc(exl3_sc_buf, tc.rows);
                const pairs = tc.rows * topk;
                const sorted = tc.rows >= 32;
                const flags: u32 = 1 | (if (sorted) @as(u32, 2) else 0);
                const ex_a = ling.kernels.Exl3Args{ .rows = tc.rows, .hidden = H, .num_experts = E, .top_k = topk, .moe_inter = inter, .flags = flags, .limit = 10.0 };
                const nx_a = ling.kernels.NaxArgs{ .rows = tc.rows, .hidden = H, .num_experts = E, .top_k = topk, .moe_inter = inter, .use_buckets = @intFromBool(tc.rows > 1) };
                var st_ms: [6]f64 = @splat(0);
                // 0: bucket
                if (tc.rows > 1) {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.setPipeline(k.nax.?.bucket);
                    e.setBuffer(tids, 0, 0);
                    e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 1);
                    e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 2);
                    e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 3);
                    e.setBuffer(sc_ex.p2s.buf, sc_ex.p2s.off, 4);
                    e.setValue(nx_a, 5);
                    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[0] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                // 1: rot_gu_in (only if not fused)
                if (!sorted) {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResource(exl3_slab, mtl.ResourceUsage.read);
                    e.setPipeline(k.exl3_rot_gu_in);
                    e.setBuffer(x, 0, 0);
                    e.setBuffer(dg, 0, 1);
                    e.setBuffer(du, 0, 2);
                    e.setBuffer(tids, 0, 3);
                    e.setBuffer(sc_ex.xrg.buf, sc_ex.xrg.off, 4);
                    e.setBuffer(sc_ex.xru.buf, sc_ex.xru.off, 5);
                    e.setValue(ex_a, 6);
                    e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 7);
                    e.dispatchGroups(mtl.Size.of((H + 511) / 512, pairs, 1), mtl.Size.of(128, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[1] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                // 2: gu
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResource(exl3_slab, mtl.ResourceUsage.read);
                    if (sorted) {
                        e.setPipeline(k.nax.?.gu_fused.?[1][0]);
                        e.setBuffer(x, 0, 0);
                        e.setBuffer(dg, 0, 1);
                        e.setBuffer(du, 0, 2);
                        e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 3);
                        e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 4);
                        e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 5);
                        e.setBuffer(sc_ex.sg.buf, sc_ex.sg.off, 6);
                        e.setBuffer(sc_ex.su.buf, sc_ex.su.off, 7);
                        e.setValue(nx_a, 8);
                        e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, E + pairs / 32), 2), mtl.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(k.nax.?.gu[1][0]);
                        e.setBuffer(sc_ex.xrg.buf, sc_ex.xrg.off, 0);
                        e.setBuffer(sc_ex.xru.buf, sc_ex.xru.off, 1);
                        e.setBuffer(dg, 0, 2);
                        e.setBuffer(du, 0, 3);
                        e.setBuffer(tids, 0, 4);
                        e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 5);
                        e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 6);
                        e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 7);
                        e.setBuffer(sc_ex.sg.buf, sc_ex.sg.off, 8);
                        e.setBuffer(sc_ex.su.buf, sc_ex.su.off, 9);
                        e.setValue(nx_a, 10);
                        e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
                    }
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[2] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                // 3: swiglu_rot_in
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResource(exl3_slab, mtl.ResourceUsage.read);
                    e.setPipeline(k.exl3_swiglu_rot_in);
                    e.setBuffer(sc_ex.sg.buf, sc_ex.sg.off, 0);
                    e.setBuffer(sc_ex.su.buf, sc_ex.su.off, 1);
                    e.setBuffer(dg, 0, 2);
                    e.setBuffer(du, 0, 3);
                    e.setBuffer(dd, 0, 4);
                    e.setBuffer(tids, 0, 5);
                    e.setBuffer(sc_ex.act.buf, sc_ex.act.off, 6);
                    e.setValue(ex_a, 7);
                    e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 8);
                    const wg_w: u32 = if (tc.rows == 1) (inter + 127) / 128 else (inter + 511) / 512;
                    e.dispatchGroups(mtl.Size.of(wg_w, pairs, 1), mtl.Size.of(if (tc.rows == 1) 32 else 128, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[3] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                // 4: down
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResource(exl3_slab, mtl.ResourceUsage.read);
                    e.setPipeline(k.nax.?.down[1][if (sorted) 3 else 0]);
                    e.setBuffer(sc_ex.act.buf, sc_ex.act.off, 0);
                    e.setBuffer(dd, 0, 1);
                    e.setBuffer(tids, 0, 2);
                    e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 3);
                    e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 4);
                    e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 5);
                    e.setBuffer(sc_ex.sd.buf, sc_ex.sd.off, 6);
                    e.setValue(nx_a, 7);
                    if (sorted) {
                        e.dispatchGroups(mtl.Size.of((H + 127) / 128, @min(pairs, E + pairs / 32), 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.dispatchGroups(mtl.Size.of(H / 32, pairs, 1), mtl.Size.of(128, 1, 1));
                    }
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[4] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                // 5: rot_out_combine
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResource(exl3_slab, mtl.ResourceUsage.read);
                    e.setPipeline(k.exl3_rot_out_combine);
                    e.setBuffer(sc_ex.sd.buf, sc_ex.sd.off, 0);
                    e.setBuffer(dd, 0, 1);
                    e.setBuffer(tids, 0, 2);
                    e.setBuffer(tw, 0, 3);
                    e.setBuffer(x, 0, 4);
                    e.setBuffer(x, 0, 5);
                    e.setValue(ex_a, 6);
                    e.setBuffer(sc_ex.p2s.buf, sc_ex.p2s.off, 7);
                    e.dispatchGroups(mtl.Size.of(H / 128, tc.rows, 1), mtl.Size.of(256, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    st_ms[5] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                }
                std.debug.print("  [EXL3 68x sub-stages r={d}: bucket={d:.1} rot_in={d:.1} gu={d:.1} swiglu={d:.1} down={d:.1} combine={d:.1} ms]\n", .{
                    tc.rows, st_ms[0] * 68.0, st_ms[1] * 68.0, st_ms[2] * 68.0, st_ms[3] * 68.0, st_ms[4] * 68.0, st_ms[5] * 68.0,
                });
            }
            // 6. MLA qlat + uv
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows >= 16 and k.mla_qlat_nax != null and k.mla_uv_nax != null) {
                    k.mlaQlatNax(e, .{ .buf = mla_q }, .{ .buf = mla_kvb }, .{ .buf = mla_qlat }, ma);
                    k.mlaUvNax(e, .{ .buf = mla_olat }, .{ .buf = mla_kvb }, .{ .buf = g2 }, .{ .buf = f_buf }, ma);
                } else {
                    k.mlaQlat(e, .{ .buf = mla_q }, .{ .buf = mla_kvb }, .{ .buf = mla_qlat }, ma);
                    k.mlaUv(e, .{ .buf = mla_olat }, .{ .buf = mla_kvb }, .{ .buf = g2 }, .{ .buf = f_buf }, ma);
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_mla_qluv += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 7. MLA attend (FlashMLA NAX for prefill, 16-head NAX decode + merge for decode)
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (tc.rows >= 16) {
                    k.mlaAttendNax(e, .{ .buf = mla_q }, .{ .buf = mla_qlat }, .{ .buf = mla_rows }, .{ .buf = mla_olat }, ma);
                } else {
                    k.mlaDecodeNax(e, .{ .buf = mla_q }, .{ .buf = mla_qlat }, .{ .buf = mla_rows }, .{ .buf = mla_partial }, ma);
                    e.barrier();
                    k.mlaMerge(e, .{ .buf = mla_partial }, .{ .buf = mla_rows }, .{ .buf = mla_olat }, ma);
                }
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_mla_attn += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
            // 8. lm_head (1 row Q8)
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                k.q8Proj(e, .{ .buf = x }, .{ .buf = w_lm_q8 }, .{ .buf = w_lm_sc }, .{ .buf = logits }, .{ .rows = @min(tc.rows, 16), .n = vocab, .k = H, .ldx = H, .ldy = vocab, .col_off = 0 });
                e.end();
                cb.commit();
                cb.wait();
                if (it > 0) t_lm += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            }
        }
        const n_avg: f64 = 3.0;
        const p63 = (t_kda_proj / n_avg) * 63.0;
        const m63 = (t_kda_mix / n_avg) * 63.0;
        const o63 = (t_kda_o / n_avg) * 63.0;
        const r68 = (t_rtr / n_avg) * 68.0;
        const sh68 = (t_shared / n_avg) * 68.0;
        const e68 = (t_exl3 / n_avg) * 68.0;
        const q9 = (t_mla_qluv / n_avg) * 9.0;
        const a9 = (t_mla_attn / n_avg) * 9.0;
        const lm1 = t_lm / n_avg;
        const tot = p63 + m63 + o63 + r68 + sh68 + e68 + q9 + a9 + lm1;
        const tps = @as(f64, @floatFromInt(tc.rows)) * 1000.0 / tot;
        std.debug.print(
            \\
            \\=== {s} (est total = {d:.1} ms -> {d:.1} tok/s) ===
            \\  63x KDA qkvfg_proj : {d:7.1} ms ({d:4.1}%)
            \\  63x KDA k3_kda mix : {d:7.1} ms ({d:4.1}%)
            \\  63x KDA o_proj     : {d:7.1} ms ({d:4.1}%)
            \\  68x MoE router     : {d:7.1} ms ({d:4.1}%)
            \\  68x MoE shared MLP : {d:7.1} ms ({d:4.1}%)
            \\  68x MoE EXL3 NAX   : {d:7.1} ms ({d:4.1}%)
            \\   9x MLA qlat+uv    : {d:7.1} ms ({d:4.1}%)
            \\   9x MLA attend     : {d:7.1} ms ({d:4.1}%)
            \\   1x lm_head (Q8)   : {d:7.1} ms ({d:4.1}%)
            \\
        , .{
            tc.label,           tot,               tps,
            p63,                100.0 * p63 / tot, m63,
            100.0 * m63 / tot,  o63,               100.0 * o63 / tot,
            r68,                100.0 * r68 / tot, sh68,
            100.0 * sh68 / tot, e68,               100.0 * e68 / tot,
            q9,                 100.0 * q9 / tot,  a9,
            100.0 * a9 / tot,   lm1,               100.0 * lm1 / tot,
        });
    }
}

const RolloutRecord = struct {
    token_ids: []u32,
    prompt_len: u32,
    domain_id: u32,
};

const RolloutJson = struct {
    token_ids: []const u32,
    prompt_len: u32 = 0,
    domain: []const u8 = "general",
};

fn domainToId(name: []const u8) u32 {
    if (std.mem.eql(u8, name, "code")) return 1;
    if (std.mem.eql(u8, name, "math") or std.mem.eql(u8, name, "think") or std.mem.eql(u8, name, "reasoning")) return 2;
    if (std.mem.eql(u8, name, "json") or std.mem.eql(u8, name, "tools") or std.mem.eql(u8, name, "tool") or std.mem.eql(u8, name, "structured")) return 3;
    return 0;
}

const TopEntry = struct {
    id: u32,
    val: f32,
};

fn topkAndLseRow(bf_row: []const u16, topk: usize, out_ids: []u32, out_logits_f16: []u16) f32 {
    var max_v: f32 = -std.math.inf(f32);
    for (bf_row) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) {
        @memset(out_ids[0..topk], 0);
        @memset(out_logits_f16[0..topk], 0xFC00);
        return 0.0;
    }
    var heap: [256]TopEntry = undefined;
    var filled: usize = 0;
    var min_val: f32 = -std.math.inf(f32);
    var min_pos: usize = 0;
    const cutoff: f32 = max_v - 20.0;
    var sum_exp: f64 = 0.0;
    for (bf_row, 0..) |bits, idx| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (v > cutoff) sum_exp += @exp(@as(f64, v - max_v));
        if (filled < topk) {
            heap[filled] = .{ .id = @intCast(idx), .val = v };
            if (filled == 0 or v < min_val or (v == min_val and idx > heap[min_pos].id)) {
                min_val = v;
                min_pos = filled;
            }
            filled += 1;
        } else if (v > min_val or (v == min_val and idx < heap[min_pos].id)) {
            heap[min_pos] = .{ .id = @intCast(idx), .val = v };
            min_val = heap[0].val;
            min_pos = 0;
            for (1..topk) |j| {
                if (heap[j].val < min_val or (heap[j].val == min_val and heap[j].id > heap[min_pos].id)) {
                    min_val = heap[j].val;
                    min_pos = j;
                }
            }
        }
    }
    // Insertion sort descending by (val, -id) for clean deterministic top-K output.
    for (1..filled) |i| {
        const cur = heap[i];
        var j: usize = i;
        while (j > 0 and (cur.val > heap[j - 1].val or (cur.val == heap[j - 1].val and cur.id < heap[j - 1].id))) {
            heap[j] = heap[j - 1];
            j -= 1;
        }
        heap[j] = cur;
    }
    for (0..topk) |i| {
        if (i < filled) {
            out_ids[i] = heap[i].id;
            out_logits_f16[i] = @bitCast(@as(f16, @floatCast(heap[i].val)));
        } else {
            out_ids[i] = 0;
            out_logits_f16[i] = 0xFC00;
        }
    }
    return @floatCast(@as(f64, max_v) + @log(sum_exp));
}

const DumpOpts = struct {
    model_dir: []const u8,
    rollouts_path: []const u8,
    out_path: []const u8,
    topk: usize,
    ctx_len: u32,
    batch_rows: u32,
    shard_size: usize,
    start_idx: usize,
    limit: usize,
    taps: []const u32,
};

fn runDumpTfling(a: std.mem.Allocator, io: std.Io, opts: DumpOpts) !void {
    if (opts.topk > 256) return error.InvalidTopK;
    if (opts.taps.len == 0 or opts.taps.len > 8) return error.InvalidTaps;

    const raw = try std.Io.Dir.cwd().readFileAlloc(io, opts.rollouts_path, a, .limited(2 << 30));
    defer a.free(raw);

    var recs: std.ArrayList(RolloutRecord) = .empty;
    defer {
        for (recs.items) |r| a.free(r.token_ids);
        recs.deinit(a);
    }

    var line_idx: usize = 0;
    var skipped: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        defer line_idx += 1;
        if (line_idx < opts.start_idx) continue;
        if (opts.limit > 0 and recs.items.len >= opts.limit) break;

        var parsed = std.json.parseFromSlice(RolloutJson, a, line, .{ .ignore_unknown_fields = true }) catch |err| {
            std.debug.print("ling-dump: skip line {d} ({s})\n", .{ line_idx, @errorName(err) });
            skipped += 1;
            continue;
        };
        defer parsed.deinit();
        const L = parsed.value.token_ids.len;
        if (L < 2 or L > opts.ctx_len) {
            skipped += 1;
            continue;
        }
        const ids_copy = try a.dupe(u32, parsed.value.token_ids);
        try recs.append(a, .{
            .token_ids = ids_copy,
            .prompt_len = @min(parsed.value.prompt_len, @as(u32, @intCast(L))),
            .domain_id = domainToId(parsed.value.domain),
        });
    }
    if (recs.items.len == 0) {
        std.debug.print("ling-dump: no valid rollouts to dump (skipped={d})\n", .{skipped});
        return;
    }
    std.debug.print("ling-dump: loaded {d} rollouts (skipped={d}) from {s}, topk={d}, ctx={d}, batch={d}\n", .{
        recs.items.len, skipped, opts.rollouts_path, opts.topk, opts.ctx_len, opts.batch_rows,
    });

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device);
    defer k.deinit();

    var t0 = std.Io.Timestamp.now(io, .awake);
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, opts.model_dir);
    defer graph.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-dump: loaded {d}L model in {d:.1} s\n", .{ graph.c.layers, load_ms / 1000.0 });

    const c_opts: mtl.CompileOptions = .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
    const lib_df = try mtl.Library.fromSource(device, ling.sources.dflash2, c_opts);
    defer lib_df.deinit();
    const tap_pipe = try mtl.Pipeline.init(device, lib_df, "qwen4_df_tap", false);
    defer tap_pipe.deinit();

    const eff_batch: u32 = std.math.clamp(opts.batch_rows, 32, 4096);
    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 1, opts.ctx_len, eff_batch, opts.topk > 0, 1.0, 0);
    defer m.deinit();
    try m.enableTaps(opts.taps, tap_pipe);

    const H: usize = graph.c.hidden;
    const V: usize = graph.c.vocab;
    const num_taps: usize = opts.taps.len;
    const tap_row_bytes: usize = num_taps * H * 2;
    const has_topk = opts.topk > 0;
    const flags: u32 = if (has_topk) 1 else 0; // bit 0: append teacher_lse[L] fp32

    const max_L: usize = opts.ctx_len;
    const seq_taps = try a.alloc(u8, max_L * tap_row_bytes);
    defer a.free(seq_taps);
    const seq_tids = try a.alloc(u32, if (has_topk) max_L * opts.topk else 0);
    defer a.free(seq_tids);
    const seq_tlog = try a.alloc(u16, if (has_topk) max_L * opts.topk else 0);
    defer a.free(seq_tlog);
    const seq_tlse = try a.alloc(f32, if (has_topk) max_L else 0);
    defer a.free(seq_tlse);

    const shard_sz: usize = if (opts.shard_size == 0) recs.items.len else opts.shard_size;
    var shard_idx: usize = 0;
    var rec_off: usize = 0;
    var grand_toks: u64 = 0;
    var grand_gen: u64 = 0;
    const run_t0 = std.Io.Timestamp.now(io, .awake);

    var path_buf: [1024]u8 = undefined;
    while (rec_off < recs.items.len) {
        const s_len = @min(shard_sz, recs.items.len - rec_off);
        const shard_recs = recs.items[rec_off..][0..s_len];
        const shard_path = if (opts.shard_size == 0)
            opts.out_path
        else
            try std.fmt.bufPrint(&path_buf, "{s}_{d:0>4}.tfling", .{ opts.out_path, shard_idx });

        var f = try std.Io.Dir.cwd().createFile(io, shard_path, .{});
        defer f.close(io);

        var hdr: [32]u8 = @splat(0);
        if (has_topk) {
            @memcpy(hdr[0..8], "TFLING2\x00");
            std.mem.writeInt(u32, hdr[8..12], 2, .little);
            std.mem.writeInt(u32, hdr[12..16], @intCast(num_taps), .little);
            std.mem.writeInt(u32, hdr[16..20], @intCast(H), .little);
            std.mem.writeInt(u32, hdr[20..24], @intCast(s_len), .little);
            std.mem.writeInt(u32, hdr[24..28], @intCast(opts.topk), .little);
            std.mem.writeInt(u32, hdr[28..32], flags, .little);
        } else {
            @memcpy(hdr[0..8], "TFLING1\x00");
            std.mem.writeInt(u32, hdr[8..12], 1, .little);
            std.mem.writeInt(u32, hdr[12..16], @intCast(num_taps), .little);
            std.mem.writeInt(u32, hdr[16..20], @intCast(H), .little);
            std.mem.writeInt(u32, hdr[20..24], @intCast(s_len), .little);
        }
        try f.writeStreamingAll(io, &hdr);
        for (opts.taps) |tl| {
            var tb: [4]u8 = undefined;
            std.mem.writeInt(u32, &tb, tl, .little);
            try f.writeStreamingAll(io, &tb);
        }

        const st0 = std.Io.Timestamp.now(io, .awake);
        var shard_toks: u64 = 0;
        for (shard_recs, 0..) |rec, ri| {
            const L = rec.token_ids.len;
            const logit_start: usize = if (rec.prompt_len > 0) rec.prompt_len - 1 else 0;
            m.state.reset(0);
            m.slots[0].taps_start = 0;
            m.slots[0].taps_end = 0;

            var pos: usize = 0;
            while (pos < L) {
                const chunk = @min(L - pos, eff_batch);
                const need_logits = has_topk and (pos + chunk > logit_start);
                const mode: ling.round.LogitsMode = if (need_logits) .all else .none;
                try m.runMode(&.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, rec.token_ids[pos..][0..chunk], mode);
                // Copy taps directly from contiguous tap_scratch for this chunk.
                const tap_src = m.tap_scratch.?.slice(u8, chunk * tap_row_bytes);
                @memcpy(seq_taps[pos * tap_row_bytes ..][0 .. chunk * tap_row_bytes], tap_src);

                if (has_topk) {
                    const bf_all = if (need_logits) m.scratch.logits.slice(u16, chunk * V) else &.{};
                    for (0..chunk) |r| {
                        const gp = pos + r;
                        const dst_id = seq_tids[gp * opts.topk ..][0..opts.topk];
                        const dst_lg = seq_tlog[gp * opts.topk ..][0..opts.topk];
                        if (gp < logit_start or !need_logits) {
                            @memset(dst_id, 0);
                            @memset(dst_lg, 0xFC00);
                            seq_tlse[gp] = 0.0;
                        } else {
                            seq_tlse[gp] = topkAndLseRow(bf_all[r * V ..][0..V], opts.topk, dst_id, dst_lg);
                        }
                    }
                }
                m.state.advance(0, @intCast(chunk), true, @intCast(chunk));
                pos += chunk;
            }

            var sh: [16]u8 = undefined;
            std.mem.writeInt(u32, sh[0..4], @intCast(L), .little);
            std.mem.writeInt(u32, sh[4..8], rec.prompt_len, .little);
            std.mem.writeInt(u32, sh[8..12], rec.domain_id, .little);
            std.mem.writeInt(u32, sh[12..16], 0, .little);
            try f.writeStreamingAll(io, &sh);
            try f.writeStreamingAll(io, std.mem.sliceAsBytes(rec.token_ids));
            try f.writeStreamingAll(io, seq_taps[0 .. L * tap_row_bytes]);
            if (has_topk) {
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tids[0 .. L * opts.topk]));
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tlog[0 .. L * opts.topk]));
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tlse[0..L]));
            }

            shard_toks += L;
            grand_toks += L;
            grand_gen += L -| rec.prompt_len;
            if ((ri + 1) % 20 == 0 or ri + 1 == s_len) {
                const elapsed_s = @as(f64, @floatFromInt(run_t0.untilNow(io, .awake).toNanoseconds())) / 1e9;
                std.debug.print("ling-dump: shard {d} seq {d}/{d} (total {d}/{d}, {d} toks, {d} gen, {d:.1} tok/s)\n", .{
                    shard_idx, ri + 1, s_len, rec_off + ri + 1, recs.items.len, grand_toks, grand_gen, @as(f64, @floatFromInt(grand_toks)) / @max(elapsed_s, 1e-3),
                });
            }
        }
        const s_s = @as(f64, @floatFromInt(st0.untilNow(io, .awake).toNanoseconds())) / 1e9;
        std.debug.print("ling-dump: wrote {s} ({d} seqs, {d} toks in {d:.1} s)\n", .{ shard_path, s_len, shard_toks, s_s });
        rec_off += s_len;
        shard_idx += 1;
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--profile")) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        defer device.deinit();
        const queue = try device.queue();
        defer queue.deinit();
        var k = try ling.kernels.Kernels.init(a, device);
        defer k.deinit();
        std.debug.print("ling-profile: device={s} nax={any} bf16_nax={any} mla_nax={any} mla_dec_nax={any} qlat_nax={any} uv_nax={any}\n", .{ device.name(), k.nax != null, k.bf16_nax != null, k.mla_nax != null, k.mla_decode_nax != null, k.mla_qlat_nax != null, k.mla_uv_nax != null });
        try runProfile(a, device, queue, &k);
        return;
    }
    if (args.len < 2) {
        usage();
        return;
    }
    const dir = args[1];
    var ids_list: std.ArrayList(u32) = .empty;
    defer ids_list.deinit(a);
    var dump_path: ?[]const u8 = null;
    var rollouts_path: ?[]const u8 = null;
    var dump_tfling: ?[]const u8 = null;
    var topk: usize = 64;
    var batch_rows: u32 = 512;
    var shard_size: usize = 0;
    var start_idx: usize = 0;
    var limit: usize = 0;
    var tap_buf: [8]u32 = .{ 1, 18, 35, 52, 70, 0, 0, 0 };
    var tap_len: usize = 5;
    var gen_n: usize = 0;
    var ctx_len: u32 = 4096;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--ids") and i + 1 < args.len) {
            i += 1;
            var it = std.mem.splitScalar(u8, args[i], ',');
            while (it.next()) |tok| {
                const s = std.mem.trim(u8, tok, " \t\r\n");
                if (s.len == 0) continue;
                try ids_list.append(a, try std.fmt.parseInt(u32, s, 10));
            }
        } else if (std.mem.eql(u8, args[i], "--dump-logits") and i + 1 < args.len) {
            i += 1;
            dump_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--gen") and i + 1 < args.len) {
            i += 1;
            gen_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--context") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--rollouts") and i + 1 < args.len) {
            i += 1;
            rollouts_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--dump-tfling") and i + 1 < args.len) {
            i += 1;
            dump_tfling = args[i];
        } else if (std.mem.eql(u8, args[i], "--topk") and i + 1 < args.len) {
            i += 1;
            topk = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--batch") and i + 1 < args.len) {
            i += 1;
            batch_rows = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--shard-size") and i + 1 < args.len) {
            i += 1;
            shard_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--start") and i + 1 < args.len) {
            i += 1;
            start_idx = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--limit") and i + 1 < args.len) {
            i += 1;
            limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--taps") and i + 1 < args.len) {
            i += 1;
            tap_len = 0;
            var tit = std.mem.splitScalar(u8, args[i], ',');
            while (tit.next()) |ts| {
                const s = std.mem.trim(u8, ts, " \t\r\n");
                if (s.len == 0) continue;
                if (tap_len >= tap_buf.len) return error.InvalidTaps;
                tap_buf[tap_len] = try std.fmt.parseInt(u32, s, 10);
                tap_len += 1;
            }
        }
    }
    if (dump_tfling != null or rollouts_path != null) {
        if (dump_tfling == null or rollouts_path == null) {
            usage();
            return error.MissingDumpArgs;
        }
        try runDumpTfling(a, io, .{
            .model_dir = dir,
            .rollouts_path = rollouts_path.?,
            .out_path = dump_tfling.?,
            .topk = topk,
            .ctx_len = ctx_len,
            .batch_rows = batch_rows,
            .shard_size = shard_size,
            .start_idx = start_idx,
            .limit = limit,
            .taps = tap_buf[0..tap_len],
        });
        return;
    }
    if (ids_list.items.len == 0) {
        usage();
        return error.MissingIds;
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device);
    defer k.deinit();
    std.debug.print("ling-eval: device={s} nax={any} bf16_nax={any} mla_nax={any}\n", .{ device.name(), k.nax != null, k.bf16_nax != null, k.mla_nax != null });

    var t0 = std.Io.Timestamp.now(io, .awake);
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, dir);
    defer graph.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-eval: loaded {d}L hidden={d} experts={d} in {d:.1} ms\n", .{ graph.c.layers, graph.c.hidden, graph.c.experts, load_ms });

    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 1, @max(ctx_len, @as(u32, @intCast(ids_list.items.len + gen_n + 16))), ling.backend.configuredPrefillRows(), dump_path != null, 1.0, 0);
    defer m.deinit();

    const vocab = graph.c.vocab;
    const all_logits: []f32 = if (dump_path != null) try a.alloc(f32, ids_list.items.len * vocab) else &.{};
    defer if (dump_path != null) a.free(all_logits);

    // Prefill in chunks of batch_rows
    t0 = std.Io.Timestamp.now(io, .awake);
    var pos: usize = 0;
    var last_tok: u32 = 0;
    while (pos < ids_list.items.len) {
        const chunk = @min(ids_list.items.len - pos, m.batch_rows);
        const mode: ling.round.LogitsMode = if (dump_path != null) .all else if (pos + chunk == ids_list.items.len) .last else .none;
        try m.runMode(&.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, ids_list.items[pos..][0..chunk], mode);
        if (dump_path != null) {
            const bf = m.scratch.logits.slice(u16, chunk * vocab);
            for (0..chunk) |r| {
                const dst = all_logits[(pos + r) * vocab ..][0..vocab];
                const src = bf[r * vocab ..][0..vocab];
                for (src, dst) |bits, *out| out.* = @bitCast(@as(u32, bits) << 16);
            }
            last_tok = m.scratch.tokens.slice(u32, chunk)[chunk - 1];
        } else if (mode == .last) {
            last_tok = m.scratch.tokens.slice(u32, 1)[0];
        }
        m.state.advance(0, @intCast(chunk), true, @intCast(chunk));
        pos += chunk;
    }
    const pf_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-eval: prefill {d} toks in {d:.1} ms ({d:.1} tok/s), next={d}\n", .{ ids_list.items.len, pf_ms, @as(f64, @floatFromInt(ids_list.items.len)) * 1000.0 / @max(pf_ms, 0.001), last_tok });

    if (dump_path) |path| {
        var f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var hdr: [16]u8 = undefined;
        @memcpy(hdr[0..8], "TFLINGL1");
        std.mem.writeInt(u32, hdr[8..12], @intCast(ids_list.items.len), .little);
        std.mem.writeInt(u32, hdr[12..16], vocab, .little);
        try f.writeStreamingAll(io, &hdr);
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(all_logits));
        std.debug.print("ling-eval: wrote logits to {s}\n", .{path});
    }

    if (gen_n > 0) {
        var gen_ids = try a.alloc(u32, gen_n);
        defer a.free(gen_ids);
        gen_ids[0] = last_tok;
        const gt0 = std.Io.Timestamp.now(io, .awake);
        for (1..gen_n) |step_i| {
            try m.run(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{gen_ids[step_i - 1]});
            gen_ids[step_i] = m.scratch.tokens.slice(u32, 1)[0];
            m.state.advance(0, 1, true, 1);
        }
        const gen_ms = @as(f64, @floatFromInt(gt0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const steps = if (gen_n > 1) gen_n - 1 else 1;
        std.debug.print("ling-eval: decode {d} toks in {d:.1} ms ({d:.2} tok/s)\nGEN_IDS:", .{ steps, gen_ms, @as(f64, @floatFromInt(steps)) * 1000.0 / @max(gen_ms, 0.001) });
        for (gen_ids, 0..) |id, idx| std.debug.print("{s}{d}", .{ if (idx == 0) " " else ",", id });
        std.debug.print("\n", .{});
    }
}
