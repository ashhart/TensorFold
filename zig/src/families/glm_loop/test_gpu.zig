//! Metal GPU kernel determinism, row-invariance, and EP=2 parity tests for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

fn fillBf16Pattern(buf: mtl.Buffer, n: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const s = buf.slice(u16, n);
    for (s) |*dst| dst.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0);
}

fn fillMxfp8Pattern(w: mtl.Buffer, sc: mtl.Buffer, rows: usize, cols: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const wb = w.contents()[0 .. rows * cols];
    const sb = sc.contents()[0 .. rows * (cols / 32)];
    for (wb) |*b| {
        const sign: u8 = if (rng.boolean()) 0x80 else 0;
        const mag: u8 = rng.intRangeAtMost(u8, 0, 0x7E); // finite E4M3FN
        b.* = sign | mag;
    }
    for (sb) |*b| b.* = rng.intRangeAtMost(u8, 120, 130);
}

test "glm_loop: sparse-MLA top-k emits strictly ascending indices and byte-equal attend at > 2048 tokens" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const n_keys: u32 = 3072;
    const topk: u32 = 2048;
    const heads: u32 = 4;
    const kv_lora: u32 = 512;
    const rope: u32 = 64;
    const kv_w: u32 = kv_lora + rope;
    const opt = mtl.ResourceOptions.shared;

    const scores = try device.buffer(@as(usize, n_keys) * 4, opt);
    defer scores.deinit();
    const metas = try device.buffer(@sizeOf(gl.kernels.RowMeta), opt);
    defer metas.deinit();
    const topk_idx = try device.buffer(@as(usize, topk) * 4, opt);
    defer topk_idx.deinit();
    const nkeys_buf = try device.buffer(256, opt);
    defer nkeys_buf.deinit();
    const q_lat = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
    defer q_lat.deinit();
    const q_rope = try device.buffer(@as(usize, heads) * rope * 4, opt);
    defer q_rope.deinit();
    const cache_a = try device.buffer(@as(usize, n_keys) * kv_w * 2, opt);
    defer cache_a.deinit();
    const partial = try device.buffer(@as(usize, heads) * 16 * (kv_lora + 2) * 4, opt);
    defer partial.deinit();
    const o_lat = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
    defer o_lat.deinit();

    // Include deliberate score ties at the threshold so tie-breaking is exercised deterministically.
    var prng = std.Random.DefaultPrng.init(0x5A1E_2048);
    const rng = prng.random();
    const sc_s = scores.slice(f32, n_keys);
    for (sc_s, 0..) |*v, idx| {
        v.* = if ((idx % 11) == 0) 0.5 else rng.float(f32);
    }
    metas.slice(gl.kernels.RowMeta, 1)[0] = .{ .slot = 0, .seq_pos = n_keys - 1, .pos_t = n_keys - 1, .pos_h = n_keys - 1, .pos_w = n_keys - 1 };
    for (q_lat.slice(f32, @as(usize, heads) * kv_lora)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (q_rope.slice(f32, @as(usize, heads) * rope)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    fillBf16Pattern(cache_a, @as(usize, n_keys) * kv_w, 0xCAFE_01);

    const iargs: gl.kernels.IndexArgs = .{
        .rows = 1,
        .ih = 32,
        .id = 128,
        .rope = rope,
        .topk = topk,
        .max_ctx = n_keys,
        .score_stride = n_keys,
        .eps = 1e-6,
        .key_scale = 1.0,
        .head_scale = 1.0,
    };
    const margs: gl.kernels.MlaArgs = .{
        .rows = 1,
        .heads = heads,
        .nope = 192,
        .rope = rope,
        .v_dim = 256,
        .kv_lora = kv_lora,
        .kv_width = kv_w,
        .kvb_scale_cols = kv_lora / 32,
        .max_ctx = n_keys,
        .swa_window = 128,
        .topk = topk,
        .is_dual = 0,
        .is_swa_store = 0,
        .eps = 1e-5,
        .scale = 1.0 / 16.0,
        .swa_cap = 128,
    };

    const ref_idx = try t.allocator.alloc(u32, topk);
    defer t.allocator.free(ref_idx);
    const out_bytes = @as(usize, heads) * kv_lora * 4;
    const ref_out = try t.allocator.alloc(u8, out_bytes);
    defer t.allocator.free(ref_out);

    for (0..6) |rep| {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.index_topk);
        enc.setBuffer(scores, 0, 0);
        enc.setBuffer(metas, 0, 1);
        enc.setBuffer(topk_idx, 0, 2);
        enc.setBuffer(nkeys_buf, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.mla_attend);
        enc.setBuffer(q_lat, 0, 0);
        enc.setBuffer(q_rope, 0, 1);
        enc.setBuffer(metas, 0, 2);
        enc.setBuffer(topk_idx, 0, 3);
        enc.setBuffer(nkeys_buf, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_a, 0, 6);
        enc.setBuffer(partial, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = 1, .height = 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.mla_merge);
        enc.setBuffer(partial, 0, 0);
        enc.setBuffer(o_lat, 0, 1);
        enc.setValue(margs, 2);
        enc.dispatchGroups(.{ .width = heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const got_idx = topk_idx.slice(u32, topk);
        try t.expectEqual(topk, nkeys_buf.slice(u32, 1)[0]);
        for (1..topk) |j| try t.expect(got_idx[j - 1] < got_idx[j]);
        if (rep == 0) {
            @memcpy(ref_idx, got_idx);
            @memcpy(ref_out, o_lat.contents()[0..out_bytes]);
        } else {
            try t.expectEqualSlices(u32, ref_idx, got_idx);
            try t.expectEqualSlices(u8, ref_out, o_lat.contents()[0..out_bytes]);
        }
    }
}

test "glm_loop: verify(2x9) matches decode(1), prefill(N) matches 7+(N-7), and sc==247 is finite" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const opt = mtl.ResourceOptions.shared;
    const K: u32 = 128;
    const N: u32 = 128;
    const total_rows: u32 = 72; // exercises both >= 64 full tile and tail in NAX prefill
    const x_all = try device.buffer(@as(usize, total_rows) * K * 2, opt);
    defer x_all.deinit();
    const x_tmp = try device.buffer(@as(usize, total_rows) * K * 2, opt);
    defer x_tmp.deinit();
    const w_mx = try device.buffer(@as(usize, N) * K, opt);
    defer w_mx.deinit();
    const s_mx = try device.buffer(@as(usize, N) * (K / 32), opt);
    defer s_mx.deinit();
    const y_a = try device.buffer(@as(usize, total_rows) * N * 2, opt);
    defer y_a.deinit();
    const y_b = try device.buffer(@as(usize, total_rows) * N * 2, opt);
    defer y_b.deinit();

    fillBf16Pattern(x_all, @as(usize, total_rows) * K, 0x1001);
    fillMxfp8Pattern(w_mx, s_mx, N, K, 0x2002);
    const lin: gl.weights.LinearW = .{ .w = .{ .buf = w_mx }, .s = .{ .buf = s_mx }, .in_dim = K, .out_dim = N };
    const row_x_b: usize = @as(usize, K) * 2;
    const row_y_b: usize = @as(usize, N) * 2;

    // 1) verify(2x9 = 18 rows, allow_nax=false) vs 18x single-row decode(1, allow_nax=false)
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_all, lin, y_a, 18, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    for (0..18) |r| {
        @memcpy(x_tmp.contents()[0..row_x_b], x_all.contents()[r * row_x_b ..][0..row_x_b]);
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, 1, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u8, y_a.contents()[r * row_y_b ..][0..row_y_b], y_b.contents()[0..row_y_b]);
    }

    // 2) prefill(72, allow_nax=true) vs prefill(7) + prefill(65) (both allow_nax=true)
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_all, lin, y_a, total_rows, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const splits = [_][2]usize{ .{ 0, 7 }, .{ 7, total_rows - 7 } };
    for (splits) |sp| {
        const off = sp[0];
        const cnt = sp[1];
        @memcpy(x_tmp.contents()[0 .. cnt * row_x_b], x_all.contents()[off * row_x_b ..][0 .. cnt * row_x_b]);
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, @intCast(cnt), true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u8, y_a.contents()[off * row_y_b ..][0 .. cnt * row_y_b], y_b.contents()[0 .. cnt * row_y_b]);
    }

    // 3) sc == 247 edge case: must stay finite (never overflow half2 * 256 to +inf/NaN)
    @memset(x_tmp.contents()[0..row_x_b], 0);
    x_tmp.slice(u16, K)[0] = f32ToBf16(1.0);
    @memset(w_mx.contents()[0 .. @as(usize, N) * K], 0);
    w_mx.contents()[0] = 0x38; // E4M3FN 1.0
    @memset(s_mx.contents()[0 .. @as(usize, N) * (K / 32)], 127);
    s_mx.contents()[0] = 247; // 2^120: 2^120 * 256 would overflow f32 if half2 fast path ran
    for ([_]bool{ false, true }) |allow_nax| {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, 1, allow_nax);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const bits: u32 = @as(u32, y_b.slice(u16, 1)[0]) << 16;
        const val: f32 = @bitCast(bits);
        try t.expect(std.math.isFinite(val) and val > 0.0);
    }
}

test "glm_loop: EP=2 per-pair split + scatter + single combine is byte-equal to single-node MoE" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    var c: gl.config.Config = .{
        .hidden = 64,
        .layers = 4,
        .dense_layers = 0,
        .experts = 8,
        .topk = 4,
        .moe_inter = 64,
        .quant = .mxfp8,
    };
    const lay = try gl.expert_cache.ExpertLayout.init(&c);
    const opt = mtl.ResourceOptions.shared;
    const slab = try device.buffer(@as(usize, c.experts) * lay.slot_bytes, opt);
    defer slab.deinit();
    var prng = std.Random.DefaultPrng.init(0xE920_0001);
    const rng = prng.random();
    const sb_all = slab.contents()[0 .. @as(usize, c.experts) * lay.slot_bytes];
    for (sb_all) |*b| b.* = rng.intRangeAtMost(u8, 0, 0x7E);
    // Keep scale bytes in safe range [120..128]
    for (0..c.experts) |e| {
        const base = e * lay.slot_bytes;
        @memset(sb_all[base + lay.gate_s_off ..][0 .. c.moe_inter * (c.hidden / 32)], 124);
        @memset(sb_all[base + lay.up_s_off ..][0 .. c.moe_inter * (c.hidden / 32)], 124);
        @memset(sb_all[base + lay.down_s_off ..][0 .. c.hidden * (c.moe_inter / 32)], 124);
    }

    var tmpl: [8]gl.expert_cache.MoeJob = undefined;
    for (0..8) |e| {
        const bo: u64 = @as(u64, e) * lay.slot_bytes;
        tmpl[e] = .{
            .gate_w_off = bo + lay.gate_w_off,
            .gate_s_off = bo + lay.gate_s_off,
            .up_w_off = bo + lay.up_w_off,
            .up_s_off = bo + lay.up_s_off,
            .down_w_off = bo + lay.down_w_off,
            .down_s_off = bo + lay.down_s_off,
        };
    }

    var ec_full: gl.expert_cache.ExpertCache = .{ .gpa = t.allocator, .c = c, .layout = lay, .shards = undefined };
    var ec_r0 = ec_full;
    var ec_r1 = ec_full;
    ec_full.pinned[0] = .{ .count = 1, .jobs = &tmpl };
    ec_full.pinned[0].bufs[0] = slab;
    ec_r0.pinned[0] = ec_full.pinned[0];
    ec_r1.pinned[0] = ec_full.pinned[0];
    for (0..8) |e| {
        ec_full.ep_owned[0].set(e);
        if (e < 4) ec_r0.ep_owned[0].set(e) else ec_r1.ep_owned[0].set(e);
    }

    const rows: u32 = 6;
    const pick_n: usize = @as(usize, rows) * c.topk;
    const x_buf = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer x_buf.deinit();
    const shared_buf = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer shared_buf.deinit();
    const wts_buf = try device.buffer(pick_n * 4, opt);
    defer wts_buf.deinit();
    const jobs_buf = try device.buffer(@as(usize, c.experts) * @sizeOf(gl.expert_cache.MoeJob), opt);
    defer jobs_buf.deinit();
    const pairs_buf = try device.buffer(pick_n * 4, opt);
    defer pairs_buf.deinit();
    const act_buf = try device.buffer(pick_n * c.moe_inter * 2, opt);
    defer act_buf.deinit();
    const routed_ref = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_ref.deinit();
    const routed_r0 = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_r0.deinit();
    const routed_r1 = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_r1.deinit();
    const out_ref = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer out_ref.deinit();
    const out_ep = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer out_ep.deinit();

    fillBf16Pattern(x_buf, @as(usize, rows) * c.hidden, 0x3333);
    fillBf16Pattern(shared_buf, @as(usize, rows) * c.hidden, 0x4444);
    const pick = [_]u32{ 0, 5, 2, 7, 4, 1, 6, 3, 7, 6, 5, 4, 0, 1, 2, 3, 5, 0, 7, 2, 3, 4, 1, 6 };
    for (wts_buf.slice(f32, pick_n), 0..) |*w, idx| w.* = 0.15 + 0.05 * @as(f32, @floatFromInt(idx % 5));

    // Single-node reference
    {
        const nj = gl.ep_split.prepareOwnedJobs(&ec_full, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_full, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_ref, nj, false);
        enc.barrier();
        try k.encodeMoeCombine(enc, routed_ref, wts_buf, shared_buf, out_ref, rows, c.hidden, c.topk);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    // EP=2 split: Rank 0 owned + Rank 1 owned -> pack -> scatter -> single combine on Rank 0
    @memset(routed_r0.contents()[0 .. pick_n * c.hidden * 2], 0xAA);
    @memset(routed_r1.contents()[0 .. pick_n * c.hidden * 2], 0x55);
    {
        const nj0 = gl.ep_split.prepareOwnedJobs(&ec_r0, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_r0, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_r0, nj0, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    {
        const nj1 = gl.ep_split.prepareOwnedJobs(&ec_r1, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_r1, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_r1, nj1, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const row_b: usize = @as(usize, c.hidden) * 2;
    const packed_buf = try t.allocator.alloc(u8, pick_n * row_b);
    defer t.allocator.free(packed_buf);
    const n_packed = try gl.ep_split.packOwnedPairs(&ec_r1, 0, &pick, routed_r1.contents()[0 .. pick_n * row_b], packed_buf);
    try gl.ep_split.scatterRemotePairs(&ec_r0, 0, &pick, packed_buf[0..n_packed], routed_r0.contents()[0 .. pick_n * row_b]);
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeCombine(enc, routed_r0, wts_buf, shared_buf, out_ep, rows, c.hidden, c.topk);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqualSlices(u8, out_ref.contents()[0 .. @as(usize, rows) * row_b], out_ep.contents()[0 .. @as(usize, rows) * row_b]);
}
