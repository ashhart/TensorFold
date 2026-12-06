//! GLM-5.3 Metal Wave 18 decode parity tests: router GEMV, straddle-256/tree MLA, BF16 LM argmax, and DFlash2.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const g = tf.glm_dsa;
const kn = g.kernels;

fn bf16(f: f32) u16 {
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

fn bf16rne(f: f32) f32 {
    const u: u32 = @bitCast(f);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @bitCast(r & 0xFFFF0000);
}

fn ref(b: mtl.Buffer) kn.Ref {
    return .{ .buf = b };
}

fn refAt(b: mtl.Buffer, off: usize) kn.Ref {
    return .{ .buf = b, .off = off };
}

fn shBuf(dev: mtl.Device, sz: usize) !mtl.Buffer {
    return dev.buffer(@max(sz, 16), mtl.ResourceOptions.shared);
}

fn deinitAll(bufs: []const mtl.Buffer) void {
    for (bufs) |b| b.deinit();
}

fn submitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
}

fn expectZeroBitDiffs(a: []const u32, b: []const u32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqual(x, y);
}

test "glm_dsa Metal decode: 128x256t router GEMV has 0-bit parity across R=1..8" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const hid: u32 = 2048;
    const exp: u32 = 256;
    const X = try shBuf(device, 8 * hid * 4);
    const W = try shBuf(device, exp * hid * 2);
    const L1 = try shBuf(device, 8 * exp * 4);
    const LR = try shBuf(device, 8 * exp * 4);
    defer deinitAll(&.{ X, W, L1, LR });

    var prng = std.Random.DefaultPrng.init(31);
    const rnd = prng.random();
    for (X.slice(f32, 8 * hid)) |*v| v.* = rnd.floatNorm(f32) * 0.3;
    for (W.slice(u16, exp * hid)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.3);

    const ra1: kn.fast.RouterFusedArgs = .{ .rows = 1, .experts = exp, .hidden = hid, .topk = 8, .loc = 512, .slots = 9, .scale = 2.5 };
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.routerGemv(&K.k.fast_p, e, refAt(X, r * hid * 4), ref(W), ra1, refAt(L1, r * exp * 4));
        e.end();
        try submitAndWait(cb);
    }
    for (2..9) |R_usize| {
        var rar = ra1;
        rar.rows = @intCast(R_usize);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.routerGemv(&K.k.fast_p, e, ref(X), ref(W), rar, ref(LR));
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(L1.slice(u32, R_usize * exp), LR.slice(u32, R_usize * exp));
    }
}

test "glm_dsa Metal decode: attendDecode has 0-bit parity across short, straddle-256, and trees" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const heads: u32 = 16;
    const slot_keys: u32 = 320;
    const kvb_rows: u32 = 448 * heads;
    const kvb_bytes: usize = @as(usize, kvb_rows) * 512;
    const kvb_sb: usize = ((kvb_rows + 127) / 128) * 4;
    const W = try shBuf(device, kvb_bytes + kvb_sb * 4 + 256);
    const qlat = try shBuf(device, 8 * heads * 512 * 4);
    const qrope = try shBuf(device, 8 * heads * 64 * 4);
    const cache = try shBuf(device, slot_keys * 576 * 2);
    const keys = try shBuf(device, 8 * 2048 * 4);
    const rows_buf = try shBuf(device, 8 * @sizeOf(kn.Row));
    const partial = try shBuf(device, 8 * heads * 16 * 514 * 4);
    const olat = try shBuf(device, 8 * heads * 512 * 4);
    const o1 = try shBuf(device, 8 * heads * 256 * 4);
    const o8 = try shBuf(device, 8 * heads * 256 * 4);
    const p8_buf = try shBuf(device, 8 * heads * 16 * 514 * 4);
    const p16_buf = try shBuf(device, 8 * heads * 16 * 514 * 4);
    defer deinitAll(&.{ W, qlat, qrope, cache, keys, rows_buf, partial, olat, o1, o8, p8_buf, p16_buf });

    var prng = std.Random.DefaultPrng.init(99);
    const rnd = prng.random();
    for (W.slice(u8, kvb_bytes)) |*b| b.* = rnd.int(u8) & 0x7F;
    const sc: [*]f32 = @ptrCast(@alignCast(W.slice(u8, kvb_bytes + kvb_sb * 4).ptr + kvb_bytes));
    for (0..kvb_sb) |i| sc[i] = 0.002 + 0.0001 * @as(f32, @floatFromInt(i % 7));
    for (qlat.slice(f32, 8 * heads * 512)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (qrope.slice(f32, 8 * heads * 64)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (cache.slice(u16, slot_keys * 576)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.2);

    // Case 1: short context (<256) and Case 2: straddle-256 (pos = 252..259)
    for ([_]u32{ 100, 252 }) |base_pos| {
        const rs = rows_buf.slice(kn.Row, 8);
        for (0..8) |r| rs[r] = .{ .slot = 0, .pos = base_pos + @as(u32, @intCast(r)), .list = 0, .nkeys = 0 };
        for (0..8) |r| {
            const ma1: kn.MlaArgs = .{ .rows = 1, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .kvb = 0, .kvb_scale = kvb_bytes };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try std.testing.expect(kn.attendDecode(&K.k, e, refAt(qlat, r * heads * 512 * 4), refAt(qrope, r * heads * 64 * 4), refAt(rows_buf, r * @sizeOf(kn.Row)), ref(keys), ref(cache), ma1, ref(partial), ref(olat), base_pos + @as(u32, @intCast(r)), W, refAt(o1, r * heads * 256 * 4), null));
            e.end();
            try submitAndWait(cb);
        }
        const ma8: kn.MlaArgs = .{ .rows = 8, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .kvb = 0, .kvb_scale = kvb_bytes };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try std.testing.expect(kn.attendDecode(&K.k, e, ref(qlat), ref(qrope), ref(rows_buf), ref(keys), ref(cache), ma8, ref(partial), ref(olat), base_pos + 7, W, ref(o8), null));
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(o1.slice(u32, 8 * heads * 256), o8.slice(u32, 8 * heads * 256));
    }

    // Case 3: 16h decode kernel vs 8h decode kernel on branching tree at pos=280
    const rs = rows_buf.slice(kn.Row, 8);
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1, 4, 2 };
    var depths: [8]u32 = undefined;
    const tree = try g.engine.tr.packAnc(280, &parents, &depths);
    for (0..8) |r| rs[r] = .{ .slot = 0, .pos = 280 + depths[r], .list = 0, .nkeys = 0 };
    const ma_t: kn.MlaArgs = .{ .rows = 8, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .pad2 = 16, .kvb = 0, .kvb_scale = kvb_bytes, .tree = tree };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(K.k.attend_flash_decode);
        inline for (.{ qlat, qrope, rows_buf, keys, cache }, 0..) |b, idx| e.setBuffer(b, 0, idx);
        e.setValue(ma_t, 5);
        e.setBuffer(p8_buf, 0, 6);
        e.dispatchGroups(.{ .width = heads / 8, .height = 16, .depth = 8 }, .{ .width = 256 });
        e.setPipeline(K.k.attend_flash_decode_16h);
        inline for (.{ qlat, qrope, rows_buf, keys, cache }, 0..) |b, idx| e.setBuffer(b, 0, idx);
        e.setValue(ma_t, 5);
        e.setBuffer(p16_buf, 0, 6);
        e.dispatchGroups(.{ .width = heads / 16, .height = 16, .depth = 8 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(p8_buf.slice(u32, 8 * heads * 16 * 514), p16_buf.slice(u32, 8 * heads * 16 * 514));
}

test "glm_dsa Metal decode: BF16 LM-head argmax R=1 vs R=2..8 has 0-bit parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const V: u32 = 1024;
    const H: u32 = 1024;
    const X = try shBuf(device, 8 * H * 4);
    const W = try shBuf(device, V * H * 2);
    const part = try shBuf(device, 8 * ((V + 7) / 8) * 8);
    const out1 = try shBuf(device, 8 * 8);
    const outR = try shBuf(device, 8 * 8);
    defer deinitAll(&.{ X, W, part, out1, outR });

    var prng = std.Random.DefaultPrng.init(5546);
    const rnd = prng.random();
    for (X.slice(f32, 8 * H)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (W.slice(u16, V * H)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);

    const n1 = (V + 15) / 16;
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.lmBf16Argmax(&K.k.fast_p, e, refAt(X, r * H * 4), ref(W), .{ V, H, 100, 1 }, ref(part), n1);
        e.barrier();
        kn.fast.lmArgmaxReduce(&K.k.fast_p, e, ref(part), n1, refAt(out1, r * 8), 1);
        e.end();
        try submitAndWait(cb);
    }
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        const nR: u32 = if (R <= 7) (V + 7) / 8 else (V + 15) / 16;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.lmBf16Argmax(&K.k.fast_p, e, ref(X), ref(W), .{ V, H, 100, R }, ref(part), nR);
        e.barrier();
        kn.fast.lmArgmaxReduce(&K.k.fast_p, e, ref(part), nR, ref(outR), R);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(out1.slice(u32, R * 2), outR.slice(u32, R * 2));
    }
}

test "glm_dsa Metal decode: DFlash2 4-pass Q8, seq GU, vec32 LM-Q8, and MMA attend parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try g.dflash2_load.Pipes.load(device);
    defer pipes.deinit();

    const rows: u32 = 8;
    const K_dim: u32 = 1024;
    const N_dim: u32 = 256;
    const nkeys: u32 = 40;
    const Rbuf = try shBuf(device, rows * K_dim * 4);
    const Nw = try shBuf(device, K_dim * 2);
    const X = try shBuf(device, rows * K_dim * 6);
    const W = try shBuf(device, N_dim * K_dim);
    const S = try shBuf(device, N_dim * (K_dim / 64) * 2);
    const meta = try shBuf(device, 64);
    const Ya = try shBuf(device, rows * N_dim * 4);
    const Yb = try shBuf(device, rows * N_dim * 4);
    const Act = try shBuf(device, rows * N_dim * 2);
    const Tv = try shBuf(device, 7 * (N_dim / 32) * 16 * 4);
    const Ti = try shBuf(device, 7 * (N_dim / 32) * 16 * 4);
    const Qbf = try shBuf(device, rows * 8 * 128 * 2);
    const Kbf = try shBuf(device, 64 * 128 * 2);
    const Vbf = try shBuf(device, 64 * 128 * 2);
    const Pm = try shBuf(device, rows * 8 * 2 * 4);
    const Pl = try shBuf(device, rows * 8 * 2 * 4);
    const Po = try shBuf(device, rows * 8 * 2 * 128 * 4);
    const Ao = try shBuf(device, rows * 8 * 128 * 2);
    defer deinitAll(&.{ Rbuf, Nw, X, W, S, meta, Ya, Yb, Act, Tv, Ti, Qbf, Kbf, Vbf, Pm, Pl, Po, Ao });

    var prng = std.Random.DefaultPrng.init(8080);
    const rnd = prng.random();
    for (Rbuf.slice(f32, rows * K_dim)) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    for (Nw.slice(u16, K_dim)) |*v| v.* = bf16(0.5 + 0.5 * rnd.float(f32));
    for (W.slice(u8, N_dim * K_dim)) |*b| b.* = @bitCast(@as(i8, @intCast(rnd.intRangeAtMost(i32, -120, 120))));
    for (S.slice(f16, N_dim * (K_dim / 64))) |*s| s.* = @floatCast(0.01 + 0.01 * rnd.float(f32));
    for (Qbf.slice(u16, rows * 8 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    for (Kbf.slice(u16, 64 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    for (Vbf.slice(u16, 64 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    meta.slice(u32, 4)[0] = 2;

    const NormArgs = extern struct { rows: u32, width: u32, add: u32, eps: f32 };
    const GemvArgs = extern struct { rows: u32, K: u32, N: u32, out_stride: u32, in_bf16: u32, pack_rank: u32, pack_tp: u32, pack_slot_u2: u32 };
    const LmArgs = extern struct { vocab_loc: u32, K: u32, vocab_lo: u32, rows: u32, n_tgs: u32, p0: u32 = 0, p1: u32 = 0, p2: u32 = 0 };
    const AttArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, gqa: u32, lo: u32, hi: u32, ring: u32, n_splits: u32, scale: f32, dyn_meta: u32 = 0, window: u32 = 0, sl_from: u32 = 0, split_sz: u32 = 32, p0: u32 = 0, p1: u32 = 0, p2: u32 = 0 };
    const xh_off: usize = rows * K_dim * 4;
    const aa: AttArgs = .{ .rows = rows, .heads = 8, .kv_heads = 1, .gqa = 8, .lo = 3, .hi = 3 + nkeys, .ring = 64, .n_splits = 2, .scale = 1.0 / @sqrt(128.0) };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes.norm);
        inline for (.{ Rbuf, Rbuf, Nw }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(NormArgs{ .rows = rows, .width = K_dim, .add = 0, .eps = 1e-5 }, 3);
        e.setBuffer(X, 0, 4);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        e.barrier();
        // 1. 4-pass 128t zero-barrier q8_gemv_q2_xh vs q8_gemv_n: 0-bit exact!
        e.setPipeline(pipes.q8_gemv);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Ya, Ya, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 256 });
        e.setPipeline(pipes.q8_gemv_q2_xh);
        e.setBuffer(X, xh_off, 0);
        inline for (.{ W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 2, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Yb, Yb }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 128 });
        // 2. Sequential gate-then-up q8_gu_silu_n (W as both gate and up).
        e.setPipeline(pipes.q8_gu_silu);
        e.setBuffer(X, xh_off, 0);
        inline for (.{ W, S, W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 2, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 5);
        e.setBuffer(Act, 0, 6);
        e.dispatchGroups(.{ .width = N_dim / 8 }, .{ .width = 256 });
        // 3. Vector LM-Q8 vec32_256 reading companion Xh rows 1..7.
        e.setPipeline(pipes.lm_q8_topk);
        e.setBuffer(X, xh_off + K_dim * 2, 0);
        inline for (.{ W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(LmArgs{ .vocab_loc = N_dim, .K = K_dim, .vocab_lo = 10, .rows = 7, .n_tgs = N_dim / 32 }, 3);
        inline for (.{ Tv, Ti }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 32 }, .{ .width = 256 });
        // 4. Hardware BF16 MMA df2_attend_split + df2_attend_merge.
        e.setPipeline(pipes.attend);
        inline for (.{ Qbf, Kbf, Vbf }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(aa, 3);
        inline for (.{ Pm, Pl, Po, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 2 }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(pipes.merge);
        inline for (.{ Pm, Pl, Po }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(aa, 3);
        inline for (.{ Ao, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = 8, .height = rows }, .{ .width = 32 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, rows * N_dim), Yb.slice(u32, rows * N_dim));
    const ya_f = Ya.slice(f32, rows * N_dim);
    const act_h = Act.slice(f16, rows * N_dim);
    for (0..rows * N_dim) |idx| {
        const g0 = ya_f[idx];
        const s0: f32 = 1.0 / (1.0 + @exp(-g0));
        const v_bf = bf16rne(bf16rne(g0 * s0) * bf16rne(g0));
        const exp_h: f16 = @floatCast(std.math.clamp(v_bf * 0.03125, -65504.0, 65504.0));
        try std.testing.expect(@abs(@as(f32, act_h[idx]) - @as(f32, exp_h)) <= 1e-2 + 1e-3 * @abs(@as(f32, exp_h)));
    }
    const tv_f = Tv.slice(f32, 7 * (N_dim / 32) * 16);
    const ti_u = Ti.slice(u32, 7 * (N_dim / 32) * 16);
    for (0..7) |r| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..N_dim) |c| if (ya_f[(r + 1) * N_dim + c] > best_v) {
            best_v = ya_f[(r + 1) * N_dim + c];
            best_i = @intCast(10 + c);
        };
        var gpu_v: f32 = -std.math.inf(f32);
        var gpu_i: u32 = 0;
        for (0..(N_dim / 32) * 16) |k| if (tv_f[r * (N_dim / 32) * 16 + k] > gpu_v) {
            gpu_v = tv_f[r * (N_dim / 32) * 16 + k];
            gpu_i = ti_u[r * (N_dim / 32) * 16 + k];
        };
        try std.testing.expectEqual(best_i, gpu_i);
        try std.testing.expectEqual(@as(u32, @bitCast(best_v)), @as(u32, @bitCast(gpu_v)));
    }
    // 5. Verify dyn_meta (rows | 0x100, meta[0]=2) in df2_q8_gemv_n.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes.q8_gemv);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows | 0x100, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Yb, Yb, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, 2 * N_dim), Yb.slice(u32, 2 * N_dim));
    for (Yb.slice(u32, rows * N_dim)[2 * N_dim ..]) |v| try std.testing.expectEqual(@as(u32, 0), v);
    const q_u = Qbf.slice(u16, rows * 8 * 128);
    const k_u = Kbf.slice(u16, 64 * 128);
    const v_u = Vbf.slice(u16, 64 * 128);
    const ao_h = Ao.slice(f16, rows * 8 * 128);
    for (0..rows) |r| {
        var sc: [40]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..nkeys) |j| {
            var dot_v: f32 = 0;
            const sl = (3 + j) % 64;
            for (0..128) |d| dot_v += @as(f32, @bitCast(@as(u32, q_u[(r * 8) * 128 + d]) << 16)) * @as(f32, @bitCast(@as(u32, k_u[sl * 128 + d]) << 16));
            sc[j] = dot_v * aa.scale;
            mx = @max(mx, sc[j]);
        }
        var sum_e: f32 = 0;
        for (0..nkeys) |j| {
            sc[j] = @exp(sc[j] - mx);
            sum_e += sc[j];
        }
        var ref_d0: f32 = 0;
        for (0..nkeys) |j| ref_d0 += (sc[j] / sum_e) * @as(f32, @bitCast(@as(u32, v_u[((3 + j) % 64) * 128]) << 16));
        try std.testing.expect(@abs(@as(f32, ao_h[(r * 8) * 128]) * 32.0 - ref_d0) < 3e-3);
    }
}

test "glm_dsa Wave 18 opt-in defaults: clipped/approximate prefill switches default off" {
    try std.testing.expect(!g.prompt.useAtomicMoEDown(256, null));
    try std.testing.expect(!g.prompt.useAtomicMoEDown(1024, null));
    try std.testing.expect(!g.prompt.useAtomicMoEDown(128, true));
    try std.testing.expect(g.prompt.useAtomicMoEDown(256, true));
    try std.testing.expect(!g.prompt.usePrefillSp(4, 256, 6144, null));
    try std.testing.expect(!g.prompt.usePrefillSp(8, 1024, 6144, null));
    try std.testing.expect(!g.prompt.usePrefillSp(2, 256, 6144, true));
    try std.testing.expect(g.prompt.usePrefillSp(4, 256, 6144, true));
    try std.testing.expect(!g.prompt.usePrefill2Mb(4, 1024, 6144, null));
    try std.testing.expect(g.prompt.usePrefill2Mb(4, 1024, 6144, true));
    try std.testing.expect(!g.amx_prefill.enabledFrom(null));
    try std.testing.expect(!g.amx_prefill.enabledFrom(false));
    try std.testing.expect(g.amx_prefill.enabledFrom(true));
    try std.testing.expect(!g.amx_prefill.isEnabled());
    try std.testing.expect(!g.hf_weights.lmHeadUsesQ8(null));
    try std.testing.expect(g.hf_weights.lmHeadUsesQ8(true));
}

test "glm_dsa Metal prompt MoE: default slot-ordered FP32 stays exact above 910 clip where opt-in atomic clips" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const rows: u32 = 1;
    const loc: u32 = 128;
    const hid: u32 = 128;
    const topk: u32 = 8;
    const slots: u32 = 9;
    const nexp: u32 = 257; // 256 routed + shared expert 256
    const fa: kn.Fp8MoeArgs = .{ .rows = rows, .loc = loc, .hidden = hid, .topk = topk, .slots = slots, .experts = 256, .loc_blocks = 1, .hid_blocks = 1 };

    const pick = try shBuf(device, rows * topk * 4);
    const wts8 = try shBuf(device, rows * topk * 4);
    const jobs = try shBuf(device, nexp * 16);
    const members = try shBuf(device, nexp * 32 * 4);
    const wts9 = try shBuf(device, rows * slots * 4);
    const dispatch = try shBuf(device, 32);
    const act = try shBuf(device, rows * slots * loc * 4);
    const down_w = try shBuf(device, nexp * hid * loc);
    const down_s = try shBuf(device, nexp * 4);
    const z = try shBuf(device, rows * slots * hid * 4);
    const out_fp32 = try shBuf(device, rows * hid * 4);
    const out_atom = try shBuf(device, rows * hid * 4);
    defer deinitAll(&.{ pick, wts8, jobs, members, wts9, dispatch, act, down_w, down_s, z, out_fp32, out_atom });

    for (0..topk) |k| {
        pick.slice(i32, topk)[k] = @intCast(k);
        wts8.slice(f32, topk)[k] = 1.0;
    }
    @memset(act.slice(f32, slots * loc), 2.0); // 128 * 2.0 * (0x38 -> 1.0 * 4.0) = 1024.0 > 910.0 per slot
    @memset(down_w.slice(u8, nexp * hid * loc), 0x38);
    @memset(down_s.slice(f32, nexp), 4.0);
    @memset(z.slice(f32, slots * hid), 0.0);
    @memset(out_fp32.slice(f32, hid), 0.0);
    @memset(out_atom.slice(u32, hid), 0);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(K.k.fp8_moe_prompt_jobs);
    e.setBuffer(pick, 0, 0);
    e.setBuffer(wts8, 0, 1);
    e.setValue(fa, 2);
    e.setBuffer(jobs, 0, 3);
    e.setBuffer(members, 0, 4);
    e.setBuffer(wts9, 0, 5);
    e.setBuffer(dispatch, 0, 6);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 1024 });
    e.barrier();
    // Default path (atomic_down == false): slot-ordered FP32 down + combine.
    e.setPipeline(K.k.fp8_moe_prompt_down);
    e.setBuffer(act, 0, 0);
    e.setBuffer(down_w, 0, 1);
    e.setBuffer(down_s, 0, 2);
    e.setBuffer(jobs, 0, 3);
    e.setBuffer(members, 0, 4);
    e.setValue(fa, 5);
    e.setBuffer(z, 0, 6);
    e.dispatchIndirect(dispatch, 16, .{ .width = 128 });
    e.barrier();
    e.setPipeline(K.k.fp8_moe_combine);
    e.setBuffer(z, 0, 0);
    e.setBuffer(wts9, 0, 1);
    e.setValue(fa, 2);
    e.setBuffer(out_fp32, 0, 3);
    e.dispatchGroups(.{ .width = (hid / 4 + 63) / 64, .height = rows }, .{ .width = 64 });
    e.barrier();
    // Opt-in path (TF_GLM_MOE_ATOMIC=1): clipped fixed-point atomic down + add_amx.
    e.setPipeline(K.k.fp8_moe_prompt_down_atomic);
    e.setBuffer(act, 0, 0);
    e.setBuffer(down_w, 0, 1);
    e.setBuffer(down_s, 0, 2);
    e.setBuffer(jobs, 0, 3);
    e.setBuffer(members, 0, 4);
    e.setValue(fa, 5);
    e.setBuffer(wts9, 0, 6);
    e.setBuffer(out_atom, 0, 7);
    e.dispatchIndirect(dispatch, 16, .{ .width = 128 });
    e.barrier();
    e.setPipeline(K.k.fp8_moe_add_amx);
    e.setBuffer(out_atom, 0, 0);
    e.setBuffer(out_atom, 0, 1);
    e.setValue([2]u32{ hid / 4, 0 }, 2);
    e.dispatchGroups(.{ .width = (hid / 4 + 255) / 256 }, .{ .width = 256 });
    e.end();
    try submitAndWait(cb);

    for (out_fp32.slice(f32, hid), out_atom.slice(f32, hid)) |exact, clipped| {
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 9216.0))), @as(u32, @bitCast(exact)));
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 8190.0))), @as(u32, @bitCast(clipped)));
    }
}
