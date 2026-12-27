//! Live Metal 4 NAX parity tests for DFlash-2 Q8_g64 and Q4_g64 K=32 cooperative-input kernels.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

test "DFlash-2 Q8_g64 and Q4_g64 NAX kernels accumulate both K=32 halves accurately" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var pipes = try mg.dflash2.DfPipelines.init(dev, lib);
    defer pipes.deinit();
    const q8_quant = pipes.q8_quant orelse return error.SkipZigTest;
    const q8_bf16 = pipes.q8_nax_bf16 orelse return error.SkipZigTest;
    const q8_f32 = pipes.q8_nax_f32 orelse return error.SkipZigTest;
    const q8_gu = pipes.q8_nax_gu_swiglu orelse return error.SkipZigTest;
    const q4_quant = pipes.q4_quant orelse return error.SkipZigTest;
    const q4_f32 = pipes.q4_nax_f32 orelse return error.SkipZigTest;

    const R: u32 = 4;
    const N: u32 = 16;
    const K: u32 = 512;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const x_buf = try dev.buffer(R * K * 2, opts);
    defer x_buf.deinit();
    const wg_buf = try dev.buffer(N * K * 2, opts);
    defer wg_buf.deinit();
    const wu_buf = try dev.buffer(N * K * 2, opts);
    defer wu_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xDF20_2602);
    const rng = prng.random();
    const x_u16 = x_buf.slice(u16, R * K);
    const wg_u16 = wg_buf.slice(u16, N * K);
    const wu_u16 = wu_buf.slice(u16, N * K);

    // Zero k%32 < 16 on row 0 so a truncated 8-element cooperative input yields 0 instead of the true dot product.
    for (0..R) |r| {
        for (0..K) |k| {
            const v: f32 = if (r == 0 and (k & 31) < 16) 0.0 else (rng.float(f32) * 2.0 - 1.0) * 0.5;
            x_u16[r * K + k] = f32ToBf16(v);
        }
    }
    for (0..N) |n| {
        for (0..K) |k| {
            const g: f32 = if (n == 0 and (k & 31) < 16) 0.0 else if (n == 0) 0.25 else (rng.float(f32) * 2.0 - 1.0) * 0.25;
            const u: f32 = if (n == 0 and (k & 31) < 16) 0.0 else if (n == 0) 0.5 else (rng.float(f32) * 2.0 - 1.0) * 0.25;
            wg_u16[n * K + k] = f32ToBf16(g);
            wu_u16[n * K + k] = f32ToBf16(u);
        }
    }

    const q8_wp_g = try dev.buffer(N * K, opts);
    defer q8_wp_g.deinit();
    const q8_sp_g = try dev.buffer((N * K) / 32, opts);
    defer q8_sp_g.deinit();
    const q8_wp_u = try dev.buffer(N * K, opts);
    defer q8_wp_u.deinit();
    const q8_sp_u = try dev.buffer((N * K) / 32, opts);
    defer q8_sp_u.deinit();
    const q4_wp = try dev.buffer((N * K) / 2, opts);
    defer q4_wp.deinit();
    const q4_sp = try dev.buffer((N * K) / 16, opts);
    defer q4_sp.deinit();

    const y_f32 = try dev.buffer(R * N * 4, opts);
    defer y_f32.deinit();
    const y_bf16 = try dev.buffer(R * N * 2, opts);
    defer y_bf16.deinit();
    const y_gu = try dev.buffer(R * N * 2, opts);
    defer y_gu.deinit();
    const y_q4 = try dev.buffer(R * N * 4, opts);
    defer y_q4.deinit();

    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    const setup = mg.dflash2.Q8SetupArgs{ .N = N, .K = K };
    const pack_g = mtl.Size.of(K / 64, N / 16, 1);
    const pack_tg = mtl.Size.of(128, 1, 1);

    e.setPipeline(q8_quant);
    e.setBuffer(wg_buf, 0, 0);
    e.setBuffer(q8_wp_g, 0, 1);
    e.setBuffer(q8_sp_g, 0, 2);
    e.setValue(setup, 3);
    e.dispatchGroups(pack_g, pack_tg);

    e.setBuffer(wu_buf, 0, 0);
    e.setBuffer(q8_wp_u, 0, 1);
    e.setBuffer(q8_sp_u, 0, 2);
    e.setValue(setup, 3);
    e.dispatchGroups(pack_g, pack_tg);

    e.setPipeline(q4_quant);
    e.setBuffer(wg_buf, 0, 0);
    e.setBuffer(q4_wp, 0, 1);
    e.setBuffer(q4_sp, 0, 2);
    e.setValue(setup, 3);
    e.dispatchGroups(pack_g, pack_tg);

    const da = mg.kernels.DenseArgs{ .K = K, .N = N, .rows = R, .x_stride = K, .y_stride = N };
    const mm_g = mtl.Size.of(N / 16, 1, 1);
    const mm_tg = mtl.Size.of(256, 1, 1);

    e.setPipeline(q8_f32);
    e.setBuffer(x_buf, 0, 0);
    e.setBuffer(q8_wp_g, 0, 1);
    e.setBuffer(q8_sp_g, 0, 2);
    e.setBuffer(y_f32, 0, 3);
    e.setValue(da, 4);
    e.dispatchGroups(mm_g, mm_tg);

    e.setPipeline(q8_bf16);
    e.setBuffer(x_buf, 0, 0);
    e.setBuffer(q8_wp_g, 0, 1);
    e.setBuffer(q8_sp_g, 0, 2);
    e.setBuffer(y_bf16, 0, 3);
    e.setValue(da, 4);
    e.dispatchGroups(mm_g, mm_tg);

    e.setPipeline(q8_gu);
    e.setBuffer(x_buf, 0, 0);
    e.setBuffer(q8_wp_g, 0, 1);
    e.setBuffer(q8_sp_g, 0, 2);
    e.setBuffer(q8_wp_u, 0, 3);
    e.setBuffer(q8_sp_u, 0, 4);
    e.setBuffer(y_gu, 0, 5);
    e.setValue(da, 6);
    e.dispatchGroups(mm_g, mm_tg);

    e.setPipeline(q4_f32);
    e.setBuffer(x_buf, 0, 0);
    e.setBuffer(q4_wp, 0, 1);
    e.setBuffer(q4_sp, 0, 2);
    e.setBuffer(y_q4, 0, 3);
    e.setValue(da, 4);
    e.dispatchGroups(mm_g, mm_tg);

    e.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);

    const got_f32 = y_f32.slice(f32, R * N);
    const got_bf16 = y_bf16.slice(u16, R * N);
    const got_gu = y_gu.slice(u16, R * N);
    const got_q4 = y_q4.slice(f32, R * N);

    for (0..R) |r| {
        for (0..N) |n| {
            var ref_g: f32 = 0.0;
            var ref_u: f32 = 0.0;
            for (0..K) |k| {
                const xv = bf16ToF32(x_u16[r * K + k]);
                ref_g += xv * bf16ToF32(wg_u16[n * K + k]);
                ref_u += xv * bf16ToF32(wu_u16[n * K + k]);
            }
            const ref_gu = silu(ref_g) * ref_u;
            const idx = r * N + n;
            try std.testing.expect(@abs(got_f32[idx] - ref_g) < 0.05);
            try std.testing.expect(@abs(bf16ToF32(got_bf16[idx]) - ref_g) < 0.08);
            try std.testing.expect(@abs(bf16ToF32(got_gu[idx]) - ref_gu) < 0.08);
            try std.testing.expect(@abs(got_q4[idx] - ref_g) < 0.35);
        }
    }
}
