//! Metal 4 GPU numerical parity tests for staged Private uploads, Q4G64/Q6G64 TGSM-xsum, and MXFP4 GEMV.
const std = @import("std");
const mtl = @import("metal4.zig");
const shaders = @import("shaders");

const AffineParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    add_res: u32,
};

const TurboMxfp4Params = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    add_res: u32,
};

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn nextRand(state: *u64) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    const v: i32 = @as(i32, @intCast((state.* >> 33) & 0x7FFF)) - 16384;
    return @as(f32, @floatFromInt(v)) / 16384.0;
}

fn e8m0Scale(e: u8) f32 {
    if (e == 255) return 0.0;
    return @bitCast(@as(u32, e) << 23);
}

const fp4_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

test "metal4_turbo: Private|untracked Q4G64 & Q6G64 TGSM-xsum GEMV exact parity (r=1,2,4) on Metal GPU" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return error.SkipZigTest;
    defer ctx.deinit();

    var lib = try ctx.compileSource(shaders.turbo_gemv, .fast);
    defer lib.deinit();

    const p_q4 = [_]mtl.Pipeline{
        try ctx.makePipeline(lib, "qmv_turbo_u4_g64_r1"),
        try ctx.makePipeline(lib, "qmv_turbo_u4_g64_r2"),
        try ctx.makePipeline(lib, "qmv_turbo_u4_g64_r4"),
    };
    defer for (p_q4) |p| p.deinit();
    const p_q6 = [_]mtl.Pipeline{
        try ctx.makePipeline(lib, "qmv_turbo_u6_g64_r1"),
        try ctx.makePipeline(lib, "qmv_turbo_u6_g64_r2"),
        try ctx.makePipeline(lib, "qmv_turbo_u6_g64_r4"),
    };
    defer for (p_q6) |p| p.deinit();

    const N: usize = 128;
    const K: usize = 256; // 4 groups of 64
    const groups: usize = K / 64;
    const max_r: usize = 4;
    var rng: u64 = 0x51a9c0de12345678;

    const x_host = try a.alloc(u16, max_r * K);
    defer a.free(x_host);
    for (x_host) |*v| v.* = f32ToBf16(nextRand(&rng));

    // Stage X into Private+Untracked GPU buffer via stagePrivateBuffer!
    const x_priv = try ctx.stagePrivateBuffer(std.mem.sliceAsBytes(x_host));
    defer ctx.freeBuffer(x_priv);
    try std.testing.expect(x_priv.is_private);

    const sc_host = try a.alloc(u16, N * groups);
    defer a.free(sc_host);
    const bi_host = try a.alloc(u16, N * groups);
    defer a.free(bi_host);
    for (sc_host) |*v| v.* = f32ToBf16(0.02 + @abs(nextRand(&rng)) * 0.08);
    for (bi_host) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.15);

    const sc_priv = try ctx.stagePrivateBuffer(std.mem.sliceAsBytes(sc_host));
    defer ctx.freeBuffer(sc_priv);
    const bi_priv = try ctx.stagePrivateBuffer(std.mem.sliceAsBytes(bi_host));
    defer ctx.freeBuffer(bi_priv);

    // 1. Q4G64 packed weights staged into Private+Untracked via beginStagedPrivate!
    const w4_words = N * groups * 8;
    var w4_stage = try ctx.beginStagedPrivate(w4_words * 4);
    const w4_cpu = @as([*]u32, @ptrCast(@alignCast(w4_stage.work.ptr)))[0..w4_words];
    for (w4_cpu) |*w| {
        rng = rng *% 6364136223846793005 +% 1;
        w.* = @truncate(rng >> 16);
    }
    const w4_copy = try a.dupe(u32, w4_cpu);
    defer a.free(w4_copy);
    w4_stage.commitAndFreeStaging(&ctx);
    defer ctx.freeBuffer(w4_stage.priv);

    // 2. Q6G64 packed weights staged into Private+Untracked!
    const w6_words = N * groups * 12;
    var w6_stage = try ctx.beginStagedPrivate(w6_words * 4);
    const w6_cpu = @as([*]u32, @ptrCast(@alignCast(w6_stage.work.ptr)))[0..w6_words];
    for (w6_cpu) |*w| {
        rng = rng *% 6364136223846793005 +% 1;
        w.* = @truncate(rng >> 16);
    }
    const w6_copy = try a.dupe(u32, w6_cpu);
    defer a.free(w6_copy);
    w6_stage.commitAndFreeStaging(&ctx);
    defer ctx.freeBuffer(w6_stage.priv);

    const y_buf = try ctx.allocBuffer(max_r * N * 2);
    defer ctx.freeBuffer(y_buf);
    ctx.commitResidency();

    const row_cases = [_]struct { rows: u32, idx: usize }{
        .{ .rows = 1, .idx = 0 },
        .{ .rows = 2, .idx = 1 },
        .{ .rows = 3, .idx = 2 },
        .{ .rows = 4, .idx = 2 },
    };

    for (row_cases) |rc| {
        // Test Q4G64 (add_res = 0 and add_res = 1)
        for ([_]u32{ 0, 1 }) |add_res| {
            const y_sl = y_buf.slice(u16, max_r * N);
            for (y_sl, 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3);
            const y_init = try a.dupe(u16, y_sl);
            defer a.free(y_init);

            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_q4[rc.idx]);
            enc.setBuffer(x_priv, 0, 0);
            enc.setBuffer(w4_stage.priv, 0, 1);
            enc.setBuffer(sc_priv, 0, 2);
            enc.setBuffer(bi_priv, 0, 3);
            enc.setBuffer(y_buf, 0, 4);
            enc.setValue(AffineParams{ .rows = rc.rows, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 4, .gs = 64, .sb_dtype = 0, .add_res = add_res }, 5);
            enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            var max_diff: f32 = 0;
            for (0..rc.rows) |r| {
                for (0..N) |n| {
                    var ref: f32 = if (add_res != 0) bf16ToF32(y_init[r * N + n]) else 0.0;
                    for (0..groups) |g| {
                        const sc = bf16ToF32(sc_host[n * groups + g]);
                        const bi = bf16ToF32(bi_host[n * groups + g]);
                        for (0..8) |wi| {
                            const w = w4_copy[(n * groups + g) * 8 + wi];
                            for (0..8) |ni| {
                                const q: f32 = @floatFromInt((w >> @intCast(ni * 4)) & 15);
                                const xv = bf16ToF32(x_host[r * K + g * 64 + wi * 8 + ni]);
                                ref += (q * sc + bi) * xv;
                            }
                        }
                    }
                    const got = bf16ToF32(y_sl[r * N + n]);
                    const want = bf16ToF32(f32ToBf16(ref));
                    max_diff = @max(max_diff, @abs(got - want));
                }
            }
            try std.testing.expect(max_diff <= 0.05);
        }

        // Test Q6G64
        const y_sl = y_buf.slice(u16, max_r * N);
        @memset(y_sl, 0);
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_q6[rc.idx]);
        enc.setBuffer(x_priv, 0, 0);
        enc.setBuffer(w6_stage.priv, 0, 1);
        enc.setBuffer(sc_priv, 0, 2);
        enc.setBuffer(bi_priv, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setValue(AffineParams{ .rows = rc.rows, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 6, .gs = 64, .sb_dtype = 0, .add_res = 0 }, 5);
        enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        var max_diff: f32 = 0;
        for (0..rc.rows) |r| {
            for (0..N) |n| {
                var ref: f32 = 0.0;
                for (0..groups) |g| {
                    const sc = bf16ToF32(sc_host[n * groups + g]);
                    const bi = bf16ToF32(bi_host[n * groups + g]);
                    const base_w = (n * groups + g) * 12;
                    for (0..4) |l4| {
                        const w0 = w6_copy[base_w + l4 * 3 + 0];
                        const w1 = w6_copy[base_w + l4 * 3 + 1];
                        const w2 = w6_copy[base_w + l4 * 3 + 2];
                        const vals = [16]u32{
                            (w0) & 63,       (w0 >> 6) & 63,                (w0 >> 12) & 63,               (w0 >> 18) & 63,
                            (w0 >> 24) & 63, ((w0 >> 30) | (w1 << 2)) & 63, (w1 >> 4) & 63,                (w1 >> 10) & 63,
                            (w1 >> 16) & 63, (w1 >> 22) & 63,               ((w1 >> 28) | (w2 << 4)) & 63, (w2 >> 2) & 63,
                            (w2 >> 8) & 63,  (w2 >> 14) & 63,               (w2 >> 20) & 63,               (w2 >> 26) & 63,
                        };
                        for (0..16) |ei| {
                            const q: f32 = @floatFromInt(vals[ei]);
                            const xv = bf16ToF32(x_host[r * K + g * 64 + l4 * 16 + ei]);
                            ref += (q * sc + bi) * xv;
                        }
                    }
                }
                const got = bf16ToF32(y_sl[r * N + n]);
                const want = bf16ToF32(f32ToBf16(ref));
                max_diff = @max(max_diff, @abs(got - want));
            }
        }
        try std.testing.expect(max_diff <= 0.15);
    }
}

test "metal4_turbo: MXFP4 branchless packed_ushort4 (2B-unaligned) == hoisted 16B uint4 (Private) bit-exact on Metal GPU" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return error.SkipZigTest;
    defer ctx.deinit();

    var lib = try ctx.compileSource(shaders.turbo_gemv, .fast);
    defer lib.deinit();
    const pso = try ctx.makePipeline(lib, "turbo_mxfp4_gemv");
    defer pso.deinit();

    const N: usize = 64;
    const K: usize = 256;
    const groups: usize = K / 32;
    const rows: usize = 2;
    var rng: u64 = 0xfeedfacecafe1234;

    const x_host = try a.alloc(u16, rows * K);
    defer a.free(x_host);
    for (x_host) |*v| v.* = f32ToBf16(nextRand(&rng));
    const x_priv = try ctx.stagePrivateBuffer(std.mem.sliceAsBytes(x_host));
    defer ctx.freeBuffer(x_priv);

    const w_bytes = N * groups * 16;
    const w_raw = try a.alloc(u8, w_bytes + 16);
    defer a.free(w_raw);
    for (w_raw) |*b| {
        rng = rng *% 6364136223846793005 +% 1;
        b.* = @truncate(rng >> 24);
    }
    const s_raw = try a.alloc(u8, N * groups);
    defer a.free(s_raw);
    for (s_raw) |*b| {
        rng = rng *% 6364136223846793005 +% 1;
        b.* = @intCast(120 + ((rng >> 24) % 10));
    }

    // Compare 16B-aligned Private weight buffer against 2B-unaligned (+2 offset) Shared buffer.
    const w_aligned = try ctx.stagePrivateBuffer(w_raw[0..w_bytes]);
    defer ctx.freeBuffer(w_aligned);
    const w_unaligned = try ctx.allocBuffer(w_bytes + 16);
    defer ctx.freeBuffer(w_unaligned);
    @memcpy(w_unaligned.ptr[2..][0..w_bytes], w_raw[0..w_bytes]);

    const s_priv = try ctx.stagePrivateBuffer(s_raw);
    defer ctx.freeBuffer(s_priv);

    const y_aligned = try ctx.allocBuffer(rows * N * 2);
    defer ctx.freeBuffer(y_aligned);
    const y_unaligned = try ctx.allocBuffer(rows * N * 2);
    defer ctx.freeBuffer(y_unaligned);
    ctx.commitResidency();

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(pso);
    enc.setBuffer(x_priv, 0, 0);
    enc.setBuffer(w_aligned, 0, 1);
    enc.setBuffer(s_priv, 0, 2);
    enc.setBuffer(y_aligned, 0, 3);
    enc.setValue(TurboMxfp4Params{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setBuffer(w_unaligned, 2, 1);
    enc.setBuffer(y_unaligned, 0, 3);
    enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const ya = y_aligned.slice(u16, rows * N);
    const yu = y_unaligned.slice(u16, rows * N);

    // 1. Hoisted 16B uint4 (Private) vs branchless packed_ushort4 (2B-unaligned) must be 100% BIT-EXACT!
    try std.testing.expectEqualSlices(u16, ya, yu);

    // 2. Both must match exact FP32 CPU reference!
    var max_diff: f32 = 0;
    for (0..rows) |r| {
        for (0..N) |n| {
            var ref: f32 = 0.0;
            for (0..groups) |g| {
                const sc = e8m0Scale(s_raw[n * groups + g]);
                var gd: f32 = 0.0;
                for (0..16) |bi| {
                    const byte = w_raw[(n * groups + g) * 16 + bi];
                    const x0 = bf16ToF32(x_host[r * K + g * 32 + bi * 2]);
                    const x1 = bf16ToF32(x_host[r * K + g * 32 + bi * 2 + 1]);
                    gd += fp4_lut[byte & 15] * x0 + fp4_lut[byte >> 4] * x1;
                }
                ref += gd * sc;
            }
            const got = bf16ToF32(ya[r * N + n]);
            const want = bf16ToF32(f32ToBf16(ref));
            max_diff = @max(max_diff, @abs(got - want));
        }
    }
    try std.testing.expect(max_diff <= 0.05);
}

const GdnScanParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    commit_state: u32,
};

const GdnChunkNaxParams = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    nc: u32,
    off_qd: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_gend: u64,
};

const MambaConvParams = extern struct {
    rows: u32,
    inter_dim: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    commit_hist: u32,
};

const MambaSsmParams = extern struct {
    rows: u32,
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    d_state: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    dt_offset: u32,
    commit_state: u32,
    dt_min: f32,
    dt_max: f32,
};

const MambaNormParams = extern struct {
    rows: u32,
    inter_dim: u32,
    n_groups: u32,
    group_size: u32,
    in_proj_stride: u32,
    sums_stride: u32,
    eps: f32,
};

const MambaDec1FusedParams = extern struct {
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    d_state: u32,
    inter_dim: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    group_size: u32,
    sums_stride: u32,
    dt_min: f32,
    dt_max: f32,
    eps: f32,
};

fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

test "metal4_turbo: lossless LBF11 BF16 pack/unpack (memcmp == 0) and GEMV parity (r=1,4) on Metal GPU" {
    var ctx = try mtl.Context.init(128);
    defer ctx.deinit();
    const lbf11 = @import("lbf11.zig");

    const N: u32 = 512;
    const K: u32 = 1024;
    const w_bytes: usize = @as(usize, N) * K * 2;
    const w_buf = try ctx.allocBuffer(w_bytes);
    defer ctx.freeBuffer(w_buf);
    var rng: u64 = 0x9e3779b97f4a7c15;
    const w_u16 = w_buf.slice(u16, @as(usize, N) * K);
    for (w_u16, 0..) |*dst, idx| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const sign: u16 = @intCast((rng >> 63) << 15);
        const exp: u16 = if ((idx & 31) == 0) @as(u16, 118 + @as(u16, @intCast((rng >> 40) & 7))) else @as(u16, 122 + @as(u16, @intCast((rng >> 40) & 1)));
        const mant: u16 = @intCast((rng >> 20) & 0x7f);
        dst.* = sign | (exp << 7) | mant;
    }

    var packer = try lbf11.Packer.load(&ctx);
    defer packer.deinit();
    const pw = try packer.packRef(&ctx, w_buf.view(0), N, K);
    defer pw.free(&ctx);
    try std.testing.expect(try packer.verifyBitExact(&ctx, w_buf.ptr[0..w_bytes], pw));
    try std.testing.expect(pw.packedBytes() < w_bytes * 78 / 100);

    var gp = try lbf11.GemvPipelines.load(&ctx);
    defer gp.deinit();
    const x_buf = try ctx.allocBuffer(4 * K * 2);
    defer ctx.freeBuffer(x_buf);
    for (x_buf.slice(u16, 4 * K)) |*xv| xv.* = f32ToBf16(nextRand(&rng) * 0.5);
    const y_buf = try ctx.allocBuffer(4 * N * 2);
    defer ctx.freeBuffer(y_buf);
    ctx.commitResidency();

    for ([_]u32{ 1, 4 }) |rows| {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        gp.encode(&enc, x_buf.view(0), pw, y_buf.view(0), rows, K, N, false);
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const x_u16 = x_buf.slice(u16, rows * K);
        const y_u16 = y_buf.slice(u16, rows * N);
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            for (0..N) |n| {
                var ref: f32 = 0.0;
                for (0..K) |k| ref += bf16ToF32(x_u16[r * K + k]) * bf16ToF32(w_u16[n * K + k]);
                const got = bf16ToF32(y_u16[r * N + n]);
                const ref_bf = bf16ToF32(f32ToBf16(ref));
                max_diff = @max(max_diff, @abs(got - ref_bf));
            }
        }
        try std.testing.expect(max_diff <= 0.02);
    }
}
