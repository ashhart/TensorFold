//! Live Metal NAX + SIMD 0-ULP parity tests for fused Muse Glimmer SiOQ v0.9.8 kernels.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const mg_lib = @import("muse_glimmer_metallib");
const f32ToBf16 = mg.exl3_weights.f32ToBf16;

const TestSioqBufs = struct {
    codes: mtl.Buffer,
    scales: mtl.Buffer,
    rot: ?mtl.Buffer,
    mat: mg.sioq_weights.SioqMat,

    fn deinit(self: *TestSioqBufs) void {
        self.codes.deinit();
        self.scales.deinit();
        if (self.rot) |r| r.deinit();
    }
};

fn makeRandHi6(dev: mtl.Device, rng: std.Random, n: u32, k: u32, seed: u64) !TestSioqBufs {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const nb: usize = k >> 7;
    const row_bytes: usize = (k >> 1) + (k >> 2);
    const codes = try dev.buffer(@as(usize, n) * row_bytes, opts);
    errdefer codes.deinit();
    rng.bytes(codes.contents()[0 .. @as(usize, n) * row_bytes]);
    const scales = try dev.buffer(64 + @as(usize, n) * nb * 2, opts);
    errdefer scales.deinit();
    for (scales.contents()[0..64], 0..) |*b, idx| {
        const v: i8 = @intCast(@as(i32, @intCast(idx)) * 3 - 96); // in [-96, 93], never -128
        b.* = @bitCast(v);
    }
    const f16_p = @as([*]u16, @ptrCast(@alignCast(scales.contents() + 64)));
    for (0..@as(usize, n) * nb) |i| {
        f16_p[i] = @bitCast(@as(f16, @floatCast((rng.float(f32) * 0.04) + 0.002)));
    }
    var rot_buf: ?mtl.Buffer = null;
    var rot_ref: ?mg.store.Ref = null;
    if (seed != 0) {
        const rb = try dev.buffer(@as(usize, k) * 4, opts);
        errdefer rb.deinit();
        mg.sioq_weights.genRotSigns(seed, rb.slice(f32, k));
        rot_buf = rb;
        rot_ref = .{ .buf = rb, .off = 0 };
    }
    return .{
        .codes = codes,
        .scales = scales,
        .rot = rot_buf,
        .mat = .{
            .kind = .hi6_lut64,
            .blk128 = true,
            .use_rot = (seed != 0),
            .rot_seed_right = seed,
            .n = n,
            .k = k,
            .codes = .{ .buf = codes, .off = 0 },
            .scales = .{ .buf = scales, .off = 0 },
            .rot_signs = rot_ref,
        },
    };
}

fn makeRandHsq4(dev: mtl.Device, rng: std.Random, n: u32, k: u32, blk128: bool, seed: u64) !TestSioqBufs {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const codes_bytes: usize = @as(usize, n) * (k >> 1);
    const super_bytes: usize = @as(usize, n) * 2;
    const sub_bytes: usize = @as(usize, n) * (k >> 5);
    const codes = try dev.buffer(codes_bytes, opts);
    errdefer codes.deinit();
    rng.bytes(codes.contents()[0..codes_bytes]);
    const scales = try dev.buffer(super_bytes + sub_bytes, opts);
    errdefer scales.deinit();
    const f16_p = @as([*]u16, @ptrCast(@alignCast(scales.contents())));
    for (0..n) |i| {
        f16_p[i] = @bitCast(@as(f16, @floatCast((rng.float(f32) * 0.03) + 0.002)));
    }
    rng.bytes(scales.contents()[super_bytes .. super_bytes + sub_bytes]);
    var rot_buf: ?mtl.Buffer = null;
    var rot_ref: ?mg.store.Ref = null;
    if (seed != 0) {
        const rb = try dev.buffer(@as(usize, k) * 4, opts);
        errdefer rb.deinit();
        mg.sioq_weights.genRotSigns(seed, rb.slice(f32, k));
        rot_buf = rb;
        rot_ref = .{ .buf = rb, .off = 0 };
    }
    return .{
        .codes = codes,
        .scales = scales,
        .rot = rot_buf,
        .mat = .{
            .kind = .hsq4_gauss_g16,
            .blk128 = blk128,
            .use_rot = (seed != 0),
            .rot_seed_right = seed,
            .n = n,
            .k = k,
            .codes = .{ .buf = codes, .off = 0 },
            .scales = .{ .buf = scales, .off = 0 },
            .rot_signs = rot_ref,
        },
    };
}

test "Muse Glimmer Metal SiOQ fused QKVG + gate_up SwiGLU 0-ULP parity (NAX and SIMD)" {
    if (mg_lib.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, mg_lib.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const K: u32 = 512;
    const QN: u32 = 136; // odd-tile non-multiple of 64
    const KVN: u32 = 72; // non-multiple of 64
    const IN: u32 = 200; // non-multiple of 64
    const max_r: u32 = 65;

    var sq = try mg.sioq.Gpu.init(dev, lib, max_r, K, IN, 1, 64);
    defer sq.deinit();

    var prng = std.Random.DefaultPrng.init(0x5100_F05E_2026);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const x_buf = try dev.buffer(@as(usize, max_r) * K * 2, opts);
    defer x_buf.deinit();
    for (x_buf.slice(u16, @as(usize, max_r) * K)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);

    var mq_norot = try makeRandHi6(dev, rng, QN, K, 0);
    defer mq_norot.deinit();
    var mq_rot = try makeRandHi6(dev, rng, QN, K, 0x1111_2222_3333_4444);
    defer mq_rot.deinit();
    var mk = try makeRandHsq4(dev, rng, KVN, K, false, 0xAAAA_BBBB_CCCC_0001);
    defer mk.deinit();
    var mv = try makeRandHsq4(dev, rng, KVN, K, false, 0xAAAA_BBBB_CCCC_0002);
    defer mv.deinit();
    var mg_a = try makeRandHsq4(dev, rng, QN, K, false, 0xAAAA_BBBB_CCCC_0003);
    defer mg_a.deinit();
    var mlp_g = try makeRandHsq4(dev, rng, IN, K, false, 0xDDDD_EEEE_0000_0001);
    defer mlp_g.deinit();
    var mlp_u = try makeRandHsq4(dev, rng, IN, K, false, 0xDDDD_EEEE_0000_0002);
    defer mlp_u.deinit();
    var mlp_g_b = try makeRandHsq4(dev, rng, IN, K, true, 0xDDDD_EEEE_0000_0011);
    defer mlp_g_b.deinit();
    var mlp_u_b = try makeRandHsq4(dev, rng, IN, K, true, 0xDDDD_EEEE_0000_0012);
    defer mlp_u_b.deinit();

    const q_ref = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer q_ref.deinit();
    const k_ref = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer k_ref.deinit();
    const v_ref = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer v_ref.deinit();
    const g_ref = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer g_ref.deinit();
    const q_got = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer q_got.deinit();
    const k_got = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer k_got.deinit();
    const v_got = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer v_got.deinit();
    const g_got = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer g_got.deinit();

    const mg_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer mg_ref.deinit();
    const mu_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer mu_ref.deinit();
    const act_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer act_ref.deinit();
    const act_got = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer act_got.deinit();

    const test_rows = [_]u32{ 1, 4, 8, 9, 32, 65 };
    for (test_rows) |rows| {
        // Check QKVG with both ROT_NONE and ROT_H128 on Q
        for ([_]mg.sioq_weights.SioqMat{ mq_norot.mat, mq_rot.mat }) |qmat| {
            const cmd = q.commandBuffer();
            const enc = cmd.compute(.concurrent);
            sq.encodeSioq(enc, qmat, .{ .buf = x_buf }, .{ .buf = q_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
            enc.barrier();
            sq.encodeSioq(enc, mk.mat, .{ .buf = x_buf }, .{ .buf = k_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
            enc.barrier();
            sq.encodeSioq(enc, mv.mat, .{ .buf = x_buf }, .{ .buf = v_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
            enc.barrier();
            sq.encodeSioq(enc, mg_a.mat, .{ .buf = x_buf }, .{ .buf = g_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
            enc.barrier();
            sq.encodeQkvg(enc, qmat, mk.mat, mv.mat, mg_a.mat, .{ .buf = x_buf }, .{ .buf = q_got }, .{ .buf = k_got }, .{ .buf = v_got }, .{ .buf = g_got }, rows, K, K, QN, KVN, KVN, QN);
            enc.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);

            try std.testing.expectEqualSlices(u16, q_ref.slice(u16, @as(usize, rows) * QN), q_got.slice(u16, @as(usize, rows) * QN));
            try std.testing.expectEqualSlices(u16, k_ref.slice(u16, @as(usize, rows) * KVN), k_got.slice(u16, @as(usize, rows) * KVN));
            try std.testing.expectEqualSlices(u16, v_ref.slice(u16, @as(usize, rows) * KVN), v_got.slice(u16, @as(usize, rows) * KVN));
            try std.testing.expectEqualSlices(u16, g_ref.slice(u16, @as(usize, rows) * QN), g_got.slice(u16, @as(usize, rows) * QN));
        }

        // Check gate_up_swiglu for I8_ROT (distinct & shared seed) and I8_BLK128
        const gu_cases = [_]struct { g: mg.sioq_weights.SioqMat, u: mg.sioq_weights.SioqMat }{
            .{ .g = mlp_g.mat, .u = mlp_u.mat },
            .{ .g = mlp_g.mat, .u = mlp_g.mat }, // shared seed skip path
            .{ .g = mlp_g_b.mat, .u = mlp_u_b.mat },
        };
        for (gu_cases) |tc| {
            const cmd = q.commandBuffer();
            const enc = cmd.compute(.concurrent);
            sq.encodeSioq(enc, tc.g, .{ .buf = x_buf }, .{ .buf = mg_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
            enc.barrier();
            sq.encodeSioq(enc, tc.u, .{ .buf = x_buf }, .{ .buf = mu_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
            enc.barrier();
            k.swiglu(enc, .{ .buf = mg_ref }, .{ .buf = mu_ref }, .{ .buf = act_ref }, rows * IN);
            enc.barrier();
            sq.encodeGateUpSwiglu(enc, tc.g, tc.u, .{ .buf = x_buf }, .{ .buf = act_got }, rows, K, IN, K, IN);
            enc.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);

            try std.testing.expectEqualSlices(u16, act_ref.slice(u16, @as(usize, rows) * IN), act_got.slice(u16, @as(usize, rows) * IN));
        }
    }

    // Explicitly exercise Metal 3.2 SIMD prefill fused paths too (rows = 35) even on M5 NAX.
    {
        const rows: u32 = 35;
        var sq_simd = sq;
        sq_simd.pipes.hi6_prefill = null;
        sq_simd.pipes.hsq4_prefill_rot = null;
        sq_simd.pipes.hsq4_prefill_blk128 = null;
        sq_simd.pipes.hi6_prefill_bf16 = null;
        sq_simd.pipes.kvg_prefill_rot_nax = null;
        sq_simd.pipes.kvg_prefill_blk128_nax = null;
        sq_simd.pipes.gu_swiglu_prefill_rot_nax = null;
        sq_simd.pipes.gu_swiglu_prefill_blk128_nax = null;

        const cmd = q.commandBuffer();
        const enc = cmd.compute(.concurrent);
        sq_simd.encodeSioq(enc, mq_rot.mat, .{ .buf = x_buf }, .{ .buf = q_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mk.mat, .{ .buf = x_buf }, .{ .buf = k_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mv.mat, .{ .buf = x_buf }, .{ .buf = v_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mg_a.mat, .{ .buf = x_buf }, .{ .buf = g_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
        enc.barrier();
        sq_simd.encodeQkvg(enc, mq_rot.mat, mk.mat, mv.mat, mg_a.mat, .{ .buf = x_buf }, .{ .buf = q_got }, .{ .buf = k_got }, .{ .buf = v_got }, .{ .buf = g_got }, rows, K, K, QN, KVN, KVN, QN);
        enc.barrier();
        sq_simd.encodeSioq(enc, mlp_g.mat, .{ .buf = x_buf }, .{ .buf = mg_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mlp_u.mat, .{ .buf = x_buf }, .{ .buf = mu_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
        enc.barrier();
        k.swiglu(enc, .{ .buf = mg_ref }, .{ .buf = mu_ref }, .{ .buf = act_ref }, rows * IN);
        enc.barrier();
        sq_simd.encodeGateUpSwiglu(enc, mlp_g.mat, mlp_u.mat, .{ .buf = x_buf }, .{ .buf = act_got }, rows, K, IN, K, IN);
        enc.end();
        cmd.commit();
        cmd.wait();
        try std.testing.expect(cmd.failure() == null);

        try std.testing.expectEqualSlices(u16, q_ref.slice(u16, @as(usize, rows) * QN), q_got.slice(u16, @as(usize, rows) * QN));
        try std.testing.expectEqualSlices(u16, k_ref.slice(u16, @as(usize, rows) * KVN), k_got.slice(u16, @as(usize, rows) * KVN));
        try std.testing.expectEqualSlices(u16, v_ref.slice(u16, @as(usize, rows) * KVN), v_got.slice(u16, @as(usize, rows) * KVN));
        try std.testing.expectEqualSlices(u16, g_ref.slice(u16, @as(usize, rows) * QN), g_got.slice(u16, @as(usize, rows) * QN));
        try std.testing.expectEqualSlices(u16, act_ref.slice(u16, @as(usize, rows) * IN), act_got.slice(u16, @as(usize, rows) * IN));
    }
}
