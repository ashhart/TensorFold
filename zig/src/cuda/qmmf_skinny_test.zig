//! Host unit tests for qmmf_skinny: Split-K sizing, eligibility, launch mocking, and SwiGLU reference math.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const stream_ = @import("stream.zig");
const qmmf = @import("qmmf.zig");
const skinny = @import("qmmf_skinny.zig");

const Driver = driver.Driver;
const Function = module.Function;
const Stream = stream_.Stream;

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const rounding_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding_bias) >> 16);
}

fn rbf(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn hostSilu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

test "qmmf skinny: Split-K grid saturates 170 SMs across decode shapes" {
    const Case = struct { n: usize, k: usize, clusters: bool, has_part: bool, want_sk: u32 };
    const cases = [_]Case{
        .{ .n = 512, .k = 2048, .clusters = true, .has_part = false, .want_sk = 4 }, // 64 * 4 = 256 CTAs >= 170
        .{ .n = 640, .k = 2560, .clusters = true, .has_part = false, .want_sk = 4 }, // 80 * 4 = 320 CTAs >= 170
        .{ .n = 256, .k = 2048, .clusters = true, .has_part = false, .want_sk = 8 }, // 32 * 8 = 256 CTAs >= 170
        .{ .n = 320, .k = 2048, .clusters = true, .has_part = false, .want_sk = 8 }, // 40 * 8 = 320 CTAs >= 170
        .{ .n = 1024, .k = 2048, .clusters = true, .has_part = false, .want_sk = 2 }, // 128 * 2 = 256 CTAs >= 170
        .{ .n = 128, .k = 2048, .clusters = true, .has_part = false, .want_sk = 8 }, // capped at cluster max 8
        .{ .n = 512, .k = 2048, .clusters = false, .has_part = false, .want_sk = 1 }, // no cluster, no part => SK=1
        .{ .n = 512, .k = 2048, .clusters = false, .has_part = true, .want_sk = 4 }, // part reduce => SK=4
        .{ .n = 512, .k = 128, .clusters = true, .has_part = false, .want_sk = 1 }, // kg=2 < 4 => SK=1
        .{ .n = 512, .k = 256, .clusters = true, .has_part = false, .want_sk = 2 }, // kg=4 => SK=2
    };
    for (cases) |c| {
        const sk = skinny.chooseSplitK(c.n, c.k, 170, c.clusters, c.has_part);
        try std.testing.expectEqual(c.want_sk, sk);
        if (c.n >= 192 and c.k >= 2048 and (c.clusters or c.has_part)) {
            const ctas = ((c.n + skinny.tile_n - 1) / skinny.tile_n) * sk;
            try std.testing.expect(ctas >= 170);
        }
    }
}

test "qmmf skinny: eligibility bounds and bucket selection" {
    try std.testing.expectEqual(@as(usize, 0), skinny.bucketIndex(1));
    for (2..5) |m| try std.testing.expectEqual(@as(usize, 1), skinny.bucketIndex(m));
    for (5..9) |m| try std.testing.expectEqual(@as(usize, 2), skinny.bucketIndex(m));
    for (9..17) |m| try std.testing.expectEqual(@as(usize, 3), skinny.bucketIndex(m));

    const w: qmmf.Weight = .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 512, .k = 2048, .npad = 512 };
    try std.testing.expect(skinny.eligible(1, w, 2048));
    try std.testing.expect(skinny.eligible(1, w, 123)); // m==1 uses w.k
    try std.testing.expect(skinny.eligible(16, w, 2048));
    try std.testing.expect(!skinny.eligible(0, w, 2048));
    try std.testing.expect(!skinny.eligible(17, w, 2048));
    try std.testing.expect(!skinny.eligible(4, w, 2049)); // unaligned ldx for m > 1
    try std.testing.expect(!skinny.eligible(4, w, 2040)); // ldx < k

    var bad = w;
    bad.n = 1025;
    try std.testing.expect(!skinny.eligible(1, bad, 2048));
    bad = w;
    bad.n = 0;
    try std.testing.expect(!skinny.eligible(1, bad, 2048));
    bad = w;
    bad.mode = .fp4;
    try std.testing.expect(!skinny.eligible(1, bad, 2048));
    bad = w;
    bad.k = 2000;
    try std.testing.expect(!skinny.eligible(1, bad, 2000));
    bad = w;
    bad.npad = 448;
    try std.testing.expect(!skinny.eligible(1, bad, 2048));

    var up = w;
    try std.testing.expect(skinny.sharedSwigluEligible(4, w, up, 2048));
    // Explicitly pinned weights (w.sk != 0) must keep the baseline qmmf slice order.
    var pinned = w;
    pinned.sk = 2;
    try std.testing.expect(!skinny.eligible(1, pinned, 2048));
    try std.testing.expect(!skinny.sharedSwigluEligible(4, pinned, up, 2048));
    try std.testing.expect(!skinny.sharedSwigluEligible(4, w, pinned, 2048));
    up.n = 640;
    up.npad = 640;
    try std.testing.expect(!skinny.sharedSwigluEligible(4, w, up, 2048));
}

test "qmmf skinny: mocked matmul and sharedSwiGLU dispatch cluster vs reduce paths" {
    const Trace = struct {
        const Call = struct { fn_id: usize, gx: u32, gz: u32, bx: u32, smem: u32, has_cluster: bool, pdl: bool };
        var calls: [4]Call = undefined;
        var count: usize = 0;
        fn launchEx(cfg: ?*const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const c = cfg.?;
            var has_cl = false;
            var pdl = false;
            if (c.attrs) |attrs| {
                for (attrs[0..c.num_attrs]) |attr| {
                    if (attr.id == .cluster_dimension) has_cl = true;
                    if (attr.id == .programmatic_stream_serialization) pdl = attr.value.int != 0;
                }
            }
            calls[count] = .{ .fn_id = @intFromPtr(f.?), .gx = c.grid_x, .gz = c.grid_z, .bx = c.block_x, .smem = c.shared_bytes, .has_cluster = has_cl, .pdl = pdl };
            count += 1;
            return abi.success;
        }
        fn launchPlain(f: abi.Function, gx: c_uint, _: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls[count] = .{ .fn_id = @intFromPtr(f.?), .gx = gx, .gz = gz, .bx = bx, .smem = sm, .has_cluster = false, .pdl = false };
            count += 1;
            return abi.success;
        }
    };
    var d: Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Trace.launchPlain;
    d.api.cuLaunchKernelEx = Trace.launchEx;
    const s: Stream = .{ .d = &d, .handle = null };

    var set: skinny.Set = .{
        .mod = undefined,
        .gemv_bf16 = undefined,
        .gemv_f32 = undefined,
        .reduce_bf16 = .{ .d = &d, .handle = @ptrFromInt(900) },
        .reduce_f32 = .{ .d = &d, .handle = @ptrFromInt(901) },
        .shared_swiglu = undefined,
        .shared_reduce = .{ .d = &d, .handle = @ptrFromInt(902) },
        .sm_count = 170,
        .clusters = true,
        .pdl = true,
    };
    for (0..4) |bi| for (0..2) |ci| {
        set.gemv_bf16[bi][ci] = .{ .d = &d, .handle = @ptrFromInt(100 + bi * 10 + ci) };
        set.gemv_f32[bi][ci] = .{ .d = &d, .handle = @ptrFromInt(200 + bi * 10 + ci) };
        set.shared_swiglu[bi][ci] = .{ .d = &d, .handle = @ptrFromInt(300 + bi * 10 + ci) };
    };

    const gate: qmmf.Weight = .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 512, .k = 2048, .npad = 512 };
    const up: qmmf.Weight = .{ .mode = .bf16, .codes = 0x2000, .scales = 0, .n = 512, .k = 2048, .npad = 512 };

    // 1. Cluster mode (SM120): single launch, cluster.z=4, gx=64, 128 threads, 0 dynamic smem, PDL on.
    Trace.count = 0;
    try set.sharedSwiGLU(s, 0x4000, 2048, 3, gate, up, 0x8000, 0);
    try std.testing.expectEqual(@as(usize, 1), Trace.count);
    try std.testing.expectEqual(@as(usize, 311), Trace.calls[0].fn_id); // bucketIndex(3)=1, cluster=1
    try std.testing.expectEqual(@as(u32, 64), Trace.calls[0].gx);
    try std.testing.expectEqual(@as(u32, 4), Trace.calls[0].gz);
    try std.testing.expectEqual(@as(u32, 128), Trace.calls[0].bx);
    try std.testing.expectEqual(@as(u32, 0), Trace.calls[0].smem);
    try std.testing.expect(Trace.calls[0].has_cluster);
    try std.testing.expect(Trace.calls[0].pdl);

    // 2. Non-cluster with part != 0: 2 launches (SwiGLU + reduce).
    set.clusters = false;
    Trace.count = 0;
    try set.sharedSwiGLU(s, 0x4000, 2048, 1, gate, up, 0x8000, 0xA000);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 300), Trace.calls[0].fn_id);
    try std.testing.expectEqual(@as(u32, 4), Trace.calls[0].gz);
    try std.testing.expectEqual(@as(usize, 902), Trace.calls[1].fn_id);
    try std.testing.expectEqual(@as(u32, 2), Trace.calls[1].gx); // (512 + 255) / 256

    // 3. Single-launch BF16 GEMV (clusters=true, M=12 => bucket 3).
    set.clusters = true;
    Trace.count = 0;
    try set.matmul(s, 0x4000, 2048, 12, gate, 0x8000, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 1), Trace.count);
    try std.testing.expectEqual(@as(usize, 131), Trace.calls[0].fn_id);
    try std.testing.expectEqual(@as(u32, 64), Trace.calls[0].gx);
    try std.testing.expectEqual(@as(u32, 4), Trace.calls[0].gz);

    // 4. Unaligned x is refused.
    try std.testing.expectError(error.SkinnyNotEligible, set.matmul(s, 0x4008, 2048, 1, gate, 0x8000, .bf16, 0));
}

test "qmmf skinny: packBf16 uint4 addressing and FP32/BF16 GEMV + SwiGLU math match host reference bit-for-bit" {
    const a = std.testing.allocator;
    const M: usize = 3;
    const N: usize = 70; // tests non-multiple-of-64 N padding
    const K: usize = 256; // 4 k64-groups, tests SK=2
    const npad = (N + 127) / 128 * 128;
    const ldx = K + 8;

    const x_bf = try a.alloc(u16, M * ldx);
    defer a.free(x_bf);
    const w_gate_raw = try a.alloc(u16, N * K);
    defer a.free(w_gate_raw);
    const w_up_raw = try a.alloc(u16, N * K);
    defer a.free(w_up_raw);
    const w_gate_packed = try a.alloc(u16, npad * K);
    defer a.free(w_gate_packed);
    const w_up_packed = try a.alloc(u16, npad * K);
    defer a.free(w_up_packed);

    // Populate exact representable BF16 inputs and weights.
    for (0..M) |m| {
        for (0..ldx) |k| {
            const val: f32 = if (k < K) @as(f32, @floatFromInt(@as(i32, @intCast((m * 17 + k * 5) % 23)) - 11)) * 0.125 else 999.0;
            x_bf[m * ldx + k] = f32ToBf16(val);
        }
    }
    for (0..N) |n| {
        for (0..K) |k| {
            const vg: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((n * 13 + k * 7) % 19)) - 9)) * 0.0625;
            const vu: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((n * 11 + k * 3) % 17)) - 8)) * 0.0625;
            w_gate_raw[n * K + k] = f32ToBf16(vg);
            w_up_raw[n * K + k] = f32ToBf16(vu);
        }
    }
    qmmf.packBf16(w_gate_packed, w_gate_raw, N, K);
    qmmf.packBf16(w_up_packed, w_up_raw, N, K);

    // Emulate exact kernel thread indexing over packBf16 layout (SK=2, 4 warps/CTA, 8 cols/CTA).
    const SK: usize = 2;
    const KG = K / 64;
    const n_tiles = (N + 7) / 8;

    for (0..n_tiles) |tile_n| {
        const n0 = tile_n * 8;
        const n64 = n0 / 64;
        const jj = (n0 / 8) % 8;

        var slice_g: [SK][M][8]f32 = @splat(@splat(@splat(0.0)));
        var slice_u: [SK][M][8]f32 = @splat(@splat(@splat(0.0)));

        for (0..SK) |slice| {
            const g0 = (slice * KG) / SK;
            const g1 = ((slice + 1) * KG) / SK;
            var warp_g: [4][8][M]f32 = @splat(@splat(@splat(0.0)));
            var warp_u: [4][8][M]f32 = @splat(@splat(@splat(0.0)));

            var g = g0;
            while (g < g1) : (g += 1) {
                const g_slot = (g - g0) % 2;
                const tile_u16_base = (n64 * KG + g) * 4096 + jj * 512;
                for (0..64) |idx| {
                    const warp = g_slot * 2 + (idx / 32);
                    const kt = idx >> 4;
                    const q = idx & 15;
                    const col = q >> 1;
                    const q_odd = q & 1;
                    const k_base = g * 64 + kt * 16 + q_odd * 4;
                    const u16_off = tile_u16_base + idx * 8;
                    const row = n0 + col;

                    // Verify packBf16 mapping matches raw[row, k] for every weight element!
                    const expected_ks = [8]usize{ k_base + 0, k_base + 1, k_base + 8, k_base + 9, k_base + 2, k_base + 3, k_base + 10, k_base + 11 };
                    for (0..8) |ei| {
                        const packed_u16 = w_gate_packed[u16_off + ei];
                        const raw_u16 = if (row < N) w_gate_raw[row * K + expected_ks[ei]] else 0;
                        try std.testing.expectEqual(raw_u16, packed_u16);
                    }

                    for (0..M) |m| {
                        var ag: f32 = 0.0;
                        var au: f32 = 0.0;
                        for (0..8) |ei| {
                            const x_val = bf16ToF32(x_bf[m * ldx + expected_ks[ei]]);
                            ag += x_val * bf16ToF32(w_gate_packed[u16_off + ei]);
                            au += x_val * bf16ToF32(w_up_packed[u16_off + ei]);
                        }
                        warp_g[warp][col][m] += ag;
                        warp_u[warp][col][m] += au;
                    }
                }
            }
            for (0..M) |m| for (0..8) |col| {
                slice_g[slice][m][col] = (warp_g[0][col][m] + warp_g[1][col][m]) + (warp_g[2][col][m] + warp_g[3][col][m]);
                slice_u[slice][m][col] = (warp_u[0][col][m] + warp_u[1][col][m]) + (warp_u[2][col][m] + warp_u[3][col][m]);
            };
        }

        for (0..M) |m| for (0..8) |col| {
            const out_col = n0 + col;
            if (out_col >= N) continue;
            var sum_g: f32 = 0.0;
            var sum_u: f32 = 0.0;
            for (0..SK) |slice| {
                sum_g += slice_g[slice][m][col];
                sum_u += slice_u[slice][m][col];
            }

            // Direct FP64/FP32 exact reference for verification (inputs are small 1/16 multiples => exact sums).
            var ref_g: f64 = 0.0;
            var ref_u: f64 = 0.0;
            for (0..K) |k| {
                const xv: f64 = bf16ToF32(x_bf[m * ldx + k]);
                ref_g += xv * bf16ToF32(w_gate_raw[out_col * K + k]);
                ref_u += xv * bf16ToF32(w_up_raw[out_col * K + k]);
            }
            try std.testing.expectEqual(f32ToBf16(@floatCast(ref_g)), f32ToBf16(sum_g));
            try std.testing.expectEqual(f32ToBf16(@floatCast(ref_u)), f32ToBf16(sum_u));

            // SwiGLU rounding parity check.
            const g_bf = rbf(sum_g);
            const u_bf = rbf(sum_u);
            const got_act = f32ToBf16(rbf(hostSilu(g_bf)) * u_bf);
            const ref_act = f32ToBf16(rbf(hostSilu(rbf(@floatCast(ref_g)))) * rbf(@floatCast(ref_u)));
            try std.testing.expectEqual(ref_act, got_act);
        };
    }
}

test "qmmf skinny: Lane predecessor controls, explicit pins, and non-cluster plan/scratch bounds" {
    const Seen = struct {
        var ids: [8]usize = undefined;
        var gz: [8]u32 = undefined;
        var count: usize = 0;
        fn launch(f: abi.Function, _: c_uint, _: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            ids[count] = @intFromPtr(f.?);
            gz[count] = z;
            count += 1;
            return 0;
        }
        fn launchEx(cfg: ?*const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            ids[count] = @intFromPtr(f.?);
            gz[count] = cfg.?.grid_z;
            count += 1;
            return 0;
        }
    };

    var drv: Driver = undefined;
    drv.api.cuLaunchKernel = Seen.launch;
    drv.api.cuLaunchKernelEx = Seen.launchEx;
    const st: Stream = .{ .d = &drv, .handle = null };
    const mk = struct {
        fn f(d: *const Driver, id: usize) Function {
            return .{ .d = d, .handle = @ptrFromInt(id) };
        }
    }.f;

    var lane: qmmf.Lane = undefined;
    lane.clusters = false;
    lane.pdl = false;
    lane.fuse_split_n = 0;
    lane.half_below = 0;
    lane.quarter_below = 0;
    lane.reduce_cols = null;
    lane.bf16_narrow8 = null;
    lane.bf16_narrow48_wk4 = null;
    lane.bf16_narrow48_wk2 = null;
    lane.bf16_prompt_k64 = null;
    lane.prompt_sms = 0;
    lane.skinny = null;
    for (&lane.fns) |*set| set.* = @splat(mk(&drv, 10));
    for (&lane.f32_fns) |*set| set.* = @splat(mk(&drv, 11));
    for (&lane.reduce) |*f| f.* = mk(&drv, 12);
    for (&lane.many) |*f| f.* = mk(&drv, 13);
    lane.half = @splat(@splat(@splat(mk(&drv, 14))));
    lane.quarter = @splat(@splat(mk(&drv, 15)));

    const w: qmmf.Weight = .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 512, .k = 512, .npad = 512 };
    const base_part = lane.partBytes(4, w);
    try std.testing.expectEqual(@as(usize, 0), base_part);

    // 1. Default-off (skinny == null) dispatches exclusively to predecessor lane.fns and lane.many.
    Seen.count = 0;
    try lane.matmulOut(st, 0x2000, 512, 4, w, 0x3000, .bf16, 0x4000);
    try std.testing.expectEqualSlices(usize, &.{10}, Seen.ids[0..Seen.count]);

    // 2. Loaded skinny with enable_na128=false (shared_fuse alone) preserves predecessor matmulOut/partBytes.
    var sk: skinny.Set = .{
        .mod = undefined,
        .gemv_bf16 = @splat(@splat(mk(&drv, 200))),
        .gemv_f32 = @splat(@splat(mk(&drv, 201))),
        .reduce_bf16 = mk(&drv, 202),
        .reduce_f32 = mk(&drv, 203),
        .shared_swiglu = @splat(@splat(mk(&drv, 204))),
        .shared_reduce = mk(&drv, 205),
        .sm_count = 170,
        .clusters = false,
        .pdl = false,
        .enable_na128 = false,
    };
    lane.skinny = sk;
    try std.testing.expectEqual(base_part, lane.partBytes(4, w));
    Seen.count = 0;
    try lane.matmulOut(st, 0x2000, 512, 4, w, 0x3000, .bf16, 0x4000);
    try std.testing.expectEqualSlices(usize, &.{10}, Seen.ids[0..Seen.count]);

    // 3. Enabled skinny on !clusters enlarges Lane.partBytes to cover chooseSplitK (k=512 -> sk=4).
    sk.enable_na128 = true;
    lane.skinny = sk;
    const want_skinny_part = sk.partBytes(4, w);
    try std.testing.expectEqual(@as(usize, 4 * 4 * 512 * @sizeOf(f32)), want_skinny_part);
    try std.testing.expect(lane.partBytes(4, w) >= want_skinny_part);
    try std.testing.expectEqual(@as(usize, 2 * want_skinny_part), sk.sharedSwigluPartBytes(4, w, w, 512));

    // 4. Explicitly pinned weight (w.sk != 0) bypasses enabled skinny and uses predecessor lane.fns with w.sk.
    const w_pin = try qmmf.pinned(.{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 512, .k = 2048, .npad = 512 }, 2);
    Seen.count = 0;
    try lane.matmulOut(st, 0x2000, 2048, 4, w_pin, 0x3000, .bf16, 0x4000);
    try std.testing.expectEqualSlices(usize, &.{ 10, 12 }, Seen.ids[0..Seen.count]);
    try std.testing.expectEqual(@as(u32, 2), Seen.gz[0]);

    // 5. Cluster device reports 0 global partial bytes for both matmul and sharedSwiGLU.
    sk.clusters = true;
    try std.testing.expectEqual(@as(usize, 0), sk.partBytes(4, w));
    try std.testing.expectEqual(@as(usize, 0), sk.sharedSwigluPartBytes(4, w, w, 512));
}
