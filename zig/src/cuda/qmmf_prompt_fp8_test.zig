//! Host reference tests for Blackwell sm_120a W8A8 FP8 TC dense prefill GEMM: env, gating, dispatch and math.
const std = @import("std");
const pf8 = @import("qmmf_prompt_fp8.zig");
const q = @import("qmmf.zig");
const fp8 = @import("fp8.zig");
const mxfp8 = @import("mxfp8.zig");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const env = @import("sys").environment;

fn fp8E8m0Exp(amax: f32) i32 {
    const p: f32 = @max(amax, 1e-30) * (1.0 / 448.0);
    const b: u32 = @bitCast(p);
    var e: i32 = @as(i32, @intCast((b >> 23) & 0xFF)) - 127 + @as(i32, if ((b & 0x7FFFFF) != 0) 1 else 0);
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    return e;
}

fn pow2F32(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

fn e4m3Decode(byte: u8) f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const mag = byte & 0x7F;
    if (mag == 0x7F) return std.math.nan(f32);
    const exp_bits: u32 = mag >> 3;
    const mant: u32 = mag & 7;
    if (exp_bits == 0) {
        return sign * @as(f32, @floatFromInt(mant)) * 0.001953125; // 2^-9
    }
    const f_bits: u32 = ((exp_bits + 120) << 23) | (mant << 20);
    const val: f32 = @bitCast(f_bits);
    return sign * val;
}

fn e4m3EncodeSatfinite(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7F;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const ax = @min(@abs(x), 448.0);
    // Exhaustive nearest-even over the 127 finite non-negative E4M3 codes (0..0x7E).
    var best_code: u8 = 0;
    var best_diff: f32 = std.math.inf(f32);
    var c: u8 = 0;
    while (c <= 0x7E) : (c += 1) {
        const v = e4m3Decode(c);
        const d = @abs(ax - v);
        if (d < best_diff or (d == best_diff and (c & 1) == 0)) {
            best_diff = d;
            best_code = c;
        }
    }
    return sign | best_code;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    const round_bias: u32 = 0x7FFF + ((u >> 16) & 1);
    return @truncate((u +% round_bias) >> 16);
}

fn cosineSimilarity(a: []const f64, b: []const f64) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

// Mirrors qmmf.cu / fp8.zig per-16-element permutation: [0,1,8,9 | 2,3,10,11 | 4,5,12,13 | 6,7,14,15].
const pi16 = [16]usize{ 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15 };

test "qmmf prompt fp8: TF_QMMF_PROMPT_FP8_TC defaults off and refuses blank or malformed text" {
    const name = "TF_QMMF_PROMPT_FP8_TC";
    try std.testing.expect(!try env.value(bool, name, null, false));
    try std.testing.expectEqual(@as(?u64, null), try env.parse(name, null));
    try std.testing.expectEqual(@as(?u64, 0), try env.parse(name, "0"));
    try std.testing.expectEqual(@as(?u64, 1), try env.parse(name, "1"));
    for ([_][]const u8{ "", " ", "\t\r\n", "2", "true", "on", "yes", " 1", "1 " }) |bad|
        try std.testing.expectError(error.InvalidEnvironment, env.parse(name, bad));
}

test "qmmf prompt fp8: eligibility gates M >= 256, alignment, mode and scratch capacity" {
    const good_bf16: q.Weight = .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 12352, .k = 2048, .npad = 12416 };
    const good_mx: q.Weight = .{ .mode = .mxfp8, .codes = 0x1000, .scales = 0x2000, .n = 9856, .k = 2048, .npad = 9856 };
    try std.testing.expect(pf8.eligible(256, good_bf16, 2048, 0x100, 0x200, .bf16));
    try std.testing.expect(pf8.eligible(4096, good_mx, 2048, 0x100, 0x200, .f32));
    try std.testing.expect(!pf8.eligible(255, good_bf16, 2048, 0x100, 0x200, .bf16));
    try std.testing.expect(!pf8.eligible(16, good_mx, 2048, 0x100, 0x200, .bf16));

    // Mode gating: fp4, fp8, fp8g are rejected.
    for ([_]q.Mode{ .fp4, .fp8, .fp8g }) |bad_mode| {
        const w_bad: q.Weight = .{ .mode = bad_mode, .codes = 0x1000, .scales = 0x2000, .n = 256, .k = 256, .npad = 256 };
        try std.testing.expect(!pf8.eligible(512, w_bad, 256, 0x100, 0x200, .bf16));
    }

    // Shape alignment: N % 64 == 0, K % 64 == 0.
    var bad_n = good_bf16;
    bad_n.n = 2016; // 2016 % 64 == 32
    try std.testing.expect(!pf8.eligible(512, bad_n, 2048, 0x100, 0x200, .bf16));

    var bad_k = good_bf16;
    bad_k.k = 2080; // 2080 % 64 == 32
    try std.testing.expect(!pf8.eligible(512, bad_k, 2080, 0x100, 0x200, .bf16));

    // Pointer alignment: x 16B, codes 16B, scales 2B, y 4B for f32.
    try std.testing.expect(!pf8.eligible(512, good_bf16, 2048, 0x108, 0x200, .bf16));
    try std.testing.expect(!pf8.eligible(512, good_mx, 2048, 0x100, 0x202, .f32));
    try std.testing.expect(pf8.eligible(512, good_mx, 2048, 0x100, 0x202, .bf16));

    // Scratch layout check for 4096 x 4096 fits easily in 40 MiB.
    const lay = pf8.scratchLayout(4096, 4096).?;
    try std.testing.expectEqual(@as(usize, 4096 * 4096), lay.x_fp8_bytes);
    try std.testing.expect(lay.scales_offset % 256 == 0);
    try std.testing.expect(lay.total_bytes <= pf8.default_scratch_bytes);
}

test "qmmf prompt fp8: dispatch launches quant_x then mxfp8/bf16 TC kernel with expected args and SMEM" {
    const Call = struct {
        id: usize = 0,
        gx: u32 = 0,
        bx: u32 = 0,
        smem: u32 = 0,
        arg0: u64 = 0,
        arg1: u64 = 0,
        arg2: u64 = 0,
    };
    const Trace = struct {
        var count: usize = 0;
        var calls: [4]Call = undefined;
        fn reset() void {
            count = 0;
        }
        fn run(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const c = &calls[count];
            count += 1;
            c.id = @intFromPtr(f.?);
            c.gx = gx;
            c.bx = bx;
            c.smem = sm;
            c.arg0 = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
            c.arg1 = @as(*const u64, @ptrCast(@alignCast(args.?[1].?))).*;
            c.arg2 = @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).*;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.run;
    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const qx_fn: Function = .{ .d = &d, .handle = @ptrFromInt(50) };
    const mx_bf16_fn: Function = .{ .d = &d, .handle = @ptrFromInt(60) };
    const mx_f32_fn: Function = .{ .d = &d, .handle = @ptrFromInt(61) };
    const bf_bf16_fn: Function = .{ .d = &d, .handle = @ptrFromInt(70) };
    const bf_f32_fn: Function = .{ .d = &d, .handle = @ptrFromInt(71) };

    const scratch_base: u64 = 0x5000_0000;
    const lane: q.Lane = .{
        .mod = undefined,
        .fns = @splat(@splat(base)),
        .f32_fns = @splat(@splat(base)),
        .reduce = @splat(base),
        .half = @splat(@splat(@splat(base))),
        .half_below = 0,
        .prompt_fp8 = .{
            .quant_x = qx_fn,
            .mxfp8 = .{ mx_bf16_fn, mx_f32_fn },
            .bf16 = .{ bf_bf16_fn, bf_f32_fn },
            .scratch_ptr = scratch_base,
            .scratch_bytes = pf8.default_scratch_bytes,
        },
        .clusters = true,
    };
    const s: Stream = .{ .d = &d, .handle = null };

    // 1. M = 255 -> does NOT use prompt_fp8, falls back to base Lane.
    const w_qkvz_bf16: q.Weight = .{ .mode = .bf16, .codes = 0x2000, .scales = 0, .n = 12352, .k = 2048, .npad = 12416 };
    Trace.reset();
    try lane.matmulOut(s, 0x1000, 2048, 255, w_qkvz_bf16, 0x3000, .bf16, 0x4000);
    try std.testing.expectEqual(@as(usize, 1), Trace.count);
    try std.testing.expectEqual(@as(usize, 10), Trace.calls[0].id);

    // 2. M = 4096, N = 12352, K = 2048, BF16 weights -> quant_x + bf16_bf16 TC kernel.
    Trace.reset();
    try lane.matmulOut(s, 0x1000, 2048, 4096, w_qkvz_bf16, 0x3000, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 50), Trace.calls[0].id);
    try std.testing.expectEqual(@as(u32, (4096 * 64 + 63) / 64), Trace.calls[0].gx);
    try std.testing.expectEqual(@as(u32, 256), Trace.calls[0].bx);
    try std.testing.expectEqual(@as(u64, 0x1000), Trace.calls[0].arg0);
    try std.testing.expectEqual(scratch_base, Trace.calls[0].arg1);

    try std.testing.expectEqual(@as(usize, 70), Trace.calls[1].id);
    try std.testing.expectEqual(@as(u32, 32 * 97), Trace.calls[1].gx); // 3104 CTAs
    try std.testing.expectEqual(@as(u32, 256), Trace.calls[1].bx);
    try std.testing.expectEqual(pf8.bf16_smem_bytes, Trace.calls[1].smem);
    try std.testing.expectEqual(scratch_base, Trace.calls[1].arg0);
    try std.testing.expectEqual(@as(u64, 0x2000), Trace.calls[1].arg2);

    // 3. M = 512, N = 9856, K = 2048, MXFP8 weights, FP32 output -> quant_x + mxfp8_f32 TC kernel.
    const w_mx: q.Weight = .{ .mode = .mxfp8, .codes = 0x2000, .scales = 0x2800, .n = 9856, .k = 2048, .npad = 9856 };
    Trace.reset();
    try lane.matmulOut(s, 0x1000, 2048, 512, w_mx, 0x3000, .f32, 0);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 50), Trace.calls[0].id);
    try std.testing.expectEqual(@as(usize, 61), Trace.calls[1].id);
    try std.testing.expectEqual(@as(u32, 4 * 77), Trace.calls[1].gx);
    try std.testing.expectEqual(pf8.mxfp8_smem_bytes, Trace.calls[1].smem);

    // 3b. Remaining two GEMMs: mxfp8_bf16 (id 60) and bf16_f32 (id 71).
    Trace.reset();
    try lane.matmulOut(s, 0x1000, 2048, 512, w_mx, 0x3000, .bf16, 0);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 50), Trace.calls[0].id);
    try std.testing.expectEqual(@as(usize, 60), Trace.calls[1].id);
    try std.testing.expectEqual(pf8.mxfp8_smem_bytes, Trace.calls[1].smem);

    Trace.reset();
    try lane.matmulOut(s, 0x1000, 2048, 512, w_qkvz_bf16, 0x3000, .f32, 0);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 50), Trace.calls[0].id);
    try std.testing.expectEqual(@as(usize, 71), Trace.calls[1].id);
    try std.testing.expectEqual(pf8.bf16_smem_bytes, Trace.calls[1].smem);

    // 4. Scratch overflow falls back cleanly to standard Lane.
    const w_huge: q.Weight = .{ .mode = .mxfp8, .codes = 0x2000, .scales = 0x2800, .n = 2048, .k = 16384, .npad = 2048 };
    Trace.reset();
    try lane.matmulOut(s, 0x1000, 16384, 4096, w_huge, 0x3000, .bf16, 0x4000);
    try std.testing.expectEqual(@as(usize, 1), Trace.count);
    try std.testing.expectEqual(@as(usize, 10), Trace.calls[0].id);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "qmmf prompt fp8: actually eligible default-off shapes keep baseline lane without loading module or scratch" {
    const t = std.testing;
    const flag = "TF_QMMF_PROMPT_FP8_TC";
    const saved_z = getenv(flag);
    const saved: ?[:0]u8 = if (saved_z) |p| blk: {
        const sp = std.mem.span(p);
        const buf = try t.allocator.allocSentinel(u8, sp.len, 0);
        @memcpy(buf, sp);
        break :blk buf;
    } else null;
    defer {
        if (saved) |s| {
            _ = setenv(flag, s.ptr, 1);
            t.allocator.free(s);
        } else {
            _ = unsetenv(flag);
        }
    }

    const Mock = struct {
        var launches: usize = 0;
        var last_id: usize = 0;
        var loads: usize = 0;
        var allocs: usize = 0;
        fn launch(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            launches += 1;
            last_id = @intFromPtr(f.?);
            return abi.success;
        }
        fn loadData(_: *abi.Module, _: ?*const anyopaque) callconv(.c) abi.Result {
            loads += 1;
            return abi.success;
        }
        fn memAlloc(_: *u64, _: usize) callconv(.c) abi.Result {
            allocs += 1;
            return abi.success;
        }
        fn ctxDev(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) 12 else 0;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Mock.launch;
    d.api.cuModuleLoadData = Mock.loadData;
    d.api.cuMemAlloc_v2 = Mock.memAlloc;
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;

    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const s: Stream = .{ .d = &d, .handle = null };
    const w_bf16: q.Weight = .{ .mode = .bf16, .codes = 0x2000, .scales = 0, .n = 12352, .k = 2048, .npad = 12416 };
    const w_mx: q.Weight = .{ .mode = .mxfp8, .codes = 0x2000, .scales = 0x2800, .n = 9856, .k = 2048, .npad = 9856 };

    for ([_]?[:0]const u8{ null, "0" }) |raw| {
        if (raw) |v| _ = setenv(flag, v.ptr, 1) else _ = unsetenv(flag);
        var lane: q.Lane = .{
            .mod = undefined,
            .fns = @splat(@splat(base)),
            .f32_fns = @splat(@splat(base)),
            .reduce = @splat(base),
            .half = @splat(@splat(@splat(base))),
            .half_below = 0,
            .clusters = true,
        };
        Mock.loads = 0;
        Mock.allocs = 0;
        try pf8.apply(&lane, &d);
        try t.expect(lane.prompt_fp8 == null);
        try t.expectEqual(@as(usize, 0), Mock.loads);
        try t.expectEqual(@as(usize, 0), Mock.allocs);

        for ([_]q.Weight{ w_bf16, w_mx }) |w| {
            for ([_]q.Out{ .bf16, .f32 }) |out| {
                try t.expect(pf8.eligible(512, w, 2048, 0x1000, 0x3000, out));
                try t.expect(pf8.scratchLayout(512, w.k).?.total_bytes <= pf8.default_scratch_bytes);
                try t.expect(!try pf8.tryLaunch(lane, s, 0x1000, 2048, 512, w, 0x3000, out));
                Mock.launches = 0;
                Mock.last_id = 0;
                try lane.matmulOut(s, 0x1000, 2048, 512, w, 0x3000, out, 0x4000);
                try t.expectEqual(@as(usize, 1), Mock.launches);
                try t.expectEqual(@as(usize, 10), Mock.last_id);
            }
        }
    }
}

test "qmmf prompt fp8: CPU reference E4M3 quant/dequant, zero-shuffle permutation, MXFP8 and BF16 accumulation achieve cosine > 0.999" {
    const a = std.testing.allocator;
    const M: usize = 32;
    const N: usize = 192; // exercises non-128-multiple N (3 * 64 = 192, npad = 256)
    const K: usize = 128;
    const npad = fp8.padded(N);

    var prng = std.Random.DefaultPrng.init(0x5090_F8F8);
    const rng = prng.random();

    // Generate BF16 activations X [M, K] and BF16 weights W [N, K].
    const x_bf16 = try a.alloc(u16, M * K);
    defer a.free(x_bf16);
    const w_bf16 = try a.alloc(u16, N * K);
    defer a.free(w_bf16);

    for (x_bf16) |*v| {
        const f: f32 = (rng.float(f32) * 2.0 - 1.0) * 2.5;
        v.* = f32ToBf16(f);
    }
    for (w_bf16) |*v| {
        const f: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.08; // realistic LLM linear weight scale
        v.* = f32ToBf16(f);
    }

    // FP64 reference over exact BF16 inputs and weights.
    const ref_out = try a.alloc(f64, M * N);
    defer a.free(ref_out);
    for (0..M) |m| {
        for (0..N) |n| {
            var sum: f64 = 0;
            for (0..K) |k| {
                sum += @as(f64, bf16ToF32(x_bf16[m * K + k])) * @as(f64, bf16ToF32(w_bf16[n * K + k]));
            }
            ref_out[m * N + n] = sum;
        }
    }

    // 1. Emulate tf_qmmf_quant_x_fp8_rowwise: block-32 UE8M0 + pi16 permutation.
    const x_fp8 = try a.alloc(u8, M * K);
    defer a.free(x_fp8);
    const x_scales = try a.alloc(u8, M * (K / 32));
    defer a.free(x_scales);
    for (0..M) |m| {
        for (0..K / 32) |kb| {
            var amax: f32 = 0;
            for (0..32) |kk| {
                amax = @max(amax, @abs(bf16ToF32(x_bf16[m * K + kb * 32 + kk])));
            }
            const e = fp8E8m0Exp(amax);
            const inv = pow2F32(-e);
            x_scales[m * (K / 32) + kb] = @intCast(e + 127);
            for (0..2) |h| {
                for (0..16) |pos| {
                    const src_k = kb * 32 + h * 16 + pi16[pos];
                    x_fp8[m * K + kb * 32 + h * 16 + pos] = e4m3EncodeSatfinite(bf16ToF32(x_bf16[m * K + src_k]) * inv);
                }
            }
        }
    }

    // 2. Test Path A (MXFP8 weights packed via real fp8.packCodes + mxfp8.packScales).
    const w_raw_codes = try a.alloc(u8, N * K);
    defer a.free(w_raw_codes);
    const w_raw_scales = try a.alloc(u8, N * (K / 32));
    defer a.free(w_raw_scales);
    for (0..N) |n| {
        for (0..K / 32) |kb| {
            var amax: f32 = 0;
            for (0..32) |kk| amax = @max(amax, @abs(bf16ToF32(w_bf16[n * K + kb * 32 + kk])));
            const e = fp8E8m0Exp(amax);
            const inv = pow2F32(-e);
            w_raw_scales[n * (K / 32) + kb] = @intCast(e + 127);
            for (0..32) |kk| {
                w_raw_codes[n * K + kb * 32 + kk] = e4m3EncodeSatfinite(bf16ToF32(w_bf16[n * K + kb * 32 + kk]) * inv);
            }
        }
    }
    const w_packed_codes = try a.alloc(u8, npad * K);
    defer a.free(w_packed_codes);
    const w_packed_scales = try a.alloc(u8, npad * (K / 32));
    defer a.free(w_packed_scales);
    fp8.packCodes(w_packed_codes, w_raw_codes, N, K);
    mxfp8.packScales(w_packed_scales, w_raw_scales, N, K);

    // Emulate exact MXFP8 mma_mx_e4m3 fragment pairing using packed layouts directly!
    const mxfp8_out = try a.alloc(f64, M * N);
    defer a.free(mxfp8_out);
    @memset(mxfp8_out, 0);

    for (0..M) |m| {
        for (0..N) |n| {
            const tile64 = n / 64;
            const n8 = (n % 64) / 8;
            const g_lane = n % 8;
            var acc: f32 = 0;
            for (0..K / 64) |gk| {
                for (0..2) |h| {
                    const sa_byte = x_scales[m * (K / 32) + gk * 2 + h];
                    const sb_byte = w_packed_scales[((tile64 * (K / 64) + gk) * 64 + n8 * 8 + g_lane) * 2 + h];
                    const s_ab = pow2F32(@as(i32, sa_byte) - 127) * pow2F32(@as(i32, sb_byte) - 127);
                    var dot_f32: f32 = 0;
                    for (0..4) |t| {
                        const lane = g_lane * 4 + t;
                        const w_off = ((((tile64 * (K / 64) + gk) * 8 + n8) * 32 + lane) * 2 + h) * 8;
                        for (0..2) |k16| {
                            for (0..4) |b| {
                                const a_byte = x_fp8[m * K + gk * 64 + h * 32 + k16 * 16 + t * 4 + b];
                                const w_byte = w_packed_codes[w_off + k16 * 4 + b];
                                dot_f32 += e4m3Decode(a_byte) * e4m3Decode(w_byte);
                            }
                        }
                    }
                    acc += dot_f32 * s_ab;
                }
            }
            mxfp8_out[m * N + n] = @floatCast(bf16ToF32(f32ToBf16(acc)));
        }
    }
    const mx_cos = cosineSimilarity(ref_out, mxfp8_out);
    try std.testing.expect(mx_cos > 0.999);

    // 3. Test Path B (BF16 weights packed via real qmmf.packBf16 + online block-32 E4M3 quantization).
    const w_packed_bf16 = try a.alloc(u16, npad * K);
    defer a.free(w_packed_bf16);
    q.packBf16(w_packed_bf16, w_bf16, N, K);

    const bf16_out = try a.alloc(f64, M * N);
    defer a.free(bf16_out);
    @memset(bf16_out, 0);

    for (0..M) |m| {
        for (0..N) |n| {
            const tile64 = n / 64;
            const n8 = (n % 64) / 8;
            const g_lane = n % 8;
            var acc: f32 = 0;
            for (0..K / 64) |gk| {
                for (0..2) |h| {
                    // Emulate warp quad online quant_store_w_bf16 for row n8*8+g_lane across t=0..3.
                    var amax: f32 = 0;
                    var vals: [4][8]f32 = undefined;
                    for (0..4) |t| {
                        const lane = g_lane * 4 + t;
                        for (0..2) |k16| {
                            const kt = h * 2 + k16;
                            const base = ((((tile64 * (K / 64) + gk) * 8 + n8) * 4 + kt) * 32 + lane) * 4;
                            for (0..4) |e| {
                                const f = bf16ToF32(w_packed_bf16[base + e]);
                                vals[t][k16 * 4 + e] = f;
                                amax = @max(amax, @abs(f));
                            }
                        }
                    }
                    const e_w = fp8E8m0Exp(amax);
                    const inv_w = pow2F32(-e_w);
                    const sb_byte: u8 = @intCast(e_w + 127);
                    const sa_byte = x_scales[m * (K / 32) + gk * 2 + h];
                    const s_ab = pow2F32(@as(i32, sa_byte) - 127) * pow2F32(@as(i32, sb_byte) - 127);

                    var dot_f32: f32 = 0;
                    for (0..4) |t| {
                        for (0..2) |k16| {
                            for (0..4) |b| {
                                const a_byte = x_fp8[m * K + gk * 64 + h * 32 + k16 * 16 + t * 4 + b];
                                const w_byte = e4m3EncodeSatfinite(vals[t][k16 * 4 + b] * inv_w);
                                dot_f32 += e4m3Decode(a_byte) * e4m3Decode(w_byte);
                            }
                        }
                    }
                    acc += dot_f32 * s_ab;
                }
            }
            bf16_out[m * N + n] = @floatCast(bf16ToF32(f32ToBf16(acc)));
        }
    }
    const bf_cos = cosineSimilarity(ref_out, bf16_out);
    try std.testing.expect(bf_cos > 0.999);
}
