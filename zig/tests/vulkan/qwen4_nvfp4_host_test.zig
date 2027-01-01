//! Host-only Qwen4 NVFP4 Vulkan checks: shader pins, FP4/FP8 decode, independent unfused oracle, and f64 dequant.
const std = @import("std");
const abi = @import("qwen4_nvfp4_abi");
const core = @import("core");
const nvfp4 = core.quant.nvfp4;
const fp8 = core.quant.fp8;
const shader_src = @import("qwen4_nvfp4_source").qwen4_nvfp4_experts;

const WoParams = extern struct {
    rows: i32,
    n: i32,
    k: i32,
    format: i32,
    group: i32,
    scale_kind: i32,
    reserved0: i32 = 0,
    reserved1: i32 = 0,
    global_scale: f32,
};

extern "c" fn tf_weight_only_params_size() c_int;
extern "c" fn tf_weight_only_cpu(
    x: [*]const u16,
    w: [*]const u8,
    s: [*]const u8,
    b: ?[*]const u8,
    out: [*]u16,
    p: WoParams,
    control: c_int,
    repetition: c_int,
) void;

test "Qwen4 NVFP4 Vulkan shader pins exact schedule, extensions, and planted fault controls" {
    const t = std.testing;
    // Storage16 + int16 + subgroup shuffle only; no 8-bit or 64-bit Vulkan features required.
    try t.expect(std.mem.indexOf(u8, shader_src, "#extension GL_EXT_shader_16bit_storage : require") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "#extension GL_KHR_shader_subgroup_shuffle : require") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "GL_EXT_shader_8bit_storage") == null);
    try t.expect(std.mem.indexOf(u8, shader_src, "int8") == null);
    try t.expect(std.mem.indexOf(u8, shader_src, "int64") == null);
    try t.expect(std.mem.indexOf(u8, shader_src, "layout(local_size_x = 128) in;") != null);
    // Exact parenthesization: (fp4 * local_scale) * global_scale under precise float, then explicit unfused mul-add.
    try t.expect(std.mem.indexOf(u8, shader_src, "precise float w_local = decode_fp4(code) * decode_fp8_e4m3(scode);") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "precise float w = w_local * gs;") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "precise float prod = a * w;") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "precise float next_part = part + prod;") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "fma(") == null);
    // Register-only 32-lane xor butterfly with lane zero at root.
    try t.expect(std.mem.indexOf(u8, shader_src, "shared ") == null);
    try t.expect(std.mem.indexOf(u8, shader_src, "for (uint stride = 16u; stride > 0u; stride >>= 1u)") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "subgroupShuffleXor(partial, stride)") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "if (lane == 0u)") != null);
    try t.expect(std.mem.indexOf(u8, shader_src, "(bits & 0x7fffffffu) > 0x7f800000u") != null);
    inline for (.{ "QWEN4_CONTROL_SKIP_TAIL", "QWEN4_CONTROL_REV_TREE", "QWEN4_CONTROL_SKIP_GS", "QWEN4_CONTROL_SKIP_UNMAPPED" }) |ctrl|
        try t.expect(std.mem.indexOf(u8, shader_src, ctrl) != null);
}

test "exhaustive FP4 (16/16) and FP8 E4M3 (256/256) decode matches core.quant and weight_only.h" {
    const t = std.testing;
    try t.expectEqual(@as(c_int, @sizeOf(WoParams)), tf_weight_only_params_size());

    // 16/16 E2M1 codes vs core.quant.nvfp4.e2m1.
    for (0..16) |i| {
        const code: u4 = @intCast(i);
        const got = abi.decodeFp4(code);
        const want: f32 = @floatCast(nvfp4.e2m1(code));
        try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }

    // 256/256 E4M3 codes vs core.quant.fp8.e4m3 (including signed zero, subnormals, and NaN 0x7f/0xff).
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        const got = abi.decodeFp8E4m3(code);
        const ref64 = fp8.e4m3(code);
        if (code == 0x7f or code == 0xff) {
            try t.expect(std.math.isNan(ref64));
            try t.expectEqual(@as(u32, 0x7fc0_0000), @as(u32, @bitCast(got)));
        } else {
            const want: f32 = @floatCast(ref64);
            try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }

    // Cross-check every (FP4, FP8) pair through weight_only.h format 4 via single-lane activation x[0]=1.0.
    var x: [32]u16 = @splat(0);
    x[0] = abi.narrowBf16(1.0);
    for (0..16) |c4| {
        for (0..256) |c8| {
            var w_words: [4]u32 = @splat(0);
            w_words[0] = @as(u32, @intCast(c4));
            var s_halfs: [1]u16 = .{@as(u16, @intCast(c8))};
            const ids = [_]u32{0};
            var got: [1]u16 = undefined;
            var want: [1]u16 = undefined;
            const params: abi.Params = .{
                .slots = 1,
                .n = 1,
                .k = 32,
                .group = 64,
                .repeat = 1,
                .flags = 0,
                .w_stride_words = 4,
                .s_stride_halfs = 1,
                .global_scale = 0.75,
            };
            try abi.reference(&x, &w_words, &s_halfs, null, &ids, null, &got, params, .{ .pool_slots = 1 });
            tf_weight_only_cpu(
                &x,
                std.mem.sliceAsBytes(&w_words).ptr,
                std.mem.sliceAsBytes(&s_halfs).ptr,
                null,
                &want,
                .{ .rows = 1, .n = 1, .k = 32, .format = 4, .group = 64, .scale_kind = 0, .global_scale = 0.75 },
                0,
                0,
            );
            try t.expectEqual(want[0], got[0]);
        }
    }
}

/// Independent unfused FP32 reference using core.quant decoders (does not share abi.reference code).
fn independentUnfusedRow(
    x_row: []const u16,
    w_bytes: []const u8,
    s_bytes: []const u8,
    n: u32,
    k: u32,
    gs: f32,
    out_row: []u16,
) void {
    const row_w_bytes: usize = k / 2;
    const row_s_bytes: usize = k / 16;
    for (0..n) |col| {
        var total: f32 = 0.0;
        var first: u32 = 0;
        while (first < k) : (first += 64) {
            const end = @min(k, first + 64);
            var partial: [32]f32 = undefined;
            for (0..32) |lane| {
                var part: f32 = 0.0;
                var kk: u32 = first + @as(u32, @intCast(lane));
                while (kk < end) : (kk += 32) {
                    const a: f32 = @bitCast(@as(u32, x_row[kk]) << 16);
                    const wb = w_bytes[col * row_w_bytes + (kk >> 1)];
                    const code: u4 = @truncate(wb >> @intCast((kk & 1) * 4));
                    const sc = s_bytes[col * row_s_bytes + (kk >> 4)];
                    const f4: f32 = @floatCast(nvfp4.e2m1(code));
                    const f8: f32 = if (sc == 0x7f or sc == 0xff)
                        @bitCast(@as(u32, 0x7fc0_0000))
                    else
                        @floatCast(fp8.e4m3(sc));
                    const w: f32 = (f4 * f8) * gs;
                    const prod: f32 = a * w;
                    part = part + prod;
                }
                partial[lane] = part;
            }
            var stride: usize = 16;
            while (stride > 0) : (stride >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |lane| next[lane] = partial[lane] + partial[lane ^ stride];
                partial = next;
            }
            total += partial[0];
        }
        out_row[col] = abi.narrowBf16(total);
    }
}

test "Vulkan NVFP4 unfused oracle matches independent reference across shapes and exact-product weight_only.h" {
    const t = std.testing;
    const a = t.allocator;

    const Case = struct {
        n: u32,
        k: u32,
        repeat: u32,
        map: bool,
        gs_buf: bool = true,
        pool: u32,
        ids: u32,
        rows: u32,
        nonfinite: bool = false,
    };
    const cases = [_]Case{
        .{ .n = 64, .k = 256, .repeat = 8, .map = false, .pool = 8, .ids = 8, .rows = 2 },
        .{ .n = 64, .k = 256, .repeat = 8, .map = true, .pool = 6, .ids = 16, .rows = 2 },
        .{ .n = 128, .k = 64, .repeat = 1, .map = true, .pool = 6, .ids = 16, .rows = 6 },
        .{ .n = 37, .k = 128, .repeat = 1, .map = true, .gs_buf = false, .pool = 5, .ids = 9, .rows = 3 },
        .{ .n = 18, .k = 64, .repeat = 2, .map = true, .pool = 3, .ids = 4, .rows = 3 },
        .{ .n = 32, .k = 128, .repeat = 1, .map = true, .pool = 4, .ids = 6, .rows = 4, .nonfinite = true },
    };

    var prng = std.Random.DefaultPrng.init(0x9e37_79b9_7f4a_7c15);
    const rng = prng.random();
    var total_outputs: usize = 0;
    var total_nonzero: usize = 0;
    var total_nan: usize = 0;

    for (cases) |tc| {
        const w_words: u32 = tc.n * (tc.k / 8);
        const s_halfs: u32 = tc.n * (tc.k / 32);
        const w_stride_words: u32 = if (tc.map) w_words + 16 else w_words;
        const s_stride_halfs: u32 = if (tc.map) s_halfs + 8 else s_halfs;

        const w_host = try a.alloc(u32, @as(usize, tc.pool) * w_stride_words);
        defer a.free(w_host);
        rng.bytes(std.mem.sliceAsBytes(w_host));

        const s_host = try a.alloc(u16, @as(usize, tc.pool) * s_stride_halfs);
        defer a.free(s_host);
        const s_bytes = std.mem.sliceAsBytes(s_host);
        for (s_bytes) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);
        if (tc.nonfinite) {
            s_bytes[3] = 0x7f;
            s_bytes[@as(usize, s_stride_halfs) * 2 + 5] = 0xff;
        }

        const gs_host = try a.alloc(f32, tc.pool);
        defer a.free(gs_host);
        for (gs_host) |*g| g.* = 0.25 + rng.float(f32) * 0.75;

        const map_host = try a.alloc(u32, tc.ids);
        defer a.free(map_host);
        @memset(map_host, abi.unmapped_slot);
        var mapped: [16]u32 = undefined;
        for (0..tc.pool) |p| {
            const eid: u32 = if (tc.map) @intCast((p * 5 + 1) % tc.ids) else @intCast(p);
            map_host[eid] = @intCast(p);
            mapped[p] = eid;
        }
        const missing: ?u32 = if (tc.map) for (0..tc.ids) |e| {
            if (map_host[e] == abi.unmapped_slot) break @intCast(e);
        } else null else null;

        const slots = tc.rows * tc.repeat;
        const x_host = try a.alloc(u16, @as(usize, tc.rows) * tc.k);
        defer a.free(x_host);
        for (x_host) |*v| v.* = abi.narrowBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        if (tc.nonfinite) x_host[tc.k + 7] = 0x7f80;

        const ids_host = try a.alloc(u32, slots);
        defer a.free(ids_host);
        for (ids_host, 0..) |*id, i| {
            id.* = if (missing != null and i % 7 == 6) missing.? else mapped[rng.uintLessThan(usize, tc.pool)];
        }

        const got = try a.alloc(u16, @as(usize, slots) * tc.n);
        defer a.free(got);
        const want = try a.alloc(u16, @as(usize, slots) * tc.n);
        defer a.free(want);

        const flags: u32 = (if (tc.map) abi.flag_use_map else 0) | (if (tc.gs_buf) abi.flag_use_gs_buf else 0);
        const params: abi.Params = .{
            .slots = slots,
            .n = tc.n,
            .k = tc.k,
            .group = 64,
            .repeat = tc.repeat,
            .flags = flags,
            .w_stride_words = w_stride_words,
            .s_stride_halfs = s_stride_halfs,
            .global_scale = 0.625,
        };
        const limits: abi.Limits = .{ .pool_slots = tc.pool, .map_len = if (tc.map) tc.ids else 0 };
        try abi.reference(
            x_host,
            w_host,
            s_host,
            if (tc.gs_buf) gs_host else null,
            ids_host,
            if (tc.map) map_host else null,
            got,
            params,
            limits,
        );

        const w_bytes = std.mem.sliceAsBytes(w_host);
        for (ids_host, 0..) |eid, s_idx| {
            const pslot = if (tc.map) map_host[eid] else eid;
            const want_row = want[s_idx * tc.n ..][0..tc.n];
            if (pslot == abi.unmapped_slot) {
                @memset(want_row, 0);
                continue;
            }
            const x_row = s_idx / tc.repeat;
            const gs = if (tc.gs_buf) gs_host[pslot] else params.global_scale;
            independentUnfusedRow(
                x_host[x_row * tc.k ..][0..tc.k],
                w_bytes[@as(usize, pslot) * w_stride_words * 4 ..],
                s_bytes[@as(usize, pslot) * s_stride_halfs * 2 ..],
                tc.n,
                tc.k,
                gs,
                want_row,
            );
        }

        for (got, want) |g, v| {
            try t.expectEqual(v, g);
            total_outputs += 1;
            total_nonzero += @intFromBool(v & 0x7fff != 0);
            total_nan += @intFromBool(v & 0x7fff > 0x7f80);
        }

        // With power-of-two global scales, a * w has <= 14 significand bits, so unfused matches weight_only.h FMA.
        var p_pow2 = params;
        p_pow2.flags &= ~abi.flag_use_gs_buf;
        p_pow2.global_scale = 0.5;
        try abi.reference(
            x_host,
            w_host,
            s_host,
            null,
            ids_host,
            if (tc.map) map_host else null,
            got,
            p_pow2,
            limits,
        );
        for (ids_host, 0..) |eid, s_idx| {
            const pslot = if (tc.map) map_host[eid] else eid;
            const want_row = want[s_idx * tc.n ..][0..tc.n];
            if (pslot == abi.unmapped_slot) {
                @memset(want_row, 0);
                continue;
            }
            const x_row = s_idx / tc.repeat;
            tf_weight_only_cpu(
                x_host[x_row * tc.k ..].ptr,
                w_bytes[@as(usize, pslot) * w_stride_words * 4 ..].ptr,
                s_bytes[@as(usize, pslot) * s_stride_halfs * 2 ..].ptr,
                null,
                want_row.ptr,
                .{ .rows = 1, .n = @intCast(tc.n), .k = @intCast(tc.k), .format = 4, .group = 64, .scale_kind = 0, .global_scale = 0.5 },
                0,
                0,
            );
        }
        try t.expectEqualSlices(u16, want, got);

        // Single-row (slots = repeat) equals multi-row batching bit for bit.
        try abi.reference(
            x_host,
            w_host,
            s_host,
            if (tc.gs_buf) gs_host else null,
            ids_host,
            if (tc.map) map_host else null,
            got,
            params,
            limits,
        );
        const one_row = try a.alloc(u16, @as(usize, tc.repeat) * tc.n);
        defer a.free(one_row);
        for (0..tc.rows) |r| {
            var p1 = params;
            p1.slots = tc.repeat;
            try abi.reference(
                x_host[r * tc.k ..][0..tc.k],
                w_host,
                s_host,
                if (tc.gs_buf) gs_host else null,
                ids_host[r * tc.repeat ..][0..tc.repeat],
                if (tc.map) map_host else null,
                one_row,
                p1,
                limits,
            );
            try t.expectEqualSlices(u16, got[r * tc.repeat * tc.n ..][0 .. tc.repeat * tc.n], one_row);
        }
    }

    try t.expect(total_nonzero > total_outputs / 2);
    try t.expect(total_nan > 0);
}

test "Vulkan NVFP4 unfused oracle differs from weight_only.h FMA on a rounding-boundary witness" {
    const t = std.testing;
    // a=1+2^-7, gs=1+2^-23: unfused drops the 2^-30 product tail that single-rounding FMA keeps.
    const gs: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const a_val: u16 = 0x3f81;
    var x: [64]u16 = @splat(0);
    x[0] = abi.narrowBf16(-1.0); // lane 0 step 0: part = -(1.0 * (1.0 * gs)) = -(1 + 2^-23)
    x[32] = a_val; // lane 0 step 1: prod = a * (1.0 * gs), exact residual +2^-30 dropped unfused
    x[1] = abi.narrowBf16(-1.0 / 128.0); // lane 1 cancels the +2^-7 term after xor butterfly
    var w_words: [8]u32 = @splat(0);
    // kk=0 (nibble 0): code 2 (+1.0), kk=1 (nibble 1): code 2 (+1.0), kk=32 (word 4 nibble 0): code 2 (+1.0).
    w_words[0] = (2 << 0) | (2 << 4);
    w_words[4] = 2;
    // All 4 FP8 scale groups = 0x38 (+1.0).
    const s_halfs = [_]u16{ 0x3838, 0x3838 };
    const ids = [_]u32{0};
    var got_unfused: [1]u16 = undefined;
    var got_fma: [1]u16 = undefined;
    try abi.reference(
        &x,
        &w_words,
        &s_halfs,
        null,
        &ids,
        null,
        &got_unfused,
        .{ .slots = 1, .n = 1, .k = 64, .w_stride_words = 8, .s_stride_halfs = 2, .global_scale = gs },
        .{ .pool_slots = 1 },
    );
    tf_weight_only_cpu(
        &x,
        std.mem.sliceAsBytes(&w_words).ptr,
        std.mem.sliceAsBytes(&s_halfs).ptr,
        null,
        &got_fma,
        .{ .rows = 1, .n = 1, .k = 64, .format = 4, .group = 64, .scale_kind = 0, .global_scale = gs },
        0,
        0,
    );
    // Unfused drops the 2^-30 residual; FMA retains it (exact value depends on lane-1 cancellation scale).
    const exact_lane0_unfused: f32 = (-1.0 * gs) + (abi.widenBf16(a_val) * gs);
    const exact_lane0_fma: f32 = @mulAdd(f32, abi.widenBf16(a_val), gs, -1.0 * gs);
    try t.expect(exact_lane0_unfused != exact_lane0_fma);
    try t.expect(got_unfused[0] != got_fma[0]);
}

test "Vulkan NVFP4 oracle matches core.quant.nvfp4.reference f64 dequantization" {
    const t = std.testing;
    const a = t.allocator;
    const pool: u32 = 2;
    const n: u32 = 5;
    const k: u32 = 64;

    var prng = std.Random.DefaultPrng.init(0x1234_5678);
    const rng = prng.random();

    const w_words = try a.alloc(u32, pool * n * (k / 8));
    defer a.free(w_words);
    rng.bytes(std.mem.sliceAsBytes(w_words));

    const s_halfs = try a.alloc(u16, pool * n * (k / 32));
    defer a.free(s_halfs);
    const s_bytes = std.mem.sliceAsBytes(s_halfs);
    for (s_bytes) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((4 + rng.uintLessThan(u8, 4)) << 3) | rng.int(u3);
    const global = [_]f32{ 0.5, 0.25 };

    // Exact dequantization table from core.quant.nvfp4.reference (f64).
    const host: nvfp4.Host = .{
        .weight = .{ .dtype = .u8, .rank = 3, .shape = .{ pool, n, k / 2, 1, 1 }, .bytes = std.mem.sliceAsBytes(w_words) },
        .scale = .{ .dtype = .f8_e4m3, .rank = 3, .shape = .{ pool, n, k / 16, 1, 1 }, .bytes = s_bytes },
        .global = &global,
    };
    const deq64 = try a.alloc(f64, pool * n * k);
    defer a.free(deq64);
    try nvfp4.reference(host, deq64);

    // Power-of-two global scales keep every one-hot x[kk] = 1.0 dequantized element exact in f32 -> bf16.
    var x: [k]u16 = @splat(0);
    var out: [n]u16 = undefined;
    for (0..pool) |e| {
        const ids = [_]u32{@intCast(e)};
        for (0..k) |kk| {
            x[kk] = abi.narrowBf16(1.0);
            defer x[kk] = 0;
            try abi.reference(
                &x,
                w_words,
                s_halfs,
                &global,
                &ids,
                null,
                &out,
                .{
                    .slots = 1,
                    .n = n,
                    .k = k,
                    .flags = abi.flag_use_gs_buf,
                    .w_stride_words = n * (k / 8),
                    .s_stride_halfs = n * (k / 32),
                },
                .{ .pool_slots = pool },
            );
            for (0..n) |col| {
                const want_f32: f32 = @floatCast(deq64[(e * n + col) * k + kk]);
                // Adding into `total = +0.0` canonicalizes `-0.0` to `+0.0` under IEEE-754 RNE.
                try t.expectEqual(abi.narrowBf16(want_f32 + 0.0), out[col]);
            }
        }
    }
}
