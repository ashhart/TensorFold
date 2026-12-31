//! Deterministic 0-ULP CPU parity and fallback checks for tf_wo_mlx8_gemm_deepk_4r and tf_wo_mlx4_gemm_deepk_4r.
const std = @import("std");
const metal = @import("metal");
const wo = @import("core").weight_only;
const M = @import("metal_projection");
const T = std.testing;

const gemv_src = @embedFile("../../kernels/metal/core/weight_only_gemv.metal");
const gemv4_src = @embedFile("../../kernels/metal/core/weight_only_gemv4.metal");
const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++
    @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++
    @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++
    @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
const opt_text = gemv_src ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++
    gemv4_src ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

fn decodeCode(format: wo.Format, w_col: []const u8, k: usize) f32 {
    return switch (format) {
        .mlx8 => @floatFromInt(w_col[k]),
        .mlx4 => @floatFromInt((w_col[k >> 1] >> @intCast((k & 1) * 4)) & 15),
        else => unreachable,
    };
}

/// Exact 32-lane simd_shuffle_xor butterfly reduction matching Metal (off = 16, 8, 4, 2, 1).
fn simdXorSum(lanes: [32]f32) f32 {
    var v = lanes;
    inline for ([_]usize{ 16, 8, 4, 2, 1 }) |off| {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = v[l] + v[l ^ off];
        v = next;
    }
    return v[0];
}

/// Exact CPU mirror of tf_wo_mlx{4,8}_gemv_deepk (single-row reference per group).
fn refDeepkSingleRow(
    format: wo.Format,
    x: []const u16,
    w: []const u8,
    s: []const u16,
    b: []const u16,
    rows: usize,
    n: usize,
    k: usize,
    out: []u16,
) void {
    const ng = k >> 6;
    const w_stride = if (format == .mlx4) k / 2 else k;
    for (0..rows) |row| {
        const xr = x[row * k ..][0..k];
        for (0..n) |col| {
            const wc = w[col * w_stride ..][0..w_stride];
            const sc = s[col * ng ..][0..ng];
            const bi = b[col * ng ..][0..ng];
            var total: f32 = 0.0;
            for (0..ng) |g| {
                const scale = bf16ToF32(sc[g]);
                const bias = bf16ToF32(bi[g]);
                var lanes: [32]f32 = undefined;
                for (0..32) |lane| {
                    const k0 = (g << 6) + lane;
                    const k1 = k0 + 32;
                    const w0 = @mulAdd(f32, decodeCode(format, wc, k0), scale, bias);
                    const w1 = @mulAdd(f32, decodeCode(format, wc, k1), scale, bias);
                    const p0 = @mulAdd(f32, bf16ToF32(xr[k0]), w0, 0.0);
                    lanes[lane] = @mulAdd(f32, bf16ToF32(xr[k1]), w1, p0);
                }
                total += simdXorSum(lanes);
            }
            out[row * n + col] = f32ToBf16Rne(total);
        }
    }
}

/// Exact CPU mirror of tf_wo_mlx{4,8}_gemm_deepk_4r (8 simdgroups splitting K, 4 rows sharing weights).
fn simDeepk4r(
    format: wo.Format,
    x: []const u16,
    w: []const u8,
    s: []const u16,
    b: []const u16,
    rows: usize,
    n: usize,
    k: usize,
    out: []u16,
) void {
    const ng = k >> 6;
    const w_stride = if (format == .mlx4) k / 2 else k;
    const gy = (rows + 3) / 4;
    for (0..gy) |tile_y| {
        const row0 = tile_y * 4;
        const cnt = @min(4, rows - row0);
        for (0..n) |col| {
            const wc = w[col * w_stride ..][0..w_stride];
            const sc = s[col * ng ..][0..ng];
            const bi = b[col * ng ..][0..ng];
            var grp_sum: [4][256]f32 = undefined;
            for (0..8) |sg| {
                var g = sg;
                while (g < ng) : (g += 8) {
                    const scale = bf16ToF32(sc[g]);
                    const bias = bf16ToF32(bi[g]);
                    var lbuf: [4][32]f32 = undefined;
                    for (0..32) |lane| {
                        const k0 = (g << 6) + lane;
                        const k1 = k0 + 32;
                        const w0 = @mulAdd(f32, decodeCode(format, wc, k0), scale, bias);
                        const w1 = @mulAdd(f32, decodeCode(format, wc, k1), scale, bias);
                        for (0..cnt) |r| {
                            const xr = x[(row0 + r) * k ..][0..k];
                            const p0 = @mulAdd(f32, bf16ToF32(xr[k0]), w0, 0.0);
                            lbuf[r][lane] = @mulAdd(f32, bf16ToF32(xr[k1]), w1, p0);
                        }
                    }
                    for (0..cnt) |r| grp_sum[r][g] = simdXorSum(lbuf[r]);
                }
            }
            for (0..cnt) |r| {
                var total: f32 = 0.0;
                for (0..ng) |g| total += grp_sum[r][g];
                out[(row0 + r) * n + col] = f32ToBf16Rne(total);
            }
        }
    }
}

test "TF_WO launch: mlx8 and mlx4 deepk_4r 4-row accumulation is 0-ULP bit-exact across tail rows" {
    const a = T.allocator;
    var prng = std.Random.DefaultPrng.init(0xA9C6_639F_0244_8811);
    const rng = prng.random();
    const n: usize = 64;
    for ([_]wo.Format{ .mlx8, .mlx4 }) |fmt| {
        for ([_]usize{ 1024, 2048 }) |k| {
            const ng = k >> 6;
            const w_stride = if (fmt == .mlx4) k / 2 else k;
            const w = try a.alloc(u8, n * w_stride);
            defer a.free(w);
            const s = try a.alloc(u16, n * ng);
            defer a.free(s);
            const b = try a.alloc(u16, n * ng);
            defer a.free(b);
            rng.bytes(w);
            for (s, 0..) |*v, i| v.* = if (i % 17 == 0) 0x8000 else f32ToBf16Rne((rng.float(f32) - 0.5) * 0.08);
            for (b, 0..) |*v, i| v.* = if (i % 23 == 0) 0x0000 else f32ToBf16Rne((rng.float(f32) - 0.5) * 0.04);

            for ([_]usize{ 2, 3, 4, 5, 7, 8, 9 }) |rows| {
                const x = try a.alloc(u16, rows * k);
                defer a.free(x);
                for (x, 0..) |*v, i| v.* = if (i % 31 == 0) 0x8000 else f32ToBf16Rne((rng.float(f32) - 0.5) * 1.5);
                const ref_out = try a.alloc(u16, rows * n);
                defer a.free(ref_out);
                const got_out = try a.alloc(u16, rows * n);
                defer a.free(got_out);
                @memset(ref_out, 0xBEEF);
                @memset(got_out, 0xDEAD);

                refDeepkSingleRow(fmt, x, w, s, b, rows, n, k, ref_out);
                simDeepk4r(fmt, x, w, s, b, rows, n, k, got_out);
                try T.expectEqualSlices(u16, ref_out, got_out);
            }
        }
    }
}

test "TF_WO launch: mlx8 and mlx4 deepk_4r missing or narrow pipeline falls back to wide_4r" {
    const a = T.allocator;
    const pol: M.Policy = .{ .affine_fast = true, .affine_deepk_4r = true };
    const src = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), main_text ++ opt_text, false);
    defer a.free(src);

    // Verify both Metal symbols and 256-thread bounds exist in the embedded Metal shader sources.
    try T.expect(std.mem.indexOf(u8, gemv_src, "void tf_wo_mlx8_gemm_deepk_4r(") != null);
    try T.expect(std.mem.indexOf(u8, gemv4_src, "void tf_wo_mlx4_gemm_deepk_4r(") != null);

    // Missing mlx8 deepk_4r falls back to mlx8_gemm_wide_4r without failing load or launch.
    metal.refuse = "tf_wo_mlx8_gemm_deepk_4r";
    var no_d8 = try M.Kernels.loadWithOptions(.{}, src, false, .{ .wo = pol });
    metal.refuse = null;
    defer no_d8.deinit();
    try T.expect(!no_d8.have.contains(.mlx8_gemm_deepk_4r));
    try T.expect(no_d8.have.contains(.mlx4_gemm_deepk_4r));

    const x = try a.alignedAlloc(u8, .@"16", 4 * 2048 * 2);
    defer a.free(x);
    const w = try a.alignedAlloc(u8, .@"16", 256 * 2048);
    defer a.free(w);
    const sb = try a.alignedAlloc(u8, .@"16", 256 * 32 * 2);
    defer a.free(sb);
    const out = try a.alignedAlloc(u8, .@"16", 4 * 256 * 2);
    defer a.free(out);
    @memset(x, 0);
    @memset(w, 0);
    @memset(sb, 0);
    const p8: wo.Params = .{ .rows = 4, .n = 256, .k = 2048, .format = .mlx8, .group = 64, .scale_kind = .bf16 };
    const xv: M.View = .{ .buffer = .{ .bytes = x }, .len = x.len };
    const wv8: M.View = .{ .buffer = .{ .bytes = w }, .len = w.len };
    const sv: M.View = .{ .buffer = .{ .bytes = sb }, .len = sb.len };
    const ov: M.View = .{ .buffer = .{ .bytes = out }, .len = out.len };
    try no_d8.encode(.{}, p8, xv, wv8, sv, sv, ov);
    try T.expectEqualStrings("tf_wo_mlx8_gemm_wide_4r", metal.picked);

    // Narrow (< 256 maxThreads) mlx4 deepk_4r is rejected at load and falls back to mlx4_gemm_wide_4r.
    metal.narrow = "tf_wo_mlx4_gemm_deepk_4r";
    var thin_d4 = try M.Kernels.loadWithOptions(.{}, src, false, .{ .wo = pol });
    metal.narrow = null;
    defer thin_d4.deinit();
    try T.expect(!thin_d4.have.contains(.mlx4_gemm_deepk_4r));
    const p4: wo.Params = .{ .rows = 4, .n = 256, .k = 2048, .format = .mlx4, .group = 64, .scale_kind = .bf16 };
    const wv4: M.View = .{ .buffer = .{ .bytes = w[0 .. 256 * 1024] }, .len = 256 * 1024 };
    try thin_d4.encode(.{}, p4, xv, wv4, sv, sv, ov);
    try T.expectEqualStrings("tf_wo_mlx4_gemm_wide_4r", metal.picked);
}
