//! Fused BF16 MTP routed experts (experts.gate_up_proj + experts.down_proj) quantized at load to NVFP4 (cc 11.0 default,
//! TF_THOR_MTP_NVFP4=0: block-128 FP8) for 100% target-lossless drafting on Thor tcgen05 W4A16 expert kernels.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const experts = @import("cuda_modelopt_experts.zig");
const fp8_load = @import("cuda_fp8_experts_load.zig");
const fx = cuda.experts.Fp8Experts;
const nx = cuda.experts.Nvfp4Experts;

const blk = fx.block;

/// Round finite f32 to nearest E2M1 nibble (ties to even), saturating at +-6.
pub fn f32ToE2m1(x: f32) u8 {
    if (!std.math.isFinite(x)) return if (std.math.isNan(x)) 0 else if (x < 0) 0xF else 0x7;
    const sign: u8 = if (x < 0) 8 else 0;
    const a = @abs(x);
    const mag: u8 = if (a <= 0.25) 0 else if (a < 0.75) 1 else if (a <= 1.25) 2 else if (a < 1.75) 3 else if (a <= 2.5) 4 else if (a < 3.5) 5 else if (a <= 5.0) 6 else 7;
    return if (mag == 0) 0 else sign | mag;
}

/// Quantize one BF16 [n, k] matrix (k % 16 == 0) to NVFP4 (e2m1 nibbles [n, k/2], e4m3 scales [n, k/16], f32 global).
pub fn quantizeNvfp4(src_bf16: []const u8, n: usize, k: usize, codes: []u8, scales: []u8) f32 {
    const kg = k / 16;
    std.debug.assert(k % 16 == 0 and src_bf16.len == n * k * 2 and codes.len == n * (k / 2) and scales.len == n * kg);
    var max_abs: f32 = 0;
    for (0..n * k) |i| {
        const a = @abs(bf16ToF32(src_bf16, i));
        if (a > max_abs) max_abs = a;
    }
    const global: f32 = if (max_abs > 0) max_abs / (448.0 * 6.0) else 1.0;
    const inv_global6: f32 = if (max_abs > 0) 1.0 / (6.0 * global) else 0.0;
    for (0..n) |r| for (0..kg) |g| {
        const base = r * k + g * 16;
        var vals: [16]f32 = undefined;
        var gmax: f32 = 0;
        for (0..16) |j| {
            const v = bf16ToF32(src_bf16, base + j);
            vals[j] = v;
            const a = @abs(v);
            if (a > gmax) gmax = a;
        }
        const dst = codes[r * (k / 2) + g * 8 ..][0..8];
        if (gmax == 0) {
            scales[r * kg + g] = 0;
            @memset(dst, 0);
            continue;
        }
        const sb = f32ToE4m3(gmax * inv_global6);
        scales[r * kg + g] = sb;
        const eff: f32 = @as(f32, @floatCast(core.quant.fp8.e4m3(sb))) * global;
        const inv: f32 = if (eff > 0) 1.0 / eff else 0.0;
        for (0..8) |j| dst[j] = f32ToE2m1(vals[2 * j] * inv) | (f32ToE2m1(vals[2 * j + 1] * inv) << 4);
    };
    return global;
}

pub fn nvfp4Enabled(cap: u32, raw: ?[]const u8) bool {
    if (raw) |s| return !std.mem.eql(u8, s, "0");
    return cap == 110;
}

/// Round finite f32 to nearest FP8 E4M3 code (ties to even), saturating at +-448 (never produces 0x7f/0xff NaN).
pub fn f32ToE4m3(x: f32) u8 {
    if (std.math.isNan(x)) return 0;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a = @abs(x);
    if (a == 0) return sign;
    if (a >= 448.0) return sign | 0x7e;
    const u: u32 = @bitCast(a);
    const exp_unbiased: i32 = @as(i32, @intCast((u >> 23) & 0xff)) - 127;
    if (exp_unbiased >= -6) {
        const mant24: u32 = (1 << 23) | (u & 0x7fffff);
        const q: u32 = (mant24 >> 20) & 7;
        const rem: u32 = mant24 & ((1 << 20) - 1);
        const half: u32 = 1 << 19;
        var code: u32 = (@as(u32, @intCast(exp_unbiased + 7)) << 3) | q;
        if (rem > half or (rem == half and (q & 1) == 1)) code += 1;
        if (code > 0x7e) code = 0x7e;
        return sign | @as(u8, @intCast(code));
    }
    const scaled = a * 512.0;
    const m_floor: u32 = @intFromFloat(@floor(scaled));
    const frac = scaled - @as(f32, @floatFromInt(m_floor));
    const m = m_floor + @as(u32, @intFromBool(frac > 0.5 or (frac == 0.5 and (m_floor & 1) == 1)));
    return sign | @as(u8, @intCast(m));
}

fn bf16ToF32(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
}

/// Quantize one BF16 [n, k] matrix (n, k multiples of 128) into block-128 E4M3 codes [n, k] and f32 scale_inv [n/128, k/128].
pub fn quantizeBlock128(src_bf16: []const u8, n: usize, k: usize, codes: []u8, scale_inv: []f32) void {
    const nb = n / blk;
    const kb = k / blk;
    std.debug.assert(n % blk == 0 and k % blk == 0 and src_bf16.len == n * k * 2 and codes.len == n * k and scale_inv.len == nb * kb);
    for (0..nb) |rb| for (0..kb) |cb| {
        var max_abs: f32 = 0;
        for (0..blk) |dr| {
            const row_off = (rb * blk + dr) * k + cb * blk;
            for (0..blk) |dc| {
                const v = @abs(bf16ToF32(src_bf16, row_off + dc));
                if (v > max_abs) max_abs = v;
            }
        }
        const sc: f32 = if (max_abs > 0) max_abs / 448.0 else 1.0;
        const inv: f32 = if (max_abs > 0) 448.0 / max_abs else 0.0;
        scale_inv[rb * kb + cb] = sc;
        for (0..blk) |dr| {
            const row_off = (rb * blk + dr) * k + cb * blk;
            for (0..blk) |dc| {
                codes[row_off + dc] = f32ToE4m3(bf16ToF32(src_bf16, row_off + dc) * inv);
            }
        }
    };
}

const Work = struct {
    gu_bytes: []const u8,
    dn_bytes: []const u8,
    up_words: []u32,
    down_words: []u32,
    up_scale: []f32,
    down_scale: []f32,
    dims: usize,
    width: usize,
    one: fp8_load.Shape,
    lo: usize,
    hi: usize,
    failed: ?anyerror = null,

    fn run(w: *Work) void {
        w.exec() catch |e| {
            w.failed = e;
        };
    }

    fn exec(w: *Work) !void {
        const alloc = std.heap.page_allocator;
        const mat_elems = w.dims * w.width;
        const g_codes = try alloc.alloc(u8, mat_elems);
        defer alloc.free(g_codes);
        const u_codes = try alloc.alloc(u8, mat_elems);
        defer alloc.free(u_codes);
        const d_codes = try alloc.alloc(u8, mat_elems);
        defer alloc.free(d_codes);
        const half_scale = w.one.up_scale / 2;
        const gu_stride = 2 * mat_elems * 2;
        const dn_stride = mat_elems * 2;
        for (w.lo..w.hi) |e| {
            const gate_bf16 = w.gu_bytes[e * gu_stride ..][0 .. mat_elems * 2];
            const up_bf16 = w.gu_bytes[e * gu_stride + mat_elems * 2 ..][0 .. mat_elems * 2];
            const dn_bf16 = w.dn_bytes[e * dn_stride ..][0 .. mat_elems * 2];
            const us = w.up_scale[e * w.one.up_scale ..][0..w.one.up_scale];
            const ds = w.down_scale[e * w.one.down_scale ..][0..w.one.down_scale];
            quantizeBlock128(gate_bf16, w.width, w.dims, g_codes, us[0..half_scale]);
            quantizeBlock128(up_bf16, w.width, w.dims, u_codes, us[half_scale..]);
            quantizeBlock128(dn_bf16, w.dims, w.width, d_codes, ds);
            try fx.packGateUp(alloc, w.up_words[e * w.one.up ..][0..w.one.up], g_codes, u_codes, w.width, w.dims);
            fx.packOne(w.down_words[e * w.one.down ..][0..w.one.down], d_codes, w.dims, w.width);
        }
    }
};

const WorkNvfp4 = struct {
    gu_bytes: []const u8,
    dn_bytes: []const u8,
    up_words: []u32,
    down_words: []u32,
    up_globals: []f32,
    down_globals: []f32,
    dims: usize,
    width: usize,
    up_w: usize,
    down_w: usize,
    lo: usize,
    hi: usize,
    failed: ?anyerror = null,

    fn run(w: *WorkNvfp4) void {
        w.exec() catch |e| {
            w.failed = e;
        };
    }

    fn exec(w: *WorkNvfp4) !void {
        const alloc = std.heap.page_allocator;
        const elems = w.dims * w.width;
        const g_codes = try alloc.alloc(u8, elems / 2);
        defer alloc.free(g_codes);
        const u_codes = try alloc.alloc(u8, elems / 2);
        defer alloc.free(u_codes);
        const d_codes = try alloc.alloc(u8, elems / 2);
        defer alloc.free(d_codes);
        const g_scales = try alloc.alloc(u8, elems / 16);
        defer alloc.free(g_scales);
        const u_scales = try alloc.alloc(u8, elems / 16);
        defer alloc.free(u_scales);
        const d_scales = try alloc.alloc(u8, elems / 16);
        defer alloc.free(d_scales);
        const gu_stride = 2 * elems * 2;
        const dn_stride = elems * 2;
        for (w.lo..w.hi) |e| {
            const gate_bf16 = w.gu_bytes[e * gu_stride ..][0 .. elems * 2];
            const up_bf16 = w.gu_bytes[e * gu_stride + elems * 2 ..][0 .. elems * 2];
            const dn_bf16 = w.dn_bytes[e * dn_stride ..][0 .. elems * 2];
            w.up_globals[e * 2] = quantizeNvfp4(gate_bf16, w.width, w.dims, g_codes, g_scales);
            w.up_globals[e * 2 + 1] = quantizeNvfp4(up_bf16, w.width, w.dims, u_codes, u_scales);
            w.down_globals[e] = quantizeNvfp4(dn_bf16, w.dims, w.width, d_codes, d_scales);
            nx.packGateUp(w.up_words[e * w.up_w ..][0..w.up_w], .{ g_codes, g_scales }, .{ u_codes, u_scales }, w.width, w.dims);
            nx.packOne(w.down_words[e * w.down_w ..][0..w.down_w], d_codes, d_scales, w.dims, w.width);
        }
    }
};

fn loadNvfp4(a: std.mem.Allocator, d: *const cuda.Driver, gu_bytes: []const u8, dn_bytes: []const u8, dims: usize, width: usize, count: usize) !experts.Owned {
    const up_bytes = try experts.packedBytes(width, dims, 2);
    const down_bytes = try experts.packedBytes(dims, width, 1);
    const up_w = up_bytes / 4;
    const down_w = down_bytes / 4;
    const up_words = try a.alloc(u32, std.math.mul(usize, count, up_w) catch return error.UnexpectedTensor);
    defer a.free(up_words);
    const down_words = try a.alloc(u32, std.math.mul(usize, count, down_w) catch return error.UnexpectedTensor);
    defer a.free(down_words);
    const up_globals = try a.alloc(f32, std.math.mul(usize, count, 2) catch return error.UnexpectedTensor);
    defer a.free(up_globals);
    const down_globals = try a.alloc(f32, count);
    defer a.free(down_globals);
    const n_threads: usize = @min(@as(usize, 8), count);
    const per = (count + n_threads - 1) / n_threads;
    var works: [8]WorkNvfp4 = undefined;
    var handles: [8]?std.Thread = @splat(null);
    for (0..n_threads) |t| {
        works[t] = .{
            .gu_bytes = gu_bytes,
            .dn_bytes = dn_bytes,
            .up_words = up_words,
            .down_words = down_words,
            .up_globals = up_globals,
            .down_globals = down_globals,
            .dims = dims,
            .width = width,
            .up_w = up_w,
            .down_w = down_w,
            .lo = @min(count, t * per),
            .hi = @min(count, (t + 1) * per),
        };
        handles[t] = std.Thread.spawn(.{}, WorkNvfp4.run, .{&works[t]}) catch blk_sp: {
            works[t].run();
            break :blk_sp null;
        };
    }
    for (handles[0..n_threads]) |h| if (h) |th| th.join();
    for (works[0..n_threads]) |w| if (w.failed) |err| return err;
    std.log.info("flashnext(thor) mtp: quantized {d} BF16 fused experts ({d}x{d}) to NVFP4 gs=16 for target-lossless drafting (TF_THOR_MTP_NVFP4=0: fp8)", .{ count, width, dims });
    var up = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_words));
    errdefer up.free();
    var down = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_words));
    errdefer down.free();
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_globals));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_globals));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = count, .format = .nvfp4 };
}

/// Load fused BF16 `experts.gate_up_proj` [E, 2*width, dims] and `experts.down_proj` [E, dims, width] as NVFP4 (cc 11.0) or FP8.
pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, world: usize, dims: usize, width: usize, count: usize) !experts.Owned {
    defer store.release();
    if (world != 1) return error.UnevenExpertSplit;
    if (count == 0 or dims == 0 or width == 0 or dims % 32 != 0 or width % 32 != 0) return error.UnexpectedTensor;
    var buf: [512]u8 = undefined;
    const gu = try store.hold(try std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}));
    const dn = try store.hold(try std.fmt.bufPrint(&buf, "{s}.experts.down_proj", .{prefix}));
    if (!gu.is(.bf16, &.{ count, 2 * width, dims }) or !dn.is(.bf16, &.{ count, dims, width })) return error.UnexpectedTensor;
    const cap = d.currentCapability() catch 0;
    const raw = if (std.c.getenv("TF_THOR_MTP_NVFP4")) |v| std.mem.span(v) else null;
    if (nvfp4Enabled(cap, raw)) return loadNvfp4(a, d, gu.bytes, dn.bytes, dims, width, count);
    const one = try fp8_load.Shape.of(dims, width);
    const up_total_words = std.math.mul(usize, count, one.up) catch return error.UnexpectedTensor;
    const down_total_words = std.math.mul(usize, count, one.down) catch return error.UnexpectedTensor;
    const up_words = try a.alloc(u32, up_total_words);
    defer a.free(up_words);
    const down_words = try a.alloc(u32, down_total_words);
    defer a.free(down_words);
    const up_scale = try a.alloc(f32, count * one.up_scale);
    defer a.free(up_scale);
    const down_scale = try a.alloc(f32, count * one.down_scale);
    defer a.free(down_scale);
    const n_threads: usize = @min(@as(usize, 8), count);
    const per = (count + n_threads - 1) / n_threads;
    var works: [8]Work = undefined;
    var handles: [8]?std.Thread = @splat(null);
    for (0..n_threads) |t| {
        works[t] = .{
            .gu_bytes = gu.bytes,
            .dn_bytes = dn.bytes,
            .up_words = up_words,
            .down_words = down_words,
            .up_scale = up_scale,
            .down_scale = down_scale,
            .dims = dims,
            .width = width,
            .one = one,
            .lo = @min(count, t * per),
            .hi = @min(count, (t + 1) * per),
        };
        handles[t] = std.Thread.spawn(.{}, Work.run, .{&works[t]}) catch blk_sp: {
            works[t].run();
            break :blk_sp null;
        };
    }
    for (handles[0..n_threads]) |h| if (h) |th| th.join();
    for (works[0..n_threads]) |w| if (w.failed) |err| return err;
    std.log.info("flashnext mtp: quantized {d} BF16 fused experts ({d}x{d}) to block-128 FP8 for drafting", .{ count, width, dims });
    var up = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_words));
    errdefer up.free();
    var down = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_words));
    errdefer down.free();
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_scale));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = count, .format = .fp8g };
}

test "f32ToE4m3 round-trips every finite e4m3 code and matches core.quant.fp8.toE4m3" {
    const fp8 = core.quant.fp8;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if (b & 0x7f == 0x7f) continue;
        const v: f32 = @floatCast(fp8.e4m3(b));
        const got = f32ToE4m3(v);
        try std.testing.expectEqual(fp8.e4m3(b), fp8.e4m3(got));
    }
    try std.testing.expectEqual(@as(f64, 1.0), fp8.e4m3(f32ToE4m3(1.0625)));
    try std.testing.expectEqual(@as(f64, 1.25), fp8.e4m3(f32ToE4m3(1.1875)));
    try std.testing.expectEqual(@as(f64, -448.0), fp8.e4m3(f32ToE4m3(-1e6)));
    try std.testing.expectEqual(@as(u8, 0), f32ToE4m3(std.math.nan(f32)));
}

test "quantizeBlock128 matches block-FP8 reference within e4m3 precision" {
    const gpa = std.testing.allocator;
    const n = 128;
    const k = 128;
    const src = try gpa.alloc(u16, n * k);
    defer gpa.free(src);
    var prng = std.Random.DefaultPrng.init(42);
    for (src) |*x| {
        const f: f32 = (@as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000)))) * 0.0025;
        x.* = core.bf16_round.bits(f);
    }
    const codes = try gpa.alloc(u8, n * k);
    defer gpa.free(codes);
    var sc: [1]f32 = undefined;
    quantizeBlock128(std.mem.sliceAsBytes(src), n, k, codes, &sc);
    const ref = try gpa.alloc(f64, n * k);
    defer gpa.free(ref);
    try core.quant.fp8.reference(.{
        .weight = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = codes },
        .scale_inv = .{ .dtype = .f32, .rank = 2, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&sc) },
    }, ref);
    var max_rel: f64 = 0;
    for (src, ref) |b, r| {
        const orig: f64 = @as(f32, @bitCast(@as(u32, b) << 16));
        if (@abs(orig) > 0.1) max_rel = @max(max_rel, @abs(orig - r) / @abs(orig));
    }
    try std.testing.expect(max_rel < 0.07);
}

test "f32ToE2m1 and quantizeNvfp4 match FP64 nvfp4.reference within E2M1 accuracy" {
    const nv = core.quant.nvfp4;
    for (0..16) |nib| {
        if (nib == 8) continue; // -0 canonicalizes to +0
        const v: f32 = @floatCast(nv.e2m1(@intCast(nib)));
        try std.testing.expectEqual(@as(u8, @intCast(nib)), f32ToE2m1(v));
    }
    try std.testing.expectEqual(@as(u8, 0), f32ToE2m1(0.25)); // ties to even
    try std.testing.expectEqual(@as(u8, 2), f32ToE2m1(0.75));
    try std.testing.expectEqual(@as(u8, 2), f32ToE2m1(1.25));
    try std.testing.expectEqual(@as(u8, 6), f32ToE2m1(5.0));
    try std.testing.expectEqual(@as(u8, 0xF), f32ToE2m1(-9.0));

    const gpa = std.testing.allocator;
    const n: usize = 64;
    const k: usize = 64;
    const src = try gpa.alloc(u16, n * k);
    defer gpa.free(src);
    var prng = std.Random.DefaultPrng.init(20261204);
    for (src, 0..) |*x, i| {
        const f: f32 = if (i / 16 == 3) 0.0 else @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000))) * 0.002;
        x.* = core.bf16_round.bits(f);
    }
    const codes = try gpa.alloc(u8, n * (k / 2));
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 16));
    defer gpa.free(scales);
    const g = [_]f32{quantizeNvfp4(std.mem.sliceAsBytes(src), n, k, codes, scales)};
    const ref = try gpa.alloc(f64, n * k);
    defer gpa.free(ref);
    try nv.reference(.{
        .weight = .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / 16, 1, 1, 1 }, .bytes = scales },
        .global = &g,
    }, ref);
    var sq_err: f64 = 0;
    var sq_ref: f64 = 0;
    for (src, ref) |b, r| {
        const orig: f64 = @as(f32, @bitCast(@as(u32, b) << 16));
        sq_err += (orig - r) * (orig - r);
        sq_ref += orig * orig;
    }
    try std.testing.expect(@sqrt(sq_err / sq_ref) < 0.14);
    try std.testing.expect(nvfp4Enabled(110, null));
    try std.testing.expect(!nvfp4Enabled(121, null));
    try std.testing.expect(!nvfp4Enabled(110, "0"));
    try std.testing.expect(nvfp4Enabled(121, "1"));
}
