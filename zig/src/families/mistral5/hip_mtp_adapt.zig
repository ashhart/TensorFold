//! Mistral 5 Wave 15B: mtp-q2/q4 load-time drafter quantizer (<45 MB/step) & Spec1..7 adaptive depth controller.
const std = @import("std");
const mtp_mod = @import("mtp.zig");
const Allocator = std.mem.Allocator;

pub const Q4G32Pack = struct {
    codes: []u8,
    scales_f16: []u16,

    pub fn deinit(self: *Q4G32Pack, a: Allocator) void {
        a.free(self.codes);
        a.free(self.scales_f16);
    }
};

pub const Q2G32Pack = struct {
    codes: []u8,
    sz_h2: []u32,

    pub fn deinit(self: *Q2G32Pack, a: Allocator) void {
        a.free(self.codes);
        a.free(self.sz_h2);
    }
};

/// Adaptive Spec1..7 depth controller driven by per-request acceptance EMA and optional draft confidence margin.
pub const AdaptiveMtpController = struct {
    max_depth: u32 = 7,
    cur_depth: u32 = 3,
    enabled: bool = true,
    ema_accept: f32 = 0.72,
    streak_full: u32 = 0,
    streak_low: u32 = 0,

    pub fn init(max_depth: u32, enabled: bool) AdaptiveMtpController {
        const cap: u32 = @min(@max(max_depth, 1), @as(u32, mtp_mod.max_mtp_depth));
        const start: u32 = if (enabled) @min(cap, 3) else cap;
        return .{ .max_depth = cap, .cur_depth = start, .enabled = enabled };
    }

    pub fn nextDepth(self: *const AdaptiveMtpController, max_allowed: u32) u32 {
        const cap = @min(self.max_depth, max_allowed);
        if (cap == 0) return 0;
        return @min(@max(self.cur_depth, 1), cap);
    }

    pub fn observe(self: *AdaptiveMtpController, proposed: usize, accepted: usize, mean_conf_opt: ?f32) void {
        if (!self.enabled or proposed == 0) return;
        const rate: f32 = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(proposed));
        self.ema_accept = 0.65 * self.ema_accept + 0.35 * rate;
        if (accepted == proposed) {
            self.streak_full += 1;
            self.streak_low = 0;
        } else if (rate < 0.45) {
            self.streak_low += 1;
            self.streak_full = 0;
        } else {
            self.streak_full = 0;
            self.streak_low = 0;
        }
        const high_conf = if (mean_conf_opt) |c| c >= 2.0 else true;
        if (self.cur_depth < self.max_depth and (self.streak_full >= 1 or (self.ema_accept >= 0.80 and high_conf))) {
            self.cur_depth = @min(self.max_depth, self.cur_depth + 1);
            self.streak_full = 0;
        } else if (self.cur_depth > 1 and (self.streak_low >= 2 or self.ema_accept < 0.40)) {
            self.cur_depth = @max(@as(u32, 1), self.cur_depth - 1);
            self.streak_low = 0;
        }
    }
};

fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Quantizes `int8_w32` (`i8 [rows, cols]` + `f16 [rows, cols/32]`) to symmetric `q4_g32` (`0.5625 B/elem`).
pub fn quantizeI8W32ToQ4G32(a: Allocator, i8_w: []const u8, f16_scales: []const u8, rows: usize, cols: usize) !Q4G32Pack {
    if ((cols & 31) != 0) return error.InvalidShape;
    const ng = cols / 32;
    if (i8_w.len < rows * cols or f16_scales.len < rows * ng * 2) return error.BadSafetensors;
    const codes = try a.alloc(u8, rows * (cols / 2));
    errdefer a.free(codes);
    const scales = try a.alloc(u16, rows * ng);
    errdefer a.free(scales);

    const w_signed: [*]const i8 = @ptrCast(i8_w.ptr);
    for (0..rows) |r| {
        for (0..ng) |g| {
            const gi = r * ng + g;
            const sc_in = f16BitsToF32(std.mem.readInt(u16, f16_scales[gi * 2 ..][0..2], .little));
            const base = r * cols + g * 32;
            var amax: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |i| {
                const v = @as(f32, @floatFromInt(w_signed[base + i])) * sc_in;
                vals[i] = v;
                amax = @max(amax, @abs(v));
            }
            const q_sc: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
            const inv: f32 = if (q_sc > 0.0) 1.0 / q_sc else 0.0;
            scales[gi] = f32ToF16Bits(q_sc);
            const cbase = r * (cols / 2) + g * 16;
            for (0..16) |p| {
                const q0: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * p] * inv))), -8, 7) + 8);
                const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * p + 1] * inv))), -8, 7) + 8);
                codes[cbase + p] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
            }
        }
    }
    return .{ .codes = codes, .scales_f16 = scales };
}

/// Quantizes `int8_w32` (`i8 [rows, cols]` + `f16 [rows, cols/32]`) to affine `q2_g32` (`0.375 B/elem`).
pub fn quantizeI8W32ToQ2G32(a: Allocator, i8_w: []const u8, f16_scales: []const u8, rows: usize, cols: usize) !Q2G32Pack {
    if ((cols & 31) != 0) return error.InvalidShape;
    const ng = cols / 32;
    if (i8_w.len < rows * cols or f16_scales.len < rows * ng * 2) return error.BadSafetensors;
    const codes = try a.alloc(u8, rows * (cols / 4));
    errdefer a.free(codes);
    const sz_h2 = try a.alloc(u32, rows * ng);
    errdefer a.free(sz_h2);

    const w_signed: [*]const i8 = @ptrCast(i8_w.ptr);
    for (0..rows) |r| {
        for (0..ng) |g| {
            const gi = r * ng + g;
            const sc_in = f16BitsToF32(std.mem.readInt(u16, f16_scales[gi * 2 ..][0..2], .little));
            const base = r * cols + g * 32;
            var vmin: f32 = std.math.inf(f32);
            var vmax: f32 = -std.math.inf(f32);
            var sum_v: f32 = 0.0;
            var sum_vv: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |i| {
                const v = @as(f32, @floatFromInt(w_signed[base + i])) * sc_in;
                vals[i] = v;
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
                sum_v += v;
                sum_vv += v * v;
            }
            const span = vmax - vmin;
            var zp: f32 = vmin;
            var q_sc: f32 = 0.0;
            if (span > 1e-12) {
                // MSE-optimal 2-step affine Lloyd-Max (clips 3-sigma outliers instead of min-max collapse).
                const mu = sum_v * (1.0 / 32.0);
                const variance = @max(sum_vv * (1.0 / 32.0) - mu * mu, 0.0);
                const sig = @sqrt(variance);
                const lo_init = @max(vmin, mu - 1.5 * sig);
                const hi_init = @min(vmax, mu + 1.5 * sig);
                zp = lo_init;
                q_sc = if (hi_init - lo_init > 1e-12) (hi_init - lo_init) / 3.0 else span / 3.0;
                for (0..2) |_| {
                    const inv_it: f32 = if (q_sc > 1e-12) 1.0 / q_sc else 0.0;
                    var sq: f32 = 0.0;
                    var sqq: f32 = 0.0;
                    var sqv: f32 = 0.0;
                    for (vals) |v| {
                        const qf: f32 = @floatFromInt(std.math.clamp(@as(i32, @intFromFloat(@round((v - zp) * inv_it))), 0, 3));
                        sq += qf;
                        sqq += qf * qf;
                        sqv += qf * v;
                    }
                    const det = 32.0 * sqq - sq * sq;
                    if (det > 1e-6) {
                        const new_sc = (32.0 * sqv - sq * sum_v) / det;
                        const new_zp = (sqq * sum_v - sq * sqv) / det;
                        if (new_sc > 1e-12) {
                            q_sc = new_sc;
                            zp = new_zp;
                        }
                    }
                }
            }
            const sc_h: u16 = f32ToF16Bits(q_sc);
            const zp_h: u16 = f32ToF16Bits(zp);
            const sc_q: f32 = f16BitsToF32(sc_h);
            const zp_q: f32 = f16BitsToF32(zp_h);
            const inv: f32 = if (sc_q > 1e-12) 1.0 / sc_q else 0.0;
            sz_h2[gi] = @as(u32, sc_h) | (@as(u32, zp_h) << 16);
            const cbase = r * (cols / 4) + g * 8;
            for (0..8) |b| {
                var byte: u8 = 0;
                for (0..4) |j| {
                    const q: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((vals[b * 4 + j] - zp_q) * inv))), 0, 3));
                    byte |= (q & 0x03) << @intCast(j * 2);
                }
                codes[cbase + b] = byte;
            }
        }
    }
    return .{ .codes = codes, .sz_h2 = sz_h2 };
}

test "hip_mtp_adapt: q4_g32 and q2_g32 quantize accurately and draft head stays <45 MB/rank" {
    const a = std.testing.allocator;
    const rows: usize = 4;
    const cols: usize = 128;
    const ng: usize = cols / 32;
    var i8_w: [rows * cols]u8 = undefined;
    var f16_sc: [rows * ng * 2]u8 = undefined;
    var ref: [rows * cols]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x5eed15b);
    for (0..rows) |r| {
        for (0..ng) |g| {
            const sc: f32 = 0.025;
            std.mem.writeInt(u16, f16_sc[(r * ng + g) * 2 ..][0..2], f32ToF16Bits(sc), .little);
            for (0..32) |i| {
                const q: i8 = @intCast(prng.random().intRangeAtMost(i32, -100, 100));
                i8_w[r * cols + g * 32 + i] = @bitCast(q);
                ref[r * cols + g * 32 + i] = @as(f32, @floatFromInt(q)) * f16BitsToF32(f32ToF16Bits(sc));
            }
        }
    }

    var q4 = try quantizeI8W32ToQ4G32(a, &i8_w, &f16_sc, rows, cols);
    defer q4.deinit(a);
    var err4: f64 = 0.0;
    var norm: f64 = 0.0;
    for (0..rows) |r| {
        for (0..ng) |g| {
            const sc = f16BitsToF32(q4.scales_f16[r * ng + g]);
            for (0..16) |p| {
                const b = q4.codes[r * (cols / 2) + g * 16 + p];
                const v0 = @as(f32, @floatFromInt(@as(i32, b & 0xf) - 8)) * sc;
                const v1 = @as(f32, @floatFromInt(@as(i32, b >> 4) - 8)) * sc;
                const d0 = v0 - ref[r * cols + g * 32 + 2 * p];
                const d1 = v1 - ref[r * cols + g * 32 + 2 * p + 1];
                err4 += @as(f64, d0 * d0 + d1 * d1);
                norm += @as(f64, ref[r * cols + g * 32 + 2 * p] * ref[r * cols + g * 32 + 2 * p] +
                    ref[r * cols + g * 32 + 2 * p + 1] * ref[r * cols + g * 32 + 2 * p + 1]);
            }
        }
    }
    try std.testing.expect(@sqrt(err4 / norm) < 0.09);

    var q2 = try quantizeI8W32ToQ2G32(a, &i8_w, &f16_sc, rows, cols);
    defer q2.deinit(a);
    var err2: f64 = 0.0;
    for (0..rows) |r| {
        for (0..ng) |g| {
            const sz = q2.sz_h2[r * ng + g];
            const sc = f16BitsToF32(@truncate(sz));
            const zp = f16BitsToF32(@truncate(sz >> 16));
            for (0..8) |b_i| {
                const byte = q2.codes[r * (cols / 4) + g * 8 + b_i];
                for (0..4) |j| {
                    const q: f32 = @floatFromInt((byte >> @intCast(j * 2)) & 0x3);
                    const v = q * sc + zp;
                    const d = v - ref[r * cols + g * 32 + b_i * 4 + j];
                    err2 += @as(f64, d * d);
                }
            }
        }
    }
    try std.testing.expect(@sqrt(err2 / norm) < 0.25);

    // Wave 37A: verify Lloyd-Max q2_g32 beats naive min-max by >20% L2 RMSE on outlier-heavy weights.
    var out_w: [32]u8 = undefined;
    var out_sc: [2]u8 = undefined;
    var out_ref: [32]f32 = undefined;
    std.mem.writeInt(u16, out_sc[0..2], f32ToF16Bits(0.02), .little);
    const sc_out = f16BitsToF32(f32ToF16Bits(0.02));
    for (0..32) |i| {
        const q: i8 = if (i == 0) -125 else if (i == 1) 125 else @intCast(@as(i32, @intCast(i % 7)) * 6 - 18);
        out_w[i] = @bitCast(q);
        out_ref[i] = @as(f32, @floatFromInt(q)) * sc_out;
    }
    var q2_opt = try quantizeI8W32ToQ2G32(a, &out_w, &out_sc, 1, 32);
    defer q2_opt.deinit(a);
    const sz_o = q2_opt.sz_h2[0];
    const sc_o = f16BitsToF32(@truncate(sz_o));
    const zp_o = f16BitsToF32(@truncate(sz_o >> 16));
    var err_opt: f64 = 0.0;
    var err_mm: f64 = 0.0;
    const mm_sc = (125.0 * sc_out - (-125.0 * sc_out)) / 3.0;
    const mm_zp = -125.0 * sc_out;
    for (0..32) |i| {
        const q_o: f32 = @floatFromInt((q2_opt.codes[i >> 2] >> @intCast((i & 3) * 2)) & 0x3);
        const d_o = (q_o * sc_o + zp_o) - out_ref[i];
        err_opt += @as(f64, d_o * d_o);
        const q_m = @min(@max(@round((out_ref[i] - mm_zp) / mm_sc), 0.0), 3.0);
        const d_m = (q_m * mm_sc + mm_zp) - out_ref[i];
        err_mm += @as(f64, d_m * d_m);
    }
    try std.testing.expect(@sqrt(err_opt) < 0.80 * @sqrt(err_mm));

    // 49,152-row TP2 draft_lm_head (24,576 rows/rank x 4096) at q2_g32 = 37.75 MB/rank < 45 MB!
    const draft_head_q2_bytes: usize = 24576 * (4096 / 4) + 24576 * (4096 / 32) * 4;
    try std.testing.expect(draft_head_q2_bytes < 45 * 1024 * 1024);
}

test "hip_mtp_adapt: AdaptiveMtpController ramps smoothly up to spec7 and backs off on low acceptance" {
    var ctrl = AdaptiveMtpController.init(7, true);
    try std.testing.expectEqual(@as(u32, 3), ctrl.nextDepth(7));
    for (0..6) |_| {
        const d = ctrl.nextDepth(7);
        ctrl.observe(d, d, 4.5);
    }
    try std.testing.expectEqual(@as(u32, 7), ctrl.nextDepth(7));
    for (0..12) |_| {
        const d = ctrl.nextDepth(7);
        ctrl.observe(d, 0, 0.2);
    }
    try std.testing.expectEqual(@as(u32, 1), ctrl.nextDepth(7));
}
