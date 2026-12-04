//! Group-32 8-bit pre-dequantized MLX affine launchers (bit-exact across gemv, split, and prefill).
const std = @import("std");
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const qlinear = @import("qlinear.zig");

pub const gemv_smem: u32 = 19968;
pub const split_smem: u32 = 13312;
pub const prefill_smem: u32 = 38400;
pub const prefill_fold_smem: u32 = 26112;

fn int(x: usize) c_int {
    return @intCast(x);
}

fn u(x: usize) u32 {
    return @intCast(x);
}

/// MLX 8-bit group-32 words (n, k / 4) on the device into group-32 8-bit tiles [npad/64][k/32][8][32][2] at `w`.
pub fn packWords(a: *const qlinear.AffineNKernels, s: Stream, words: u64, n: usize, k: usize, w: u64) !void {
    if (k == 0 or k % 32 != 0) return error.UnsupportedShape;
    const kg = k / 32;
    const npad = (n + 127) / 128 * 128;
    const total: u64 = @as(u64, npad / 64) * kg * 512;
    var g: launch_.Args = .{};
    g.add(words);
    for ([_]usize{ 8, n, k / 4, kg }) |v| g.add(int(v));
    g.add(w);
    g.add(@as(c_longlong, @intCast(total)));
    try launch_.launch(a.pack8_g32_fn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &g);
}

/// K slices matching qmmf.splitK when k is a multiple of 64 (so native g32 matches BF16 qmmf bit-for-bit).
pub fn splitK(n: usize, k: usize) usize {
    return if (k % 64 == 0) qlinear.splitK(n, k) else qlinear.splitKGroup(n, k, 32);
}

/// Group-32 8-bit decode over `rows` into contiguous row-major `out` [rows, q.n] (stride q.n); bit-exact with `prompt`.
pub fn decode(a: *const qlinear.AffineNKernels, s: Stream, x: u64, ldx: usize, q: qlinear.AffineN, out: u64, rows: usize, f32_out: bool) !void {
    if (q.bits != 8 or q.group != 32 or q.n == 0 or q.k == 0 or q.k % 32 != 0) return error.UnsupportedShape;
    if (rows == 0) return;
    const fi: usize = @intFromBool(f32_out);
    const actual_ldx = if (ldx == 0) q.k else ldx;
    const sk = splitK(q.n, q.k);
    const tiles = (q.n + 63) / 64;
    const row_tiles = (rows + 15) / 16;
    const part: qlinear.GemvPart = .{ .w = q.w, .scales = q.s, .biases = q.b, .out = out, .n = int(q.n), .npad = int(q.npad), .sk = int(sk), .tiles = int(tiles) };
    if (sk > 1 and tiles * row_tiles < a.sms) if (a.split) |sp| {
        if (tiles * row_tiles <= qlinear.Split.tiles_max and tiles * sk * row_tiles * 16 * 64 * 4 <= sp.work.len) {
            var g: launch_.Args = .{};
            g.add(x);
            g.add(part);
            for ([_]usize{ rows, q.k, actual_ldx }) |v| g.add(int(v));
            g.add(sp.work.ptr);
            g.add(sp.tickets.ptr);
            return launch_.launch(a.g32_split_fns[fi], .{ .grid = .{ .x = u(tiles * sk), .y = u(row_tiles) }, .block = .{ .x = 128 }, .shared = split_smem }, s, &g);
        }
        if (tiles <= qlinear.Split.tiles_max and tiles * sk * 16 * 64 * 4 <= sp.work.len) {
            const elem_bytes: usize = if (f32_out) 4 else 2;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 16) {
                const chunk = @min(16, rows - r0);
                var sub = part;
                sub.out = out + r0 * q.n * elem_bytes;
                var g: launch_.Args = .{};
                g.add(x + r0 * actual_ldx * 2);
                g.add(sub);
                for ([_]usize{ chunk, q.k, actual_ldx }) |v| g.add(int(v));
                g.add(sp.work.ptr);
                g.add(sp.tickets.ptr);
                try launch_.launch(a.g32_split_fns[fi], .{ .grid = .{ .x = u(tiles * sk) }, .block = .{ .x = 128 }, .shared = split_smem }, s, &g);
            }
            return;
        }
    };
    var g: launch_.Args = .{};
    g.add(x);
    g.add(part);
    for ([_]usize{ rows, q.k, actual_ldx }) |v| g.add(int(v));
    const cfg: launch_.Config = .{ .grid = .{ .x = u(@min(tiles, a.g32_gemv_blocks[fi])), .y = u(row_tiles) }, .block = .{ .x = 128 }, .shared = gemv_smem, .pdl = a.pdl };
    try launch_.launch(a.g32_gemv_fns[fi], cfg, s, &g);
}

/// Group-32 8-bit prompt GEMM into contiguous row-major `out` [rows, q.n] (stride q.n); bit-exact with `decode`.
pub fn prompt(a: *const qlinear.AffineNKernels, s: Stream, x: u64, ldx: usize, q: qlinear.AffineN, out: u64, rows: usize, f32_out: bool) !void {
    if (q.bits != 8 or q.group != 32 or q.n == 0 or q.k == 0 or q.k % 32 != 0) return error.UnsupportedShape;
    if (rows == 0) return;
    const fi: usize = @intFromBool(f32_out);
    const actual_ldx = if (ldx == 0) q.k else ldx;
    const sk = splitK(q.n, q.k);
    const bm: usize = if (sk > 1) 64 else 128;
    const rows_t = (rows + bm - 1) / bm;
    const band = (12 << 20) / (bm * q.k * 2);
    const group = @max(1, @min(rows_t, band));
    var g: launch_.Args = .{};
    for ([_]u64{ x, q.w, q.s, q.b, out }) |v| g.add(v);
    for ([_]usize{ rows, q.n, q.k, q.npad, actual_ldx, group }) |v| g.add(int(v));
    if (sk > 1) g.add(int(sk));
    const grid = rows_t * ((q.n + 127) / 128);
    const f = if (sk > 1) a.g32_prefill_fold_fns[fi] else a.g32_prefill_fns[fi];
    const shared: u32 = if (sk > 1) prefill_fold_smem else prefill_smem;
    try launch_.launch(f, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = 256 }, .shared = shared }, s, &g);
}

/// Group-32 8-bit matmul over any `rows`: decode/split below 64 rows, prompt GEMM from 64 rows (bit-identical).
pub fn matmul(a: *const qlinear.AffineNKernels, s: Stream, x: u64, ldx: usize, q: qlinear.AffineN, out: u64, rows: usize, f32_out: bool) !void {
    if (rows >= 64) return prompt(a, s, x, ldx, q, out, rows, f32_out);
    return decode(a, s, x, ldx, q, out, rows, f32_out);
}

test "group-32 splitK and layout cover Flash Next shapes" {
    try std.testing.expectEqual(@as(usize, 8), splitK(324, 10240));
    try std.testing.expectEqual(@as(usize, 4), splitK(640, 2560));
    try std.testing.expectEqual(@as(usize, 1), splitK(2560, 640));
    try std.testing.expectEqual(@as(usize, 8), splitK(2560, 6144));
    try std.testing.expectEqual(@as(usize, 1), splitK(10240, 320));
    try std.testing.expectEqual(@as(usize, 1), splitK(248320, 2560));
    const lg = qlinear.AffineN.layoutGroup(324, 10240, 8, 32);
    try std.testing.expectEqual(@as(usize, 384), lg.npad);
    try std.testing.expectEqual(@as(usize, 384 * 10240), lg.words);
    try std.testing.expectEqual(@as(usize, (10240 / 32) * 384 * 2), lg.scales);
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const round = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits + round) >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "byte_pair sm_90 sub and sm_80 fma bit-hack match reference for all 256 bytes and dual >=128 lanes" {
    const pairs = [_][2]u8{ .{ 0, 0 }, .{ 127, 128 }, .{ 128, 128 }, .{ 200, 255 }, .{ 255, 128 } };
    for (0..256) |q_idx| {
        const q: u8 = @intCast(q_idx);
        const q_hi: u8 = @intCast(255 - q_idx);
        const p: u32 = @as(u32, q) | (@as(u32, q_hi) << 16);
        const t: u32 = (p & 0x007F007F) | 0x43004300;
        const c: u32 = ((~p) & 0x00800080) * 0x86;
        const c_neg: u32 = c | 0x80008000;
        for ([_]u5{ 0, 16 }) |sh| {
            const lane_q: u32 = (p >> sh) & 0xFF;
            const ref_f: f32 = @as(f32, @bitCast(@as(u32, 0x4B000000) | lane_q)) - 8388608.0;
            const want: u16 = bf16FromF32(ref_f);
            const t_f = f32FromBf16(@truncate(t >> sh));
            const c_f = f32FromBf16(@truncate(c >> sh));
            const cn_f = f32FromBf16(@truncate(c_neg >> sh));
            try std.testing.expectEqual(want, bf16FromF32(t_f - c_f));
            try std.testing.expectEqual(want, bf16FromF32(@mulAdd(f32, t_f, 1.0, cn_f)));
        }
    }
    for (pairs) |pair| {
        const p: u32 = @as(u32, pair[0]) | (@as(u32, pair[1]) << 16);
        const t: u32 = (p & 0x007F007F) | 0x43004300;
        const c_neg: u32 = (((~p) & 0x00800080) * 0x86) | 0x80008000;
        for ([_]u5{ 0, 16 }) |sh| {
            const want = bf16FromF32(@floatFromInt((p >> sh) & 0xFF));
            const got = bf16FromF32(@mulAdd(f32, f32FromBf16(@truncate(t >> sh)), 1.0, f32FromBf16(@truncate(c_neg >> sh))));
            try std.testing.expectEqual(want, got);
        }
    }
}
