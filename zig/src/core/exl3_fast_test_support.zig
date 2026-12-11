//! Shared fixtures, bit-conversion helpers, CPU act_quant oracle, and GPU timing helper for `test-exl3-fast`.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("exl3_projection.zig");

pub fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fffffff) > 0x7f800000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

pub fn complete(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.Exl3GpuFailure;
}

pub const MatrixFixture = struct {
    matrix: ex.Matrix,
    buffers: [4]mtl.Buffer,

    pub fn init(device: mtl.Device, k: usize, n: usize, halves: u16, book: ex.format.Codebook, seed: u64, unaligned_stride: bool, packed_signs: bool) !MatrixFixture {
        const tile_bytes = @as(usize, halves) * 16;
        const ns: usize = if (unaligned_stride) tile_bytes + 2 else tile_bytes;
        const ks: usize = (n / 16) * ns;
        const t_bytes = (k / 16) * ks;
        const t = try device.buffer(t_bytes + 16, mtl.ResourceOptions.shared);
        errdefer t.deinit();
        const su = try device.buffer(k * 2 + 16, mtl.ResourceOptions.shared);
        errdefer su.deinit();
        const sv = try device.buffer(n * 2 + 16, mtl.ResourceOptions.shared);
        errdefer sv.deinit();
        const bias = try device.buffer(n * 2 + 16, mtl.ResourceOptions.shared);
        errdefer bias.deinit();
        var s: u64 = seed | 1;
        for (t.slice(u16, (t_bytes + 16) / 2)[8..]) |*w| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            w.* = @truncate(s);
        }
        if (packed_signs) {
            for (su.slice(u16, k / 16 + 8)[8..], 0..) |*v, i| v.* = @truncate(0x9635 +% i * 131);
            for (sv.slice(u16, n / 16 + 8)[8..], 0..) |*v, i| v.* = @truncate(0x4a17 +% i * 97);
        } else {
            for (su.slice(f16, k + 8)[8..], 0..) |*v, i| v.* = if (i % 3 == 0) -0.75 else 1.125;
            for (sv.slice(f16, n + 8)[8..], 0..) |*v, i| v.* = if (i % 5 == 0) -0.25 else 0.875;
        }
        for (bias.slice(f16, n + 8)[8..], 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(i % 7)) / 16.0);
        return .{
            .matrix = .{
                .trellis = .{ .buffer = t, .offset = 16 },
                .suh = .{ .buffer = su, .offset = 16 },
                .svh = .{ .buffer = sv, .offset = 16 },
                .bias = .{ .buffer = bias, .offset = 16 },
                .k = k,
                .n = n,
                .width = .{ .halves = halves },
                .codebook = book,
                .suh_format = if (packed_signs) .packed_signs else .f16,
                .svh_format = if (packed_signs) .packed_signs else .f16,
                .tile_k_stride = ks,
                .tile_n_stride = ns,
            },
            .buffers = .{ t, su, sv, bias },
        };
    }

    pub fn deinit(self: MatrixFixture) void {
        for (self.buffers) |b| b.deinit();
    }
};

pub fn makeInput(device: mtl.Device, rows: usize, x_stride: usize) !mtl.Buffer {
    const buf = try device.buffer(rows * x_stride * 2 + 32, mtl.ResourceOptions.shared);
    for (buf.slice(u16, rows * x_stride + 16), 0..) |*v, i| {
        v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) / 32.0);
    }
    return buf;
}

pub fn maxRelErr(got: []const f32, want: []const f32) f32 {
    var mag: f32 = 1.0;
    for (want) |w| mag = @max(mag, @abs(w));
    var worst: f32 = 0.0;
    for (got, want) |g, w| worst = @max(worst, @abs(g - w) / mag);
    return worst;
}

pub fn benchGpu(queue: mtl.Queue, func: anytype, warmup: usize, iters: usize) !f64 {
    for (0..warmup) |_| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try func.run(e);
        try complete(cb, e);
    }
    var best: f64 = 1e9;
    for (0..iters) |_| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try func.run(e);
        try complete(cb, e);
        best = @min(best, cb.gpuSeconds());
    }
    return best;
}

/// CPU mirror of DeepSeek-V4.1 E4M3 32-element block activation quantization (`tf_fast_e4m3_*`).
pub fn actQuantBlock32(block: *[32]f32) void {
    var amax: f32 = 0.0;
    var bad = false;
    for (block) |v| {
        if (!std.math.isFinite(v)) bad = true else amax = @max(amax, @abs(v));
    }
    if (bad) {
        for (block) |*v| v.* = std.math.nan(f32);
        return;
    }
    const scaled: f32 = @max(amax, 1e-4) * (1.0 / 448.0);
    const sb: u32 = @bitCast(scaled);
    const e: i32 = @as(i32, @intCast((sb >> 23) & 0xFF)) - 127 + @as(i32, if ((sb & 0x7FFFFF) != 0) 1 else 0);
    const inv_s: f32 = @bitCast(@as(u32, @intCast(-e + 127)) << 23);
    const fwd_s: f32 = @bitCast(@as(u32, @intCast(e + 127)) << 23);
    for (block) |*v| {
        const neg = std.math.signbit(v.*);
        const a = @min(@abs(v.*) * inv_s, 448.0);
        var b: u32 = @bitCast(a);
        b +%= 0x7FFFF + ((b >> 20) & 1);
        const mag_c: u32 = if (a < 0.015625)
            @intFromFloat(@as(f32, @floatFromInt(@as(u32, @intFromFloat(@floor(a * 512.0 + 0.5))))) - @as(f32, if (a * 512.0 - @floor(a * 512.0) == 0.5 and (@as(u32, @intFromFloat(@floor(a * 512.0))) & 1) == 0) 1.0 else 0.0))
        else
            (((b >> 23) - 120) << 3) | ((b >> 20) & 7);
        const c: u32 = if (neg) (mag_c | 0x80) else mag_c;
        const hbits: u16 = @truncate(((c & 0x7F) << 7) | ((c & 0x80) << 8));
        const hv: f16 = @bitCast(hbits);
        const q: f32 = @as(f32, @floatCast(hv)) * 256.0 * fwd_s;
        v.* = bf16ToF32(bf16(q));
    }
}
