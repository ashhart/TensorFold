//! The vision encoder's weight uploads: bf16 conversion and the Qwen and Gemma 3 tower loads.

const std = @import("std");
const mtl = @import("metal4.zig");
const qg = @import("quant_geom.zig");
const st = @import("safetensors.zig");
const Buffer = mtl.Buffer;
const bf16ToF32 = @import("vision.zig").bf16ToF32;
const f32ToBf16 = @import("vision.zig").f32ToBf16;
const f16BitsToF32 = @import("vision.zig").f16BitsToF32;
const VisionEncoder = @import("vision.zig").VisionEncoder;

pub fn allocUploadBf16(self: anytype, data: []const u16) !Buffer {
    const b = try self.ctx.allocBuffer(data.len * 2);
    errdefer self.ctx.freeBuffer(b);
    try self.bufs.append(self.a, b);
    @memcpy(b.slice(u16, data.len), data);
    return b;
}

pub fn allocZerosBf16(self: anytype, count: usize) !Buffer {
    const b = try self.ctx.allocBuffer(@max(count, 1) * 2);
    errdefer self.ctx.freeBuffer(b);
    try self.bufs.append(self.a, b);
    @memset(b.ptr[0..b.len], 0);
    return b;
}

pub fn loadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) ![]u16 {
    const t = try ckpt.get(name);
    return dequantOrConvertToBf16(self.a, ckpt, name, t);
}

pub fn uploadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) !Buffer {
    const vals = try self.loadTensorBf16(ckpt, name);
    defer self.a.free(vals);
    return self.allocUploadBf16(vals);
}

pub fn uploadOptionalBiasBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8, len: usize) !Buffer {
    if (ckpt.getOptional(name)) |t| {
        try requireBiasLen(t, len);
        const vals = try dequantOrConvertToBf16(self.a, ckpt, name, t);
        defer self.a.free(vals);
        return self.allocUploadBf16(vals);
    }
    return self.allocZerosBf16(len);
}

/// The encoder reads `len` bias values whether or not the bias exists, so a present one must hold exactly `len`.
fn requireBiasLen(t: st.Tensor, len: usize) !void {
    if (t.dtype == .u32 or (t.checkedElemCount() catch return error.InvalidCheckpoint) != len) return error.InvalidCheckpoint;
}

pub fn dequantOrConvertToBf16(a: std.mem.Allocator, ckpt: *const st.Checkpoint, name: []const u8, t: st.Tensor) ![]u16 {
    if (t.dtype == .bf16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        @memcpy(out, src);
        return out;
    }
    if (t.dtype == .f16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(f16BitsToF32(v));
        return out;
    }
    if (t.dtype == .f32) {
        const src = t.asSlice(f32);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
    if (t.dtype == .u32 and std.mem.endsWith(u8, name, ".weight")) {
        // Fallback dequantize for MLX affine-quantized vision layers
        const stem = name[0 .. name.len - ".weight".len];
        var sb_buf: [256]u8 = undefined;
        const sc_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.scales", .{stem}));
        const bi_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.biases", .{stem}));

        // Prove the declared geometry covers the payloads before indexing them.
        const geom = try qg.checkQuantWeight(t, sc_t, bi_t);
        const rows = geom.rows;
        const packed_cols = geom.packed_cols;
        const g_cols = geom.groups;
        const bits = geom.bits;
        const gs = geom.gs;
        const k_dim = geom.k_dim;
        const out = try a.alloc(u16, geom.out_len);
        const words = t.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        for (0..rows) |r| {
            for (0..g_cols) |g| {
                const sc_idx = r * g_cols + g;
                const sc: f32 = switch (sc_t.dtype) {
                    .bf16 => bf16ToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f32 => sc_t.asSlice(f32)[sc_idx],
                    else => 1.0,
                };
                const bi: f32 = switch (bi_t.dtype) {
                    .bf16 => bf16ToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f32 => bi_t.asSlice(f32)[sc_idx],
                    else => 0.0,
                };
                for (0..gs) |j| {
                    const col = g * gs + j;
                    const bit_off = col * bits;
                    const wi = bit_off >> 5;
                    const sh: u5 = @intCast(bit_off & 31);
                    var raw_q: u32 = words[r * packed_cols + wi] >> sh;
                    if (@as(usize, sh) + bits > 32 and wi + 1 < packed_cols) {
                        const lo_bits: u5 = @intCast(32 - @as(usize, sh));
                        raw_q |= words[r * packed_cols + wi + 1] << lo_bits;
                    }
                    const q = raw_q & mask;
                    out[r * k_dim + col] = f32ToBf16(@as(f32, @floatFromInt(q)) * sc + bi);
                }
            }
        }
        return out;
    }
    return error.InvalidCheckpoint;
}

test "uploadOptionalBiasBf16 refuses a present bias whose length is not the one the encoder reads" {
    const a = std.testing.allocator;
    const raw: [64]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    var enc: VisionEncoder = undefined;
    enc.a = a;
    const bad = [_]st.Tensor{
        .{ .bytes = raw[0..6], .dtype = .bf16, .shape = .{ 3, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..10], .dtype = .f16, .shape = .{ 5, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..12], .dtype = .f32, .shape = .{ 3, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 },
    };
    for (bad) |t| {
        try ck.tensors.put(a, "v.norm.bias", t);
        try std.testing.expectError(error.InvalidCheckpoint, enc.uploadOptionalBiasBf16(&ck, "v.norm.bias", 4));
    }
}

test "requireBiasLen accepts a BF16, F16 or F32 bias of exactly len values" {
    const raw: [16]u8 = @splat(0);
    try requireBiasLen(.{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 }, 4);
    try requireBiasLen(.{ .bytes = raw[0..8], .dtype = .f16, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 }, 4);
    try requireBiasLen(.{ .bytes = raw[0..16], .dtype = .f32, .shape = .{ 1, 4, 0, 0, 0, 0 }, .rank = 2 }, 4);
}
