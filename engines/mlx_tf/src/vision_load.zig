//! The vision encoder's weight uploads: bf16 conversion and the Qwen and Gemma 3 tower loads.

const std = @import("std");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const Buffer = mtl.Buffer;
const bf16ToF32 = @import("vision.zig").bf16ToF32;
const f32ToBf16 = @import("vision.zig").f32ToBf16;
const f16BitsToF32 = @import("vision.zig").f16BitsToF32;
const VisionEncoder = @import("vision.zig").VisionEncoder;

pub fn allocUploadBf16(self: *VisionEncoder, data: []const u16) !Buffer {
    const b = try self.ctx.allocBuffer(data.len * 2);
    try self.bufs.append(self.a, b);
    @memcpy(b.slice(u16, data.len), data);
    return b;
}

pub fn allocZerosBf16(self: *VisionEncoder, count: usize) !Buffer {
    const b = try self.ctx.allocBuffer(@max(count, 1) * 2);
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
        const vals = try dequantOrConvertToBf16(self.a, ckpt, name, t);
        defer self.a.free(vals);
        return self.allocUploadBf16(vals);
    }
    return self.allocZerosBf16(len);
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

        const rows = t.shape[0];
        const packed_cols = t.shape[1];
        const g_cols = sc_t.shape[1];
        // Infer (bits, gs) from packed_cols & g_cols
        var bits: usize = 4;
        var gs: usize = 64;
        const cand_bits = [_]usize{ 4, 8, 6, 3, 2, 5 };
        const cand_gs = [_]usize{ 64, 32, 128 };
        outer: for (cand_gs) |cg| {
            const k_cand = g_cols * cg;
            for (cand_bits) |cb| {
                if ((k_cand * cb + 31) / 32 == packed_cols) {
                    bits = cb;
                    gs = cg;
                    break :outer;
                }
            }
        }
        const k_dim = g_cols * gs;
        const out = try a.alloc(u16, rows * k_dim);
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
