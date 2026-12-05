//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const st = @import("safetensors.zig");
const VisionConfig = owner.VisionConfig;
const bf16ToF32 = owner.bf16ToF32;
const f32ToBf16 = owner.f32ToBf16;
const f16BitsToF32 = owner.f16BitsToF32;

pub fn computeQwenPosEmbed(c: VisionConfig, qwen_pos_f32: []const f32, dst: []u16, grid_h: u32, grid_w: u32) void {
    const vh = c.hidden_size;
    const side: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(c.num_position_embeddings)))));
    const side_f: f64 = @floatFromInt(side - 1);
    const ms = c.spatial_merge_size;
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;

    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py = bh * ms + ih;
                    const px = bw * ms + iw;
                    const hy: f64 = if (grid_h > 1) (@as(f64, @floatFromInt(py)) * side_f) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
                    const wx: f64 = if (grid_w > 1) (@as(f64, @floatFromInt(px)) * side_f) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
                    const h0: usize = @intFromFloat(@floor(hy));
                    const w0: usize = @intFromFloat(@floor(wx));
                    const h1: usize = @min(h0 + 1, side - 1);
                    const w1: usize = @min(w0 + 1, side - 1);
                    const dh: f32 = @floatCast(hy - @as(f64, @floatFromInt(h0)));
                    const dw: f32 = @floatCast(wx - @as(f64, @floatFromInt(w0)));

                    const w00 = (1.0 - dh) * (1.0 - dw);
                    const w01 = (1.0 - dh) * dw;
                    const w10 = dh * (1.0 - dw);
                    const w11 = dh * dw;

                    const p00 = qwen_pos_f32[(h0 * side + w0) * vh ..][0..vh];
                    const p01 = qwen_pos_f32[(h0 * side + w1) * vh ..][0..vh];
                    const p10 = qwen_pos_f32[(h1 * side + w0) * vh ..][0..vh];
                    const p11 = qwen_pos_f32[(h1 * side + w1) * vh ..][0..vh];
                    const out_row = dst[p_idx * vh ..][0..vh];

                    for (0..vh) |d| {
                        out_row[d] = f32ToBf16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

// Qwen3.5-VL 2D Vision RoPE cos/sin tables [N, head_dim / 2] in 2x2 merge-block order.
pub fn computeQwenRopeTables(c: VisionConfig, cos_dst: []f32, sin_dst: []f32, grid_h: u32, grid_w: u32) void {
    const hd = c.headDim();
    const half_d = hd / 2;
    const q_d = hd / 4;
    var inv_freq: [64]f64 = @splat(0.0);
    for (0..q_d) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
    }

    const ms = c.spatial_merge_size;
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py: f64 = @floatFromInt(bh * ms + ih);
                    const px: f64 = @floatFromInt(bw * ms + iw);
                    const c_row = cos_dst[p_idx * half_d ..][0..half_d];
                    const s_row = sin_dst[p_idx * half_d ..][0..half_d];
                    for (0..q_d) |i| {
                        const ay = py * inv_freq[i];
                        const ax = px * inv_freq[i];
                        c_row[i] = @floatCast(@cos(ay));
                        s_row[i] = @floatCast(@sin(ay));
                        c_row[q_d + i] = @floatCast(@cos(ax));
                        s_row[q_d + i] = @floatCast(@sin(ax));
                    }
                    p_idx += 1;
                }
            }
        }
    }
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
        const stem = name[0 .. name.len - ".weight".len];
        var sb_buf: [256]u8 = undefined;
        const sc_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.scales", .{stem}));
        const bi_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.biases", .{stem}));

        const rows = t.shape[0];
        const packed_cols = t.shape[1];
        const g_cols = sc_t.shape[1];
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

// Build multimodal prompt token IDs with vision start/pad/end markers for Qwen3.5-VL and Gemma 3-VL.
