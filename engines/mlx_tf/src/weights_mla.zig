//! MLA kv_b assembled from an MLX checkpoint split embed_q and unembed_out.
const std = @import("std");
const weights = @import("weights.zig");
const st = @import("safetensors.zig");
const ModelConfig = weights.ModelConfig;
const f32ToBf16 = weights.f32ToBf16;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const readScalarAsF32 = weights.readScalarAsF32;

test "FX119 MLA refuses fractional packed bit widths" {
    var packed_bytes: [128]u8 = @splat(0);
    var scalars: [4]u8 = @splat(0);
    const sb = st.Tensor{ .bytes = &scalars, .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    for ([_]usize{ 3, 5, 7, 9, 11, 13, 15 }) |words_per_row| {
        const w = st.Tensor{
            .bytes = packed_bytes[0 .. 2 * words_per_row * 4],
            .dtype = .u32,
            .shape = .{ 2, words_per_row, 0, 0, 0, 0 },
            .rank = 2,
        };
        try std.testing.expectError(error.InvalidCheckpoint, affineLayout(w, sb, sb, 2, 64));
    }
}

test "FX119 MLA integral packed widths preserve recovered layout exactly" {
    var packed_bytes: [512]u8 = @splat(0);
    var scalars: [16]u8 = @splat(0);
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 8, 16, 31 }) |bits| {
        for ([_]usize{ 1, 2, 4 }) |groups| {
            const sb = st.Tensor{
                .bytes = scalars[0 .. 2 * groups * 2],
                .dtype = .bf16,
                .shape = .{ 2, groups, 0, 0, 0, 0 },
                .rank = 2,
            };
            const w = st.Tensor{
                .bytes = packed_bytes[0 .. 2 * 64 * bits / 8],
                .dtype = .u32,
                .shape = .{ 2, 2 * bits, 0, 0, 0, 0 },
                .rank = 2,
            };
            const layout = try affineLayout(w, sb, sb, 2, 64);
            try std.testing.expectEqual(bits, layout.bits);
            try std.testing.expectEqual(64 / groups, layout.gs);
        }
    }
}

test "FX119 MLA valid affine dequantization retains exact FP32 and BF16 bits" {
    const packed_words: [8]u32 = @splat(0x55555555);
    const scale = [_]f32{2};
    const bias = [_]f32{0.5};
    const w = st.Tensor{ .bytes = std.mem.sliceAsBytes(&packed_words), .dtype = .u32, .shape = .{ 1, 8, 0, 0, 0, 0 }, .rank = 2 };
    const s = st.Tensor{ .bytes = std.mem.sliceAsBytes(&scale), .dtype = .f32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    const b = st.Tensor{ .bytes = std.mem.sliceAsBytes(&bias), .dtype = .f32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    const layout = try affineLayout(w, s, b, 1, 64);
    for (0..64) |col| {
        const value = dequantAffineElem(&packed_words, s, b, 0, col, 64, layout.bits, layout.gs);
        try std.testing.expectEqual(@as(u32, 0x41280000), @as(u32, @bitCast(value)));
        try std.testing.expectEqual(@as(u16, 0x4128), f32ToBf16(value));
    }
}

pub fn dequantAffineElem(w_u32: []align(1) const u32, s: st.Tensor, b: st.Tensor, row_idx: usize, col: usize, k: usize, bits: usize, gs: usize) f32 {
    const words_per_row = (k * bits) / 32;
    const bit_off = col * bits;
    const wi = row_idx * words_per_row + (bit_off >> 5);
    const rem: u5 = @intCast(bit_off & 31);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    var code: u32 = (w_u32[wi] >> rem) & mask;
    if (@as(usize, rem) + bits > 32) {
        const hi_shift: u5 = @intCast(32 - @as(usize, rem));
        code |= (w_u32[wi + 1] << hi_shift) & mask;
    }
    const groups = k / gs;
    const sb_idx = row_idx * groups + (col / gs);
    return @as(f32, @floatFromInt(code)) * readScalarAsF32(s, sb_idx) + readScalarAsF32(b, sb_idx);
}

const AffineLayout = struct { bits: usize, gs: usize };

fn scalarCapacity(t: st.Tensor, count: usize) !void {
    const width: usize = switch (t.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.InvalidCheckpoint,
    };
    if (t.rank == 0 or t.rank > t.shape.len) return error.InvalidCheckpoint;
    var declared: usize = 1;
    for (t.shape[0..t.rank]) |dim| declared = std.math.mul(usize, declared, dim) catch return error.InvalidCheckpoint;
    if (declared < count) return error.InvalidCheckpoint;
    const bytes = std.math.mul(usize, count, width) catch return error.InvalidCheckpoint;
    if (t.bytes.len % width != 0 or t.bytes.len < bytes) return error.InvalidCheckpoint;
}

fn leadingRows(t: st.Tensor) error{InvalidCheckpoint}!usize {
    if (t.rank < 2 or t.rank > t.shape.len) return error.InvalidCheckpoint;
    var rows: usize = 1;
    for (t.shape[0 .. t.rank - 1]) |dim| rows = std.math.mul(usize, rows, dim) catch return error.InvalidCheckpoint;
    return rows;
}

fn affineLayout(w: st.Tensor, s: st.Tensor, b: st.Tensor, rows: usize, k: usize) !AffineLayout {
    if (w.dtype != .u32) return error.InvalidCheckpoint;
    if (rows == 0 or k == 0 or s.rank == 0 or s.rank > s.shape.len) return error.InvalidCheckpoint;
    const groups = s.shape[s.rank - 1];
    if (groups == 0 or groups > k or k % groups != 0) return error.InvalidCheckpoint;
    // Codes are [rows, words] or MultiLinear [H, rows / H, words]: other leading dims pass as a wider bit width.
    if ((try leadingRows(w)) != rows or (try leadingRows(s)) != rows or (try leadingRows(b)) != rows) return error.InvalidCheckpoint;
    const row_words_bytes = std.math.mul(usize, rows, 4) catch return error.InvalidCheckpoint;
    if (w.bytes.len % row_words_bytes != 0) return error.InvalidCheckpoint;
    const words = w.bytes.len / row_words_bytes;
    const row_bits = std.math.mul(usize, words, 32) catch return error.InvalidCheckpoint;
    if (row_bits % k != 0) return error.InvalidCheckpoint;
    const bits = row_bits / k;
    if (bits == 0 or bits >= 32) return error.InvalidCheckpoint;
    const count = std.math.mul(usize, rows, groups) catch return error.InvalidCheckpoint;
    try scalarCapacity(s, count);
    try scalarCapacity(b, count);
    return .{ .bits = bits, .gs = k / groups };
}

/// Assemble split embed_q and unembed_out into BF16 kv_b_proj in the consumer row order.
pub fn assembleMlaKvBFromMlx(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig, dst_bf16: [*]u16) !void {
    var nb: [160]u8 = undefined;
    const eq_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.embed_q.weight");
    const eq_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.scales");
    const eq_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.biases");
    const uo_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.unembed_out.weight");
    const uo_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.scales");
    const uo_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.biases");

    const H = c.num_heads;
    const kv_lora = c.kv_lora_rank;
    const qk_nope = c.qk_nope_head_dim;
    const v_dim = c.v_head_dim;
    const head_rows = std.math.add(usize, qk_nope, v_dim) catch return error.InvalidCheckpoint;
    const eq_rows = std.math.mul(usize, H, kv_lora) catch return error.InvalidCheckpoint;
    _ = std.math.mul(usize, std.math.mul(usize, H, head_rows) catch return error.InvalidCheckpoint, kv_lora) catch return error.InvalidCheckpoint;
    const uo_rows = std.math.mul(usize, H, v_dim) catch return error.InvalidCheckpoint;

    if (eq_s != null and eq_b != null) {
        const eq_layout = try affineLayout(eq_w, eq_s.?, eq_b.?, eq_rows, qk_nope);
        const eq_u32 = eq_w.asSlice(u32);
        const eq_bits = eq_layout.bits;
        const eq_gs = eq_layout.gs;
        for (0..H) |h| {
            for (0..kv_lora) |r| {
                const row_idx = h * kv_lora + r;
                for (0..qk_nope) |col| {
                    const val = dequantAffineElem(eq_u32, eq_s.?, eq_b.?, row_idx, col, qk_nope, eq_bits, eq_gs);
                    dst_bf16[(h * head_rows + col) * kv_lora + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        try scalarCapacity(eq_w, std.math.mul(usize, eq_rows, qk_nope) catch return error.InvalidCheckpoint);
        for (0..H) |h| {
            for (0..kv_lora) |r| {
                const base = (h * kv_lora + r) * qk_nope;
                for (0..qk_nope) |col| {
                    dst_bf16[(h * head_rows + col) * kv_lora + r] = f32ToBf16(readScalarAsF32(eq_w, base + col));
                }
            }
        }
    }

    if (uo_s != null and uo_b != null) {
        const uo_layout = try affineLayout(uo_w, uo_s.?, uo_b.?, uo_rows, kv_lora);
        const uo_u32 = uo_w.asSlice(u32);
        const uo_bits = uo_layout.bits;
        const uo_gs = uo_layout.gs;
        for (0..H) |h| {
            for (0..v_dim) |v| {
                const row_idx = h * v_dim + v;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    const val = dequantAffineElem(uo_u32, uo_s.?, uo_b.?, row_idx, r, kv_lora, uo_bits, uo_gs);
                    dst_bf16[dst_row + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        try scalarCapacity(uo_w, std.math.mul(usize, uo_rows, kv_lora) catch return error.InvalidCheckpoint);
        for (0..H) |h| {
            for (0..v_dim) |v| {
                const base = (h * v_dim + v) * kv_lora;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    dst_bf16[dst_row + r] = f32ToBf16(readScalarAsF32(uo_w, base + r));
                }
            }
        }
    }
}

test "MLA affine codes require U32 storage" {
    const t = std.testing;
    const values = [_]f32{ 1.0, 2.0 };
    const scale = [_]f32{1.0};
    var w = st.Tensor{ .bytes = std.mem.sliceAsBytes(&values), .dtype = .f32, .shape = .{ 1, 2, 0, 0, 0, 0 }, .rank = 2 };
    const sb = st.Tensor{ .bytes = std.mem.sliceAsBytes(&scale), .dtype = .f32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    for ([_]st.DType{ .f32, .bf16, .f16, .other }) |dtype| {
        w.dtype = dtype;
        try t.expectError(error.InvalidCheckpoint, affineLayout(w, sb, sb, 1, 64));
    }
    w.dtype = .u32;
    const layout = try affineLayout(w, sb, sb, 1, 64);
    try t.expectEqual(@as(usize, 1), layout.bits);
    try t.expectEqual(@as(usize, 64), layout.gs);
}

test "MLA affine layout refuses codes whose leading dims are not the config's rows" {
    const t = std.testing;
    var codes: [4 * 8 * 4]u8 = @splat(0);
    var sb4: [4 * 1 * 2]u8 = @splat(0);
    // Four 4-bit rows of k = 64 read as two config rows pass every byte check as 8-bit codes.
    const w4 = st.Tensor{ .bytes = &codes, .dtype = .u32, .shape = .{ 4, 8, 0, 0, 0, 0 }, .rank = 2 };
    const s4 = st.Tensor{ .bytes = &sb4, .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 };
    try t.expectError(error.InvalidCheckpoint, affineLayout(w4, s4, s4, 2, 64));
    const s2 = st.Tensor{ .bytes = sb4[0..4], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    const w2x16 = st.Tensor{ .bytes = &codes, .dtype = .u32, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 };
    try t.expectError(error.InvalidCheckpoint, affineLayout(w2x16, s4, s4, 2, 64));
    const w_flat = st.Tensor{ .bytes = &codes, .dtype = .u32, .shape = .{ 32, 0, 0, 0, 0, 0 }, .rank = 1 };
    try t.expectError(error.InvalidCheckpoint, affineLayout(w_flat, s2, s2, 2, 64));
    // The same bytes declared as the config's two rows, or as MultiLinear [H = 2, 2, words], keep their layouts.
    try t.expectEqual(AffineLayout{ .bits = 8, .gs = 64 }, try affineLayout(w2x16, s2, s2, 2, 64));
    const w3 = st.Tensor{ .bytes = &codes, .dtype = .u32, .shape = .{ 2, 2, 8, 0, 0, 0 }, .rank = 3 };
    const s3 = st.Tensor{ .bytes = &sb4, .dtype = .bf16, .shape = .{ 2, 2, 1, 0, 0, 0 }, .rank = 3 };
    try t.expectEqual(AffineLayout{ .bits = 4, .gs = 64 }, try affineLayout(w3, s3, s3, 4, 64));
}
