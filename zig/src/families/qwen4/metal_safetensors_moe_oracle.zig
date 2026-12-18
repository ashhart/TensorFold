//! Exact ModelOpt NVFP4 (g16) and Block-FP8 [128,128] descriptors and FP32 reference oracle for Qwen4 Metal MoE.
const std = @import("std");

pub const nvfp4_group_size: usize = 16;
pub const fp8_block_size: usize = 128;

pub const QuantFormat = enum {
    nvfp4_g16,
    fp8_block128,
};

pub const Fp8ScaleDType = enum {
    f32,
    bf16,

    pub fn byteSize(self: Fp8ScaleDType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

pub const OracleError = error{
    InvalidTensorShape,
    InvalidGroupGeometry,
    InvalidBlockGeometry,
    IntegerOverflow,
    WeightBufferSizeMismatch,
    ScaleBufferSizeMismatch,
    GlobalScaleSizeMismatch,
    InputLengthMismatch,
    OutputLengthMismatch,
    NonFiniteScale,
    NonPositiveGlobalScale,
    NonFiniteWeight,
    NonFiniteInput,
    NonFiniteDequant,
    NonFiniteOutput,
    IndexOutOfBounds,
};

pub const NibbleLocation = struct {
    byte_index: usize,
    shift: u3,
};

const e2m1_lut = [_]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// Decode one OCP FP4 E2M1 nibble (bits 0..2 magnitude, bit 3 sign) to exact FP32.
pub fn decodeE2m1(nibble: u4) f32 {
    return e2m1_lut[nibble];
}

/// Return true iff an OCP float8_e4m3fn byte is finite (0x7F and 0xFF are NaN).
pub fn isE4m3Finite(code: u8) bool {
    return (code & 0x7F) != 0x7F;
}

/// Decode one OCP float8_e4m3fn byte to exact FP32 (0x7F and 0xFF map to quiet NaN).
pub fn decodeE4m3(code: u8) f32 {
    const exp: u5 = @intCast((code >> 3) & 0x0F);
    const mant: u3 = @intCast(code & 0x07);
    if (exp == 15 and mant == 7) return std.math.nan(f32);
    const mant_f: f32 = @floatFromInt(mant);
    const mag: f32 = if (exp == 0)
        mant_f * 0x1p-9
    else
        (8.0 + mant_f) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 10);
    return if ((code & 0x80) != 0) -mag else mag;
}

/// Decode one IEEE BF16 raw 16-bit pattern to exact FP32.
pub fn decodeBf16(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

fn readLittleF32(bytes: []const u8, offset: usize) f32 {
    const bits = std.mem.readInt(u32, bytes[offset..][0..4], .little);
    return @bitCast(bits);
}

fn readLittleBf16AsF32(bytes: []const u8, offset: usize) f32 {
    const raw = std.mem.readInt(u16, bytes[offset..][0..2], .little);
    return decodeBf16(raw);
}

fn checkedMulUsize(lhs: usize, rhs: usize) OracleError!usize {
    return std.math.mul(usize, lhs, rhs) catch error.IntegerOverflow;
}

fn checkedMulU64(lhs: u64, rhs: u64) OracleError!u64 {
    return std.math.mul(u64, lhs, rhs) catch error.IntegerOverflow;
}

fn checkedAddU64(lhs: u64, rhs: u64) OracleError!u64 {
    return std.math.add(u64, lhs, rhs) catch error.IntegerOverflow;
}

/// Sealed tensor descriptor for ModelOpt NVFP4 weights: U8 [N, K/2], F8_E4M3 [N, K/16], F32 scalar scale2.
pub const Nvfp4Descriptor = struct {
    rows: usize,
    cols: usize,
    packed_cols: usize,
    scale_cols: usize,
    weight_bytes: usize,
    scale_bytes: usize,
    global_scale_bytes: usize = 4,

    pub fn init(rows: usize, cols: usize) OracleError!Nvfp4Descriptor {
        if (rows == 0 or cols == 0) return error.InvalidTensorShape;
        if (cols % nvfp4_group_size != 0) return error.InvalidGroupGeometry;
        const packed_cols = cols / 2;
        const scale_cols = cols / nvfp4_group_size;
        const weight_bytes = try checkedMulUsize(rows, packed_cols);
        const scale_bytes = try checkedMulUsize(rows, scale_cols);
        return .{
            .rows = rows,
            .cols = cols,
            .packed_cols = packed_cols,
            .scale_cols = scale_cols,
            .weight_bytes = weight_bytes,
            .scale_bytes = scale_bytes,
        };
    }

    pub fn nibbleOffset(self: Nvfp4Descriptor, row: usize, col: usize) OracleError!NibbleLocation {
        if (row >= self.rows or col >= self.cols) return error.IndexOutOfBounds;
        const byte_index = row * self.packed_cols + (col / 2);
        const shift: u3 = if ((col & 1) == 0) 0 else 4;
        return .{ .byte_index = byte_index, .shift = shift };
    }

    pub fn scaleOffset(self: Nvfp4Descriptor, row: usize, col: usize) OracleError!usize {
        if (row >= self.rows or col >= self.cols) return error.IndexOutOfBounds;
        return row * self.scale_cols + (col / nvfp4_group_size);
    }

    pub fn validateBuffers(
        self: Nvfp4Descriptor,
        weight: []const u8,
        scale: []const u8,
        global_scale: []const u8,
    ) OracleError!f32 {
        if (weight.len != self.weight_bytes) return error.WeightBufferSizeMismatch;
        if (scale.len != self.scale_bytes) return error.ScaleBufferSizeMismatch;
        if (global_scale.len != self.global_scale_bytes) return error.GlobalScaleSizeMismatch;
        const scale2 = readLittleF32(global_scale, 0);
        if (!std.math.isFinite(scale2)) return error.NonFiniteScale;
        if (scale2 <= 0.0) return error.NonPositiveGlobalScale;
        return scale2;
    }

    /// Reference 0-ULP FP32 dequantization: (decodeE2m1(nibble) * decodeE4m3(local_scale)) * weight_scale_2.
    pub fn dequantElement(
        self: Nvfp4Descriptor,
        weight: []const u8,
        scale: []const u8,
        global_scale: []const u8,
        row: usize,
        col: usize,
    ) OracleError!f32 {
        const scale2 = try self.validateBuffers(weight, scale, global_scale);
        const loc = try self.nibbleOffset(row, col);
        const scale_idx = try self.scaleOffset(row, col);
        const s_code = scale[scale_idx];
        if (!isE4m3Finite(s_code)) return error.NonFiniteScale;
        const nib: u4 = @intCast((weight[loc.byte_index] >> loc.shift) & 0x0F);
        const q = decodeE2m1(nib);
        const local_scale = decodeE4m3(s_code);
        const val = (q * local_scale) * scale2;
        if (!std.math.isFinite(val)) return error.NonFiniteDequant;
        return val;
    }

    pub fn dequantMatrix(
        self: Nvfp4Descriptor,
        weight: []const u8,
        scale: []const u8,
        global_scale: []const u8,
        out_fp32: []f32,
    ) OracleError!void {
        const scale2 = try self.validateBuffers(weight, scale, global_scale);
        const elems = try checkedMulUsize(self.rows, self.cols);
        if (out_fp32.len != elems) return error.OutputLengthMismatch;
        for (0..self.rows) |r| {
            const w_row = weight[r * self.packed_cols ..][0..self.packed_cols];
            const s_row = scale[r * self.scale_cols ..][0..self.scale_cols];
            const dst = out_fp32[r * self.cols ..][0..self.cols];
            for (0..self.scale_cols) |g| {
                const s_code = s_row[g];
                if (!isE4m3Finite(s_code)) return error.NonFiniteScale;
                const local_scale = decodeE4m3(s_code);
                const k0 = g * nvfp4_group_size;
                for (0..nvfp4_group_size / 2) |b| {
                    const packed_byte = w_row[g * (nvfp4_group_size / 2) + b];
                    const lo: u4 = @intCast(packed_byte & 0x0F);
                    const hi: u4 = @intCast(packed_byte >> 4);
                    const v0 = (decodeE2m1(lo) * local_scale) * scale2;
                    const v1 = (decodeE2m1(hi) * local_scale) * scale2;
                    if (!std.math.isFinite(v0) or !std.math.isFinite(v1)) return error.NonFiniteDequant;
                    dst[k0 + 2 * b] = v0;
                    dst[k0 + 2 * b + 1] = v1;
                }
            }
        }
    }

    /// Canonical k-ascending FP32 matvec y[r] = sum_{k=0..cols-1} w(r, k) * x[k] without FMA contraction.
    pub fn matvecF32(
        self: Nvfp4Descriptor,
        weight: []const u8,
        scale: []const u8,
        global_scale: []const u8,
        x_fp32: []const f32,
        y_fp32: []f32,
    ) OracleError!void {
        const scale2 = try self.validateBuffers(weight, scale, global_scale);
        if (x_fp32.len != self.cols) return error.InputLengthMismatch;
        if (y_fp32.len != self.rows) return error.OutputLengthMismatch;
        for (x_fp32) |xv| {
            if (!std.math.isFinite(xv)) return error.NonFiniteInput;
        }
        for (0..self.rows) |r| {
            const w_row = weight[r * self.packed_cols ..][0..self.packed_cols];
            const s_row = scale[r * self.scale_cols ..][0..self.scale_cols];
            var acc: f32 = 0.0;
            for (0..self.scale_cols) |g| {
                const s_code = s_row[g];
                if (!isE4m3Finite(s_code)) return error.NonFiniteScale;
                const local_scale = decodeE4m3(s_code);
                const k0 = g * nvfp4_group_size;
                for (0..nvfp4_group_size / 2) |b| {
                    const packed_byte = w_row[g * (nvfp4_group_size / 2) + b];
                    const lo: u4 = @intCast(packed_byte & 0x0F);
                    const hi: u4 = @intCast(packed_byte >> 4);
                    const w0 = (decodeE2m1(lo) * local_scale) * scale2;
                    const w1 = (decodeE2m1(hi) * local_scale) * scale2;
                    if (!std.math.isFinite(w0) or !std.math.isFinite(w1)) return error.NonFiniteDequant;
                    acc = acc + (w0 * x_fp32[k0 + 2 * b]);
                    acc = acc + (w1 * x_fp32[k0 + 2 * b + 1]);
                }
            }
            if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
            y_fp32[r] = acc;
        }
    }
};

/// Sealed tensor descriptor for Block-FP8 [128,128]: F8_E4M3 [N, K] + F32/BF16 [N/128, K/128] weight_scale_inv.
pub const BlockFp8Descriptor = struct {
    rows: usize,
    cols: usize,
    scale_dtype: Fp8ScaleDType,
    block_rows: usize,
    block_cols: usize,
    weight_bytes: usize,
    scale_bytes: usize,

    pub fn init(rows: usize, cols: usize, scale_dtype: Fp8ScaleDType) OracleError!BlockFp8Descriptor {
        if (rows == 0 or cols == 0) return error.InvalidTensorShape;
        if (rows % fp8_block_size != 0 or cols % fp8_block_size != 0) return error.InvalidBlockGeometry;
        const block_rows = rows / fp8_block_size;
        const block_cols = cols / fp8_block_size;
        const weight_bytes = try checkedMulUsize(rows, cols);
        const block_count = try checkedMulUsize(block_rows, block_cols);
        const scale_bytes = try checkedMulUsize(block_count, scale_dtype.byteSize());
        return .{
            .rows = rows,
            .cols = cols,
            .scale_dtype = scale_dtype,
            .block_rows = block_rows,
            .block_cols = block_cols,
            .weight_bytes = weight_bytes,
            .scale_bytes = scale_bytes,
        };
    }

    pub fn weightOffset(self: BlockFp8Descriptor, row: usize, col: usize) OracleError!usize {
        if (row >= self.rows or col >= self.cols) return error.IndexOutOfBounds;
        return row * self.cols + col;
    }

    pub fn scaleBlockIndex(self: BlockFp8Descriptor, row: usize, col: usize) OracleError!usize {
        if (row >= self.rows or col >= self.cols) return error.IndexOutOfBounds;
        return (row / fp8_block_size) * self.block_cols + (col / fp8_block_size);
    }

    pub fn scaleByteOffset(self: BlockFp8Descriptor, row: usize, col: usize) OracleError!usize {
        const block_idx = try self.scaleBlockIndex(row, col);
        return block_idx * self.scale_dtype.byteSize();
    }

    pub fn validateBuffers(
        self: BlockFp8Descriptor,
        weight: []const u8,
        scale_inv: []const u8,
    ) OracleError!void {
        if (weight.len != self.weight_bytes) return error.WeightBufferSizeMismatch;
        if (scale_inv.len != self.scale_bytes) return error.ScaleBufferSizeMismatch;
    }

    fn readBlockScale(self: BlockFp8Descriptor, scale_inv: []const u8, block_idx: usize) OracleError!f32 {
        const off = block_idx * self.scale_dtype.byteSize();
        const s = switch (self.scale_dtype) {
            .f32 => readLittleF32(scale_inv, off),
            .bf16 => readLittleBf16AsF32(scale_inv, off),
        };
        if (!std.math.isFinite(s)) return error.NonFiniteScale;
        return s;
    }

    /// Reference 0-ULP FP32 dequantization: decodeE4m3(weight[r, k]) * weight_scale_inv[r/128, k/128].
    pub fn dequantElement(
        self: BlockFp8Descriptor,
        weight: []const u8,
        scale_inv: []const u8,
        row: usize,
        col: usize,
    ) OracleError!f32 {
        try self.validateBuffers(weight, scale_inv);
        const w_off = try self.weightOffset(row, col);
        const w_code = weight[w_off];
        if (!isE4m3Finite(w_code)) return error.NonFiniteWeight;
        const b_idx = try self.scaleBlockIndex(row, col);
        const block_scale = try self.readBlockScale(scale_inv, b_idx);
        const val = decodeE4m3(w_code) * block_scale;
        if (!std.math.isFinite(val)) return error.NonFiniteDequant;
        return val;
    }

    pub fn dequantMatrix(
        self: BlockFp8Descriptor,
        weight: []const u8,
        scale_inv: []const u8,
        out_fp32: []f32,
    ) OracleError!void {
        try self.validateBuffers(weight, scale_inv);
        if (out_fp32.len != self.weight_bytes) return error.OutputLengthMismatch;
        for (0..self.rows) |r| {
            const br = r / fp8_block_size;
            const w_row = weight[r * self.cols ..][0..self.cols];
            const dst = out_fp32[r * self.cols ..][0..self.cols];
            for (0..self.block_cols) |bc| {
                const block_scale = try self.readBlockScale(scale_inv, br * self.block_cols + bc);
                const k0 = bc * fp8_block_size;
                for (0..fp8_block_size) |dk| {
                    const w_code = w_row[k0 + dk];
                    if (!isE4m3Finite(w_code)) return error.NonFiniteWeight;
                    const val = decodeE4m3(w_code) * block_scale;
                    if (!std.math.isFinite(val)) return error.NonFiniteDequant;
                    dst[k0 + dk] = val;
                }
            }
        }
    }

    /// Canonical k-ascending FP32 matvec y[r] = sum_{k=0..cols-1} w(r, k) * x[k] without FMA contraction.
    pub fn matvecF32(
        self: BlockFp8Descriptor,
        weight: []const u8,
        scale_inv: []const u8,
        x_fp32: []const f32,
        y_fp32: []f32,
    ) OracleError!void {
        try self.validateBuffers(weight, scale_inv);
        if (x_fp32.len != self.cols) return error.InputLengthMismatch;
        if (y_fp32.len != self.rows) return error.OutputLengthMismatch;
        for (x_fp32) |xv| {
            if (!std.math.isFinite(xv)) return error.NonFiniteInput;
        }
        for (0..self.rows) |r| {
            const br = r / fp8_block_size;
            const w_row = weight[r * self.cols ..][0..self.cols];
            var acc: f32 = 0.0;
            for (0..self.block_cols) |bc| {
                const block_scale = try self.readBlockScale(scale_inv, br * self.block_cols + bc);
                const k0 = bc * fp8_block_size;
                for (0..fp8_block_size) |dk| {
                    const w_code = w_row[k0 + dk];
                    if (!isE4m3Finite(w_code)) return error.NonFiniteWeight;
                    const w_val = decodeE4m3(w_code) * block_scale;
                    if (!std.math.isFinite(w_val)) return error.NonFiniteDequant;
                    acc = acc + (w_val * x_fp32[k0 + dk]);
                }
            }
            if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
            y_fp32[r] = acc;
        }
    }
};

pub const ModelExpertBytes = struct {
    gate_up_weight_bytes: u64,
    down_weight_bytes: u64,
    scale_bytes: u64,
    total_layer_bytes: u64,
    total_model_bytes: u64,
};

/// Compute exact raw safetensors routed-expert byte totals for NVFP4 (g16) or Block-FP8 [128,128].
pub fn estimateModelExpertBytes(
    format: QuantFormat,
    fp8_scale_dtype: Fp8ScaleDType,
    layers: usize,
    experts: usize,
    hidden: usize,
    intermediate: usize,
) OracleError!ModelExpertBytes {
    if (layers == 0 or experts == 0 or hidden == 0 or intermediate == 0) return error.InvalidTensorShape;
    const e_u64: u64 = @intCast(experts);
    const l_u64: u64 = @intCast(layers);
    switch (format) {
        .nvfp4_g16 => {
            if (hidden % 32 != 0 or intermediate % 32 != 0) return error.InvalidGroupGeometry;
            const gate_desc = try Nvfp4Descriptor.init(intermediate, hidden);
            const down_desc = try Nvfp4Descriptor.init(hidden, intermediate);
            const gu_w = try checkedMulU64(e_u64, try checkedMulU64(2, @intCast(gate_desc.weight_bytes)));
            const dn_w = try checkedMulU64(e_u64, @intCast(down_desc.weight_bytes));
            const gu_s_one = try checkedAddU64(@intCast(gate_desc.scale_bytes), @intCast(gate_desc.global_scale_bytes));
            const dn_s_one = try checkedAddU64(@intCast(down_desc.scale_bytes), @intCast(down_desc.global_scale_bytes));
            const scales_one = try checkedAddU64(try checkedMulU64(2, gu_s_one), dn_s_one);
            const scale_total = try checkedMulU64(e_u64, scales_one);
            const layer_total = try checkedAddU64(try checkedAddU64(gu_w, dn_w), scale_total);
            return .{
                .gate_up_weight_bytes = gu_w,
                .down_weight_bytes = dn_w,
                .scale_bytes = scale_total,
                .total_layer_bytes = layer_total,
                .total_model_bytes = try checkedMulU64(l_u64, layer_total),
            };
        },
        .fp8_block128 => {
            const gate_desc = try BlockFp8Descriptor.init(intermediate, hidden, fp8_scale_dtype);
            const down_desc = try BlockFp8Descriptor.init(hidden, intermediate, fp8_scale_dtype);
            const gu_w = try checkedMulU64(e_u64, try checkedMulU64(2, @intCast(gate_desc.weight_bytes)));
            const dn_w = try checkedMulU64(e_u64, @intCast(down_desc.weight_bytes));
            const scales_one = try checkedAddU64(
                try checkedMulU64(2, @intCast(gate_desc.scale_bytes)),
                @intCast(down_desc.scale_bytes),
            );
            const scale_total = try checkedMulU64(e_u64, scales_one);
            const layer_total = try checkedAddU64(try checkedAddU64(gu_w, dn_w), scale_total);
            return .{
                .gate_up_weight_bytes = gu_w,
                .down_weight_bytes = dn_w,
                .scale_bytes = scale_total,
                .total_layer_bytes = layer_total,
                .total_model_bytes = try checkedMulU64(l_u64, layer_total),
            };
        },
    }
}
