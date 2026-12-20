//! Optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` (`SIQKVMN1`) consumer view and mean-centering helpers.

const std = @import("std");
const t = @import("sioq_v098_types.zig");
const v = @import("sioq_v098_validate.zig");
const r = @import("sioq_v098_reader.zig");

pub const Error = t.LoaderError;

/// Exact IEEE-754 binary16 to f32 conversion.
pub fn fp16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Exact f32 to IEEE-754 binary16 conversion.
pub fn f32ToFp16(val: f32) u16 {
    const h: f16 = @floatCast(val);
    return @bitCast(h);
}

/// Validated read-only zero-copy view over an optional `SIQKVMN1` KV channel-mean auxiliary blob.
pub const KvChannelMeanTable = struct {
    header: t.KvChannelMeanHeader,
    payload: []const u8,
    tensor_bytes: usize,
    has_k: bool,
    has_v: bool,

    pub fn fromBlob(blob: []const u8) Error!KvChannelMeanTable {
        const hdr = try v.validateKvChannelMean(blob);
        const tbytes = try hdr.tensorBytes();
        const pbytes = try hdr.payloadBytes();
        const start: usize = @intCast(hdr.data_offset);
        const plen: usize = @intCast(pbytes);
        return .{
            .header = hdr,
            .payload = blob[start .. start + plen],
            .tensor_bytes = @intCast(tbytes),
            .has_k = (hdr.flags & t.KvMeanFlags.HAS_MU_K) != 0,
            .has_v = (hdr.flags & t.KvMeanFlags.HAS_MU_V) != 0,
        };
    }

    pub fn fromLoader(ldr: *const r.SioqLoader) Error!?KvChannelMeanTable {
        const found = (try ldr.findKvChannelMean()) orelse return null;
        return try fromBlob(found.blob);
    }

    fn readHeadMean(self: *const KvChannelMeanTable, base_off: usize, layer: u32, head: u32, out_f32: []f32) Error!void {
        if (layer >= self.header.num_layers or head >= self.header.num_kv_heads or out_f32.len != self.header.head_dim) {
            return error.InvalidArg;
        }
        const eb = try self.header.elemBytes();
        const head_idx: usize = @as(usize, layer) * @as(usize, self.header.num_kv_heads) + @as(usize, head);
        const head_off = base_off + head_idx * @as(usize, self.header.head_dim) * eb;
        if (self.header.dtype == @backingInt(t.KvMeanDtype.fp16)) {
            for (0..self.header.head_dim) |d| {
                const bits = std.mem.readInt(u16, self.payload[head_off + d * 2 ..][0..2], .little);
                out_f32[d] = fp16ToF32(bits);
            }
        } else {
            for (0..self.header.head_dim) |d| {
                const bits = std.mem.readInt(u32, self.payload[head_off + d * 4 ..][0..4], .little);
                out_f32[d] = @bitCast(bits);
            }
        }
    }

    /// Reads `mu_k[layer][head][0..D]` into `out_f32`; returns `false` if `HAS_MU_K` is unset.
    pub fn readMuK(self: *const KvChannelMeanTable, layer: u32, head: u32, out_f32: []f32) Error!bool {
        if (!self.has_k) return false;
        try self.readHeadMean(0, layer, head, out_f32);
        return true;
    }

    /// Reads `mu_v[layer][head][0..D]` into `out_f32`; returns `false` if `HAS_MU_V` is unset.
    pub fn readMuV(self: *const KvChannelMeanTable, layer: u32, head: u32, out_f32: []f32) Error!bool {
        if (!self.has_v) return false;
        const base: usize = if (self.has_k) self.tensor_bytes else 0;
        try self.readHeadMean(base, layer, head, out_f32);
        return true;
    }
};

/// Packs `mu_k` and/or `mu_v` (shape `[L][H_kv][D]`) into a CRC32C-sealed `SIQKVMN1` blob.
pub fn packKvChannelMean(
    alloc: std.mem.Allocator,
    dtype: t.KvMeanDtype,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    mu_k: ?[]const f32,
    mu_v: ?[]const f32,
) Error![]u8 {
    if (num_layers == 0 or num_kv_heads == 0 or head_dim == 0) return error.InvalidArg;
    if (mu_k == null and mu_v == null) return error.InvalidArg;
    const lh = std.math.mul(usize, @as(usize, num_layers), num_kv_heads) catch return error.Overflow;
    const elems = std.math.mul(usize, lh, head_dim) catch return error.Overflow;
    if (mu_k) |mk| if (mk.len != elems) return error.InvalidArg;
    if (mu_v) |mv| if (mv.len != elems) return error.InvalidArg;

    const eb: usize = switch (dtype) {
        .fp16 => 2,
        .fp32 => 4,
    };
    const tbytes = std.math.mul(usize, elems, eb) catch return error.Overflow;
    const count: usize = @as(usize, @intFromBool(mu_k != null)) + @as(usize, @intFromBool(mu_v != null));
    const pbytes = std.math.mul(usize, tbytes, count) catch return error.Overflow;
    const data_off: usize = 64;
    const total = std.math.add(usize, data_off, pbytes) catch return error.Overflow;
    const out = alloc.alloc(u8, total) catch return error.OutOfMemory;
    errdefer alloc.free(out);
    @memset(out, 0);

    var cursor: usize = data_off;
    for ([_]?[]const f32{ mu_k, mu_v }) |maybe_arr| {
        const arr = maybe_arr orelse continue;
        for (arr) |val| {
            if (!std.math.isFinite(val)) return error.InvalidArg;
            if (dtype == .fp16) {
                const bits = f32ToFp16(val);
                if (!std.math.isFinite(fp16ToF32(bits))) return error.InvalidArg;
                std.mem.writeInt(u16, out[cursor..][0..2], bits, .little);
                cursor += 2;
            } else {
                std.mem.writeInt(u32, out[cursor..][0..4], @bitCast(val), .little);
                cursor += 4;
            }
        }
    }

    var hdr: t.KvChannelMeanHeader = std.mem.zeroes(t.KvChannelMeanHeader);
    hdr.magic = t.KV_MEAN_MAGIC;
    hdr.version = t.KV_MEAN_HEADER_VERSION;
    hdr.dtype = @backingInt(dtype);
    hdr.num_layers = num_layers;
    hdr.num_kv_heads = num_kv_heads;
    hdr.head_dim = head_dim;
    hdr.flags = (if (mu_k != null) t.KvMeanFlags.HAS_MU_K else 0) |
        (if (mu_v != null) t.KvMeanFlags.HAS_MU_V else 0);
    hdr.data_offset = data_off;
    hdr.payload_crc32 = t.crc32c(out[data_off .. data_off + pbytes], 0);
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(out[0..@sizeOf(t.KvChannelMeanHeader)], std.mem.asBytes(&hdr));
    return out;
}

/// Pre-quantization mean subtraction, bit-exact copy when disabled or `mu_opt == null`.
pub fn subtractMean(x: []const f32, mu_opt: ?[]const f32, enabled: bool, out: []f32) Error!void {
    if (x.len != out.len) return error.InvalidArg;
    if (!enabled or mu_opt == null) {
        @memcpy(out, x);
        return;
    }
    const mu = mu_opt.?;
    if (mu.len != x.len) return error.InvalidArg;
    for (x, mu, out) |vx, vm, *vo| vo.* = vx - vm;
}

/// Post-dequantization mean restoration, bit-exact copy when disabled or `mu_opt == null`.
pub fn restoreMean(x_hat: []const f32, mu_opt: ?[]const f32, enabled: bool, out: []f32) Error!void {
    if (x_hat.len != out.len) return error.InvalidArg;
    if (!enabled or mu_opt == null) {
        @memcpy(out, x_hat);
        return;
    }
    const mu = mu_opt.?;
    if (mu.len != x_hat.len) return error.InvalidArg;
    for (x_hat, mu, out) |vx, vm, *vo| vo.* = vx + vm;
}

/// Symmetric per-32 `Q8_G32` quantize with optional pre-quant mean subtraction.
pub fn quantizeQ8G32(
    src: []const f32,
    mu_opt: ?[]const f32,
    enabled: bool,
    out_codes: []i8,
    out_scales_fp16: []u16,
) Error!void {
    if (src.len == 0 or (src.len & 31) != 0 or out_codes.len != src.len or out_scales_fp16.len != src.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != src.len) return error.InvalidArg;

    const groups = src.len >> 5;
    for (0..groups) |g| {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const val = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const a = @abs(val);
            if (a > amax) amax = a;
        }
        const scale_f32: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const scale_h: u16 = f32ToFp16(scale_f32);
        out_scales_fp16[g] = scale_h;
        const s = fp16ToF32(scale_h);
        const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
        for (0..32) |j| {
            const val = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const q = if (inv > 0.0) @round(val * inv) else 0.0;
            out_codes[base + j] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
        }
    }
}

/// Symmetric per-32 `Q8_G32` dequantize with optional post-dequant mean restoration.
pub fn dequantizeQ8G32(
    codes: []const i8,
    scales_fp16: []const u16,
    mu_opt: ?[]const f32,
    enabled: bool,
    out: []f32,
) Error!void {
    if (codes.len == 0 or (codes.len & 31) != 0 or out.len != codes.len or scales_fp16.len != codes.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != codes.len) return error.InvalidArg;
    for (0..(codes.len >> 5)) |g| {
        const base = g * 32;
        const s = fp16ToF32(scales_fp16[g]);
        for (0..32) |j| {
            const val = @as(f32, @floatFromInt(codes[base + j])) * s;
            out[base + j] = if (use_mu) val + mu_opt.?[base + j] else val;
        }
    }
}

/// Symmetric per-32 `Q4_G32` quantize with optional pre-quant mean subtraction.
pub fn quantizeQ4G32(
    src: []const f32,
    mu_opt: ?[]const f32,
    enabled: bool,
    out_packed: []u8,
    out_scales_fp16: []u16,
) Error!void {
    if (src.len == 0 or (src.len & 31) != 0 or out_packed.len != src.len >> 1 or out_scales_fp16.len != src.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != src.len) return error.InvalidArg;

    for (0..(src.len >> 5)) |g| {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const val = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const a = @abs(val);
            if (a > amax) amax = a;
        }
        const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
        const scale_h: u16 = f32ToFp16(scale_f32);
        out_scales_fp16[g] = scale_h;
        const s = fp16ToF32(scale_h);
        const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
        for (0..16) |p| {
            const v0 = if (use_mu) src[base + 2 * p] - mu_opt.?[base + 2 * p] else src[base + 2 * p];
            const v1 = if (use_mu) src[base + 2 * p + 1] - mu_opt.?[base + 2 * p + 1] else src[base + 2 * p + 1];
            const q0_i: i32 = @intFromFloat(std.math.clamp(if (inv > 0.0) @round(v0 * inv) else 0.0, -7.0, 7.0));
            const q1_i: i32 = @intFromFloat(std.math.clamp(if (inv > 0.0) @round(v1 * inv) else 0.0, -7.0, 7.0));
            const n0: u8 = @intCast(q0_i + 8);
            const n1: u8 = @intCast(q1_i + 8);
            out_packed[(base >> 1) + p] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }
    }
}

/// Symmetric per-32 `Q4_G32` dequantize with optional post-dequant mean restoration.
pub fn dequantizeQ4G32(
    packed_q4: []const u8,
    scales_fp16: []const u16,
    mu_opt: ?[]const f32,
    enabled: bool,
    out: []f32,
) Error!void {
    if (out.len == 0 or (out.len & 31) != 0 or packed_q4.len != out.len >> 1 or scales_fp16.len != out.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != out.len) return error.InvalidArg;
    for (0..(out.len >> 5)) |g| {
        const base = g * 32;
        const s = fp16ToF32(scales_fp16[g]);
        for (0..16) |p| {
            const b = packed_q4[(base >> 1) + p];
            const q0: f32 = @floatFromInt(@as(i32, b & 0x0F) - 8);
            const q1: f32 = @floatFromInt(@as(i32, (b >> 4) & 0x0F) - 8);
            const v0 = q0 * s;
            const v1 = q1 * s;
            out[base + 2 * p] = if (use_mu) v0 + mu_opt.?[base + 2 * p] else v0;
            out[base + 2 * p + 1] = if (use_mu) v1 + mu_opt.?[base + 2 * p + 1] else v1;
        }
    }
}
