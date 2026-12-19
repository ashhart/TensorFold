//! `TF-ACT/v1` binary activation frame codec (78B BE header + SHA-256) matching Antseed `tf-act-v1.ts`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic = [4]u8{ 0x54, 0x46, 0x41, 0x43 };
pub const version: u8 = 1;
pub const header_bytes: usize = 78;
pub const digest_offset: usize = 46;
pub const circuit_id_bytes: usize = 16;
pub const sha256_bytes: usize = 32;
pub const max_frame_bytes: usize = 16 * 1024 * 1024;
pub const max_tree_mask_bytes: usize = 65_536;
pub const int8_blk64_block_size: usize = 64;
pub const int8_blk64_block_bytes: usize = 68;

pub const Dtype = enum(u8) {
    int8_blk64 = 1,
    bf16 = 2,

    pub fn fromCode(code: u8) Error!Dtype {
        return switch (code) {
            1 => .int8_blk64,
            2 => .bf16,
            else => error.UnknownDtype,
        };
    }
};

pub const Frame = struct {
    version: u8 = version,
    circuit_id: [circuit_id_bytes]u8,
    stage_from: u16,
    stage_to: u16,
    pos_offset: u32,
    seq_len: u32,
    d_model: u32,
    dtype: Dtype,
    tree_mask: []const u8 = &.{},
    payload: []const u8,
    frame_sha256: [sha256_bytes]u8 = @splat(0),
};

pub const FrameInput = struct {
    version: u8 = version,
    circuit_id: [circuit_id_bytes]u8,
    stage_from: u16,
    stage_to: u16,
    pos_offset: u32,
    seq_len: u32,
    d_model: u32,
    dtype: Dtype,
    tree_mask: []const u8 = &.{},
    payload: []const u8,
    frame_sha256: ?[sha256_bytes]u8 = null,
};

pub const Error = error{
    UnsupportedVersion,
    InvalidMagic,
    UnknownDtype,
    InvalidShape,
    ElementCountOverflow,
    InvalidTreeMaskLength,
    PayloadLengthMismatch,
    FrameTooLarge,
    InvalidFrameSize,
    TruncatedOrTrailing,
    ChecksumMismatch,
    NonFiniteValue,
    TruncatedBlock,
    ElementCountMismatch,
    InvalidScale,
    OddBf16Length,
};

fn computeFrameSha256(header_prefix: []const u8, body: []const u8) [sha256_bytes]u8 {
    var h = Sha256.init(.{});
    h.update(header_prefix);
    h.update(body);
    return h.finalResult();
}

pub fn expectedPayloadBytes(seq_len: u32, d_model: u32, dtype: Dtype) Error!usize {
    if (seq_len == 0 or d_model == 0) return error.InvalidShape;
    const elements = std.math.mul(u64, seq_len, d_model) catch return error.ElementCountOverflow;
    if (elements > (1 << 53) - 1) return error.ElementCountOverflow;
    const total: u64 = switch (dtype) {
        .bf16 => std.math.mul(u64, elements, 2) catch return error.ElementCountOverflow,
        .int8_blk64 => blk: {
            const blocks = (elements + int8_blk64_block_size - 1) / int8_blk64_block_size;
            const scale_bytes = std.math.mul(u64, blocks, 4) catch return error.ElementCountOverflow;
            break :blk std.math.add(u64, scale_bytes, elements) catch return error.ElementCountOverflow;
        },
    };
    return std.math.cast(usize, total) orelse return error.ElementCountOverflow;
}

/// Symmetric round-half-away-from-zero matching Metal/CUDA/SPIR-V `roundf` and JS `roundHalfAway`.
fn roundHalfAway(x: f32) i32 {
    const xd: f64 = @floatCast(x);
    const r = @trunc(xd + if (xd >= 0.0) @as(f64, 0.5) else @as(f64, -0.5));
    return @intFromFloat(std.math.clamp(r, -127.0, 127.0));
}

pub fn quantizeInt8Blk64(a: Allocator, f32_vals: []const f32) (Allocator.Error || Error)![]u8 {
    const n = f32_vals.len;
    if (n == 0) return a.alloc(u8, 0);
    const blocks = (n + int8_blk64_block_size - 1) / int8_blk64_block_size;
    const out = try a.alloc(u8, blocks * 4 + n);
    errdefer a.free(out);
    for (0..blocks) |b| {
        const start = b * int8_blk64_block_size;
        const count = @min(int8_blk64_block_size, n - start);
        const off = b * int8_blk64_block_bytes;
        var max_abs: f32 = 0.0;
        for (f32_vals[start .. start + count]) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteValue;
            max_abs = @max(max_abs, @abs(v));
        }
        const scale: f32 = if (max_abs == 0.0) 0.0 else max_abs / 127.0;
        std.mem.writeInt(u32, out[off..][0..4], @bitCast(scale), .little);
        if (scale > 0.0) {
            for (0..count) |i| out[off + 4 + i] = @bitCast(@as(i8, @intCast(roundHalfAway(f32_vals[start + i] / scale))));
        } else @memset(out[off + 4 .. off + 4 + count], 0);
    }
    return out;
}

pub fn dequantizeInt8Blk64(a: Allocator, packed_bytes: []const u8, expected_elements: ?usize) (Allocator.Error || Error)![]f32 {
    const full_blocks = packed_bytes.len / int8_blk64_block_bytes;
    const rem = packed_bytes.len % int8_blk64_block_bytes;
    if (rem > 0 and rem < 5) return error.TruncatedBlock;
    const n = full_blocks * int8_blk64_block_size + (if (rem > 0) rem - 4 else 0);
    if (expected_elements) |exp| if (n != exp) return error.ElementCountMismatch;
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    for (0..full_blocks + @intFromBool(rem > 0)) |b| {
        const start = b * int8_blk64_block_size;
        const count = @min(int8_blk64_block_size, n - start);
        const off = b * int8_blk64_block_bytes;
        const scale: f32 = @bitCast(std.mem.readInt(u32, packed_bytes[off..][0..4], .little));
        if (!std.math.isFinite(scale) or scale < 0.0) return error.InvalidScale;
        for (0..count) |i| {
            const val: f32 = @as(f32, @floatFromInt(@as(i8, @bitCast(packed_bytes[off + 4 + i])))) * scale;
            if (!std.math.isFinite(val)) return error.NonFiniteValue;
            out[start + i] = val;
        }
    }
    return out;
}

pub fn encodeBf16(a: Allocator, f32_vals: []const f32) (Allocator.Error || Error)![]u8 {
    const out = try a.alloc(u8, f32_vals.len * 2);
    errdefer a.free(out);
    for (f32_vals, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        const bits: u32 = @bitCast(v);
        var rounded: u16 = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        if ((rounded & 0x7fff) >= 0x7f80) rounded = @as(u16, @truncate((bits >> 16) & 0x8000)) | 0x7f7f;
        std.mem.writeInt(u16, out[i * 2 ..][0..2], rounded, .little);
    }
    return out;
}

pub fn decodeBf16(a: Allocator, packed_bytes: []const u8, expected_elements: ?usize) (Allocator.Error || Error)![]f32 {
    if (packed_bytes.len % 2 != 0) return error.OddBf16Length;
    const n = packed_bytes.len / 2;
    if (expected_elements) |exp| if (n != exp) return error.ElementCountMismatch;
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    for (0..n) |i| {
        const v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, packed_bytes[i * 2 ..][0..2], .little)) << 16);
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        out[i] = v;
    }
    return out;
}

pub fn encodeActivationFrame(a: Allocator, input: FrameInput) (Allocator.Error || Error)![]u8 {
    if (input.version != version) return error.UnsupportedVersion;
    if (input.tree_mask.len > max_tree_mask_bytes) return error.InvalidTreeMaskLength;
    if (input.payload.len != try expectedPayloadBytes(input.seq_len, input.d_model, input.dtype)) return error.PayloadLengthMismatch;
    const body_bytes = std.math.add(usize, input.tree_mask.len, input.payload.len) catch return error.FrameTooLarge;
    const total_bytes = std.math.add(usize, header_bytes, body_bytes) catch return error.FrameTooLarge;
    if (total_bytes > max_frame_bytes) return error.FrameTooLarge;
    const out = try a.alloc(u8, total_bytes);
    errdefer a.free(out);
    @memcpy(out[0..4], &magic);
    out[4] = version;
    out[5] = @backingInt(input.dtype);
    std.mem.writeInt(u16, out[6..8], input.stage_from, .big);
    std.mem.writeInt(u16, out[8..10], input.stage_to, .big);
    @memcpy(out[10..26], &input.circuit_id);
    std.mem.writeInt(u32, out[26..30], input.pos_offset, .big);
    std.mem.writeInt(u32, out[30..34], input.seq_len, .big);
    std.mem.writeInt(u32, out[34..38], input.d_model, .big);
    std.mem.writeInt(u32, out[38..42], @intCast(input.tree_mask.len), .big);
    std.mem.writeInt(u32, out[42..46], @intCast(input.payload.len), .big);
    @memcpy(out[header_bytes .. header_bytes + input.tree_mask.len], input.tree_mask);
    @memcpy(out[header_bytes + input.tree_mask.len ..], input.payload);
    const digest = computeFrameSha256(out[0..digest_offset], out[header_bytes..]);
    if (input.frame_sha256) |given| if (!std.crypto.timing_safe.eql([sha256_bytes]u8, given, digest)) return error.ChecksumMismatch;
    @memcpy(out[digest_offset..header_bytes], &digest);
    return out;
}

pub fn decodeActivationFrame(buf: []const u8) Error!Frame {
    if (buf.len < header_bytes or buf.len > max_frame_bytes) return error.InvalidFrameSize;
    if (!std.mem.eql(u8, buf[0..4], &magic)) return error.InvalidMagic;
    if (buf[4] != version) return error.UnsupportedVersion;
    const dtype = try Dtype.fromCode(buf[5]);
    const seq_len = std.mem.readInt(u32, buf[30..34], .big);
    const d_model = std.mem.readInt(u32, buf[34..38], .big);
    const tree_mask_len = std.mem.readInt(u32, buf[38..42], .big);
    const payload_len = std.mem.readInt(u32, buf[42..46], .big);
    if (tree_mask_len > max_tree_mask_bytes) return error.InvalidTreeMaskLength;
    if (payload_len != try expectedPayloadBytes(seq_len, d_model, dtype)) return error.PayloadLengthMismatch;
    const tree_end = std.math.add(usize, header_bytes, tree_mask_len) catch return error.TruncatedOrTrailing;
    const payload_end = std.math.add(usize, tree_end, payload_len) catch return error.TruncatedOrTrailing;
    if (tree_end > buf.len or payload_end != buf.len) return error.TruncatedOrTrailing;
    const header_digest: [sha256_bytes]u8 = buf[digest_offset..header_bytes].*;
    if (!std.crypto.timing_safe.eql([sha256_bytes]u8, header_digest, computeFrameSha256(buf[0..digest_offset], buf[header_bytes..])))
        return error.ChecksumMismatch;
    return .{
        .version = version,
        .circuit_id = buf[10..26].*,
        .stage_from = std.mem.readInt(u16, buf[6..8], .big),
        .stage_to = std.mem.readInt(u16, buf[8..10], .big),
        .pos_offset = std.mem.readInt(u32, buf[26..30], .big),
        .seq_len = seq_len,
        .d_model = d_model,
        .dtype = dtype,
        .tree_mask = buf[header_bytes..tree_end],
        .payload = buf[tree_end..payload_end],
        .frame_sha256 = header_digest,
    };
}

pub fn dequantizeFramePayload(a: Allocator, frame: Frame) (Allocator.Error || Error)![]f32 {
    const elements = std.math.mul(usize, frame.seq_len, frame.d_model) catch return error.ElementCountOverflow;
    return switch (frame.dtype) {
        .int8_blk64 => dequantizeInt8Blk64(a, frame.payload, elements),
        .bf16 => decodeBf16(a, frame.payload, elements),
    };
}
