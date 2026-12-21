//! `TF-GRAD/v1` binary pseudo-gradient codec (68B BE header + SHA-256) matching `@tensorfold/forge` `grad-codec.ts`.
const std = @import("std");
const tf_act = @import("tf_act_v1.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic = [4]u8{ 0x54, 0x46, 0x47, 0x52 }; // "TFGR"
pub const version: u8 = 1;
pub const header_bytes: usize = 68;
pub const digest_offset: usize = 36;
pub const max_frame_bytes: usize = 16 * 1024 * 1024;
pub const max_params: u32 = 16_777_216;

pub const Mode = enum(u8) {
    dense_int8_blk64 = 1,
    topk_int8_blk64 = 2,

    pub fn fromCode(code: u8) Error!Mode {
        return switch (code) {
            1 => .dense_int8_blk64,
            2 => .topk_int8_blk64,
            else => error.InvalidMode,
        };
    }
};

pub const Decoded = struct {
    version: u8,
    mode: Mode,
    total_params: u32,
    non_zero_count: u32,
    step_index: u32,
    inner_steps: u32,
    l2_norm: f32,
    values: []f32,
    frame_sha256: [32]u8,

    pub fn deinit(self: *Decoded, a: Allocator) void {
        if (self.values.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.values));
            a.free(self.values);
        }
        self.values = &.{};
    }
};

pub const Error = error{
    InvalidMagic,
    UnsupportedVersion,
    InvalidMode,
    NonZeroReserved,
    InvalidHeader,
    InvalidFrameSize,
    FrameTooLarge,
    LengthMismatch,
    TrailingGarbage,
    ChecksumMismatch,
    NonFiniteNumber,
    InvalidIndices,
    InvalidScale,
    TruncatedBlock,
    ElementCountMismatch,
};

fn expectedPayloadBytes(mode: Mode, count: u32) Error!usize {
    const n: u64 = count;
    const blocks = (n + 63) / 64;
    const quant = std.math.add(u64, blocks * 4, n) catch return error.FrameTooLarge;
    const total = switch (mode) {
        .dense_int8_blk64 => quant,
        .topk_int8_blk64 => std.math.add(u64, n * 4, quant) catch return error.FrameTooLarge,
    };
    return std.math.cast(usize, total) orelse error.FrameTooLarge;
}

fn computeDigest(prefix: []const u8, payload: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update(prefix);
    h.update(payload);
    return h.finalResult();
}

/// Encodes dense f32 pseudo-gradients into a `TF-GRAD/v1` `DENSE_INT8_BLK64` wire frame.
pub fn encodeDense(
    a: Allocator,
    values: []const f32,
    step_index: u32,
    inner_steps: u32,
) (Allocator.Error || Error)![]u8 {
    if (values.len == 0 or values.len > max_params) return error.InvalidHeader;
    if (inner_steps == 0) return error.InvalidHeader;
    const total_params: u32 = @intCast(values.len);
    const payload_len = try expectedPayloadBytes(.dense_int8_blk64, total_params);
    const total_bytes = std.math.add(usize, header_bytes, payload_len) catch return error.FrameTooLarge;
    if (total_bytes > max_frame_bytes) return error.FrameTooLarge;

    var sum_sq: f64 = 0.0;
    for (values) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteNumber;
        const vd: f64 = @floatCast(v);
        sum_sq += vd * vd;
    }
    const l2_norm: f32 = @floatCast(@sqrt(sum_sq));
    if (!std.math.isFinite(l2_norm) or l2_norm < 0.0) return error.NonFiniteNumber;

    const quant = tf_act.quantizeInt8Blk64(a, values) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.NonFiniteValue => error.NonFiniteNumber,
        else => error.InvalidHeader,
    };
    defer {
        std.crypto.secureZero(u8, quant);
        a.free(quant);
    }
    if (quant.len != payload_len) return error.LengthMismatch;

    const out = try a.alloc(u8, total_bytes);
    errdefer {
        std.crypto.secureZero(u8, out);
        a.free(out);
    }
    @memcpy(out[0..4], &magic);
    out[4] = version;
    out[5] = @backingInt(Mode.dense_int8_blk64);
    std.mem.writeInt(u32, out[6..10], total_params, .big);
    std.mem.writeInt(u32, out[10..14], total_params, .big);
    std.mem.writeInt(u32, out[14..18], step_index, .big);
    std.mem.writeInt(u32, out[18..22], inner_steps, .big);
    std.mem.writeInt(u32, out[22..26], @bitCast(l2_norm), .big);
    std.mem.writeInt(u32, out[26..30], @intCast(payload_len), .big);
    @memset(out[30..36], 0);
    @memcpy(out[header_bytes..], quant);
    const digest = computeDigest(out[0..digest_offset], out[header_bytes..]);
    @memcpy(out[digest_offset..header_bytes], &digest);
    return out;
}

/// Decodes and verifies a `TF-GRAD/v1` wire frame (both `DENSE_INT8_BLK64` and `TOPK_INT8_BLK64`).
pub fn decode(a: Allocator, frame: []const u8, expected_total_params: ?u32) (Allocator.Error || Error)!Decoded {
    if (frame.len > max_frame_bytes) return error.FrameTooLarge;
    if (frame.len < header_bytes) return error.InvalidFrameSize;
    if (!std.mem.eql(u8, frame[0..4], &magic)) return error.InvalidMagic;
    if (frame[4] != version) return error.UnsupportedVersion;
    const mode = try Mode.fromCode(frame[5]);
    for (frame[30..36]) |b| if (b != 0) return error.NonZeroReserved;

    const total_params = std.mem.readInt(u32, frame[6..10], .big);
    const non_zero_count = std.mem.readInt(u32, frame[10..14], .big);
    const step_index = std.mem.readInt(u32, frame[14..18], .big);
    const inner_steps = std.mem.readInt(u32, frame[18..22], .big);
    const l2_norm: f32 = @bitCast(std.mem.readInt(u32, frame[22..26], .big));
    const payload_len = std.mem.readInt(u32, frame[26..30], .big);

    if (total_params == 0 or total_params > max_params) return error.InvalidHeader;
    if (expected_total_params) |exp| if (total_params != exp) return error.LengthMismatch;
    if (inner_steps == 0) return error.InvalidHeader;
    if (!std.math.isFinite(l2_norm) or l2_norm < 0.0) return error.NonFiniteNumber;
    switch (mode) {
        .dense_int8_blk64 => if (non_zero_count != total_params) return error.InvalidHeader,
        .topk_int8_blk64 => if (non_zero_count == 0 or non_zero_count > total_params) return error.InvalidHeader,
    }
    const exp_payload = try expectedPayloadBytes(mode, non_zero_count);
    if (payload_len != exp_payload) return error.LengthMismatch;
    const expected_total = std.math.add(usize, header_bytes, exp_payload) catch return error.FrameTooLarge;
    if (frame.len != expected_total) return if (frame.len > expected_total) error.TrailingGarbage else error.LengthMismatch;

    const header_digest: [32]u8 = frame[digest_offset..header_bytes].*;
    const actual_digest = computeDigest(frame[0..digest_offset], frame[header_bytes..]);
    if (!std.crypto.timing_safe.eql([32]u8, header_digest, actual_digest)) return error.ChecksumMismatch;

    const payload = frame[header_bytes..];
    switch (mode) {
        .dense_int8_blk64 => {
            const values = tf_act.dequantizeInt8Blk64(a, payload, total_params) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.InvalidScale => error.InvalidScale,
                error.TruncatedBlock => error.TruncatedBlock,
                error.ElementCountMismatch => error.ElementCountMismatch,
                error.NonFiniteValue => error.NonFiniteNumber,
                else => error.InvalidHeader,
            };
            return .{
                .version = version,
                .mode = mode,
                .total_params = total_params,
                .non_zero_count = non_zero_count,
                .step_index = step_index,
                .inner_steps = inner_steps,
                .l2_norm = l2_norm,
                .values = values,
                .frame_sha256 = header_digest,
            };
        },
        .topk_int8_blk64 => {
            const idx_bytes = @as(usize, non_zero_count) * 4;
            var prev: ?u32 = null;
            for (0..non_zero_count) |i| {
                const idx = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
                if (idx >= total_params) return error.InvalidIndices;
                if (prev) |p| if (idx <= p) return error.InvalidIndices;
                prev = idx;
            }
            const sparse = tf_act.dequantizeInt8Blk64(a, payload[idx_bytes..], non_zero_count) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.InvalidScale => error.InvalidScale,
                error.TruncatedBlock => error.TruncatedBlock,
                error.ElementCountMismatch => error.ElementCountMismatch,
                error.NonFiniteValue => error.NonFiniteNumber,
                else => error.InvalidHeader,
            };
            defer {
                std.crypto.secureZero(u8, std.mem.sliceAsBytes(sparse));
                a.free(sparse);
            }
            const values = try a.alloc(f32, total_params);
            errdefer {
                std.crypto.secureZero(u8, std.mem.sliceAsBytes(values));
                a.free(values);
            }
            @memset(values, 0.0);
            for (0..non_zero_count) |i| {
                const idx = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
                values[idx] = sparse[i];
            }
            return .{
                .version = version,
                .mode = mode,
                .total_params = total_params,
                .non_zero_count = non_zero_count,
                .step_index = step_index,
                .inner_steps = inner_steps,
                .l2_norm = l2_norm,
                .values = values,
                .frame_sha256 = header_digest,
            };
        },
    }
}
