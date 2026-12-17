const std = @import("std");
const loader = @import("gguf_loader.zig");

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf16Rne(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    if (bits & 0x7f800000 == 0x7f800000) {
        const upper: u16 = @intCast(bits >> 16);
        return if (bits & 0x007fffff != 0) upper | 0x0040 else upper;
    }
    return @intCast((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn validate(len: usize, count: usize, direction: []const f32, alpha: f32) !void {
    try loader.validateAlpha(alpha);
    if (count == 0 or direction.len == 0 or len % direction.len != 0 or
        len / direction.len != count) return error.InvalidShape;
}

fn widen(comptime T: type, value: T) f32 {
    return if (T == u16) bf16ToF32(value) else value;
}

fn narrow(comptime T: type, value: f32) T {
    return if (T == u16) f32ToBf16Rne(value) else value;
}

fn rowScale(comptime T: type, row: []const T, direction: []const f32, alpha: f32) f32 {
    @setFloatMode(.strict);
    var dot: f32 = 0;
    for (row, direction) |h, d| dot = dot + widen(T, h) * d;
    return alpha * dot;
}

fn foldScale(comptime T: type, streams: []const T, direction: []const f32, alpha: f32) f32 {
    @setFloatMode(.strict);
    var dot: f32 = 0;
    for (direction, 0..) |d, j| {
        var sum: f32 = 0;
        for (0..4) |s| sum = sum + widen(T, streams[s * direction.len + j]);
        const mean: f32 = 0.25 * sum;
        dot = dot + mean * d;
    }
    return alpha * dot;
}

fn projectStreams(
    comptime T: type,
    enabled: bool,
    streams: []T,
    stream_count: usize,
    direction: []const f32,
    alpha: f32,
) !void {
    @setFloatMode(.strict);
    if (!enabled or alpha == 0) return;
    try validate(streams.len, stream_count, direction, alpha);
    if (T == f32 and alpha == 1) {
        for (0..stream_count) |s| {
            const row = streams[s * direction.len ..][0..direction.len];
            const scale = rowScale(T, row, direction, alpha);
            var dot: f32 = 0;
            for (row, direction) |h, d| dot = dot + (h - scale * d) * d;
            if (dot != 0) return error.InexactProjection;
        }
    }
    for (0..stream_count) |s| {
        const row = streams[s * direction.len ..][0..direction.len];
        const scale = rowScale(T, row, direction, alpha);
        for (row, direction) |*h, d| h.* = narrow(T, widen(T, h.*) - scale * d);
    }
}

fn checkFold(streams: []const f32, direction: []const f32, alpha: f32, scale: f32) !void {
    @setFloatMode(.strict);
    var dot: f32 = 0;
    for (direction, 0..) |d, j| {
        const shift: f32 = scale * d;
        var sum: f32 = 0;
        for (0..4) |s| {
            const h = streams[s * direction.len + j];
            const output: f32 = h - shift;
            sum = sum + output;
            for (0..4) |other| {
                const v = streams[other * direction.len + j];
                const other_output: f32 = v - shift;
                if (output - other_output != h - v) return error.InexactProjection;
            }
        }
        const mean: f32 = 0.25 * sum;
        dot = dot + mean * d;
    }
    if (alpha == 1 and dot != 0) return error.InexactProjection;
}

fn projectMeanFold(comptime T: type, enabled: bool, streams: []T, direction: []const f32, alpha: f32) !void {
    @setFloatMode(.strict);
    if (!enabled or alpha == 0) return;
    try validate(streams.len, 4, direction, alpha);
    const width = direction.len;
    const scale = foldScale(T, streams, direction, alpha);
    if (T == f32) try checkFold(streams, direction, alpha, scale);
    for (direction, 0..) |d, j| {
        const shift: f32 = scale * d;
        for (0..4) |s| {
            const h = &streams[s * width + j];
            h.* = narrow(T, widen(T, h.*) - shift);
        }
    }
}

/// At alpha one, success guarantees an exact zero sequential FP32 output dot; refusal is atomic.
pub fn projectStreamsF32(
    enabled: bool,
    streams: []f32,
    stream_count: usize,
    direction: []const f32,
    alpha: f32,
) !void {
    return projectStreams(f32, enabled, streams, stream_count, direction, alpha);
}

/// Success preserves every FP32 pairwise difference and, at alpha one, an exact zero mean dot.
pub fn projectMeanFoldF32(enabled: bool, streams: []f32, direction: []const f32, alpha: f32) !void {
    return projectMeanFold(f32, enabled, streams, direction, alpha);
}

/// Rows use strict FP32 computation and one BF16 RNE conversion; inactive calls touch no buffers.
pub fn projectStreamsBf16(
    enabled: bool,
    streams: []u16,
    stream_count: usize,
    direction: []const f32,
    alpha: f32,
) !void {
    return projectStreams(u16, enabled, streams, stream_count, direction, alpha);
}

/// Four rows share one FP32 mean shift; individual BF16 rounding can change pairwise differences.
pub fn projectMeanFoldBf16(enabled: bool, streams: []u16, direction: []const f32, alpha: f32) !void {
    return projectMeanFold(u16, enabled, streams, direction, alpha);
}
