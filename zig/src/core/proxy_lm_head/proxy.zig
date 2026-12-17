//! Group-scaled signed INT4 proxy rows: codes -7..7 packed two per byte, one f32 scale per group.
const std = @import("std");
const cert = @import("certificate.zig");

pub const Error = error{BadShape};

pub fn groupCount(dim: usize, group: usize) usize {
    return (dim + group - 1) / group;
}

/// Bytes one proxy row occupies: nibble codes plus one f32 scale per group.
pub fn rowBytes(dim: usize, group: usize) usize {
    return (dim + 1) / 2 + 4 * groupCount(dim, group);
}

/// Quantizes a BF16 row; a non-finite group gets a NaN scale, which the certificate then refuses.
pub fn quantizeRow(w: []const u16, group: usize, codes: []u8, scales: []f32) Error!void {
    if (group == 0 or codes.len != (w.len + 1) / 2) return error.BadShape;
    if (scales.len != groupCount(w.len, group)) return error.BadShape;
    @memset(codes, 0);
    for (scales, 0..) |*scale, g| {
        const part = w[g * group .. @min(w.len, (g + 1) * group)];
        var peak: f32 = 0;
        var finite = true;
        for (part) |word| {
            const v = cert.bf16(word);
            finite = finite and std.math.isFinite(v);
            peak = @max(peak, @abs(v));
        }
        scale.* = if (!finite) std.math.nan(f32) else peak / 7.0;
        for (part, g * group..) |word, j| {
            const q: f32 = if (scale.* > 0) @round(cert.bf16(word) / scale.*) else 0;
            const code: i8 = if (std.math.isFinite(q)) @intFromFloat(std.math.clamp(q, -7, 7)) else 0;
            const nibble: u8 = @as(u8, @bitCast(code)) & 0x0f;
            codes[j / 2] |= if (j % 2 == 0) nibble else nibble << 4;
        }
    }
}

/// Decodes a proxy row into the f32 values ŵ the proxy scores and the residual certificate both use.
pub fn dequantizeRow(codes: []const u8, scales: []const f32, group: usize, out: []f32) Error!void {
    if (group == 0 or codes.len != (out.len + 1) / 2) return error.BadShape;
    if (scales.len != groupCount(out.len, group)) return error.BadShape;
    for (out, 0..) |*v, j| {
        const byte = codes[j / 2];
        const nibble: u8 = if (j % 2 == 0) byte & 0x0f else byte >> 4;
        const code: i8 = @as(i8, @bitCast(nibble << 4)) >> 4;
        v.* = @as(f32, @floatFromInt(code)) * scales[j / group];
    }
}

test "INT4 proxy rows round trip codes, signs and odd tails" {
    const t = std.testing;
    const w = [_]u16{ 0x3f80, 0xbf80, 0x4000, 0, 0x3f00 };
    var codes: [3]u8 = undefined;
    var scales: [2]f32 = undefined;
    try quantizeRow(&w, 4, &codes, &scales);
    var back: [5]f32 = undefined;
    try dequantizeRow(&codes, &scales, 4, &back);
    try t.expectEqual(@as(f32, 2.0 / 7.0), scales[0]);
    try t.expectEqual(@as(f32, 2.0), back[2]);
    try t.expect(back[1] < 0 and @abs(back[1] + 1.0) <= scales[0] * 0.5001);
    try t.expectApproxEqAbs(@as(f32, 0.5), back[4], 1e-6);
    try t.expectEqual(@as(usize, 3 + 8), rowBytes(5, 4));
    try t.expectError(error.BadShape, quantizeRow(&w, 0, &codes, &scales));
}
