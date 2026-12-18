//! A ModelOpt projection on the device: FP8 or NVFP4 parts, one a weight scale, NVFP4 block scales in 128x4 tiles.
const std = @import("std");
const core = @import("core");
const quant = @import("quant.zig");
const weights = @import("weights.zig");
const Proj = weights.Proj;

fn scalar(u: anytype, name: []const u8, field: []const u8) !f32 {
    var buf: [192]u8 = undefined;
    const t = try u.expect(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, field }), .f32, &.{});
    return std.mem.bytesAsValue(f32, t.bytes[0..4]).*;
}

/// cuBLASLt's VEC16_UE4M3 layout: tiles of 128 rows by 4 scale columns, 32 x (4 x 4) within a tile.
pub fn swizzled(r: usize, c: usize, cols_padded: usize) usize {
    return ((r / 128) * (cols_padded / 4) + c / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
}

pub fn scaleBytes(rows: usize, k: usize) usize {
    return std.mem.alignForward(usize, rows, 128) * std.mem.alignForward(usize, k / 16, 4);
}

/// Members `names` (rows `rows`) sharing one input scale; members with equal weight scales stacked into one part.
pub fn proj(u: anytype, names: []const []const u8, algo: quant.Algo, rows: []const usize, k: usize) !Proj {
    var p: Proj = .{ .algo = algo, .k = k };
    var scales: [3]f32 = undefined;
    for (names, 0..) |n, j| {
        const in_scale = try scalar(u, n, "input_scale");
        if (j == 0) p.in_scale = in_scale else if (in_scale != p.in_scale) return error.UnsharedInputScale;
        scales[j] = try scalar(u, n, if (algo == .fp8) "weight_scale" else "weight_scale_2");
    }
    if (algo == .nvfp4 and k % 16 != 0) return error.NvFp4Shape;
    var col: usize = 0;
    var j: usize = 0;
    while (j < names.len) {
        var end = j + 1;
        while (end < names.len and scales[end] == scales[j]) end += 1;
        var n: usize = 0;
        for (rows[j..end]) |r| n += r;
        p.parts[p.count] = try part(u, names[j..end], algo, rows[j..end], n, k);
        p.parts[p.count].scale = scales[j];
        p.parts[p.count].col = col;
        p.count += 1;
        col += n;
        j = end;
    }
    return p;
}

fn part(u: anytype, names: []const []const u8, algo: quant.Algo, rows: []const usize, n: usize, k: usize) !weights.Part {
    const row_bytes = if (algo == .fp8) k else k / 2;
    const codes = try u.alloc(n * row_bytes);
    var off: usize = 0;
    var buf: [192]u8 = undefined;
    for (names, rows) |name, r| {
        const t = try u.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), if (algo == .fp8) .f8_e4m3 else .u8, &.{ r, row_bytes });
        try codes.upload(off, t.bytes);
        off += t.bytes.len;
    }
    if (algo == .fp8) return .{ .w = codes.ptr, .n = n, .col = 0 };
    const cols = k / 16;
    const cp = std.mem.alignForward(usize, cols, 4);
    const host = try u.gpa.alloc(u8, scaleBytes(n, k));
    defer u.gpa.free(host);
    @memset(host, 0);
    var r0: usize = 0;
    for (names, rows) |name, r| {
        const t = try u.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ r, cols });
        for (0..r) |y| for (0..cols) |x| {
            host[swizzled(r0 + y, x, cp)] = t.bytes[y * cols + x];
        };
        r0 += r;
    }
    const sf = try u.alloc(host.len);
    try sf.upload(0, host);
    return .{ .w = codes.ptr, .sf = sf.ptr, .n = n, .col = 0 };
}

test "swizzled: the 128x4 tile order cuBLASLt reads block scales in" {
    try std.testing.expectEqual(@as(usize, 0), swizzled(0, 0, 8));
    try std.testing.expectEqual(@as(usize, 16), swizzled(1, 0, 8));
    try std.testing.expectEqual(@as(usize, 4), swizzled(32, 0, 8));
    try std.testing.expectEqual(@as(usize, 3), swizzled(0, 3, 8));
    try std.testing.expectEqual(@as(usize, 512), swizzled(0, 4, 8));
    try std.testing.expectEqual(@as(usize, 1024), swizzled(128, 0, 8));
    try std.testing.expectEqual(@as(usize, 256 * 8), scaleBytes(200, 112));
}
