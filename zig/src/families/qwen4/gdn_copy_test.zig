//! Production CUDA convolution-tail copies are checked against raw prefix slices with guard gaps.
const std = @import("std");
const gdn = @import("cuda_gdn.zig");
const a = std.testing.allocator;
const View = struct { buffer: []u8, offset: usize = 0, len: usize };
const Backend = struct {
    calls: usize = 0,
    fail_at: ?usize = null,
    pub fn copy(b: *@This(), dst: []u8, d: usize, src: []u8, s: usize, n: usize) !void {
        b.calls += 1;
        if (b.calls == b.fail_at) return error.PlantedCopy;
        @memcpy(dst[d..][0..n], src[s..][0..n]);
    }
};
test "Qwen4 GDN: actual CUDA owner copies every raw prefix tail with strided guards" {
    for ([_]usize{ 1, 2, 3, 4, 16 }) |rows| {
        const p: gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6, .row_stride = 131088 };
        const z = try gdn.sizes(p);
        const x = try a.alloc(u8, z.projection + 32);
        defer a.free(x);
        const prior = try a.alloc(u8, z.conv_state + 32);
        defer a.free(prior);
        const dest = try a.alloc(u8, try gdn.extent(p, z.conv_state) + 32);
        defer a.free(dest);
        var random = std.Random.DefaultPrng.init(0x367);
        random.random().bytes(x);
        random.random().bytes(prior);
        @memset(dest, 0xa5);
        var b: Backend = .{};
        try gdn.saveConv(&b, p, View{ .buffer = dest, .offset = 16, .len = dest.len - 32 }, View{ .buffer = x, .offset = 16, .len = z.projection }, View{ .buffer = prior, .offset = 16, .len = z.conv_state });
        try std.testing.expectEqual(rows * 3, b.calls);
        const w = z.conv_state / 3;
        for (0..rows) |r| for (0..3) |t| {
            const at = r + t + 1;
            const want = if (at < 3) prior[16 + at * w ..][0..w] else x[16 + (at - 3) * (z.projection / rows) ..][0..w];
            try std.testing.expectEqualSlices(u8, want, dest[16 + r * p.row_stride + t * w ..][0..w]);
        };
        for (dest, 0..) |byte, i| {
            const payload = i >= 16 and i < dest.len - 16 and (i - 16) % p.row_stride < z.conv_state;
            if (!payload) try std.testing.expectEqual(@as(u8, 0xa5), byte);
        }
        const calls = b.calls;
        try std.testing.expectError(error.Qwen4GdnBuffer, gdn.saveConv(&b, p, View{ .buffer = dest, .len = 0 }, View{ .buffer = x, .len = z.projection }, View{ .buffer = prior, .len = z.conv_state }));
        try std.testing.expectEqual(calls, b.calls);
        b.fail_at = calls + 2;
        try std.testing.expectError(error.PlantedCopy, gdn.saveConv(&b, p, View{ .buffer = dest, .len = dest.len - 32 }, View{ .buffer = x, .len = z.projection }, View{ .buffer = prior, .len = z.conv_state }));
    }
}

/// CUDA's storage shape: strided rows as one queued copy.
const Strided = struct {
    calls: usize = 0,
    pub fn copy(b: *@This(), dst: []u8, d: usize, src: []u8, s: usize, n: usize) !void {
        b.calls += 1;
        @memcpy(dst[d..][0..n], src[s..][0..n]);
    }
    pub fn copyRows(b: *@This(), dst: []u8, d: usize, d_pitch: usize, src: []u8, s: usize, s_pitch: usize, n: usize, rows: usize) !void {
        b.calls += 1;
        for (0..rows) |r| @memcpy(dst[d + r * d_pitch ..][0..n], src[s + r * s_pitch ..][0..n]);
    }
};

test "Qwen4 GDN: strided storage saves the same prefix tails and guards in at most six copies, not three a row" {
    for ([_]usize{ 1, 2, 3, 4, 16 }) |rows| {
        const p: gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6, .row_stride = 131088 };
        const z = try gdn.sizes(p);
        const x = try a.alloc(u8, z.projection + 32);
        defer a.free(x);
        const prior = try a.alloc(u8, z.conv_state + 32);
        defer a.free(prior);
        var random = std.Random.DefaultPrng.init(0x7472);
        random.random().bytes(x);
        random.random().bytes(prior);
        var outs: [2][]u8 = undefined;
        for (&outs) |*o| {
            o.* = try a.alloc(u8, try gdn.extent(p, z.conv_state) + 32);
            @memset(o.*, 0xa5);
        }
        defer for (outs) |o| a.free(o);
        var plain: Backend = .{};
        var strided: Strided = .{};
        try gdn.saveConv(&plain, p, View{ .buffer = outs[0], .offset = 16, .len = outs[0].len - 32 }, View{ .buffer = x, .offset = 16, .len = z.projection }, View{ .buffer = prior, .offset = 16, .len = z.conv_state });
        try gdn.saveConv(&strided, p, View{ .buffer = outs[1], .offset = 16, .len = outs[1].len - 32 }, View{ .buffer = x, .offset = 16, .len = z.projection }, View{ .buffer = prior, .offset = 16, .len = z.conv_state });
        try std.testing.expectEqualSlices(u8, outs[0], outs[1]);
        try std.testing.expectEqual(rows * 3, plain.calls);
        const tails = @as(usize, @intFromBool(rows > 2)) + @intFromBool(rows > 1) + @intFromBool(rows > 0);
        try std.testing.expectEqual(@min(rows, 2) + @min(rows, 1) + tails, strided.calls);
    }
}
