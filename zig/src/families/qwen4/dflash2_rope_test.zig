//! Execute translated Metal and CUDA bodies on the contract's exact RoPE fixtures, including cancellation.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const hk = @import("dflash2_host_kernels.zig");
const Host = struct {
    pub const Buffer = []u8;
    pub fn read(_: *@This(), b: Buffer, off: usize, out: []u8) !void {
        @memcpy(out, b[off..][0..out.len]);
    }
    pub fn write(_: *@This(), b: Buffer, off: usize, in: []const u8) !void {
        @memcpy(b[off..][0..in.len], in);
    }
};
const T = @import("arena.zig").Arena(Host).Tensor;
extern fn tf_q4d2_cpu_rope([*]const u16, [*]const i32, [*]const f32, u32, u32, u32, [*]u16) void;
extern fn tf_q4d2_metal_rope([*]const u16, [*]const i32, [*]const f32, u32, u32, u32, [*]u16) void;
const bodies = .{ tf_q4d2_metal_rope, tf_q4d2_cpu_rope };

fn view(words: []u16, rows: usize, width: usize) T {
    return .{ .buffer = std.mem.sliceAsBytes(words), .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}

test "DFlash2 RoPE: all contract cases and key heads equal both translated bodies, with one-ULP controls" {
    var host: Host = .{};
    var oracle: hk.Kernels(Host) = .{ .a = a, .b = &host };
    var positions: [128]u64 = undefined;
    var pos: [128]i32 = undefined;
    for (&positions, &pos, 0..) |*p, *q, i| {
        p.* = ([_]u64{ 0, 1, 2047, 2048, 70000, 1048575, 1048576, 7 })[i % 8];
        q.* = @intCast(p.*);
    }
    for ([_]u32{ 8, 128 }) |rows| for ([_]u32{ 16, 2 }) |heads| for ([_]bool{ false, true }) |nf| {
        const width = heads * 128;
        const words = try a.alloc(u16, rows * width);
        defer a.free(words);
        var rng: std.Random.DefaultPrng = .init(123);
        for (words) |*v| v.* = hk.bf((rng.random().float(f32) - 0.5) * 4);
        if (nf) {
            words[0] = 0x7fc1;
            words[width - 1] = 0x7f80;
            words[width] = 0xff80;
        }
        const original = try a.dupe(u16, words);
        defer a.free(original);
        const want = try a.alloc(u16, words.len);
        defer a.free(want);
        const got = try a.alloc(u16, words.len + 2);
        defer a.free(got);
        const table = try hk.rope_table.build(a, positions[0..rows], 128, 1e7);
        defer a.free(table);
        try oracle.rope(view(words, rows, width), positions[0..rows], heads, 128, 1e7, view(want, rows, width));
        if (heads == 16) try t.expectEqual(@as(u16, 0xb791), want[12505]);
        inline for (bodies) |body| {
            for (0..5) |_| {
                @memset(got, 0xdead);
                body(words.ptr, &pos, table.ptr, rows, heads, 128, got[1..].ptr);
                try t.expectEqualSlices(u16, want, got[1 .. got.len - 1]);
                try t.expectEqual(@as(u16, 0xdead), got[0]);
                try t.expectEqual(@as(u16, 0xdead), got[got.len - 1]);
                try t.expectEqualSlices(u16, original, words);
            }
            if (heads == 16 and !nf) {
                const at = 64 + 2 * (6 * 64 + 25);
                const saved: u32 = @bitCast(table[at]);
                try t.expectEqual(@as(u32, 0xbf2133c5), saved);
                table[at] = @bitCast(saved - 1);
                body(words.ptr, &pos, table.ptr, rows, heads, 128, got[1..].ptr);
                try t.expect(!std.mem.eql(u16, want, got[1 .. got.len - 1]));
                try t.expectEqual(@as(u16, 0xb790), got[1 + 12505]);
                table[at] = @bitCast(saved);
            }
        }
    };
}

test "DFlash2 RoPE: table builder is deterministic and bounds allocation by rows, independent of position" {
    const positions = [_]u64{ 0, 1, 2047, 2048, 70000, 1048575, 1048576, 7 };
    const words = try hk.rope_table.build(a, &positions, 128, 1e7);
    defer a.free(words);
    try t.expectEqual(@as(usize, 64 + 8 * 128), words.len);
    try t.expectEqual(@as(u32, 0x3af19f03), @as(u32, @bitCast(words[25])));
    try t.expectEqual(@as(u32, 0xbf46df15), @as(u32, @bitCast(words[64 + 2 * (6 * 64 + 25) + 1])));
    for (0..5) |_| {
        const again = try hk.rope_table.build(a, &positions, 128, 1e7);
        defer a.free(again);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(words), std.mem.sliceAsBytes(again));
    }
    const too_many: [129]u64 = @splat(0);
    try t.expectError(error.DraftOperatorShape, hk.rope_table.build(a, &too_many, 128, 1e7));
    const high = try hk.rope_table.build(a, &.{std.math.maxInt(i32)}, 512, 1e7);
    defer a.free(high);
    try t.expectEqual(@as(usize, 256 + 512), high.len);
    for ([_]u32{ 0, 3, 514 }) |dim| try t.expectError(error.DraftOperatorShape, hk.rope_table.build(a, &positions, dim, 1e7));
    for ([_]f64{ 0, -1, std.math.inf(f64), std.math.nan(f64) }) |theta| try t.expectError(error.DraftOperatorShape, hk.rope_table.build(a, &positions, 128, theta));
    try t.expectError(error.DraftOperatorShape, hk.rope_table.build(a, &.{}, 128, 1e7));
    try t.expectError(error.DraftOperatorShape, hk.rope_table.build(a, &.{@as(u64, std.math.maxInt(i32)) + 1}, 128, 1e7));
}
