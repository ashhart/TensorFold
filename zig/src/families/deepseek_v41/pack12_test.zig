//! TF_DSV41_PACK12: what the packers (pack12.zig) write is read back here as the CUDA headers read it.

const std = @import("std");
const p12 = @import("pack12.zig");
const rg = @import("kernels_shapes.zig").rg;
const t = std.testing;

/// pack12.cuh's last_pair, and the three words' own halves.
fn unpack(a: u32, b: u32, c: u32) [8]u16 {
    const low = (a >> 11 & 0x000f000f) | (b >> 7 & ~@as(u32, 0x000f000f));
    const high = (c << 1 & 0x80008000) | (c >> 3 & ~@as(u32, 0x80008000));
    const last = (low & 0x00ff00ff) | (high & ~@as(u32, 0x00ff00ff));
    var out: [8]u16 = undefined;
    for ([4]u32{ a, b, c, last }, 0..) |w, i| {
        out[2 * i] = @truncate(w & 0x87ff);
        out[2 * i + 1] = @truncate(w >> 16 & 0x87ff);
    }
    return out;
}

fn word(bytes: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, bytes[at..][0..4], .little);
}

/// PackedRow: each value as fp32, the code times the lane's power of two, or the group kept in BF16.
fn readGate(bytes: []const u8, E: usize, out: []f32) void {
    for (0..E) |e| for (0..32) |lane| {
        const head = bytes[e * 64 ..][0..64];
        const scale: f32 = @bitCast(@as(u32, head[lane]) << 23);
        for (0..5) |g| for (0..4) |v| {
            const to = out[e * rg.D + ((g * 4 + v) * 32 + lane) * 8 ..][0..8];
            const wide = word(head, 32);
            if (wide >> @intCast(g) & 1 != 0) {
                const before = word(head, 36) + @popCount(wide & ((@as(u32, 1) << @intCast(g)) - 1));
                const at = E * (64 + 7680) + before * 2048 + v * 512 + lane * 16;
                for (to, 0..) |*y, i| y.* = @bitCast(@as(u32, std.mem.readInt(u16, bytes[at + 2 * i ..][0..2], .little)) << 16);
                continue;
            }
            var w: [3]u32 = undefined;
            for (&w, 3 * v..) |*x, k| x.* = word(bytes, E * 64 + e * 7680 + (3 * g + k / 4) * 512 + lane * 16 + k % 4 * 4);
            for (to, unpack(w[0], w[1], w[2])) |*y, c| y.* = @as(f32, @bitCast(@as(u32, c) << 16)) * scale;
        };
    };
}

/// PackedFn: the values as laid in shared memory, the odd ones over what their codes gave.
fn readMixer(bytes: []const u8, lines: usize, out: []u16) void {
    for (0..160) |i| {
        const tile = bytes[i * (128 * lines + 36 * 128) ..];
        const codes = tile[128 * lines ..];
        for (0..128) |th| {
            var w: [9]u32 = undefined;
            for (w[0..8], 0..) |*x, k| x.* = word(codes, (k / 4 * 128 + th) * 16 + k % 4 * 4);
            w[8] = word(codes, 4096 + th * 4);
            for (0..3) |v| {
                const low = word(tile, (th >> 4) * 4) >> @intCast(8 * v) & 255;
                const at = ((th >> 4) + 8 * v) * p12.mixer.columns + i * 128 + (th & 15) * 8;
                for (out[at..][0..8], unpack(w[3 * v], w[3 * v + 1], w[3 * v + 2])) |*y, c| y.* = c + @as(u16, @intCast(low << 7));
            }
        }
        for (0..32 * lines - 8) |k| {
            const odd = word(tile, 32 + 4 * k);
            const at = odd & 0xffff;
            if (at < p12.mixer.kinds * 128) out[(at >> 7) * p12.mixer.columns + i * 128 + (at & 127)] = @intCast(odd >> 16);
        }
    }
}

/// Packs and reads back `w`; every bit must return. The groups kept in BF16, or null: refused.
fn gateTrip(w: []const u16) !?usize {
    const p = try p12.gate.pack(t.allocator, w) orelse return null;
    defer t.allocator.free(p.bytes);
    const E = w.len / rg.D;
    try t.expectEqual(E * 7744 + p.kept * 2048, p.bytes.len);
    try t.expect(p.bytes.len <= p12.gate.most(E));
    const back = try t.allocator.alloc(f32, w.len);
    defer t.allocator.free(back);
    readGate(p.bytes, E, back);
    for (w, back) |x, y| try t.expectEqual(@as(u32, x) << 16, @as(u32, @bitCast(y)));
    return p.kept;
}

const Mixed = struct { lines: u8, odd: usize };

fn mixerTrip(w: []const u16) !?Mixed {
    const p = try p12.mixer.pack(t.allocator, w) orelse return null;
    defer t.allocator.free(p.bytes);
    try t.expectEqual(p12.mixer.bytes(p.lines), p.bytes.len);
    const back = try t.allocator.alloc(u16, w.len);
    defer t.allocator.free(back);
    readMixer(p.bytes, p.lines, back);
    try t.expectEqualSlices(u16, w, back);
    return .{ .lines = p.lines, .odd = p.odd };
}

/// A gate's weight as the checkpoint has them: fp16, normally distributed about zero.
fn weight(r: std.Random) u16 {
    const v: f16 = @floatCast(r.floatNorm(f64) / 64);
    return @intCast(@as(u32, @bitCast(@as(f32, v))) >> 16);
}

test "pack12: a gate's every value comes back bit for bit, of ordinary weights and of extremes" {
    const E = 40;
    const w = try t.allocator.alloc(u16, E * rg.D);
    defer t.allocator.free(w);
    var prng = std.Random.DefaultPrng.init(12);
    const r = prng.random();
    for (w) |*x| x.* = weight(r);
    try t.expectEqual(0, (try gateTrip(w)).?);
    // zeros of either sign, fp16's smallest number, the largest a lane's scale stands for, BF16's subnormal numbers
    @memset(w[0..rg.D], 0);
    @memset(w[rg.D..][0..rg.D], 0x8000);
    @memset(w[2 * rg.D ..][0..rg.D], 0x3380);
    @memset(w[3 * rg.D ..][0..rg.D], 0x477f);
    for (w[4 * rg.D ..][0..rg.D]) |*x| x.* = r.int(u16) & 0x807f;
    try t.expectEqual(0, (try gateTrip(w)).?);
    // the smallest and the largest number in one group, an infinity, a NaN: three groups stay as they are
    w[5 * rg.D + 7] = 0x0001;
    w[5 * rg.D + 7 + 256] = 0x7f7f;
    w[6 * rg.D + 1024] = 0x7f80;
    w[7 * rg.D + 2048] = 0xffc1;
    try t.expectEqual(3, (try gateTrip(w)).?);
    // rows that span the whole range: more groups than are worth it
    for (w[0 .. 20 * rg.D]) |*x| x.* = r.int(u16);
    try t.expectEqual(null, try gateTrip(w));
    try t.expectError(error.Shape, p12.gate.pack(t.allocator, w[1..]));
}

test "pack12: a mixer's every value comes back bit for bit, with none, some and too many beside the codes" {
    const w = try t.allocator.alloc(u16, p12.mixer.kinds * p12.mixer.columns);
    defer t.allocator.free(w);
    @memset(w, 0);
    try t.expectEqual(Mixed{ .lines = 1, .odd = 0 }, (try mixerTrip(w)).?);
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();
    for (w) |*x| x.* = 0x3000 | (r.int(u16) & 0x87ff); // sixteen binades exactly
    try t.expectEqual(Mixed{ .lines = 1, .odd = 0 }, (try mixerTrip(w)).?);
    for (w) |*x| x.* = 0x7800 | (r.int(u16) & 0x87ff); // the largest, infinities and NaNs among them
    try t.expectEqual(Mixed{ .lines = 1, .odd = 0 }, (try mixerTrip(w)).?);
    for (w) |*x| x.* = r.int(u16) & 0x87ff; // the smallest: zeros and subnormal numbers
    try t.expectEqual(Mixed{ .lines = 1, .odd = 0 }, (try mixerTrip(w)).?);
    // the first tile's last kind with 24, 25, 56, 57, 88, 89, 120 and 121 values out of reach
    for (w) |*x| x.* = 0x3000 | (r.int(u16) & 0x87ff);
    for ([_][2]u8{ .{ 24, 1 }, .{ 25, 2 }, .{ 56, 2 }, .{ 57, 3 }, .{ 88, 3 }, .{ 89, 4 }, .{ 120, 4 }, .{ 121, 0 } }) |c| {
        for (0..c[0]) |k| w[(k % 3) * p12.mixer.columns + k] = if (k & 1 == 0) 0x0000 else 0xffff;
        const got = try mixerTrip(w);
        if (c[1] == 0) try t.expectEqual(null, got) else try t.expectEqual(Mixed{ .lines = c[1], .odd = c[0] }, got.?);
    }
    try t.expectError(error.Shape, p12.mixer.pack(t.allocator, w[1..]));
}
