//! Host proofs of Kimi K3.1's tap planes and verify limits: exact bf16 planes, nothing when off, refusals held.
const std = @import("std");
const r = @import("bf16_round");
const config = @import("config.zig");
const taps = @import("taps.zig");
const expectError = std.testing.expectError;

const k31_json = @embedFile("fixtures/k31-config.json");

/// A cut-down K3.1 graph (DSA on, so the 2047-token cap applies): 8 layers of width 16.
const synthetic: config.Config = .{ .dsa = .{}, .hidden = 16, .layers = 8 };
const tapped = [_]u32{ 1, 3, 6 };
const rows_max: u32 = 5;
const rows: u32 = 3;
const untouched: u16 = 0xdead;

/// bf16 bits from a counter: a sign, an exponent in [-20, 20], 7 mantissa bits; f64 holds every pair sum exactly.
fn value(layer: u32, plane: u32, i: usize) u16 {
    var z: u64 = (@as(u64, layer) << 40) ^ (@as(u64, plane) << 32) ^ i;
    z = (z +% 0x9e3779b97f4a7c15) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    const e: u16 = @intCast(127 - 20 + z % 41);
    return @intCast((((z >> 8) & 1) << 15) | (@as(u64, e) << 7) | ((z >> 16) & 0x7f));
}

/// Row 0's columns: rounding ties to even both ways, exact cancellation to +0, and a carry into the next binade.
const edges = [_][2]u16{ .{ 0x3f80, 0x3b80 }, .{ 0x3f80, 0x3c40 }, .{ 0x4049, 0xc049 }, .{ 0x3fff, 0x3c00 }, .{ 0xbf80, 0xbb80 } };

fn rowsOf(layer: u32, which: u32) [rows_max * synthetic.hidden]u16 {
    var out: [rows_max * synthetic.hidden]u16 = undefined;
    for (&out, 0..) |*v, i| v.* = value(layer, which, i);
    for (edges, 0..) |pair, col| out[col] = pair[which];
    return out;
}

/// A layer's output as its plane must hold it: the exact f64 sum rounded once to bf16 (an independent oracle).
fn oracle(p: u16, d: u16) u16 {
    const exact = @as(f64, r.value(p)) + @as(f64, r.value(d));
    return r.bits(@floatCast(r.bf16(exact)));
}

/// A host stage: each layer leaves its prefix and delta, the tap step runs after it, the residual carries on.
fn stage(layout: ?taps.Layout, planes: []u16, out: *[rows_max * synthetic.hidden]u16) void {
    out.* = rowsOf(0, 0);
    for (0..synthetic.layers) |li| {
        const i: u32 = @intCast(li);
        const delta = rowsOf(i, 1);
        if (layout) |l| taps.capture(&l, planes, i, out, &delta, rows);
        for (out, delta) |*o, d| o.* = taps.add(o.*, d);
    }
}

test "Kimi K3.1 taps: the DFlash2 layout over the release config" {
    const c = try config.parse(std.testing.allocator, k31_json);
    try std.testing.expect(c.dsa != null and c.layers == 93 and c.hidden == 7168);
    const l = try taps.Layout.init(&c, &taps.dflash2, 256);
    try std.testing.expectEqualSlices(u32, &.{ 19, 37, 66, 78, 90 }, l.layers());
    try std.testing.expectEqual(@as(usize, 256 * 7168 * 2), l.plane());
    try std.testing.expectEqual(@as(usize, 5 * 256 * 7168 * 2), l.bytes());
    for (0..5) |j| try std.testing.expectEqual(j * l.plane(), l.offset(@intCast(j)));
    for (taps.dflash2, 0..) |layer, j| try std.testing.expectEqual(@as(?u32, @intCast(j)), l.slot(layer));
    for ([_]u32{ 0, 18, 20, 36, 38, 89, 91, 92 }) |layer| try std.testing.expectEqual(@as(?u32, null), l.slot(layer));
    _ = try taps.Layout.init(&c, &taps.dspark, 256);
    try std.testing.expectEqual(@as(usize, 0), taps.bytesFor(null));
    try std.testing.expectEqual(l.bytes(), taps.bytesFor(l));
    try std.testing.expectEqual(@as(u32, 16), taps.window);
}

test "Kimi K3.1 taps: layouts outside the graph, out of order or unsized are refused by name" {
    const c = try config.parse(std.testing.allocator, k31_json);
    try expectError(error.KimiTapCount, taps.Layout.init(&c, &.{}, 256));
    try expectError(error.KimiTapCount, taps.Layout.init(&c, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 256));
    _ = try taps.Layout.init(&c, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, 256);
    try expectError(error.KimiTapOrder, taps.Layout.init(&c, &.{ 37, 19 }, 256));
    try expectError(error.KimiTapOrder, taps.Layout.init(&c, &.{ 19, 19 }, 256));
    try expectError(error.KimiTapLayer, taps.Layout.init(&c, &.{ 19, 93 }, 256));
    _ = try taps.Layout.init(&c, &.{ 0, 92 }, 256);
    try expectError(error.KimiTapRows, taps.Layout.init(&c, &taps.dflash2, 0));
    var odd = c;
    odd.hidden = 7170;
    try expectError(error.KimiTapWidth, taps.Layout.init(&odd, &taps.dflash2, 256));
    odd.hidden = 0;
    try expectError(error.KimiTapWidth, taps.Layout.init(&odd, &taps.dflash2, 256));
}

test "Kimi K3.1 taps: each plane holds its layer's prefix + delta bytes exactly, and nothing past the round's rows" {
    const l = try taps.Layout.init(&synthetic, &tapped, rows_max);
    const planes = try std.testing.allocator.alloc(u16, l.bytes() / 2);
    defer std.testing.allocator.free(planes);
    @memset(planes, untouched);
    var out: [rows_max * synthetic.hidden]u16 = undefined;
    stage(l, planes, &out);
    var residual = rowsOf(0, 0);
    var want: [tapped.len][rows_max * synthetic.hidden]u16 = undefined;
    for (0..synthetic.layers) |li| {
        const delta = rowsOf(@intCast(li), 1);
        for (tapped, 0..) |layer, j| if (layer == li) {
            @memset(&want[j], untouched);
            for (want[j][0 .. rows * synthetic.hidden], residual[0 .. rows * synthetic.hidden], delta[0 .. rows * synthetic.hidden]) |*w, p, d|
                w.* = oracle(p, d);
        };
        for (&residual, delta) |*p, d| p.* = oracle(p.*, d);
    }
    try std.testing.expectEqualSlices(u16, &residual, &out);
    for (0..tapped.len) |j| try std.testing.expectEqualSlices(u16, &want[j], planes[l.offset(@intCast(j)) / 2 ..][0 .. l.plane() / 2]);
    // edge pairs by value: 1 + 2^-8 ties to 1, 1 + 3 * 2^-8 ties to 1 + 2^-6, x - x is +0, a carry, a negative tie
    const sums = [_]u16{ 0x3f80, 0x3f82, 0x0000, 0x4000, 0xbf80 };
    for (edges, sums) |pair, sum| try std.testing.expectEqual(sum, taps.add(pair[0], pair[1]));
}

test "Kimi K3.1 taps: off, the stage's rows are byte-identical and the taps allocate nothing" {
    const l = try taps.Layout.init(&synthetic, &tapped, rows_max);
    var on: [rows_max * synthetic.hidden]u16 = undefined;
    var off: [rows_max * synthetic.hidden]u16 = undefined;
    const planes = try std.testing.allocator.alloc(u16, l.bytes() / 2);
    defer std.testing.allocator.free(planes);
    stage(l, planes, &on);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const none = try failing.allocator().alloc(u16, taps.bytesFor(null) / 2);
    defer failing.allocator().free(none);
    stage(null, none, &off);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&on), std.mem.sliceAsBytes(&off));
    try std.testing.expectEqual(@as(usize, 0), failing.allocations);
}

test "Kimi K3.1 verify limits: 16-row windows, the 2047-token cap with drafted rows, chains only, exact rollback" {
    const c = try config.parse(std.testing.allocator, k31_json);
    try taps.admitWindow(&c, 0, 1);
    try taps.admitWindow(&c, 0, 16);
    try expectError(error.KimiWindow, taps.admitWindow(&c, 0, 17));
    try expectError(error.KimiWindow, taps.admitWindow(&c, 0, 0));
    try taps.admitWindow(&c, 2031, 16);
    try expectError(error.K31ContextLimit, taps.admitWindow(&c, 2032, 16));
    try taps.admitWindow(&c, 2046, 1);
    try expectError(error.K31ContextLimit, taps.admitWindow(&c, 2047, 1));
    const legacy: config.Config = .{};
    try taps.admitWindow(&legacy, 65536, 16);
    try expectError(error.KimiWindow, taps.admitWindow(&legacy, 65536, 17));
    try taps.chain(&.{0}, 1);
    try taps.chain(&.{ 0, 1, 2 }, 3);
    try taps.chain(&.{ 0, 1 }, 16);
    try expectError(error.KimiWindow, taps.chain(&.{}, 3));
    try expectError(error.KimiWindow, taps.chain(&.{ 0, 1, 2, 3 }, 3));
    try expectError(error.KimiTreeUnsupported, taps.chain(&.{ 0, 2 }, 3));
    try expectError(error.KimiTreeUnsupported, taps.chain(&.{1}, 3));
    try std.testing.expectEqual(@as(u32, 23), taps.keptPosition(17, 6, 6));
    try std.testing.expectEqual(@as(u32, 19), taps.keptPosition(17, 6, 2));
    try std.testing.expectEqual(@as(u32, 20), taps.keptPosition(19, 1, 1));
}
