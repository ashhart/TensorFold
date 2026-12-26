// ! Literal three/four-rank witnesses for intermediate rounding and fp32 rank order, including the host transport.
const std = @import("std");
const reference = @import("reference.zig");
const host = @import("host.zig");
const collective = @import("collective.zig");

const Fixture = struct {
    inputs: [4][4]u8,
    want: [4]u8,
    reordered: [4]u8,

    fn pair(a: u16, b: u16) [4]u8 {
        var out: [4]u8 = undefined;
        std.mem.writeInt(u16, out[0..2], a, .little);
        std.mem.writeInt(u16, out[2..4], b, .little);
        return out;
    }

    fn of(world: usize, t: collective.DType) Fixture {
        // Column 0 loses half-ulps if rounded per rank; column 1 loses tiny addends in fp32 until large cancels.
        const bf = t == .bf16;
        const one: u16 = if (bf) 0x3f80 else 0x3c00;
        const half: u16 = if (bf) 0x3b80 else 0x1000;
        const large: u16 = if (bf) 0x4c00 else 0x7800;
        const tiny: u16 = if (bf) 0x3f80 else 0x1400;
        const twice: u16 = if (bf) 0x4000 else 0x1800;
        const thrice: u16 = if (bf) 0x4040 else 0x1a00;
        return .{
            .inputs = .{ pair(one, large), pair(half, tiny), pair(half, large | 0x8000), pair(half, twice) },
            .want = pair(one + @as(u16, if (world == 3) 1 else 2), if (world == 3) 0 else twice),
            .reordered = pair(one + @as(u16, if (world == 3) 1 else 2), if (world == 3) tiny else thrice),
        };
    }
};

fn checkReference(world: usize) !void {
    for ([_]collective.DType{ .bf16, .f16 }) |t| {
        const f = Fixture.of(world, t);
        var views: [4][]const u8 = undefined;
        for (0..world) |r| views[r] = &f.inputs[r];
        var got: [4]u8 = undefined;
        reference.reduce(&got, views[0..world], t, .sum);
        try std.testing.expectEqualSlices(u8, &f.want, &got);
        var per_rank = f.inputs[0];
        for (views[1..world]) |input| reference.accumulate(&per_rank, input, t, .sum);
        try std.testing.expect(!std.mem.eql(u8, got[0..2], per_rank[0..2]));
        std.mem.swap([]const u8, &views[1], &views[2]);
        reference.reduce(&got, views[0..world], t, .sum);
        try std.testing.expectEqualSlices(u8, &f.reordered, &got);
        try std.testing.expect(!std.mem.eql(u8, f.want[2..4], got[2..4]));
    }
}

const HostCase = struct {
    f: Fixture,
    t: collective.DType,
    fn go(c: collective.Collective, rank: u32, self: *@This()) !void {
        var input = self.f.inputs[rank];
        var out: [4]u8 = undefined;
        try c.allReduce(@intFromPtr(&input), @intFromPtr(&out), 2, self.t, .sum, null);
        try std.testing.expectEqualSlices(u8, &self.f.want, &out);
        try c.allReduce(@intFromPtr(&input), @intFromPtr(&input), 2, self.t, .sum, null);
        try std.testing.expectEqualSlices(u8, &self.f.want, &input);
    }
};

fn checkHost(world: u32) !void {
    for ([_]collective.DType{ .bf16, .f16 }) |t| {
        var c: HostCase = .{ .f = Fixture.of(world, t), .t = t };
        try host.run(world, &c, HostCase.go);
    }
}

test "half sum: three-rank reference rounds once in fp32 rank order" {
    try checkReference(3);
}
test "half sum: four-rank reference rounds once in fp32 rank order" {
    try checkReference(4);
}
test "half sum: three-rank host transport matches literal bits out of place and in place" {
    try checkHost(3);
}
test "half sum: four-rank host transport matches literal bits out of place and in place" {
    try checkHost(4);
}

test "half sum: one rank preserves every bit and two ranks keep the binary operation's bits" {
    const patterns = [_]u16{ 0, 0x8000, 1, 0x8001, 0x3f80, 0x7c00, 0x7f80, 0x7fff, 0xffff };
    for ([_]collective.DType{ .bf16, .f16 }) |t| for (patterns) |left| for (patterns) |right| {
        const a = Fixture.pair(left, right);
        const b = Fixture.pair(right, left);
        var got: [4]u8 = undefined;
        reference.reduce(&got, &.{&a}, t, .sum);
        try std.testing.expectEqualSlices(u8, &a, &got);
        var binary = a;
        reference.accumulate(&binary, &b, t, .sum);
        reference.reduce(&got, &.{ &a, &b }, t, .sum);
        try std.testing.expectEqualSlices(u8, &binary, &got);
    };
}

/// One rank's sum as the mailbox kernel forms it: every shard in rank order, this rank's from its own buffer and the...
fn kernelSum(out: []u8, own: []const u8, inbox: []const []const u8, rank: usize, t: collective.DType) void {
    @setFloatMode(.strict);
    const size = t.size();
    for (0..out.len / size) |i| {
        var acc: f32 = 0;
        for (inbox, 0..) |copy, r| {
            const src = if (r == rank) own else copy;
            const x: f32 = if (t == .bf16) reference.bf16ToF32(std.mem.readInt(u16, src[2 * i ..][0..2], .little)) else @bitCast(std.mem.readInt(u32, src[4 * i ..][0..4], .little));
            acc = if (r == 0) x else acc + x;
        }
        if (t == .bf16) std.mem.writeInt(u16, out[2 * i ..][0..2], reference.f32ToBf16(acc), .little) else std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(acc), .little);
    }
}

test "mailbox sum: 2 to 8 ranks, each staging its own shard locally, get reference.reduce's bits on every rank" {
    const n = 4096;
    var bufs: [8][n]u8 = undefined;
    var inbox: [8][n]u8 = undefined;
    var got: [n]u8 = undefined;
    var want: [n]u8 = undefined;
    for ([_]collective.DType{ .f32, .bf16 }) |t| for (2..9) |world| {
        var views: [8][]const u8 = undefined;
        var copies: [8][]const u8 = undefined;
        for (0..world) |r| {
            reference.fill(&bufs[r], t, @intCast(r), 0x6d61_696c + world);
            inbox[r] = bufs[r];
            views[r] = &bufs[r];
            copies[r] = &inbox[r];
        }
        reference.reduce(&want, views[0..world], t, .sum);
        for (0..world) |rank| {
            kernelSum(&got, &bufs[rank], copies[0..world], rank, t);
            try std.testing.expectEqualSlices(u8, &want, &got);
        }
        // at two ranks the sum is the binary operation's bits (the two-rank kernel's add_bf16x2 / add_f32)
        if (world == 2) {
            var binary = bufs[0];
            reference.accumulate(&binary, &bufs[1], t, .sum);
            try std.testing.expectEqualSlices(u8, &binary, &want);
        }
        // the order is part of the answer: the reversed fp32 fold differs somewhere above two ranks
        if (world > 2 and t == .f32) {
            var reversed: [8][]const u8 = undefined;
            for (0..world) |r| reversed[r] = views[world - 1 - r];
            var other: [n]u8 = undefined;
            reference.reduce(&other, reversed[0..world], t, .sum);
            try std.testing.expect(!std.mem.eql(u8, &want, &other));
        }
    };
}

test "mailbox sum: rank 0's value starts the fold, so a lone negative zero keeps its sign" {
    var neg: [4]u8 = undefined;
    std.mem.writeInt(u32, &neg, @bitCast(@as(f32, -0.0)), .little);
    var got: [4]u8 = undefined;
    kernelSum(&got, &neg, &.{ &neg, &neg, &neg }, 1, .f32);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), std.mem.readInt(u32, &got, .little));
    var want: [4]u8 = undefined;
    reference.reduce(&want, &.{ &neg, &neg, &neg }, .f32, .sum);
    try std.testing.expectEqualSlices(u8, &want, &got);
}

fn f32Word(x: f32) [4]u8 {
    var out: [4]u8 = undefined;
    std.mem.writeInt(u32, &out, @bitCast(x), .little);
    return out;
}

fn bfWord(h: u16) [2]u8 {
    var out: [2]u8 = undefined;
    std.mem.writeInt(u16, &out, h, .little);
    return out;
}

fn readF32(buf: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, buf[0..4], .little));
}

fn readU16(buf: []const u8) u16 {
    return std.mem.readInt(u16, buf[0..2], .little);
}

fn rmsNorm(x: []const f32, out: []f32) void {
    @setFloatMode(.strict);
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    const inv: f32 = 1.0 / @sqrt(sum / @as(f32, @floatFromInt(x.len)));
    for (x, 0..) |v, i| out[i] = v * inv;
}

test "tp contract C1: a column split repeats no sum, a row split sums the rank partials in rank order" {
    @setFloatMode(.strict);
    const x = [_]f32{ 1.0e7, 0.1, -1.0e7, 0.7 };
    var serial: f32 = 0;
    for (x) |v| serial += v;
    try std.testing.expectEqual(@as(u32, 0x3f333333), @as(u32, @bitCast(serial)));
    var partials = [_][4]u8{ f32Word(0), f32Word(0) };
    for (0..2) |r| {
        var acc: f32 = 0;
        for (x[2 * r ..][0..2]) |v| acc += v;
        partials[r] = f32Word(acc);
    }
    var views: [2][]const u8 = .{ &partials[0], &partials[1] };
    var sum: [4]u8 = undefined;
    reference.reduce(&sum, &views, .f32, .sum);
    try std.testing.expectEqual(@as(u32, 0x3f800000), std.mem.readInt(u32, &sum, .little));
    try std.testing.expect(!std.mem.eql(u8, &partials[0], &sum));
    var column: f32 = 0;
    for (x) |v| column += v;
    try std.testing.expectEqual(@as(u32, 0x3f333333), @as(u32, @bitCast(column)));
}

test "tp contract C2: prompt bf16 partial transport is a named exception; decode f32 partials keep the bit" {
    @setFloatMode(.strict);
    const tiny: f32 = @bitCast(@as(u32, 0x3ca01000));
    const f32_inputs = [_][4]u8{ f32Word(1.5), f32Word(tiny) };
    var f32_views: [2][]const u8 = undefined;
    for (&f32_inputs, 0..) |*input, r| f32_views[r] = input;
    var sum: [4]u8 = undefined;
    reference.reduce(&sum, &f32_views, .f32, .sum);
    try std.testing.expectEqual(@as(u32, 0x3fc28040), std.mem.readInt(u32, &sum, .little));
    const f32_out = reference.f32ToBf16(readF32(&sum));
    try std.testing.expectEqual(@as(u16, 0x3fc3), f32_out);
    const bf_inputs = [_][2]u8{ bfWord(reference.f32ToBf16(1.5)), bfWord(reference.f32ToBf16(tiny)) };
    var bf_views: [2][]const u8 = undefined;
    for (&bf_inputs, 0..) |*input, r| bf_views[r] = input;
    var bf_out: [2]u8 = undefined;
    reference.reduce(&bf_out, &bf_views, .bf16, .sum);
    try std.testing.expectEqual(@as(u16, 0x3fc2), readU16(&bf_out));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&f32_out), std.mem.asBytes(&bf_out)));
}

test "tp contract C3: f32 partials sum rank 0 first in one chain, and swapping two ranks changes the bits" {
    @setFloatMode(.strict);
    const inputs = [_][4]u8{ f32Word(16777216.0), f32Word(1.0), f32Word(-16777216.0) };
    var views: [3][]const u8 = undefined;
    for (&inputs, 0..) |*input, r| views[r] = input;
    var got: [4]u8 = undefined;
    reference.reduce(&got, &views, .f32, .sum);
    try std.testing.expectEqual(@as(u32, 0x00000000), std.mem.readInt(u32, &got, .little));
    std.mem.swap([]const u8, &views[1], &views[2]);
    reference.reduce(&got, &views, .f32, .sum);
    try std.testing.expectEqual(@as(u32, 0x3f800000), std.mem.readInt(u32, &got, .little));
}

test "tp contract C4: one shared scale multiplies the rank-order sum, not each rank's partial" {
    @setFloatMode(.strict);
    const scale: f32 = 3.0;
    const inputs = [_][4]u8{ f32Word(1.0e7), f32Word(-1.0e7), f32Word(0.1), f32Word(0.7) };
    var views: [4][]const u8 = undefined;
    for (&inputs, 0..) |*input, r| views[r] = input;
    var sum: [4]u8 = undefined;
    reference.reduce(&sum, &views, .f32, .sum);
    const once = f32Word(readF32(&sum) * scale);
    try std.testing.expectEqual(@as(u32, 0x4019999a), std.mem.readInt(u32, &once, .little));
    var per_rank: [4]u8 = f32Word(0.0);
    for (views) |input| {
        var scaled = f32Word(readF32(input) * scale);
        reference.accumulate(&per_rank, &scaled, .f32, .sum);
    }
    try std.testing.expectEqual(@as(u32, 0x40199999), std.mem.readInt(u32, &per_rank, .little));
    try std.testing.expect(!std.mem.eql(u8, &once, &per_rank));
}

test "tp contract C5: bf16 near-tie rounds once after the rank-order sum, not after each add" {
    const inputs = [_][2]u8{ bfWord(0x3f80), bfWord(0x3b80), bfWord(0x3b80), bfWord(0x3b80) };
    var views: [4][]const u8 = undefined;
    for (&inputs, 0..) |*input, r| views[r] = input;
    var got: [2]u8 = undefined;
    reference.reduce(&got, &views, .bf16, .sum);
    try std.testing.expectEqual(@as(u16, 0x3f82), readU16(&got));
    var per_rank = inputs[0];
    for (views[1..]) |input| reference.accumulate(&per_rank, input, .bf16, .sum);
    try std.testing.expectEqual(@as(u16, 0x3f80), readU16(&per_rank));
    try std.testing.expect(!std.mem.eql(u8, &got, &per_rank));
}

test "tp contract C6: replicated norm and residual add compute the same bits on every rank, never reduced" {
    @setFloatMode(.strict);
    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const delta: f32 = 0.5;
    var rank_a: [4]f32 = undefined;
    var rank_b: [4]f32 = undefined;
    for (x, 0..) |v, i| {
        rank_a[i] = v + delta;
        rank_b[i] = v + delta;
    }
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&rank_a), std.mem.sliceAsBytes(&rank_b));
    try std.testing.expectEqual(@as(u32, 0x3fc00000), @as(u32, @bitCast(rank_a[0])));
    var norm_a: [4]f32 = undefined;
    var norm_b: [4]f32 = undefined;
    rmsNorm(&x, &norm_a);
    rmsNorm(&x, &norm_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&norm_a), std.mem.sliceAsBytes(&norm_b));
    for (0..4) |i| {
        const wrong = rank_a[i] + rank_b[i];
        try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&wrong), std.mem.asBytes(&rank_a[i])));
        const wrong_norm = norm_a[i] + norm_b[i];
        try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&wrong_norm), std.mem.asBytes(&norm_a[i])));
    }
}

test "tp contract C1/C2: lm_head is a vocab column split, so the rank slices join without a sum" {
    @setFloatMode(.strict);
    const h = [_]f32{ 1.0, 0.5, -0.25 };
    const w = [_][3]f32{ .{ 1.5, 2.0, 4.0 }, .{ -1.0, 0.25, 2.0 } };
    var logits: [2]f32 = undefined;
    for (w, 0..) |row, j| {
        var acc: f32 = 0;
        for (h, 0..) |v, i| acc += v * row[i];
        logits[j] = acc;
    }
    try std.testing.expectEqual(@as(u32, 0x3fc00000), @as(u32, @bitCast(logits[0])));
    try std.testing.expectEqual(@as(u32, 0xbfb00000), @as(u32, @bitCast(logits[1])));
    try std.testing.expect(logits[0] > logits[1]);
    const wrong = logits[0] + logits[1];
    try std.testing.expectEqual(@as(u32, 0x3e000000), @as(u32, @bitCast(wrong)));
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&wrong), std.mem.asBytes(&logits[0])));
}
