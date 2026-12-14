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
