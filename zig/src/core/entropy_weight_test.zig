//! entropy_weight: every code comes back, streams equal the Python reference's, damage and bad shapes are refused.
const std = @import("std");
const ew = @import("entropy_weight.zig");

const kinds = [_]ew.Kind{ .mxfp4, .fp8 };
/// K3's magnitudes and scales and a Qwen FP8 layer's exponents, in 64ths, as in entropy_weight_sizes_test.py.
const magnitude_mix = [_]u8{ 7, 14, 12, 10, 10, 7, 3, 1 };
const scale_mix = [_]u8{ 1, 8, 52, 3 };
const exponent_mix = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 5, 9, 15, 19, 11, 1 };

/// xorshift32, so that Python draws the same bytes.
const Draw = struct {
    s: u32,

    fn next(d: *Draw) u32 {
        d.s ^= d.s << 13;
        d.s ^= d.s >> 17;
        d.s ^= d.s << 5;
        return d.s;
    }

    fn pick(d: *Draw, weights: []const u8) u8 {
        var left = d.next() >> 26;
        for (weights, 0..) |w, i| {
            if (left < w) return @intCast(i);
            left -= w;
        }
        unreachable;
    }
};

/// A tensor whose codes are drawn with a released model's mix.
const Sample = struct {
    plain: ew.Plain,
    codes: []u8,
    scales: []u8,

    fn init(a: std.mem.Allocator, kind: ew.Kind, shape: ew.Shape, seed: u32) !Sample {
        const groups = @as(usize, shape.rows) * shape.groups;
        const codes = try a.alloc(u8, groups * kind.groupBytes());
        errdefer a.free(codes);
        const scales = try a.alloc(u8, if (kind == .mxfp4) groups else @as(usize, (shape.rows + 31) / 32) * shape.groups);
        var d: Draw = .{ .s = seed };
        for (codes) |*c| {
            if (kind == .mxfp4) {
                const lo = d.pick(&magnitude_mix);
                const hi = d.pick(&magnitude_mix);
                const r = d.next();
                c.* = lo | (hi << 4) | @as(u8, @truncate(((r >> 28) & 0x08) | ((r >> 23) & 0x80)));
            } else {
                const e = d.pick(&exponent_mix);
                const r = d.next();
                c.* = finite((e << 3) | @as(u8, @truncate((r >> 29) | ((r >> 21) & 0x80))));
            }
        }
        @memset(scales, 120);
        if (kind == .mxfp4) for (scales) |*s| {
            s.* = 116 + d.pick(&scale_mix);
        };
        return .{ .plain = .{ .kind = kind, .shape = shape, .codes = codes, .scales = scales }, .codes = codes, .scales = scales };
    }

    fn deinit(s: Sample, a: std.mem.Allocator) void {
        a.free(s.codes);
        a.free(s.scales);
    }
};

/// An FP8 code, with NaN's two codes replaced by their neighbours.
fn finite(code: u8) u8 {
    return if ((code & 0x7F) == 0x7F) code ^ 1 else code;
}

/// Whether a coded tensor decodes to these bytes.
fn gives(c: ew.Coded, p: ew.Plain, codes: []u8, scales: []u8) bool {
    c.decode(codes, scales) catch return false;
    return std.mem.eql(u8, codes, p.codes) and (p.kind == .fp8 or std.mem.eql(u8, scales, p.scales));
}

fn roundTrip(a: std.mem.Allocator, p: ew.Plain) !void {
    const c = try ew.encode(a, p);
    defer c.deinit(a);
    const back = try a.alloc(u8, p.codes.len + p.scales.len);
    defer a.free(back);
    try std.testing.expect(gives(c, p, back[0..p.codes.len], back[p.codes.len..]));
}

fn crc(words: []const u32) u32 {
    return std.hash.Crc32.hash(std.mem.sliceAsBytes(words));
}

test "every pair of FP8 codes and every MXFP4 byte and scale comes back" {
    const a = std.testing.allocator;
    const codes = try a.alloc(u8, 2 << 16);
    defer a.free(codes);
    for (codes, 0..) |*c, i| c.* = finite(@truncate(if (i % 2 == 0) i / 2 else i >> 9));
    const block_scales: [128]u8 = @splat(127);
    try roundTrip(a, .{ .kind = .fp8, .shape = .{ .rows = 32, .groups = 128 }, .codes = codes, .scales = &block_scales });
    var bytes: [32 * 24 * 16]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i + i / 256);
    var scales: [32 * 24]u8 = undefined;
    for (&scales, 0..) |*s, i| s.* = @intCast(i % 241);
    try roundTrip(a, .{ .kind = .mxfp4, .shape = .{ .rows = 32, .groups = 24 }, .codes = &bytes, .scales = &scales });
}

test "streams, offsets and tables are the ones tools/zig/entropy_weight_sizes.py makes" {
    const a = std.testing.allocator;
    const Golden = struct { words: usize, stream: u32, starts: u32, table: u32 };
    const golden = [_]Golden{
        .{ .words = 3412, .stream = 0xCDB69022, .starts = 0x4F28FE99, .table = 0x5E80A0E6 },
        .{ .words = 5842, .stream = 0x144530F1, .starts = 0x540BCCE0, .table = 0xC5049C53 },
    };
    for (kinds, golden) |kind, want| {
        const shape: ew.Shape = .{ .rows = 36, .groups = 24 };
        const s = try Sample.init(a, kind, shape, 18);
        defer s.deinit(a);
        const c = try ew.encode(a, s.plain);
        defer c.deinit(a);
        try std.testing.expectEqual(want.words, c.words.len);
        try std.testing.expectEqual(want.stream, crc(c.words));
        try std.testing.expectEqual(want.starts, crc(c.starts));
        try std.testing.expectEqual(want.table, crc(c.table));
        try std.testing.expectEqual(3, shape.strips());
        try std.testing.expectEqual(4 * (want.words + 4 + c.table.len), c.bytes());
    }
}

test "every chain count, a short last strip and a tensor of one value come back" {
    const a = std.testing.allocator;
    const shapes = [_]ew.Shape{
        .{ .rows = 4, .groups = 8, .blocks = 1 },
        .{ .rows = 36, .groups = 8 },
        .{ .rows = 32, .groups = 3, .chains = 1, .blocks = 2 },
        .{ .rows = 16, .groups = 6, .chains = 2, .blocks = 1 },
        .{ .rows = 8, .groups = 4, .chains = 4, .blocks = 1 },
        .{ .rows = 10, .groups = 16, .chains = 16, .blocks = 3 },
        .{ .rows = 3, .groups = 32, .chains = 32, .blocks = 2 },
    };
    for (kinds) |kind| for (shapes) |shape| {
        const s = try Sample.init(a, kind, shape, 7);
        defer s.deinit(a);
        try roundTrip(a, s.plain);
        @memset(s.codes, 0xA2);
        @memset(s.scales, 0);
        try roundTrip(a, s.plain);
        const c = try ew.encode(a, s.plain);
        defer c.deinit(a);
        try std.testing.expectEqual(1, c.table[1]);
    };
}

test "codes keep to their limit, use all of it and cost the least" {
    var counts: [256]u64 = @splat(0);
    var x: u64 = 1;
    var y: u64 = 1;
    for (counts[40..64]) |*n| {
        n.* = x;
        const next = x + y;
        x = y;
        y = next;
    }
    for ([_]usize{ 8, 10 }, [_]u64{ 320387, 317945 }) |limit, least| {
        const c = ew.Code.init(&counts, limit);
        var room: u64 = 0;
        var cost: u64 = 0;
        for (&c.len, &counts) |l, n| if (l != 0) {
            room += @as(u64, 1) << @intCast(limit - l);
            cost += n * l;
        };
        try std.testing.expectEqual(@as(u64, 1) << @intCast(limit), room);
        try std.testing.expectEqual(least, cost);
    }
}

test "ties go to the leaf and to the lower symbol, as in Python" {
    var counts: [256]u64 = @splat(0);
    @memcpy(counts[1..6], &[_]u64{ 1, 1, 1, 1, 2 });
    const c = ew.Code.init(&counts, 8);
    try std.testing.expectEqualSlices(u8, &.{ 3, 3, 2, 2, 2 }, c.len[1..6]);
}

test "shapes, lengths and values the kernels do not take are refused by name" {
    const shapes = [_]ew.Shape{
        .{ .rows = 0, .groups = 8 },
        .{ .rows = 4, .groups = 0 },
        .{ .rows = 4, .groups = 8, .chains = 0 },
        .{ .rows = 4, .groups = 12, .chains = 12 },
        .{ .rows = 4, .groups = 64, .chains = 64 },
        .{ .rows = 4, .groups = 8, .blocks = 0 },
        .{ .rows = 4, .groups = 8, .blocks = 65 },
        .{ .rows = 6, .groups = 8 },
        .{ .rows = 4, .groups = 12 },
        .{ .rows = 1 << 20, .groups = 1 << 12 },
    };
    for (shapes) |s| try std.testing.expectError(error.BadEntropyShape, s.check());
    const shape: ew.Shape = .{ .rows = 4, .groups = 8 };
    var codes: [4 * 8 * 32]u8 = @splat(0x40);
    var scales: [4 * 8]u8 = @splat(127);
    const fp8: ew.Plain = .{ .kind = .fp8, .shape = shape, .codes = &codes, .scales = scales[0..8] };
    const mxfp4: ew.Plain = .{ .kind = .mxfp4, .shape = shape, .codes = codes[0..512], .scales = &scales };
    try fp8.check();
    try mxfp4.check();
    const cut: ew.Plain = .{ .kind = .fp8, .shape = shape, .codes = codes[1..], .scales = scales[0..8] };
    try std.testing.expectError(error.BadEntropyShape, cut.check());
    const unscaled: ew.Plain = .{ .kind = .mxfp4, .shape = shape, .codes = codes[0..512], .scales = scales[0..8] };
    try std.testing.expectError(error.BadEntropyShape, unscaled.check());
    scales[3] = 241;
    try fp8.check();
    try std.testing.expectError(error.ScaleRange, mxfp4.check());
    scales[3] = 247;
    try std.testing.expectError(error.ScaleRange, fp8.check());
    scales[3] = 246;
    codes[77] = 0xFF;
    try std.testing.expectError(error.NotFinite, fp8.check());
    try std.testing.expectError(error.NotFinite, ew.encode(std.testing.allocator, fp8));
}

test "a damaged stream is refused or gives other bytes" {
    const a = std.testing.allocator;
    for (kinds) |kind| {
        const s = try Sample.init(a, kind, .{ .rows = 8, .groups = 16 }, 5);
        defer s.deinit(a);
        const c = try ew.encode(a, s.plain);
        defer c.deinit(a);
        const back = try a.alloc(u8, s.codes.len + s.scales.len);
        defer a.free(back);
        const codes = back[0..s.codes.len];
        const scales = back[s.codes.len..];
        for (0..2 * ew.lanes) |i| {
            c.words[i] ^= 1;
            try std.testing.expect(!gives(c, s.plain, codes, scales));
            c.words[i] ^= 1;
        }
        try std.testing.expect(gives(c, s.plain, codes, scales));
        const words = c.words[0 .. c.words.len - ew.lanes - 1];
        const short: ew.Coded = .{ .kind = kind, .shape = c.shape, .words = words, .starts = c.starts, .table = c.table };
        try std.testing.expectError(error.BadEntropyStream, short.decode(codes, scales));
        c.starts[1] += 1;
        try std.testing.expectError(error.BadEntropyStream, c.decode(codes, scales));
    }
}

test "pack keeps what is smaller and leaves flat bytes as they are" {
    const a = std.testing.allocator;
    for (kinds) |kind| {
        const s = try Sample.init(a, kind, .{ .rows = 64, .groups = 64 }, 3);
        defer s.deinit(a);
        const c = (try ew.pack(a, s.plain)).?;
        defer c.deinit(a);
        try std.testing.expect(c.bytes() < s.plain.bytes());
        var d: Draw = .{ .s = 99 };
        for (s.codes) |*b| b.* = finite(@truncate(d.next() >> 11));
        for (s.scales) |*v| v.* = @intCast((d.next() >> 11) % 241);
        try std.testing.expect((try ew.pack(a, s.plain)) == null);
    }
}

fn packOnce(a: std.mem.Allocator, kind: ew.Kind) !void {
    const s = try Sample.init(a, kind, .{ .rows = 4, .groups = 8 }, 5);
    defer s.deinit(a);
    if (try ew.pack(a, s.plain)) |c| c.deinit(a);
}

test "a failed allocation comes back as an error and leaks nothing" {
    for (kinds) |kind| try std.testing.checkAllAllocationFailures(std.testing.allocator, packOnce, .{kind});
}
