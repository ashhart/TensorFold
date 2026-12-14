//! Every scalar trellis value and scale at the release's real shapes reaches the served tables without alteration.
const std = @import("std");
const ex = @import("src/core/exlr8.zig");
const reference = @import("src/core/exlr8_dense_decode.zig");
const a = std.testing.allocator;
extern fn tf_exlr8_v4_host_tile(tag: c_uint, bytes: [*]const u8, out: [*]f32) void;
const Shape = struct { n: usize, k: usize, side: ex.dense.Side };
const shapes = [_]Shape{
    .{ .n = 10240, .k = 5120, .side = .output }, .{ .n = 6144, .k = 5120, .side = .output },
    .{ .n = 5120, .k = 6144, .side = .input },   .{ .n = 5120, .k = 17408, .side = .input },
    .{ .n = 17408, .k = 5120, .side = .output }, .{ .n = 1024, .k = 5120, .side = .output },
    .{ .n = 12288, .k = 5120, .side = .output },
};
const Fixture = struct {
    data: []u8,
    su: []f16,
    sv: []f16,
    matrix: ex.dense.Matrix,
    fn init(s: Shape, width: u8) !Fixture {
        const data = try a.alloc(u8, s.n * s.k * width / 8);
        errdefer a.free(data);
        for (data, 0..) |*v, i| v.* = @truncate((i *% 37) ^ (i >> 8) ^ (i >> 17));
        const su = try a.alloc(f16, s.k);
        errdefer a.free(su);
        const sv = try a.alloc(f16, s.n);
        errdefer a.free(sv);
        for (su, 0..) |*v, i| v.* = @as(f16, @floatFromInt(1 + i % 7)) / 8;
        for (sv, 0..) |*v, i| v.* = @as(f16, @floatFromInt(2 + i % 5)) / 4;
        const entries = if (s.side == .input) s.k / 128 else s.n / 128;
        const m: ex.dense.Matrix = .{ .record = .{ .format = .trellis, .out = s.n, .in = s.k, .k = width, .side = s.side, .channels = 128, .rotation = 0, .solve = 0 }, .book = .pmcgx, .data = .{
            .{ .dtype = .u8, .rank = 2, .shape = .{ entries, data.len / entries, 1, 1, 1 }, .bytes = data },
            .{ .dtype = .f16, .rank = 1, .shape = .{ s.k, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(su) },
            .{ .dtype = .f16, .rank = 1, .shape = .{ s.n, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sv) },
        }, .checksum = null, .source_file = false, .base_verified = true };
        return .{ .data = data, .su = su, .sv = sv, .matrix = m };
    }
    fn deinit(f: Fixture) void {
        a.free(f.data);
        a.free(f.su);
        a.free(f.sv);
    }
};
fn gpuBlock(p: *const ex.pack.Pack, t: ex.pack.Trellis, bi: usize, bj: usize, tag: u32, block: *[128][128]f32) void {
    const job = p.jobs.items[t.jobs.lo + bj];
    const at = p.bases.items[job.base + bi];
    const tb = ex.codec.tileBytes(tag);
    for (0..8) |r| for (0..8) |c| {
        var tile: [256]f32 = undefined;
        tf_exlr8_v4_host_tile(tag, p.bytes.items[at + (r * 8 + c) * tb ..].ptr, &tile);
        for (0..16) |i| @memcpy(block[r * 16 + i][c * 16 ..][0..16], tile[i * 16 ..][0..16]);
    };
}
fn sameValues(p: *const ex.pack.Pack, t: ex.pack.Trellis, expected: []const f32, s: Shape) !void {
    var block: [128][128]f32 = undefined;
    for (0..s.n / 128) |bj| for (0..s.k / 128) |bi| {
        gpuBlock(p, t, bi, bj, p.jobs.items[t.jobs.lo + bj].k, &block);
        for (0..128) |r| try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(expected[(bi * 128 + r) * s.n + bj * 128 ..][0..128])), @as(*const [128]u32, @ptrCast(&block[r])));
    };
}
test "qwen27 EXLR8 weights: all real shapes retain every PMCGX k2/k3 value and every FP16 scale" {
    for (shapes) |s| for ([_]u8{ 2, 3 }) |width| {
        const f = try Fixture.init(s, width);
        defer f.deinit();
        var p = ex.pack.Pack.init(a);
        defer p.deinit();
        const t = (try p.linear(f.matrix, .{ 0, s.n }, .{ 0, s.k })).trellis;
        try std.testing.expectEqualSlices(u8, f.data, p.bytes.items);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.su), std.mem.sliceAsBytes(p.halves.items[t.scale..][0..s.k]));
        const out_scale = p.jobs.items[t.jobs.lo].out_scale;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.sv), std.mem.sliceAsBytes(p.halves.items[out_scale..][0..s.n]));
        const expected = try a.alloc(f32, s.n * s.k);
        defer a.free(expected);
        try reference.values(f.matrix, expected);
        try sameValues(&p, t, expected, s);
    };
}
test "qwen27 EXLR8 weights: wrong book, width, row order and scale order each change reconstructed FP32 bits" {
    const s = shapes[5];
    const f = try Fixture.init(s, 3);
    defer f.deinit();
    var p = ex.pack.Pack.init(a);
    defer p.deinit();
    const t = (try p.linear(f.matrix, .{ 0, s.n }, .{ 0, s.k })).trellis;
    const tag = p.jobs.items[0].k;
    var original: [128][128]f32 = undefined;
    gpuBlock(&p, t, 0, 0, tag, &original);
    var wrong: [128][128]f32 = undefined;
    gpuBlock(&p, t, 0, 0, (try ex.codec.Trellis.init(6, .mul1)).gpuTag(), &wrong);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&original), std.mem.asBytes(&wrong)));
    gpuBlock(&p, t, 0, 0, (try ex.codec.Trellis.init(4, .pmcgx)).gpuTag(), &wrong);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&original), std.mem.asBytes(&wrong)));
    gpuBlock(&p, t, 0, 1, tag, &wrong);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&original), std.mem.asBytes(&wrong)));
    var su: [128]f32 = undefined;
    var sv: [128]f32 = undefined;
    for (&su, &sv, 0..) |*u, *v, i| {
        u.* = f.su[i];
        v.* = f.sv[i];
    }
    var weight: [16384]f32 = undefined;
    var swapped: [16384]f32 = undefined;
    ex.codec.reconstructValuesBlockF32(&original, &su, &sv, &weight);
    ex.codec.reconstructValuesBlockF32(&original, &sv, &su, &swapped);
    try std.testing.expect(!std.mem.eql(u8, std.mem.asBytes(&weight), std.mem.asBytes(&swapped)));
}
test "qwen27 EXLR8 weights: BF16 small projections stay exact and raw norm 1+w is an FP32 step" {
    const raw = try a.alloc(u16, 48 * 5120);
    defer a.free(raw);
    for (raw, 0..) |*v, i| v.* = @truncate(i *% 97);
    const m: ex.dense.Matrix = .{ .record = .{ .format = .bf16, .out = 48, .in = 5120, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 }, .data = .{ .{ .dtype = .bf16, .rank = 2, .shape = .{ 48, 5120, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(raw) }, undefined, undefined }, .checksum = null };
    const values = try a.alloc(f32, raw.len);
    defer a.free(values);
    try m.rows(0, 48, values);
    for (raw, values) |word, value| try std.testing.expectEqual(@as(u32, word) << 16, @as(u32, @bitCast(value)));
    const raw_norm: f32 = @bitCast(@as(u32, 0x3b80) << 16);
    const gain = 1 + raw_norm;
    try std.testing.expectEqual(@as(u32, 0x3f808000), @as(u32, @bitCast(gain)));
    try std.testing.expect(@as(u32, @bitCast(gain)) != 0x3f800000);
}

test "qwen27 EXLR8 weights: served-pack FP32 materialization equals core decode for both sides and rotations" {
    const host = @import("src/families/qwen_shared/exlr8_host_values.zig");
    for ([_]ex.dense.Side{ .input, .output }) |side| for ([_]u8{ 2, 3 }) |width| for ([_]u8{ 0, 1 }) |rotation| {
        var f = try Fixture.init(.{ .n = 256, .k = 256, .side = side }, width);
        defer f.deinit();
        f.matrix.record.rotation = rotation;
        if (rotation != 0) for (f.su, 0..) |*v, i| {
            v.* = if (i % 2 == 0) @as(f16, 0.5) else -0.5;
        };
        var p = ex.pack.Pack.init(a);
        defer p.deinit();
        const t = (try p.linear(f.matrix, .{ 0, 256 }, .{ 0, 256 })).trellis;
        const want = try a.alloc(f32, 256 * 256);
        defer a.free(want);
        const got = try a.alloc(f32, want.len);
        defer a.free(got);
        try ex.dense.decode(f.matrix, a, want);
        try host.materialize(ex, &p, t, .pmcgx, got);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}
