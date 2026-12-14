//! Ornith-1.5-9B shapes at K2, K3 and K4: every trellis value and scale reaches the served tables unaltered.
const std = @import("std");
const ex = @import("src/core/exlr8.zig");
const reference = @import("src/core/exlr8_dense_decode.zig");
const host = @import("src/families/qwen_shared/exlr8_host_values.zig");
const a = std.testing.allocator;
extern fn tf_exlr8_v4_host_tile(tag: c_uint, bytes: [*]const u8, out: [*]f32) void;
const Shape = struct { n: usize, k: usize, side: ex.dense.Side };
// qkv and q; z; out_proj and o_proj; down; gate and up; k and v
const shapes = [_]Shape{
    .{ .n = 8192, .k = 4096, .side = .output },  .{ .n = 4096, .k = 4096, .side = .output },
    .{ .n = 4096, .k = 4096, .side = .input },   .{ .n = 4096, .k = 12288, .side = .input },
    .{ .n = 12288, .k = 4096, .side = .output }, .{ .n = 1024, .k = 4096, .side = .output },
};
const Fixture = struct {
    data: []u8,
    su: []f16,
    sv: []f16,
    matrix: ex.dense.Matrix,
    fn init(s: Shape, width: u8) !Fixture {
        const data = try a.alloc(u8, s.n * s.k * width / 8);
        errdefer a.free(data);
        for (data, 0..) |*v, i| v.* = @truncate((i *% 41) ^ (i >> 9) ^ (i >> 19) ^ width);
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
fn gpuBlock(p: *const ex.pack.Pack, t: ex.pack.Trellis, bi: usize, bj: usize, block: *[128][128]f32) void {
    const job = p.jobs.items[t.jobs.lo + bj];
    const at = p.bases.items[job.base + bi];
    const tb = ex.codec.tileBytes(job.k);
    for (0..8) |r| for (0..8) |c| {
        var tile: [256]f32 = undefined;
        tf_exlr8_v4_host_tile(job.k, p.bytes.items[at + (r * 8 + c) * tb ..].ptr, &tile);
        for (0..16) |i| @memcpy(block[r * 16 + i][c * 16 ..][0..16], tile[i * 16 ..][0..16]);
    };
}
test "Ornith EXLR8 weights: all real shapes retain every PMCGX k2/k3/k4 value and every FP16 scale" {
    for (shapes) |s| for ([_]u8{ 2, 3, 4 }) |width| {
        const f = try Fixture.init(s, width);
        defer f.deinit();
        var p = ex.pack.Pack.init(a);
        defer p.deinit();
        const t = (try p.linear(f.matrix, .{ 0, s.n }, .{ 0, s.k })).trellis;
        try std.testing.expectEqual((try ex.codec.Trellis.init(2 * width, .pmcgx)).gpuTag(), p.jobs.items[t.jobs.lo].k);
        try std.testing.expectEqualSlices(u8, f.data, p.bytes.items);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.su), std.mem.sliceAsBytes(p.halves.items[t.scale..][0..s.k]));
        const out_scale = p.jobs.items[t.jobs.lo].out_scale;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.sv), std.mem.sliceAsBytes(p.halves.items[out_scale..][0..s.n]));
        const expected = try a.alloc(f32, s.n * s.k);
        defer a.free(expected);
        try reference.values(f.matrix, expected);
        var block: [128][128]f32 = undefined;
        for (0..s.n / 128) |bj| for (0..s.k / 128) |bi| {
            gpuBlock(&p, t, bi, bj, &block);
            for (0..128) |r| try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(expected[(bi * 128 + r) * s.n + bj * 128 ..][0..128])), @as(*const [128]u32, @ptrCast(&block[r])));
        };
    };
}
test "Ornith EXLR8 weights: K4 served-pack FP32 materialization equals core decode for both sides and rotations" {
    for ([_]ex.dense.Side{ .input, .output }) |side| for ([_]u8{ 0, 1 }) |rotation| {
        var f = try Fixture.init(.{ .n = 256, .k = 256, .side = side }, 4);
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
