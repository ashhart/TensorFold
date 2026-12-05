//! FP32 reference materialization: trellis blocks retain the legacy two ordered Hadamard products.
const std = @import("std");
const codec = @import("exlr8_codec.zig");
const dense = @import("exlr8_dense.zig");
const T = codec.Trellis;

pub fn rowTrellis(m: dense.Matrix, first: usize, count: usize, out: []f32) !void {
    const r = m.record;
    if (first > r.out or count > r.out - first or out.len != try std.math.mul(usize, count, r.in)) return error.BadExlr8Rows;
    const t = try T.init(r.halfWidth(), m.book);
    for (0..count) |row| {
        for (0..r.in / 256) |tile| {
            const offset = (first + row) * m.data[0].dim(1) + tile * t.tileBytes();
            const bytes = m.data[0].bytes[offset..][0..t.tileBytes()];
            var row_values: [256]f32 = undefined;
            for (&row_values, 0..) |*v, p| v.* = t.book.value(t.state(bytes, p), p & 1 != 0);
            for (0..2) |half| for (0..128) |c| {
                var sum: f32 = 0;
                for (0..128) |k| sum = @mulAdd(f32, if (@popCount(c & k) & 1 == 0) codec.had_f32 else -codec.had_f32, row_values[half * 128 + k], sum);
                const i = tile * 256 + half * 128 + c;
                out[row * r.in + i] = (f16At(m.data[1].bytes, i) * sum) * f16At(m.data[2].bytes, first + row);
            };
        }
    }
}
pub fn values(m: dense.Matrix, out: []f32) !void {
    const r = m.record;
    if (r.format != .trellis or out.len != try std.math.mul(usize, r.in, r.out)) return error.BadExlr8Rows;
    const t = try T.init(r.halfWidth(), m.book);
    const entry = m.data[0].dim(1);
    for (0..r.in / 16) |ri| for (0..r.out / 16) |co| {
        const offset = if (r.side == .input) ri / 8 * entry + (co / 8 * 64 + ri % 8 * 8 + co % 8) * t.tileBytes() else co / 8 * entry + (ri * 8 + co % 8) * t.tileBytes();
        try t.decode(m.data[0].bytes[offset..][0..t.tileBytes()], out[ri * 16 * r.out + co * 16 ..], r.out);
    };
}
pub fn decode(m: dense.Matrix, gpa: std.mem.Allocator, out: []f32) !void {
    if (!try m.verify()) return error.Exlr8ChecksumMismatch;
    const r = m.record;
    if (out.len != try std.math.mul(usize, r.in, r.out)) return error.BadExlr8Rows;
    if (r.format != .trellis) return m.rows(0, r.out, out);
    const decoded = try gpa.alloc(f32, out.len);
    defer gpa.free(decoded);
    try values(m, decoded);
    const su = try gpa.alloc(f32, r.in);
    defer gpa.free(su);
    const sv = try gpa.alloc(f32, r.out);
    defer gpa.free(sv);
    m.suh(su);
    m.svh(sv);
    var block: [128 * 128]f32 = undefined;
    for (0..r.in / 128) |bi| for (0..r.out / 128) |bj| {
        var tile: [128][128]f32 = undefined;
        for (0..128) |k| @memcpy(&tile[k], decoded[(bi * 128 + k) * r.out + bj * 128 ..][0..128]);
        codec.reconstructValuesBlockF32(&tile, su[bi * 128 ..], sv[bj * 128 ..], &block);
        for (0..128) |i| {
            for (0..128) |o| out[(bj * 128 + o) * r.in + bi * 128 + i] = block[i * 128 + o];
        }
    };
}
fn f16At(bytes: []const u8, i: usize) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)));
}
