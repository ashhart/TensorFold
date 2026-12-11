//! Materialize one verified expert unit in HF orientation using the same ordered FP32 reference transforms.
const std = @import("std");
const ex = @import("exlr8_experts.zig");
const codec = @import("exlr8_codec.zig");
pub fn decode(gpa: std.mem.Allocator, unit: ex.Unit, out: []f32) !void {
    if (unit == .native) return unit.native.decode(out);
    const h = unit.trellis;
    if (!h.verify()) return error.Exlr8ChecksumMismatch;
    const rows = h.rows();
    const cols = h.cols();
    if (out.len != try std.math.mul(usize, rows, cols)) return error.BadExlr8Rows;
    const t = try h.spec();
    const values = try gpa.alloc(f32, out.len);
    defer gpa.free(values);
    for (0..rows / 16) |ri| for (0..cols / 16) |co| {
        const offset = if (h.proj == .down) (co / 8 * 64 + ri * 8 + co % 8) * t.tileBytes() else (ri * 8 + co) * t.tileBytes();
        if (offset > h.trellis.len or t.tileBytes() > h.trellis.len - offset) return error.BadExlr8Tile;
        try t.decode(h.trellis[offset..][0..t.tileBytes()], values[ri * 16 * cols + co * 16 ..], cols);
    };
    const su = try gpa.alloc(f32, rows);
    defer gpa.free(su);
    const sv = try gpa.alloc(f32, cols);
    defer gpa.free(sv);
    h.suh(su);
    h.svh(sv);
    var block: [128 * 128]f32 = undefined;
    for (0..rows / 128) |bi| for (0..cols / 128) |bj| {
        var tile: [128][128]f32 = undefined;
        for (0..128) |k| @memcpy(&tile[k], values[(bi * 128 + k) * cols + bj * 128 ..][0..128]);
        codec.reconstructValuesBlockF32(&tile, su[bi * 128 ..], sv[bj * 128 ..], &block);
        for (0..128) |r| {
            for (0..128) |c| out[(bj * 128 + c) * rows + bi * 128 + r] = block[r * 128 + c];
        }
    };
}
