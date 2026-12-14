//! Materialize exactly the tables both served adapters upload, retaining the core's ordered FP32 reconstruction.
const std = @import("std");
pub fn materialize(comptime ex: type, p: *const ex.pack.Pack, t: ex.pack.Trellis, book: ex.codec.Trellis.Book, out: []f32) !void {
    if (out.len != @as(usize, t.in) * t.out) return error.QwenExlr8Shape;
    for (p.jobs.items[t.jobs.lo..t.jobs.hi]) |j| {
        const width: u8 = @intCast(j.k & 255);
        const codec = try ex.codec.Trellis.init(width, book);
        if (j.k != codec.gpuTag()) return error.QwenExlr8Book;
        for (0..j.blocks) |bi| {
            var values: [128][128]f32 = undefined;
            const at = p.bases.items[j.base + bi];
            for (0..8) |r| for (0..8) |c| {
                const bytes = p.bytes.items[at + (r * 8 + c) * codec.tileBytes() ..][0..codec.tileBytes()];
                try codec.decode(bytes, values[r * 16][c * 16 ..].ptr[0 .. 15 * 128 + 16], 128);
            };
            var su: [128]f32 = undefined;
            var sv: [128]f32 = undefined;
            for (&su, &sv, 0..) |*u, *v, i| {
                u.* = if (t.scale != ex.job.none) p.halves.items[t.scale + bi * 128 + i] else @as(f32, @floatFromInt(p.signs.items[t.sign + bi * 128 + i])) * @as(f32, p.halves.items[j.in_scale + bi]);
                v.* = p.halves.items[j.out_scale + i];
            }
            var block: [128 * 128]f32 = undefined;
            ex.codec.reconstructValuesBlockF32(&values, &su, &sv, &block);
            for (0..128) |i| {
                for (0..128) |o| out[(@as(usize, j.y_col) + o) * t.in + bi * 128 + i] = block[i * 128 + o];
            }
        }
    }
}
