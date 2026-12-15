//! drafter: absorbRows, absorbContiguous, dispatchQk in their own module.
const std = @import("std");
const owner_mod = @import("drafter.zig");
const BufferRef = owner_mod.BufferRef;
const Drafter = owner_mod.Drafter;
const Pipeline = owner_mod.Pipeline;
const QkMatrix = owner_mod.QkMatrix;
const QkParams = owner_mod.QkParams;
const hidden = owner_mod.hidden;
const mtl = owner_mod.mtl;
const tap_width = owner_mod.tap_width;
const window_size = owner_mod.window_size;
const sums_stride = owner_mod.Drafter.sums_stride;

pub const max_absorb_chunk: usize = 128;

/// Emit contiguous row indices [0..count) in bounded 128-row chunks; fails closed above u32 max.
pub fn forEachContiguousChunk(count: usize, ctx: anytype, comptime sink: fn (@TypeOf(ctx), []const u32) void) error{CountOverflow}!void {
    if (count > std.math.maxInt(u32)) return error.CountOverflow;
    var rows: [max_absorb_chunk]u32 = undefined;
    var base: usize = 0;
    while (base < count) {
        const take = @min(max_absorb_chunk, count - base);
        for (0..take) |i| rows[i] = @intCast(base + i);
        sink(ctx, rows[0..take]);
        base += take;
    }
}

pub const Methods = struct {
    pub fn absorbRows(self: *Drafter, rows: []const u32) void {
        const row_bytes: usize = @as(usize, hidden) * 2;
        const tap_stride: usize = @as(usize, tap_width) * 2;
        const dst_ring = self.ring_buf.ptr;
        for (rows) |r| {
            const slot: usize = @intCast(self.committed_end % window_size);
            const dst = dst_ring + slot * tap_stride;
            for (0..5) |tp| {
                const src_slice = self.target.tapRowBf16(tp, r);
                const src_bytes: [*]const u8 = @ptrCast(src_slice.ptr);
                @memcpy(dst[tp * row_bytes ..][0..row_bytes], src_bytes[0..row_bytes]);
            }
            self.committed_end += 1;
        }
    }

    fn absorbChunk(self: *Drafter, rows: []const u32) void {
        self.absorbRows(rows);
    }

    pub fn absorbContiguous(self: *Drafter, count: usize) error{CountOverflow}!void {
        try forEachContiguousChunk(count, self, absorbChunk);
    }

    pub fn dispatchQk(self: *const Drafter, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32) void {
        const total_tiles = w.tiles();
        if (self.target.p.has_tensor_ops) {
            const pso: Pipeline = if (rows <= 16)
                self.target.p.qk_16.?
            else if (rows <= 32)
                self.target.p.qk_32.?
            else if (rows <= 48)
                self.target.p.qk_48.?
            else
                self.target.p.qk_32.?;
            const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = 0,
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        var first_row: u32 = 0;
        while (first_row < rows) {
            const rem = rows - first_row;
            const step_rows: u32 = @min(rem, 16);
            const pso: Pipeline = if (step_rows <= 8) self.target.p.qmm_simd_8 else self.target.p.qmm_simd_16;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(step_rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = @intCast(first_row),
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            first_row += step_rows;
        }
    }
};
