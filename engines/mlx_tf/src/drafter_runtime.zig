//! drafter: absorbRows, absorbContiguous, dispatchQk in their own module.
const std = @import("std");
const owner_mod = @import("drafter.zig");
const drafter_chunk = @import("drafter_chunk.zig");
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

/// Refuses a contiguous absorb whose row indices would not fit u32, before any row is written.
pub fn checkAbsorbCount(count: usize) error{CountOverflow}!void {
    if (count > std.math.maxInt(u32)) return error.CountOverflow;
}

pub const QkKernel = enum { qk_16, qk_32, qk_48, qk_64 };

pub const QkDispatchPlan = struct {
    kernel: QkKernel,
    tile_rows: u32,
    m_tiles: u32,
    active_rows: u32,
};

/// Chooses the matching tensor-op QK kernel and M-tile count bounded by `max_rows` (`sums_stride`).
pub fn planQkDispatch(rows: u32, total_tiles: u32, max_rows: u32, has_qk_64: bool) ?QkDispatchPlan {
    if (rows == 0 or total_tiles == 0 or max_rows == 0) return null;
    const active = @min(rows, max_rows);
    if (active <= 16) return .{ .kernel = .qk_16, .tile_rows = 16, .m_tiles = 1, .active_rows = active };
    if (active <= 32) return .{ .kernel = .qk_32, .tile_rows = 32, .m_tiles = 1, .active_rows = active };
    if (active <= 48) return .{ .kernel = .qk_48, .tile_rows = 48, .m_tiles = 1, .active_rows = active };
    if (active <= 64 and has_qk_64) return .{ .kernel = .qk_64, .tile_rows = 64, .m_tiles = 1, .active_rows = active };
    return .{ .kernel = .qk_32, .tile_rows = 32, .m_tiles = (active + 31) / 32, .active_rows = active };
}

pub const Methods = struct {
    pub fn absorbRows(self: *Drafter, rows: []const u32) void {
        if (self.target.taps_buf == null) return;
        const row_bytes: usize = @as(usize, hidden) * 2;
        const tap_stride: usize = @as(usize, tap_width) * 2;
        const dst_ring = self.ring_buf.ptr;
        for (rows) |r| {
            var taps: [5][]const u16 = undefined;
            for (0..5) |tp| {
                const src_slice = self.target.tapRowBf16(tp, r) orelse return;
                if (src_slice.len < hidden) return;
                taps[tp] = src_slice;
            }
            const slot: usize = @intCast(self.committed_end % window_size);
            const dst = dst_ring + slot * tap_stride;
            for (0..5) |tp| {
                const src_bytes: [*]const u8 = @ptrCast(taps[tp].ptr);
                @memcpy(dst[tp * row_bytes ..][0..row_bytes], src_bytes[0..row_bytes]);
            }
            self.committed_end += 1;
        }
    }

    pub fn absorbContiguous(self: *Drafter, count: usize) error{CountOverflow}!void {
        try checkAbsorbCount(count);
        drafter_chunk.absorbContiguous(self, Methods.absorbRows, count);
    }

    pub fn dispatchQk(self: *const Drafter, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32) void {
        const total_tiles = w.tiles();
        if (rows == 0 or total_tiles == 0) return;
        const active_rows = @min(rows, sums_stride);
        if (self.target.p.has_tensor_ops) {
            const plan = planQkDispatch(rows, total_tiles, sums_stride, self.target.p.qk_64 != null) orelse return;
            const pso: Pipeline = switch (plan.kernel) {
                .qk_16 => self.target.p.qk_16.?,
                .qk_32 => self.target.p.qk_32.?,
                .qk_48 => self.target.p.qk_48.?,
                .qk_64 => self.target.p.qk_64.?,
            };
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(plan.active_rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = 0,
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = plan.m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        var first_row: u32 = 0;
        while (first_row < active_rows) {
            const rem = active_rows - first_row;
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

test {
    _ = @import("drafter_init.zig");
}
