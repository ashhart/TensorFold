//! Row-partitioned SoloSpec LoRA sideband math with strict 0-ULP verify-row isolation.
const std = @import("std");
const bf16 = @import("bf16_round");

/// Row partition splitting a fused batch into untouched verify rows [0..verify_rows) and draft rows after them.
pub const Partition = struct {
    verify_rows: usize,
    draft_rows: usize,

    pub fn total(self: Partition) !usize {
        return std.math.add(usize, self.verify_rows, self.draft_rows);
    }

    pub fn checkTotal(self: Partition, total_rows: usize) !void {
        const end = try self.total();
        if (end > total_rows) return error.InvalidRowPartition;
    }

    pub fn isDraftRow(self: Partition, row: usize) bool {
        return row >= self.verify_rows and row < self.verify_rows + self.draft_rows;
    }
};

/// Apply y[r] += scale * ((x[r] @ A^T) @ B^T) in FP32 strictly for rows [verify_rows..verify_rows+draft_rows).
pub fn applyF32(
    part: Partition,
    x: []const f32,
    in_dim: usize,
    a: []const f32,
    b: []const f32,
    out_dim: usize,
    rank: usize,
    scale: f64,
    y: []f32,
    work: []f32,
) !void {
    if (in_dim == 0 or out_dim == 0 or rank == 0) return error.InvalidSidebandShape;
    if (!std.math.isFinite(scale)) return error.InvalidSidebandScale;
    const end = try part.total();
    const need_x = try std.math.mul(usize, end, in_dim);
    const need_y = try std.math.mul(usize, end, out_dim);
    const need_a = try std.math.mul(usize, rank, in_dim);
    const need_b = try std.math.mul(usize, out_dim, rank);
    const need_w = try std.math.mul(usize, part.draft_rows, rank);
    if (x.len < need_x or y.len < need_y or a.len != need_a or b.len != need_b or work.len < need_w) {
        return error.InvalidSidebandBuffer;
    }
    if (part.draft_rows == 0 or scale == 0.0) return;
    const x_draft = x[part.verify_rows * in_dim ..][0 .. part.draft_rows * in_dim];
    const y_draft = y[part.verify_rows * out_dim ..][0 .. part.draft_rows * out_dim];
    const sf: f32 = @floatCast(scale);
    for (0..part.draft_rows) |dr| {
        const x_row = x_draft[dr * in_dim ..][0..in_dim];
        const lat = work[dr * rank ..][0..rank];
        for (0..rank) |k| {
            var acc: f32 = 0.0;
            const a_row = a[k * in_dim ..][0..in_dim];
            for (x_row, a_row) |xv, av| acc += xv * av;
            lat[k] = acc;
        }
        const y_row = y_draft[dr * out_dim ..][0..out_dim];
        for (0..out_dim) |j| {
            var acc: f32 = 0.0;
            const b_row = b[j * rank ..][0..rank];
            for (lat, b_row) |lv, bv| acc += lv * bv;
            y_row[j] += acc * sf;
        }
    }
}

/// Bit-exact CPU mirror of GPU BF16 LoRA sideband over draft rows [verify_rows..verify_rows+draft_rows).
pub fn applyBf16GpuOrder(
    part: Partition,
    x_bf16: []const u16,
    in_dim: usize,
    a_t_bf16: []const u16,
    b_t_scaled_bf16: []const u16,
    out_dim: usize,
    rank: usize,
    y_bf16: []u16,
    latent_bf16: []u16,
) !void {
    if (in_dim == 0 or out_dim == 0 or rank == 0) return error.InvalidSidebandShape;
    const end = try part.total();
    const need_x = try std.math.mul(usize, end, in_dim);
    const need_y = try std.math.mul(usize, end, out_dim);
    const need_a = try std.math.mul(usize, in_dim, rank);
    const need_b = try std.math.mul(usize, rank, out_dim);
    const need_l = try std.math.mul(usize, part.draft_rows, rank);
    if (x_bf16.len < need_x or y_bf16.len < need_y or a_t_bf16.len != need_a or b_t_scaled_bf16.len != need_b or latent_bf16.len < need_l) {
        return error.InvalidSidebandBuffer;
    }
    if (part.draft_rows == 0) return;
    const x_draft = x_bf16[part.verify_rows * in_dim ..][0 .. part.draft_rows * in_dim];
    const y_draft = y_bf16[part.verify_rows * out_dim ..][0 .. part.draft_rows * out_dim];
    for (0..part.draft_rows) |dr| {
        const x_row = x_draft[dr * in_dim ..][0..in_dim];
        const lat = latent_bf16[dr * rank ..][0..rank];
        for (0..rank) |k| {
            var acc: f32 = 0.0;
            for (0..in_dim) |i| {
                acc += bf16.value(x_row[i]) * bf16.value(a_t_bf16[i * rank + k]);
            }
            lat[k] = bf16.bits(acc);
        }
        const y_row = y_draft[dr * out_dim ..][0..out_dim];
        for (0..out_dim) |j| {
            var acc: f32 = 0.0;
            for (0..rank) |k| {
                acc += bf16.value(lat[k]) * bf16.value(b_t_scaled_bf16[k * out_dim + j]);
            }
            const delta = bf16.round32(acc);
            y_row[j] = bf16.bits(bf16.value(y_row[j]) + delta);
        }
    }
}

/// Audit raw FP32 bit equality across all verify rows [0..verify_rows) to guarantee 0-ULP isolation.
pub fn verifyRowsBitEqualF32(before: []const f32, after: []const f32, verify_rows: usize, width: usize) bool {
    const n = std.math.mul(usize, verify_rows, width) catch return false;
    if (before.len < n or after.len < n) return false;
    for (before[0..n], after[0..n]) |b, a| {
        if (@as(u32, @bitCast(b)) != @as(u32, @bitCast(a))) return false;
    }
    return true;
}

/// Audit raw BF16 bit equality across all verify rows [0..verify_rows) to guarantee 0-ULP isolation.
pub fn verifyRowsBitEqualBf16(before: []const u16, after: []const u16, verify_rows: usize, width: usize) bool {
    const n = std.math.mul(usize, verify_rows, width) catch return false;
    if (before.len < n or after.len < n) return false;
    return std.mem.eql(u16, before[0..n], after[0..n]);
}
