//! Geometry validation for MLX-affine quantized weight/scales/biases triples.
//!
//! The vision dequant path reads `rows`/`packed_cols`/`groups` from the declared
//! safetensors shapes and then indexes the payloads. A header that lies about its
//! span — or scales that under-cover `rows * groups` — used to index out of
//! bounds. `checkQuantWeight` proves the invariants first: dtype, rank, exact
//! byte span, scales/biases coverage, and a `(bits, group_size)` pair that
//! reproduces `packed_cols`. Pure module, no Metal, so it is host-testable.

const std = @import("std");
const st = @import("safetensors.zig");

pub const Geom = struct {
    /// Rows of the packed weight (and the scale/bias rows it implies).
    rows: usize,
    /// U32 words per packed row.
    packed_cols: usize,
    /// Affine groups per row (scales/biases columns).
    groups: usize,
    /// Recovered quantization bit width.
    bits: usize,
    /// Recovered group size.
    gs: usize,
    /// Logical output columns: `groups * gs`.
    k_dim: usize,
    /// Total dequantized elements: `rows * k_dim`.
    out_len: usize,
};

/// Candidate `(group_size, bits)` pairs MLX-affine checkpoints use, in the
/// probe order the unpack loop used before this check existed.
const cand_bits = [_]usize{ 4, 8, 6, 3, 2, 5 };
const cand_gs = [_]usize{ 64, 32, 128 };

fn sbElemBytes(dt: st.DType) ?usize {
    return switch (dt) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => null,
    };
}

fn checkSpan(t: st.Tensor, elem_bytes: usize) st.Error!void {
    const need = std.math.mul(usize, t.elemCount(), elem_bytes) catch return error.InvalidCheckpoint;
    if (t.bytes.len != need) return error.InvalidCheckpoint;
}

/// Validate a `.weight`/`.scales`/`.biases` triple and recover its quantization
/// geometry. Refuses any header whose declared shape its payload cannot cover.
pub fn checkQuantWeight(w: st.Tensor, sc: st.Tensor, bi: st.Tensor) st.Error!Geom {
    if (w.dtype != .u32 or w.rank != 2) return error.InvalidCheckpoint;
    const rows = w.shape[0];
    const packed_cols = w.shape[1];
    if (rows == 0 or packed_cols == 0) return error.InvalidCheckpoint;
    try checkSpan(w, 4);

    if (sc.rank == 0 or bi.rank == 0) return error.InvalidCheckpoint;
    const groups = sc.shape[sc.rank - 1];
    if (groups == 0 or bi.shape[bi.rank - 1] != groups) return error.InvalidCheckpoint;
    const need_sb = std.math.mul(usize, rows, groups) catch return error.InvalidCheckpoint;
    if (sc.elemCount() < need_sb or bi.elemCount() < need_sb) return error.InvalidCheckpoint;
    try checkSpan(sc, sbElemBytes(sc.dtype) orelse return error.InvalidCheckpoint);
    try checkSpan(bi, sbElemBytes(bi.dtype) orelse return error.InvalidCheckpoint);

    for (cand_gs) |cg| {
        const k_cand = std.math.mul(usize, groups, cg) catch return error.InvalidCheckpoint;
        for (cand_bits) |cb| {
            const row_bits = std.math.mul(usize, k_cand, cb) catch return error.InvalidCheckpoint;
            const words = std.math.add(usize, row_bits, 31) catch return error.InvalidCheckpoint;
            if (words / 32 == packed_cols) {
                return .{
                    .rows = rows,
                    .packed_cols = packed_cols,
                    .groups = groups,
                    .bits = cb,
                    .gs = cg,
                    .k_dim = k_cand,
                    .out_len = std.math.mul(usize, rows, k_cand) catch return error.InvalidCheckpoint,
                };
            }
        }
    }
    return error.InvalidCheckpoint;
}

fn tOf(dtype: st.DType, shape: []const usize, bytes: []const u8) st.Tensor {
    var t: st.Tensor = .{ .bytes = bytes, .dtype = dtype, .rank = shape.len };
    for (shape, 0..) |d, i| t.shape[i] = d;
    return t;
}

test "valid 4-bit gs64 triple recovers geometry" {
    var w_buf: [2 * 8 * 4]u8 = undefined; // [2,8] U32 words
    var sb_buf: [2 * 1 * 2]u8 = undefined; // [2,1] bf16 scales/biases
    const w = tOf(.u32, &.{ 2, 8 }, &w_buf);
    const sc = tOf(.bf16, &.{ 2, 1 }, &sb_buf);
    const bi = tOf(.bf16, &.{ 2, 1 }, &sb_buf);
    const g = try checkQuantWeight(w, sc, bi);
    try std.testing.expectEqual(2, g.rows);
    try std.testing.expectEqual(8, g.packed_cols);
    try std.testing.expectEqual(1, g.groups);
    try std.testing.expectEqual(4, g.bits);
    try std.testing.expectEqual(64, g.gs);
    try std.testing.expectEqual(64, g.k_dim);
    try std.testing.expectEqual(128, g.out_len);
}

test "mis-shaped quantized triples are refused" {
    var w_buf: [2 * 8 * 4]u8 = undefined;
    var sb_buf: [2 * 1 * 2]u8 = undefined;
    const sc = tOf(.bf16, &.{ 2, 1 }, &sb_buf);
    const bi = tOf(.bf16, &.{ 2, 1 }, &sb_buf);
    const cases = [_]st.Tensor{
        // weight: wrong dtype, wrong rank, truncated span, zero dims
        tOf(.bf16, &.{ 2, 8 }, &w_buf),
        tOf(.u32, &.{16}, &w_buf),
        tOf(.u32, &.{ 2, 8 }, w_buf[0..63]),
        tOf(.u32, &.{ 0, 8 }, &w_buf),
        tOf(.u32, &.{ 2, 0 }, &w_buf),
        // no (bits, gs) candidate reproduces packed_cols
        tOf(.u32, &.{ 2, 7 }, w_buf[0 .. 2 * 7 * 4]),
    };
    for (cases) |bad_w| {
        try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(bad_w, sc, bi));
    }
}

test "under-covering scales and biases are refused" {
    var w_buf: [2 * 8 * 4]u8 = undefined;
    var sb_buf: [2 * 2 * 2]u8 = undefined;
    const w = tOf(.u32, &.{ 2, 8 }, &w_buf);
    const sc = tOf(.bf16, &.{ 2, 1 }, sb_buf[0..4]);
    const bi = tOf(.bf16, &.{ 2, 1 }, sb_buf[4..8]);
    // scales declare [1,1] but geometry needs rows*groups = 2*1 = 2 elements
    const sc_short = tOf(.bf16, &.{ 1, 1 }, sb_buf[0..2]);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(w, sc_short, bi));
    // biases last dim disagrees with scales
    const bi_wide = tOf(.bf16, &.{ 2, 2 }, &sb_buf);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(w, sc, bi_wide));
    // scales payload truncated relative to declared shape
    const sc_span = tOf(.bf16, &.{ 2, 1 }, sb_buf[0..2]);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(w, sc_span, bi));
    // non-float scale dtype
    var u32_sb: [2 * 1 * 4]u8 = undefined;
    const sc_u32 = tOf(.u32, &.{ 2, 1 }, &u32_sb);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(w, sc_u32, bi));
    // zero groups
    const sc_zero = tOf(.bf16, &.{ 2, 0 }, &sb_buf);
    const bi_zero = tOf(.bf16, &.{ 2, 0 }, &sb_buf);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(w, sc_zero, bi_zero));
    // sanity: the valid triple still passes next to every refusal
    _ = try checkQuantWeight(w, sc, bi);
}

test "8-bit gs64 triple recovers geometry" {
    // groups=1, gs=64, bits=8 -> (64*8+31)/32 = 16 words per row
    var w_buf: [1 * 16 * 4]u8 = undefined;
    var sb_buf: [1 * 1 * 4]u8 = undefined;
    const w = tOf(.u32, &.{ 1, 16 }, &w_buf);
    const sc = tOf(.f32, &.{ 1, 1 }, &sb_buf);
    const bi = tOf(.f32, &.{ 1, 1 }, &sb_buf);
    const g = try checkQuantWeight(w, sc, bi);
    try std.testing.expectEqual(8, g.bits);
    try std.testing.expectEqual(64, g.gs);
    try std.testing.expectEqual(64, g.k_dim);
}

test "first matching candidate wins ambiguous words-per-group" {
    // 8 words per group is both (gs=64, bits=4) and (gs=32, bits=8);
    // the probe order keeps the historical (64, 4) answer.
    var w_buf: [1 * 8 * 4]u8 = undefined;
    var sb_buf: [1 * 1 * 2]u8 = undefined;
    const w = tOf(.u32, &.{ 1, 8 }, &w_buf);
    const sc = tOf(.bf16, &.{ 1, 1 }, &sb_buf);
    const bi = tOf(.bf16, &.{ 1, 1 }, &sb_buf);
    const g = try checkQuantWeight(w, sc, bi);
    try std.testing.expectEqual(4, g.bits);
    try std.testing.expectEqual(64, g.gs);
}
