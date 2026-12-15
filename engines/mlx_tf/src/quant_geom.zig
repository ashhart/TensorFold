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
    const count = try t.checkedElemCount();
    const need = std.math.mul(usize, count, elem_bytes) catch return error.InvalidCheckpoint;
    if (t.bytes.len != need) return error.InvalidCheckpoint;
}

/// Recover `(bits, group_size)` and output bounds for declared `(rows, packed_cols, groups)`.
pub fn recoverParams(rows: usize, packed_cols: usize, groups: usize) st.Error!Geom {
    if (rows == 0 or packed_cols == 0 or groups == 0) return error.InvalidCheckpoint;
    for (cand_gs) |cg| {
        const k_cand = std.math.mul(usize, groups, cg) catch continue;
        for (cand_bits) |cb| {
            const row_bits = std.math.mul(usize, k_cand, cb) catch continue;
            const words = std.math.add(usize, row_bits, 31) catch continue;
            if (words / 32 == packed_cols) {
                const out_len = std.math.mul(usize, rows, k_cand) catch return error.InvalidCheckpoint;
                _ = std.math.mul(usize, out_len, @sizeOf(u16)) catch return error.InvalidCheckpoint;
                return .{
                    .rows = rows,
                    .packed_cols = packed_cols,
                    .groups = groups,
                    .bits = cb,
                    .gs = cg,
                    .k_dim = k_cand,
                    .out_len = out_len,
                };
            }
        }
    }
    return error.InvalidCheckpoint;
}

/// Validate a `.weight`/`.scales`/`.biases` triple and recover its quantization
/// geometry. Refuses any header whose declared shape its payload cannot cover.
pub fn checkQuantWeight(w: st.Tensor, sc: st.Tensor, bi: st.Tensor) st.Error!Geom {
    if (w.dtype != .u32 or w.rank != 2) return error.InvalidCheckpoint;
    const rows = w.shape[0];
    const packed_cols = w.shape[1];
    if (rows == 0 or packed_cols == 0) return error.InvalidCheckpoint;
    try checkSpan(w, 4);

    if (sc.rank == 0 or bi.rank == 0 or sc.rank > sc.shape.len or bi.rank > bi.shape.len) return error.InvalidCheckpoint;
    const groups = sc.shape[sc.rank - 1];
    if (groups == 0 or bi.shape[bi.rank - 1] != groups) return error.InvalidCheckpoint;
    const need_sb = std.math.mul(usize, rows, groups) catch return error.InvalidCheckpoint;
    if ((try sc.checkedElemCount()) < need_sb or (try bi.checkedElemCount()) < need_sb) return error.InvalidCheckpoint;
    try checkSpan(sc, sbElemBytes(sc.dtype) orelse return error.InvalidCheckpoint);
    try checkSpan(bi, sbElemBytes(bi.dtype) orelse return error.InvalidCheckpoint);

    return recoverParams(rows, packed_cols, groups);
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

/// A triple pinned to a published checkpoint header; `w_bytes`/`s_bytes`/`b_bytes`
/// are the real safetensors data_offsets widths (payloads are not read by the check).
const PubTriple = struct {
    stem: []const u8,
    w_shape: [2]usize,
    sb_shape: [2]usize,
    w_bytes: usize,
    s_bytes: usize,
    b_bytes: usize,
};

// mlx-community/SmolVLM-256M-Instruct-4bit @ 69cb5195f414ceb6398c5581254673d2c6c8d0d8,
// model.safetensors: declared dtypes/shapes/data_offsets of the vision tower's affine
// quantized triples, as the safetensors JSON header records them.
const pub_triples = [_]PubTriple{
    .{
        .stem = "vision_model.embeddings.position_embedding",
        .w_shape = .{ 1024, 96 }, // U32, data_offsets [97617408, 98010624)
        .sb_shape = .{ 1024, 12 }, // F16 scales [138189696, 138214272), biases [91349760, 91374336)
        .w_bytes = 98010624 - 97617408,
        .s_bytes = 138214272 - 138189696,
        .b_bytes = 91374336 - 91349760,
    },
    .{
        .stem = "vision_model.encoder.layers.0.self_attn.q_proj",
        .w_shape = .{ 768, 96 }, // U32, data_offsets [137351040, 137645952)
        .sb_shape = .{ 768, 12 }, // F16 scales [91708800, 91727232), biases [78884352, 78902784)
        .w_bytes = 137645952 - 137351040,
        .s_bytes = 91727232 - 91708800,
        .b_bytes = 78902784 - 78884352,
    },
    .{
        .stem = "vision_model.encoder.layers.0.mlp.fc1",
        .w_shape = .{ 3072, 96 }, // U32, data_offsets [140199552, 141379200)
        .sb_shape = .{ 3072, 12 }, // F16 scales [98748672, 98822400), biases [94095744, 94169472)
        .w_bytes = 141379200 - 140199552,
        .s_bytes = 98822400 - 98748672,
        .b_bytes = 94169472 - 94095744,
    },
    .{
        .stem = "vision_model.encoder.layers.0.mlp.fc2",
        .w_shape = .{ 768, 384 }, // U32, data_offsets [96437760, 97617408)
        .sb_shape = .{ 768, 48 }, // F16 scales [103005696, 103079424), biases [91226880, 91300608)
        .w_bytes = 97617408 - 96437760,
        .s_bytes = 103079424 - 103005696,
        .b_bytes = 91300608 - 91226880,
    },
};

test "published quantized vision checkpoint triples recover real geometry" {
    const gpa = std.testing.allocator;
    for (pub_triples) |p| {
        const w_buf = try gpa.alloc(u8, p.w_bytes);
        defer gpa.free(w_buf);
        const s_buf = try gpa.alloc(u8, p.s_bytes);
        defer gpa.free(s_buf);
        const b_buf = try gpa.alloc(u8, p.b_bytes);
        defer gpa.free(b_buf);
        const w = tOf(.u32, &p.w_shape, w_buf);
        const sc = tOf(.f16, &p.sb_shape, s_buf);
        const bi = tOf(.f16, &p.sb_shape, b_buf);
        const g = try checkQuantWeight(w, sc, bi);
        try std.testing.expectEqual(p.w_shape[0], g.rows);
        try std.testing.expectEqual(p.w_shape[1], g.packed_cols);
        try std.testing.expectEqual(p.sb_shape[1], g.groups);
        try std.testing.expectEqual(4, g.bits);
        try std.testing.expectEqual(64, g.gs);
        try std.testing.expectEqual(p.sb_shape[1] * 64, g.k_dim);
        try std.testing.expectEqual(p.w_shape[0] * p.sb_shape[1] * 64, g.out_len);
    }
}

test "checkQuantWeight refuses overflowing shapes and out-of-range rank" {
    const max = std.math.maxInt(usize);
    var w_buf: [2 * 8 * 4]u8 = @splat(0);
    var sb_buf: [2 * 1 * 2]u8 = @splat(0);
    const ok_w = tOf(.u32, &.{ 2, 8 }, &w_buf);
    const ok_sb = tOf(.bf16, &.{ 2, 1 }, &sb_buf);

    const ovf_w = tOf(.u32, &.{ max, 2 }, &w_buf);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(ovf_w, ok_sb, ok_sb));

    const ovf_sb = tOf(.bf16, &.{ max, 2, 1 }, &sb_buf);
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(ok_w, ovf_sb, ok_sb));
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(ok_w, ok_sb, ovf_sb));

    const bad_rank_sb = st.Tensor{ .bytes = &sb_buf, .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 7 };
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(ok_w, bad_rank_sb, ok_sb));
    try std.testing.expectError(error.InvalidCheckpoint, checkQuantWeight(ok_w, ok_sb, bad_rank_sb));
}

test "recoverParams continues past overflowing candidates and guards BF16 out_len byte overflow" {
    const groups = std.math.maxInt(usize) / 256 + 1;
    // (gs=64, bits=4) overflows groups*256, so probe must continue to valid (gs=32, bits=2).
    const g = try recoverParams(1, groups * 2, groups);
    try std.testing.expectEqual(@as(usize, 32), g.gs);
    try std.testing.expectEqual(@as(usize, 2), g.bits);
    try std.testing.expectEqual(groups * 32, g.out_len);

    // rows=4 produces out_len=groups*128 which fits usize, but out_len * @sizeOf(u16) overflows.
    try std.testing.expectError(error.InvalidCheckpoint, recoverParams(4, groups * 2, groups));
    try std.testing.expectError(error.InvalidCheckpoint, recoverParams(0, 8, 1));
    try std.testing.expectError(error.InvalidCheckpoint, recoverParams(1, 0, 1));
    try std.testing.expectError(error.InvalidCheckpoint, recoverParams(1, 8, 0));
}
