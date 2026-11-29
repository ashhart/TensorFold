//! Shared 128-aligned Tensor Parallel (`Col-TP` and `Row-TP`) sharding primitives for TFQ3, TFQ4, and TFQ5.
const std = @import("std");
const tfq4 = @import("tfq4_format.zig");
const tfq5 = @import("tfq5_format.zig");

pub const block_align: u32 = 128;

pub const Error = error{
    InvalidTpConfig,
    UnalignedTpShard,
    InvalidMatrixGeometry,
    InvalidTfqBits,
};

pub const TpMode = enum { col, row };

pub const Range = struct {
    start: u32,
    count: u32,

    pub fn end(self: Range) u32 {
        return self.start + self.count;
    }

    pub fn blockStart(self: Range) u32 {
        return self.start / block_align;
    }

    pub fn blockCount(self: Range) u32 {
        return self.count / block_align;
    }

    pub fn isFull(self: Range, total: u32) bool {
        return self.start == 0 and self.count == total;
    }
};

/// Validates a `[start, start + count)` slice inside `total` is non-empty and 128-aligned.
pub fn validateAlignedSlice(total: u32, start: u32, count: u32) Error!Range {
    if (total == 0 or (total % block_align) != 0) return error.InvalidMatrixGeometry;
    if (count == 0 or (start % block_align) != 0 or (count % block_align) != 0) return error.UnalignedTpShard;
    const stop = std.math.add(u32, start, count) catch return error.InvalidMatrixGeometry;
    if (stop > total) return error.InvalidMatrixGeometry;
    return .{ .start = start, .count = count };
}

/// Computes an equal-width 128-aligned TP range; rejects uneven or sub-128 per-rank shards.
pub fn computeEvenRange(total: u32, world: u32, rank: u32) Error!Range {
    if (world == 0 or rank >= world) return error.InvalidTpConfig;
    if (total == 0 or (total % block_align) != 0) return error.InvalidMatrixGeometry;
    if ((total % world) != 0) return error.UnalignedTpShard;
    const per = total / world;
    if ((per % block_align) != 0) return error.UnalignedTpShard;
    return .{ .start = rank * per, .count = per };
}

/// Computes a 128-block-aligned TP range (for dimensions like vocab where `total/128` may not divide `world`).
pub fn computeBlockRange(total: u32, world: u32, rank: u32) Error!Range {
    if (world == 0 or rank >= world) return error.InvalidTpConfig;
    if (total == 0 or (total % block_align) != 0) return error.InvalidMatrixGeometry;
    const blocks = total / block_align;
    if (blocks < world) return error.UnalignedTpShard;
    const base = blocks / world;
    const rem = blocks % world;
    const b_count = base + @as(u32, @intFromBool(rank < rem));
    const b_start = rank * base + @min(rank, rem);
    return .{ .start = b_start * block_align, .count = b_count * block_align };
}

/// Computes an even expert-index range `[first, first + count)` for MoE ranks.
pub fn computeExpertRange(num_experts: u32, world: u32, rank: u32) Error!Range {
    if (world == 0 or rank >= world) return error.InvalidTpConfig;
    if (num_experts == 0 or (num_experts % world) != 0) return error.UnalignedTpShard;
    const per = num_experts / world;
    return .{ .start = rank * per, .count = per };
}

pub const Tfq5ColSpan = struct {
    word_off: usize,
    word_count: usize,
    sc_off: usize,
    sc_count: usize,
    sv_off: u32,
    r: u32,
    c: u32,
};

/// Zero-copy Col-TP span for a TFQ5 `[r, c]` matrix sliced to output rows `row_range`.
pub fn colSpanTfq5(r: u32, c: u32, rate_x2: u32, row_range: Range) Error!Tfq5ColSpan {
    const rr = try validateAlignedSlice(r, row_range.start, row_range.count);
    if (c == 0 or (c % block_align) != 0) return error.InvalidMatrixGeometry;
    const rp = tfq5.rateParams(rate_x2) catch return error.InvalidTfqBits;
    const nbc: usize = c / block_align;
    const br0: usize = rr.blockStart();
    const nr_blk: usize = rr.blockCount();
    return .{
        .word_off = br0 * nbc * rp.block128_words,
        .word_count = nr_blk * nbc * rp.block128_words,
        .sc_off = br0 * nbc,
        .sc_count = nr_blk * nbc,
        .sv_off = rr.start,
        .r = rr.count,
        .c = c,
    };
}

pub const Tfq5Shard = struct {
    r: u32,
    c: u32,
    rate_x2: u32,
    words: []u32,
    scales: []u16,
    su: ?[]u16,
    sv: ?[]u16,

    pub fn deinit(self: *Tfq5Shard, alloc: std.mem.Allocator) void {
        alloc.free(self.words);
        alloc.free(self.scales);
        if (self.su) |s| alloc.free(s);
        if (self.sv) |s| alloc.free(s);
        self.* = undefined;
    }
};

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ5 matrix, slicing `sv` and preserving `su`.
pub fn sliceTfq5Col(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    su: ?[]align(1) const u16,
    sv: ?[]align(1) const u16,
    r: u32,
    c: u32,
    rate_x2: u32,
    row_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq5Shard {
    const span = try colSpanTfq5(r, c, rate_x2, row_range);
    if (words.len < span.word_off + span.word_count or scales.len < span.sc_off + span.sc_count) {
        return error.InvalidMatrixGeometry;
    }
    const out_w = try alloc.alloc(u32, span.word_count);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, span.sc_count);
    errdefer alloc.free(out_sc);
    for (0..span.word_count) |i| out_w[i] = words[span.word_off + i];
    for (0..span.sc_count) |i| out_sc[i] = scales[span.sc_off + i];

    var out_su: ?[]u16 = null;
    errdefer if (out_su) |s| alloc.free(s);
    if (su) |s| {
        if (s.len < c) return error.InvalidMatrixGeometry;
        const copy = try alloc.alloc(u16, c);
        for (0..c) |i| copy[i] = s[i];
        out_su = copy;
    }

    var out_sv: ?[]u16 = null;
    if (sv) |s| {
        if (s.len < r) return error.InvalidMatrixGeometry;
        const copy = try alloc.alloc(u16, span.r);
        for (0..span.r) |i| copy[i] = s[span.sv_off + i];
        out_sv = copy;
    }

    return .{
        .r = span.r,
        .c = span.c,
        .rate_x2 = rate_x2,
        .words = out_w,
        .scales = out_sc,
        .su = out_su,
        .sv = out_sv,
    };
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ5 matrix, slicing `su` and preserving `sv`.
pub fn sliceTfq5Row(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    su: ?[]align(1) const u16,
    sv: ?[]align(1) const u16,
    r: u32,
    c: u32,
    rate_x2: u32,
    col_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq5Shard {
    if (r == 0 or (r % block_align) != 0) return error.InvalidMatrixGeometry;
    const cr = try validateAlignedSlice(c, col_range.start, col_range.count);
    const rp = tfq5.rateParams(rate_x2) catch return error.InvalidTfqBits;
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    const bc0: usize = cr.blockStart();
    const nc_blk: usize = cr.blockCount();
    const bw: usize = rp.block128_words;
    if (words.len < nbr * nbc * bw or scales.len < nbr * nbc) return error.InvalidMatrixGeometry;

    const out_w = try alloc.alloc(u32, nbr * nc_blk * bw);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, nbr * nc_blk);
    errdefer alloc.free(out_sc);

    for (0..nbr) |br| {
        const dst_sc = br * nc_blk;
        const src_sc = br * nbc + bc0;
        for (0..nc_blk) |j| out_sc[dst_sc + j] = scales[src_sc + j];

        const dst_w = dst_sc * bw;
        const src_w = src_sc * bw;
        for (0..nc_blk * bw) |j| out_w[dst_w + j] = words[src_w + j];
    }

    var out_su: ?[]u16 = null;
    errdefer if (out_su) |s| alloc.free(s);
    if (su) |s| {
        if (s.len < c) return error.InvalidMatrixGeometry;
        const copy = try alloc.alloc(u16, cr.count);
        for (0..cr.count) |i| copy[i] = s[cr.start + i];
        out_su = copy;
    }

    var out_sv: ?[]u16 = null;
    if (sv) |s| {
        if (s.len < r) return error.InvalidMatrixGeometry;
        const copy = try alloc.alloc(u16, r);
        for (0..r) |i| copy[i] = s[i];
        out_sv = copy;
    }

    return .{
        .r = r,
        .c = cr.count,
        .rate_x2 = rate_x2,
        .words = out_w,
        .scales = out_sc,
        .su = out_su,
        .sv = out_sv,
    };
}

pub const Tfq4Shard = struct {
    r: u32,
    c: u32,
    b_bits: u32,
    r_sign_off: u32,
    k_sign_off: u32,
    words: []u32,
    scales: []u16,

    pub fn deinit(self: *Tfq4Shard, alloc: std.mem.Allocator) void {
        alloc.free(self.words);
        alloc.free(self.scales);
        self.* = undefined;
    }
};

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ4 (`b_bits == 2` or `225`) matrix.
pub fn sliceTfq4Col(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    r: u32,
    c: u32,
    b_bits: u32,
    row_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq4Shard {
    if (!tfq4.isTfq4Bits(b_bits)) return error.InvalidTfqBits;
    if (c == 0 or (c % block_align) != 0) return error.InvalidMatrixGeometry;
    const rr = try validateAlignedSlice(r, row_range.start, row_range.count);
    const nbc: usize = c / block_align;
    const blk_w: usize = if (b_bits == 225) 9 else 8;
    const row_w: usize = nbc * blk_w;
    if (words.len < @as(usize, r) * row_w or scales.len < (r / block_align) * nbc) {
        return error.InvalidMatrixGeometry;
    }

    const out_w = try alloc.alloc(u32, @as(usize, rr.count) * row_w);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, @as(usize, rr.blockCount()) * nbc);
    const w_off = @as(usize, rr.start) * row_w;
    for (0..out_w.len) |i| out_w[i] = words[w_off + i];
    const sc_off = @as(usize, rr.blockStart()) * nbc;
    for (0..out_sc.len) |i| out_sc[i] = scales[sc_off + i];

    return .{
        .r = rr.count,
        .c = c,
        .b_bits = b_bits,
        .r_sign_off = rr.start,
        .k_sign_off = 0,
        .words = out_w,
        .scales = out_sc,
    };
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ4 (`b_bits == 2` or `225`) matrix.
pub fn sliceTfq4Row(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    r: u32,
    c: u32,
    b_bits: u32,
    col_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq4Shard {
    if (!tfq4.isTfq4Bits(b_bits)) return error.InvalidTfqBits;
    if (r == 0 or (r % block_align) != 0) return error.InvalidMatrixGeometry;
    const cr = try validateAlignedSlice(c, col_range.start, col_range.count);
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    const bc0: usize = cr.blockStart();
    const nc_blk: usize = cr.blockCount();
    const blk_w: usize = if (b_bits == 225) 9 else 8;
    if (words.len < @as(usize, r) * nbc * blk_w or scales.len < nbr * nbc) return error.InvalidMatrixGeometry;

    const out_w = try alloc.alloc(u32, @as(usize, r) * nc_blk * blk_w);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, nbr * nc_blk);

    for (0..r) |row| {
        const dst = row * nc_blk * blk_w;
        const src = (row * nbc + bc0) * blk_w;
        for (0..nc_blk * blk_w) |j| out_w[dst + j] = words[src + j];
    }
    for (0..nbr) |br| {
        const dst = br * nc_blk;
        const src = br * nbc + bc0;
        for (0..nc_blk) |j| out_sc[dst + j] = scales[src + j];
    }

    return .{
        .r = r,
        .c = cr.count,
        .b_bits = b_bits,
        .r_sign_off = 0,
        .k_sign_off = cr.start,
        .words = out_w,
        .scales = out_sc,
    };
}

pub const Tfq3Shard = struct {
    r: u32,
    c: u32,
    b_bits: u32,
    r_sign_off: u32,
    k_sign_off: u32,
    bc_lead: u32,
    words: []u32,
    scales: []u16,

    pub fn deinit(self: *Tfq3Shard, alloc: std.mem.Allocator) void {
        alloc.free(self.words);
        alloc.free(self.scales);
        self.* = undefined;
    }
};

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ3 (`b_bits in 3..5`) matrix.
pub fn sliceTfq3Col(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    r: u32,
    c: u32,
    b_bits: u32,
    row_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq3Shard {
    if (b_bits < 3 or b_bits > 5) return error.InvalidTfqBits;
    if (c == 0 or (c % block_align) != 0) return error.InvalidMatrixGeometry;
    const rr = try validateAlignedSlice(r, row_range.start, row_range.count);
    const nbc: usize = c / block_align;
    const blk_w: usize = @as(usize, b_bits) * 2 * 32;
    const rb_w: usize = nbc * blk_w;
    const nrb: usize = r / 16;
    if (words.len < nrb * rb_w or scales.len < (r / block_align) * nbc) return error.InvalidMatrixGeometry;

    const rb0: usize = rr.start / 16;
    const nr_rb: usize = rr.count / 16;
    const out_w = try alloc.alloc(u32, nr_rb * rb_w);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, @as(usize, rr.blockCount()) * nbc);
    const w_off = rb0 * rb_w;
    for (0..out_w.len) |i| out_w[i] = words[w_off + i];
    const sc_off = @as(usize, rr.blockStart()) * nbc;
    for (0..out_sc.len) |i| out_sc[i] = scales[sc_off + i];

    return .{
        .r = rr.count,
        .c = c,
        .b_bits = b_bits,
        .r_sign_off = rr.start,
        .k_sign_off = 0,
        .bc_lead = 0,
        .words = out_w,
        .scales = out_sc,
    };
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ3 matrix, keeping 1 predecessor block when `bc0 > 0`.
pub fn sliceTfq3Row(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    r: u32,
    c: u32,
    b_bits: u32,
    col_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq3Shard {
    if (b_bits < 3 or b_bits > 5) return error.InvalidTfqBits;
    if (r == 0 or (r % block_align) != 0) return error.InvalidMatrixGeometry;
    const cr = try validateAlignedSlice(c, col_range.start, col_range.count);
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    const nrb: usize = r / 16;
    const bc0: usize = cr.blockStart();
    const nc_blk: usize = cr.blockCount();
    const bc_lead: usize = if (bc0 > 0) 1 else 0;
    const stored_bc: usize = nc_blk + bc_lead;
    const blk_w: usize = @as(usize, b_bits) * 2 * 32;
    if (words.len < nrb * nbc * blk_w or scales.len < nbr * nbc) return error.InvalidMatrixGeometry;

    const out_w = try alloc.alloc(u32, nrb * stored_bc * blk_w);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, nbr * nc_blk);

    for (0..nrb) |rb| {
        const dst = rb * stored_bc * blk_w;
        const src = (rb * nbc + (bc0 - bc_lead)) * blk_w;
        for (0..stored_bc * blk_w) |j| out_w[dst + j] = words[src + j];
    }
    for (0..nbr) |br| {
        const dst = br * nc_blk;
        const src = br * nbc + bc0;
        for (0..nc_blk) |j| out_sc[dst + j] = scales[src + j];
    }

    return .{
        .r = r,
        .c = cr.count,
        .b_bits = b_bits,
        .r_sign_off = 0,
        .k_sign_off = cr.start,
        .bc_lead = @intCast(bc_lead),
        .words = out_w,
        .scales = out_sc,
    };
}

pub const mixed = @import("tfq_tp_mixed.zig");
pub const Tfq5MixedShard = mixed.Tfq5MixedShard;
pub const colSpanTfq5Mixed = mixed.colSpanTfq5Mixed;
pub const sliceTfq5ColMixed = mixed.sliceTfq5ColMixed;
pub const sliceTfq5RowMixed = mixed.sliceTfq5RowMixed;

test {
    _ = @import("tfq_tp_test.zig");
}
