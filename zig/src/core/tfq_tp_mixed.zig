//! Shared 128-aligned Tensor Parallel (`Col-TP` and `Row-TP`) sharding for mixed-rowblk (`FLAG_PER_ROWBLK_RATE`) TFQ5.
const std = @import("std");
const tfq5 = @import("tfq5_format.zig");
const tp = @import("tfq_tp.zig");

pub const Error = tp.Error;
pub const Range = tp.Range;
pub const block_align = tp.block_align;

pub const Tfq5MixedShard = struct {
    r: u32,
    c: u32,
    words: []u32,
    scales: []u16,
    rowblk_rates: []u8,
    rowblk_word_offs: []u64,
    su: ?[]u16,
    sv: ?[]u16,

    pub fn deinit(self: *Tfq5MixedShard, alloc: std.mem.Allocator) void {
        alloc.free(self.words);
        alloc.free(self.scales);
        alloc.free(self.rowblk_rates);
        alloc.free(self.rowblk_word_offs);
        if (self.su) |s| alloc.free(s);
        if (self.sv) |s| alloc.free(s);
        self.* = undefined;
    }
};

/// Zero-copy Col-TP span for a mixed-rowblk TFQ5 `[r, c]` matrix sliced to output rows `row_range`.
pub fn colSpanTfq5Mixed(
    r: u32,
    c: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    row_range: Range,
) Error!tp.Tfq5ColSpan {
    const rr = try tp.validateAlignedSlice(r, row_range.start, row_range.count);
    if (c == 0 or (c % block_align) != 0) return error.InvalidMatrixGeometry;
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    if (rowblk_rates.len < nbr or rowblk_word_offs.len < nbr + 1) return error.InvalidMatrixGeometry;
    const br0: usize = rr.blockStart();
    const br1: usize = br0 + rr.blockCount();
    const w0: usize = std.math.cast(usize, rowblk_word_offs[br0]) orelse return error.InvalidMatrixGeometry;
    const w1: usize = std.math.cast(usize, rowblk_word_offs[br1]) orelse return error.InvalidMatrixGeometry;
    if (w1 < w0) return error.InvalidMatrixGeometry;
    return .{
        .word_off = w0,
        .word_count = w1 - w0,
        .sc_off = br0 * nbc,
        .sc_count = (br1 - br0) * nbc,
        .sv_off = rr.start,
        .r = rr.count,
        .c = c,
    };
}

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a mixed-rowblk TFQ5 matrix, rebasing `rowblk_word_offs`.
pub fn sliceTfq5ColMixed(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    su: ?[]align(1) const u16,
    sv: ?[]align(1) const u16,
    r: u32,
    c: u32,
    row_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq5MixedShard {
    tfq5.mixed.checkMixedLayout(r, c, rowblk_rates, rowblk_word_offs, words.len) catch return error.InvalidMatrixGeometry;
    const span = try colSpanTfq5Mixed(r, c, rowblk_rates, rowblk_word_offs, row_range);
    if (words.len < span.word_off + span.word_count or scales.len < span.sc_off + span.sc_count) {
        return error.InvalidMatrixGeometry;
    }
    const br0: usize = row_range.blockStart();
    const nr_blk: usize = row_range.blockCount();
    const out_w = try alloc.alloc(u32, span.word_count);
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, span.sc_count);
    errdefer alloc.free(out_sc);
    const out_rates = try alloc.alloc(u8, nr_blk);
    errdefer alloc.free(out_rates);
    const out_offs = try alloc.alloc(u64, nr_blk + 1);
    errdefer alloc.free(out_offs);

    for (0..span.word_count) |i| out_w[i] = words[span.word_off + i];
    for (0..span.sc_count) |i| out_sc[i] = scales[span.sc_off + i];
    @memcpy(out_rates, rowblk_rates[br0..][0..nr_blk]);
    const base_w = rowblk_word_offs[br0];
    for (0..nr_blk + 1) |i| out_offs[i] = rowblk_word_offs[br0 + i] - base_w;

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
        .words = out_w,
        .scales = out_sc,
        .rowblk_rates = out_rates,
        .rowblk_word_offs = out_offs,
        .su = out_su,
        .sv = out_sv,
    };
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a mixed-rowblk TFQ5 matrix, repacking per-rowblk offsets.
pub fn sliceTfq5RowMixed(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    su: ?[]align(1) const u16,
    sv: ?[]align(1) const u16,
    r: u32,
    c: u32,
    col_range: Range,
) (Error || std.mem.Allocator.Error)!Tfq5MixedShard {
    tfq5.mixed.checkMixedLayout(r, c, rowblk_rates, rowblk_word_offs, words.len) catch return error.InvalidMatrixGeometry;
    const cr = try tp.validateAlignedSlice(c, col_range.start, col_range.count);
    const nbr: usize = r / block_align;
    const nbc: usize = c / block_align;
    const bc0: usize = cr.blockStart();
    const nc_blk: usize = cr.blockCount();
    if (scales.len < nbr * nbc) return error.InvalidMatrixGeometry;

    const out_rates = try alloc.alloc(u8, nbr);
    errdefer alloc.free(out_rates);
    @memcpy(out_rates, rowblk_rates[0..nbr]);
    const out_offs = try alloc.alloc(u64, nbr + 1);
    errdefer alloc.free(out_offs);
    out_offs[0] = 0;
    for (0..nbr) |br| out_offs[br + 1] = out_offs[br] + @as(u64, nc_blk) * 256 * @as(u64, out_rates[br]);

    const out_w = try alloc.alloc(u32, @intCast(out_offs[nbr]));
    errdefer alloc.free(out_w);
    const out_sc = try alloc.alloc(u16, nbr * nc_blk);
    errdefer alloc.free(out_sc);
    for (0..nbr) |br| {
        const bw: usize = @as(usize, out_rates[br]) * 256;
        const dst_sc = br * nc_blk;
        const src_sc = br * nbc + bc0;
        for (0..nc_blk) |j| out_sc[dst_sc + j] = scales[src_sc + j];
        const dst_w: usize = @intCast(out_offs[br]);
        const src_w: usize = @as(usize, @intCast(rowblk_word_offs[br])) + bc0 * bw;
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
        .words = out_w,
        .scales = out_sc,
        .rowblk_rates = out_rates,
        .rowblk_word_offs = out_offs,
        .su = out_su,
        .sv = out_sv,
    };
}
