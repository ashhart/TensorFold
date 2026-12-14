//! In-place Qwen4 DFlash2 vocabulary shortlist slicing with per-stream hysteresis auto-widening.
const std = @import("std");
const hip = @import("hip");

pub const vocab_qwen4: usize = 248320;
pub const head_rows: usize = 98304;
pub const tail_lo: usize = 248000;
pub const tail_rows: usize = 320;
pub const total_rows: usize = head_rows + tail_rows;

/// Two contiguous row views of a Qwen4 LM head covering `[0, 98304) U [248000, 248320)`.
pub const Slices = struct {
    head: hip.quant.Projection,
    tail: hip.quant.Projection,
};

/// Reports whether `tok` lies inside the Qwen4 shortlist ranges.
pub fn inShortlist(tok: u32) bool {
    return tok < head_rows or (tok >= tail_lo and tok < tail_lo + tail_rows);
}

/// Sliding 32-token hysteresis tracker that widens a stream to full vocabulary on sustained outside tokens.
pub const WidenTracker = struct {
    out_bits: u32 = 0,
    total: u32 = 0,
    widened: bool = false,

    pub fn reset(t: *WidenTracker) void {
        t.* = .{};
    }

    pub fn observe(t: *WidenTracker, tok: u32) void {
        const outside: u32 = @intFromBool(!inShortlist(tok));
        t.out_bits = (t.out_bits << 1) | outside;
        if (t.total < (1 << 30)) t.total += 1;
        const cnt: u32 = @popCount(t.out_bits);
        if (cnt >= 6 or (t.total <= 32 and cnt >= 4 and cnt * 2 >= t.total)) {
            t.widened = true;
        }
    }

    pub fn observeSlice(t: *WidenTracker, ids: []const u32) void {
        for (ids) |tok| t.observe(tok);
    }
};

fn tableBytes(tables: hip.quant.Tables) u64 {
    return switch (tables) {
        .f32 => 4,
        .f16, .bf16 => 2,
    };
}

/// Zero-copy contiguous output-row view `[first_row, first_row + count)` of a row-major projection.
pub fn rowSlice(p: hip.quant.Projection, first_row: u32, count: u32) ?hip.quant.Projection {
    if (count == 0 or p.k == 0 or p.partial or p.nvfp4 != null or p.fp8 != null) return null;
    const end = std.math.add(u32, first_row, count) catch return null;
    if (end > p.n) return null;
    const handle = p.handle orelse return null;
    const row0: u64 = first_row;
    const k: u64 = p.k;
    const sliced: hip.quant.Handle = switch (handle) {
        .mlx => |h| blk: {
            if (h.group == 0 or h.bits == 0 or h.bits > 8 or k % h.group != 0) return null;
            const row_bits = std.math.mul(u64, k, h.bits) catch return null;
            if (row_bits % 32 != 0) return null;
            const word_off = std.math.mul(u64, row0, row_bits / 8) catch return null;
            const tbl_row = std.math.mul(u64, k / h.group, tableBytes(h.tables)) catch return null;
            const tbl_off = std.math.mul(u64, row0, tbl_row) catch return null;
            var m = h;
            m.words = std.math.add(u64, m.words, word_off) catch return null;
            m.scale = std.math.add(u64, m.scale, tbl_off) catch return null;
            m.bias = std.math.add(u64, m.bias, tbl_off) catch return null;
            break :blk .{ .mlx = m };
        },
        .dense => |h| blk: {
            if (h.dtype != .f32 and h.dtype != .bf16 and h.dtype != .f16) return null;
            const row_bytes = std.math.mul(u64, k, h.dtype.size()) catch return null;
            const off = std.math.mul(u64, row0, row_bytes) catch return null;
            var m = h;
            m.weight = std.math.add(u64, m.weight, off) catch return null;
            break :blk .{ .dense = m };
        },
        .bf16 => |h| blk: {
            const row_bytes = std.math.mul(u64, k, 2) catch return null;
            const off = std.math.mul(u64, row0, row_bytes) catch return null;
            break :blk .{ .bf16 = .{ .weight = std.math.add(u64, h.weight, off) catch return null } };
        },
    };
    return .{ .n = count, .k = p.k, .partial = false, .handle = sliced };
}

/// Returns in-place head and tail views when `head` matches Qwen4's vocabulary and format, else null.
pub fn headSlices(head: hip.quant.Projection) ?Slices {
    if (head.n != vocab_qwen4) return null;
    return .{
        .head = rowSlice(head, 0, @intCast(head_rows)) orelse return null,
        .tail = rowSlice(head, @intCast(tail_lo), @intCast(tail_rows)) orelse return null,
    };
}

test "inShortlist covers Qwen4 head and special tail ranges exclusively" {
    try std.testing.expect(inShortlist(0));
    try std.testing.expect(inShortlist(head_rows - 1));
    try std.testing.expect(!inShortlist(head_rows));
    try std.testing.expect(!inShortlist(tail_lo - 1));
    try std.testing.expect(inShortlist(tail_lo));
    try std.testing.expect(inShortlist(vocab_qwen4 - 1));
    try std.testing.expect(!inShortlist(vocab_qwen4));
}

test "WidenTracker stays narrow on occasional outside tokens and widens on sustained bursts" {
    var t: WidenTracker = .{};
    for (0..32) |i| t.observe(if (i % 8 == 0) 150000 else @intCast(i));
    try std.testing.expect(!t.widened);
    // Six outside tokens inside a 32-token window trigger permanent widening until reset.
    for (0..6) |_| t.observe(160000);
    try std.testing.expect(t.widened);
    t.observe(42);
    try std.testing.expect(t.widened);
    t.reset();
    try std.testing.expect(!t.widened);
    // Early-stream rule: 4 outside out of first 6 tokens widens immediately.
    t.observeSlice(&.{ 10, 150000, 150001, 20, 150002, 150003 });
    try std.testing.expect(t.widened);
}

test "rowSlice computes exact device offsets for mlx, dense, and bf16 projections" {
    const mlx_p: hip.quant.Projection = .{
        .n = vocab_qwen4,
        .k = 2048,
        .handle = .{ .mlx = .{ .words = 0x10000, .scale = 0x20000, .bias = 0x30000, .tables = .bf16, .bits = 6, .group = 64 } },
    };
    const sl = headSlices(mlx_p).?;
    try std.testing.expectEqual(@as(u32, head_rows), sl.head.n);
    try std.testing.expectEqual(@as(u32, tail_rows), sl.tail.n);
    // 2048 * 6 / 8 = 1536 bytes per row for words; (2048 / 64) * 2 = 64 bytes per row for scales and biases.
    try std.testing.expectEqual(@as(u64, 0x10000 + @as(u64, tail_lo) * 1536), sl.tail.handle.?.mlx.words);
    try std.testing.expectEqual(@as(u64, 0x20000 + @as(u64, tail_lo) * 64), sl.tail.handle.?.mlx.scale);
    try std.testing.expectEqual(@as(u64, 0x30000 + @as(u64, tail_lo) * 64), sl.tail.handle.?.mlx.bias);

    const bf16_p: hip.quant.Projection = .{ .n = vocab_qwen4, .k = 1024, .handle = .{ .bf16 = .{ .weight = 0x40000 } } };
    const bsl = headSlices(bf16_p).?;
    try std.testing.expectEqual(@as(u64, 0x40000 + @as(u64, tail_lo) * 2048), bsl.tail.handle.?.bf16.weight);

    const dense_p: hip.quant.Projection = .{ .n = vocab_qwen4, .k = 512, .handle = .{ .dense = .{ .weight = 0x50000, .dtype = .bf16 } } };
    const dsl = headSlices(dense_p).?;
    try std.testing.expectEqual(@as(u64, 0x50000 + @as(u64, tail_lo) * 1024), dsl.tail.handle.?.dense.weight);

    var wrong_vocab = mlx_p;
    wrong_vocab.n = 151936;
    try std.testing.expectEqual(@as(?Slices, null), headSlices(wrong_vocab));
    var partial_p = mlx_p;
    partial_p.partial = true;
    try std.testing.expectEqual(@as(?Slices, null), headSlices(partial_p));
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(mlx_p, 0, 0));
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(mlx_p, std.math.maxInt(u32), 1));
    var zero_k = mlx_p;
    zero_k.k = 0;
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(zero_k, 0, 16));
    var zero_bits = mlx_p;
    zero_bits.handle = .{ .mlx = .{ .words = 0x10000, .scale = 0x20000, .bias = 0x30000, .tables = .bf16, .bits = 0, .group = 64 } };
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(zero_bits, 0, 16));
    const nvfp4_p: hip.quant.Projection = .{ .n = vocab_qwen4, .k = 2048, .nvfp4 = undefined };
    try std.testing.expectEqual(@as(?Slices, null), headSlices(nvfp4_p));
    const fp8_p: hip.quant.Projection = .{ .n = vocab_qwen4, .k = 2048, .fp8 = undefined };
    try std.testing.expectEqual(@as(?Slices, null), headSlices(fp8_p));
}
