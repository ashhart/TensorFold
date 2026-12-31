//! In-place DFlash2 vocabulary shortlist slicing with per-stream hysteresis auto-widening.
const std = @import("std");
const hip = @import("hip");

pub const vocab_qwen4: usize = 248320;
pub const head_rows: usize = 98304;
pub const tail_lo: usize = 248000;
pub const tail_rows: usize = 320;
pub const total_rows: usize = head_rows + tail_rows;

pub const vocab_muse_glimmer: usize = 202048;

/// Contiguous frequent-head + special-tail token ID ranges for one model vocabulary.
pub const Spec = struct {
    vocab: usize,
    head_rows: usize,
    tail_lo: usize,
    tail_rows: usize,

    pub fn contains(s: Spec, tok: u32) bool {
        return tok < s.head_rows or (tok >= s.tail_lo and tok < s.tail_lo + s.tail_rows);
    }
};

pub const qwen4: Spec = .{ .vocab = vocab_qwen4, .head_rows = head_rows, .tail_lo = tail_lo, .tail_rows = tail_rows };
/// Muse-Glimmer 1.5 (200k frequency-ordered BPE + 2048 specials; active specials sit in 200000..200092).
pub const muse_glimmer: Spec = .{ .vocab = vocab_muse_glimmer, .head_rows = 81920, .tail_lo = 200000, .tail_rows = 256 };

/// Returns the shortlist range spec for a supported vocabulary size, else null.
pub fn specFor(vocab: usize) ?Spec {
    return switch (vocab) {
        vocab_qwen4 => qwen4,
        vocab_muse_glimmer => muse_glimmer,
        else => null,
    };
}

/// Two contiguous row views of an LM head covering `[0, head.n) U [tail_lo, tail_lo + tail.n)`.
pub const Slices = struct {
    head: hip.quant.Projection,
    tail: hip.quant.Projection,
    tail_lo: usize,
};

/// Reports whether `tok` lies inside the Qwen4 shortlist ranges.
pub fn inShortlist(tok: u32) bool {
    return qwen4.contains(tok);
}

/// Sliding 32-token hysteresis tracker that widens a stream to full vocabulary on sustained outside tokens.
pub const WidenTracker = struct {
    out_bits: u32 = 0,
    total: u32 = 0,
    widened: bool = false,

    pub fn reset(t: *WidenTracker) void {
        t.* = .{};
    }

    pub fn observeFor(t: *WidenTracker, spec: Spec, tok: u32) void {
        const outside: u32 = @intFromBool(!spec.contains(tok));
        t.out_bits = (t.out_bits << 1) | outside;
        if (t.total < (1 << 30)) t.total += 1;
        const cnt: u32 = @popCount(t.out_bits);
        if (cnt >= 6 or (t.total <= 32 and cnt >= 4 and cnt * 2 >= t.total)) {
            t.widened = true;
        }
    }

    pub fn observeSliceFor(t: *WidenTracker, spec: Spec, ids: []const u32) void {
        for (ids) |tok| t.observeFor(spec, tok);
    }

    pub fn observe(t: *WidenTracker, tok: u32) void {
        t.observeFor(qwen4, tok);
    }

    pub fn observeSlice(t: *WidenTracker, ids: []const u32) void {
        t.observeSliceFor(qwen4, ids);
    }
};

fn tableBytes(tables: hip.quant.Tables) u64 {
    return switch (tables) {
        .f32 => 4,
        .f16, .bf16 => 2,
    };
}

/// Zero-copy contiguous output-row view `[first_row, first_row + count)` of a row-major or packed-NVFP4 projection.
pub fn rowSlice(p: hip.quant.Projection, first_row: u32, count: u32) ?hip.quant.Projection {
    if (count == 0 or p.k == 0 or p.partial or p.fp8 != null) return null;
    const end = std.math.add(u32, first_row, count) catch return null;
    if (end > p.n) return null;
    const row0: u64 = first_row;
    const k: u64 = p.k;
    if (p.nvfp4) |h| {
        if (p.handle != null or h.records == 0 or h.globals != 0 or h.experts != 0) return null;
        if (first_row % 32 != 0 or count % 32 != 0 or k % hip.nvfp4_wmma.block != 0) return null;
        const tile_bytes = std.math.mul(u64, k / hip.nvfp4_wmma.block, hip.nvfp4_wmma.record) catch return null;
        const rec_off = std.math.mul(u64, row0 / 16, tile_bytes) catch return null;
        var m = h;
        m.records = std.math.add(u64, m.records, rec_off) catch return null;
        if (m.codes != 0) {
            const c_off = std.math.mul(u64, row0, k / 2) catch return null;
            m.codes = std.math.add(u64, m.codes, c_off) catch return null;
        }
        if (m.scale != 0) {
            const s_row = std.math.mul(u64, k / hip.quant.nvfp4.group, tableBytes(m.tables)) catch return null;
            const s_off = std.math.mul(u64, row0, s_row) catch return null;
            m.scale = std.math.add(u64, m.scale, s_off) catch return null;
        }
        return .{ .n = count, .k = p.k, .partial = false, .nvfp4 = m };
    }
    const handle = p.handle orelse return null;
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

/// Returns in-place head and tail views when `head` matches a supported shortlist vocabulary and format, else null.
pub fn headSlices(head: hip.quant.Projection) ?Slices {
    const spec = specFor(head.n) orelse return null;
    return .{
        .head = rowSlice(head, 0, @intCast(spec.head_rows)) orelse return null,
        .tail = rowSlice(head, @intCast(spec.tail_lo), @intCast(spec.tail_rows)) orelse return null,
        .tail_lo = spec.tail_lo,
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

test "Muse-Glimmer shortlist spec covers top 81920 BPE and 200000..200256 specials" {
    const sp = specFor(vocab_muse_glimmer).?;
    try std.testing.expect(sp.contains(0));
    try std.testing.expect(sp.contains(81919));
    try std.testing.expect(!sp.contains(81920));
    try std.testing.expect(!sp.contains(199999));
    try std.testing.expect(sp.contains(200000));
    try std.testing.expect(sp.contains(200092));
    try std.testing.expect(sp.contains(200255));
    try std.testing.expect(!sp.contains(200256));
    try std.testing.expectEqual(@as(?Spec, null), specFor(151936));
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
    // Muse-Glimmer special tokens (200000..200092) stay narrow under muse_glimmer spec.
    t.reset();
    t.observeSliceFor(muse_glimmer, &.{ 200000, 200008, 200022, 200023, 200090, 200092 });
    try std.testing.expect(!t.widened);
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
    try std.testing.expectEqual(tail_lo, sl.tail_lo);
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

    const mg_bf16: hip.quant.Projection = .{ .n = vocab_muse_glimmer, .k = 6656, .handle = .{ .bf16 = .{ .weight = 0x80000 } } };
    const msl = headSlices(mg_bf16).?;
    try std.testing.expectEqual(@as(u32, 81920), msl.head.n);
    try std.testing.expectEqual(@as(u32, 256), msl.tail.n);
    try std.testing.expectEqual(@as(usize, 200000), msl.tail_lo);
    try std.testing.expectEqual(@as(u64, 0x80000 + 200000 * 6656 * 2), msl.tail.handle.?.bf16.weight);

    // Packed NVFP4 records: each 16-row tile takes (k / 256) * 2304 bytes.
    const mg_nvfp4: hip.quant.Projection = .{
        .n = vocab_muse_glimmer,
        .k = 6656,
        .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = 0.25, .records = 0x100000 },
    };
    const msl_nv4 = headSlices(mg_nvfp4).?;
    try std.testing.expectEqual(@as(u32, 81920), msl_nv4.head.n);
    try std.testing.expectEqual(@as(u32, 256), msl_nv4.tail.n);
    try std.testing.expectEqual(@as(usize, 200000), msl_nv4.tail_lo);
    try std.testing.expectEqual(@as(u64, 0x100000), msl_nv4.head.nvfp4.?.records);
    const tile_bytes: u64 = (6656 / 256) * 2304;
    try std.testing.expectEqual(@as(u64, 0x100000 + (200000 / 16) * tile_bytes), msl_nv4.tail.nvfp4.?.records);
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(mg_nvfp4, 16, 32));
    try std.testing.expectEqual(@as(?hip.quant.Projection, null), rowSlice(mg_nvfp4, 0, 16));

    const unpacked_nvfp4: hip.quant.Projection = .{
        .n = vocab_muse_glimmer,
        .k = 6656,
        .nvfp4 = .{ .codes = 0x1000, .scale = 0x2000, .tables = .bf16, .global = 1.0 },
    };
    try std.testing.expectEqual(@as(?Slices, null), headSlices(unpacked_nvfp4));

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
    const fp8_p: hip.quant.Projection = .{ .n = vocab_qwen4, .k = 2048, .fp8 = undefined };
    try std.testing.expectEqual(@as(?Slices, null), headSlices(fp8_p));
}
