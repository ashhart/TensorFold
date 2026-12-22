//! Myelin's exactness gate: what a candidate is fed, at which row counts it is checked, and what it may then serve.
const std = @import("std");
const open = @import("open_kernels.zig");

/// A lane projection candidate is checked at every row count from 1 to this (or its test rows) and serves no more.
pub const gate_rows: u32 = 64;
/// An open kernel is checked at one row (open_verify.zig), so it serves one-row dispatches only.
pub const open_rows: u32 = 1;

/// The row counts a candidate is checked at, 1 through this, and the most rows it may then serve.
pub fn checkedRows(test_rows: u32, capacity: u32) u32 {
    return @max(1, @min(@min(test_rows, capacity), gate_rows));
}

/// Whether an open kernel may replace main's at a dispatch of `rows` rows.
pub fn openServes(rows: u32) bool {
    return rows == open_rows;
}

/// Exact row counts verified 0-ULP bit-exact by the Day-0 open-kernel harness for `kind`.
pub fn day0VerifiedRows(kind: open.OpenKind) open.VerifiedRows {
    return switch (kind) {
        .day0_add_norm => open.VerifiedRows.of(&.{ 1, 4 }),
        .day0_silu_mul => open.VerifiedRows.of(&.{open_rows}),
        .day0_gemm => open.VerifiedRows.of(&.{ 16, 64 }),
        .day0_qmm => open.VerifiedRows.of(&.{ 5, 32 }),
        .day0_gemv, .day0_gate_up, .day0_qmv, .day0_qmv_gate_up => open.VerifiedRows.of(&.{open_rows}),
        else => open.VerifiedRows.of(&.{open_rows}),
    };
}

/// Whether a Day-0 open kernel of `kind` serves `rows`: strictly limited to row counts verified 0-ULP exact.
pub fn day0OpenServes(kind: open.OpenKind, rows: u32) bool {
    if (rows == 0) return false;
    return if (kind.isDay0()) day0VerifiedRows(kind).contains(rows) else openServes(rows);
}

/// A dispatch of more rows than this, one 16-row block, takes its shape's wide slot whatever pass it belongs to.
pub const block_rows: u32 = 16;
/// A promoted variant is checked on to its slot's widest dispatch, at most this: the rows of one short reg key.
pub const wide_rows: u32 = 128;

/// Whether a dispatch belongs to its shape's wide slot: a prompt pass's, or a decode round's past one block.
pub fn wideSlot(prompt: bool, rows: u32) bool {
    return prompt or rows > block_rows;
}

/// Whether a variant checked to `checked` rows may run a dispatch of `rows` where main's key holds `main_rows`.
pub fn serves(rows: u32, checked: u32, main_rows: u32) bool {
    return rows <= checked or checked >= main_rows;
}

/// Failed checks a variant may have at one block count before it is left to main's kernel from there up.
pub const max_check_errors: u8 = 3;

/// The timed block counts after a check at `bit` failed for the `errors`-th time: unchanged until the last allowed.
pub fn afterError(timed: u8, bit: u8, errors: u8) u8 {
    return if (errors >= max_check_errors) timed | ~(bit - 1) else timed;
}

/// A dispatch's count of 16-row blocks as a bit: a variant is timed, and served, one block count at a time.
pub fn blockBit(rows: u32) u8 {
    return @as(u8, 1) << @intCast(@min((@max(rows, 1) - 1) / block_rows, 7));
}

/// The top row of the lowest block count not yet in `timed` that a slot of `peak` rows dispatches; null: none.
pub fn nextBlock(timed: u8, peak: u32, capacity: u32) ?u32 {
    const most = @min(@min(peak, capacity), wide_rows);
    var top: u32 = block_rows;
    while (top - block_rows < most) : (top += block_rows) {
        if (timed & blockBit(top) == 0) return @min(@min(top, capacity), wide_rows);
    }
    return null;
}

/// A gate activation: BF16 of either sign with exponents from 2^-12 to 2^12, so an f32 sum of 64 depends on its order.
pub fn wideBf16(seed: *u64) u16 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    const r: u32 = @truncate(seed.* >> 32);
    const exponent: u32 = 127 - 12 + r % 25;
    return @truncate(((r >> 31) << 15) | (exponent << 7) | ((r >> 8) & 0x7f));
}

pub fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "a candidate serves only the rows it was checked at" {
    try std.testing.expectEqual(@as(u32, 16), checkedRows(16, 128));
    try std.testing.expectEqual(gate_rows, checkedRows(2048, 2048));
    try std.testing.expectEqual(@as(u32, 1), checkedRows(64, 1)); // compact_m1
    try std.testing.expectEqual(@as(u32, 1), checkedRows(0, 128));
    try std.testing.expect(openServes(1) and !openServes(2) and !openServes(16) and !openServes(0));
    try std.testing.expect(day0OpenServes(.day0_gemm, 16) and day0OpenServes(.day0_gemm, 64));
    try std.testing.expect(!day0OpenServes(.day0_gemm, 0) and !day0OpenServes(.day0_gemm, 1) and !day0OpenServes(.day0_gemm, 32) and !day0OpenServes(.day0_gemm, 128));
    try std.testing.expect(day0OpenServes(.day0_qmm, 5) and day0OpenServes(.day0_qmm, 32));
    try std.testing.expect(!day0OpenServes(.day0_qmm, 0) and !day0OpenServes(.day0_qmm, 1) and !day0OpenServes(.day0_qmm, 16) and !day0OpenServes(.day0_qmm, 128));
    try std.testing.expect(day0OpenServes(.day0_add_norm, 1) and day0OpenServes(.day0_add_norm, 4));
    try std.testing.expect(!day0OpenServes(.day0_add_norm, 2) and !day0OpenServes(.day0_add_norm, 64));
    try std.testing.expect(day0OpenServes(.day0_silu_mul, 1) and !day0OpenServes(.day0_silu_mul, 2) and !day0OpenServes(.day0_silu_mul, 64));
    try std.testing.expect(day0OpenServes(.day0_gemv, 1) and !day0OpenServes(.day0_gemv, 2));
    try std.testing.expect(day0OpenServes(.day0_gate_up, 1) and !day0OpenServes(.day0_gate_up, 4));
    try std.testing.expect(day0OpenServes(.day0_qmv, 1) and !day0OpenServes(.day0_qmv, 2));
    try std.testing.expect(day0OpenServes(.day0_qmv_gate_up, 1) and !day0OpenServes(.day0_qmv_gate_up, 2));
    try std.testing.expect(day0OpenServes(.norm_xs, 1) and !day0OpenServes(.norm_xs, 2));
}

test "decode rounds of one block keep their own slot; wider rounds and every prompt dispatch share the wide one" {
    for ([_]u32{ 1, 2, 15, 16 }) |rows| try std.testing.expect(!wideSlot(false, rows) and wideSlot(true, rows));
    for ([_]u32{ 17, 32, 64, 128, 2048 }) |rows| try std.testing.expect(wideSlot(false, rows) and wideSlot(true, rows));
}

test "a dispatch past a variant's checked rows runs main's kernel, unless main's key holds no more" {
    try std.testing.expect(serves(1, 16, 128) and serves(16, 16, 128));
    try std.testing.expect(!serves(17, 16, 128) and !serves(128, 64, 128));
    try std.testing.expect(serves(128, 128, 128) and serves(256, 128, 128)); // 128-row steps, each a checked count
    try std.testing.expect(!serves(2, 1, 128) and serves(1, 1, 128)); // compact_m1
    try std.testing.expect(!serves(129, 128, 2048) and serves(128, 128, 2048)); // an Ultra's long prompt key
    try std.testing.expect(serves(40, 16, 16)); // main's key holds 16 rows too: 16-row steps
}

test "a failed check is retried, and only the last allowed failure settles that block count and those above it" {
    try std.testing.expectEqual(@as(u8, 0x03), afterError(0x03, 0x04, 1));
    try std.testing.expectEqual(@as(u8, 0x03), afterError(0x03, 0x04, max_check_errors - 1));
    try std.testing.expectEqual(@as(u8, 0xff), afterError(0x03, 0x04, max_check_errors));
    try std.testing.expectEqual(@as(u8, 0x80), afterError(0x00, 0x80, max_check_errors)); // only the top count
    try std.testing.expectEqual(@as(?u32, 48), nextBlock(afterError(0x03, 0x04, 1), 128, 128)); // retried next step
}

test "a variant is timed a block count at a time, lowest first, up to its slot's widest dispatch and 128 rows" {
    try std.testing.expectEqual(@as(u8, 1), blockBit(1));
    try std.testing.expectEqual(@as(u8, 1), blockBit(16));
    try std.testing.expectEqual(@as(u8, 2), blockBit(17));
    try std.testing.expectEqual(@as(u8, 8), blockBit(64));
    try std.testing.expectEqual(@as(u8, 0x80), blockBit(128));
    try std.testing.expectEqual(@as(u8, 0x80), blockBit(2048)); // 128-row steps of a longer dispatch
    try std.testing.expectEqual(@as(u8, 1), blockBit(0));
    try std.testing.expectEqual(@as(?u32, 16), nextBlock(0, 256, 128));
    try std.testing.expectEqual(@as(?u32, 16), nextBlock(blockBit(64), 256, 128)); // promoted at 64 rows: 16 next
    try std.testing.expectEqual(@as(?u32, 80), nextBlock(0x0f, 256, 128)); // then on past its checked rows
    try std.testing.expectEqual(@as(?u32, 128), nextBlock(0x7f, 256, 128));
    try std.testing.expectEqual(@as(?u32, null), nextBlock(0xff, 2048, 2048)); // past one short key: main's kernel
    try std.testing.expectEqual(@as(?u32, null), nextBlock(1, 16, 128)); // a decode slot never leaves one block
    try std.testing.expectEqual(@as(?u32, null), nextBlock(1, 64, 1)); // compact_m1 holds one row
    try std.testing.expectEqual(@as(?u32, 1), nextBlock(0, 64, 1));
    try std.testing.expectEqual(@as(?u32, 96), nextBlock(0x1f, 89, 128)); // a prompt of 89 rows: its whole sixth block
    try std.testing.expectEqual(@as(?u32, null), nextBlock(0x3f, 89, 128));
    var timed: u8 = blockBit(30);
    var steps: u32 = 0;
    while (nextBlock(timed, 2048, 128)) |top| : (steps += 1) {
        try std.testing.expect(top % block_rows == 0 and top <= wide_rows and timed & blockBit(top) == 0);
        timed |= blockBit(top);
    }
    try std.testing.expectEqual(@as(u8, 0xff), timed);
    try std.testing.expectEqual(@as(u32, 7), steps);
}

/// The gate's former activations: int8 / 256, whose 64-value sums are exact in f32 in any order.
fn int8Bf16(seed: *u64) u16 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    const unit: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((seed.* >> 40) & 0xff)) - 128)) * (1.0 / 256.0);
    return @truncate(@as(u32, @bitCast(unit)) >> 16);
}

/// Of `groups` 64-value groups from `gen`, how many sum differently in f32 forward, backward and pairwise.
fn orderSensitive(gen: *const fn (*u64) u16, groups: usize) usize {
    var seed: u64 = 0x9e3779b97f4a7c15;
    var differ: usize = 0;
    for (0..groups) |_| {
        var v: [64]f32 = undefined;
        for (&v) |*x| x.* = bf16(gen(&seed));
        var fwd: f32 = 0;
        for (v) |x| fwd += x;
        var back: f32 = 0;
        var i: usize = 64;
        while (i > 0) : (i -= 1) back += v[i - 1];
        var width: usize = 64;
        while (width > 1) : (width /= 2) for (0..width / 2) |j| {
            v[j] = v[2 * j] + v[2 * j + 1];
        };
        if (fwd != back or fwd != v[0]) differ += 1;
    }
    return differ;
}

test "the gate's activations make a change of summation order visible; int8 / 256 hid it" {
    try std.testing.expectEqual(@as(usize, 0), orderSensitive(int8Bf16, 4096));
    try std.testing.expect(orderSensitive(wideBf16, 4096) > 4096 * 9 / 10);
    var seed: u64 = 1;
    for (0..4096) |_| {
        const x = bf16(wideBf16(&seed));
        try std.testing.expect(std.math.isFinite(x) and @abs(x) >= 0x1p-12 and @abs(x) < 0x1p13);
    }
}
