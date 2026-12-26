//! NAX EXL3 launch rows of one Muse Glimmer pass: a verify pass keeps every row's solo K order (#12100).
const std = @import("std");

/// The widest launch of the SK=8 kernels (core `exl3_nax_launch.sk8_rows`); a 65-row launch sums K another way.
pub const piece_rows: u32 = 64;

/// Rows whose bits must not depend on the batch: several slots share the pass, or it reads several logits rows.
pub fn exact(single_slot: bool, logits_rows: u32) bool {
    return !single_slot or logits_rows > 1;
}

/// Rows of each NAX launch: at most `piece_rows` in an exact pass; a single-slot prefill keeps one launch.
pub fn piece(rows: u32, exact_pass: bool) u32 {
    return if (exact_pass) @min(rows, piece_rows) else rows;
}

/// Next launch of a pass after `done` rows: `piece` rows or the rest.
pub fn take(rows: u32, done: u32, cap: u32) u32 {
    std.debug.assert(cap > 0 and done < rows);
    return @min(rows - done, cap);
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// LM-head scratch: every row's rotated input, one launch's FP32 sums, and every row's rstd.
pub fn lmhBytes(hidden: u32, stride: u32, lrows: u32, cap: u32) usize {
    return align256(@as(usize, lrows) * hidden * 2) + align256(@as(usize, cap) * stride * 4) + align256(@as(usize, lrows) * 4);
}

/// Base chunk rows for `per_row` scratch bytes: 128-row aligned once at least 128 fit (exl3_prefill_fuse's rule).
pub fn baseChunkRows(scratch_len: usize, per_row: usize) u32 {
    const raw: u32 = @intCast(@max(@as(usize, 1), scratch_len / per_row));
    return if (raw >= 128) (raw & ~@as(u32, 127)) else raw;
}

/// Rows of each fused LM-head launch, or null when the head runs unfused (a prefill too wide for the scratch).
pub fn lmhPiece(hidden: u32, stride: u32, scratch_len: usize, lrows: u32, exact_pass: bool) ?u32 {
    if (lrows == 0) return null;
    const cap = piece(lrows, exact_pass);
    const max_r = baseChunkRows(scratch_len, @as(usize, hidden) * 2 + @as(usize, stride) * 4 + 32);
    if (cap > max_r or lmhBytes(hidden, stride, lrows, cap) > scratch_len) return null;
    return cap;
}
