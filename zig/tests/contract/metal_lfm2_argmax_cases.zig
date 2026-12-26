//! Shared fixtures and exact integer-ordered reference for LFM2 and LFM3 Metal greedy verify picks.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;

pub const vocab: usize = 128000;

/// True for NaN and +-Inf BF16 bit patterns (exponent all ones).
pub fn isNonfinite(word: u16) bool {
    return (word & 0x7f80) == 0x7f80;
}

/// Numeric order of a finite BF16 word as an unsigned key in [0x0081, 0xff7f]; -0.0 and +0.0 both map to 0x8000.
pub fn orderKey(word: u16) u16 {
    return if (word & 0x8000 != 0) 0 -% word else word ^ 0x8000;
}

/// A bf16 logit for `i` (ties in every row); nonfinite fill plants NaN and +-Inf.
pub fn value(i: usize, seed: u64, fill: g.Fill) u16 {
    const h: u64 = (@as(u64, i) *% 0x9e3779b97f4a7c15 +% seed *% 0xbf58476d1ce4e5b9) >> 40;
    if (fill == .nonfinite and h % 50021 < 3) return ([3]u16{ 0x7fc0, 0x7f80, 0xff80 })[h % 50021];
    const v = @as(f32, @floatFromInt(h % 61)) / 8 - 4; // -4 to 3.5 in eighths, signed zeros among them
    return if (v == 0 and (h >> 20) & 1 == 1) 0x8000 else c.toBf16(v);
}

/// Populate `rows * vocab` BF16 logits with tie, subnormal, signed-zero and minimum-finite fixtures.
pub fn fillRows(x: []u16, rows: usize, seed: u64, fill: g.Fill) void {
    for (x, 0..) |*v, i| v.* = value(i, seed, fill);
    // Row 0's best value sits at two ids: the pick is the lower one.
    x[0 * vocab + 70001] = c.toBf16(5);
    x[0 * vocab + 1234] = c.toBf16(5);
    if (fill == .nonfinite) return;
    if (rows > 1) {
        // Positive subnormal (0x0001) at 100 beats +0.0 at 50; flush-to-zero ties them and picks 50.
        @memset(x[1 * vocab ..][0..vocab], 0xbf80);
        x[1 * vocab + 50] = 0x0000;
        x[1 * vocab + 100] = 0x0001;
    }
    if (rows > 2) {
        // Signed zeros tie at 0x8000 and beat negative subnormal 0x8001; lowest zero id (100) wins.
        @memset(x[2 * vocab ..][0..vocab], 0xbf80);
        x[2 * vocab + 50] = 0x8001;
        x[2 * vocab + 100] = 0x8000;
        x[2 * vocab + 101] = 0x0000;
    }
    if (rows > 3) {
        // Distinct positive subnormals across simdgroups keep exact order (0x007f > 0x0001).
        @memset(x[3 * vocab ..][0..vocab], 0xbf80);
        x[3 * vocab + 50] = 0x0001;
        x[3 * vocab + 70001] = 0x007f;
    }
    if (rows > 4) {
        // Minimum finite BF16 (-max = 0xff7f) beats the zero sentinel and picks id 0.
        @memset(x[4 * vocab ..][0..vocab], 0xff7f);
    }
}

pub const Pick = struct {
    token: u32,
    nonfinite: bool,
};

/// Exact reference greedy pick for one BF16 row: lowest id of the largest finite value, or flagged nonfinite.
pub fn referenceRow(row: []const u16) Pick {
    var best_key: u16 = 0;
    var best_id: u32 = 0xffffffff;
    var bad = false;
    for (row, 0..) |w, id| {
        if (isNonfinite(w)) {
            bad = true;
            continue;
        }
        const k = orderKey(w);
        if (k > best_key) {
            best_key = k;
            best_id = @intCast(id);
        }
    }
    return .{ .token = best_id, .nonfinite = bad };
}

/// Compare packed (token, flag) output bytes against the exact BF16 reference across every row.
pub fn checkRows(x: []const u16, rows: usize, out: []const u8) ?[]const u8 {
    for (0..rows) |r| {
        const token = std.mem.readInt(u32, out[8 * r ..][0..4], .little);
        const flag = std.mem.readInt(u32, out[8 * r + 4 ..][0..4], .little);
        const want = referenceRow(x[r * vocab ..][0..vocab]);
        if (want.nonfinite) {
            if (flag != 1) return "a row with a nonfinite logit is not flagged";
            continue;
        }
        if (flag != 0) return "a finite row is flagged nonfinite";
        if (token != want.token) return "a pick differs from the first id of the row's largest logit";
    }
    return null;
}
