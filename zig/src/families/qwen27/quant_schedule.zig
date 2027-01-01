//! Qwen27 projection scheduling by device and prompt width.
const std = @import("std");
const lane = @import("core").lane_projection;

/// Whether prompt chunks take one dispatch a projection (`Kernels.long_prompt`): Ultras with tensor units only.
pub fn longPrompt(name: []const u8, tensor_units: bool) bool {
    return tensor_units and std.mem.endsWith(u8, name, " Ultra");
}

test "long prompt dispatches only on an Ultra with tensor units" {
    try std.testing.expect(longPrompt("Apple M5 Ultra", true));
    try std.testing.expect(!longPrompt("Apple M5 Max", true));
    try std.testing.expect(!longPrompt("Apple M5 Pro", true));
    try std.testing.expect(!longPrompt("Apple M3 Ultra", false));
}

/// Whether a reg projection's `rows` take its long key: prompt rows past `lane.reg_rows` on a `longPrompt` chip.
pub fn longKey(long_prompt: bool, prompt: bool, rows: u32) bool {
    return long_prompt and prompt and rows > lane.reg_rows;
}

test "only prompt chunks past 128 rows take the long key" {
    try std.testing.expect(longKey(true, true, 129));
    try std.testing.expect(longKey(true, true, 2048));
    try std.testing.expect(!longKey(true, true, 128));
    try std.testing.expect(!longKey(true, false, 2048));
    try std.testing.expect(!longKey(false, true, 2048));
}

/// How a reg threadgroup takes its rows: `n` 16-row blocks, `lone` when a dispatch skips the empty half of a last pair.
pub const Blocks = struct { n: u8 = 1, lone: bool = false };

/// 5-, 6- and 8-bit rows go two blocks a read: on an Ultra past 16 rows, elsewhere a prompt's groups of eight blocks.
pub fn regBlocks(long_prompt: bool, prompt: bool, bits: u8, rows: u32) Blocks {
    const blocks = (rows + 15) / 16;
    if (bits < 5 or blocks < 2) return .{};
    if (long_prompt) return .{ .n = 2, .lone = blocks % 2 == 1 and !longKey(long_prompt, prompt, rows) };
    return if (prompt and blocks % (lane.reg_rows / 16) == 0) .{ .n = 2 } else .{};
}

/// The rows of a prompt call that pair where only groups of eight blocks do, if others follow them; else 0.
pub fn pairedRows(long_prompt: bool, prompt: bool, bits: u8, rows: u32) u32 {
    const whole = rows / lane.reg_rows * lane.reg_rows;
    return if (regBlocks(long_prompt, prompt, bits, whole).n == regBlocks(long_prompt, prompt, bits, rows).n) 0 else whole;
}

test "blocks pair past 16 rows on an Ultra, and elsewhere in a prompt's groups of eight" {
    for ([_]bool{ false, true }) |ultra| for ([_]bool{ false, true }) |prompt| for ([_]u8{ 4, 5, 6, 8 }) |bits| {
        for ([_]u32{ 1, 16, 17, 32, 33, 48, 112, 113, 128, 144, 300, 2048 }) |rows| {
            const whole = rows == 113 or rows == 128 or rows == 2048;
            const two = bits >= 5 and rows > 16 and (ultra or (prompt and whole));
            const odd = rows == 33 or rows == 48 or rows == 112 or (!prompt and (rows == 144 or rows == 300));
            try std.testing.expectEqual(Blocks{ .n = if (two) 2 else 1, .lone = two and odd }, regBlocks(ultra, prompt, bits, rows));
            const split: u32 = if (ultra or !prompt or bits == 4) 0 else if (rows == 144) 128 else if (rows == 300) 256 else 0;
            try std.testing.expectEqual(split, pairedRows(ultra, prompt, bits, rows));
        }
    };
}
