//! TF_QWEN4_TFP6_PREFILL_ROWS (opt-in): wider Metal prompt passes for TFP6 experts; unset or 0 keeps 16 rows.
const std = @import("std");

pub const name = "TF_QWEN4_TFP6_PREFILL_ROWS";

/// A TFQ prompt pass's rows: 0 (the 16-row serving window), 32, 64, 128 or 256 (Experts.load's limit).
pub fn setting(raw: ?[]const u8) !usize {
    return @intCast(try @import("sys").environment.value(u32, name, raw, 0));
}

/// Read once when a Metal TFP6 checkpoint opens; malformed text is refused by name.
pub fn read() !usize {
    return @intCast(try @import("sys").environment.read(u32, name, 0));
}

/// The prompt windows an open tries, widest first: EXL3's ladder, else these rows then 0, the 16-row window.
pub fn candidates(wide: ?[]const usize, rows: usize) []const usize {
    if (wide) |ladder| return ladder;
    return switch (rows) {
        32 => &.{ 32, 0 },
        64 => &.{ 64, 0 },
        128 => &.{ 128, 0 },
        256 => &.{ 256, 0 },
        else => &.{0},
    };
}

const t = std.testing;

test "plan: TFQ prefill rows: unset and 0 keep the 16-row window; 32, 64, 128 and 256 are the only other values" {
    try t.expectEqual(@as(usize, 0), try setting(null));
    try t.expectEqual(@as(usize, 0), try setting("0"));
    for ([_]usize{ 32, 64, 128, 256 }) |rows| {
        var buf: [4]u8 = undefined;
        try t.expectEqual(rows, try setting(try std.fmt.bufPrint(&buf, "{d}", .{rows})));
    }
    for ([_][]const u8{ "", " ", "16", "48", "255", "257", "512", "8192", "64 ", "x", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, setting(raw));
}

test "plan: TFP6 prefill rows: an open tries the asked rows then the serving window; unset tries only that window" {
    try t.expectEqualSlices(usize, &.{0}, candidates(null, 0));
    try t.expectEqualSlices(usize, &.{ 32, 0 }, candidates(null, 32));
    try t.expectEqualSlices(usize, &.{ 64, 0 }, candidates(null, 64));
    try t.expectEqualSlices(usize, &.{ 128, 0 }, candidates(null, 128));
    try t.expectEqualSlices(usize, &.{ 256, 0 }, candidates(null, 256));
    try t.expectEqualSlices(usize, &.{0}, candidates(null, 512));
    const ladder = [_]usize{ 8192, 256, 0 };
    try t.expectEqualSlices(usize, &ladder, candidates(&ladder, 64)); // EXL3's ladder never takes the TFP6 rows
}
