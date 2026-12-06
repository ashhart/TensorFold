//! GLM DSA load limits in GiB (GLM_LOAD_LIMIT_GB and the settings' load_limit_gb): finite, above 0 and representable.
const std = @import("std");

pub const Error = error{BadLoadLimit};

/// The first GiB count past every u64 byte count: 2^34 GiB is 2^64 bytes.
pub const past_gib: f64 = 0x1p34;

/// The bytes `gib` names, refused unless finite, above zero, at least one byte and below `past_gib`.
pub fn bytes(gib: f64) Error!u64 {
    if (!std.math.isFinite(gib) or !(gib > 0) or gib >= past_gib) return error.BadLoadLimit;
    const b = gib * 0x1p30;
    if (b < 1) return error.BadLoadLimit;
    return @intFromFloat(b);
}

/// GLM_LOAD_LIMIT_GB's text: blank or unset keeps `default`; anything else must name a limit `bytes` takes.
pub fn fromText(text: ?[]const u8, default: u64) Error!u64 {
    const t = std.mem.trim(u8, text orelse "", " \t");
    if (t.len == 0) return default;
    const gib = std.fmt.parseFloat(f64, t) catch return error.BadLoadLimit;
    return bytes(gib);
}

test "GLM DSA load limit: malformed, nonpositive, nonfinite and unrepresentable limits are refused" {
    const texts = [_][]const u8{ "abc", "1e", "0x", "0", "-1", "-0", "nan", "inf", "-inf", "1e100", "17179869184" };
    try std.testing.expectError(error.BadLoadLimit, fromText("1e-300", 7));
    for (texts) |bad|
        try std.testing.expectError(error.BadLoadLimit, fromText(bad, 7));
    const inf = std.math.inf(f64);
    for ([_]f64{ 0, -0.0, -1, std.math.nan(f64), inf, -inf, 1e100, past_gib, 0x1p-31 }) |bad|
        try std.testing.expectError(error.BadLoadLimit, bytes(bad));
}

test "GLM DSA load limit: GiB units, the default when unset or blank, and the largest representable limit" {
    try std.testing.expectEqual(@as(u64, 7), try fromText(null, 7));
    try std.testing.expectEqual(@as(u64, 7), try fromText(" ", 7));
    try std.testing.expectEqual(@as(u64, 1) << 30, try fromText("1", 7));
    try std.testing.expectEqual(@as(u64, 3) << 29, try fromText(" 1.5 ", 7));
    try std.testing.expectEqual(@as(u64, 190) << 30, try bytes(190));
    try std.testing.expectEqual(@as(u64, 1), try bytes(0x1p-30));
    const top = std.math.nextAfter(f64, past_gib, 0);
    try std.testing.expect(try bytes(top) > std.math.maxInt(u64) - (1 << 12));
}
