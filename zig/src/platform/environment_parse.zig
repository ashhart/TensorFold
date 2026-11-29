//! Pure field parsers for environment.zig: list counts, switches and finite reals without environment lookups.
const std = @import("std");
const env = @import("environment.zig");
const Rule = env.Rule;
const Error = env.Error;

/// A comma-separated list's nonblank entries, from one to the row's `max`, without control characters: their count.
pub fn nameCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w| n += @intFromBool(std.mem.trim(u8, w, " ").len != 0);
    return if (n == 0 or n > r.max) error.InvalidEnvironment else n;
}

/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is off.
pub fn toggle(r: Rule, text: []const u8) ?u64 {
    if (!r.no_word and std.ascii.eqlIgnoreCase(text, "no")) return null;
    for ([_][]const u8{ "0", "false", "off", "no", "1", "true", "on", "yes" }, 0..) |v, i|
        if (std.ascii.eqlIgnoreCase(text, v)) return i / 4;
    return null;
}

/// Finite only; `.real` is at least 0, `.positive_real` above 0, and a set `max` caps either.
pub fn real(r: Rule, text: []const u8) Error!f64 {
    const x = std.fmt.parseFloat(f64, text) catch return error.InvalidEnvironment;
    const low = switch (r.kind) {
        .real => x >= 0,
        .positive_real => x > 0,
        else => true,
    };
    if (!std.math.isFinite(x) or !low) return error.InvalidEnvironment;
    if (r.max != std.math.maxInt(u64) and x > @as(f64, @floatFromInt(r.max))) return error.InvalidEnvironment;
    return x;
}
