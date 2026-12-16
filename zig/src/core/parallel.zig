//! `--parallel` as a typed request: automatic, where measured memory bounds the streams, or a named count.
const std = @import("std");

/// The count an automatic request hands an engine's open, which sizes its buffers before it measures memory.
pub const presize: u32 = 64;

pub const Parallel = union(enum) {
    /// `auto`, `unlimited` or `0`: the streams the measured memory and each stream's KV budget hold.
    auto,
    /// A whole number from 1: served exactly, or refused by name when memory cannot hold that many.
    fixed: u32,

    pub fn isFixed(p: Parallel) bool {
        return p == .fixed;
    }

    /// The streams an engine's open sizes for: the named count, else `presize` (its admission then fits fewer).
    pub fn lanes(p: Parallel) u32 {
        return switch (p) {
            .auto => presize,
            .fixed => |n| n,
        };
    }
};

/// `auto`, `unlimited` or `0` (any case, spaces trimmed), or decimal digits for 1 to 2^32-1; null for anything else.
pub fn parse(text: []const u8) ?Parallel {
    const t = std.mem.trim(u8, text, " ");
    if (std.ascii.eqlIgnoreCase(t, "auto") or std.ascii.eqlIgnoreCase(t, "unlimited")) return .auto;
    if (t.len == 0) return null;
    for (t) |c| if (!std.ascii.isDigit(c)) return null; // no sign, separator or radix prefix
    const n = std.fmt.parseInt(u32, t, 10) catch return null;
    return if (n == 0) .auto else .{ .fixed = n };
}

test "parallel: auto, unlimited and 0 ask memory admission; a count from 1 is exact; the rest is refused" {
    const t = std.testing;
    for ([_][]const u8{ "auto", "AUTO", " Auto ", "unlimited", "Unlimited", "0", "000" }) |text| try t.expectEqual(Parallel.auto, parse(text).?);
    for ([_]u32{ 1, 16, 32, 64, 65, 128, 4096, 4097, 5000, std.math.maxInt(u32) }) |n| {
        var buf: [16]u8 = undefined;
        const p = parse(try std.fmt.bufPrint(&buf, " {d}", .{n})).?;
        try t.expectEqual(Parallel{ .fixed = n }, p);
        try t.expectEqual(n, p.lanes());
        try t.expect(p.isFixed());
    }
    try t.expectEqual(presize, Parallel.lanes(.auto));
    try t.expect(!Parallel.isFixed(.auto));
    const bad = [_][]const u8{ "", " ", "-1", "-0", "+3", "1_000", "0x10", "2.5", "1e3", "two", "4294967296", "auto8", "\t4" };
    for (bad) |text| try t.expect(parse(text) == null);
}
