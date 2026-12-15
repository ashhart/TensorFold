//! The exact rotary table's startup bytes, priced once for the load plan, the SSD pool fitter and the refitted plan.
const std = @import("std");
const rotary = @import("rotary_config.zig");

/// Draft positions the exact table covers past the window's capacity.
pub const margin = 512;

pub fn positions(capacity: usize) !usize {
    return std.math.add(usize, capacity, margin);
}

/// Bytes of the buffer the exact rotary table fills (its header, then 64 words a position); 0 when the mode is off.
pub fn bytes(exact: bool, capacity: usize) !u64 {
    if (!exact) return 0;
    const words = try std.math.add(u64, rotary.words, try std.math.mul(u64, try positions(capacity), 64));
    return std.math.mul(u64, words, 4);
}

/// `extra`: every startup charge beside the FSR placement. `rotary_growth`: the optional cache, never built when exact.
pub const Startup = struct { extra: u64, rotary_growth: u64 };

pub fn startup(startup_extra: u64, paired_bytes: u64, exact: bool, capacity: usize, cache_growth: u64) !Startup {
    const table = try bytes(exact, capacity);
    return .{
        .extra = try std.math.add(u64, try std.math.add(u64, startup_extra, paired_bytes), table),
        .rotary_growth = if (exact) 0 else cache_growth,
    };
}

test "phase budget: off charges nothing and keeps the cache; on charges the whole table and drops the cache" {
    const off = try startup(7, 3, false, 65568, 33028);
    try std.testing.expectEqual(Startup{ .extra = 10, .rotary_growth = 33028 }, off);
    const on = try startup(7, 3, true, 65568, 33028);
    try std.testing.expectEqual(Startup{ .extra = 10 + (35 + (65568 + 512) * 64) * 4, .rotary_growth = 0 }, on);
    try std.testing.expectError(error.Overflow, bytes(true, std.math.maxInt(usize) - 511));
    try std.testing.expectError(error.Overflow, startup(std.math.maxInt(u64), 0, true, 1, 0));
    try std.testing.expectEqual(@as(u64, 0), try bytes(false, std.math.maxInt(usize)));
}
