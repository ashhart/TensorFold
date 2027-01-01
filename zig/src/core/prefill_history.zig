//! Per-engine completed prompt work. No request text, identifiers or wall-clock data.
const std = @import("std");
const capacity = 16;
const Sample = struct {
    tokens: u64 = 0,
    ns: u64 = 0,
    pub fn seconds(s: Sample) f64 {
        return @as(f64, @floatFromInt(s.ns)) / 1e9;
    }
    pub fn rate(s: Sample) f64 {
        return if (s.ns == 0) 0 else @as(f64, @floatFromInt(s.tokens)) / s.seconds();
    }
};
pub const History = struct {
    samples: [capacity]Sample = @splat(.{}),
    count: u64 = 0,
    total: Sample = .{},
    pub fn record(h: *History, tokens: usize, ns: i96) void {
        if (tokens == 0 or ns <= 0) return;
        const sample: Sample = .{ .tokens = tokens, .ns = std.math.cast(u64, ns) orelse return };
        h.samples[h.count % capacity] = sample;
        h.count +|= 1;
        h.total.tokens +|= sample.tokens;
        h.total.ns +|= sample.ns;
    }
    pub fn len(h: *const History) usize {
        return @intCast(@min(h.count, capacity));
    }
    pub fn get(h: *const History, i: usize) Sample {
        return h.samples[(h.count - h.len() + i) % capacity];
    }
    pub fn average(h: *const History) f64 {
        return h.total.rate();
    }
};
test "prefill rates exclude reused work, survive identical rates and wrap in order" {
    var h: History = .{};
    h.record(0, 100);
    h.record(5, 0);
    h.record(5, -1);
    try std.testing.expectEqual(0, h.count);
    h.record(100, 1_000_000_000);
    h.record(600, 3_000_000_000);
    try std.testing.expectEqual(175.0, h.average());
    for (0..17) |i| h.record(i + 1, @intCast((i + 1) * 10_000_000));
    try std.testing.expectEqual(19, h.count);
    try std.testing.expectEqual(16, h.len());
    try std.testing.expectEqual(2, h.get(0).tokens);
    try std.testing.expectEqual(17, h.get(15).tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), h.get(15).rate(), 1e-10);
}
