const std = @import("std");

pub const Predictor = struct {
    slow: f64,
    fast: f64,
    advantage: f64 = 0,

    pub fn init(prior: f64) Predictor {
        return .{ .slow = prior, .fast = prior };
    }

    pub fn observe(self: *Predictor, hit: f64, rate: f64) f64 {
        const a = hit - self.slow;
        const b = hit - self.fast;
        // Score forecasts before updating them. A single surprise cannot favor two identical estimates.
        self.advantage = 0.875 * self.advantage + a * a - b * b;
        self.slow += rate * a;
        self.fast += @max(rate, 0.55) * b;
        const weight = std.math.clamp(2 * (self.advantage - 0.125), 0.0, 0.875);
        return self.slow + weight * (self.fast - self.slow);
    }
};

test "depth forecast follows a shift but backs off on alternating outcomes" {
    var p = Predictor.init(0.9);
    const first = p.observe(0, 0.15);
    try std.testing.expectEqual(p.slow, first);
    const changed = p.observe(0, 0.15);
    try std.testing.expect(changed < p.slow - 0.2);
    for (0..32) |i| {
        const forecast = p.observe(@floatFromInt(i % 2), 0.15);
        try std.testing.expect(forecast >= 0 and forecast <= 1);
    }
    try std.testing.expect(p.advantage < 0);
}

test "depth forecast preserves a perfectly predicted prior" {
    for ([_]f64{ 0, 1 }) |hit| {
        var p = Predictor.init(hit);
        for (0..32) |_| try std.testing.expectEqual(hit, p.observe(hit, 0.15));
    }
}
