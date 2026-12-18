//! Finite BF16 error gates shared by positive and planted Qwen4 MTP checks.
const std = @import("std");

pub const Stats = struct {
    rel: f64,
    worst: f64,
    peak: f64,
    index: usize,
    different_words: usize,

    pub fn accepted(s: Stats) bool {
        return s.rel <= 0.01 and s.worst <= 0.02 * s.peak;
    }
};

fn value(bits: u16) f64 {
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

pub fn measure(got: []const u16, want: []const u16) !Stats {
    if (got.len != want.len) return error.Qwen4MtpCheckShape;
    var energy: f64 = 0;
    var diff: f64 = 0;
    var peak: f64 = 0;
    var worst: f64 = 0;
    var index: usize = 0;
    var changed: usize = 0;
    for (got, want, 0..) |g, w, i| {
        const ref = value(w);
        const delta = @abs(value(g) - ref);
        // Bad data must never count as a successful negative control.
        if (!std.math.isFinite(delta)) return error.Qwen4MtpNonfinite;
        if (g != w) changed += 1;
        energy += ref * ref;
        diff += delta * delta;
        peak = @max(peak, @abs(ref));
        if (delta > worst) {
            worst = delta;
            index = i;
        }
    }
    if (energy == 0) return error.Qwen4MtpEmptyReference;
    return .{ .rel = @sqrt(diff / energy), .worst = worst, .peak = peak, .index = index, .different_words = changed };
}

/// Redirect only the borrowed view for this call. The layer retains its original allocations.
pub fn replay(view: anytype, replacement: u64, drafter: anytype, input: []const u16, token: u32, out: []u16) !void {
    const saved = view.down_scale;
    view.down_scale = replacement;
    defer view.down_scale = saved;
    try drafter.checkRow(input, token, out);
}

test "Qwen4 MTP negative control rejects finite errors and counts BF16 bits separately" {
    const t = std.testing;
    const clean = [_]u16{ 0x3f80, 0x4000, 0 };
    const identical = try measure(&clean, &clean);
    try t.expect(identical.accepted() and identical.different_words == 0);
    const small = try measure(&.{ 0x3f81, 0x4000, 0x8000 }, &clean);
    try t.expect(small.accepted() and small.different_words == 2);
    const bad = try measure(&.{ 0x3f80, 0x4100, 0 }, &clean);
    try t.expect(!bad.accepted() and bad.different_words == 1 and bad.index == 1);
    try t.expectError(error.Qwen4MtpNonfinite, measure(&.{ 0x7f80, 0, 0 }, &clean));
    try t.expectError(error.Qwen4MtpNonfinite, measure(&clean, &.{ 0, 0x7fc0, 0 }));
    try t.expectError(error.Qwen4MtpEmptyReference, measure(&clean, &.{ 0, 0, 0 }));
    try t.expectError(error.Qwen4MtpCheckShape, measure(&clean, &.{0}));
}

test "Qwen4 MTP planted scale view is restored even on a failed replay" {
    const Fake = struct {
        down_scale: u64 = 11,
        pub fn checkRow(self: *@This(), _: []const u16, token: u32, _: []u16) !void {
            try std.testing.expectEqual(22, self.down_scale);
            if (token == 0) return error.PlantedFailure;
        }
    };
    var fake: Fake = .{};
    try replay(&fake, 22, &fake, &.{}, 1, &.{});
    try std.testing.expectEqual(11, fake.down_scale);
    try std.testing.expectError(error.PlantedFailure, replay(&fake, 22, &fake, &.{}, 0, &.{}));
    try std.testing.expectEqual(11, fake.down_scale);
}
