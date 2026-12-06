//! Parakeet's binding to the shared NeMo log-mel frontend: 16 kHz, 128 mels, 512 FFT.
const std = @import("std");
const mel = @import("core").mel;

pub const Params = mel.Params;

pub fn features(gpa: std.mem.Allocator, samples: []const f32) !mel.Features {
    var p: mel.Params = .{};
    p.periodic_window = false;
    return mel.features(gpa, samples, p);
}

pub fn frames(samples: usize) usize {
    return samples / 160;
}

test "frontend: 16 kHz PCM becomes 128-mel rows" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 16000);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @floatCast(0.2 * @sin(2.0 * std.math.pi * 220.0 * @as(f64, @floatFromInt(i)) / 16000.0));
    var f = try features(a, x);
    defer f.deinit(a);
    try std.testing.expectEqual(@as(usize, 100), f.frames);
    try std.testing.expectEqual(@as(usize, 128), f.mels);
}
