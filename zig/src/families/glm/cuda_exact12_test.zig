//! Explicit exact-width settings retain BF16 defaults and rank value agreement.
const std = @import("std");
const ranks = @import("cuda_ranks.zig");
const Settings = ranks.Settings;
const Fingerprint = ranks.Fingerprint;
const hashBytes = ranks.hashBytes;

fn fake(name: [:0]const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "TF_GLM_DENSE_BITS")) return "4";
    if (std.mem.eql(u8, name, "TF_GLM_HEAD_BITS")) return "8";
    return null;
}

fn exact(name: [:0]const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "TF_GLM_DENSE_BITS")) return "12";
    return null;
}

fn unset(_: [:0]const u8) ?[]const u8 {
    return null;
}

test "width 12: explicit selection preserves default BF16 settings and rank values" {
    var problem: []const u8 = "";
    const defaults = try Settings.read(&unset, &problem);
    try std.testing.expectEqual(@as(u8, 16), defaults.dense_bits);
    try std.testing.expectEqual(@as(u8, 16), defaults.head_bits);
    const named = try Settings.read(&exact, &problem);
    try std.testing.expect(named.dense_bits == 12 and named.head_bits == 16);
    const lossy = try Settings.read(&fake, &problem);
    try std.testing.expect(lossy.dense_bits == 4 and lossy.head_bits == 8);
    const h: [32]u8 = @splat(1);
    const a = Fingerprint.of(2, 0, named, 8192, true, h, h, hashBytes("/c"));
    const b = Fingerprint.of(2, 1, defaults, 8192, true, h, h, hashBytes("/c"));
    try std.testing.expectEqual(a.bits, b.bits);
    try std.testing.expectEqual(@as(u8, 4), ranks.sameValues(4));
}
