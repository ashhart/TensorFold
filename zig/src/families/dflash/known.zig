//! The published DFlash-family drafters and the target family each one serves.
const std = @import("std");
const config = @import("config.zig");

/// A published drafter checkpoint and the contract its target admits.
pub const Spec = struct {
    /// Hugging Face repository id.
    repository: []const u8,
    /// The engine family that admits this drafter.
    family: []const u8,
    /// Target layer outputs the drafter reads, in checkpoint order.
    taps: []const u32,
};

/// z-lab's drafter for Qwen3.8-27B, the runtime's first target.
pub const qwen27 = Spec{ .repository = config.repository, .family = "qwen27", .taps = config.tap_ids[0..5] };
/// incoai's drafter for Ornith-1.5-122B (the flint target).
pub const flint = Spec{ .repository = "incoai/Ornith-1.5-122B-DFlash2", .family = "flint", .taps = config.flint_tap_ids[0..5] };
/// incoai's drafter for Qwen3.8-Flash-Next; its taps are completed layer outputs averaged over the four hyper-connection streams.
pub const flashnext = Spec{ .repository = "incoai/Qwen3.8-Flash-Next-DFlash2", .family = "flashnext", .taps = config.flashnext_tap_ids[0..5] };

/// Every drafter the runtime knows, one row per target family.
pub const all = [_]Spec{ qwen27, flint, flashnext };

/// The drafter a family admits, or null when the family has none.
pub fn forFamily(family: []const u8) ?Spec {
    for (all) |s| if (std.mem.eql(u8, s.family, family)) return s;
    return null;
}

/// The drafter a repository id names, or null for an unpublished one.
pub fn forRepository(repository: []const u8) ?Spec {
    for (all) |s| if (std.mem.eql(u8, s.repository, repository)) return s;
    return null;
}

test "known drafters resolve by family and repository and carry their taps" {
    const q = forFamily("qwen27").?;
    try std.testing.expectEqualStrings("z-lab/Qwen3.8-27B-DFlash2", q.repository);
    try std.testing.expectEqualSlices(u32, &.{ 5, 19, 33, 47, 61 }, q.taps);
    const f = forRepository("incoai/Qwen3.8-Flash-Next-DFlash2").?;
    try std.testing.expectEqualStrings("flashnext", f.family);
    try std.testing.expectEqualSlices(u32, &.{ 5, 15, 25, 35, 45 }, f.taps);
    try std.testing.expectEqual(@as(?Spec, null), forFamily("lfm2"));
}
