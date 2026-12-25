//! What a stack's state allows: attention rows can be cut off, a recurrence only goes back to a saved copy.
const std = @import("std");
const mixers = @import("../fluid/token_mixers.zig");

/// Whether any layer keeps state that cannot drop a row: Gated DeltaNet, an SSM or Mamba, or a convolution's tail.
pub fn carries(stack: []const mixers.Group) mixers.Refusal!bool {
    for (stack) |g| {
        const layer = try g.spec.planes();
        if (g.layers == 0) continue;
        for (layer.slice()) |p| if (p.growth != .append) return true;
    }
    return false;
}

test "one recurrent layer makes a stack carry state; attention alone never does" {
    const t = std.testing;
    const gqa: mixers.Group = .{ .spec = .{ .gqa = .{ .kv_heads = 2, .head_dim = 8 } }, .layers = 16 };
    const mla: mixers.Group = .{ .spec = .{ .mla = .{ .latent = 16, .rope = 8 } }, .layers = 4 };
    const delta: mixers.Gdn = .{ .key_heads = 1, .value_heads = 2, .key_dim = 4, .value_dim = 4, .taps = 4 };
    const gdn: mixers.Group = .{ .spec = .{ .gdn = delta }, .layers = 1 };
    const mamba: mixers.Mamba = .{ .heads = 2, .head_dim = 4, .state_dim = 4, .groups = 1, .taps = 4 };
    const none: mixers.Group = .{ .spec = .{ .gqa = .{ .kv_heads = 0, .head_dim = 8 } }, .layers = 1 };
    try t.expect(!try carries(&.{ gqa, mla }));
    try t.expect(try carries(&.{ gqa, gdn }));
    try t.expect(try carries(&.{ gqa, .{ .spec = .{ .mamba = mamba }, .layers = 1 } }));
    try t.expect(!try carries(&.{ gqa, .{ .spec = gdn.spec, .layers = 0 } }));
    try t.expect(!try carries(&.{}));
    try t.expectError(error.BadMixer, carries(&.{none}));
}
