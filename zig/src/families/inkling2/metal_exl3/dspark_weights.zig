//! Validated mtp.safetensors weights and the one-time folded Markov output head.
const std = @import("std");
const ck = @import("../../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const base = @import("../metal/dspark_weights.zig");

pub const hidden = base.hidden;
pub const query = base.query;
pub const kv = base.kv;
pub const intermediate = base.intermediate;
pub const rank = base.rank;
pub const vocabulary = base.vocabulary;
pub const Layer = base.Layer;
pub const Weights = base.Weights;
pub const Loaded = base.Base;

pub fn load(gpa: std.mem.Allocator, target: *const Model, dir: []const u8) !Loaded {
    try base.admit(&target.config);
    if (target.weights.unembed.dtype != .bf16) return error.UnsupportedDSparkUnembed;
    return base.loadValidatedBase(gpa, target.device, target.weights.unembed.host(u16), dir);
}

test "a misshapen DSpark tensor has a named refusal" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var t: ck.Tensor = .{ .buffer = undefined, .offset = 0, .bytes = 8, .dtype = .bf16, .rank = 1 };
    t.shape[0] = 4;
    _ = try base.require(t, &.{4}, "witness");
    try std.testing.expectError(error.DSparkTensorShape, base.require(t, &.{ 2, 2 }, "witness"));
    t.dtype = .f32;
    try std.testing.expectError(error.DSparkTensorShape, base.require(t, &.{4}, "witness"));
}
