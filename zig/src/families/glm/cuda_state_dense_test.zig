//! cuda_state.zig's b16Shapes: a dense layer held bf16 plans its split-K partials in any checkpoint.
const std = @import("std");
const state = @import("cuda_state.zig");
const weights = @import("cuda_weights.zig");
const b16 = @import("cuda_b16.zig");

test "a dense layer held bf16 plans its [gate | up] partials in a checkpoint that is not EXL3" {
    var c = @import("config.zig").Config{};
    c.dense_inter = 3008; // [gate | up] 6016 wide takes four K slices: more partials than any other shape here
    var l: weights.Layer = undefined;
    l.ffn = .{ .dense = undefined };
    l.ffn.dense.w = .{ .bf16 = .{ .gu = 1, .down = 1 } };
    var layers = [_]weights.Layer{l};
    const share = try @import("cuda_shard.zig").Share.of(&c, 0, 1);
    var w: weights.Weights = .{ .gpa = std.testing.allocator, .config = c, .share = share };
    var planned: [2]usize = .{ 4, 4 }; // with no dense layer loaded, then with the bf16 one
    for (&planned, [_][]weights.Layer{ &.{}, &layers }) |*p, held| {
        w.layers = held;
        for (state.b16Shapes(&w)) |shape| p.* = @max(p.*, b16.partBytes(127, shape[0], shape[1]));
    }
    const need = b16.partBytes(127, 2 * c.dense_inter, c.hidden);
    try std.testing.expect(planned[0] < need and need <= planned[1]);
}
