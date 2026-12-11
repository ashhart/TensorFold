//! Draft KV metadata reads scalar geometry without a device or checkpoint.
const std = @import("std");
const tf = @import("tensorfold");

test "draft sources: Metal Qwen27 drafter KV reports DFlash and DSpine dimensions without buffers" {
    const kv = @import("qwen27_draft.zig").draftKv;
    try std.testing.expect(kv(null, false, 0) == null);
    try std.testing.expectEqual(@as(usize, 1024), kv(null, true, 1024).?.bytes);
    var df: tf.qwen27.dflash.runtime_model.Model = undefined;
    df.graph.config = .{};
    const c = df.graph.config;
    try std.testing.expectEqual(@as(usize, c.layers) * (c.window + 16) * c.kvWidth() * 4, kv(.{ .dflash2 = &df }, false, 0).?.bytes);
    var ds: tf.qwen27.dspine.runtime.Model = undefined;
    ds.graph.shape = std.mem.zeroInit(tf.dspine.Shape, .{ .layers = 5, .kv_heads = 8, .head_dim = 128, .block = 16 });
    ds.rows = 256;
    const actual = kv(.{ .dspine = &ds }, false, 0).?;
    try std.testing.expectEqual(@as(usize, 5 * (256 + 16) * 8 * 128 * 4), actual.bytes);
    try std.testing.expectEqual(@as(@TypeOf(actual.dtype), .bf16), actual.dtype);
}
