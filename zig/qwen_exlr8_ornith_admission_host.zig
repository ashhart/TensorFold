//! The Ornith-1.5-9B config passes its own EXLR8 geometry gate and fails Qwen3.8-27B's, before any device exists.
const std = @import("std");
const q = @import("core").qwen27;
const inputs = @import("qwen_exlr8_ornith_inputs");
test "Ornith EXLR8 admission: the release config passes the 9B geometry and layer pattern only" {
    if (inputs.config.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.config, a, .limited(1 << 20));
    defer a.free(text);
    const c = try q.config.parse(a, text, null);
    const shapes = q.exlr8_weights.releases;
    try q.exlr8_weights.admitRelease(c, 1, shapes.ornith9b);
    try std.testing.expectError(error.QwenExlr8Geometry, q.exlr8_weights.admit(c, 1));
    try std.testing.expectError(error.QwenExlr8TensorParallel, q.exlr8_weights.admitRelease(c, 2, shapes.ornith9b));
    var widths = try q.exlr8_weights.scaffold(a, c);
    defer widths.deinit();
    try std.testing.expectEqual(@as(usize, 32), widths.layers.len);
}
