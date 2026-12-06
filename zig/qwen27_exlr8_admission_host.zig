//! The real release's CPU admission must choose the manifest path before the affine parser or a device exists.
const std = @import("std");
const q = @import("core").qwen27;
const inputs = @import("qwen27_exlr8_inputs");
test "qwen27 EXLR8 admission: supplied raw release passes the served CPU geometry and width selection" {
    if (inputs.config.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.config, a, .limited(1 << 20));
    defer a.free(text);
    const c = try q.config.parse(a, text, null);
    var widths = if (comptime @hasDecl(q, "exlr8_weights")) blk: {
        try q.exlr8_weights.admit(c, 1);
        break :blk try q.exlr8_weights.scaffold(a, c);
    } else try q.widths.Widths.resolveModel(a, text, c);
    defer widths.deinit();
    try std.testing.expectEqual(@as(usize, 64), widths.layers.len);
}
