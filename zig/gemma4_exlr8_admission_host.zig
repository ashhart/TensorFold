//! Real Gemma release configuration admission through the selected format's production parser.
const std = @import("std");
pub const quant = struct {
    pub const mlx = @import("src/core/quant/mlx.zig");
};
const inputs = @import("gemma4_exlr8_inputs");
test "Gemma EXLR8 admission preserves raw config geometry" {
    if (inputs.dir.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    const path = try std.fs.path.join(a, &.{ inputs.dir, "g4e4b-config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(1 << 20));
    defer a.free(bytes);
    const config = @import("src/families/gemma4/config.zig");
    inline for (.{ config.For(.metal), config.For(.cuda) }) |cfg| {
        const c = if (@hasDecl(cfg, "parseExlr8")) try cfg.parseExlr8(a, bytes) else try cfg.parse(a, bytes);
        try std.testing.expectEqual(@as(usize, 2560), c.geo.hidden);
        try std.testing.expectEqual(@as(usize, 42), c.geo.layers);
        try std.testing.expectEqual(@as(usize, 256), c.geo.layer_input);
        try std.testing.expectEqual(@as(usize, 18), c.geo.shared_layers);
    }
}
