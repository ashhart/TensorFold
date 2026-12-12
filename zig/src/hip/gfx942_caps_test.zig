const std = @import("std");
const Caps = @import("caps.zig").Caps;

test "gfx942 foundation: conservative native64 FP16 capability" {
    const c = Caps.of("gfx942:sramecc+:xnack-") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("cdna3", @tagName(c.generation));
    try std.testing.expectEqual(@as(u8, 64), c.wave);
    try std.testing.expect(c.dot2_f16 and c.sdot4 and c.sdot8);
    try std.testing.expect(!c.dot2_bf16 and !c.dot2_signed_zero);
    try std.testing.expectEqualStrings("none", @tagName(c.matrix));
    try std.testing.expectEqualStrings("f16", @tagName(c.act));
}

test "gfx942 foundation: malformed feature identities never admit a known base" {
    for ([_][]const u8{ "gfx1151:", "gfx1151:xnack", "gfx1151:xnack-:xnack+", "gfx1151:other+", "gfx942:sramecc+:sramecc-", "gfx941", "gfx943", "gfx9420" }) |name|
        try std.testing.expect(Caps.of(name) == null);
}
