//! Runtime selection between baseline and Metal 4.0 embedded metallib archives.
const std = @import("std");

pub fn select(comptime mod: type, os_major: isize, has_tensor_units: bool) []const u8 {
    if (@hasDecl(mod, "metal4_bytes") and os_major >= 26 and has_tensor_units and mod.metal4_bytes.len > 0) {
        return mod.metal4_bytes;
    }
    return mod.bytes;
}

test "select picks baseline on pre-26 or non-tensor devices and metal4 on macOS 26+ with tensor units" {
    const Dual = struct {
        pub const bytes = "base";
        pub const metal4_bytes = "m4";
    };
    const DualEmpty = struct {
        pub const bytes: []const u8 = "base";
        pub const metal4_bytes: []const u8 = "";
    };
    const Single = struct {
        pub const bytes: []const u8 = "only";
    };

    try std.testing.expectEqualStrings("base", select(Dual, 14, false));
    try std.testing.expectEqualStrings("base", select(Dual, 15, false));
    try std.testing.expectEqualStrings("base", select(Dual, 15, true));
    try std.testing.expectEqualStrings("base", select(Dual, 26, false));
    try std.testing.expectEqualStrings("base", select(Dual, 27, false));
    try std.testing.expectEqualStrings("m4", select(Dual, 26, true));
    try std.testing.expectEqualStrings("m4", select(Dual, 27, true));
    try std.testing.expectEqualStrings("base", select(DualEmpty, 26, true));
    try std.testing.expectEqualStrings("only", select(Single, 26, true));
    try std.testing.expectEqualStrings("only", select(Single, 15, false));
}
