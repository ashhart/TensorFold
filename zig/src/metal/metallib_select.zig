//! Runtime selection between baseline and Metal 4.0 embedded metallib archives.
const std = @import("std");

pub fn select(comptime mod: type, os_major: isize, os_minor: isize, has_tensor_units: bool) []const u8 {
    const supports_m4 = os_major > 26 or (os_major == 26 and os_minor >= 2);
    if (@hasDecl(mod, "metal4_bytes") and supports_m4 and has_tensor_units and mod.metal4_bytes.len > 0) {
        return mod.metal4_bytes;
    }
    return mod.bytes;
}

test "select picks baseline on pre-26.2 or non-tensor devices and metal4 on macOS 26.2+ with tensor units" {
    const Dual = struct {
        pub const bytes = "base";
        pub const metal4_bytes = "m4";
    };
    const DualEmpty = struct {
        pub const bytes: []const u8 = "base";
        pub const metal4_bytes: []const u8 = "";
    };
    const Single = struct {
        pub const bytes = "only";
    };

    try std.testing.expectEqualStrings("base", select(Dual, 14, 0, false));
    try std.testing.expectEqualStrings("base", select(Dual, 15, 0, false));
    try std.testing.expectEqualStrings("base", select(Dual, 15, 0, true));
    try std.testing.expectEqualStrings("base", select(Dual, 26, 2, false));
    try std.testing.expectEqualStrings("base", select(Dual, 27, 0, false));
    try std.testing.expectEqualStrings("base", select(DualEmpty, 26, 2, true));
    try std.testing.expectEqualStrings("only", select(Single, 26, 2, true));
    try std.testing.expectEqualStrings("only", select(Single, 15, 0, false));
}

test "NemoChonk Metal 4 GDP archive requires macOS 26.2 or newer" {
    const Dual = struct {
        pub const bytes = "baseline";
        pub const metal4_bytes = "GDP chunking";
    };
    try std.testing.expectEqualStrings(Dual.bytes, select(Dual, 26, 0, true));
    try std.testing.expectEqualStrings(Dual.bytes, select(Dual, 26, 1, true));
    try std.testing.expectEqualStrings(Dual.metal4_bytes, select(Dual, 26, 2, true));
    try std.testing.expectEqualStrings(Dual.metal4_bytes, select(Dual, 26, 7, true));
    try std.testing.expectEqualStrings(Dual.metal4_bytes, select(Dual, 27, 0, true));
}
