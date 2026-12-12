//! Host tests for the flags shared by every HIP compiler entry point.
test {
    _ = @import("build/hip_target.zig");
}

const std = @import("std");
test "native chip labels keep legacy RDNA identities and explicitly advertise CDNA3" {
    const caps = @import("src/hip/caps.zig");
    const label = @import("src/native/hip_chip.zig").name;
    try std.testing.expectEqualStrings("cdna3", label(caps.Caps.of("gfx942").?.generation));
    try std.testing.expectEqualStrings("rdna2", label(caps.Caps.of("gfx1030").?.generation));
    for ([_][]const u8{ "gfx1100", "gfx1151", "gfx1201" }) |arch|
        try std.testing.expectEqualStrings("rdna3", label(caps.Caps.of(arch).?.generation));
}
