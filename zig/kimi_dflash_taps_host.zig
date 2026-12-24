//! Kimi K3.1 DFlash2 taps on the host: the family's tap planes and limits, and the shared registry row agreeing.
const std = @import("std");
const taps = @import("src/families/kimi_k3/taps.zig");
const kimi_config = @import("src/families/kimi_k3/config.zig");
const known = @import("src/families/dflash/known.zig");
const dflash_config = @import("src/families/dflash/config.zig");

test "Kimi K3.1 DFlash2 registry: the shared row's taps and bound are the family's, and fit the release graph" {
    const row = known.forFamily("kimi_k31").?;
    try std.testing.expectEqualSlices(u32, &taps.dflash2, row.taps);
    try std.testing.expectEqualSlices(u32, &taps.dflash2, dflash_config.kimi_k31_tap_ids[0..taps.dflash2.len]);
    try std.testing.expectEqual(dflash_config.max_taps, taps.max_taps);
    const c = try kimi_config.parse(std.testing.allocator, @embedFile("src/families/kimi_k3/fixtures/k31-config.json"));
    const l = try taps.Layout.init(&c, row.taps, 256);
    try std.testing.expectEqual(row.taps.len, l.layers().len);
}

test {
    _ = taps;
    _ = known;
}
