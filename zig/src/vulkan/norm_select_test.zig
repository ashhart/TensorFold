//! TF_VULKAN_NORM_SUBGROUP parse plus image choice at all six norm sites, without Vulkan headers or a driver.
const std = @import("std");
const optin = @import("norm_subgroup_optin.zig");
const select = @import("norm_select.zig");
const testing = std.testing;

const Image = []align(4) const u8;
/// The production field names and types of both Shaders structs, with distinct one-word images.
const Fake = struct {
    norm_bf16: Image,
    norm_f32: Image,
    norm_f32_in: Image,
    norm_bf16_in: Image,
    fast_norm_gated_bf16: Image,
    fast_norm_gated_f32: Image,
    norm_bf16_sg: ?Image = null,
    norm_f32_sg: ?Image = null,
    norm_f32_in_sg: ?Image = null,
    norm_bf16_in_sg: ?Image = null,
    fast_norm_gated_bf16_sg: ?Image = null,
    fast_norm_gated_f32_sg: ?Image = null,
};
const sites = select.ordinary ++ select.gated;
var words: [2 * sites.len]u32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

fn fake(with_fold: bool) Fake {
    var f: Fake = undefined;
    inline for (sites, 0..) |name, i| {
        @field(f, name) = std.mem.sliceAsBytes(words[i .. i + 1]);
        @field(f, name ++ "_sg") = if (with_fold) std.mem.sliceAsBytes(words[sites.len + i .. sites.len + i + 1]) else null;
    }
    return f;
}

/// Every site's choice for this setting and capability, as the production inits combine them.
fn expectAll(f: Fake, raw: ?[]const u8, capable: bool, want_fold: bool) !void {
    const sg = (try optin.enabled(raw)) and capable;
    inline for (sites) |name| {
        const want = if (want_fold) @field(f, name ++ "_sg").? else @field(f, name);
        try testing.expectEqual(want.ptr, select.pick(f, name, sg).ptr);
    }
}

test "norm selection: four ordinary and two gated sites, each with its own tree and fold image" {
    try testing.expectEqual(@as(usize, 4), select.ordinary.len);
    try testing.expectEqual(@as(usize, 2), select.gated.len);
    const f = fake(true);
    inline for (sites, 0..) |name, i| inline for (sites, 0..) |other, j| if (i != j) {
        try testing.expect(@field(f, name).ptr != @field(f, other).ptr);
        try testing.expect(@field(f, name ++ "_sg").?.ptr != @field(f, other ++ "_sg").?.ptr);
    };
}

test "norm selection: absent and 0 keep every tree image on capable and incapable devices" {
    for ([_]?[]const u8{ null, "0" }) |raw| for ([_]bool{ false, true }) |capable| {
        try expectAll(fake(true), raw, capable, false);
        try expectAll(fake(false), raw, capable, false);
    };
}

test "norm selection: 1 takes each fold only on a capable device with the image present" {
    try expectAll(fake(true), "1", true, true);
    // An incapable device keeps every tree image although the fold images exist.
    try expectAll(fake(true), "1", false, false);
    // A missing optional image keeps the tree on a capable device.
    try expectAll(fake(false), "1", true, false);
    // One missing fold changes only its own site.
    var f = fake(true);
    f.norm_f32_in_sg = null;
    inline for (sites) |name| {
        const want = if (comptime std.mem.eql(u8, name, "norm_f32_in")) f.norm_f32_in else @field(f, name ++ "_sg").?;
        try testing.expectEqual(want.ptr, select.pick(f, name, true).ptr);
    }
}

test "norm selection: malformed TF_VULKAN_NORM_SUBGROUP is refused before any image is chosen" {
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1 ", "1\n", "-1", "typo" }) |raw|
        try testing.expectError(error.InvalidEnvironment, expectAll(fake(true), raw, true, false));
}

test {
    _ = optin;
}
