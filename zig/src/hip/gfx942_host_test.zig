//! Foundation admission, target compatibility and native width controls without a device.
const std = @import("std");
const caps = @import("caps.zig");
const objects = @import("code_object.zig");

test {
    _ = @import("gfx942_caps_test.zig");
    _ = @import("kernel_tests/finite.zig");
    _ = @import("tuning/gfx942_coverage.zig");
}

test "gfx942 image features, duplicates and native32 substitutions fail closed" {
    const data align(8) = [_]u8{1};
    const generic = [_]objects.Image{.{ .arch = "gfx942", .bytes = &data }};
    try std.testing.expectEqualSlices(u8, &data, try objects.select(&generic, "gfx942:sramecc+:xnack-"));
    const exact = [_]objects.Image{.{ .arch = "gfx942:xnack-:sramecc+", .bytes = &data }};
    try std.testing.expectEqualSlices(u8, &data, try objects.select(&exact, "gfx942:sramecc+:xnack-"));
    for ([_][]const u8{ "gfx942:xnack+", "gfx942:sramecc-:xnack-", "gfx942", "gfx941", "gfx943", "gfx942:" }) |name|
        try std.testing.expectError(error.UnsupportedArchitecture, objects.select(&exact, name));
    const duplicates = generic ++ exact;
    try std.testing.expectError(error.DuplicateArchitecture, objects.select(&duplicates, "gfx942:sramecc+:xnack-"));
    const native = caps.Caps.of("gfx942").?;
    try std.testing.expect(caps.waveAgrees(native, 64, 64));
    try std.testing.expect(!caps.waveAgrees(native, 32, 64));
    try std.testing.expect(!caps.waveAgrees(native, 64, 32));
    try std.testing.expect(!caps.waveAgrees(native, 32, 32));
    try std.testing.expect(caps.waveAgrees(caps.Caps.of("gfx1151").?, 32, 32));
}

test "gfx942 never enables either WMMA product entry" {
    var fns: @import("launches/tfq6.zig").Fns = undefined;
    fns.configureWmma(caps.Caps.of("gfx942").?, true);
    try std.testing.expect(!fns.has_wmma);
    fns.configureWmma(caps.Caps.of("gfx1151").?, true);
    try std.testing.expect(fns.has_wmma);
    fns.configureWmma(caps.Caps.of("gfx1201").?, true);
    try std.testing.expect(fns.has_wmma);
    fns.configureWmma(caps.Caps.of("gfx1151").?, false);
    try std.testing.expect(!fns.has_wmma);
}

extern fn tf_native32() c_int;
extern fn tf_native64() c_int;

test "production subwave helpers preserve both native widths and catch the legacy ownership and mask faults" {
    try std.testing.expectEqual(@as(c_int, 0), tf_native32());
    try std.testing.expectEqual(@as(c_int, 0), tf_native64());
}

test "active contract targets reject unknown identities and missing measured resource rows" {
    const targets = @import("core").contract.limits.rdna;
    try std.testing.expectError(error.UnqualifiedArchitecture, caps.resourceIndex("gfx942:sramecc+:xnack-", targets));
    try std.testing.expectError(error.UnknownArchitecture, caps.resourceIndex("gfx943", targets));
    try std.testing.expectError(error.UnknownArchitecture, caps.resourceIndex("gfx1151:unknown+", targets));
    try std.testing.expectEqual(@as(usize, 2), try caps.resourceIndex("gfx1151:xnack-", targets));
}
