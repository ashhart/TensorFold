const std = @import("std");
const builtin = @import("builtin");
const fixtures = @import("hip_fixtures");
const Runtime = @import("runtime.zig").Runtime;
const absent = fixtures.corrupt ++ ".missing";

fn expectCount(expected: c_int, opened: @import("runtime.zig").Error!Runtime) !void {
    var runtime = try opened;
    defer runtime.close();
    try std.testing.expectEqual(expected, try runtime.deviceCount());
}

test "HIP runtime tries usable candidates in order" {
    try expectCount(7, Runtime.openWithCandidates(null, &.{ fixtures.v7, fixtures.v6 }));
    try expectCount(6, Runtime.openWithCandidates(null, &.{ absent, fixtures.v6 }));
}

test "HIP runtime skips corrupt libraries and incomplete symbol tables" {
    try expectCount(7, Runtime.openWithCandidates(null, &.{ fixtures.corrupt, fixtures.v7 }));
    try expectCount(6, Runtime.openWithCandidates(null, &.{ fixtures.incomplete, fixtures.v6 }));
}

test "HIP runtime on Windows requires the versioned properties export" {
    if (builtin.os.tag == .windows) {
        try expectCount(6, Runtime.openWithCandidates(null, &.{ fixtures.legacy, fixtures.v6 }));
        try std.testing.expectError(error.MissingSymbol, Runtime.openWithCandidates(fixtures.legacy, &.{fixtures.v7}));
    } else {
        try expectCount(5, Runtime.openWithCandidates(fixtures.legacy, &.{fixtures.v7}));
    }
}

test "HIP runtime override selects exactly one path" {
    const defaults = &.{fixtures.v7};
    try expectCount(6, Runtime.openWithCandidates(fixtures.v6, defaults));
    try std.testing.expectError(error.DriverUnavailable, Runtime.openWithCandidates(absent, defaults));
    try std.testing.expectError(error.DriverUnavailable, Runtime.openWithCandidates(fixtures.corrupt, defaults));
    try std.testing.expectError(error.MissingSymbol, Runtime.openWithCandidates(fixtures.incomplete, defaults));
    try std.testing.expectError(error.HipFailed, Runtime.openWithCandidates(fixtures.failed, defaults));
}

test "HIP runtime preserves the most specific error and reports initialization failure" {
    try std.testing.expectError(error.DriverUnavailable, Runtime.openWithCandidates(null, &.{ absent, fixtures.corrupt }));
    try std.testing.expectError(error.MissingSymbol, Runtime.openWithCandidates(null, &.{ fixtures.incomplete, absent }));
    try std.testing.expectError(error.HipFailed, Runtime.openWithCandidates(null, &.{ fixtures.failed, fixtures.v7 }));
}
