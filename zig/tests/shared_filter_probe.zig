//! Probe module verifying runtime test filtering keeps matching tests and skips non-matching ones.
const std = @import("std");
const probe_opts = @import("filter_probe");

test "keep: matching filter passes" {
    try std.testing.expectEqual(@as(u32, 42), 40 + 2);
}

test "also: second matching filter passes" {
    try std.testing.expect(true);
}

test "planted: unselected failure must not run unless filtered in" {
    if (probe_opts.fail) return error.PlantedFilterFailure;
}
