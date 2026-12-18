//! Host tests tying each exact tune catalog enrollment to its evidence: the reviewed switch table and forced paths.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const profile = @import("profile");
const forced = @import("forced_path_switches");

/// Default-off switches enrolled as order-preserving tune knobs, and the forced-path family whose rows prove them.
const Enrollment = struct { name: []const u8, forced_family: ?forced.Family };
const enrolled = [_]Enrollment{
    .{ .name = "TF_QWEN_MERGE_WIDE", .forced_family = .qwen35 },
    .{ .name = "TF_QWEN_MLP_SEG", .forced_family = .qwen35 },
    .{ .name = "TF_QWEN_STARTS_MERGE", .forced_family = .qwen35 },
    // byte-for-byte host equivalence over every format and control mode: zig/tests/qwen4/weight_only_fast_test.zig
    .{ .name = "TF_QWEN4_FAST_PROJ", .forced_family = null },
};

/// Cataloged order-preserving before the reviewed table classed it otherwise; the registry must keep it out.
const reviewed_otherwise = [_][]const u8{"TF_CACHE_EVICT"};

fn names(e: profile.Entry, name: []const u8) bool {
    if (std.mem.eql(u8, e.name(), name)) return true;
    for (e.members orelse return false) |m| if (std.mem.eql(u8, m.name, name)) return true;
    return false;
}

fn forcedRow(name: []const u8) ?forced.Switch {
    for (forced.switches) |s| if (std.mem.eql(u8, s.name, name)) return s;
    return null;
}

test "tune enrollments: each is an order-preserving 0/1 knob whose every reviewed row is class identical" {
    for (enrolled) |e| {
        const k = tune_catalog.find(e.name) orelse return error.NotCataloged;
        try std.testing.expectEqual(tune_catalog.ExactnessClass.order_preserving, k.exactness);
        try std.testing.expectEqual(@as(usize, 2), k.candidates.len);
        try std.testing.expectEqualStrings("0", k.candidates[0]);
        try std.testing.expectEqualStrings("1", k.candidates[1]);
        var rows: usize = 0;
        for (profile.entries) |row| if (names(row, e.name)) {
            rows += 1;
            try std.testing.expectEqual(profile.Class.identical, row.class);
        };
        try std.testing.expect(rows > 0);
        try tune_catalog.validateOverride(e.name, "1", false);
    }
}

test "tune enrollments: the forced-path rows default them off and expect the switched path to equal it" {
    for (enrolled) |e| {
        const family = e.forced_family orelse continue;
        const s = forcedRow(e.name) orelse return error.NoForcedPath;
        try std.testing.expectEqual(family, s.family);
        try std.testing.expectEqualStrings("0", s.default.?);
        var saw_on = false;
        for (s.alternatives) |alt| {
            try std.testing.expectEqual(forced.Expect.equal, alt.expect);
            if (std.mem.eql(u8, alt.value orelse "", "1")) saw_on = true;
        }
        try std.testing.expect(saw_on);
    }
}

test "tune catalog: no order-preserving candidate is a forced path expected to differ" {
    var checked: usize = 0;
    for (tune_catalog.knobs) |k| {
        if (k.exactness != .order_preserving) continue;
        const s = forcedRow(k.name) orelse continue;
        for (s.alternatives) |alt| {
            const v = alt.value orelse continue;
            if (!tune_catalog.isCandidate(k, v)) continue;
            try std.testing.expectEqual(forced.Expect.equal, alt.expect);
            checked += 1;
        }
    }
    try std.testing.expect(checked >= 10);
}

test "tune catalog: an order-preserving knob with a reviewed row is reviewed identical, but for the named exception" {
    for (tune_catalog.knobs) |k| {
        if (k.exactness != .order_preserving) continue;
        var exception = false;
        for (reviewed_otherwise) |n| exception = exception or std.mem.eql(u8, n, k.name);
        var identical = true;
        for (profile.entries) |row| if (names(row, k.name) and row.class != .identical) {
            identical = false;
        };
        try std.testing.expectEqual(!exception, identical);
    }
}
