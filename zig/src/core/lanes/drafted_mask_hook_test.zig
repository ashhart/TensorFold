//! Drafted's first masked draw: the target's hook where it has one, and none where it has none.
const std = @import("std");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const Stream = @import("stream.zig").Stream;
const Drafted = @import("drafted.zig").Drafted;
const fixture = @import("drafted_test.zig");

const gpa = std.testing.allocator;

fn step(_: *anyopaque, _: *Stream, _: u32) anyerror!bool {
    return error.Unused;
}

fn cancel(_: *anyopaque, _: *Stream) anyerror!void {}

test "drafted mask hook: the wrapped first_masked is null exactly where the target's is, in every vtable shape" {
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    const base = target.backend();
    var head: fixture.FakeDrafter = .{};
    defer head.deinit();
    for (0..8) |shape| for ([_]bool{ false, true }) |masks| {
        const steps = shape & 1 != 0;
        const cancels = shape & 2 != 0;
        const rows = shape & 4 != 0;
        var vt = base.vtable.*;
        vt.first_masked = if (masks) base.vtable.first_masked else null;
        vt.prefill_step = if (steps) step else null;
        vt.cancel_prefill = if (cancels) cancel else null;
        var shaped = base;
        shaped.vtable = &vt;
        var wrapped = try Drafted.init(gpa, shaped, head.drafter());
        defer wrapped.deinit();
        wrapped.first_rows = rows;
        const got = wrapped.backend().vtable;
        try std.testing.expectEqual(masks, got.first_masked != null); // a null hook stays null: no false grammar offer
        try std.testing.expectEqual(steps, got.prefill_step != null); // every other shape flag as before
        try std.testing.expectEqual(steps, got.reports_fill);
        try std.testing.expectEqual(cancels, got.cancel_prefill != null);
        try std.testing.expectEqual(rows, got.first_row != null);
    };
}
