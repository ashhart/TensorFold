//! A drafter sharing target state sees authoritative paths before it re-enters the target.
const std = @import("std");
const lanes = @import("lanes.zig");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const t = std.testing;

const Target = struct {
    inner: fake.Fake = .{ .gpa = t.allocator },
    active: bool = false,
    drafts_after_keep: usize = 0,
    fn of(p: *anyopaque) *@This() {
        const inner: *fake.Fake = @ptrCast(@alignCast(p));
        return @fieldParentPtr("inner", inner);
    }
    fn verify(p: *anyopaque, w: []const be.Window, out: []be.Verified) !void {
        const x = of(p);
        if (x.active) return error.RoundNotReady;
        try x.inner.backend().verify(w, out);
        x.active = true;
    }
    fn keep(p: *anyopaque, w: []const be.Window, paths: []const []const u32) !void {
        const x = of(p);
        if (!x.active) return error.RoundNotReady;
        try x.inner.backend().keep(w, paths);
        x.active = false;
    }
    fn draft(p: *anyopaque, requests: []const be.DraftRequest) !void {
        const x = of(p);
        for (requests) |r| if (r.rows != null) {
            if (x.active) return error.RoundNotReady;
            x.drafts_after_keep += 1;
        };
        try x.inner.backend().draft(requests);
    }
};

test "SoloSpec R7: shared lane core keeps every authoritative target path before borrowed-runner drafting" {
    var cfg = try lanes.Config.init(t.allocator, .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 2, .draft_prior = &.{ 1, 1 }, .draft_streams = true, .plain_guard = true, .hidden_rows = true, .window_costs = &.{ .{ .width = 1, .ms = 10 }, .{ .width = 8, .ms = 10 } } }, 8, 7);
    defer cfg.deinit(t.allocator);
    var target: Target = .{};
    defer target.inner.deinit();
    var backend = target.inner.backend();
    var table = backend.vtable.*;
    table.verify = Target.verify;
    table.keep = Target.keep;
    table.draft = Target.draft;
    backend.vtable = &table;
    backend.draft_after_keep = true;
    backend.keep_full_lone = true;
    var clock: fake.FixedClock = .{};
    var e = lanes.Engine.init(t.allocator, &cfg, backend, clock.clock());
    defer e.deinit();
    var streams: [2]lanes.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(t.allocator);
    for (&streams) |*s| {
        s.* = try lanes.Stream.init(t.allocator, .{ .id = "shared-target", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        made += 1;
        try e.addStream(s);
    }
    for (0..3) |_| try e.step();
    try t.expect(target.drafts_after_keep >= 2);
    try t.expect(!target.active);
}

test "SoloSpec R7: target borrowing drafter declares keep ordering after the target backend was constructed" {
    var target: fake.Fake = .{ .gpa = t.allocator };
    defer target.deinit();
    var drafter: @import("drafted_test.zig").FakeDrafter = .{};
    defer drafter.deinit();
    var service = drafter.drafter();
    service.borrow_target = true;
    var wrapped = try @import("drafted.zig").Drafted.init(t.allocator, target.backend(), service);
    defer wrapped.deinit();
    try t.expect(wrapped.backend().draft_after_keep);
    try t.expect(wrapped.backend().keep_full_lone);
}
