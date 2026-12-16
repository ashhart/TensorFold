//! Planted aliasing, slot-0, cross-pool and sink faults: silent unaudited, refused by name in an audited step.
const std = @import("std");
const vs = @import("verify_sink.zig");
const ref = @import("verify_sink_ref.zig");
const base = @import("verify_sink_test.zig");
const t = std.testing;
const a = t.allocator;

const Plant = struct { fault: ref.Fault, only: ?vs.Kind = null, err: vs.Error, pool: vs.Kind, slot: u32, row: ?u32 = null };

/// Bucket 16's lanes hold slots 0-4 (lane 0 plain at position 3 after a round: 4); the drafter pool's sink is 3.
const plants = [_]Plant{
    .{ .fault = .padding_slot0, .err = error.VerifySinkLiveMutated, .pool = .full_kv, .slot = 0 },
    .{ .fault = .shared_sink_index, .err = error.VerifySinkLiveMutated, .pool = .full_kv, .slot = 3 },
    .{ .fault = .cross_lane, .err = error.VerifySinkLiveMutated, .pool = .full_kv, .slot = 0, .row = 8 },
    .{ .fault = .sink_alias_live, .err = error.VerifySinkLiveMutated, .pool = .full_kv, .slot = 5 },
    .{ .fault = .reads_sink, .err = error.VerifySinkCanaryRead, .pool = .full_kv, .slot = 0, .row = 4 },
    .{ .fault = .real_into_sink, .err = error.VerifySinkRowUnwritten, .pool = .full_kv, .slot = 0, .row = 4 },
    .{ .fault = .past_committed, .err = error.VerifySinkLiveMutated, .pool = .full_kv, .slot = 0, .row = 0 },
    .{ .fault = .padding_slot0, .only = .swa_kv, .err = error.VerifySinkLiveMutated, .pool = .swa_kv, .slot = 0 },
    .{ .fault = .padding_slot0, .only = .drafter_kv, .err = error.VerifySinkLiveMutated, .pool = .drafter_kv, .slot = 0 },
    .{ .fault = .sink_alias_live, .only = .swa_kv, .err = error.VerifySinkLiveMutated, .pool = .swa_kv, .slot = 5 },
    .{ .fault = .sink_alias_live, .only = .recurrent, .err = error.VerifySinkLiveMutated, .pool = .recurrent, .slot = 5, .row = 0 },
    .{ .fault = .sink_alias_live, .only = .drafter_kv, .err = error.VerifySinkLiveMutated, .pool = .drafter_kv, .slot = 2 },
};

/// A clean round, then the planted one; returns the audit's refusal and its finding.
fn planted(p: Plant, audited: bool, sh: base.Shape) !struct { err: ?anyerror, found: vs.Finding, e: ref.Engine } {
    var e = try ref.Engine.init(a, base.pools, audited);
    errdefer e.deinit(a);
    var r = try base.Rig.open(sh);
    defer r.close();
    var out: [16]f32 = undefined;
    try r.round(&e, &out);
    e.fault = p.fault;
    e.fault_pool = p.only;
    r.round(&e, &out) catch |err| return .{ .err = err, .found = e.audit.?.found, .e = e };
    return .{ .err = null, .found = .{}, .e = e };
}

test "verify sink: at least five planted aliasing and sink faults are each refused, naming the pool and slot" {
    for (plants) |p| for (0..2) |_| {
        var got = try planted(p, true, base.shapes[3]);
        defer got.e.deinit(a);
        t.expectEqual(@as(?anyerror, p.err), got.err) catch |err| {
            std.debug.print("{s} in {?s}: got {?}\n", .{ @tagName(p.fault), if (p.only) |k| @tagName(k) else null, got.err });
            return err;
        };
        try t.expectEqual(p.pool, got.found.pool);
        try t.expectEqual(p.slot, got.found.slot);
        if (p.row) |row| try t.expectEqual(row, got.found.row);
        const why = try got.found.describe(a, got.err.?);
        defer a.free(why);
        var slot: [16]u8 = undefined;
        try t.expect(std.mem.indexOf(u8, why, try std.fmt.bufPrint(&slot, "slot {d}", .{p.slot})) != null);
        try t.expect(std.mem.indexOf(u8, why, @tagName(p.pool)) != null);
    };
}

test "verify sink: the same faults pass silently without the audit yet change live state or replies" {
    for (plants) |p| {
        var clean = try planted(.{ .fault = .none, .err = undefined, .pool = undefined, .slot = undefined }, false, base.shapes[3]);
        defer clean.e.deinit(a);
        var got = try planted(p, false, base.shapes[3]);
        defer got.e.deinit(a);
        try t.expect(got.err == null);
        try t.expect(!base.sameLive(&clean.e, &got.e));
    }
}

test "verify sink: padding or a stateless row sent to slot 0 is refused in buckets 1, 4, 8 and 16" {
    for (base.shapes, 0..) |sh, i| {
        var got = try planted(plants[0], true, sh);
        defer got.e.deinit(a);
        try t.expectEqual(@as(?anyerror, error.VerifySinkLiveMutated), got.err);
        // bucket 1 has no padding: its plain stream's drafter row, which has no slot, is what lands on slot 0
        try t.expectEqual(vs.Finding{ .pool = if (i == 0) .drafter_kv else .full_kv, .slot = 0, .row = 0 }, got.found);
    }
}

test "verify sink: an audited step refuses a map that sends padding live before it writes a row" {
    var e = try ref.Engine.init(a, base.pools, true);
    defer e.deinit(a);
    var r = try base.Rig.open(base.shapes[2]);
    defer r.close();
    var out: [16]f32 = undefined;
    try r.round(&e, &out);
    const before = try a.dupe(f32, e.mem[1]);
    defer a.free(before);
    var m = try vs.build(a, &e.pools, r.lanes(), 8);
    defer m.deinit(a);
    m.to[1][7] = .{ .slot = 0, .row = 0 };
    var tokens: [8]u32 = @splat(1);
    try t.expectError(error.VerifySinkPaddingNotSink, e.step(r.lanes(), &m, &tokens, &out));
    try t.expectEqual(vs.Finding{ .pool = .swa_kv, .slot = 0, .row = 7 }, e.audit.?.found);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(before), std.mem.sliceAsBytes(e.mem[1]));
}
