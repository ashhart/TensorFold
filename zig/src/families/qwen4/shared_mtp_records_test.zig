const std = @import("std");
const t = std.testing;
const m = @import("shared_mtp_records.zig");
const Geometry = @import("shared_mtp_policy.zig").Geometry;
const keys = [_]m.Key{ .{ .slot = 2, .generation = 7 }, .{ .slot = 9, .generation = 4 } };
const selected = [_]m.SelectedLane{
    .{ .key = keys[0], .context = 128, .head_enabled = true },
    .{ .key = keys[1], .context = 256, .sampled = true },
};
const identity: [32]u8 = @splat(5);
const g: Geometry = .{ .runnable = 4, .selected = 2, .heads = 1, .context_min = 128, .context_max = 256, .sampled = true, .mix = @splat(8) };
fn baseline() m.Baseline {
    var b: m.Baseline = .{ .mtp_step_ms = 2, .shared_step_ms = 3, .draft_step_ms = 0.5 };
    b.forward_ms[1] = 10;
    b.forward_ms[32] = 20;
    return b;
}
fn reducer() !m.Reducer {
    return m.Reducer.init(identity, baseline());
}
fn frame(n: u64) m.Frame {
    return .{ .round = n, .geometry = g, .slots = &selected };
}
fn lanes(n: u64) [2]m.Lane {
    return .{
        .{ .stamp = .{ .round = n, .key = keys[0] }, .context = 128, .head_enabled = true },
        .{ .stamp = .{ .round = n, .key = keys[1] }, .context = 256, .sampled = true },
    };
}
fn record(n: u64, ls: []const m.Lane) m.Record {
    return .{ .identity = identity, .geometry = g, .baseline = baseline(), .round = n, .lanes = ls, .timing = .{ .round = n, .absorb_ns = 100, .draft_ns = (n + 1) * 1_000_000, .verify_ns = 2_000_000, .wall_ns = (n + 1) * 10_000_000, .transfer_calls = 2, .transfer_bytes = 4096 } };
}

test "MTP records: all rounds reduce integer sums, independent clocks and trailing draft costs" {
    try t.expectEqual(@as(?f64, null), (m.Totals{}).committedPerSecond());
    try t.expectEqual(@as(?f64, null), (m.Totals{}).headAcceptedPerRound());
    var r = try reducer();
    var ls = lanes(0);
    ls[0].next_head = 3;
    ls[1].offered.copy = 2;
    ls[1].accepted.copy = 1;
    try r.add(frame(0), record(0, &ls));
    ls = lanes(1);
    ls[0].head_origin = .{ .round = 0, .key = keys[0] };
    ls[0].offered.head = 3;
    ls[0].accepted.head = 1;
    ls[0].next_head = 1;
    ls[1].offered.forced = 2;
    ls[1].accepted.forced = 2;
    try r.add(frame(1), record(1, &ls));
    ls = lanes(2);
    ls[0].head_origin = .{ .round = 1, .key = keys[0] };
    ls[0].offered.head = 1;
    try r.add(frame(2), record(2, &ls));
    ls = lanes(3);
    ls[0].next_head = 2;
    ls[1].offered.copy = 1;
    try r.add(frame(3), record(3, &ls));
    const s = try r.finish(4);
    const expected: m.Totals = .{ .rounds = 4, .lane_rounds = 8, .head_lane_rounds = 4, .head_offered = 4, .head_accepted = 1, .head_produced = 6, .pending_head = 2, .copy_offered = 3, .copy_accepted = 1, .forced_offered = 2, .forced_accepted = 2, .rows = 17, .committed = 12, .absorb_ns = 400, .draft_ns = 10_000_000, .verify_ns = 8_000_000, .wall_ns = 100_000_000, .transfer_calls = 8, .transfer_bytes = 16384 };
    try t.expectEqualDeep(expected, s);
    try t.expectEqual(@as(?f64, 120), s.committedPerSecond());
    try t.expectEqual(@as(?f64, 0.25), s.headAcceptedPerRound());
    try t.expectEqualDeep(baseline(), r.baseline);
}

test "MTP records: shifted lane, timing, manifest and missing round controls" {
    var r = try reducer();
    var ls = lanes(0);
    ls[1].stamp.round = 1;
    try t.expectError(error.RoundMismatch, r.add(frame(0), record(0, &ls)));
    ls = lanes(0);
    var rec = record(0, &ls);
    rec.timing.round = 1;
    try t.expectError(error.RoundMismatch, r.add(frame(0), rec));
    try t.expectError(error.RoundMismatch, r.add(frame(1), record(0, &ls)));
    try r.add(frame(0), record(0, &ls));
    try t.expectError(error.RoundMismatch, r.add(frame(0), record(0, &ls)));
    ls = lanes(2);
    try t.expectError(error.RoundMismatch, r.add(frame(2), record(2, &ls)));
}

test "MTP records: mixed slots keep frozen order and reject duplicate or foreign keys" {
    var r = try reducer();
    var ls = lanes(0);
    std.mem.swap(m.Lane, &ls[0], &ls[1]);
    try t.expectError(error.SlotMismatch, r.add(frame(0), record(0, &ls)));
    const reversed = [_]m.SelectedLane{ selected[1], selected[0] };
    var f = frame(0);
    f.slots = &reversed;
    try r.add(f, record(0, &ls));
    var fresh = try reducer();
    ls = lanes(0);
    ls[1].stamp.key = keys[0];
    const duplicated = [_]m.SelectedLane{ selected[0], selected[0] };
    f.slots = &duplicated;
    try t.expectError(error.DuplicateSlot, fresh.add(f, record(0, &ls)));
    ls[0].stamp.key.slot = 128;
    var outside = selected;
    outside[0].key = ls[0].stamp.key;
    f.slots = &outside;
    try t.expectError(error.SlotMismatch, fresh.add(f, record(0, &ls)));
}

test "MTP records: accepted heads bind the producer round, slot generation and held depth" {
    var r = try reducer();
    var ls = lanes(0);
    ls[0].next_head = 3;
    try r.add(frame(0), record(0, &ls));
    ls = lanes(1);
    ls[0].offered.head = 2;
    ls[0].head_origin = .{ .round = 1, .key = keys[0] };
    try t.expectError(error.HeadOrigin, r.add(frame(1), record(1, &ls)));
    ls[0].head_origin = .{ .round = 0, .key = keys[1] };
    try t.expectError(error.HeadOrigin, r.add(frame(1), record(1, &ls)));
    ls[0].head_origin = .{ .round = 0, .key = keys[0] };
    ls[0].offered.head = 4;
    try t.expectError(error.HeadOrigin, r.add(frame(1), record(1, &ls)));
    ls[0].offered.head = 2;
    var reused = selected;
    reused[0].key.generation += 1;
    ls[0].stamp.key = reused[0].key;
    var f = frame(1);
    f.slots = &reused;
    try t.expectError(error.HeadOrigin, r.add(f, record(1, &ls)));
    ls[0].offered.head = 0;
    ls[0].head_origin = null;
    try r.add(f, record(1, &ls));
    try t.expectEqual(@as(u64, 3), (try r.finish(2)).head_discarded);
}

test "MTP records: held proposals survive unselected rounds and changed geometry" {
    var r = try reducer();
    var ls = lanes(0);
    ls[0].next_head = 3;
    try r.add(frame(0), record(0, &ls));
    const solo = [_]m.Lane{lanes(1)[1]};
    var f = frame(1);
    f.geometry = .{ .runnable = 4, .selected = 1, .heads = 0, .context_min = 256, .context_max = 256, .sampled = true };
    f.slots = selected[1..];
    var rec = record(1, &solo);
    rec.geometry = f.geometry;
    try r.add(f, rec);
    ls = lanes(2);
    ls[0].head_origin = .{ .round = 0, .key = keys[0] };
    ls[0].offered.head = 2;
    ls[0].accepted.head = 2;
    try r.add(frame(2), record(2, &ls));
    const s = try r.finish(3);
    try t.expectEqual(@as(u64, 2), s.head_accepted);
    try t.expectEqual(@as(u64, 1), s.head_discarded);
    try t.expectEqual(@as(u64, 5), s.lane_rounds);
}

test "MTP records: incomplete peers, rounds or clocks never finish a receipt" {
    var r = try reducer();
    const ls = lanes(0);
    try t.expectError(error.Incomplete, r.finish(0));
    try t.expectError(error.Incomplete, r.finish(1));
    try t.expectError(error.MissingLane, r.add(frame(0), record(0, ls[0..1])));
    var rec = record(0, &ls);
    rec.timing.verify_ns = 0;
    try t.expectError(error.MissingTiming, r.add(frame(0), rec));
    rec = record(0, &ls);
    rec.timing.wall_ns = 0;
    try t.expectError(error.MissingTiming, r.add(frame(0), rec));
    try r.add(frame(0), record(0, &ls));
    try t.expectError(error.Incomplete, r.finish(2));
}

test "MTP records: receipt identity, schema, exact geometry and baseline cannot drift" {
    var r = try reducer();
    const ls = lanes(0);
    var rec = record(0, &ls);
    rec.identity[0] += 1;
    try t.expectError(error.CellMismatch, r.add(frame(0), rec));
    rec = record(0, &ls);
    rec.schema = 2;
    try t.expectError(error.CellMismatch, r.add(frame(0), rec));
    inline for (.{ "runnable", "selected", "heads", "context_min", "context_max" }) |field| {
        rec = record(0, &ls);
        @field(rec.geometry, field) += 1;
        try t.expectError(error.CellMismatch, r.add(frame(0), rec));
    }
    rec = record(0, &ls);
    rec.geometry.mix[0] += 1;
    try t.expectError(error.CellMismatch, r.add(frame(0), rec));
    rec = record(0, &ls);
    rec.geometry.sampled = false;
    try t.expectError(error.CellMismatch, r.add(frame(0), rec));
    rec = record(0, &ls);
    rec.baseline.forward_ms[32] = 21;
    try t.expectError(error.CellMismatch, r.add(frame(0), rec));
}

test "MTP records: recorded baseline rejects unknown-only and nonfinite costs" {
    var b = baseline();
    b.forward_ms = @splat(null);
    try t.expectError(error.InvalidBaseline, m.Reducer.init(identity, b));
    inline for (.{ "mtp_step_ms", "shared_step_ms", "draft_step_ms" }) |field| {
        for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64) }) |bad| {
            b = baseline();
            @field(b, field) = bad;
            try t.expectError(error.InvalidBaseline, m.Reducer.init(identity, b));
        }
    }
    b = baseline();
    b.forward_ms[0] = 1;
    try t.expectError(error.InvalidBaseline, m.Reducer.init(identity, b));
    b = baseline();
    b.forward_ms[32] = std.math.nan(f64);
    try t.expectError(error.InvalidBaseline, m.Reducer.init(identity, b));
}

test "MTP records: late invalid peer and overflow leave all evidence unchanged" {
    var r = try reducer();
    const before = r;
    var ls = lanes(0);
    ls[1].accepted.copy = 1;
    try t.expectError(error.InvalidCounts, r.add(frame(0), record(0, &ls)));
    try t.expectEqualDeep(before, r);
    ls = lanes(0);
    r.totals.transfer_bytes = std.math.maxInt(u64);
    const full = r;
    try t.expectError(error.Overflow, r.add(frame(0), record(0, &ls)));
    try t.expectEqualDeep(full, r);
}

test "MTP records: disabled heads, per-lane bounds and actual geometry are checked" {
    var r = try reducer();
    var ls = lanes(0);
    ls[1].next_head = 1;
    try t.expectError(error.DisabledHead, r.add(frame(0), record(0, &ls)));
    ls = lanes(0);
    ls[0].offered.copy = 16;
    try t.expectError(error.InvalidCounts, r.add(frame(0), record(0, &ls)));
    ls = lanes(0);
    ls[0].context += 1;
    var facts = selected;
    facts[0].context += 1;
    var f = frame(0);
    f.slots = &facts;
    try t.expectError(error.GeometryMismatch, r.add(f, record(0, &ls)));
    ls = lanes(0);
    ls[1].sampled = false;
    facts = selected;
    facts[1].sampled = false;
    try t.expectError(error.GeometryMismatch, r.add(f, record(0, &ls)));
    f.geometry.runnable = 0;
    try t.expectError(error.InvalidCell, r.add(f, record(0, &ls)));
}

test "MTP records: aggregate verify rows stop at 128 with more than eight selected lanes" {
    var r = try reducer();
    var ls: [9]m.Lane = undefined;
    var slots: [9]m.SelectedLane = undefined;
    for (&ls, &slots, 0..) |*lane, *slot, i| {
        slot.* = .{ .key = .{ .slot = @intCast(i), .generation = 1 }, .context = 128 };
        lane.* = .{ .stamp = .{ .round = 0, .key = slot.key }, .context = 128, .offered = .{ .copy = 15 } };
    }
    var f = frame(0);
    f.geometry = .{ .runnable = 9, .selected = 9, .heads = 0, .context_min = 128, .context_max = 128 };
    f.slots = &slots;
    var rec = record(0, &ls);
    rec.geometry = f.geometry;
    try t.expectError(error.GeometryMismatch, r.add(f, rec));
    ls[8].offered.copy = 0;
    ls[7].offered.copy = 14;
    try r.add(f, rec);
    try t.expectEqual(@as(u64, 128), (try r.finish(1)).rows);
}

test "MTP records: frozen lane contexts reject a same-aggregate swap" {
    var r = try reducer();
    const before = r;
    const f = frame(0);
    var ls = lanes(0);
    std.mem.swap(u32, &ls[0].context, &ls[1].context);
    try t.expectError(error.GeometryMismatch, r.add(f, record(0, &ls)));
    try t.expectEqualDeep(before, r);
    ls = lanes(0);
    try r.add(f, record(0, &ls));
    try t.expectEqual(@as(u64, 2), (try r.finish(1)).lane_rounds);
}

test "MTP records: frozen lane sampling rejects a same-aggregate swap" {
    var r = try reducer();
    const before = r;
    const f = frame(0);
    var ls = lanes(0);
    std.mem.swap(bool, &ls[0].sampled, &ls[1].sampled);
    try t.expectError(error.GeometryMismatch, r.add(f, record(0, &ls)));
    try t.expectEqualDeep(before, r);
    ls = lanes(0);
    try r.add(f, record(0, &ls));
    try t.expectEqual(@as(u64, 2), (try r.finish(1)).lane_rounds);
}

test "MTP records: frozen lane head masks reject a same-aggregate swap" {
    var r = try reducer();
    const before = r;
    const f = frame(0);
    var ls = lanes(0);
    std.mem.swap(bool, &ls[0].head_enabled, &ls[1].head_enabled);
    try t.expectError(error.GeometryMismatch, r.add(f, record(0, &ls)));
    try t.expectEqualDeep(before, r);
    ls = lanes(0);
    try r.add(f, record(0, &ls));
    try t.expectEqual(@as(u64, 2), (try r.finish(1)).lane_rounds);
}
