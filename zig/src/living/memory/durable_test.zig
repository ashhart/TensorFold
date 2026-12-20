//! The bank's durable state: a compaction interrupted before its journal goes replays nothing twice.
const std = @import("std");
const safety = @import("safety_test.zig");
const Bank = @import("bank.zig").Bank;
const store = @import("store.zig");
const t = std.testing;

fn bankDir(tmp: *std.testing.TmpDir) ![:0]u8 {
    return tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
}

test "bank durable: a crash after a compaction's base and before its journal delete replays no unit twice" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true); // base written: the next unit goes to the journal
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.save();
    try tmp.dir.copyFile(store.delta_file_name, tmp.dir, "journal.kept", t.io, .{});
    _ = try b.saveFull(); // the compaction: both units in the base, then the journal deleted
    try tmp.dir.rename("journal.kept", tmp.dir, store.delta_file_name, t.io); // as if that delete never happened
    const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
    defer back.deinit();
    try t.expect(try back.loadIfPresent());
    try t.expectEqual(@as(usize, 2), back.units.items.len);
}

/// Puts a non-empty directory where the bank must write or delete `name`: every write or delete of it fails.
fn block(tmp: *std.testing.TmpDir, name: []const u8) !void {
    try tmp.dir.createDirPath(t.io, name);
    var d = try tmp.dir.openDir(t.io, name, .{});
    defer d.close(t.io);
    (try d.createFile(t.io, "x", .{})).close(t.io);
}

fn unblock(tmp: *std.testing.TmpDir, name: []const u8) !void {
    try tmp.dir.deleteTree(t.io, name);
}

test "bank durable: a forget whose journal write fails leaves the bank as it was, and one that succeeds outlives a restart" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true);
    defer b.deinit();
    try block(&tmp, store.delta_file_name);
    if (b.forgetDurable(7)) |_| return error.TestUnexpectedResult else |_| {}
    try t.expectEqual(@as(usize, 1), b.units.items.len); // the reply said failure: the fact still answers
    try unblock(&tmp, store.delta_file_name);
    try t.expectEqual(@as(u32, 1), try b.forgetDurable(7));
    try t.expectEqual(@as(usize, 0), b.units.items.len);
    const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
    defer back.deinit();
    try t.expect(try back.loadIfPresent());
    try t.expect(!back.hasUnits()); // the deletion the reply reported is the one on disk
}

test "bank durable: a compacting forget whose base write fails puts back every unit and every revived belief" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, false); // no base yet: a forget writes one whole
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    try t.expectEqual(@as(u32, 1), b.supersedeParent(8, 7)); // 7 replaced 8: forgetting 7 revives 8
    const ids = [2]u32{ b.units.items[0].unit_id, b.units.items[1].unit_id };
    try block(&tmp, store.file_name);
    if (b.forgetDurable(7)) |_| return error.TestUnexpectedResult else |_| {}
    try t.expectEqual(@as(usize, 2), b.units.items.len);
    try t.expectEqual(ids, [2]u32{ b.units.items[0].unit_id, b.units.items[1].unit_id });
    try t.expectEqual(@as(u32, 7), b.units.items[1].gate.superseded_by);
    try unblock(&tmp, store.file_name);
    try t.expectEqual(@as(u32, 1), try b.forgetDurable(7));
    try t.expectEqual(@as(usize, 1), b.units.items.len);
    try t.expectEqual(@as(u32, 0), b.units.items[0].gate.superseded_by);
}

test "bank durable: a clear whose files cannot go keeps every unit and says so" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true);
    defer b.deinit();
    try block(&tmp, store.delta_file_name);
    if (b.clearDurable()) |_| return error.TestUnexpectedResult else |_| {}
    try t.expectEqual(@as(usize, 1), b.units.items.len);
    try unblock(&tmp, store.delta_file_name);
    try t.expectEqual(@as(u32, 1), try b.clearDurable());
    try t.expect(!b.hasUnits());
}

test "bank durable: a journal forget reports each revived parent once across units and parents" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true);
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true }); // parent 8 has two units
    _ = try b.teachChunk(.{ .parent_id = 9, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 10, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    try t.expectEqual(@as(u32, 1), b.supersedeParent(7, 10));
    try t.expectEqual(@as(u32, 2), b.supersedeParent(8, 10));
    try t.expectEqual(@as(u32, 1), b.supersedeParent(9, 10));
    _ = try b.saveFull(); // base only: the forget takes the journal path
    try block(&tmp, store.delta_file_name);
    if (b.forgetDurableDetailed(10)) |_| return error.TestUnexpectedResult else |_| {}
    try t.expectEqual(@as(usize, 5), b.units.items.len);
    for (b.units.items) |u| if (u.parent_id == 8) try t.expectEqual(@as(u32, 10), u.gate.superseded_by);
    try unblock(&tmp, store.delta_file_name);
    const out = try b.forgetDurableDetailed(10);
    try t.expectEqual(@as(u32, 1), out.removed);
    try t.expectEqual(@as(u8, 3), out.restored_count);
    try t.expectEqual(@as(u32, 3), out.restored_total);
    var seen = [3]bool{ false, false, false };
    for (out.restored_ids[0..out.restored_count]) |id| {
        if (id == 7) seen[0] = true else if (id == 8) seen[1] = true else if (id == 9) seen[2] = true else return error.TestUnexpectedResult;
    }
    try t.expectEqual([3]bool{ true, true, true }, seen);
    try t.expectEqual(@as(usize, 4), b.units.items.len);
    try t.expectEqual(@as(u32, 1), b.pending_deltas); // the journal commit, not a compaction
    for (b.units.items) |u| try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
    const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
    defer back.deinit();
    try t.expect(try back.loadIfPresent());
    try t.expectEqual(@as(usize, 4), back.units.items.len);
    for (back.units.items) |u| {
        try t.expect(u.parent_id != 10);
        try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
    }
}

test "bank durable: a compacting forget reports a chain's revived parent and puts it back when the write fails" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, false); // no base: the forget compacts
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 9, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    try t.expectEqual(@as(u32, 1), b.supersedeParent(7, 8));
    try t.expectEqual(@as(u32, 1), b.supersedeParent(8, 9));
    try block(&tmp, store.file_name);
    if (b.forgetDurableDetailed(9)) |_| return error.TestUnexpectedResult else |_| {}
    try t.expectEqual(@as(usize, 3), b.units.items.len);
    for (b.units.items) |u| if (u.parent_id == 8) try t.expectEqual(@as(u32, 9), u.gate.superseded_by);
    try unblock(&tmp, store.file_name);
    const out = try b.forgetDurableDetailed(9);
    try t.expectEqual(@as(u32, 1), out.removed);
    try t.expectEqual(@as(u8, 1), out.restored_count);
    try t.expectEqual(@as(u32, 1), out.restored_total);
    try t.expectEqual(@as(u32, 8), out.restored_ids[0]);
    try t.expectEqual(@as(usize, 2), b.units.items.len);
    for (b.units.items) |u| {
        if (u.parent_id == 8) try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        if (u.parent_id == 7) try t.expectEqual(@as(u32, 8), u.gate.superseded_by); // 7 stays superseded by 8
    }
    const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
    defer back.deinit();
    try t.expect(try back.loadIfPresent());
    try t.expectEqual(@as(usize, 2), back.units.items.len);
    for (back.units.items) |u| {
        if (u.parent_id == 8) try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        if (u.parent_id == 7) try t.expectEqual(@as(u32, 8), u.gate.superseded_by);
    }
    const next = try back.forgetDurableDetailed(8);
    try t.expectEqual(@as(u8, 1), next.restored_count);
    try t.expectEqual(@as(u32, 7), next.restored_ids[0]);
    try t.expectEqual(@as(usize, 1), back.units.items.len);
    try t.expectEqual(@as(u32, 0), back.units.items[0].gate.superseded_by);
}

test "bank durable: sixteen revived parents fill the report with no truncation" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true);
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    var old: u32 = 8;
    while (old <= 22) : (old += 1) _ = try b.teachChunk(.{ .parent_id = old, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 23, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    old = 7;
    while (old <= 22) : (old += 1) try t.expectEqual(@as(u32, 1), b.supersedeParent(old, 23));
    _ = try b.saveFull();
    const out = try b.forgetDurableDetailed(23);
    try t.expectEqual(@as(u8, 16), out.restored_count);
    try t.expectEqual(@as(u32, 16), out.restored_total);
    var seen: [16]bool = @splat(false);
    for (out.restored_ids[0..out.restored_count]) |id| {
        try t.expect(id >= 7 and id <= 22);
        try t.expect(!seen[id - 7]);
        seen[id - 7] = true;
    }
    for (seen) |s| try t.expect(s);
    try t.expectEqual(@as(usize, 16), b.units.items.len);
    for (b.units.items) |u| try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
}

test "bank durable: a forget reviving more than the transport bound errs before touching units or files on both paths" {
    for ([_]bool{ true, false }) |saved| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try bankDir(&tmp);
        defer t.allocator.free(dir);
        var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
        const b = try safety.taught(t.allocator, dir, &mock, saved);
        defer b.deinit();
        const more = [_]u32{ 40, 41, 42, 43 };
        var old: u32 = 8;
        while (old <= 23) : (old += 1) _ = try b.teachChunk(.{ .parent_id = old, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
        _ = try b.teachChunk(.{ .parent_id = 24, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
        if (saved) _ = try b.saveFull(); // base only: the forget would take the journal path
        old = 7;
        while (old <= 23) : (old += 1) try t.expectEqual(@as(u32, 1), b.supersedeParent(old, 24));
        const before = b.units.items.len;
        if (b.forgetDurableDetailed(24)) |_| return error.TestUnexpectedResult else |_| {}
        try t.expectEqual(before, b.units.items.len);
        for (b.units.items) |u| {
            if (u.parent_id == 24) try t.expectEqual(@as(u32, 0), u.gate.superseded_by) else try t.expectEqual(@as(u32, 24), u.gate.superseded_by);
        }
        try t.expectEqual(@as(u32, 0), b.pending_deltas);
        try t.expectEqual(saved, b.base_saved);
    }
}
