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

const bank_mod = @import("bank.zig");

fn failSync(_: std.Io, _: []const u8) anyerror!void {
    return error.SyncFailed;
}

/// Parent 26 supersedes parents 7..=25 (19 real persisted parents); 26 itself has one unit.
fn populateMany(b: *Bank) !void {
    const more = [_]u32{ 40, 41, 42, 43 };
    var old: u32 = 8;
    while (old <= 25) : (old += 1) _ = try b.teachChunk(.{ .parent_id = old, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 26, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    old = 7;
    while (old <= 25) : (old += 1) try t.expectEqual(@as(u32, 1), b.supersedeParent(old, 26));
}

fn expectManyRestored(ids: []const u32) !void {
    try t.expectEqual(@as(usize, 19), ids.len);
    var seen: [19]bool = @splat(false);
    for (ids) |id| {
        try t.expect(id >= 7 and id <= 25);
        try t.expect(!seen[id - 7]);
        seen[id - 7] = true;
    }
    for (seen) |s| try t.expect(s);
}

test "bank durable: detailed forget reports all 19 revived parents on journal and compaction paths" {
    for ([_]bool{ true, false }) |journal| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try bankDir(&tmp);
        defer t.allocator.free(dir);
        var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
        const b = try safety.taught(t.allocator, dir, &mock, journal);
        defer b.deinit();
        try populateMany(b);
        if (journal) _ = try b.saveFull();
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(t.allocator);
        var out: bank_mod.ForgetOutcome = .{};
        try b.forgetDurableDetailed(26, t.allocator, &ids, &out, null);
        try t.expectEqual(@as(u32, 1), out.removed);
        try t.expectEqual(@as(u32, 19), out.restored_total);
        try t.expect(out.published);
        try expectManyRestored(ids.items);
        try t.expectEqual(@as(usize, 19), b.units.items.len);
        for (b.units.items) |u| try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        try t.expectEqual(@as(u32, if (journal) 1 else 0), b.pending_deltas); // journal frame vs compaction
        const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
        defer back.deinit();
        try t.expect(try back.loadIfPresent());
        try t.expectEqual(@as(usize, 19), back.units.items.len);
        for (back.units.items) |u| {
            try t.expect(u.parent_id >= 7 and u.parent_id <= 25);
            try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        }
    }
}

test "bank durable: scalar forget stays uncapped and zero revives nothing" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, true);
    defer b.deinit();
    try populateMany(b);
    _ = try b.saveFull();
    try t.expectEqual(@as(u32, 1), try b.forgetDurable(26));
    try t.expectEqual(@as(usize, 19), b.units.items.len);
    for (b.units.items) |u| {
        try t.expect(u.parent_id >= 7 and u.parent_id <= 25);
        try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
    }
    const before_units = b.units.items.len;
    try t.expectEqual(@as(u32, 0), b.forgetParent(0));
    try t.expectEqual(@as(u32, 0), try b.forgetDurable(0));
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(t.allocator);
    try b.collectRevivedParents(0, t.allocator, &ids);
    try t.expectEqual(@as(usize, 0), ids.items.len);
    var out: bank_mod.ForgetOutcome = .{};
    try t.expectError(error.InvalidParentId, b.forgetDurableDetailed(0, t.allocator, &ids, &out, null));
    try t.expect(!out.published);
    try t.expectEqual(before_units, b.units.items.len);
    for (b.units.items) |u| try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
}

test "bank durable: allocation failure preparing revived ids leaves both paths unchanged" {
    for ([_]bool{ true, false }) |journal| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try bankDir(&tmp);
        defer t.allocator.free(dir);
        var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
        const b = try safety.taught(t.allocator, dir, &mock, journal);
        defer b.deinit();
        try populateMany(b);
        if (journal) _ = try b.saveFull();
        const units_before = b.units.items.len;
        const deltas_before = b.pending_deltas;
        const saved_before = b.base_saved;
        var failing = t.FailingAllocator.init(t.allocator, .{});
        failing.fail_index = failing.alloc_index;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(t.allocator);
        var out: bank_mod.ForgetOutcome = .{};
        try t.expectError(error.OutOfMemory, b.forgetDurableDetailed(26, failing.allocator(), &ids, &out, null));
        try t.expect(!out.published);
        try t.expectEqual(@as(u32, 0), out.restored_total);
        try t.expectEqual(@as(usize, 0), ids.items.len);
        try t.expectEqual(units_before, b.units.items.len);
        try t.expectEqual(deltas_before, b.pending_deltas);
        try t.expectEqual(saved_before, b.base_saved);
        for (b.units.items) |u| {
            if (u.parent_id == 26) try t.expectEqual(@as(u32, 0), u.gate.superseded_by) else try t.expectEqual(@as(u32, 26), u.gate.superseded_by);
        }
    }
}

test "bank durable: precommit hook failure changes nothing before publication" {
    for ([_]bool{ true, false }) |journal| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try bankDir(&tmp);
        defer t.allocator.free(dir);
        var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
        const b = try safety.taught(t.allocator, dir, &mock, journal);
        defer b.deinit();
        try populateMany(b);
        if (journal) _ = try b.saveFull();
        const units_before = b.units.items.len;
        const deltas_before = b.pending_deltas;
        const fail_hook = struct {
            fn f(_: *anyopaque, _: u32, _: []const u32) anyerror!void {
                return error.PendingNotDurable;
            }
        }.f;
        var dummy: u8 = 0;
        const hook: bank_mod.Precommit = .{ .ctx = &dummy, .persist = fail_hook };
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(t.allocator);
        var out: bank_mod.ForgetOutcome = .{};
        try t.expectError(error.PendingNotDurable, b.forgetDurableDetailed(26, t.allocator, &ids, &out, hook));
        try t.expect(!out.published);
        try t.expectEqual(@as(u32, 0), out.restored_total);
        try t.expectEqual(@as(usize, 0), ids.items.len);
        try t.expectEqual(units_before, b.units.items.len);
        try t.expectEqual(deltas_before, b.pending_deltas);
        for (b.units.items) |u| {
            if (u.parent_id == 26) try t.expectEqual(@as(u32, 0), u.gate.superseded_by) else try t.expectEqual(@as(u32, 26), u.gate.superseded_by);
        }
        _ = &fail_hook;
    }
}

test "bank durable: precommit write failure is published=false while post-publication sync failure is published=true on both paths" {
    for ([_]bool{ true, false }) |journal| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try bankDir(&tmp);
        defer t.allocator.free(dir);
        var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
        const b = try safety.taught(t.allocator, dir, &mock, journal);
        defer b.deinit();
        try populateMany(b);
        if (journal) _ = try b.saveFull();
        try block(&tmp, if (journal) store.delta_file_name else store.file_name);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(t.allocator);
        var out: bank_mod.ForgetOutcome = .{};
        if (b.forgetDurableDetailed(26, t.allocator, &ids, &out, null)) |_| return error.TestUnexpectedResult else |_| {}
        try t.expect(!out.published);
        try t.expectEqual(@as(u32, 0), out.restored_total);
        try t.expectEqual(@as(usize, 0), ids.items.len);
        try t.expectEqual(@as(usize, 20), b.units.items.len);
        for (b.units.items) |u| {
            if (u.parent_id == 26) try t.expectEqual(@as(u32, 0), u.gate.superseded_by) else try t.expectEqual(@as(u32, 26), u.gate.superseded_by);
        }
        try unblock(&tmp, if (journal) store.delta_file_name else store.file_name);
        out = .{};
        try t.expectError(error.SyncFailed, b.forgetDurableDetailedWithSync(26, t.allocator, &ids, &out, null, failSync));
        try t.expect(out.published);
        try t.expectEqual(@as(u32, 1), out.removed);
        try t.expectEqual(@as(u32, 19), out.restored_total);
        try expectManyRestored(ids.items);
        try t.expectEqual(@as(usize, 19), b.units.items.len);
        for (b.units.items) |u| try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
        defer back.deinit();
        try t.expect(try back.loadIfPresent());
        try t.expectEqual(@as(usize, 19), back.units.items.len);
        for (back.units.items) |u| {
            try t.expect(u.parent_id >= 7 and u.parent_id <= 25);
            try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        }
    }
}

test "bank durable: a chain's revived parent is put back when a compacting write fails and after reopening" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try bankDir(&tmp);
    defer t.allocator.free(dir);
    var mock: safety.Mock = .{ .gpa = t.allocator, .arch = safety.Mock.spec };
    const b = try safety.taught(t.allocator, dir, &mock, false);
    defer b.deinit();
    const more = [_]u32{ 40, 41, 42, 43 };
    _ = try b.teachChunk(.{ .parent_id = 8, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    _ = try b.teachChunk(.{ .parent_id = 9, .body_ids = &more, .gate_ids = &more, .is_small_fact = true });
    try t.expectEqual(@as(u32, 1), b.supersedeParent(7, 8));
    try t.expectEqual(@as(u32, 1), b.supersedeParent(8, 9));
    try block(&tmp, store.file_name);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(t.allocator);
    var out: bank_mod.ForgetOutcome = .{};
    if (b.forgetDurableDetailed(9, t.allocator, &ids, &out, null)) |_| return error.TestUnexpectedResult else |_| {}
    try t.expect(!out.published);
    try t.expectEqual(@as(usize, 3), b.units.items.len);
    for (b.units.items) |u| if (u.parent_id == 8) try t.expectEqual(@as(u32, 9), u.gate.superseded_by);
    try unblock(&tmp, store.file_name);
    try b.forgetDurableDetailed(9, t.allocator, &ids, &out, null);
    try t.expect(out.published);
    try t.expectEqual(@as(u32, 1), out.removed);
    try t.expectEqual(@as(u32, 1), out.restored_total);
    try t.expectEqual(@as(u32, 8), ids.items[0]);
    try t.expectEqual(@as(usize, 2), b.units.items.len);
    for (b.units.items) |u| {
        if (u.parent_id == 8) try t.expectEqual(@as(u32, 0), u.gate.superseded_by);
        if (u.parent_id == 7) try t.expectEqual(@as(u32, 8), u.gate.superseded_by);
    }
    const back = try Bank.init(t.allocator, t.io, dir, mock.backend());
    defer back.deinit();
    try t.expect(try back.loadIfPresent());
    try t.expectEqual(@as(usize, 2), back.units.items.len);
    try back.forgetDurableDetailed(8, t.allocator, &ids, &out, null);
    try t.expectEqual(@as(u32, 7), ids.items[0]);
    try t.expectEqual(@as(usize, 1), back.units.items.len);
    try t.expectEqual(@as(u32, 0), back.units.items[0].gate.superseded_by);
}
