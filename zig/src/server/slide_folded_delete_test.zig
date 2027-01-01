//! Folded deletion keeps graph recovery durable, request-owned and honest about each fact.
const std = @import("std");
const graph = @import("slide_graph.zig");
const recovery = @import("slide_graph_recovery.zig");
const slide_memory = @import("slide_memory.zig");
const support = @import("slide_delete_test_support.zig");
const Bench = support.Bench;
const Pair = support.Pair;
const learn = support.learn;
const learned = support.learned;
const supersede = support.supersede;
const t = std.testing;

test "folded delete: a stale pending record never deletes a new fact or revives the old one" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
    const victim = learned(b.srv, "an unrelated fact to delete");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const facts = try b.srv.slide.snapshot(arena.allocator());
    const old_fp = recovery.fingerprintFor(facts, p.old);
    try recovery.append(arena.allocator(), t.io, path, .{
        .target = p.new,
        .target_fp = .{}, // absent at the time of the older forget
        .restored = try arena.allocator().dupe(recovery.RestoredRef, &.{.{ .id = p.old, .fp = old_fp }}),
        .reason = "older stale record",
    });
    try b.delete(victim, "cleanup");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(victim).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
}

test "folded delete: 19 restored parents survive a single delete and a batch delete, with exact responses" {
    for ([_]bool{ false, true }) |batch| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(dir);
        const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
        defer t.allocator.free(path);
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        var old: [19]u32 = undefined;
        for (&old, 0..) |*id, i| {
            const text = try std.fmt.allocPrint(t.allocator, "superseded fact number {d}", .{i});
            defer t.allocator.free(text);
            id.* = learned(b.srv, text);
            b.srv.slide.mark(id.*, .replaced);
        }
        const killer = learned(b.srv, "the fact that superseded all nineteen");
        const extra = learned(b.srv, "an extra batch member");
        b.script.restored_for = killer;
        for (old, 0..) |id, i| b.script.restored_ids[i] = id;
        b.script.restored_count = old.len;
        for (old) |id| b.script.bankAdd(id, 1, 0);
        b.script.bankAdd(killer, 1, 1);
        b.script.bankAdd(extra, 1, 1);
        if (batch) {
            const ids = [_]u32{ killer, extra };
            try b.deleteMany(&ids, "batch");
        } else {
            try b.delete(killer, "single");
        }
        try t.expectEqual(@as(u32, if (batch) 2 else 1), b.script.forget_ops);
        const bytes = b.wire.capture.bytes.items;
        try t.expect(std.mem.indexOf(u8, bytes, "event: forgot") != null);
        try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": true") != null);
        try t.expect(std.mem.indexOf(u8, bytes, "\"state\": \"deleted\"") != null);
        try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": false") == null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(killer).?.state);
        if (batch) try t.expectEqual(graph.State.deleted, b.srv.slide.find(extra).?.state);
        for (old) |id| {
            const f = b.srv.slide.find(id).?;
            try t.expectEqual(graph.State.learned, f.state);
            try t.expectEqual(@as(usize, 1), f.neurons.len);
        }
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
        {
            var g = graph.Graph.init(t.allocator, t.io, path);
            defer g.deinit();
            try t.expectEqual(graph.State.deleted, g.find(killer).?.state);
            for (old) |id| {
                try t.expectEqual(graph.State.learned, g.find(id).?.state);
                try t.expectEqual(@as(usize, 1), g.find(id).?.neurons.len);
            }
        }
    }
}

test "folded delete: id zero is refused before SSE and before any engine op, single and batch" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const victim = learned(b.srv, "a fact that would otherwise be deleted");
    var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/fact/0", "");
    @import("slide_forget.zig").route(b.srv, &c, b.a(), "0");
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "400") != null);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "event: forgot") == null);
    try t.expectEqual(@as(u32, 0), b.script.ops);
    b.wire.capture.bytes.clearRetainingCapacity();
    var batch_conn = try b.wire.conn(b.a(), "DELETE", "/v1/slide/facts", "{\"ids\":[0]}");
    @import("slide_forget_many.zig").route(b.srv, &batch_conn, b.a());
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "400") != null);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "event: forgot") == null);
    try t.expectEqual(@as(u32, 0), b.script.ops);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(victim).?.state);
}

test "folded delete: inconsistent or zero revived reports are deleted=false and leave the graph unchanged" {
    for ([_]u8{ 1, 2, 3 }) |kind| {
        for ([_]bool{ false, true }) |batch| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
            defer t.allocator.free(dir);
            const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
            defer t.allocator.free(path);
            var b: Bench = .{};
            try b.start(path);
            defer b.stop();
            const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
            b.script.restored_for = p.new;
            b.script.restored_ids[0] = if (kind == 2) 0 else p.old;
            b.script.restored_count = 1;
            b.script.inconsistent_kind = kind;
            b.script.bankAdd(p.old, 1, 1);
            b.script.bankAdd(p.new, 1, 1);
            if (batch) {
                const ids = [_]u32{p.new};
                try b.deleteMany(&ids, "inconsistent");
            } else {
                try b.delete(p.new, "inconsistent");
            }
            const bytes = b.wire.capture.bytes.items;
            try t.expect(std.mem.indexOf(u8, bytes, "event: forgot") != null);
            try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": false") != null);
            try t.expect(std.mem.indexOf(u8, bytes, "inconsistent") != null);
            try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": true") == null);
            try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
            try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
            try tmp.dir.access(t.io, "graph.json.restore-pending", .{});
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const pending = try recovery.load(arena.allocator(), t.io, path);
            try t.expectEqual(@as(usize, 1), pending.items.len);
            try t.expectEqual(p.new, pending.items[0].target);
        }
    }
}

test "folded delete: post-publication bank sync failure preserves the graph and pending evidence until durable" {
    for ([_]bool{ false, true }) |rolled_back| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const path = try support.tempGraphPath(&tmp);
        defer t.allocator.free(path);
        var p: Pair = undefined;
        {
            var b: Bench = .{};
            try b.start(path);
            defer b.stop();
            p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
            b.script.restored_for = p.new;
            b.script.restored_ids[0] = p.old;
            b.script.restored_count = 1;
            b.script.bankAdd(p.old, 1, 0);
            b.script.bankAdd(p.new, 1, 1);
            b.script.forget_published_error = "injected post-publication sync failure";
            try b.delete(p.new, "stale");
            const ev = try support.requireForgot(&b, p.new);
            try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": false") != null);
            try t.expect(std.mem.indexOf(u8, ev, "injected post-publication sync failure") != null);
            try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
            try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
            const pending = try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", b.a(), .limited(recovery.max_bytes));
            b.wire.capture.bytes.clearRetainingCapacity();
            b.script.bank_sync_error = "bank sync still failing";
            try b.deleteMany(&.{p.new}, "retry");
            const retry = try support.requireForgot(&b, p.new);
            try t.expect(std.mem.indexOf(u8, retry, "\"deleted\": false") != null);
            try t.expect(std.mem.indexOf(u8, retry, "bank sync still failing") != null);
            try t.expectEqual(@as(u32, 1), b.script.forget_ops);
            try t.expectEqualStrings(pending, try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", b.a(), .limited(recovery.max_bytes)));
        }
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
        b.script.bankAdd(p.old, 1, if (rolled_back) 0 else 1);
        if (rolled_back) b.script.bankAdd(p.new, 1, 1);
        const victim = learned(b.srv, "another fact after restart");
        b.script.bankAdd(victim, 1, 1);
        try b.delete(victim, "after restart");
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(victim).?.state);
        try t.expectEqual(if (rolled_back) graph.State.learned else graph.State.deleted, b.srv.slide.find(p.new).?.state);
        try t.expectEqual(if (rolled_back) graph.State.replaced else graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
}

// batch mixed outcome is covered below.
test "folded delete: batch reports each selected id accurately when one durable forget fails" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const bad = learned(b.srv, "the batch member whose forget fails");
    const good = learned(b.srv, "the batch member whose forget succeeds");
    b.script.forget_error = "injected durable write failure";
    b.script.forget_error_parent = bad;
    const ids = [_]u32{ bad, good };
    try b.deleteMany(&ids, "batch mixed");
    try t.expectEqual(@as(u32, 2), b.script.forget_ops);
    const bytes = b.wire.capture.bytes.items;
    try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": false") != null);
    try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": true") != null);
    try t.expect(std.mem.indexOf(u8, bytes, "injected durable write failure") != null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(bad).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(good).?.state);
}

test "folded delete: a reopened middle target reconciles through the bank and restores its parent" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var a_id: u32 = 0;
    var b_id: u32 = 0;
    var c_id: u32 = 0;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        a_id = try learn(b.srv, &b.script, "The chain code is ORBIT-417.", .{});
        b.script.conflict_id = a_id;
        b_id = try learn(b.srv, &b.script, "The chain code is ORBIT-418.", .{ .is_update = true });
        b.script.conflict_id = b_id;
        c_id = try learn(b.srv, &b.script, "The chain code is ORBIT-419.", .{ .is_update = true });
        b.script.conflict_id = 0;
        b.script.restored_for = b_id;
        b.script.restored_ids[0] = a_id;
        b.script.restored_count = 1;
        b.script.bankAdd(a_id, 2, 0);
        b.script.bankAdd(b_id, 2, 1);
        b.script.bankAdd(c_id, 2, 1);
        b.srv.slide.fault = .write;
        try b.delete(b_id, "middle");
        const ev = try support.requireForgot(&b, b_id);
        try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": false") != null);
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(b_id).?.state);
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(a_id).?.state);
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const pending = try recovery.load(arena.allocator(), t.io, path);
        try t.expectEqual(@as(usize, 1), pending.items.len);
        try t.expect(recovery.matches(recovery.find(try b.srv.slide.snapshot(arena.allocator()), b_id), pending.items[0].target_fp));
        try t.expectEqual(graph.State.replaced, pending.items[0].target_state.?);
    }
    {
        var b2: Bench = .{};
        try b2.start(path);
        defer b2.stop();
        b2.script.bankAdd(a_id, 2, 2);
        b2.script.bankAdd(c_id, 2, 2);
        try b2.delete(b_id, "middle");
        const ev = try support.requireForgot(&b2, b_id);
        try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": true") != null);
        try t.expectEqual(graph.State.deleted, b2.srv.slide.find(b_id).?.state);
        try t.expectEqual(graph.State.learned, b2.srv.slide.find(a_id).?.state);
        try t.expectEqual(graph.State.learned, b2.srv.slide.find(c_id).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.deleted, g.find(b_id).?.state);
    try t.expectEqual(graph.State.learned, g.find(a_id).?.state);
    try t.expectEqual(graph.State.learned, g.find(c_id).?.state);
}

test "folded delete: recovery restores an older parent without erasing a newer replacement" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The newer code is ORBIT-418.");
    b.script.restored_for = p.new;
    b.script.restored_ids[0] = p.old;
    b.script.restored_count = 1;
    b.script.bankAdd(p.old, 1, 0);
    b.script.bankAdd(p.new, 1, 1);
    b.srv.slide.fault = .write;
    try b.delete(p.new, "failed before replacement");
    b.srv.slide.fault = .none;
    const newer = try learn(b.srv, &b.script, "The newest code is ORBIT-419.", .{ .replace_id = p.new });
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(newer).?.state);
    const victim = learned(b.srv, "an unrelated fact to clean up");
    b.script.bankAdd(victim, 1, 1);
    try b.delete(victim, "cleanup");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(newer).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(victim).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
}

test "folded delete: duplicate batch ids are refused before recovery or mutation and keep pending evidence" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
    b.script.restored_for = p.new;
    b.script.restored_ids[0] = p.old;
    b.script.restored_count = 1;
    b.script.bankAdd(p.old, 1, 0);
    b.script.bankAdd(p.new, 1, 1);
    b.srv.slide.fault = .write;
    try b.delete(p.new, "first");
    b.wire.capture.bytes.clearRetainingCapacity();
    const ops = b.script.ops;
    const body = try std.fmt.allocPrint(b.a(), "{{\"ids\":[{d},{d}]}}", .{ p.new, p.new });
    try b.routeDeleteMany(body);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "400") != null);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "event: forgot") == null);
    try t.expectEqual(ops, b.script.ops);
    try t.expectEqual(@as(u32, 1), b.script.forget_ops);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const pending = try recovery.load(arena.allocator(), t.io, path);
    try t.expectEqual(@as(usize, 1), pending.items.len);
    try t.expectEqual(p.new, pending.items[0].target);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
    b.srv.slide.fault = .none;
    try b.delete(p.new, "retry");
    const ev = try support.requireForgot(&b, p.new);
    try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": true") != null);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
}

test "folded delete: batch reports the current locked state after an earlier item restores the target" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var p: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "The old batch code is ORBIT-417.", "The new batch code is ORBIT-418.");
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.script.bankAdd(p.old, 1, 0);
        b.script.bankAdd(p.new, 1, 1);
        b.script.forget_error = "IsDir";
        b.script.forget_error_parent = p.old;
        const ids = [_]u32{ p.new, p.old };
        try b.deleteMany(&ids, "batch state");
        try t.expectEqual(@as(u32, 2), b.script.forget_ops);
        const ev_new = try support.requireForgot(&b, p.new);
        try t.expect(std.mem.indexOf(u8, ev_new, "\"deleted\": true") != null);
        try t.expect(std.mem.indexOf(u8, ev_new, "\"state\": \"deleted\"") != null);
        const ev_old = try support.requireForgot(&b, p.old);
        try t.expect(std.mem.indexOf(u8, ev_old, "\"deleted\": false") != null);
        try t.expect(std.mem.indexOf(u8, ev_old, "\"state\": \"learned\"") != null);
        try t.expect(std.mem.indexOf(u8, ev_old, "IsDir") != null);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        const bank_old = b.script.bankIndex(p.old).?;
        try t.expectEqual(@as(u32, 1), b.script.bank_units[bank_old]);
        try t.expectEqual(@as(u32, 1), b.script.bank_active[bank_old]);
        try t.expect(b.script.bankIndex(p.new) == null);
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
    try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
}

test "folded delete: mixed recovery settles one id without giving it another id's graph rename error" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var first: Pair = undefined;
    var second: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        first = try supersede(b.srv, &b.script, "First old code ORBIT-417.", "First new code ORBIT-418.");
        second = try supersede(b.srv, &b.script, "Second old code ORBIT-519.", "Second new code ORBIT-520.");
        for ([_]Pair{ first, second }) |p| try support.appendPending(a, path, b.srv, p);
        const pending = try recovery.load(a, t.io, path);
        try t.expectEqual(@as(usize, 2), pending.items.len);
        try t.expectEqual(first.new, pending.items[0].target);
        try t.expectEqual(second.new, pending.items[1].target);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(first.new).?.state);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(second.new).?.state);
    }
    {
        var b2: Bench = .{};
        try b2.start(path);
        defer b2.stop();
        b2.script.bankAdd(first.old, 1, 1);
        b2.script.bankAdd(second.old, 1, 1);
        b2.srv.slide.fault = .rename;
        const ids = [_]u32{ first.new, second.new };
        try b2.deleteMany(&ids, "recover both");
        const ev_first = try support.requireForgot(&b2, first.new);
        try t.expect(std.mem.indexOf(u8, ev_first, "\"deleted\": false") != null);
        try t.expect(std.mem.indexOf(u8, ev_first, "GraphRename") != null);
        try t.expect(std.mem.indexOf(u8, ev_first, "\"state\": \"learned\"") != null);
        const ev_second = try support.requireForgot(&b2, second.new);
        try t.expect(std.mem.indexOf(u8, ev_second, "\"deleted\": true") != null);
        try t.expect(std.mem.indexOf(u8, ev_second, "\"state\": \"deleted\"") != null);
        try t.expect(std.mem.indexOf(u8, ev_second, "GraphRename") == null);
        try t.expect(std.mem.indexOf(u8, ev_second, "completed pending graph recovery") != null);
        try t.expectEqual(graph.State.learned, b2.srv.slide.find(first.new).?.state);
        try t.expectEqual(graph.State.replaced, b2.srv.slide.find(first.old).?.state);
        try t.expectEqual(graph.State.deleted, b2.srv.slide.find(second.new).?.state);
        try t.expectEqual(graph.State.learned, b2.srv.slide.find(second.old).?.state);
        const pending = try recovery.load(a, t.io, path);
        try t.expectEqual(@as(usize, 1), pending.items.len);
        try t.expectEqual(first.new, pending.items[0].target);
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.learned, g.find(second.old).?.state);
    try t.expectEqual(graph.State.deleted, g.find(second.new).?.state);
}

test "folded delete: recovery refuses data over the 16 MiB reader limit before any irreversible change" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const victim = learned(b.srv, "a fact whose delete reason is oversized");
    b.script.bankAdd(victim, 1, 1);
    const huge = try t.allocator.alloc(u8, recovery.max_bytes);
    defer t.allocator.free(huge);
    @memset(huge, 'x');
    try b.delete(victim, huge);
    const ev = try support.requireForgot(&b, victim);
    try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": false") != null);
    try t.expect(std.mem.indexOf(u8, ev, "RecoveryTooLarge") != null);
    try t.expect(std.mem.indexOf(u8, ev, "\"state\": \"learned\"") != null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(victim).?.state);
    const bi = b.script.bankIndex(victim).?;
    try t.expectEqual(@as(u32, 1), b.script.bank_units[bi]);
    try t.expectEqual(@as(u32, 1), b.script.bank_active[bi]);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try recovery.append(a, t.io, path, .{ .target = 77, .reason = "keep" });
    const before = try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", a, .limited(1 << 20));
    try t.expectError(error.RecoveryTooLarge, recovery.append(a, t.io, path, .{ .target = 78, .reason = huge }));
    const after = try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", a, .limited(1 << 20));
    try t.expectEqualStrings(before, after);
    const pending = try recovery.load(a, t.io, path);
    try t.expectEqual(@as(usize, 1), pending.items.len);
    try t.expectEqual(@as(u32, 77), pending.items[0].target);
    try t.expectEqualStrings("keep", pending.items[0].reason);
}

test "folded delete: unavailable path graphs keep pending evidence for direct and unrelated retries" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try support.unavailableCase(&tmp, a);
    defer t.allocator.free(c.path);
    for ([_][]const u8{ "usage_invalid", "busy", "lease" }) |mode| {
        const bad = std.mem.eql(u8, mode, "usage_invalid");
        try tmp.dir.writeFile(t.io, .{ .sub_path = "graph.json", .data = if (bad) "{bad" else c.valid_graph });
        var b: Bench = .{};
        try b.start(c.path);
        defer b.stop();
        const saved = b.srv.slide.lease;
        defer b.srv.slide.lease = saved;
        if (bad) try t.expect(b.srv.slide.usage_invalid) else if (std.mem.eql(u8, mode, "busy")) b.srv.slide.busy = true else b.srv.slide.lease = null;
        b.script.bankAdd(c.old, 1, 0);
        b.script.bankAdd(c.victim, 1, 1);
        try support.expectBlockedRetry(&tmp, a, &b, c, c.new, mode);
        try support.expectBlockedRetry(&tmp, a, &b, c, c.victim, mode);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "graph.json", .data = c.valid_graph });
    {
        var b: Bench = .{};
        try b.start(c.path);
        defer b.stop();
        b.script.bankAdd(c.old, 1, 1);
        try b.delete(c.new, "valid retry");
        const ev = try support.requireForgot(&b, c.new);
        try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": true") != null and std.mem.indexOf(u8, ev, "completed pending graph recovery") != null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(c.new).?.state);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(c.old).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    var g = graph.Graph.init(t.allocator, t.io, c.path);
    defer g.deinit();
    try t.expectEqual(graph.State.deleted, g.find(c.new).?.state);
}

test "folded delete: pending and graph directory sync failures retain recoverable evidence" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    defer recovery.test_sync_fault = .none;
    const first = learned(b.srv, "the fact whose pending directory sync fails");
    b.script.bankAdd(first, 1, 1);
    recovery.test_sync_fault = .pending;
    try b.delete(first, "sync pending");
    const ev_first = try support.requireForgot(&b, first);
    try t.expect(std.mem.indexOf(u8, ev_first, "\"deleted\": false") != null);
    try t.expect(std.mem.indexOf(u8, ev_first, "DirectorySyncFailed") != null);
    try t.expect(std.mem.indexOf(u8, ev_first, "\"state\": \"learned\"") != null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(first).?.state);
    const first_bank = b.script.bankIndex(first).?;
    try t.expectEqual(@as(u32, 1), b.script.bank_units[first_bank]);
    try t.expectEqual(@as(u32, 1), b.script.bank_active[first_bank]);
    {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const pending = try recovery.load(arena.allocator(), t.io, path);
        try t.expectEqual(@as(usize, 1), pending.items.len);
        try t.expectEqual(first, pending.items[0].target);
    }
    recovery.test_sync_fault = .none;
    b.wire.capture.bytes.clearRetainingCapacity();
    try b.delete(first, "retry pending sync");
    try t.expect(std.mem.indexOf(u8, try support.requireForgot(&b, first), "\"deleted\": true") != null);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(first).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    const second = learned(b.srv, "the fact whose graph directory sync fails");
    b.script.bankAdd(second, 1, 1);
    recovery.test_sync_fault = .graph;
    try b.delete(second, "sync graph");
    const ev_second = try support.requireForgot(&b, second);
    try t.expect(std.mem.indexOf(u8, ev_second, "\"deleted\": false") != null);
    try t.expect(std.mem.indexOf(u8, ev_second, "directory could not be synced") != null);
    try t.expect(std.mem.indexOf(u8, ev_second, "\"state\": \"deleted\"") != null);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(second).?.state);
    try t.expect(b.script.bankIndex(second) == null);
    {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const pending = try recovery.load(arena.allocator(), t.io, path);
        try t.expectEqual(@as(usize, 1), pending.items.len);
        try t.expectEqual(second, pending.items[0].target);
    }
    recovery.test_sync_fault = .none;
    b.wire.capture.bytes.clearRetainingCapacity();
    try b.delete(second, "retry graph sync");
    try t.expect(std.mem.indexOf(u8, try support.requireForgot(&b, second), "\"deleted\": true") != null);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(second).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
}
