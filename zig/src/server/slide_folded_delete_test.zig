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

test "folded delete: a superseded fact returns to the graph when its superseding fact is deleted" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
    defer t.allocator.free(path);
    var p: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "The old access code is ORBIT-417.", "The new access code is ORBIT-418.");
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
        try t.expectEqual(@as(usize, 0), b.srv.slide.find(p.old).?.neurons.len);
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        try b.delete(p.new, "stale");
        try t.expectEqual(@as(u32, 1), b.script.forget_ops);
        try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "event: forgot") != null);
        const nf = b.srv.slide.find(p.new).?;
        try t.expect(nf.state == .deleted and nf.deleted > 0 and nf.neurons.len == 0 and std.mem.eql(u8, nf.message, "stale"));
        const of = b.srv.slide.find(p.old).?;
        try t.expectEqual(graph.State.learned, of.state);
        try t.expectEqual(@as(usize, 1), of.neurons.len);
        try t.expect(of.neurons[0].layer == 0 and of.neurons[0].neuron == @as(u16, @intCast(p.old & 0xffff)) and of.neurons[0].key == .reply);
        try t.expect(std.mem.indexOf(u8, of.message, "restored") != null);
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
    try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
    try t.expectEqual(@as(usize, 1), g.find(p.old).?.neurons.len);
}

test "folded delete: a restored fact can be pinned and then consolidated" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old access code is ORBIT-417.", "The new access code is ORBIT-418.");
    const other = learned(b.srv, "ordinary small fact one");
    b.script.restored_for = p.new;
    b.script.restored_ids[0] = p.old;
    b.script.restored_count = 1;
    try b.delete(p.new, "stale");
    const a = b.a();
    const pin_path = try std.fmt.allocPrint(a, "/v1/slide/facts/{d}/pin", .{p.old});
    var pin = try b.wire.conn(a, "POST", pin_path, "{\"pinned\":true}");
    @import("routes.zig").dispatch(b.srv, &pin, a);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "200 OK") != null);
    try t.expect(b.srv.slide.find(p.old).?.pinned);
    var unpin = try b.wire.conn(a, "POST", pin_path, "{\"pinned\":false}");
    @import("routes.zig").dispatch(b.srv, &unpin, a);
    try t.expect(!b.srv.slide.find(p.old).?.pinned);
    const body = "{\"compact_small_facts\":true,\"prune_superseded\":false,\"compact_policies\":false}";
    var con = try b.wire.conn(a, "POST", "/v1/slide/consolidate", body);
    slide_memory.consolidate(b.srv, &con, a);
    try t.expectEqual(@as(usize, 2), b.script.replacement_count);
    const replaced = b.script.published_replace_ids[0..b.script.replacement_count];
    try t.expect(std.mem.indexOfScalar(u32, replaced, p.old) != null);
    try t.expect(std.mem.indexOfScalar(u32, replaced, other) != null);
    try t.expect(std.mem.indexOfScalar(u32, replaced, p.new) == null);
}

test "folded delete: deleting one fact restores every parent it revived with a fresh marker" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const first = learned(b.srv, "first superseded fact");
    b.srv.slide.mark(first, .replaced);
    const second = learned(b.srv, "second superseded fact");
    b.srv.slide.mark(second, .replaced);
    const killer = learned(b.srv, "the fact that superseded both");
    b.script.restored_for = killer;
    b.script.restored_ids[0] = first;
    b.script.restored_ids[1] = second;
    b.script.restored_count = 2;
    try b.delete(killer, "stale");
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(killer).?.state);
    for ([_]u32{ first, second }) |id| {
        const f = b.srv.slide.find(id).?;
        try t.expectEqual(graph.State.learned, f.state);
        try t.expect(f.neurons.len == 1 and f.neurons[0].neuron == @as(u16, @intCast(id & 0xffff)) and f.neurons[0].layer == 0 and f.neurons[0].key == .reply);
    }
}

test "folded delete: a supersession chain revives one link at a time" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const a_id = try learn(b.srv, &b.script, "The code is ORBIT-417.", .{});
    b.script.conflict_id = a_id;
    const b_id = try learn(b.srv, &b.script, "The code is ORBIT-418.", .{ .is_update = true });
    b.script.conflict_id = b_id;
    const c_id = try learn(b.srv, &b.script, "The code is ORBIT-419.", .{ .is_update = true });
    b.script.conflict_id = 0;
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(a_id).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(b_id).?.state);
    b.script.restored_for = c_id;
    b.script.restored_ids[0] = b_id;
    b.script.restored_count = 1;
    try b.delete(c_id, "stale");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(b_id).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(a_id).?.state);
    b.script.restored_for = b_id;
    b.script.restored_ids[0] = a_id;
    try b.delete(b_id, "stale");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(a_id).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(b_id).?.state);
}

test "folded delete: both batch delete orders leave every selected fact deleted" {
    for ([_]bool{ true, false }) |new_first| {
        var b: Bench = .{};
        try b.start(null);
        defer b.stop();
        const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        const ids = if (new_first) [_]u32{ p.new, p.old } else [_]u32{ p.old, p.new };
        try b.deleteMany(&ids, "batch");
        try t.expectEqual(@as(u32, 2), b.script.forget_ops);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.old).?.state);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
    }
}

test "folded delete: a missing target still restores the parents its removal revived" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const old = learned(b.srv, "The old code is ORBIT-417.");
    b.srv.slide.mark(old, .replaced);
    b.script.restored_for = 42;
    b.script.restored_ids[0] = old;
    b.script.restored_count = 1;
    try b.delete(42, "missing");
    try t.expect(b.srv.slide.find(42) == null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(old).?.state);
    const ids = [_]u32{ 99, 42 };
    try b.deleteMany(&ids, "missing");
    try t.expect(b.srv.slide.find(99) == null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(old).?.state);
}

test "folded delete: a deliberately deleted fact is never resurrected by a later restore report" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
    b.script.restored_for = p.new;
    b.script.restored_ids[0] = p.old;
    b.script.restored_count = 1;
    b.script.always_restore = true;
    try b.delete(p.old, "explicit");
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.old).?.state);
    try b.delete(p.new, "stale");
    const of = b.srv.slide.find(p.old).?;
    try t.expectEqual(graph.State.deleted, of.state);
    try t.expectEqual(@as(usize, 0), of.neurons.len);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
}

test "folded delete: a failed durable forget leaves the graph untouched" {
    var b: Bench = .{};
    try b.start(null);
    defer b.stop();
    const p = try supersede(b.srv, &b.script, "The old code is ORBIT-417.", "The new code is ORBIT-418.");
    b.script.restored_for = p.new;
    b.script.restored_ids[0] = p.old;
    b.script.restored_count = 1;
    b.script.forget_error = "injected durable write failure";
    try b.delete(p.new, "stale");
    try t.expectEqual(@as(u32, 1), b.script.forget_ops);
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "injected durable write failure") != null);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
}

test "folded delete: a failed graph write rolls back, keeps a durable pending record, and retries after reopening both stores" {
    for ([_]graph.Graph.Fault{ .write, .rename }) |fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(dir);
        const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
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
            b.srv.slide.fault = fault;
            try b.delete(p.new, "stale");
            try t.expectEqual(@as(u32, 1), b.script.forget_ops);
            try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "\"deleted\": false") != null);
            try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
            try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
            {
                var g = graph.Graph.init(t.allocator, t.io, path);
                defer g.deinit();
                try t.expectEqual(graph.State.learned, g.find(p.new).?.state);
                try t.expectEqual(graph.State.replaced, g.find(p.old).?.state);
            }
            try tmp.dir.access(t.io, "graph.json.restore-pending", .{});
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const pending = try recovery.load(arena.allocator(), t.io, path);
            try t.expectEqual(@as(usize, 1), pending.items.len);
            try t.expectEqual(p.new, pending.items[0].target);
            try t.expectEqual(@as(usize, 1), pending.items[0].restored.len);
            try t.expectEqual(p.old, pending.items[0].restored[0].id);
        }
        // reopen both stores: graph from disk, bank state as persisted by the committed memory forget
        var b2: Bench = .{};
        try b2.start(path);
        defer b2.stop();
        b2.script.bankAdd(p.old, 1, 1);
        try b2.delete(p.new, "stale");
        try t.expect(std.mem.indexOf(u8, b2.wire.capture.bytes.items, "\"deleted\": true") != null);
        try t.expectEqual(graph.State.deleted, b2.srv.slide.find(p.new).?.state);
        try t.expectEqual(graph.State.learned, b2.srv.slide.find(p.old).?.state);
        try t.expectEqual(@as(usize, 1), b2.srv.slide.find(p.old).?.neurons.len);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
        {
            var g = graph.Graph.init(t.allocator, t.io, path);
            defer g.deinit();
            try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
            try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
            try t.expectEqual(@as(usize, 1), g.find(p.old).?.neurons.len);
        }
    }
}

test "folded delete: pending recovery restores only bank parents still present, fully active and replaced" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const full = learned(b.srv, "superseded and still fully active in the bank");
    b.srv.slide.mark(full, .replaced);
    const missing = learned(b.srv, "superseded and now missing from the bank");
    b.srv.slide.mark(missing, .replaced);
    const partial = learned(b.srv, "superseded and not fully active in the bank");
    b.srv.slide.mark(partial, .replaced);
    const deleted = learned(b.srv, "superseded and then deleted on purpose");
    b.srv.slide.mark(deleted, .deleted);
    const killer = learned(b.srv, "the fact superseding the four");
    b.script.restored_for = killer;
    for ([_]u32{ full, missing, partial, deleted }, 0..) |id, i| {
        b.script.restored_ids[i] = id;
    }
    b.script.restored_count = 4;
    b.script.bankAdd(full, 1, 1);
    b.script.bankAdd(missing, 1, 1);
    b.script.bankAdd(partial, 2, 1);
    b.script.bankAdd(deleted, 1, 1);
    b.script.bankAdd(killer, 1, 1);
    b.srv.slide.fault = .write;
    try b.delete(killer, "stale");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(killer).?.state);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const pending = try recovery.load(arena.allocator(), t.io, path);
    try t.expectEqual(@as(usize, 1), pending.items.len);
    try t.expectEqual(@as(usize, 4), pending.items[0].restored.len);
    // the fake bank reflects the committed forget: killer is gone; make a parent missing and another partial
    b.script.bankRemove(missing);
    b.script.bankAdd(partial, 2, 1);
    b.srv.slide.fault = .none;
    try b.delete(killer, "stale");
    try t.expect(std.mem.indexOf(u8, b.wire.capture.bytes.items, "\"deleted\": true") != null);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(killer).?.state);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(full).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(missing).?.state);
    try t.expectEqual(graph.State.replaced, b.srv.slide.find(partial).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(deleted).?.state);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    {
        var g = graph.Graph.init(t.allocator, t.io, path);
        defer g.deinit();
        try t.expectEqual(graph.State.learned, g.find(full).?.state);
        try t.expectEqual(graph.State.replaced, g.find(missing).?.state);
        try t.expectEqual(graph.State.replaced, g.find(partial).?.state);
        try t.expectEqual(graph.State.deleted, g.find(deleted).?.state);
    }
}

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
            try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
        }
    }
}

test "folded delete: post-publication sync failure reports deleted=false, updates the graph, and clears pending" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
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
        const bytes = b.wire.capture.bytes.items;
        try t.expect(std.mem.indexOf(u8, bytes, "event: forgot") != null);
        try t.expect(std.mem.indexOf(u8, bytes, "\"deleted\": false") != null);
        try t.expect(std.mem.indexOf(u8, bytes, "injected post-publication sync failure") != null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    {
        var g = graph.Graph.init(t.allocator, t.io, path);
        defer g.deinit();
        try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
        try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
    }
    // reopen the graph in a fresh server and verify a later delete still works without pending records
    var b2: Bench = .{};
    try b2.start(path);
    defer b2.stop();
    const victim = learned(b2.srv, "another fact after restart");
    b2.script.restored_for = 0;
    try b2.delete(victim, "after restart");
    try t.expect(std.mem.indexOf(u8, b2.wire.capture.bytes.items, "\"deleted\": true") != null);
    try t.expectEqual(graph.State.deleted, b2.srv.slide.find(victim).?.state);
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
