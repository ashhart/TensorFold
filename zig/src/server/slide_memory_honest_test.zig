//! Folded memory's lessons report what was done: stored and compiled, never a recall check that did not run.
const std = @import("std");
const api = @import("engine_api");
const slide_memory = @import("slide_memory.zig");
const graph = @import("slide_graph.zig");
const Server = @import("server.zig").Server;
const TestText = @import("stream_preflight_test.zig").TestText;
const support = @import("slide_delete_test_support.zig");
const Script = support.Script;
const foldedServer = support.foldedServer;
const foldedAt = support.foldedAt;
const Bench = support.Bench;
const Pair = support.Pair;
const Capture = support.Capture;
const learn = support.learn;
const learned = support.learned;
const supersede = support.supersede;
const recovery = @import("slide_graph_recovery.zig");
const t = std.testing;

test "folded memory: a saved lesson records no recall verdict, because no recall check ran" {
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1)); // no model-written cues: no generation
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    var script: Script = .{};
    var text: TestText = .{};
    var srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const id = slide_memory.learnBackground(srv, "The fictional observatory access code is ORBIT-417.", "chat", .{}) orelse return error.TestUnexpectedResult;
    try t.expect(script.ops > 0);
    const f = srv.slide.find(id) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u32, 0), f.checks);
    try t.expect(f.recalled == null);
}

test "Learning persistence: a lesson's chunks are taught unseen and committed in one publish-and-save" {
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    var script: Script = .{};
    var text: TestText = .{};
    var srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const id = slide_memory.learnBackground(srv, "The fictional observatory access code is ORBIT-417.", "chat", .{}) orelse return error.TestUnexpectedResult;
    try t.expectEqual(id, script.published_parent.?);
    try t.expectEqual(@as(usize, 0), script.replacement_count);
    try t.expectEqual(@as(?u32, null), script.published_supersede);
    try t.expectEqual(@as(u32, 0), script.unstaged_teach); // nothing a request could route against before the publish
    var last_teach: ?usize = null;
    var publish: ?usize = null;
    var save_count: usize = 0;
    for (script.tags[0..@min(script.ops, script.tags.len)], 0..) |tag, i| switch (tag) {
        .teach_chunk => last_teach = i,
        .publish_parent => {
            try t.expect(publish == null);
            publish = i;
        },
        .save => save_count += 1,
        else => {},
    };
    try t.expect(last_teach.? < publish.?);
    try t.expectEqual(@as(usize, 0), save_count); // publish_parent includes durable commit and any tombstones
}

test "Learning persistence: an atomic publish failure does not issue compensating live or durable writes" {
    const FailPublish = struct {
        ops: u32 = 0,
        tags: [32]std.meta.Tag(api.MemoryOp) = undefined,
        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined, .memory_op = op } };
        }
        fn info(_: *anyopaque) api.Info {
            return .{ .context_window = 4096 };
        }
        fn op(ctx: *anyopaque, o: *const api.MemoryOp) api.MemoryResult {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (s.ops < s.tags.len) s.tags[s.ops] = std.meta.activeTag(o.*);
            s.ops += 1;
            if (o.* == .publish_parent) return .{ .err = "injected pre-commit failure" };
            return .{ .units = 1, .affected = 1 };
        }
    };
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    var script: FailPublish = .{};
    var text: TestText = .{};
    var srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    try t.expect(slide_memory.learnBackground(srv, "The fictional observatory access code is ORBIT-417.", "chat", .{}) == null);
    var publishes: usize = 0;
    var compensating_ops: usize = 0;
    for (script.tags[0..@min(script.ops, script.tags.len)]) |tag| switch (tag) {
        .publish_parent => publishes += 1,
        .save, .forget_parent, .supersede_parent => compensating_ops += 1,
        else => {},
    };
    try t.expectEqual(@as(usize, 1), publishes);
    try t.expectEqual(@as(usize, 0), compensating_ops);
}

test "fact usage: folded deletion refuses pins before any single or batch engine mutation" {
    var script: Script = .{};
    var text: TestText = .{};
    const srv = try foldedServer(&script, &text);
    defer srv.deinit();
    const single = learned(srv, "pinned single");
    const first = learned(srv, "unpinned batch member");
    const second = learned(srv, "pinned batch member");
    try srv.slide.pin(single, true);
    try srv.slide.pin(second, true);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var capture: Capture = .{};
    defer capture.bytes.deinit(t.allocator);
    var conn: @import("http_conn.zig").Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = &.{},
        .end = 0,
        .gpa = a,
        .method = "DELETE",
        .path = "/v1/slide/fact",
        .version = "HTTP/1.1",
        .headers = &.{},
        .write_hooks = .{ .ctx = &capture, .write = Capture.write },
    };
    slide_memory.forgetOne(srv, &conn, a, single, "test");
    try t.expectEqual(@as(u32, 0), script.ops);
    try t.expect(srv.slide.find(single).?.state == .learned);
    slide_memory.forgetMany(srv, &conn, a, &.{ first, second }, "test");
    try t.expectEqual(@as(u32, 0), script.ops);
    try t.expect(srv.slide.find(first).?.state == .learned);
    try t.expect(srv.slide.find(second).?.state == .learned);
}

test "fact usage: folded explicit replacement refuses a pinned target before teaching" {
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    var script: Script = .{};
    var text: TestText = .{};
    const srv = try foldedServer(&script, &text);
    defer srv.deinit();
    const old = learned(srv, "The old access code is ORBIT-417.");
    try srv.slide.pin(old, true);
    try t.expect(slide_memory.learnBackground(srv, "The new access code is ORBIT-418.", "chat", .{
        .replace_id = old,
    }) == null);
    try t.expectEqual(@as(u32, 0), script.ops);
    try t.expect(srv.slide.find(old).?.state == .learned);
}

test "fact usage: folded automatic revision does not supersede a pinned conflict" {
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    var script: Script = .{};
    var text: TestText = .{};
    const srv = try foldedServer(&script, &text);
    defer srv.deinit();
    const old = learned(srv, "The old access code is ORBIT-417.");
    try srv.slide.pin(old, true);
    script.conflict_id = old;
    const id = slide_memory.learnBackground(srv, "The new access code is ORBIT-418.", "chat", .{
        .is_update = true,
    }) orelse return error.TestUnexpectedResult;
    try t.expect(id != old);
    try t.expectEqual(@as(?u32, null), script.published_supersede);
    try t.expect(srv.slide.find(old).?.state == .learned);
}

test "fact usage: folded consolidation excludes pinned facts and their text" {
    var script: Script = .{};
    var text: TestText = .{};
    const srv = try foldedServer(&script, &text);
    defer srv.deinit();
    const pinned = learned(srv, "PINNED-SECRET-417");
    const first = learned(srv, "ordinary small fact one");
    const second = learned(srv, "ordinary small fact two");
    try srv.slide.pin(pinned, true);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = "{\"compact_small_facts\":true,\"prune_superseded\":false,\"compact_policies\":false}";
    var capture: Capture = .{};
    defer capture.bytes.deinit(t.allocator);
    var headers = [_]@import("http_conn.zig").Header{.{
        .name = "Content-Length",
        .value = try std.fmt.allocPrint(a, "{d}", .{body.len}),
    }};
    var conn: @import("http_conn.zig").Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = a,
        .method = "POST",
        .path = "/v1/slide/consolidate",
        .version = "HTTP/1.1",
        .headers = &headers,
        .write_hooks = .{ .ctx = &capture, .write = Capture.write },
    };
    slide_memory.consolidate(srv, &conn, a);
    try t.expectEqual(@as(usize, 2), script.replacement_count);
    try t.expect(std.mem.indexOfScalar(u32, script.published_replace_ids[0..script.replacement_count], pinned) == null);
    try t.expect(std.mem.indexOfScalar(u32, script.published_replace_ids[0..script.replacement_count], first) != null);
    try t.expect(std.mem.indexOfScalar(u32, script.published_replace_ids[0..script.replacement_count], second) != null);
    var gate_text: [1024]u8 = undefined;
    for (script.gate_ids[0..script.gate_len], gate_text[0..script.gate_len]) |id, *byte| byte.* = @intCast(id);
    try t.expect(std.mem.indexOf(u8, gate_text[0..script.gate_len], "PINNED-SECRET-417") == null);
    try t.expect(srv.slide.find(pinned).?.state == .learned);
}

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

test "folded delete: legacy pending records without target_state still reconcile a replaced middle target" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const old = try learn(b.srv, &b.script, "Legacy old code ORBIT-417.", .{});
    b.script.conflict_id = old;
    const middle = try learn(b.srv, &b.script, "Legacy middle code ORBIT-418.", .{ .is_update = true });
    b.script.conflict_id = middle;
    const newest = try learn(b.srv, &b.script, "Legacy newest code ORBIT-419.", .{ .is_update = true });
    b.script.conflict_id = 0;
    const victim = learned(b.srv, "legacy unrelated cleanup fact");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const facts = try b.srv.slide.snapshot(alloc);
    try recovery.append(alloc, t.io, path, .{
        .target = middle,
        .target_fp = recovery.fingerprintFor(facts, middle),
        .restored = try alloc.dupe(recovery.RestoredRef, &.{.{ .id = old, .fp = recovery.fingerprintFor(facts, old) }}),
        .reason = "legacy pending",
    });
    try t.expectEqual(@as(?graph.State, null), (try recovery.load(alloc, t.io, path)).items[0].target_state);
    b.script.bankAdd(old, 1, 1);
    try b.delete(victim, "cleanup");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(old).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(middle).?.state);
    try t.expectEqual(graph.State.learned, b.srv.slide.find(newest).?.state);
    try t.expectEqual(graph.State.deleted, b.srv.slide.find(victim).?.state);
}

test "folded delete: pin checks preserve a live fact whose identity changed" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try support.tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var b: Bench = .{};
    try b.start(path);
    defer b.stop();
    const live = learned(b.srv, "live fact after identity change");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const facts = try b.srv.slide.snapshot(a);
    var changed = recovery.fingerprintFor(facts, live);
    changed.hash ^= 1;
    try recovery.append(a, t.io, path, .{ .target = live, .target_fp = changed, .reason = "old identity" });
    const allowed = try b.pin(live, true);
    try t.expect(std.mem.indexOf(u8, allowed, "200 OK") != null);
    try t.expect(b.srv.slide.find(live).?.pinned);
    const victim = learned(b.srv, "unrelated cleanup after identity change");
    b.script.bankAdd(victim, 1, 1);
    try b.delete(victim, "cleanup");
    try t.expectEqual(graph.State.learned, b.srv.slide.find(live).?.state);
    try t.expect(b.srv.slide.find(live).?.pinned);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
}

test {
    _ = @import("slide_folded_delete_test.zig");
}
