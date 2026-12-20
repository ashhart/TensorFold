//! Folded memory's lessons report what was done: stored and compiled, never a recall check that did not run.
const std = @import("std");
const api = @import("engine_api");
const slide_memory = @import("slide_memory.zig");
const graph = @import("slide_graph.zig");
const Server = @import("server.zig").Server;
const TestText = @import("stream_preflight_test.zig").TestText;
const t = std.testing;

/// An engine whose memory ops all succeed and find no conflict; it serves no generation.
const Script = struct {
    ops: u32 = 0,
    tags: [32]std.meta.Tag(api.MemoryOp) = undefined, // each op in order, the first 32
    unstaged_teach: u32 = 0,
    published_parent: ?u32 = null,
    replacement_count: usize = 0,
    published_replace_ids: [32]u32 = @splat(0),
    published_supersede: ?u32 = null,
    conflict_id: u32 = 0,
    gate_ids: [1024]u32 = @splat(0),
    gate_len: usize = 0,
    restored_for: u32 = 0,
    restored_ids: [api.memory_api.max_restored_parents]u32 = @splat(0),
    restored_count: u8 = 0,
    restored_total: u32 = 0,
    always_restore: bool = false,
    forget_error: ?[]const u8 = null,
    forget_ops: u32 = 0,
    forgotten: [8]u32 = @splat(0),
    forgotten_count: u8 = 0,
    fn wasForgotten(s: *@This(), id: u32) bool {
        for (s.forgotten[0..s.forgotten_count]) |f| if (f == id) return true;
        return false;
    }
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined, .memory_op = op } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn op(ctx: *anyopaque, o: *const api.MemoryOp) api.MemoryResult {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        if (s.ops < s.tags.len) s.tags[s.ops] = std.meta.activeTag(o.*);
        if (o.* == .teach_chunk and !o.teach_chunk.staged) s.unstaged_teach += 1;
        if (o.* == .teach_chunk and o.teach_chunk.is_small_fact) {
            s.gate_len = o.teach_chunk.gate_ids.len;
            @memcpy(s.gate_ids[0..s.gate_len], o.teach_chunk.gate_ids);
        }
        if (o.* == .publish_parent) {
            s.published_parent = o.publish_parent.parent_id;
            s.replacement_count = o.publish_parent.replace_ids.len;
            @memcpy(s.published_replace_ids[0..s.replacement_count], o.publish_parent.replace_ids);
            s.published_supersede = o.publish_parent.superseded_id;
        }
        s.ops += 1;
        if (o.* == .forget_parent) {
            s.forget_ops += 1;
            if (s.forget_error) |msg| return .{ .err = msg };
            const live = !s.wasForgotten(s.restored_ids[0]) and !s.wasForgotten(o.forget_parent);
            const revive = o.forget_parent == s.restored_for and (s.always_restore or live);
            if (s.forgotten_count < s.forgotten.len) {
                s.forgotten[s.forgotten_count] = o.forget_parent;
                s.forgotten_count += 1;
            }
            if (revive) return .{
                .units = 1,
                .affected = 1,
                .restored_ids = s.restored_ids,
                .restored_count = s.restored_count,
                .restored_total = if (s.restored_total != 0) s.restored_total else s.restored_count,
            };
        }
        if (o.* == .find_conflicts and s.conflict_id != 0) return .{
            .conflict_ids = .{ s.conflict_id, 0, 0, 0 },
            .conflict_count = 1,
        };
        return .{ .units = 1, .affected = 1 };
    }
};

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

const Capture = struct {
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        c.bytes.appendSlice(t.allocator, bytes) catch return error.Closed;
    }
};

fn foldedServer(script: *Script, text: *TestText) !*Server {
    return foldedAt(script, text, null);
}

fn foldedAt(script: *Script, text: *TestText, path: ?[]const u8) !*Server {
    const srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .slide_graph = path,
    }, null);
    srv.info.folded_memory = true;
    return srv;
}

const Conn = @import("http_conn.zig").Conn;
const Header = @import("http_conn.zig").Header;

const Wire = struct {
    capture: Capture = .{},
    fn conn(w: *@This(), a: std.mem.Allocator, method: []const u8, path: []const u8, body: []const u8) !Conn {
        var headers: []Header = &.{};
        if (body.len > 0) {
            const hs = try a.alloc(Header, 1);
            hs[0] = .{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) };
            headers = hs;
        }
        return .{ .fd = -1, .peer = "", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .method = method, .path = path, .version = "HTTP/1.1", .headers = headers, .write_hooks = .{ .ctx = &w.capture, .write = Capture.write } };
    }
    fn deinit(w: *@This()) void {
        w.capture.bytes.deinit(t.allocator);
    }
};

fn learn(srv: *Server, script: *Script, text: []const u8, opts: slide_memory.LearnOpts) !u32 {
    _ = script;
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    return slide_memory.learnBackground(srv, text, "chat", opts) orelse error.TestUnexpectedResult;
}

const Pair = struct { old: u32, new: u32 };

fn supersede(srv: *Server, script: *Script, old_text: []const u8, new_text: []const u8) !Pair {
    const old = try learn(srv, script, old_text, .{});
    script.conflict_id = old;
    const new = try learn(srv, script, new_text, .{ .is_update = true });
    script.conflict_id = 0;
    if (script.published_supersede != old) return error.TestUnexpectedResult;
    return .{ .old = old, .new = new };
}

const Bench = struct {
    script: Script = .{},
    text: TestText = .{},
    srv: *Server = undefined,
    arena: std.heap.ArenaAllocator = undefined,
    wire: Wire = .{},
    fn start(b: *Bench, path: ?[]const u8) !void {
        b.script = .{};
        b.text = .{};
        b.wire = .{};
        b.arena = std.heap.ArenaAllocator.init(t.allocator);
        b.srv = try foldedAt(&b.script, &b.text, path);
    }
    fn stop(b: *Bench) void {
        b.wire.deinit();
        b.srv.deinit();
        b.arena.deinit();
    }
    fn a(b: *Bench) std.mem.Allocator {
        return b.arena.allocator();
    }
    fn delete(b: *Bench, id: u32, reason: []const u8) !void {
        var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/fact", "");
        slide_memory.forgetOne(b.srv, &c, b.a(), id, reason);
    }
    fn deleteMany(b: *Bench, ids: []const u32, reason: []const u8) !void {
        var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/facts", "");
        slide_memory.forgetMany(b.srv, &c, b.a(), ids, reason);
    }
};

fn learned(srv: *Server, text: []const u8) u32 {
    const id = srv.slide.add(text, "chat", 1);
    srv.slide.mark(id, .learned);
    return id;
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

test "folded delete: a failed graph write rolls back both the delete and its restorations" {
    for ([_]graph.Graph.Fault{ .write, .rename }) |fault| {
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
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.srv.slide.fault = fault;
        try b.delete(p.new, "stale");
        try t.expectEqual(@as(u32, 1), b.script.forget_ops);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
        {
            var g = graph.Graph.init(t.allocator, t.io, path);
            defer g.deinit();
            try t.expectEqual(graph.State.learned, g.find(p.new).?.state);
            try t.expectEqual(graph.State.replaced, g.find(p.old).?.state);
        }
        b.srv.slide.fault = .none;
        try b.delete(p.new, "stale");
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        // memory already forgot p.new: a retry reports no revived parent, so p.old stays replaced
        try t.expectEqual(graph.State.replaced, b.srv.slide.find(p.old).?.state);
    }
}
