//! Folded memory's lessons report what was done: stored and compiled, never a recall check that did not run.
const std = @import("std");
const api = @import("engine_api");
const slide_memory = @import("slide_memory.zig");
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
    const srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    srv.info.folded_memory = true;
    return srv;
}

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
