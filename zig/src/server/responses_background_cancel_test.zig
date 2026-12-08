//! Background Responses terminal-cancellation immutability regression.
const std = @import("std");
const json = @import("json");
const Server = @import("server.zig").Server;
const bg = @import("responses_background.zig");
const Job = bg.Job;

test "background Responses: cancellation cannot rewrite a journaled terminal response" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var srv: Server = undefined;
    srv.io = std.testing.io;
    srv.background_jobs = .{};
    for ([_][2][]const u8{ .{ "response.completed", "completed" }, .{ "response.failed", "failed" }, .{ "response.incomplete", "incomplete" } }) |one| {
        var j: Job = .{ .srv = &srv, .arena = .init(std.testing.allocator), .log = .init(std.testing.allocator), .key = null, .t = undefined, .base = try json.newObject(a) };
        defer j.log.deinit();
        defer j.arena.deinit();
        const got = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"id\":\"resp_terminal\",\"status\":\"{s}\",\"output\":[]}}", .{one[1]}))).ok.object;
        const payload = try json.newObject(a);
        try payload.put(a, "sequence_number", try json.intValue(a, 0));
        try payload.put(a, "response", .{ .object = got });
        try Job.heard(&j, a, one[0], payload);
        j.stop();
        try std.testing.expect(!j.cancelled);
        try std.testing.expect(json.equal(.{ .object = got }, (try j.snapshot(a))));
        try std.testing.expect(json.equal(.{ .object = got }, j.ending(a, .{ .object = got }).?));
    }
}

test "background Responses: synthetic replay preserves state and omits progress when work never began" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var srv: Server = undefined;
    var j: Job = .{ .srv = &srv, .arena = .init(std.testing.allocator), .log = .init(std.testing.allocator), .key = null, .t = undefined, .base = try json.newObject(a), .state = .in_progress };
    defer j.log.deinit();
    defer j.arena.deinit();
    const final = (try json.parse(a, "{\"id\":\"resp_failed\",\"status\":\"failed\",\"output\":[]}")).ok;
    j.synthetic(a, final);
    try std.testing.expectEqual(@as(usize, 3), j.log.events.items.len);
    for ([_][2][]const u8{ .{ "response.created", "queued" }, .{ "response.in_progress", "in_progress" }, .{ "response.failed", "failed" } }, j.log.events.items, 0..) |one, payload, i| {
        try std.testing.expectEqualStrings(one[0], (json.Value{ .object = payload }).strField("type").?);
        try std.testing.expectEqualStrings(one[1], payload.get("response").?.strField("status").?);
        try std.testing.expectEqual(@as(i64, @intCast(i)), payload.get("sequence_number").?.int64().?);
    }
    const suffix = try j.log.copyAfter(a, 1, null);
    try std.testing.expectEqual(@as(usize, 1), suffix.len);
    try std.testing.expectEqualStrings("response.failed", (json.Value{ .object = suffix[0] }).strField("type").?);

    var queued: Job = .{ .srv = &srv, .arena = .init(std.testing.allocator), .log = .init(std.testing.allocator), .key = null, .t = undefined, .base = try json.newObject(a), .cancelled = true };
    defer queued.log.deinit();
    defer queued.arena.deinit();
    queued.synthetic(a, (try json.parse(a, "{\"id\":\"resp_cancel\",\"status\":\"cancelled\",\"output\":[]}")).ok);
    try std.testing.expectEqual(@as(usize, 2), queued.log.events.items.len);
    for ([_][2][]const u8{ .{ "response.created", "queued" }, .{ "response.incomplete", "cancelled" } }, queued.log.events.items, 0..) |one, payload, i| {
        try std.testing.expectEqualStrings(one[0], (json.Value{ .object = payload }).strField("type").?);
        try std.testing.expectEqualStrings(one[1], payload.get("response").?.strField("status").?);
        try std.testing.expectEqual(@as(i64, @intCast(i)), payload.get("sequence_number").?.int64().?);
    }
}

test "background Responses: cancellation acknowledgement and storage expose the same partial output" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var srv: Server = undefined;
    srv.io = std.testing.io;
    srv.background_jobs = .{};
    var j: Job = .{ .srv = &srv, .arena = .init(std.testing.allocator), .log = .init(std.testing.allocator), .key = null, .t = undefined, .base = (try json.parse(a, "{\"id\":\"resp_cancel\",\"status\":\"in_progress\",\"output\":[]}")).ok.object, .cancelled = true };
    defer j.log.deinit();
    defer j.arena.deinit();
    const heard = (try json.parse(a,
        \\[{"type":"response.output_item.added","sequence_number":0,"output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","content":[]}},
        \\{"type":"response.content_part.added","sequence_number":1,"output_index":0,"part":{"type":"output_text","text":""}},
        \\{"type":"response.output_text.delta","sequence_number":2,"output_index":0,"delta":"partial"}]
    )).ok.array;
    for (heard) |payload| try j.log.record(payload.object);
    const acknowledged = try j.snapshot(a);
    const part = acknowledged.get("output").?.array[0].get("content").?.array[0];
    try std.testing.expectEqualStrings("partial", part.strField("text").?);
    try std.testing.expectEqualStrings("cancelled", acknowledged.strField("status").?);
    const stored = j.ending(a, acknowledged).?;
    try std.testing.expect(json.equal(acknowledged, stored));
}
