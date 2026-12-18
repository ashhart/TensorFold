//! Deterministic search-work bounds for whole replies, closing and visibility.
const std = @import("std");
const json = @import("json");
const tool_parse = @import("tool_parse.zig");
const parse = tool_parse.parse;
const closeCall = tool_parse.closeCall;

test "a reply of many calls searches each opener once, not again after every call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"n\":1}}</tool_call>";
    const sizes = [_]usize{ 200, 6400 };
    var replies: [2][]u8 = undefined;
    for (sizes, &replies) |n, *reply| {
        reply.* = try a.alloc(u8, n * call.len);
        for (0..n) |i| @memcpy(reply.*[i * call.len ..][0..call.len], call);
    }
    const work = @import("tool_scan_work.zig");
    var scanned: [3][2]usize = undefined;
    for (sizes, replies, 0..) |n, reply, i| {
        var run: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer run.deinit();
        work.reset();
        const r = try parse(run.allocator(), reply, tools, null);
        scanned[0][i] = work.total();
        work.reset();
        try std.testing.expectEqualStrings("", try closeCall(run.allocator(), reply, tools));
        scanned[1][i] = work.total();
        work.reset();
        try std.testing.expectEqualStrings("", try @import("reply_text.zig").hideToolCalls(run.allocator(), reply, false));
        scanned[2][i] = work.total();
        try std.testing.expectEqual(n, r.calls.?.len);
        try std.testing.expectEqualStrings("", r.content);
        try std.testing.expectEqualStrings("{\"n\":1}", r.calls.?[n - 1].get("function").?.get("arguments").?.string);
    }
    for (scanned) |bytes| {
        try std.testing.expect(bytes[0] > 0);
        try std.testing.expect(bytes[1] <= 64 * bytes[0]);
        for (bytes, replies) |count, reply| try std.testing.expect(count <= 32 * reply.len);
    }
}
