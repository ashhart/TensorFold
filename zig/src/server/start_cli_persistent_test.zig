//! The start command's persistent-credential tests, split from start_cli_test.zig to keep it under the cap.
const std = @import("std");
const stream = @import("benchmark_stream.zig");
const base = @import("start_cli_test.zig");
const Run = base.Run;
const events = base.events;
const worldKeyed = base.worldKeyed;
const gib = base.gib;

test "start CLI: persistent mode requires a valid environment credential before model work" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(a, &tmp);
    r.machine.gpu_limit = gib;
    try std.testing.expectEqual(@as(u8, 2), try r.command(&.{}));
    try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "persistent start requires") != null);
    try std.testing.expectEqual(@as(usize, 0), r.pulls.items.len);
    for ([_][]const u8{ "   ", ",", " , ", "\t,\r\n", "" }) |key| {
        try r.env.put("TENSORFOLD_API_KEY", key);
        try std.testing.expectEqual(@as(u8, 2), try r.command(&.{}));
        try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "persistent start requires a nonempty TENSORFOLD_API_KEY entry") != null);
        try std.testing.expectEqual(@as(usize, 0), r.pulls.items.len);
        try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "Selected ") == null);
    }
    for ([_][]const u8{ "\xc2\xa0", "good-key,bad key", "good-key,\xc2\xa0", "fixture-\u{009b}", "good-key,fixture-\u{009b}", "fixture-\u{20ac}" }) |key| {
        try r.env.put("TENSORFOLD_API_KEY", key);
        try std.testing.expectEqual(@as(u8, 2), try r.command(&.{}));
        try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "expected Latin-1 keys without spaces or control characters") != null and std.mem.indexOf(u8, r.err.written(), key) == null);
        try std.testing.expectEqual(@as(usize, 0), r.pulls.items.len);
        try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "Selected ") == null);
    }
}
test "start CLI: persistent caller keys preserve the child list and send only the first key" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(a, &tmp);
    const caller_key = "fixture-persistent-caller-key";
    const second_key = "fixture-second-caller-key";
    const key_list = " , " ++ caller_key ++ "," ++ second_key;
    try r.env.put("TENSORFOLD_API_KEY", key_list);
    try r.env.put("START_TEST_UNRELATED", "caller-value-retained");
    try r.env.put("START_TEST_SHORT_LIVED", "1");
    try r.env.put("START_TEST_LOG_KEY", "1");
    try r.cache();
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = try r.path("credential"), .data = caller_key });
    const f = try worldKeyed(&r, try events(a, "Ready."), try r.path("credential"));
    defer f.stop();
    try r.standIn(f.port);

    var client: std.http.Client = .{ .allocator = a, .io = std.testing.io };
    defer client.deinit();
    const unauthenticated = stream.fetch(a, std.testing.io, &client, .{ .url = try f.url(a, "/v1/models"), .limit = 4096, .timeout_s = 1, .token = null });
    try std.testing.expectEqual(.none, unauthenticated.failed);
    try std.testing.expectEqual(@as(u16, 401), unauthenticated.status);

    try std.testing.expectEqual(@as(u8, 1), try r.command(&.{ "--startup-timeout", "2" }));
    try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "the model server exited after its successful first reply") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "Serving Model at") != null);
    try std.testing.expectEqual(@as(usize, 0), r.pulls.items.len);
    try std.testing.expect(r.childGone());
    const child_key = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, try r.path("child-key"), a, .limited(256));
    try std.testing.expectEqualStrings(key_list, child_key);
    const unrelated = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, try r.path("unrelated"), a, .limited(256));
    try std.testing.expect(std.mem.eql(u8, unrelated, "caller-value-retained"));
    const bearer = try std.fmt.allocPrint(a, "Bearer {s}", .{caller_key});
    try std.testing.expect(f.count() > 0 and std.mem.eql(u8, f.header(f.count() - 1, "authorization") orelse "", bearer));
    try std.testing.expectEqual(@as(usize, 1), f.refusals());
    const args = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, try r.path("args"), a, .limited(4096));
    for ([_][]const u8{ caller_key, second_key, second_key[0..8], key_list }) |secret|
        for ([_][]const u8{ args, r.out.written(), r.err.written() }) |text| try std.testing.expect(std.mem.indexOf(u8, text, secret) == null);
}
