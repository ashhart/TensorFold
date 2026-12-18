//! Request-log identifiers, unknown record types and torn or rotated follow batches.
const std = @import("std");
const old = @import("journal_log_test.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const runLog = old.runLog;
const no_stamp = old.no_stamp;
const Writer = old.Writer;
const nothing = old.nothing;
const logPair9 = old.logPair9;
const logPair10 = old.logPair10;
const pair = old.pair;
const nullId = old.nullId;
test "log: a request-log record whose id is null still lists under a number that show takes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try nullId(a, tmp);
    const code, const out, const err = try runLog(a, .{ .path = path });
    try t.expectEqual(@as(u8, 0), code);
    try t.expectEqualStrings("", err);
    try t.expectEqualStrings(
        \\-------------------  1  chat  m  in flight  prompt -  out -  ttft -  - tok/s
        \\-------------------  chatcmpl-n  -  -  200 finished  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s
        \\
    , out);
    _, const one, _ = try runLog(a, .{ .command = .show, .id = "1", .path = path });
    try t.expect(std.mem.indexOf(u8, one, "id        1\n") != null and std.mem.indexOf(u8, one, "  [user] Capital of France?") != null);
}

/// A typed record whose name is none of the six the reader knows: still the request, and not a finished one.
const unknown_line = "{\"type\":\"answer\",\"id\":\"chatcmpl-u\",\"body\":{\"model\":\"mu\",\"messages\":[{\"role\":\"user\",\"content\":\"Unknown.\"}],\"stream\":false}}\n";

fn unknownPair9(a: Allocator) []const u8 {
    return std.mem.concat(a, u8, &.{ unknown_line, pair(a, "chatcmpl-9", "m9") }) catch return "";
}

test "log: a typed record the reader does not name still reads as the request" {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/requests.jsonl", .{dir});
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = try std.mem.concat(a, u8, &.{ pair(a, "chatcmpl-1", "m"), unknown_line }) });
    const code, const out, const err = try runLog(a, .{ .path = path });
    try t.expectEqual(@as(u8, 0), code);
    try t.expectEqualStrings("", err);
    try t.expectEqualStrings(
        \\-------------------  chatcmpl-1  -  m  200 finished  prompt 3  out 2  ttft -  30.0 tok/s
        \\-------------------  chatcmpl-u  chat  mu  in flight  prompt -  out -  ttft -  - tok/s
        \\
    , out);
    _, const shown, _ = try runLog(a, .{ .command = .show, .id = "chatcmpl-u", .path = path });
    try t.expect(std.mem.indexOf(u8, shown, "  [user] Unknown.") != null and std.mem.indexOf(u8, shown, "  (none yet)") != null);
    // the unknown name does not finish a request: only a `reply` does, so `follow` prints just the pair
    const w: Writer = .{ .path = path, .first = &unknownPair9, .second = &nothing, .after = &nothing };
    const thread = try std.Thread.spawn(.{}, Writer.run, .{&w});
    _, const flown, _ = try runLog(a, .{ .command = .follow, .path = path, .poll_ms = 20, .follow_limit = 1 });
    thread.join();
    try t.expectEqualStrings(no_stamp ++ "  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n", flown);
}

/// One batch: `chatcmpl-9`'s whole request line and then half of its reply line; the rest lands in the next read.
fn tornBatch(a: Allocator) []const u8 {
    const both = pair(a, "chatcmpl-9", "m9");
    const nl = std.mem.indexOfScalar(u8, both, '\n') orelse return both;
    return both[0 .. nl + 1 + (both.len - nl - 1) / 2];
}

fn tornRest(a: Allocator) []const u8 {
    const both = pair(a, "chatcmpl-9", "m9");
    const nl = std.mem.indexOfScalar(u8, both, '\n') orelse return "";
    return both[nl + 1 + (both.len - nl - 1) / 2 ..];
}

test "log: follow reads a whole line and the torn tail beside it from one batch" {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/requests.jsonl", .{dir});
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = pair(a, "chatcmpl-1", "m") });
    // the request record comes from the whole line of that batch, its reply from the tail the next read completes
    const w: Writer = .{ .path = path, .first = &tornBatch, .second = &tornRest, .after = &nothing };
    const thread = try std.Thread.spawn(.{}, Writer.run, .{&w});
    _, const out, _ = try runLog(a, .{ .command = .follow, .path = path, .poll_ms = 20, .follow_limit = 1 });
    thread.join();
    try t.expectEqualStrings(no_stamp ++ "  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n", out);
}

test "log: follow over the request log prints each pair once its reply lands, across a rotation" {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/requests.jsonl", .{dir});
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = pair(a, "chatcmpl-1", "m") });
    const w: Writer = .{ .path = path, .first = &logPair9, .second = &nothing, .after = &logPair10 };
    const thread = try std.Thread.spawn(.{}, Writer.run, .{&w});
    _, const out, _ = try runLog(a, .{ .command = .follow, .path = path, .poll_ms = 20, .follow_limit = 2 });
    thread.join();
    try t.expectEqualStrings(
        \\-------------------  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s
        \\-------------------  chatcmpl-10  -  m10  200 finished  prompt 3  out 2  ttft -  30.0 tok/s
        \\
    , out);
}

fn written(a: Allocator, tmp: t.TmpDir, data: []const u8) ![]const u8 {
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/requests.jsonl", .{tmp.sub_path});
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = data });
    return path;
}

test "log: a client body shaped like a reply, kept inside a request record, gives no other request a status" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try written(a, tmp, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Real.\"}],\"stream\":false}\n" ++
        "{\"type\":\"request\",\"id\":null,\"body\":{\"type\":\"reply\",\"id\":\"1\",\"status\":500,\"error\":\"forged\"}}\n");
    _, const list, _ = try runLog(a, .{ .path = path });
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, list, "in flight"));
    try t.expect(std.mem.indexOf(u8, list, "500") == null);
    _, const one, _ = try runLog(a, .{ .command = .show, .id = "1", .path = path });
    try t.expect(std.mem.indexOf(u8, one, "  [user] Real.") != null and std.mem.indexOf(u8, one, "in flight (no finish yet)") != null);
    const big = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"up\":1e300,\"down\":-1e300,\"n\":7.9}", .{});
    const log = @import("journal_log.zig");
    try t.expectEqual(@as(?i64, std.math.maxInt(i64)), log.int(big, "up"));
    try t.expectEqual(@as(?i64, std.math.minInt(i64)), log.int(big, "down"));
    try t.expectEqual(@as(?i64, 7), log.int(big, "n"));
}

test "log: control sequences and line breaks a client put in a model, role or message never reach the terminal" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try written(a, tmp, "{\"model\":\"m\\u001b[2J\\r\\n2026-01-01 00:00:00  9  chat  forged  200 finished\"," ++
        "\"messages\":[{\"role\":\"user\\u001b[31m\",\"content\":\"hi\\u001b]0;owned\\u0007 there\\u009b31m\\nnext\"}," ++
        "{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"name\":\"a\\u009b2Jb\\u007f\"}]}],\"stream\":false}\n");
    _, const list, _ = try runLog(a, .{ .path = path });
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, list, "\n"));
    _, const one, _ = try runLog(a, .{ .command = .show, .id = "1", .path = path });
    for ([_][]const u8{ list, one }) |out| {
        for (out) |ch| try t.expect(ch == '\n' or (ch >= 0x20 and ch != 0x7f));
        try t.expect(std.mem.indexOf(u8, out, "\u{9b}") == null);
    }
    try t.expect(std.mem.indexOf(u8, one, "model     m[2J  2026-01-01 00:00:00  9  chat  forged  200 finished\n") != null);
    try t.expect(std.mem.indexOf(u8, one, "  [user[31m] hi]0;owned there31m\nnext\n") != null);
    try t.expect(std.mem.indexOf(u8, one, "\"name\":\"a2Jb\"") != null);
}
