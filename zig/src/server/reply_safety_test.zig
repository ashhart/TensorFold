//! Whole replies report startup completion only after a successful write to the client.
const std = @import("std");
const Conn = @import("http_conn.zig").Conn;
const ClientOut = @import("openai_client.zig").ClientOut;
const timing = @import("core").startup_receipt;
const json = @import("json");
const t = std.testing;

const Writer = struct {
    fail: bool,
    calls: usize = 0,

    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const writer: *Writer = @ptrCast(@alignCast(ctx));
        writer.calls += 1;
        if (writer.fail) return error.Closed;
        std.debug.assert(std.mem.indexOf(u8, bytes, "token_sha256") != null);
    }
};

fn ready() !u64 {
    const origin = std.Io.Clock.awake.now(t.io).toNanoseconds();
    timing.enable(t.io, origin, true);
    timing.target();
    timing.span(.model_ready).end();
    try t.expect(timing.ready() != null);
    return timing.offset().?;
}

fn payload(a: std.mem.Allocator) !json.Value {
    const result = try json.newObject(a);
    const runtime = try json.newObject(a);
    try runtime.put(a, "token_sha256", .{ .string = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" });
    try result.put(a, "tensorfold", .{ .object = runtime });
    return .{ .object = result };
}

test "reply safety: failed and already broken writes leave the startup completion unclaimed" {
    for ([_]bool{ false, true }) |broken| {
        const began = try ready();
        defer timing.disable();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var c = try Conn.init(t.allocator, -1, "reply fixture");
        defer c.deinit();
        c.version = "HTTP/1.1";
        c.close = false;
        c.quiet_log = true;
        c.response_complete = true;
        c.broken = broken;
        var writer: Writer = .{ .fail = true };
        c.write_hooks = .{ .ctx = &writer, .write = Writer.write };
        var client: ClientOut = .{ .conn = &c, .a = arena.allocator(), .startup_at = began };
        const out = client.out();
        out.vt.reply(out.ctx, 200, try payload(arena.allocator()));
        try t.expect(c.broken and !c.response_complete);
        try t.expectEqual(@as(usize, if (broken) 0 else 1), writer.calls);
        if (!broken) try t.expect(c.close);
        try t.expect(timing.offset() != null);
        try t.expect(timing.complete(began) != null);
    }
}

test "reply safety: only a successful 200 response consumes the startup completion" {
    for ([_]u16{ 500, 200 }) |status| {
        const began = try ready();
        defer timing.disable();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var c = try Conn.init(t.allocator, -1, "reply fixture");
        defer c.deinit();
        c.version = "HTTP/1.1";
        c.close = false;
        c.quiet_log = true;
        var writer: Writer = .{ .fail = false };
        c.write_hooks = .{ .ctx = &writer, .write = Writer.write };
        var client: ClientOut = .{ .conn = &c, .a = arena.allocator(), .startup_at = began };
        const out = client.out();
        out.vt.reply(out.ctx, status, try payload(arena.allocator()));
        try t.expect(c.response_complete and !c.broken and !c.close);
        try t.expectEqual(@as(usize, 1), writer.calls);
        try t.expectEqual(status != 200, timing.offset() != null);
        try t.expectEqual(status != 200, timing.complete(began) != null);
    }
}

test {
    _ = @import("http_deadline_test.zig");
    _ = @import("speech_metadata_test.zig");
}
