//! Host test for JSON escaping in /health and /v1/models responses.
const std = @import("std");
const http = @import("server_http.zig");
const net = @import("server_net.zig").net;
const qwen4 = @import("server_qwen4.zig");
const server_mod = @import("server.zig");
const ServerEngine = server_mod.ServerEngine;
const Tokenizer = @import("tokenizer.zig").Tokenizer;

test "health and model listings JSON-escape the served model and device names" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const model_mod = @import("model.zig");
    const Fake = struct {
        extern "c" fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *[2]c_int) c_int;
        extern "c" fn shutdown(fd: c_int, how: c_int) c_int;
        fn available(_: *anyopaque) bool {
            return true;
        }
        fn encode(_: *anyopaque, _: std.mem.Allocator, _: qwen4.Prompt) anyerror![]u32 {
            return error.Unsupported;
        }
        fn generate(_: *anyopaque, _: []const u32, _: u32, _: model_mod.TokenCallback, _: ?*anyopaque) anyerror!model_mod.GenStats {
            return error.Unsupported;
        }
    };
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, "{\"model\":{\"vocab\":{\"a\":0},\"merges\":[]}}");
    defer tok.deinit();
    var backend_ctx: u8 = 0;
    const name = "team \"a\\b\"\n";
    const device = "GPU \"x\"";
    var srv = ServerEngine.initQwen4(a, .{
        .ctx = &backend_ctx,
        .device = device,
        .context = 4096,
        .uma = false,
        .available = Fake.available,
        .encode = Fake.encode,
        .generate = Fake.generate,
    }, &tok, name);
    defer srv.deinit();
    for ([_][]const u8{ "/health", "/v1/models" }) |path| {
        var sv: [2]c_int = undefined;
        if (Fake.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        const head: http.RequestHead = .{ .method = "GET", .target = path, .path = path, .version = "HTTP/1.1", .content_length = 0, .header_end = 0, .total_bytes = 0 };
        try srv.dispatchRequest(sv[0], head, "");
        if (Fake.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = net.recvChunk(sv[1], &buf);
            if (n < 0) return error.ReceiveFailed;
            if (n == 0) break;
            try wire.appendSlice(a, buf[0..@intCast(n)]);
        }
        const body_at = (std.mem.indexOf(u8, wire.items, "\r\n\r\n") orelse return error.MissingBody) + 4;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, wire.items[body_at..], .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        if (std.mem.eql(u8, path, "/health")) {
            try std.testing.expectEqualStrings(name, obj.get("model").?.string);
            try std.testing.expectEqualStrings(device, obj.get("device").?.string);
        } else {
            try std.testing.expectEqualStrings(name, obj.get("data").?.array.items[0].object.get("id").?.string);
        }
    }
}
