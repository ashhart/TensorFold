//! Model switch diagnostics keep a complete response when request allocation fails.
const std = @import("std");
const api = @import("engine_api");
const http = @import("http_conn.zig");
const sw = @import("model_switch.zig");
const t = std.testing;

const Wire = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

fn diagnostic(comptime get: anytype) !void {
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    var state: sw.Switch = .{ .re = h.reopen() };
    for ([_]bool{ false, true }) |enabled| {
        srv.switch_state = if (enabled) &state else null;
        defer srv.switch_state = null;
        for ([_]sw.State{ .ready, .loading }) |phase| {
            state.state.store(phase, .release);
            {
                var arena: std.heap.ArenaAllocator = .init(t.allocator);
                defer arena.deinit();
                const a = arena.allocator();
                var wire: Wire = .{ .a = a };
                var conn: http.Conn = .{ .fd = -1, .buf = &.{}, .peer = "", .gpa = a, .version = "HTTP/1.1", .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
                var exhausted: t.FailingAllocator = .init(a, .{ .fail_index = 0 });
                if (@typeInfo(@TypeOf(get(srv, &conn, exhausted.allocator()))) == .error_union) {
                    try get(srv, &conn, exhausted.allocator());
                } else get(srv, &conn, exhausted.allocator());
                try t.expect(exhausted.has_induced_failure);
                try t.expect(conn.response_complete);
                try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 500 "));
                const at = std.mem.indexOf(u8, wire.bytes.items, "\r\n\r\n").?;
                try t.expectEqualStrings("{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\"}}", wire.bytes.items[at + 4 ..]);
                try t.expect(state.mutex.tryLock());
                state.mutex.unlock(t.io);
            }
        }
    }
}

test "switch review: load allocation failure sends fixed JSON after releasing the lock" {
    try diagnostic(@import("load_metrics.zig").get);
}

test "switch review: memory allocation failure sends fixed JSON after releasing the lock" {
    try diagnostic(@import("memory_routes.zig").get);
}

test "switch review: switch route registration and flag-off scope responses agree" {
    var file = try @import("auth_scope_test.zig").KeyFile.init("ops[admin]: admin-test\napp[inference]: inference-test\nlegacy: legacy-test\n");
    defer file.deinit();
    var problem: []const u8 = "";
    var keys = try @import("auth.zig").Store.init(t.allocator, &.{}, "", file.path, false, &problem);
    defer keys.deinit();
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    srv.keys = &keys;
    var state: sw.Switch = .{ .re = h.reopen() };
    const cases = [_]struct { key: []const u8, enabled: bool, code: u16 }{
        .{ .key = "admin-test", .enabled = false, .code = 404 },
        .{ .key = "legacy-test", .enabled = false, .code = 404 },
        .{ .key = "inference-test", .enabled = false, .code = 403 },
        .{ .key = "legacy-test", .enabled = true, .code = 403 },
        .{ .key = "inference-test", .enabled = true, .code = 403 },
    };
    for (cases) |case| {
        srv.switch_state = if (case.enabled) &state else null;
        defer srv.switch_state = null;
        try t.expectEqual(case.enabled, @import("routes.zig").hasSwitchRoute(srv));
        for ([_][]const u8{ "/v1/switch", "/v1/switch/?x=1" }) |path| {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var wire: Wire = .{ .a = a };
            var conn: http.Conn = .{
                .fd = -1,
                .buf = &.{},
                .peer = "",
                .gpa = a,
                .version = "HTTP/1.1",
                .method = "POST",
                .path = path,
                .headers = try a.dupe(http.Header, &.{ .{ .name = "Content-Length", .value = "0" }, .{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{case.key}) } }),
                .write_hooks = .{ .ctx = &wire, .write = Wire.write },
            };
            if (@import("server.zig").Server.Test.authenticate(srv, &conn, a)) srv.dispatch(&conn, a);
            try t.expect(conn.response_complete);
            try t.expectEqual(case.code, try std.fmt.parseInt(u16, wire.bytes.items[9..12], 10));
        }
    }
}
