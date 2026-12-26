//! /v1/myelin through the dispatcher: install only on a keyed server for an admin key, and no path probe.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const scope = @import("auth_scope.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const myelin_opts = @import("myelin_build_options");
const pkg = if (myelin_opts.enabled) @import("tf_myelin_server") else struct {};
const Hive = if (myelin_opts.enabled) pkg.HiveRuntime else void;
const Allocator = std.mem.Allocator;
const t = std.testing;

/// An engine with a Myelin API (or none) that counts what reaches it.
const Engine = struct {
    myelin: bool = true,
    installs: u32 = 0,
    inspected: ?[]const u8 = null,
    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .myelin = myelinApi } };
    }
    fn of(ctx: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(_: *anyopaque) api.Info {
        return .{};
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Busy;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn myelinApi(ctx: *anyopaque) ?api.MyelinApi {
        if (!of(ctx).myelin) return null;
        return .{ .ctx = ctx, .vtable = &vtable };
    }
    fn text(_: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return a.dupe(u8, "{}");
    }
    fn none(_: *anyopaque, _: Allocator, _: u32) Allocator.Error!?[]u8 {
        return null;
    }
    fn pair(_: *anyopaque, a: Allocator, _: u32, _: u32) Allocator.Error![]u8 {
        return a.dupe(u8, "{}");
    }
    fn events(_: *anyopaque, a: Allocator, _: u64, _: *u64) Allocator.Error![]u8 {
        return a.dupe(u8, "");
    }
    fn installJson(ctx: *anyopaque, a: Allocator, spec: api.MyelinInstallSpec) Allocator.Error![]u8 {
        of(ctx).installs += 1;
        return std.fmt.allocPrint(a, "{{\"installed\":true,\"label\":\"{s}\"}}", .{spec.label});
    }
    fn inspect(ctx: *anyopaque, a: Allocator, dir: []const u8) Allocator.Error![]u8 {
        of(ctx).inspected = dir;
        return a.dupe(u8, "{}");
    }
    fn fuse(_: *anyopaque, a: Allocator, _: []const u8, _: u32) Allocator.Error![]u8 {
        return a.dupe(u8, "{}");
    }
    fn exportPckg(_: *anyopaque, _: Allocator, _: u32, _: u32) Allocator.Error!?[]u8 {
        return null;
    }
    fn plain(_: *anyopaque) void {}
    fn mode(_: *anyopaque, _: api.MyelinMode) void {}
    fn flag(_: *anyopaque, _: bool) void {}
    fn rollback(_: *anyopaque, _: u32) void {}
    const vtable: api.MyelinApi.VTable = .{ .status_json = text, .source_json = none, .source_open_json = none, .events_sse = events, .install_json = installJson, .uninstall_json = pair, .check_json = pair, .receipts_json = text, .graph_json = text, .inspect_graph_json = inspect, .fuse_json = fuse, .export_pckg_json = exportPckg, .request_profile = plain, .set_mode = mode, .set_continuous = flag, .rollback = rollback, .trigger_step = plain, .reset = flag };
};

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

/// One dispatcher reply: the status line's code and the body after the head.
const Reply = struct { status: u16, body: []const u8 };

/// One GET through the dispatcher, as the connection thread hands it over after the key gate.
fn get(srv: *Server, a: Allocator, path: []const u8, keyed: bool, scopes: scope.Scopes) !Reply {
    return getAs(srv, a, path, keyed, if (keyed) "k1" else null, scopes);
}

/// One unkeyed GET on a keyed server: authentication is on and no key arrived, so the caller is anonymous.
fn getAnonymous(srv: *Server, a: Allocator, path: []const u8) !Reply {
    return getAs(srv, a, path, true, null, .{});
}

fn getAs(srv: *Server, a: Allocator, path: []const u8, auth_enabled: bool, key_label: ?[]const u8, scopes: scope.Scopes) !Reply {
    var wire: Wire = .{ .a = a };
    var conn: http.Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = &.{},
        .end = 0,
        .gpa = a,
        .version = "HTTP/1.1",
        .method = "GET",
        .path = path,
        .headers = &.{},
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
        .auth_enabled = auth_enabled,
        .key_label = key_label,
        .key_scopes = scopes,
    };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

/// One POST through the dispatcher, as the connection thread hands it over after the key gate.
fn post(srv: *Server, a: Allocator, path: []const u8, body: []const u8, keyed: bool, scopes: scope.Scopes) !struct { status: u16, body: []const u8 } {
    var wire: Wire = .{ .a = a };
    const headers = try a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
    var conn: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .auth_enabled = keyed, .key_scopes = scopes };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn serve(e: *Engine) !*Server {
    const text = @import("embedding_protocol_test.zig").ByteText.model();
    return Server.init(t.allocator, t.io, e.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

test "myelin server: install compiles nothing without --myelin, --allow-myelin-install, API keys and an admin key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kernel = "{\"source\":\"kernel void tf_lane_reg() {}\",\"shape_id\":1,\"label\":\"mine\"}";
    var off: Engine = .{ .myelin = false };
    const plain = try serve(&off);
    defer plain.deinit();
    if (comptime !myelin_opts.enabled) {
        try t.expectEqual(@as(u16, 404), (try post(plain, a, "/v1/myelin/install", kernel, true, scope.full)).status);
        return;
    }
    try t.expectEqual(@as(u16, 501), (try post(plain, a, "/v1/myelin/install", kernel, true, scope.full)).status);
    var e: Engine = .{};
    const srv = try serve(&e);
    defer srv.deinit();
    // Default off: even with --myelin + API keys + [admin], install stays refused until --allow-myelin-install is set.
    const disabled = try post(srv, a, "/v1/myelin/install", kernel, true, scope.full);
    try t.expectEqual(@as(u16, 403), disabled.status);
    try t.expect(std.mem.indexOf(u8, disabled.body, "myelin_install_disabled") != null);
    try t.expectEqual(@as(u32, 0), e.installs);
    srv.config.allow_myelin_install = true;
    const keyless = try post(srv, a, "/v1/myelin/install", kernel, false, scope.full);
    try t.expectEqual(@as(u16, 403), keyless.status);
    try t.expect(std.mem.indexOf(u8, keyless.body, "keys_required") != null);
    const reader = try post(srv, a, "/v1/myelin/install", kernel, true, .{ .read = true, .inference = true });
    try t.expectEqual(@as(u16, 403), reader.status);
    try t.expect(std.mem.indexOf(u8, reader.body, "admin_required") != null);
    try t.expectEqual(@as(u32, 0), e.installs);
    const admin = try post(srv, a, "/v1/myelin/install", kernel, true, scope.full);
    try t.expectEqual(@as(u16, 200), admin.status);
    try t.expectEqual(@as(u32, 1), e.installs);
    try t.expect(std.mem.indexOf(u8, admin.body, "\"label\":\"mine\"") != null);
}

test "myelin server: graph inspect reads the served model only, never a path from the request" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(&e);
    defer srv.deinit();
    if (comptime !myelin_opts.enabled) {
        try t.expectEqual(@as(u16, 404), (try post(srv, a, "/v1/myelin/graph/inspect", "{}", true, scope.full)).status);
        return;
    }
    const probe = try post(srv, a, "/v1/myelin/graph/inspect", "{\"dir\":\"/etc\"}", true, scope.full);
    try t.expectEqual(@as(u16, 400), probe.status);
    try t.expectEqual(@as(?[]const u8, null), e.inspected);
    try t.expectEqual(@as(u16, 200), (try post(srv, a, "/v1/myelin/graph/inspect", "{}", true, scope.full)).status);
    try t.expectEqualStrings("", e.inspected.?);
}

fn directCall(
    srv: *Server,
    a: Allocator,
    method: []const u8,
    path: []const u8,
    body: []const u8,
    peer: []const u8,
    keyed: bool,
    scopes: scope.Scopes,
    handler: *const fn (*Server, *http.Conn, Allocator) void,
) !struct { status: u16, body: []const u8 } {
    var wire: Wire = .{ .a = a };
    const headers = try a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
    var conn: http.Conn = .{
        .fd = -1,
        .peer = peer,
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = a,
        .version = "HTTP/1.1",
        .method = method,
        .path = path,
        .headers = headers,
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
        .auth_enabled = keyed,
        .key_scopes = scopes,
    };
    handler(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

test "security: Myelin and Slide mutating handlers enforce admin auth directly" {
    const myelin_mod = @import("myelin.zig");
    const slide_mod = @import("slide.zig");
    const slide_mem = @import("slide_memory.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(&e);
    defer srv.deinit();
    const non_admin: scope.Scopes = .{ .read = true, .inference = true };

    const myelin_cases = [_]struct { path: []const u8, body: []const u8, h: *const fn (*Server, *http.Conn, Allocator) void }{
        .{ .path = "/v1/myelin/mode", .body = "{\"mode\":\"myelin\"}", .h = myelin_mod.mode },
        .{ .path = "/v1/myelin/step", .body = "{}", .h = myelin_mod.step },
        .{ .path = "/v1/myelin/reset", .body = "{}", .h = myelin_mod.reset },
        .{ .path = "/v1/myelin/uninstall", .body = "{\"shape_id\":1}", .h = myelin_mod.uninstall },
        .{ .path = "/v1/myelin/check", .body = "{\"shape_id\":1}", .h = myelin_mod.check },
        .{ .path = "/v1/myelin/profile", .body = "{}", .h = myelin_mod.profile },
        .{ .path = "/v1/myelin/graph/inspect", .body = "{}", .h = myelin_mod.inspectGraph },
        .{ .path = "/v1/myelin/graph/fuse", .body = "{}", .h = myelin_mod.fuseGraph },
    };
    for (myelin_cases) |c| {
        if (comptime !myelin_opts.enabled) {
            try t.expectEqual(@as(u16, 404), (try directCall(srv, a, "POST", c.path, c.body, "127.0.0.1", true, scope.full, c.h)).status);
            continue;
        }
        const denied_key = try directCall(srv, a, "POST", c.path, c.body, "127.0.0.1", true, non_admin, c.h);
        try t.expectEqual(@as(u16, 403), denied_key.status);
        const denied_net = try directCall(srv, a, "POST", c.path, c.body, "198.51.100.7", false, scope.full, c.h);
        try t.expectEqual(@as(u16, 403), denied_net.status);
        const ok_admin = try directCall(srv, a, "POST", c.path, c.body, "198.51.100.7", true, scope.full, c.h);
        try t.expectEqual(@as(u16, 200), ok_admin.status);
        const ok_loop = try directCall(srv, a, "POST", c.path, c.body, "127.0.0.1", false, scope.full, c.h);
        try t.expectEqual(@as(u16, 200), ok_loop.status);
    }

    const slide_cases = [_]struct { method: []const u8, path: []const u8, body: []const u8, h: *const fn (*Server, *http.Conn, Allocator) void }{
        .{ .method = "DELETE", .path = "/v1/slide/graph", .body = "", .h = slide_mod.forget },
        .{ .method = "POST", .path = "/v1/slide/learn", .body = "{\"text\":\"x\"}", .h = slide_mod.learn },
        .{ .method = "POST", .path = "/v1/slide/consolidate", .body = "{}", .h = slide_mem.consolidate },
        .{ .method = "DELETE", .path = "/v1/slide/facts", .body = "{\"ids\":[1]}", .h = @import("slide_forget_many.zig").route },
    };
    for (slide_cases) |c| {
        const denied_key = try directCall(srv, a, c.method, c.path, c.body, "127.0.0.1", true, non_admin, c.h);
        try t.expectEqual(@as(u16, 403), denied_key.status);
        const denied_net = try directCall(srv, a, c.method, c.path, c.body, "198.51.100.7", false, scope.full, c.h);
        try t.expectEqual(@as(u16, 403), denied_net.status);
        const ok_admin = try directCall(srv, a, c.method, c.path, c.body, "198.51.100.7", true, scope.full, c.h);
        try t.expect(ok_admin.status != 403);
        const ok_loop = try directCall(srv, a, c.method, c.path, c.body, "127.0.0.1", false, scope.full, c.h);
        try t.expect(ok_loop.status != 403);
    }

    const PinWrap = struct {
        fn call(s: *Server, c: *http.Conn, al: Allocator) void {
            @import("slide_pin.zig").route(s, c, al, "/v1/slide/facts/1/pin");
        }
    };
    const ForgetOneWrap = struct {
        fn call(s: *Server, c: *http.Conn, al: Allocator) void {
            @import("slide_forget.zig").route(s, c, al, "1");
        }
    };
    for ([_]*const fn (*Server, *http.Conn, Allocator) void{ PinWrap.call, ForgetOneWrap.call }) |h| {
        try t.expectEqual(@as(u16, 403), (try directCall(srv, a, "POST", "/v1/slide/facts/1/pin", "{}", "127.0.0.1", true, non_admin, h)).status);
        try t.expectEqual(@as(u16, 403), (try directCall(srv, a, "POST", "/v1/slide/facts/1/pin", "{}", "198.51.100.7", false, scope.full, h)).status);
        try t.expect((try directCall(srv, a, "POST", "/v1/slide/facts/1/pin", "{}", "127.0.0.1", false, scope.full, h)).status != 403);
    }
}

test "myelin server: hive sync 404 when zero-Myelin, confidential refused when compiled with -Dmyelin=true" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .myelin = true };
    var srv = try serve(&e);
    defer srv.deinit();
    srv.config.confidential = true;
    const reply = try post(srv, a, "/v1/myelin/hive/sync", "{}", true, scope.full);
    if (comptime myelin_opts.has_hive_v1) {
        try t.expectEqual(@as(u16, 403), reply.status);
        try t.expect(std.mem.indexOf(u8, reply.body, "hive_disabled_confidential") != null);
    } else {
        try t.expectEqual(@as(u16, 404), reply.status);
    }
}
