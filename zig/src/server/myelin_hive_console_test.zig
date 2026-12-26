//! This server's Hive console over the real dispatcher: its own observations, its own I/O, its own teardown.
const std = @import("std");
const api = @import("engine_api");
const scope = @import("auth_scope.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const myelin_opts = @import("myelin_build_options");
const pkg = if (myelin_opts.enabled) @import("tf_myelin_server") else struct {};
const t = std.testing;
const Allocator = std.mem.Allocator;

const env_a = "apple-m5-max|metal4|zig-0.17|qwen3_5|decode_gemv";
const env_b = "apple-m5-max|metal4|zig-0.17|qwen3_5|prefill_gemm";

/// An engine with a Myelin API (or none) that records what reached its install.
const Engine = struct {
    myelin: bool = true,
    installs: u32 = 0,
    /// A backend body this engine answers installs with, instead of its usual installed reply.
    reply: ?[]const u8 = null,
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
        const e = of(ctx);
        e.installs += 1;
        if (e.reply) |r| return a.dupe(u8, r);
        return std.fmt.allocPrint(a, "{{\"installed\":true,\"label\":\"{s}\"}}", .{spec.label});
    }
    fn inspect(_: *anyopaque, a: Allocator, _: []const u8) Allocator.Error![]u8 {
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

const Reply = struct { status: u16, body: []const u8 };

/// One request through the dispatcher, as the connection thread hands it over after the key gate.
fn call(srv: *Server, a: Allocator, method: []const u8, path: []const u8, body: []const u8, keyed: bool, key_label: ?[]const u8, scopes: scope.Scopes) !Reply {
    var wire: Wire = .{ .a = a };
    const headers = try a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
    var conn: http.Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = a,
        .version = "HTTP/1.1",
        .method = method,
        .path = path,
        .headers = headers,
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
        .auth_enabled = keyed,
        .key_label = key_label,
        .key_scopes = scopes,
    };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn serve(e: *Engine, allocator: Allocator, io: std.Io) !*Server {
    const text = @import("embedding_protocol_test.zig").ByteText.model();
    return Server.init(allocator, io, e.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

const kernel = "{\"source\":\"kernel void tf_lane_reg() {}\",\"shape_id\":1,\"label\":\"mine\"}";

fn installBody(a: Allocator, observation: []const u8) ![]const u8 {
    const body = try std.fmt.allocPrint(a, "{{\"source\":\"kernel void tf_lane_reg() {{}}\",\"shape_id\":1,\"label\":\"mine\",\"observation\":{s}}}", .{observation});
    return body;
}

test "myelin server: install records the observation the dispatcher then serves, filtered and redacted" {
    if (comptime !myelin_opts.enabled) return;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(&e, t.allocator, t.io);
    defer srv.deinit();
    const non_admin: scope.Scopes = .{ .read = true, .inference = true };

    // An install that carries no observation records nothing, and a malformed one is refused before it is installed.
    srv.config.allow_myelin_install = true;
    try t.expectEqual(@as(u16, 200), (try call(srv, a, "POST", "/v1/myelin/install", kernel, true, "k1", scope.full)).status);
    const empty = try call(srv, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
    try t.expect(std.mem.indexOf(u8, empty.body, "\"alleles\":[]") != null);

    for ([_][]const u8{ "[]", "{\"env\":\"bad\",\"allele\":\"al_1\"}", "{\"allele\":\"al_1\"}", "{\"env\":\"unknown-chip|metal4|zig-0.17|qwen3_5|decode_gemv\",\"allele\":\"al_1\"}", "{}" }) |bad| {
        const refused = try call(srv, a, "POST", "/v1/myelin/install", try installBody(a, bad), true, "k1", scope.full);
        try t.expectEqual(@as(u16, 400), refused.status);
        try t.expect(std.mem.indexOf(u8, refused.body, "landscape record") != null);
    }
    try t.expectEqual(@as(u32, 1), e.installs); // the refused observations never reached the engine

    // The producer path: both installs below succeed and their observations land in this server's landscape.
    const body_a = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_1\"}}", .{env_a}));
    for ([_]u32{ 0, 1 }) |_| try t.expectEqual(@as(u16, 200), (try call(srv, a, "POST", "/v1/myelin/install", body_a, true, "k1", scope.full)).status);
    const body_p = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_1\",\"partner\":\"al_2\"}}", .{env_a}));
    for ([_]u32{ 0, 1 }) |_| try t.expectEqual(@as(u16, 200), (try call(srv, a, "POST", "/v1/myelin/install", body_p, true, "k1", scope.full)).status);
    const body_b = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"bl_1\"}}", .{env_b}));
    try t.expectEqual(@as(u16, 200), (try call(srv, a, "POST", "/v1/myelin/install", body_b, true, "k1", scope.full)).status);

    const owner = try call(srv, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
    try t.expectEqual(@as(u16, 200), owner.status);
    try t.expect(std.mem.indexOf(u8, owner.body, "\"allele_id\":\"al_1\"") != null);
    try t.expect(std.mem.indexOf(u8, owner.body, "\"samples\":2") != null);
    try t.expectEqual(@as(u32, 6), e.installs); // the first bare one plus five refusals that never reached the engine

    // ?env= narrows every record to that environment; an invalid one is a 400.
    const filtered_path = try std.fmt.allocPrint(a, "/v1/myelin/hive/landscape?env={s}", .{env_b});
    const filtered = try call(srv, a, "GET", filtered_path, "", true, "k1", scope.full);
    try t.expectEqual(@as(u16, 200), filtered.status);
    const alleles_at = std.mem.indexOf(u8, filtered.body, "\"alleles\":[") orelse return error.MissingAlleles;
    const pairs_at = std.mem.indexOf(u8, filtered.body, "],\"pairs\":") orelse return error.MissingPairs;
    try t.expect(std.mem.indexOf(u8, filtered.body[alleles_at..pairs_at], "\"allele_id\":\"bl_1\"") != null);
    try t.expect(std.mem.indexOf(u8, filtered.body[alleles_at..pairs_at], "al_1") == null);
    try t.expectEqual(@as(u16, 400), (try call(srv, a, "GET", "/v1/myelin/hive/landscape?env=bad", "", true, "k1", scope.full)).status);

    // Members and anonymous callers never read owner-only records, and neither does the status body.
    for ([_]?[]const u8{ "k2", null }) |label| {
        const scopes: scope.Scopes = if (label == null) .{} else non_admin;
        const land = try call(srv, a, "GET", filtered_path, "", true, label, scopes);
        try t.expectEqual(@as(u16, 200), land.status);
        try t.expect(std.mem.indexOf(u8, land.body, "\"alleles\":[]") != null);
        try t.expect(std.mem.indexOf(u8, land.body, "bl_1") == null);
        const st = try call(srv, a, "GET", "/v1/myelin/hive/status", "", true, label, scopes);
        try t.expectEqual(@as(u16, 200), st.status);
        try t.expect(std.mem.indexOf(u8, st.body, "\"message\":\"\"") != null);
    }
    const owner_status = try call(srv, a, "GET", "/v1/myelin/hive/status", "", true, "k1", scope.full);
    try t.expect(std.mem.indexOf(u8, owner_status.body, "\"enabled\":true") != null);
    try t.expect(std.mem.indexOf(u8, owner_status.body, "\"message\":\"ok\"") != null);
}

test "myelin server: a detached engine serves disabled status and an empty landscape, never another server's records" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var attached: Engine = .{};
    const observed = try serve(&attached, t.allocator, t.io);
    defer observed.deinit();
    if (comptime myelin_opts.enabled) {
        observed.config.allow_myelin_install = true;
        const body = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_9\"}}", .{env_a}));
        const rec = try call(observed, a, "POST", "/v1/myelin/install", body, true, "k1", scope.full);
        try t.expectEqual(@as(u16, 200), rec.status);
        const owner = try call(observed, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
        try t.expectEqual(@as(u16, 200), owner.status);
        try t.expect(std.mem.indexOf(u8, owner.body, "\"allele_id\":\"al_9\"") != null);
    }
    // The same process, a server whose engine has no Myelin API: no enabled console, no earlier records.
    var detached: Engine = .{ .myelin = false };
    const plain = try serve(&detached, t.allocator, t.io);
    defer plain.deinit();
    const status = try call(plain, a, "GET", "/v1/myelin/hive/status", "", true, "k1", scope.full);
    try t.expectEqual(@as(u16, if (comptime myelin_opts.enabled) 200 else 404), status.status);
    if (comptime myelin_opts.enabled) {
        try t.expect(std.mem.indexOf(u8, status.body, "\"enabled\":false") != null);
        try t.expect(std.mem.indexOf(u8, status.body, "\"mode\":\"baseline\"") != null);
        for ([_][]const u8{ "/v1/myelin/hive/landscape", "/v1/myelin/hive/landscape?env=" ++ env_a }) |path| {
            const empty = try call(plain, a, "GET", path, "", true, "k1", scope.full);
            try t.expectEqual(@as(u16, 501), empty.status);
            try t.expect(std.mem.indexOf(u8, empty.body, "al_9") == null);
            try t.expect(std.mem.indexOf(u8, empty.body, "\"enabled\":true") == null);
        }
    } else {
        try t.expectEqual(@as(u16, 404), (try call(plain, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full)).status);
    }
}

test "myelin server: a present partner must be a non-empty id string, and every other JSON type is refused before install" {
    if (comptime !myelin_opts.enabled) return;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(&e, t.allocator, t.io);
    defer srv.deinit();
    srv.config.allow_myelin_install = true;

    // V4's P2 finding: `partner` accepted any JSON value, so `{"partner":true}` typed its id from a bool.
    for ([_][]const u8{ "123", "true", "[]", "{}", "null", "\"\"" }) |partner| {
        const obs = try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_1\",\"partner\":{s}}}", .{ env_a, partner });
        const refused = try call(srv, a, "POST", "/v1/myelin/install", try installBody(a, obs), true, "k1", scope.full);
        try t.expectEqual(@as(u16, 400), refused.status);
        try t.expect(std.mem.indexOf(u8, refused.body, "landscape record") != null);
    }
    try t.expectEqual(@as(u32, 0), e.installs); // refused before ma.installJson, never after

    // The one accepted shape still installs and is recorded: an absent partner is allele-only, a string one a pair.
    for ([_][]const u8{
        try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_1\"}}", .{env_a}),
        try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"al_1\",\"partner\":\"al_2\"}}", .{env_a}),
    }) |obs| {
        try t.expectEqual(@as(u16, 200), (try call(srv, a, "POST", "/v1/myelin/install", try installBody(a, obs), true, "k1", scope.full)).status);
    }
    try t.expectEqual(@as(u32, 2), e.installs);
    const land = try call(srv, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
    try t.expect(std.mem.indexOf(u8, land.body, "\"allele_id\":\"al_1\"") != null);
    try t.expect(std.mem.indexOf(u8, land.body, "\"allele_a\":\"al_1\"") != null);
}

test "myelin server: an exactness refusal is one exactness failure, and a generic refusal writes no landscape record" {
    if (comptime !myelin_opts.enabled) return;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // The backend refuses on exactness: the install answers 200 and the landscape records the failure, never a sample.
    var exact: Engine = .{ .reply = "{\"ok\":false,\"installed\":false,\"bit_exact\":false,\"outcome\":\"exactness_failed\"}" };
    const toxic = try serve(&exact, t.allocator, t.io);
    defer toxic.deinit();
    toxic.config.allow_myelin_install = true;
    const body = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"xf_1\",\"partner\":\"xf_2\"}}", .{env_a}));
    try t.expectEqual(@as(u16, 200), (try call(toxic, a, "POST", "/v1/myelin/install", body, true, "k1", scope.full)).status);
    const land = try call(toxic, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
    try t.expectEqual(@as(u16, 200), land.status);
    for ([_][]const u8{ "\"exactness_failures\":1", "\"samples\":0", "\"status\":\"toxic\"", "\"allele_a\":\"xf_1\"" }) |needle| {
        try t.expect(std.mem.indexOf(u8, land.body, needle) != null);
    }
    try t.expect(std.mem.indexOf(u8, land.body, "\"status\":\"neutral\"") == null);
    try t.expect(std.mem.indexOf(u8, land.body, "\"samples\":1") == null);

    // A generic refusal is not fitness evidence: the install answers 200 and the landscape gains no allele or pair.
    var plain_backend: Engine = .{ .reply = "{\"ok\":false,\"installed\":false,\"outcome\":\"compile_error\"}" };
    const refused = try serve(&plain_backend, t.allocator, t.io);
    defer refused.deinit();
    refused.config.allow_myelin_install = true;
    const body_2 = try installBody(a, try std.fmt.allocPrint(a, "{{\"env\":\"{s}\",\"allele\":\"ce_1\",\"partner\":\"ce_2\"}}", .{env_a}));
    try t.expectEqual(@as(u16, 200), (try call(refused, a, "POST", "/v1/myelin/install", body_2, true, "k1", scope.full)).status);
    const none = try call(refused, a, "GET", "/v1/myelin/hive/landscape", "", true, "k1", scope.full);
    try t.expectEqual(@as(u16, 200), none.status);
    try t.expect(std.mem.indexOf(u8, none.body, "\"alleles\":[]") != null);
    try t.expect(std.mem.indexOf(u8, none.body, "\"pairs\":[]") != null);
    try t.expect(std.mem.indexOf(u8, none.body, "ce_1") == null);
    try t.expect(std.mem.indexOf(u8, none.body, "ce_2") == null);
}
