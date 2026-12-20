//! /v1/myelin through the dispatcher: install only on a keyed server for an admin key, and no path probe.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const scope = @import("auth_scope.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const core = @import("core");
const hive_settings = core.myelin_hive_settings;
const hive_sync = core.myelin_hive_sync;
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

const Reply = struct { status: u16, body: []const u8 };

/// One POST through the dispatcher, as the connection thread hands it over after the key gate.
fn post(srv: *Server, a: Allocator, path: []const u8, body: []const u8, keyed: bool, scopes: scope.Scopes) !Reply {
    return postFrom(srv, a, path, body, "127.0.0.1", keyed, scopes);
}

fn postFrom(srv: *Server, a: Allocator, path: []const u8, body: []const u8, peer: []const u8, keyed: bool, scopes: scope.Scopes) !Reply {
    var wire: Wire = .{ .a = a };
    const headers = try a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
    var conn: http.Conn = .{ .fd = -1, .peer = peer, .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .auth_enabled = keyed, .key_scopes = scopes };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn get(srv: *Server, a: Allocator, path: []const u8, keyed: bool, scopes: scope.Scopes) !Reply {
    var wire: Wire = .{ .a = a };
    var conn: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = &.{}, .end = 0, .gpa = a, .version = "HTTP/1.1", .method = "GET", .path = path, .headers = &.{}, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .auth_enabled = keyed, .key_scopes = scopes };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn serve(e: *Engine) !*Server {
    const text = @import("embedding_protocol_test.zig").ByteText.model();
    return Server.init(t.allocator, t.io, e.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

test "myelin server: install compiles nothing without --myelin, API keys and an admin key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kernel = "{\"source\":\"kernel void tf_lane_reg() {}\",\"shape_id\":1,\"label\":\"mine\"}";
    var off: Engine = .{ .myelin = false };
    const plain = try serve(&off);
    defer plain.deinit();
    try t.expectEqual(@as(u16, 501), (try post(plain, a, "/v1/myelin/install", kernel, true, scope.full)).status);
    var e: Engine = .{};
    const srv = try serve(&e);
    defer srv.deinit();
    const keyless = try post(srv, a, "/v1/myelin/install", kernel, false, scope.full);
    try t.expectEqual(@as(u16, 403), keyless.status);
    try t.expect(std.mem.indexOf(u8, keyless.body, "keys_required") != null);
    const reader = try post(srv, a, "/v1/myelin/install", kernel, true, .{ .read = true, .inference = true });
    try t.expectEqual(@as(u16, 403), reader.status);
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
    const probe = try post(srv, a, "/v1/myelin/graph/inspect", "{\"dir\":\"/etc\"}", true, scope.full);
    try t.expectEqual(@as(u16, 400), probe.status);
    try t.expectEqual(@as(?[]const u8, null), e.inspected);
    try t.expectEqual(@as(u16, 200), (try post(srv, a, "/v1/myelin/graph/inspect", "{}", true, scope.full)).status);
    try t.expectEqualStrings("", e.inspected.?);
}

const hive_test_pub_hex = "23ac0770a1060241604a8e60a47166e3e5b4034d4ee321dbe19b342e85b21544";
const hive_test_manifest =
    "{\"payload\":{\"schema\":\"tensorfold.myelin.hive.v1\",\"privacy\":\"Off by default (both fetch and push). " ++
    "Strict zero-logs: no IP addresses, no request logs, no prompts, no model names, no weights, no user IDs " ++
    "\xe2\x80\x94 only chip type, quantization, and anonymous 0-ULP kernel schedules.\",\"chip_sku\":\"apple-m5-ultra-g17\"," ++
    "\"revision\":1,\"winners\":[{\"id\":\"a2adfa3ac058ddd72cb05c42f532d8ab2e6d4558c18af6288d8dad07ec066ff3\"," ++
    "\"quantization\":\"mlx_q4_g64\",\"codegen_rev\":\"myelin-v1\",\"op_kind\":\"day0_qmm\"," ++
    "\"shape_key\":\"m=1,n=4096,k=14336,g=64\",\"schedule_dna\":{\"epilogue\":\"none\",\"simdgroups\":4," ++
    "\"template_id\":7,\"tile_k\":64,\"tile_m\":16,\"tile_n\":64,\"unroll\":2,\"use_nax\":true}," ++
    "\"witness_digest\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"," ++
    "\"baseline_us\":100,\"candidate_us\":74.5,\"gain_pct\":25.5,\"confirmations\":1,\"revision\":1}]," ++
    "\"candidates\":[]},\"signed\":true,\"signature_ed25519\":" ++
    "\"798920f97f817098d04c9897998f0aaebff7ce5be2e87f41d21d481f97b0defca4f2e5c12f86533004c5c2fec75dcc81e898fc81220445a1dc98a3483083e60f\"," ++
    "\"public_key_ed25519\":\"23ac0770a1060241604a8e60a47166e3e5b4034d4ee321dbe19b342e85b21544\"}";

const HiveMockTransport = struct {
    calls: u32 = 0,
    fn transport(self: *HiveMockTransport) hive_sync.Transport {
        return .{ .ctx = self, .send_fn = sendFn };
    }
    fn sendFn(ctx: *anyopaque, a: Allocator, _: hive_sync.TransportRequest) anyerror!hive_sync.TransportResponse {
        const self: *HiveMockTransport = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        return .{ .status = 200, .body = try a.dupe(u8, hive_test_manifest) };
    }
};

test "myelin server: GET /v1/myelin/status exposes read-only hive block and POST /v1/myelin/hive/sync gates" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const cfg_path = try std.fs.path.join(a, &.{ root, "tensorfold", "settings.json" });

    // 1. Disabled engine returns 501 on POST /v1/myelin/hive/sync and includes hive block on status.
    var off_eng: Engine = .{ .myelin = false };
    const plain = try serve(&off_eng);
    defer plain.deinit();
    plain.myelin_hive.config_path_override = cfg_path;
    plain.myelin_hive.hub_offline_override = false;
    try t.expectEqual(@as(u16, 501), (try post(plain, a, "/v1/myelin/hive/sync", "{}", true, scope.full)).status);
    const plain_st = try get(plain, a, "/v1/myelin/status", true, scope.full);
    try t.expectEqual(@as(u16, 200), plain_st.status);
    try t.expect(std.mem.indexOf(u8, plain_st.body, "\"hive\":{\"mode\":\"off\"") != null);
    try t.expect(std.mem.indexOf(u8, plain_st.body, "\"zero_logs\":true") != null);

    // 2. Enabled myelin server: auth, off-by-default 409, confidential 409, offline 409, opted-in 200.
    var eng: Engine = .{};
    const srv = try serve(&eng);
    defer srv.deinit();
    var mock: HiveMockTransport = .{};
    var pub_key: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&pub_key, hive_test_pub_hex);
    srv.myelin_hive.config_path_override = cfg_path;
    srv.myelin_hive.chip_sku_override = "apple-m5-ultra-g17";
    srv.myelin_hive.hub_offline_override = false;
    srv.myelin_hive.transport_override = mock.transport();
    srv.myelin_hive.pinned_pub_key = pub_key;

    // Non-admin key refused (403); non-loopback keyless caller refused (403).
    try t.expectEqual(@as(u16, 403), (try post(srv, a, "/v1/myelin/hive/sync", "{}", true, .{ .read = true, .inference = true })).status);
    try t.expectEqual(@as(u16, 403), (try postFrom(srv, a, "/v1/myelin/hive/sync", "{}", "2001:db8::9", false, scope.full)).status);

    // Mode off (default) returns 409 and makes ZERO network calls.
    const r_off = try post(srv, a, "/v1/myelin/hive/sync", "{}", true, scope.full);
    try t.expectEqual(@as(u16, 409), r_off.status);
    try t.expect(std.mem.indexOf(u8, r_off.body, "hive_mode_off") != null);
    try t.expectEqual(@as(u32, 0), mock.calls);

    // Opt in via saved settings -> --confidential still blocks with 409 and ZERO calls.
    try hive_settings.save(a, t.io, cfg_path, .{ .mode = .fetch, .interval_minutes = 30 });
    srv.config.confidential = true;
    const r_conf = try post(srv, a, "/v1/myelin/hive/sync", "{}", true, scope.full);
    try t.expectEqual(@as(u16, 409), r_conf.status);
    try t.expect(std.mem.indexOf(u8, r_conf.body, "hive_confidential_blocked") != null);
    try t.expectEqual(@as(u32, 0), mock.calls);
    const st_conf = try get(srv, a, "/v1/myelin/status", true, scope.full);
    try t.expect(std.mem.indexOf(u8, st_conf.body, "\"effective_mode\":\"off\"") != null);
    srv.config.confidential = false;

    // HF_HUB_OFFLINE blocks with 409 and ZERO calls.
    srv.myelin_hive.hub_offline_override = true;
    const r_hub_off = try post(srv, a, "/v1/myelin/hive/sync", "{}", true, scope.full);
    try t.expectEqual(@as(u16, 409), r_hub_off.status);
    try t.expectEqual(@as(u32, 0), mock.calls);
    srv.myelin_hive.hub_offline_override = false;

    // Opted in, non-confidential, online -> verifies signed manifest and advances last_revision!
    const r_ok = try post(srv, a, "/v1/myelin/hive/sync", "{}", true, scope.full);
    try t.expectEqual(@as(u16, 200), r_ok.status);
    try t.expectEqual(@as(u32, 1), mock.calls);
    try t.expect(std.mem.indexOf(u8, r_ok.body, "\"last_revision\":1") != null);
    try t.expect(std.mem.indexOf(u8, r_ok.body, "\"zero_logs\":true") != null);
    const st_after = try get(srv, a, "/v1/myelin/status", true, scope.full);
    try t.expect(std.mem.indexOf(u8, st_after.body, "\"last_revision\":1") != null);
}
