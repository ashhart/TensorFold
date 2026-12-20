//! Production server wiring regression tests: CLI flag, listen-fd, router, and serve.run startup gate.
const std = @import("std");
const api = @import("engine_api");
const cli = @import("cli.zig");
const drain_test = @import("drain_test.zig");
const router_args = @import("router/args.zig");
const serve = @import("serve.zig");

const StubEngine = struct {
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .name = "stub" };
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
    pub fn engine(self: *StubEngine) api.Engine {
        return .{ .ctx = self, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
};

test "security: server CLI and router CLI parse --require-api-key and refuse it beside --listen-fd" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};

    const parsed = try cli.parse(a, &.{ "/models/demo", "--require-api-key", "--api-key", "sk-1" }, &u);
    try std.testing.expect(parsed.require_api_key);
    try std.testing.expectEqual(@as(usize, 1), parsed.api_key.len);

    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "/models/demo", "--require-api-key=yes" }, &u));
    if (@import("builtin").os.tag != .windows) {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "/models/demo", "--listen-fd", "3", "--require-api-key" }, &u));
        try std.testing.expect(std.mem.indexOf(u8, u.message, "--require-api-key") != null);
    }

    const rparsed = try router_args.parse(a, &.{ "--router", "--host", "127.0.0.1", "--require-api-key" }, &u);
    try std.testing.expect(rparsed.require_api_key);
    try std.testing.expectError(error.Usage, router_args.parse(a, &.{ "--router", "--require-api-key=1" }, &u));
}

test "security: serve.run refuses keyless non-loopback and keyless --require-api-key before opening sockets" {
    var stub_eng: StubEngine = .{};
    var stub_txt: drain_test.TestText = .{};
    var env = std.process.Environ.Map.init(std.testing.allocator);
    defer env.deinit();

    const listen_guard = struct {
        var opened: std.atomic.Value(bool) = .init(false);
        fn onListen(_: u16) void {
            opened.store(true, .release);
        }
    };
    listen_guard.opened.store(false, .release);

    const setup: serve.Setup = .{
        .engine = stub_eng.engine(),
        .text = stub_txt.text(),
        .served = "demo",
        .environ = &env,
        .on_listen = listen_guard.onListen,
    };

    const lan_rc = serve.run(std.testing.allocator, std.testing.io, .{ .host = "0.0.0.0", .port = 0 }, setup);
    try std.testing.expectEqual(@as(u8, 2), lan_rc);
    try std.testing.expect(!listen_guard.opened.load(.acquire));

    const req_rc = serve.run(std.testing.allocator, std.testing.io, .{ .host = "127.0.0.1", .port = 0, .require_api_key = true }, setup);
    try std.testing.expectEqual(@as(u8, 2), req_rc);
    try std.testing.expect(!listen_guard.opened.load(.acquire));

    try env.put("TENSORFOLD_API_KEY", " , \t , ");
    const blank_env_rc = serve.run(std.testing.allocator, std.testing.io, .{ .host = "0.0.0.0", .port = 0 }, setup);
    try std.testing.expectEqual(@as(u8, 2), blank_env_rc);
    try std.testing.expect(!listen_guard.opened.load(.acquire));
}

test "security: validated auth.Store state drives loopback-open vs key-protected startup decisions" {
    const auth = @import("auth.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";

    var empty_store = try auth.Store.init(std.testing.allocator, &.{}, " , ", null, false, &problem);
    defer empty_store.deinit();
    try std.testing.expect(!empty_store.enabled());

    const open = auth.loopback_policy.evaluateValidated(.{
        .host = "127.0.0.1",
        .port = 8080,
        .key_store_enabled = empty_store.enabled(),
        .resolved_ip = .{ .ip4 = .loopback(8080) },
    });
    try std.testing.expectEqual(auth.loopback_policy.Decision{ .allow = .loopback_open }, open);
    const open_banner = try auth.loopback_policy.formatBannerLine(a, "127.0.0.1", 8080, false, open.allow);
    try std.testing.expect(std.mem.indexOf(u8, open_banner, "loopback-open") != null);

    var keyed_store = try auth.Store.init(std.testing.allocator, &.{"sk-live-key"}, "", null, false, &problem);
    defer keyed_store.deinit();
    try std.testing.expect(keyed_store.enabled());

    const net_ok = auth.loopback_policy.evaluateValidated(.{
        .host = "0.0.0.0",
        .port = 9000,
        .key_store_enabled = keyed_store.enabled(),
        .require_api_key = true,
        .resolved_ip = .{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = 9000 } },
    });
    try std.testing.expectEqual(auth.loopback_policy.Decision{ .allow = .key_protected_network }, net_ok);
    const net_banner = try auth.loopback_policy.formatBannerLine(a, "0.0.0.0", 9000, false, net_ok.allow);
    try std.testing.expect(std.mem.indexOf(u8, net_banner, "key-protected") != null);
}

test "security: single-resolve binds the evaluated IpAddress once and refuses when resolution fails" {
    const auth = @import("auth.zig");
    const FlakyResolver = struct {
        calls: usize = 0,
        fn resolve(self: *@This(), port: u16) ?std.Io.net.IpAddress {
            self.calls += 1;
            return if (self.calls == 1) .{ .ip4 = .loopback(port) } else null;
        }
    };
    var resolver: FlakyResolver = .{};

    // First resolution succeeds: auth evaluates it and openTcpAddress binds the same IP without a second resolve.
    const first_ip = resolver.resolve(0);
    const d1 = auth.loopback_policy.evaluateValidated(.{
        .host = "localhost",
        .port = 0,
        .key_store_enabled = false,
        .resolved_ip = first_ip,
    });
    try std.testing.expectEqual(auth.loopback_policy.Decision{ .allow = .loopback_open }, d1);
    const lis = serve.openTcpAddress("localhost", first_ip.?) orelse return error.TestUnexpectedResult;
    defer lis.close();
    try std.testing.expectEqual(@as(usize, 1), resolver.calls);
    const bound = lis.boundAddress() orelse return error.TestUnexpectedResult;
    try std.testing.expect(auth.loopback_policy.isLoopbackIp(bound));

    // Second resolution fails: evaluateValidated fails closed instead of falling back to local.
    const second_ip = resolver.resolve(0);
    const d2 = auth.loopback_policy.evaluateValidated(.{
        .host = "localhost",
        .port = 0,
        .key_store_enabled = false,
        .resolved_ip = second_ip,
    });
    try std.testing.expectEqual(auth.loopback_policy.Decision{ .refuse = .unresolvable_host }, d2);

    // serve.resolveHost keeps the localhost -> 127.0.0.1 pin without needing external DNS.
    const pinned = serve.resolveHost(std.testing.io, "localhost", 8080) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(std.Io.net.IpAddress{ .ip4 = .loopback(8080) }, pinned);
}
