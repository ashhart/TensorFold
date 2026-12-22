const std = @import("std");
const routes = @import("myelin_hive_routes.zig");
const support = @import("myelin_hive_routes_test_support.zig");
const t = std.testing;
const Fake = support.Fake;

fn request(fake: *Fake, req: routes.Request, status: u16) !void {
    var response = try routes.dispatch(t.allocator, fake.handler(), req);
    defer response.deinit(t.allocator);
    try t.expectEqual(status, response.status);
    var doc = try std.json.parseFromSlice(std.json.Value, t.allocator, response.body, .{});
    defer doc.deinit();
    try t.expect(doc.value == .object);
}

test "security: shipped UI paths, methods and bodies dispatch without an external rewrite" {
    var fake = Fake{};
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "config", "{\"auto_pull\":true}" },                           .{ "tick", "{\"force_sync\":true}" },
        .{ "sync", "{\"chip\":\"metal\"}" },                             .{ "publish", "{\"open_id\":7}" },
        .{ "verify", "{\"genome_id\":\"g1\",\"force_if_exact\":true}" },
    };
    try request(&fake, .{ .method = "GET", .path = "/api/myelin/hive/status" }, 200);
    for (cases) |case| {
        var buf: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "/api/myelin/hive/{s}", .{case[0]});
        try request(&fake, .{ .method = "POST", .path = path, .role = .owner, .body = case[1] }, 200);
        for ([_]routes.Role{ .member, .anonymous }) |role| {
            for ([_]bool{ true, false }) |auth| {
                var response = try routes.dispatch(t.allocator, fake.handler(), .{
                    .method = "POST",
                    .path = path,
                    .role = role,
                    .auth_enabled = auth,
                    .body = case[1],
                });
                defer response.deinit(t.allocator);
                try t.expectEqual(@as(u16, 403), response.status);
                try t.expectEqualStrings("{\"ok\":false,\"error\":\"owner_required\"}", response.body);
            }
        }
    }
    try t.expect(fake.config.auto_pull and fake.tick_force and fake.verify_force);
    try t.expectEqual(@as(u32, 7), fake.publish_spec.open_id);
    try t.expectEqualStrings("metal", fake.sync_chip);
    for ([_][]const u8{
        "/api//myelin/hive/status/?refresh=1", "/v1/myelin/hive/status?x=%2e%2e", "/v1//myelin/hive/status/",
    }) |path| try request(&fake, .{ .method = "GET", .path = path }, 200);
    for ([_][]const u8{
        "/api/myelin/hive/%2e%2e/status",  "/v1/myelin/hive/%2E%2E/status", "/api/myelin/hive/%73tatus",
        "/v1/myelin/hive/status#fragment", "/v1/myelin/hive/status?x=\r\n", "/v1/myelin/hive/./status",
    }) |path| try request(&fake, .{ .method = "GET", .path = path }, if (std.mem.indexOf(u8, path, "/./") != null) 404 else 400);
}

test "security: URL authority and address bypass matrix" {
    const denied = [_][]const u8{
        "https://evil.com\x40localhost",    "https://127" ++ ".0.0.1\x40evil.com",    "https://evil.com%40localhost",
        "https://[::ffff:127" ++ ".0.0.1]", "https://[::ffff:169" ++ ".254.169.254]", "https://[::ffff:7f00:1]",
        "https://0" ++ ".0.0.0",            "https://100" ++ ".64.0.0",               "https://100" ++ ".127.255.255",
        "https://169" ++ ".254.169.254",    "https://10" ++ ".1.2.3",                 "https://172" ++ ".16.0.1",
        "https://172" ++ ".31.255.255",     "https://192" ++ ".168.1.1",              "https://[fe80::1]",
        "https://[fc00::1]",                "https://[fd00::1]",                      "https://[::]",
        "https://[::2]",                    "https://[fe80::1%25eth0]",               "https://[1:::2]",
        "https://[2002:7f00:1::]",          "http://2130706433/",                     "https://2130706433/",
        "http://0x7f000001/",               "https://0x7f000001/",                    "https://0177.0.0.1/",
        "https://127.1/",                   "https://127" ++ ".0.0.2",                "https://127" ++ ".0.0.1.",
        "https://localhost.",               "https://hive.example.org.",              "https://sub.localhost",
        "https://service.internal",         "https://node.local",                     "http://hive.example.org",
        "HTTPS://hive.example.org\n",       " https://hive.example.org",              "https://hi\t.example.org",
        "https://hive.example.org/\x00",    "https://hive.example.org\\x",            "https://host:0",
        "https://host:65536",               "https://host:",                          "https://[::1]evil",
        "ftp://localhost",                  "https://",                               "https://hive.example.org/\x7f",
    };
    for (denied) |url| {
        try t.expect(!routes.registryUrlAllowed(url));
        const body = try std.json.Stringify.valueAlloc(t.allocator, .{ .registry_url = url }, .{});
        defer t.allocator.free(body);
        var fake = Fake{};
        try request(&fake, .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = body }, 400);
        try t.expect(!fake.configured);
    }
    for ([_][]const u8{
        "",                              "http://localhost",      "HTTP://LOCALHOST:8787",          "http://127" ++ ".0.0.1",       "http://[::1]:8787",
        "HTTPS://hive.example.org/path", "https://8" ++ ".8.8.8", "https://[2606:4700:4700::1111]", "https://100" ++ ".63.255.255", "https://100" ++ ".128.0.1",
        "https://172" ++ ".32.0.1",
    }) |url| try t.expect(routes.registryUrlAllowed(url));
    var long: [routes.max_registry_url_bytes + 1]u8 = @splat('/');
    const prefix = "https://hive.example.org";
    @memcpy(long[0..prefix.len], prefix);
    const body = try std.json.Stringify.valueAlloc(t.allocator, .{ .registry_url = &long }, .{});
    defer t.allocator.free(body);
    var fake = Fake{};
    try request(&fake, .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = body }, 400);
}

test "security: authenticated public status removes internal details" {
    var fake = Fake{};
    fake.message = "private-marker";
    fake.daemon.last_error = "private-marker";
    fake.daemon.last_model_key = "private-marker";
    fake.config.registry_url = "https://hive.example.org/?token=private-marker";
    fake.verifications[0].outcome = "private-marker";
    for ([_]routes.Role{ .anonymous, .member }) |role| {
        var response = try routes.dispatch(t.allocator, fake.handler(), .{
            .method = "GET",
            .path = "/v1/myelin/hive/status",
            .role = role,
            .auth_enabled = true,
        });
        defer response.deinit(t.allocator);
        try t.expect(std.mem.indexOf(u8, response.body, "private-marker") == null);
    }
    var owner = try routes.dispatch(t.allocator, fake.handler(), .{
        .method = "GET",
        .path = "/api/myelin/hive/status",
        .role = .owner,
        .auth_enabled = true,
    });
    defer owner.deinit(t.allocator);
    try t.expect(std.mem.indexOf(u8, owner.body, "private-marker") != null);
}

test "security: duplicate keys, invalid Unicode, trailing JSON and non-finite config are refused" {
    const malformed = [_][]const u8{
        "{\"auto_pull\":false,\"auto_pull\":true}", "{\"auto_pull\":false,\"auto_\\u0070ull\":true}",
        "{\"x\":\"\\ud800\"}",                      "{\"x\":\"\\udfff\"}",
        "{\"x\":\"\xff\"}",                         "{\"x\":\"\x01\"}",
        "{}{}",                                     "{} garbage",
        "{\"idle_cadence_s\":NaN}",                 "{\"idle_cadence_s\":Infinity}",
    };
    var fake = Fake{};
    for (malformed) |body| try request(&fake, .{
        .method = "POST",
        .path = "/api/myelin/hive/config",
        .role = .owner,
        .body = body,
    }, 400);
    for ([_][]const u8{
        "{\"idle_cadence_s\":1e999}",                            "{\"idle_cadence_s\":-1e999}",             "{\"thermal_budget_ms_per_min\":1e999}",
        "{\"idle_cadence_s\":\"NaN\"}",                          "{\"thermal_budget_ms_per_min\":\"Inf\"}", "{\"idle_cadence_s\":18446744073709551616}",
        "{\"thermal_budget_ms_per_min\":-18446744073709551616}",
    }) |body| try request(&fake, .{
        .method = "POST",
        .path = "/api/myelin/hive/config",
        .role = .owner,
        .body = body,
    }, 400);
    try t.expect(!fake.configured);
    try request(&fake, .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = "{\"idle_cadence_s\":1e20,\"thermal_budget_ms_per_min\":-1e20}" }, 200);
    try t.expectEqual(@as(f64, 600), fake.config.idle_cadence_s);
    try t.expectEqual(@as(f64, 200), fake.config.thermal_budget_ms_per_min);
    const body = try t.allocator.alloc(u8, routes.max_body_bytes + 1);
    defer t.allocator.free(body);
    @memset(body, ' ');
    @memcpy(body[0..2], "{}");
    try request(&fake, .{ .method = "POST", .path = "/api/myelin/hive/tick", .role = .owner, .body = body }, 413);
    try request(&fake, .{ .method = "POST", .path = "/api/myelin/hive/tick", .role = .owner, .body = body[0..routes.max_body_bytes] }, 200);
    var id: [65]u8 = @splat('a');
    try t.expect(routes.validGenomeId(id[0..64]));
    try t.expect(!routes.validGenomeId(&id) and !routes.validGenomeId("") and !routes.validGenomeId("%2e%2e"));
    fake.message = "quotes\" slash\\ tab\t newline\n nul\x00 emoji\xf0\x9f\x98\x80";
    try request(&fake, .{ .method = "GET", .path = "/api/myelin/hive/status" }, 200);
}

fn allocationCase(a: std.mem.Allocator, req: routes.Request, message: []const u8) !void {
    var fake = Fake{ .message = message };
    var response = try routes.dispatch(a, fake.handler(), req);
    defer response.deinit(a);
}

fn allocationSweep(req: routes.Request, message: []const u8) !void {
    // Refuse in-place growth so the allocation count cannot depend on backing allocator placement.
    var stable = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(stable.allocator(), allocationCase, .{ req, message });
    try t.expectEqual(stable.allocated_bytes, stable.freed_bytes);
}

test "security: direct allocator and exhaustive allocation failures cover happy and error responses" {
    const cases = [_]routes.Request{
        .{ .method = "GET", .path = "/api/myelin/hive/status" },
        .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = "{\"auto_pull\":true}" },
        .{ .method = "POST", .path = "/api/myelin/hive/tick", .role = .owner, .body = "{}" },
        .{ .method = "POST", .path = "/api/myelin/hive/sync", .role = .owner, .body = "{\"chip\":\"m\"}" },
        .{ .method = "POST", .path = "/api/myelin/hive/publish", .role = .owner, .body = "{\"all\":true}" },
        .{ .method = "POST", .path = "/api/myelin/hive/verify", .role = .owner, .body = "{\"genome_id\":\"g1\"}" },
        .{ .method = "POST", .path = "/api/myelin/hive/tick" },
        .{ .method = "GET", .path = "/api/myelin/hive/missing" },
        .{ .method = "PUT", .path = "/api/myelin/hive/config" },
        .{ .method = "GET", .path = "/api/myelin/hive/%2e%2e/status" },
        .{ .method = "POST", .path = "/api/myelin/hive/tick", .role = .owner, .body = "{broken" },
        .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = "{\"auto_pull\":true,\"auto_pull\":false}" },
        .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = "{\"registry_url\":\"http://evil.example\"}" },
        .{ .method = "POST", .path = "/api/myelin/hive/config", .role = .owner, .body = "{\"registry_url\":\"https://hive.example.org/path\"}" },
        .{ .method = "POST", .path = "/api/myelin/hive/tick", .role = .owner, .body = "[]" },
    };
    for (cases) |req| {
        allocationSweep(req, "ready") catch |err| {
            std.debug.print("allocation sweep: {s} {s}: {t}\n", .{ req.path, req.body, err });
            return err;
        };
    }
    const message = try t.allocator.alloc(u8, routes.max_response_bytes);
    defer t.allocator.free(message);
    @memset(message, '\n');
    const req = routes.Request{ .method = "GET", .path = "/v1/myelin/hive/status" };
    try allocationSweep(req, message);
    var fake = Fake{ .message = message };
    var capped = try routes.dispatch(t.allocator, fake.handler(), req);
    defer capped.deinit(t.allocator);
    try t.expectEqual(@as(u16, 500), capped.status);
    try t.expectEqualStrings("{\"ok\":false,\"error\":\"response_too_large\"}", capped.body);
}

test "security: all mutation callback failures use a redacted error and free responses" {
    var fake = Fake{ .fail = true };
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "config", "{}" },              .{ "tick", "{}" },                       .{ "sync", "{}" },
        .{ "publish", "{\"all\":true}" }, .{ "verify", "{\"genome_id\":\"g1\"}" },
    };
    for (cases) |case| {
        var buf: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "/api/myelin/hive/{s}", .{case[0]});
        var response = try routes.dispatch(t.allocator, fake.handler(), .{
            .method = "POST",
            .path = path,
            .role = .owner,
            .body = case[1],
        });
        defer response.deinit(t.allocator);
        try t.expectEqual(@as(u16, 500), response.status);
        try t.expectEqualStrings("{\"ok\":false,\"error\":\"internal_error\"}", response.body);
    }
}

const OneShotAllocator = struct {
    failing: t.FailingAllocator,

    fn allocator(self: *OneShotAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *OneShotAllocator = @ptrCast(@alignCast(ctx));
        const result = self.failing.allocator().rawAlloc(len, alignment, ra);
        if (result == null) self.failing.fail_index = std.math.maxInt(usize);
        return result;
    }
    fn resize(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) bool {
        return false;
    }
    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *OneShotAllocator = @ptrCast(@alignCast(ctx));
        self.failing.allocator().rawFree(memory, alignment, ra);
    }
};

test "security: transient parser allocation failure remains OutOfMemory rather than invalid JSON" {
    const req = routes.Request{ .method = "POST", .path = "/v1/myelin/hive/config", .role = .owner, .body = "{\"registry_url\":\"https://hive.example.org\",\"auto_pull\":true}" };
    var count = OneShotAllocator{ .failing = t.FailingAllocator.init(t.allocator, .{}) };
    try allocationCase(count.allocator(), req, "ready");
    for (0..count.failing.alloc_index) |index| {
        var once = OneShotAllocator{ .failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = index }) };
        try t.expectError(error.OutOfMemory, allocationCase(once.allocator(), req, "ready"));
        try t.expectEqual(once.failing.allocated_bytes, once.failing.freed_bytes);
    }
}
