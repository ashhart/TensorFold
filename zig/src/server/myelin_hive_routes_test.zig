const std = @import("std");
const routes = @import("myelin_hive_routes.zig");
const t = std.testing;
const support = @import("myelin_hive_routes_test_support.zig");
const Fake = support.Fake;
const call = support.call;
const parse = support.parse;
const field = support.field;
const str = support.str;
const num = support.num;
const expectErrorBody = support.expectErrorBody;

test {
    _ = @import("myelin_hive_routes_security_test.zig");
}

test "status: operator console JSON shape matches myelinApi and redacts errors for non-owners" {
    var fake = Fake{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const owner = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .owner, .auth_enabled = true });
    try t.expectEqual(@as(u16, 200), owner.status);
    const doc = try parse(a, owner.body);
    try t.expect((try field(doc, "enabled")).bool);
    try t.expectEqualStrings("ready", try str(try field(doc, "message")));
    try t.expectEqualStrings("publisher", try str(try field(doc, "publisher_pubkey")));
    const pinned = try field(doc, "pinned_publishers");
    try t.expectEqual(@as(usize, 1), pinned.array.items.len);
    try t.expectEqualStrings("pinned-key", try str(pinned.array.items[0]));
    const cfg = try field(doc, "config");
    for ([_][]const u8{ "registry_url", "auto_pull", "auto_publish", "auto_activate_verified", "idle_cadence_s", "thermal_budget_ms_per_min" }) |key|
        try t.expect((try field(cfg, key)) != .null);
    const daemon = try field(doc, "daemon");
    for ([_][]const u8{ "running", "ticks", "last_tick_ts", "last_sync_ts", "auto_activated", "auto_published", "budget_used_ms_last_60s", "budget_cap_ms_per_min", "budget_throttled", "last_error", "last_model_key" }) |key|
        try t.expect((try field(daemon, key)) != .null);
    try t.expectEqual(@as(i64, 1), (try field(doc, "total_genomes")).integer);
    try t.expectEqual(@as(i64, 1), (try field(doc, "matched_genomes")).integer);
    try t.expectEqual(@as(i64, 2), (try field(doc, "peers_connected")).integer);
    const genomes = (try field(doc, "genomes")).array.items;
    try t.expectEqual(@as(usize, 1), genomes.len);
    for ([_][]const u8{ "genome_id", "published_at", "publisher_pubkey", "signed", "verifications", "source_origin", "matches_live" }) |key|
        try t.expect((try field(genomes[0], key)) != .null);
    const verifs = (try field(doc, "recent_verifications")).array.items;
    try t.expectEqual(@as(usize, 1), verifs.len);
    for ([_][]const u8{ "ts", "genome_id", "target", "outcome", "installed", "bit_exact", "compile_ms", "total_ms", "gain_pct", "tx_id" }) |key|
        try t.expect((try field(verifs[0], key)) != .null);
    const member = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .member, .auth_enabled = true });
    try t.expectEqual(@as(u16, 200), member.status);
    try t.expect(std.mem.indexOf(u8, member.body, "internal secret") == null);
    try t.expect(std.mem.indexOf(u8, member.body, "ready") == null);
    const member_doc = try parse(a, member.body);
    try t.expectEqualStrings("", try str(try field(member_doc, "message")));
    try t.expectEqualStrings("", try str(try field(try field(member_doc, "daemon"), "last_error")));
    const open = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .anonymous, .auth_enabled = false });
    try t.expect(std.mem.indexOf(u8, open.body, "internal secret") != null);
}

test "routing: owner-only mutations, wrong methods, unknown routes and path normalization" {
    var fake = Fake{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mutations = [_]struct { []const u8, []const u8 }{
        .{ "/v1/myelin/hive/config", "{}" },
        .{ "/v1/myelin/hive/tick", "{}" },
        .{ "/v1/myelin/hive/sync", "{}" },
        .{ "/v1/myelin/hive/publish", "{\"all\":true}" },
        .{ "/v1/myelin/hive/verify", "{\"genome_id\":\"g1\"}" },
    };
    for (mutations) |m| {
        for ([_]routes.Role{ .member, .anonymous }) |role| {
            const ans = try call(&fake, a, .{ .method = "POST", .path = m[0], .role = role, .body = m[1] });
            try expectErrorBody(ans, 403, "owner_required");
        }
        const wrong_get = try call(&fake, a, .{ .method = "GET", .path = m[0], .role = .owner });
        try expectErrorBody(wrong_get, 405, "method_not_allowed");
        const wrong_put = try call(&fake, a, .{ .method = "PUT", .path = m[0], .role = .owner, .body = m[1] });
        try expectErrorBody(wrong_put, 405, "method_not_allowed");
    }
    try t.expectEqual(@as(u32, 0), configureCallCount(&fake));
    const status_post = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/status", .role = .owner, .body = "{}" });
    try expectErrorBody(status_post, 405, "method_not_allowed");
    const missing = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/nope", .role = .owner, .body = "{}" });
    try expectErrorBody(missing, 404, "not_found");
    for ([_][]const u8{ "/v1/myelin/hive/../hive/status", "/v1/myelin/hive/status\x00", "/v1/myelin/hive/\x01status", "v1/myelin/hive/status" }) |bad| {
        const ans = try call(&fake, a, .{ .method = "GET", .path = bad, .role = .owner });
        try expectErrorBody(ans, 400, "invalid_path");
    }
    const normalized = try call(&fake, a, .{ .method = "GET", .path = "/v1//myelin/hive/status/", .role = .owner });
    try t.expectEqual(@as(u16, 200), normalized.status);
}

fn configureCallCount(f: *const Fake) u32 {
    return @intFromBool(f.configured) + f.tick_calls + f.sync_calls + f.publish_calls + f.verify_calls;
}

test "limits: every mutation caps bodies at 64 KiB and refuses malformed JSON with 400" {
    var fake = Fake{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const paths = [_][]const u8{ "/v1/myelin/hive/config", "/v1/myelin/hive/tick", "/v1/myelin/hive/sync", "/v1/myelin/hive/publish", "/v1/myelin/hive/verify" };
    const big = try a.alloc(u8, routes.max_body_bytes + 1);
    @memset(big, 'x');
    for (paths) |path| {
        const ans = try call(&fake, a, .{ .method = "POST", .path = path, .role = .owner, .body = big });
        try expectErrorBody(ans, 413, "body_too_large");
        const bad = try call(&fake, a, .{ .method = "POST", .path = path, .role = .owner, .body = "{not json" });
        try expectErrorBody(bad, 400, "invalid_json");
        const binary = try call(&fake, a, .{ .method = "POST", .path = path, .role = .owner, .body = "\xff\xfe" });
        try expectErrorBody(binary, 400, "invalid_json");
        const array = try call(&fake, a, .{ .method = "POST", .path = path, .role = .owner, .body = "[]" });
        try expectErrorBody(array, 400, "expected_object");
        for ([_][]const u8{ "{} trailing", "{} {}", "   " }) |trailing| {
            const bad_more = try call(&fake, a, .{ .method = "POST", .path = path, .role = .owner, .body = trailing });
            try expectErrorBody(bad_more, 400, "invalid_json");
        }
    }
    try t.expectEqual(@as(u32, 0), configureCallCount(&fake));
}

test "off: every mutation refuses with 409 while GET status stays readable" {
    var fake = Fake{ .enabled = false, .message = "the Myelin Hive is off" };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bodies = [_]struct { []const u8, []const u8 }{
        .{ "/v1/myelin/hive/config", "{}" },
        .{ "/v1/myelin/hive/tick", "{}" },
        .{ "/v1/myelin/hive/sync", "{}" },
        .{ "/v1/myelin/hive/publish", "{\"all\":true}" },
        .{ "/v1/myelin/hive/verify", "{\"genome_id\":\"g1\"}" },
    };
    for (bodies) |b| {
        const ans = try call(&fake, a, .{ .method = "POST", .path = b[0], .role = .owner, .body = b[1] });
        try expectErrorBody(ans, 409, "hive_disabled");
    }
    const status = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .owner });
    try t.expectEqual(@as(u16, 200), status.status);
    const doc = try parse(a, status.body);
    try t.expect(!(try field(doc, "enabled")).bool);
    try t.expectEqualStrings("the Myelin Hive is off", try str(try field(doc, "message")));
}

test "config: registry URL SSRF guard and clamping" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v4_loop = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ 127, 0, 0, 1 });
    const loop_url = try std.fmt.allocPrint(a, "http://{s}:8787", .{v4_loop});
    const allowed = [_][]const u8{
        "",
        "https://hive.example.org",
        "https://HIVE.example.org:8443/path",
        "http://localhost",
        "http://LOCALHOST:8787",
        loop_url,
        "http://[::1]:8787",
    };
    for (allowed) |url| try t.expect(routes.registryUrlAllowed(url));
    const v4_other = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ 10, 0, 0, 1 });
    const other_url = try std.fmt.allocPrint(a, "http://{s}", .{v4_other});
    const rejected = [_][]const u8{
        "http://localhost.evil.example",
        "http://localhost\x40evil.example",
        "http://localhost:99999",
        "http://",
        "https:///path",
        "https://user\x40host.example",
        "file:///etc/passwd",
        "ftp://localhost",
        "http://[::2]",
        "https://host\\x",
        other_url,
    };
    for (rejected) |url| try t.expect(!routes.registryUrlAllowed(url));
    var fake = Fake{};
    const patch = "{\"registry_url\":\"https://hive.example.org/\",\"auto_pull\":true,\"auto_publish\":true," ++
        "\"auto_activate_verified\":true,\"idle_cadence_s\":9999,\"thermal_budget_ms_per_min\":1}";
    const ans = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/config", .role = .owner, .body = patch });
    try t.expectEqual(@as(u16, 200), ans.status);
    try t.expect(fake.configured);
    try t.expectEqualStrings("https://hive.example.org", fake.config.registry_url);
    try t.expect(fake.config.auto_pull and fake.config.auto_publish and fake.config.auto_activate_verified);
    try t.expectEqual(@as(f64, 600.0), fake.config.idle_cadence_s);
    try t.expectEqual(@as(f64, 200.0), fake.config.thermal_budget_ms_per_min);
    const doc = try parse(a, ans.body);
    const cfg = try field(doc, "config");
    try t.expectEqualStrings("https://hive.example.org", try str(try field(cfg, "registry_url")));
    try t.expectApproxEqAbs(@as(f64, 600.0), try num(try field(cfg, "idle_cadence_s")), 0.001);
    try t.expectApproxEqAbs(@as(f64, 200.0), try num(try field(cfg, "thermal_budget_ms_per_min")), 0.001);
    const low = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/config", .role = .owner, .body = "{\"idle_cadence_s\":-5,\"thermal_budget_ms_per_min\":999999}" });
    try t.expectEqual(@as(u16, 200), low.status);
    try t.expectEqual(@as(f64, 2.0), fake.config.idle_cadence_s);
    try t.expectEqual(@as(f64, 60000.0), fake.config.thermal_budget_ms_per_min);
    var clean = Fake{};
    for (rejected) |url| {
        const quoted = try std.json.Stringify.valueAlloc(a, url, .{});
        const body = try std.fmt.allocPrint(a, "{{\"registry_url\":{s}}}", .{quoted});
        const bad = try call(&clean, a, .{ .method = "POST", .path = "/v1/myelin/hive/config", .role = .owner, .body = body });
        try expectErrorBody(bad, 400, "invalid_registry_url");
    }
    try t.expect(!clean.configured);
    for ([_][]const u8{ "{\"auto_pull\":\"yes\"}", "{\"idle_cadence_s\":true}", "{\"registry_url\":7}" }) |body| {
        const bad = try call(&clean, a, .{ .method = "POST", .path = "/v1/myelin/hive/config", .role = .owner, .body = body });
        try expectErrorBody(bad, 400, "invalid_config");
    }
}

test "mutations: tick, sync, publish and verify parse inputs and serialize results" {
    var fake = Fake{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tick = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/tick", .role = .owner, .body = "{\"force_sync\":true}" });
    try t.expectEqual(@as(u16, 200), tick.status);
    try t.expectEqual(@as(u32, 1), fake.tick_calls);
    try t.expect(fake.tick_force);
    const tick_doc = try parse(a, tick.body);
    try t.expect((try field(tick_doc, "ok")).bool);
    try t.expect(!(try field(tick_doc, "idle")).bool);
    try t.expectEqualStrings("metal", try str(try field(tick_doc, "chip")));
    try t.expectApproxEqAbs(@as(f64, 4.5), try num(try field(tick_doc, "budget_used_ms")), 0.001);
    const sync = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/sync", .role = .owner, .body = "{\"chip\":\"metal\",\"backend\":\"metal\"}" });
    try t.expectEqual(@as(u16, 200), sync.status);
    try t.expectEqualStrings("metal", fake.sync_chip);
    try t.expectEqualStrings("metal", fake.sync_backend);
    const sync_doc = try parse(a, sync.body);
    try t.expectEqual(@as(i64, 2), (try field(sync_doc, "imported")).integer);
    try t.expectEqual(@as(i64, 1), (try field(sync_doc, "rejected_tampered")).integer);
    try t.expectEqual(@as(usize, 2), (try field(sync_doc, "sources_checked")).array.items.len);
    const pub_ans = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/publish", .role = .owner, .body = "{\"shape_id\":3}" });
    try t.expectEqual(@as(u16, 200), pub_ans.status);
    try t.expectEqual(@as(u16, 200), pub_ans.status);
    try t.expectEqual(@as(u32, 3), fake.publish_spec.shape_id);
    const pub_doc = try parse(a, pub_ans.body);
    try t.expectEqualStrings("gen-1", try str(try field(pub_doc, "genome_id")));
    const pub_all = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/publish", .role = .owner, .body = "{\"all\":true}" });
    try t.expectEqual(@as(u16, 200), pub_all.status);
    try t.expect(fake.publish_spec.all);
    const before = fake.publish_calls;
    for ([_]struct { []const u8, []const u8 }{
        .{ "{\"shape_id\":true}", "shape_id and open_id must be whole numbers" },
        .{ "{}", "expected shape_id, open_id, or all=true" },
    }) |c| {
        const ref = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/publish", .role = .owner, .body = c[0] });
        try expectErrorBody(ref, 200, c[1]);
    }
    try t.expectEqual(before, fake.publish_calls);
    const verify = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/verify", .role = .owner, .body = "{\"genome_id\":\"gen_A-9\",\"force_if_exact\":true}" });
    try t.expectEqual(@as(u16, 200), verify.status);
    try t.expectEqual(@as(u32, 1), fake.verify_calls);
    try t.expect(fake.verify_force);
    try t.expectEqualStrings("gen_A-9", fake.verify_id);
    const verify_doc = try parse(a, verify.body);
    const rec = try field(verify_doc, "verification");
    try t.expectEqualStrings("verified", try str(try field(rec, "outcome")));
    try t.expect((try field(rec, "installed")).bool);
    try t.expectApproxEqAbs(@as(f64, 7.5), try num(try field(rec, "total_ms")), 0.001);
    try t.expectEqual(@as(i64, 3), (try field(rec, "tx_id")).integer);
}

test "verify: strict genome_id validation rejects traversal and malformed ids" {
    var fake = Fake{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect(routes.validGenomeId("gen_A-9"));
    const missing = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/verify", .role = .owner, .body = "{}" });
    try expectErrorBody(missing, 400, "missing_genome_id");
    const long = try a.alloc(u8, routes.max_genome_id_bytes + 1);
    @memset(long, 'a');
    const cases = [_][]const u8{
        "../etc/passwd",
        "a/b",
        "a b",
        "a.b",
        "a\\b",
        "id\u{0}x",
        "caf\u{e9}",
        long,
    };
    for (cases) |id| {
        const quoted = try std.json.Stringify.valueAlloc(a, id, .{});
        const body = try std.fmt.allocPrint(a, "{{\"genome_id\":{s}}}", .{quoted});
        const ans = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/verify", .role = .owner, .body = body });
        try expectErrorBody(ans, 400, "invalid_genome_id");
    }
    const non_string = try call(&fake, a, .{ .method = "POST", .path = "/v1/myelin/hive/verify", .role = .owner, .body = "{\"genome_id\":7}" });
    try expectErrorBody(non_string, 400, "invalid_genome_id");
    try t.expectEqual(@as(u32, 0), fake.verify_calls);
}

test "json: bounded escaping keeps hostile status strings as data and avoids raw bytes" {
    var fake = Fake{};
    const hostile = "x\",\"injected\":true,\n\x00";
    fake.message = hostile;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ans = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .owner });
    try t.expectEqual(@as(u16, 200), ans.status);
    try t.expect(std.mem.indexOf(u8, ans.body, "\\\"injected\\\"") != null);
    try t.expect(std.mem.indexOf(u8, ans.body, "\\u0000") != null);
    try t.expect(std.mem.indexOfScalar(u8, ans.body, '\n') == null);
    const doc = try parse(a, ans.body);
    try t.expect(doc.object.get("injected") == null);
    try t.expectEqualStrings(hostile, try str(try field(doc, "message")));
    fake.message = "\xff";
    const bad_utf8 = try call(&fake, a, .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .owner });
    try t.expect(std.mem.indexOfScalar(u8, bad_utf8.body, 0xff) == null);
    const doc2 = try parse(a, bad_utf8.body);
    try t.expectEqualStrings("\xef\xbf\xbd", try str(try field(doc2, "message")));
}

test "response: deinit frees the owned body" {
    var fake = Fake{};
    var resp = try routes.dispatch(t.allocator, fake.handler(), .{ .method = "GET", .path = "/v1/myelin/hive/status", .role = .owner });
    try t.expect(resp.body.len > 0);
    resp.deinit(t.allocator);
}
