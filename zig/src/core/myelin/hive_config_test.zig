const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const config = @import("hive_config.zig");
const HiveConfig = config.HiveConfig;
const valid_key = "01234567" ++ "89abcdef" ++ "01234567" ++ "89abcdef" ++ "01234567" ++ "89abcdef" ++ "01234567" ++ "89abcdef";
fn applyText(cfg: *HiveConfig, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), text, .{ .parse_numbers = true });
    defer parsed.deinit();
    try cfg.applyPatch(parsed.value);
}
test "registry URL guard rejects SSRF bypasses and loopback spoofing" {
    const allowed = [_][]const u8{
        "",
        "https://hive.example.org",
        "https://HIVE.example.org:8443/path",
        "http://localhost",
        "http://LOCALHOST:8787",
        "http://127.0.0.1:8787",
        "http://[::1]:8787",
        "HTTPS://hive.example.org",
        "HTTP://LOCALHOST:65535/path?next=evil.com#tag",
    };
    for (allowed) |url| try t.expect(config.registryUrlAllowed(url));
    const rejected = [_][]const u8{
        "http://localhost.evil.com",
        "http://127.0.0.1.evil.com",
        "http://127.0.0.1\x40evil.com",
        "http://user\x40localhost",
        "file:///etc/passwd",
        "ftp://localhost",
        "https://user\x40host",
        "https://user:pass\x40host",
        "http://",
        "https://",
        "https:///path",
        "http://127" ++ ".0.0.2",
        "http://0" ++ ".0.0.0",
        "http://[::2]",
        "http://evil.com?localhost",
        "http://evil.com#localhost",
        "http://localhost.evil.com#localhost",
        "http://localhost.",
        "https://host.",
        "http://localhost:65536",
        "http://localhost:0",
        "http://localhost:000001",
        "http://localhost%2eevil.com",
        "http://%6cocalhost",
        "http://localhost\r\nHost:evil.com",
        "https://[:::]",
        "https://[a:b]",
        "https://[....:]",
        "http://localhost:",
        "https://host:99999",
        "https://host evil",
        "https://host\n",
        "https://host\x00",
        "https://host\\x",
    };
    for (rejected) |url| try t.expect(!config.registryUrlAllowed(url));
}
test "config defaults, patch clamping, serialization round-trip and refusals" {
    var cfg = HiveConfig{};
    try t.expect(!cfg.enabled);
    try t.expectEqualStrings("", cfg.registry_url.slice());
    try t.expectEqual(@as(f64, 30.0), cfg.idle_cadence_s);
    try t.expectEqual(@as(f64, 1500.0), cfg.thermal_budget_ms_per_min);
    try t.expect(!cfg.auto_pull and !cfg.auto_publish and !cfg.auto_activate_verified);
    try t.expectEqual(@as(usize, 0), cfg.pinned_publishers.slice().len);
    const uppercase = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const patch = try std.fmt.allocPrint(t.allocator, "{{\"enabled\":true,\"registry_url\":\"https://hive.example.org\",\"auto_pull\":true," ++
        "\"auto_publish\":true,\"auto_activate_verified\":true,\"idle_cadence_s\":9999," ++
        "\"thermal_budget_ms_per_min\":1,\"pinned_publishers\":[\"{s}\",\"{s}\"],\"unknown\":7}}", .{ uppercase, valid_key });
    defer t.allocator.free(patch);
    try applyText(&cfg, patch);
    try t.expect(cfg.enabled and cfg.auto_pull and cfg.auto_publish and cfg.auto_activate_verified);
    try t.expectEqual(@as(f64, 600.0), cfg.idle_cadence_s);
    try t.expectEqual(@as(f64, 200.0), cfg.thermal_budget_ms_per_min);
    try t.expectEqualStrings(valid_key, &cfg.pinned_publishers.slice()[0]);
    try t.expectEqual(@as(usize, 1), cfg.pinned_publishers.slice().len);
    try applyText(&cfg, "{\"idle_cadence_s\":-5,\"thermal_budget_ms_per_min\":999999}");
    try t.expectEqual(@as(f64, 2.0), cfg.idle_cadence_s);
    try t.expectEqual(@as(f64, 60000.0), cfg.thermal_budget_ms_per_min);
    const encoded = try cfg.jsonAlloc(t.allocator);
    defer t.allocator.free(encoded);
    const loaded = try HiveConfig.fromJson(t.allocator, encoded);
    try t.expect(loaded.enabled and loaded.auto_pull and loaded.auto_publish and loaded.auto_activate_verified);
    try t.expectEqualStrings("https://hive.example.org", loaded.registry_url.slice());
    try t.expectEqual(cfg.idle_cadence_s, loaded.idle_cadence_s);
    try t.expectEqual(cfg.thermal_budget_ms_per_min, loaded.thermal_budget_ms_per_min);
    try t.expectEqualStrings(valid_key, &loaded.pinned_publishers.slice()[0]);
    var saved = cfg;
    try t.expectError(error.BadConfigType, applyText(&saved, "{\"auto_pull\":\"false\"}"));
    try t.expect(saved.auto_pull);
    try t.expectError(error.BadConfigType, applyText(&saved, "{\"idle_cadence_s\":true}"));
    try t.expectError(error.RegistryUrlRefused, applyText(&saved, "{\"registry_url\":\"http://localhost.evil.com\"}"));
    try t.expectError(error.InvalidPublisherKey, applyText(&saved, "{\"pinned_publishers\":[\"xyz\"]}"));
    try t.expectError(error.BadJson, saved.applyJson(t.allocator, "{"));
    var nan_patch: std.json.ObjectMap = .empty;
    defer nan_patch.deinit(t.allocator);
    try nan_patch.put(t.allocator, "idle_cadence_s", .{ .float = std.math.nan(f64) });
    try t.expectError(error.NonFiniteNumber, saved.applyPatch(.{ .object = nan_patch }));
    var inf_patch: std.json.ObjectMap = .empty;
    defer inf_patch.deinit(t.allocator);
    try inf_patch.put(t.allocator, "thermal_budget_ms_per_min", .{ .float = std.math.inf(f64) });
    try t.expectError(error.NonFiniteNumber, saved.applyPatch(.{ .object = inf_patch }));
    var keys_buf: [65][64]u8 = undefined;
    var too_many: std.json.Array = .init(t.allocator);
    defer too_many.deinit();
    for (0..65) |i| {
        const key = try std.fmt.bufPrint(&keys_buf[i], "{x:0>64}", .{i + 1});
        try too_many.append(.{ .string = key });
    }
    var many_patch: std.json.ObjectMap = .empty;
    defer many_patch.deinit(t.allocator);
    try many_patch.put(t.allocator, "pinned_publishers", .{ .array = too_many });
    try t.expectError(error.TooManyPublishers, saved.applyPatch(.{ .object = many_patch }));
}
test "config persists atomically with owner-only mode and fail-closed load" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var cfg = HiveConfig{ .enabled = true, .auto_pull = true };
    try cfg.registry_url.set("https://hive.example.org");
    try cfg.pinned_publishers.add(valid_key);
    try cfg.saveAtomic(a, t.io, tmp.dir, "hive.json");
    const stat = try tmp.dir.statFile(t.io, "hive.json", .{});
    if (builtin.os.tag != .windows) {
        const mode: u32 = @intCast(@backingInt(stat.permissions));
        try t.expectEqual(@as(u32, 0o600), mode & 0o777);
    }
    const loaded = try HiveConfig.loadFromDir(a, t.io, tmp.dir, "hive.json");
    try t.expect(loaded.enabled and loaded.auto_pull and !loaded.auto_publish);
    try t.expectEqualStrings("https://hive.example.org", loaded.registry_url.slice());
    try t.expectEqualStrings(valid_key, &loaded.pinned_publishers.slice()[0]);
    var updated = loaded;
    updated.auto_publish = true;
    try updated.registry_url.set("http://127.0.0.1:8787");
    try updated.saveAtomic(a, t.io, tmp.dir, "hive.json");
    const reloaded = try HiveConfig.loadFromDir(a, t.io, tmp.dir, "hive.json");
    try t.expect(reloaded.auto_publish);
    try t.expectEqualStrings("http://127.0.0.1:8787", reloaded.registry_url.slice());
    try tmp.dir.writeFile(t.io, .{ .sub_path = "bad.json", .data = "{\"auto_pull\":\"yes\"}" });
    try t.expectError(error.BadConfigType, HiveConfig.loadFromDir(a, t.io, tmp.dir, "bad.json"));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "broken.json", .data = "{" });
    try t.expectError(error.BadJson, HiveConfig.loadFromDir(a, t.io, tmp.dir, "broken.json"));
}

test "audit serialization keeps distinct publisher keys" {
    var cfg = HiveConfig{};
    const other: [64]u8 = @splat('a');
    try cfg.pinned_publishers.add(valid_key);
    try cfg.pinned_publishers.add(&other);
    const text = try cfg.jsonAlloc(t.allocator);
    defer t.allocator.free(text);
    const loaded = try HiveConfig.fromJson(t.allocator, text);
    try t.expectEqual(@as(usize, 2), loaded.pinned_publishers.slice().len);
    try t.expectEqualStrings(valid_key, &loaded.pinned_publishers.slice()[0]);
    try t.expectEqualStrings(&other, &loaded.pinned_publishers.slice()[1]);
}
