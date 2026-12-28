//! A router's child: under the router's key a request is its client's, for scopes, learning, caches and Responses.
const std = @import("std");
const auth = @import("auth.zig");
const auth_gate = @import("auth_gate.zig");
const scope = @import("auth_scope.zig");
const cache_salt = @import("cache_salt.zig");
const caller = @import("router_caller.zig");
const http_conn = @import("http_conn.zig");
const fixture = @import("auth_scope_http_test.zig");
const KeyFile = @import("auth_scope_test.zig").KeyFile;
const t = std.testing;
const Allocator = std.mem.Allocator;

const router_key = "router-secret-0123";
const client_a: [32]u8 = @splat(0xa1);
const client_b: [32]u8 = @splat(0xb2);
const hex_a = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";
const hex_b = "b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2";

fn sha(key: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &out, .{});
    return out;
}

/// The child's keys: the router's, trusted to name callers, and another key with only `inference`.
fn childKeys(file: *KeyFile) !auth.Store {
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, router_key, file.path, false, &problem);
    keys.trustRouterKey(router_key);
    return keys;
}

/// A request's connection with `extra` as its headers after the key, as the gate reads one.
fn conn(a: Allocator, key: []const u8, extra: []const http_conn.Header) !http_conn.Conn {
    var headers: std.ArrayList(http_conn.Header) = .empty;
    try headers.append(a, .{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{key}) });
    try headers.appendSlice(a, extra);
    return .{ .fd = -1, .peer = "127.0.0.1", .buf = &.{}, .gpa = a, .method = "POST", .path = "/v1/completions", .headers = headers.items };
}

fn named(scopes: []const u8, key: []const u8) [2]http_conn.Header {
    return .{ .{ .name = "X-TensorFold-Caller-Scopes", .value = scopes }, .{ .name = "X-TensorFold-Caller-Key", .value = key } };
}

test "auth scopes: router caller: under the router's key the gate takes the named client's scopes and digest, for learning and caches" {
    var file = try KeyFile.init("app[inference]: infer-secret\n");
    defer file.deinit();
    var keys = try childKeys(&file);
    defer keys.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try conn(a, router_key, &named("11", hex_a));
    try t.expect(auth_gate.admit(&keys, &c, a));
    try t.expectEqual(@as(u8, 0x11), @as(u8, @bitCast(c.key_scopes)));
    try t.expectEqualSlices(u8, &client_a, &c.key_digest.?);
    // an inference key that came through the router does not teach the weights, as one that came direct does not
    try t.expect(!scope.learnsFrom(c.key_scopes));
    var b = try conn(a, router_key, &named("14", hex_b));
    try t.expect(auth_gate.admit(&keys, &b, a));
    try t.expect(scope.learnsFrom(b.key_scopes));
    try t.expectEqualSlices(u8, &client_b, &b.key_digest.?);
    // --cache-salt-per-key keeps two clients of one router apart, and each client the same from one request to the next
    const secret = @import("ids.zig").Key.of("router caller test");
    try t.expect(cache_salt.withKey(&secret, true, 0, c.key_digest) != cache_salt.withKey(&secret, true, 0, b.key_digest));
    var again = try conn(a, router_key, &named("11", hex_a));
    try t.expect(auth_gate.admit(&keys, &again, a));
    try t.expectEqual(cache_salt.withKey(&secret, true, 0, c.key_digest), cache_salt.withKey(&secret, true, 0, again.key_digest));
    // a request with no caller headers, as the router's readiness probe sends, stays the router's own
    var probe = try conn(a, router_key, &.{});
    try t.expect(auth_gate.admit(&keys, &probe, a));
    try t.expectEqualSlices(u8, &sha(router_key), &probe.key_digest.?);
    // a router without keys names a caller with every scope and no digest
    var open = try conn(a, router_key, &named("04", "-"));
    try t.expect(auth_gate.admit(&keys, &open, a));
    try t.expectEqual(scope.full, open.key_scopes);
    try t.expectEqual(@as(?[32]u8, null), open.key_digest);
}

test "auth scopes: router caller: another key's caller headers name no one, and a malformed name under the router's key grants nothing" {
    var file = try KeyFile.init("app[inference]: infer-secret\n");
    defer file.deinit();
    var keys = try childKeys(&file);
    defer keys.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var spoofed = try conn(a, "infer-secret", &named("14", hex_a));
    try t.expect(auth_gate.admit(&keys, &spoofed, a));
    try t.expectEqual(@as(u8, 0x11), @as(u8, @bitCast(spoofed.key_scopes)));
    try t.expectEqualSlices(u8, &sha("infer-secret"), &spoofed.key_digest.?);
    // a child the router did not start trusts no key to name callers
    var plain = try childKeys(&file);
    defer plain.deinit();
    plain.router_key = null;
    var direct = try conn(a, router_key, &named("11", hex_a));
    try t.expect(auth_gate.admit(&plain, &direct, a));
    try t.expectEqual(scope.full, direct.key_scopes);
    try t.expectEqualSlices(u8, &sha(router_key), &direct.key_digest.?);
    const s = "X-TensorFold-Caller-Scopes";
    const k = "X-TensorFold-Caller-Key";
    const bad = [_][]const http_conn.Header{
        &.{.{ .name = s, .value = "04" }},
        &.{.{ .name = k, .value = hex_a }},
        &.{ .{ .name = s, .value = "zz" }, .{ .name = k, .value = hex_a } },
        &.{ .{ .name = s, .value = "4" }, .{ .name = k, .value = hex_a } },
        &.{ .{ .name = s, .value = "e4" }, .{ .name = k, .value = hex_a } },
        &.{ .{ .name = s, .value = "04" }, .{ .name = k, .value = hex_a[1..] } },
        &.{ .{ .name = s, .value = "04" }, .{ .name = k, .value = "g1" ++ hex_a[2..] } },
        &.{ .{ .name = s, .value = "04" }, .{ .name = k, .value = hex_a }, .{ .name = s, .value = "04" }, .{ .name = k, .value = hex_b } },
    };
    for (bad) |headers| {
        var c = try conn(a, router_key, headers);
        caller.apply(&c, true);
        try t.expectEqual(scope.Scopes{ .listed = true }, c.key_scopes);
        try t.expectEqual(@as(?[32]u8, null), c.key_digest);
        try t.expect(!scope.allows(c.key_scopes, "POST", "/v1/completions"));
    }
}

fn send(h: *fixture.Harness, a: Allocator, method: []const u8, path: []const u8, headers: []const u8, body: []const u8) ![]const u8 {
    const raw = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, headers, body.len, body });
    return h.exchange(a, raw);
}

fn ask(h: *fixture.Harness, a: Allocator, method: []const u8, path: []const u8, headers: []const u8, body: []const u8) !u16 {
    const reply = try send(h, a, method, path, headers, body);
    if (reply.len < 12 or !std.mem.startsWith(u8, reply, "HTTP/1.1 ")) return error.NoStatus;
    return std.fmt.parseInt(u16, reply[9..12], 10);
}

fn via(a: Allocator, scopes: []const u8, key: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "Authorization: Bearer {s}\r\nX-TensorFold-Caller-Scopes: {s}\r\nX-TensorFold-Caller-Key: {s}\r\n", .{ router_key, scopes, key });
}

test "auth scopes HTTP: router caller: a stored response belongs to the client that made it, and no client can name itself" {
    var file = try KeyFile.init("app[inference]: infer-secret\n");
    defer file.deinit();
    var keys = try childKeys(&file);
    defer keys.deinit();
    var engine: fixture.Engine = .{};
    var h: fixture.Harness = .{};
    try h.start(&engine, &keys);
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const created = try send(&h, a, "POST", "/v1/responses", try via(a, "04", hex_a), "{\"input\":\"a's history\",\"max_output_tokens\":1}");
    try t.expect(std.mem.startsWith(u8, created, "HTTP/1.1 200 "));
    const split = std.mem.indexOf(u8, created, "\r\n\r\n") orelse return error.NoBody;
    const json = @import("json");
    const reply = switch (try json.parse(a, created[split + 4 ..])) {
        .ok => |v| v,
        .err => return error.InvalidJson,
    };
    const id = reply.strField("id").?;
    const path = try std.fmt.allocPrint(a, "/v1/responses/{s}", .{id});
    // another client of the same router, and the router's own key, miss it as an unknown id
    try t.expectEqual(@as(u16, 404), try ask(&h, a, "GET", path, try via(a, "04", hex_b), ""));
    try t.expectEqual(@as(u16, 404), try ask(&h, a, "GET", path, "Authorization: Bearer " ++ router_key ++ "\r\n", ""));
    try t.expectEqual(@as(u16, 404), try ask(&h, a, "DELETE", path, try via(a, "04", hex_b), ""));
    // the client's inference-only key through the router cannot read it either
    try t.expectEqual(@as(u16, 403), try ask(&h, a, "GET", path, try via(a, "11", hex_a), ""));
    // a malformed caller under the router's key is refused, and another key cannot name a caller to widen itself
    try t.expectEqual(@as(u16, 403), try ask(&h, a, "GET", path, try via(a, "zz", hex_a), ""));
    const named_a = "X-TensorFold-Caller-Scopes: 04\r\nX-TensorFold-Caller-Key: " ++ hex_a ++ "\r\n";
    try t.expectEqual(@as(u16, 403), try ask(&h, a, "GET", path, "Authorization: Bearer infer-secret\r\n" ++ named_a, ""));
    try t.expectEqual(@as(u16, 401), try ask(&h, a, "GET", path, named_a, ""));
    try t.expectEqual(@as(u16, 200), try ask(&h, a, "GET", path, try via(a, "04", hex_a), ""));
    try t.expectEqual(@as(u16, 200), try ask(&h, a, "DELETE", path, try via(a, "04", hex_a), ""));
}
