const std = @import("std");
const hive = @import("hive_client.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;
const Ed25519 = std.crypto.sign.Ed25519;
const support = @import("hive_client_test_support.zig");
const Mock = support.Mock;
const v4 = support.v4;
const repeatChar = support.repeatChar;
const genomeJson = support.genomeJson;
const fetchResponse = support.fetchResponse;
const rejectHook = support.rejectHook;

test {
    _ = @import("hive_client_security_test.zig");
    _ = @import("hive_client_transport_test.zig");
}

test "SSRF policy allows HTTPS public hosts and exact loopback HTTP only" {
    const a = t.allocator;
    const allowed = [_][]const u8{
        "https://hive.example.org",
        "https://HIVE.example.org:8443/path",
        "https://[2606:4700:4700::1111]",
        "http://localhost",
        "http://LOCALHOST:8787",
        "http://[::1]:8787",
        "https://[::1]",
    };
    for (allowed) |url| try t.expect(hive.urlAllowed(url));
    const loop = try v4(a, 127, 0, 0, 1);
    defer a.free(loop);
    const loop_url = try std.fmt.allocPrint(a, "http://{s}:8787", .{loop});
    defer a.free(loop_url);
    try t.expect(hive.urlAllowed(loop_url));
    const loop_https = try std.fmt.allocPrint(a, "https://{s}", .{loop});
    defer a.free(loop_https);
    try t.expect(hive.urlAllowed(loop_https));
    const mapped_loop = try std.fmt.allocPrint(a, "https://[::ffff:{s}]", .{loop});
    defer a.free(mapped_loop);
    try t.expect(!hive.urlAllowed(mapped_loop));
    const rejected = [_][]const u8{
        "http://hive.example.org",
        "http://localhost.evil.example",
        "http://localhost\x40evil.example",
        "https://user\x40host.example",
        "https://hive.example.org\x01",
        "http://localhost\n",
        "https://host\\x",
        "ftp://localhost",
        "file:///etc/passwd",
        "http://",
        "https:///path",
        "http://localhost:0",
        "http://localhost:99999",
        "https://[::]",
        "https://[::2]",
        "https://[fc00::1]",
        "https://[fd00::1]",
        "https://[fe80::1]",
        "https://[ff02::1]",
        "https://[64:ff9b::1]",
        "https://2130706433",
        "https://0x7f000001",
        "https://0x7f.0.0.1",
        "https://0177" ++ ".0.0.1",
        "https://127.1",
        "https://%31%32%37%2e%30%2e%30%2e%31",
    };
    for (rejected) |url| try t.expect(!hive.urlAllowed(url));
    const blocked_v4 = [_][4]u8{
        .{ 0, 0, 0, 0 },        .{ 10, 0, 0, 1 },    .{ 172, 16, 0, 1 },
        .{ 172, 31, 255, 255 }, .{ 192, 168, 1, 1 }, .{ 169, 254, 169, 254 },
        .{ 100, 64, 0, 1 },     .{ 127, 0, 0, 2 },   .{ 224, 0, 0, 1 },
    };
    for (blocked_v4) |octets| {
        const ip = try v4(a, octets[0], octets[1], octets[2], octets[3]);
        defer a.free(ip);
        const secure = try std.fmt.allocPrint(a, "https://{s}", .{ip});
        defer a.free(secure);
        try t.expect(!hive.urlAllowed(secure));
        const plain = try std.fmt.allocPrint(a, "http://{s}", .{ip});
        defer a.free(plain);
        try t.expect(!hive.urlAllowed(plain));
    }
    const trailing = try std.fmt.allocPrint(a, "https://{s}.", .{loop});
    defer a.free(trailing);
    try t.expect(!hive.urlAllowed(trailing));
    const http_v6 = try std.fmt.allocPrint(a, "http://[::ffff:{s}]", .{loop});
    defer a.free(http_v6);
    try t.expect(!hive.urlAllowed(http_v6));
}

test "health request and response match worker contract" {
    var mock: Mock = .{ .body = "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":7}" };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{});
    defer client.deinit();
    const health = try client.health(t.allocator);
    try t.expectEqual(@as(u64, 7), health.pinned_publishers);
    try t.expectEqual(hive.Method.GET, mock.last_method);
    try t.expectEqualStrings("https://hive.example.org/v1/health", mock.url());
    try t.expectEqual(@as(usize, 0), mock.body_len);
    try t.expectEqual(@as(usize, 0), mock.auth_len);
    try t.expect(!mock.content_type_ok);
    try t.expectEqualStrings("application/json", mock.accept());
    try t.expectEqual(@as(u32, 10_000), mock.timeout_ms);
    const bad = [_][]const u8{
        "{\"ok\":false,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":1}",
        "{\"ok\":true,\"service\":\"other\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":1}",
        "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v1\",\"pinned_publishers\":1}",
        "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":-1}",
    };
    for (bad) |body| {
        mock.body = body;
        try t.expectError(error.InvalidResponse, client.health(t.allocator));
    }
}

test "genome list filter builder and parser match worker JSON" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g1 = try genomeJson(a, "g-1", "12.5", true);
    const g2 = try genomeJson(a, "g-2", "3", true);
    const body = try std.fmt.allocPrint(a, "{{\"genomes\":[{s},{s}]}}", .{ g1, g2 });
    var mock: Mock = .{ .body = body };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{});
    defer client.deinit();
    var list = try client.listGenomes(t.allocator, .{ .chip = "apple-m5", .arch = "llama", .backend = "metal" });
    defer list.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), list.genomes.len);
    try t.expectEqualStrings("https://hive.example.org/v1/genomes?chip=apple-m5&arch=llama&backend=metal", mock.url());
    try t.expectEqualStrings("g-1", list.genomes[0].genome_id);
    try t.expectEqual(@as(f64, 12.5), list.genomes[0].gain_pct);
    try t.expectEqualStrings("apple-m5", list.genomes[0].chip_norm);
    try t.expectEqualStrings("metal", list.genomes[0].backend);
    try t.expectEqualStrings("llama", list.genomes[0].arch.?);
    try t.expectEqual(@as(u64, 2), list.genomes[0].verifications);
    try t.expectEqual(@as(usize, 64), list.genomes[0].publisher_pubkey.len);
    try t.expectEqual(@as(usize, 128), list.genomes[0].signature.len);
    try t.expectEqual(@as(usize, 64), list.genomes[0].code_sha256.len);
    try t.expectEqualStrings("g-2", list.genomes[1].genome_id);
    const before = mock.calls;
    try t.expectError(error.InvalidRequest, client.listGenomes(t.allocator, .{ .chip = "a\x00b" }));
    try t.expectEqual(before, mock.calls);
}

test "genome fetch path, validation, error statuses and unsigned rejection" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const genome = try genomeJson(a, "g-1", "12.5", true);
    const body = try fetchResponse(a, genome);
    var mock: Mock = .{ .body = body };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{});
    defer client.deinit();
    var got = try client.fetchGenome(t.allocator, "g-1");
    defer got.deinit();
    try t.expectEqualStrings("https://hive.example.org/v1/genomes/g-1", mock.url());
    try t.expectEqualStrings("g-1", got.genome_id);
    const before = mock.calls;
    for ([_][]const u8{ "", "../x", "bad id", "a/b" }) |bad_id| {
        try t.expectError(error.InvalidGenomeId, client.fetchGenome(t.allocator, bad_id));
    }
    try t.expectEqual(before, mock.calls);
    mock.status = 404;
    mock.body = "{\"ok\":false,\"error\":\"genome not found\"}";
    try t.expectError(error.HttpStatus, client.fetchGenome(t.allocator, "g-1"));
    try t.expectEqual(@as(u16, 404), client.last_status);
    mock.status = 200;
    mock.body = "{\"ok\":false,\"error\":\"bad\"}";
    try t.expectError(error.InvalidResponse, client.fetchGenome(t.allocator, "g-1"));
    const unsigned = try genomeJson(a, "g-1", "12.5", false);
    mock.body = try fetchResponse(a, unsigned);
    try t.expectError(error.MissingSignature, client.fetchGenome(t.allocator, "g-1"));
}

test "publish and vote request builders, auth headers and size caps" {
    const token = "synthetic-bearer-token-pr4";
    var mock: Mock = .{ .body = "{\"ok\":true,\"genome_id\":\"g-1\",\"verifications\":1}" };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{ .bearer_token = token });
    defer client.deinit();
    const envelope = "{\"schema\":\"myelin.pckg.v2\"}";
    const published = try client.publishGenome(t.allocator, envelope);
    try t.expectEqualStrings("g-1", published.genome_id_buf[0..published.genome_id_len]);
    try t.expectEqual(@as(u64, 1), published.verifications);
    try t.expectEqual(hive.Method.POST, mock.last_method);
    try t.expectEqualStrings("https://hive.example.org/v1/genomes", mock.url());
    try t.expectEqualStrings(envelope, mock.body_buf[0..mock.body_len]);
    try t.expect(mock.content_type_ok);
    try t.expectEqualStrings("application/json", mock.accept());
    try t.expectEqualStrings("Bearer synthetic-bearer-token-pr4", mock.authHeader());
    mock.body = "{\"ok\":true,\"genome_id\":\"g-1\",\"verifications\":5}";
    const voted = try client.submitVote(t.allocator, "{\"genome_id\":\"g-1\"}");
    try t.expectEqual(@as(u64, 5), voted.verifications);
    try t.expectEqualStrings("https://hive.example.org/v1/votes", mock.url());
    try t.expectEqualStrings("Bearer synthetic-bearer-token-pr4", mock.authHeader());
    const big_genome = try repeatChar(t.allocator, ' ', hive.max_genome_request_bytes + 1);
    defer t.allocator.free(big_genome);
    const calls_before = mock.calls;
    try t.expectError(error.RequestTooLarge, client.publishGenome(t.allocator, big_genome));
    const big_vote = try repeatChar(t.allocator, ' ', hive.max_vote_request_bytes + 1);
    defer t.allocator.free(big_vote);
    try t.expectError(error.RequestTooLarge, client.submitVote(t.allocator, big_vote));
    try t.expectEqual(calls_before, mock.calls);
    try t.expectError(error.InvalidAuthorization, hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{ .bearer_token = "bad\ntoken" }));
    var ok_client = try hive.Client.init(t.allocator, "https://hive.example.org", mock.transport(), .{});
    defer ok_client.deinit();
    const exact_vote = try repeatChar(t.allocator, ' ', hive.max_vote_request_bytes);
    defer t.allocator.free(exact_vote);
    try t.expectEqual(@as(u64, 5), (try ok_client.submitVote(t.allocator, exact_vote)).verifications);
    try t.expectEqual(calls_before + 1, mock.calls);
}

test "status errors redact bearer token and redirects are never followed" {
    const token = "synthetic-secret-token-pr4";
    var mock: Mock = .{ .status = 400, .body = "{\"ok\":false,\"error\":\"echo synthetic-secret-token-pr4\"}" };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{ .bearer_token = token });
    defer client.deinit();
    try t.expectError(error.HttpStatus, client.publishGenome(t.allocator, "{}"));
    try t.expectEqual(@as(u16, 400), client.last_status);
    var diag_buf: [128]u8 = undefined;
    const diag = client.diagnostic(&diag_buf, error.HttpStatus);
    try t.expect(std.mem.indexOf(u8, diag, token) == null);
    try t.expect(std.mem.indexOf(u8, diag, "HttpStatus") != null);
    try t.expect(std.mem.indexOf(u8, diag, "400") != null);
    mock.status = 500;
    mock.body = "{\"error\":\"synthetic-secret-token-pr4\"}";
    try t.expectError(error.HttpStatus, client.submitVote(t.allocator, "{}"));
    try t.expectEqual(@as(u16, 500), client.last_status);
    const before = mock.calls;
    mock.status = 302;
    mock.body = "";
    try t.expectError(error.RedirectRefused, client.publishGenome(t.allocator, "{}"));
    try t.expectEqual(before + 1, mock.calls);
    mock.fail_with = error.Timeout;
    try t.expectError(error.Timeout, client.publishGenome(t.allocator, "{}"));
    const timeout_diag = client.diagnostic(&diag_buf, error.Timeout);
    try t.expect(std.mem.indexOf(u8, timeout_diag, token) == null);
}

test "response cap and strict single-document JSON rejection" {
    var mock: Mock = .{ .body = "" };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{});
    defer client.deinit();
    const huge = try repeatChar(t.allocator, ' ', hive.max_response_bytes + 1);
    defer t.allocator.free(huge);
    mock.body = huge;
    try t.expectError(error.ResponseTooLarge, client.health(t.allocator));
    mock.body = "";
    try t.expectError(error.InvalidResponse, client.health(t.allocator));
    mock.body = "{\"ok\":true";
    try t.expectError(error.InvalidResponse, client.health(t.allocator));
    mock.body = "[]";
    try t.expectError(error.InvalidResponse, client.health(t.allocator));
    mock.body = "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":0}{\"ok\":true}";
    try t.expectError(error.InvalidResponse, client.health(t.allocator));
    mock.body = "{\"ok\":true,\"service\":\"tensorfold-myelin-hive\",\"schema\":\"myelin.pckg.v2\",\"pinned_publishers\":0}\n";
    try t.expectEqual(@as(u64, 0), (try client.health(t.allocator)).pinned_publishers);
}

test "verified-genome hook rejection and Ed25519 helper" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var mock: Mock = .{ .body = try fetchResponse(a, try genomeJson(a, "g-1", "12.5", true)) };
    var client = try hive.Client.init(t.allocator, "https://hive.example.org/", mock.transport(), .{ .verify_fn = rejectHook });
    defer client.deinit();
    try t.expectError(error.SignatureInvalid, client.fetchGenome(t.allocator, "g-1"));
    const seed: [32]u8 = @splat(7);
    const kp = try Ed25519.KeyPair.generateDeterministic(seed);
    const sig = try kp.sign("hive-message", null);
    const pub_hex = try hexEncode(a, &kp.public_key.toBytes());
    const sig_hex = try hexEncode(a, &sig.toBytes());
    try t.expect(hive.verifyEd25519Hex(pub_hex, "hive-message", sig_hex));
    try t.expect(!hive.verifyEd25519Hex(pub_hex, "tampered", sig_hex));
    try t.expect(!hive.verifyEd25519Hex(pub_hex, "hive-message", "00"));
    try t.expect(!hive.verifyEd25519Hex("zz", "hive-message", sig_hex));
}

test "retry metadata and StdHttpTransport compile surface" {
    const p = (hive.RetryPolicy{ .max_attempts = 99, .base_backoff_ms = 1, .max_backoff_ms = 999_999 }).clamped();
    try t.expectEqual(@as(u8, 8), p.max_attempts);
    try t.expectEqual(@as(u32, 50), p.base_backoff_ms);
    try t.expectEqual(@as(u32, 60_000), p.max_backoff_ms);
    try t.expectEqual(@as(u32, 50), p.retryDelayMs(0));
    try t.expectEqual(@as(u32, 100), p.retryDelayMs(1));
    try t.expectEqual(@as(u32, 60_000), p.retryDelayMs(20));
    const send_ref = &hive.StdHttpTransport.send;
    _ = send_ref;
    const transport_ref = &hive.StdHttpTransport.transport;
    _ = transport_ref;
}

fn hexEncode(a: Allocator, bytes: []const u8) ![]u8 {
    const digits = "0123456789abcdef";
    const out = try a.alloc(u8, bytes.len * 2);
    for (bytes, 0..) |b, i| {
        out[i * 2] = digits[b >> 4];
        out[i * 2 + 1] = digits[b & 15];
    }
    return out;
}
