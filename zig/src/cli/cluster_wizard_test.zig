//! Unit, security, mutual-handshake, redaction, and wire-format tests for the cluster join wizard.
const std = @import("std");
const wiz = @import("cluster_wizard.zig");
const net = @import("cluster_wizard_net.zig");

const t = std.testing;

fn secretNeedles(tok: *const wiz.JoinToken) struct { b64: [43]u8, hex: [64]u8, tag_b64: [43]u8 } {
    var b64: [43]u8 = undefined;
    _ = std.base64.url_safe_no_pad.Encoder.encode(&b64, &tok.secret);
    var tag_b64: [43]u8 = undefined;
    _ = std.base64.url_safe_no_pad.Encoder.encode(&tag_b64, &tok.mac);
    return .{ .b64 = b64, .hex = std.fmt.bytesToHex(tok.secret, .lower), .tag_b64 = tag_b64 };
}

fn expectNoSecretLeak(text: []const u8, tok: *const wiz.JoinToken) !void {
    const n = secretNeedles(tok);
    try t.expect(std.mem.indexOf(u8, text, &n.b64) == null);
    try t.expect(std.mem.indexOf(u8, text, &n.hex) == null);
    try t.expect(std.mem.indexOf(u8, text, &n.tag_b64) == null);
}

fn expectNoKeyLeak(text: []const u8, key: *const wiz.Secret) !void {
    var b64: [43]u8 = undefined;
    _ = std.base64.url_safe_no_pad.Encoder.encode(&b64, key);
    const hex = std.fmt.bytesToHex(key.*, .lower);
    try t.expect(std.mem.indexOf(u8, text, &b64) == null);
    try t.expect(std.mem.indexOf(u8, text, &hex) == null);
}

fn splitPosixSingleQuoted(a: std.mem.Allocator, cmd: []const u8) ![][]u8 {
    var args: std.ArrayList([]u8) = .empty;
    errdefer {
        for (args.items) |s| a.free(s);
        args.deinit(a);
    }
    var cur: std.ArrayList(u8) = .empty;
    defer cur.deinit(a);
    var in_single = false;
    var has_tok = false;
    for (cmd) |ch| {
        if (in_single) {
            if (ch == '\'') {
                in_single = false;
            } else try cur.append(a, ch);
        } else if (ch == '\'') {
            in_single = true;
            has_tok = true;
        } else if (ch == ' ' or ch == '\t') {
            if (has_tok) {
                try args.append(a, try cur.toOwnedSlice(a));
                has_tok = false;
            }
        } else if (ch == '&' or ch == ';' or ch == '|' or ch == '\n') {
            return error.UnquotedShellMeta;
        } else {
            try cur.append(a, ch);
            has_tok = true;
        }
    }
    if (in_single) return error.UnclosedQuote;
    if (has_tok) try args.append(a, try cur.toOwnedSlice(a));
    return args.toOwnedSlice(a);
}

test "parseArgs supports cluster init, join, and status flags and rejects malformed args" {
    const init_cmd = try wiz.parseArgs(&.{ "cluster", "init", "--name", "studio-mesh", "--iface", "en5", "--port", "7440", "--transport", "usb4", "--ttl", "1800", "--json" });
    switch (init_cmd) {
        .init => |a| {
            try t.expectEqualStrings("studio-mesh", a.name);
            try t.expectEqualStrings("en5", a.iface.?);
            try t.expectEqual(@as(u16, 7440), a.port);
            try t.expectEqual(net.TransportMode.usb4, a.transport);
            try t.expectEqual(@as(u32, 1800), a.ttl_sec);
            try t.expect(a.json);
        },
        else => return error.UnexpectedCommand,
    }
    const join_cmd = try wiz.parseArgs(&.{ "cluster", "join", "tfjoin://v1/127.0.0.1:7420?cid=00", "--iface=en7", "--dry-run", "--json" });
    switch (join_cmd) {
        .join => |a| {
            try t.expectEqualStrings("en7", a.iface.?);
            try t.expect(a.dry_run and a.json);
        },
        else => return error.UnexpectedCommand,
    }
    const status_cmd = try wiz.parseArgs(&.{ "cluster", "status", "--json" });
    switch (status_cmd) {
        .status => |a| try t.expect(a.json),
        else => return error.UnexpectedCommand,
    }
    try t.expectError(error.UnknownSubcommand, wiz.parseArgs(&.{}));
    try t.expectError(error.UnknownSubcommand, wiz.parseArgs(&.{ "cluster", "destroy" }));
    try t.expectError(error.InvalidPort, wiz.parseArgs(&.{ "init", "--port", "0" }));
    try t.expectError(error.InvalidPort, wiz.parseArgs(&.{ "init", "--port", "07420" }));
    try t.expectError(error.InvalidTtl, wiz.parseArgs(&.{ "init", "--ttl", "29" }));
    try t.expectError(error.InvalidTtl, wiz.parseArgs(&.{ "init", "--ttl", "86401" }));
    try t.expectError(error.InvalidTransport, wiz.parseArgs(&.{ "init", "--transport", "carrier" }));
    try t.expectError(error.InvalidClusterName, wiz.parseArgs(&.{ "init", "--name", "bad\nname" }));
    try t.expectError(error.InvalidIface, wiz.parseArgs(&.{ "init", "--iface", "../eth0" }));
    try t.expectError(error.MissingToken, wiz.parseArgs(&.{ "cluster", "join", "--dry-run" }));
    try t.expectError(error.UnknownFlag, wiz.parseArgs(&.{ "cluster", "status", "--bogus" }));
    try t.expectError(error.UnexpectedArgument, wiz.parseArgs(&.{ "cluster", "status", "extra" }));
}

test "endpoint parser enforces IPv4, bracketed IPv6, hostname, port, and loopback rules" {
    const v4 = try net.parseEndpoint("127.0.0.1:7420");
    try t.expect(v4.isLoopback() and !v4.isUnspecified());
    const remote_v4 = try net.parseEndpoint("192.0.2.10:7420");
    try t.expect(!remote_v4.isLoopback());
    const v6_loop = try net.parseEndpoint("[::1]:7420");
    try t.expect(v6_loop.isLoopback());
    const mapped = try net.parseEndpoint("[::ffff:127.0.0.1]:7420");
    try t.expect(mapped.isLoopback());
    const v6_ll = try net.parseEndpoint("[fe80::1a2b:3c4d]:9000");
    var auth_buf: [128]u8 = undefined;
    try t.expectEqualStrings("[fe80::1a2b:3c4d]:9000", try v6_ll.formatAuthority(&auth_buf));
    try t.expect((try net.parseEndpoint("0.0.0.0:7420")).isUnspecified());
    try t.expect((try net.parseEndpoint("[::]:7420")).isUnspecified());
    try t.expectError(error.InvalidHost, net.parseEndpoint("fe80::1:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("[fe80::1:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("[]:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("[fe80::1%en0]:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("[::1::2]:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("0192.0.2.1:7420"));
    try t.expectError(error.InvalidHost, net.parseEndpoint("user@127.0.0.1:7420"));
    try t.expectError(error.InvalidEndpoint, net.parseEndpoint("127.0.0.1"));
    try t.expectError(error.InvalidPort, net.parseEndpoint("127.0.0.1:0"));
    try t.expectError(error.ControlCharRejected, net.parseEndpoint("127.0.0.1:7420\r\n"));
}

test "strict temporal bounds, overflow-safe intervals, and deterministic MAC tamper vs bad base64" {
    const a = t.allocator;
    const now: i64 = 1_760_000_000;
    try t.expectError(error.InvalidTimestamp, wiz.generateToken(a, t.io, .{}, "127.0.0.1", -1, false));
    try t.expectError(error.InvalidTimestamp, wiz.generateToken(a, t.io, .{ .ttl_sec = 60 }, "127.0.0.1", std.math.maxInt(i64) - 10, false));
    try t.expectError(error.UnspecifiedCoordinatorHost, wiz.generateToken(a, t.io, .{}, "0.0.0.0", now, false));
    try t.expectError(error.UnspecifiedCoordinatorHost, wiz.generateToken(a, t.io, .{}, "[::]", now, false));

    var tok = try wiz.generateToken(a, t.io, .{ .name = "strict-time", .port = 7420, .transport = .rdma, .ttl_sec = 60 }, "192.0.2.55", now, false);
    defer tok.deinit(a);
    const uri = try tok.encodeUri(a);
    defer a.free(uri);

    var ok_start = try wiz.verifyTokenUri(a, uri, now);
    defer ok_start.deinit(a);
    var ok_last = try wiz.verifyTokenUri(a, uri, now + 59);
    defer ok_last.deinit(a);
    try t.expect(!tok.isExpired(now + 59));
    try t.expect(tok.isExpired(now + 60));
    try t.expectError(error.TokenExpired, wiz.verifyTokenUri(a, uri, now + 60));
    try t.expectError(error.TokenNotYetValid, wiz.verifyTokenUri(a, uri, now - 1));
    try t.expectError(error.InvalidTimestamp, wiz.verifyTokenUri(a, uri, -1));

    var extreme = tok;
    extreme.issued_at = std.math.minInt(i64);
    extreme.expires_at = std.math.maxInt(i64);
    const extreme_uri = try extreme.encodeUri(a);
    defer a.free(extreme_uri);
    try t.expectError(error.InvalidTimestamp, wiz.verifyTokenUri(a, extreme_uri, now));

    var wide = tok;
    wide.issued_at = 0;
    wide.expires_at = std.math.maxInt(i64);
    const wide_uri = try wide.encodeUri(a);
    defer a.free(wide_uri);
    try t.expectError(error.InvalidTtl, wiz.verifyTokenUri(a, wide_uri, now));

    var short_ttl = tok;
    short_ttl.expires_at = now + 29;
    short_ttl.mac = try wiz.computeMac(short_ttl.cluster_id, short_ttl.cluster_name, short_ttl.endpoint(), short_ttl.caps, short_ttl.issued_at, short_ttl.expires_at, &short_ttl.secret);
    const short_uri = try short_ttl.encodeUri(a);
    defer a.free(short_uri);
    try t.expectError(error.InvalidTtl, wiz.verifyTokenUri(a, short_uri, now));

    var tampered = tok;
    tampered.mac[0] ^= 0x01;
    const tampered_uri = try tampered.encodeUri(a);
    defer a.free(tampered_uri);
    try t.expectError(error.InvalidTokenMac, wiz.verifyTokenUri(a, tampered_uri, now + 5));

    const bad_b64 = try a.dupe(u8, uri);
    defer a.free(bad_b64);
    bad_b64[bad_b64.len - 1] = '!';
    try t.expectError(error.InvalidTokenEncoding, wiz.verifyTokenUri(a, bad_b64, now + 5));

    const pad_b64 = try a.dupe(u8, uri);
    defer a.free(pad_b64);
    pad_b64[pad_b64.len - 1] = 'B';
    try t.expectError(error.InvalidTokenEncoding, wiz.verifyTokenUri(a, pad_b64, now + 5));
}

test "partial decode wipe, OOM cleanup, downgrade rejection, and transport negotiation" {
    const a = t.allocator;
    const now: i64 = 1_760_000_000;

    var buf: [32]u8 = @splat(0xaa);
    try t.expectError(error.InvalidTokenEncoding, wiz.decodeExact32Into("QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUB", &buf));
    try t.expect(std.mem.allEqual(u8, &buf, 0));

    var buf2: [32]u8 = @splat(0x55);
    try t.expectError(error.InvalidTokenEncoding, wiz.decodeExact32Into("QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU!", &buf2));
    try t.expect(std.mem.allEqual(u8, &buf2, 0));

    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    try t.expectError(error.OutOfMemory, wiz.generateToken(failing.allocator(), t.io, .{ .name = "oom-test" }, "127.0.0.1", now, false));

    var tok = try wiz.generateToken(a, t.io, .{ .name = "forged-dg", .transport = .tcp }, "192.0.2.55", now, false);
    defer tok.deinit(a);
    var forged = tok;
    forged.caps.require_auth = false;
    forged.mac = try wiz.computeMac(forged.cluster_id, forged.cluster_name, forged.endpoint(), forged.caps, forged.issued_at, forged.expires_at, &forged.secret);
    const forged_uri = try forged.encodeUri(a);
    defer a.free(forged_uri);
    try t.expectError(error.UnauthenticatedDowngradeRejected, wiz.verifyTokenUri(a, forged_uri, now + 1));

    const valid_uri = try tok.encodeUri(a);
    defer a.free(valid_uri);
    var failing_v = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    try t.expectError(error.OutOfMemory, wiz.verifyTokenUri(failing_v.allocator(), valid_uri, now + 1));

    const full = net.TransportCaps.forMode(.auto, true, true);
    const usb_only = net.TransportCaps.forMode(.usb4, false, true);
    const rdma_only = net.TransportCaps.forMode(.rdma, false, true);
    try t.expectEqual(net.SelectedTransport.rdma, try net.negotiateTransport(full, full, .auto));
    try t.expectEqual(net.SelectedTransport.thunderbolt, try net.negotiateTransport(full, usb_only, .auto));
    try t.expectError(error.TransportMismatch, net.negotiateTransport(usb_only, rdma_only, .rdma));
    try t.expectError(error.AuthRequiredForRemote, net.enforceJoinAuthPolicy(try net.parseEndpoint("192.0.2.55:7420"), tok.caps, false));
}

test "conservative redaction rejects malformed authorities, unknown params, and secret audit details" {
    const a = t.allocator;
    const now: i64 = 1_760_000_000;
    var tok = try wiz.generateToken(a, t.io, .{ .name = "redact-net", .transport = .auto }, "[fe80::10]", now, false);
    defer tok.deinit(a);
    const uri = try tok.encodeUri(a);
    defer a.free(uri);

    const safe = try wiz.redactUri(a, uri);
    defer a.free(safe);
    try expectNoSecretLeak(safe, &tok);
    try t.expect(std.mem.indexOf(u8, safe, "k=[REDACTED]&tag=[REDACTED]") != null);

    const bad_inputs = [_][]const u8{
        "tfjoin://v1/admin:supersecret@127.0.0.1:7420?cid=0123456789abcdef&name=a&tr=0011&iat=100&exp=200&k=x&tag=y",
        "not-a-tfjoin-secret",
        "tfjoin://v1/127.0.0.1:7420?cid=0123456789abcdef&name=a&tr=0011&iat=100&exp=200&k=x&tag=y&unknown=leakme",
        "tfjoin://v1/127.0.0.1:7420?cid=0123456789abcdef&name=a&tr=0011&iat=100&exp=200&k=x&tag=y#fragsecret",
    };
    for (bad_inputs) |bad| {
        const out = try wiz.redactUri(a, bad);
        defer a.free(out);
        try t.expectEqualStrings("[REDACTED]", out);
    }

    const n = secretNeedles(&tok);
    const audit_ok = try wiz.formatAuditEventJson(a, .cluster_join_verified, uri, &tok.clusterIdHex(), "verified");
    defer a.free(audit_ok);
    try expectNoSecretLeak(audit_ok, &tok);
    var p_ok = try std.json.parseFromSlice(std.json.Value, a, audit_ok, .{});
    defer p_ok.deinit();
    try t.expectEqualStrings("cluster_join_verified", p_ok.value.object.get("event").?.string);
    try t.expectEqualStrings("verified", p_ok.value.object.get("detail").?.string);

    const audit_secret_detail = try wiz.formatAuditLogJson(a, "cluster_join_attempt", uri, &tok.clusterIdHex(), uri);
    defer a.free(audit_secret_detail);
    try expectNoSecretLeak(audit_secret_detail, &tok);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, audit_secret_detail, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("cluster_join_attempt", parsed.value.object.get("event").?.string);
    try t.expectEqualStrings("[REDACTED]", parsed.value.object.get("detail").?.string);

    const fixed_key_event = "QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQQA";
    const audit_key_ev = try wiz.formatAuditLogJson(a, fixed_key_event, uri, &tok.clusterIdHex(), "key=abc bearer xyz");
    defer a.free(audit_key_ev);
    try t.expect(std.mem.indexOf(u8, audit_key_ev, fixed_key_event) == null);
    var p_kev = try std.json.parseFromSlice(std.json.Value, a, audit_key_ev, .{});
    defer p_kev.deinit();
    try t.expectEqualStrings("[REDACTED]", p_kev.value.object.get("event").?.string);
    try t.expectEqualStrings("[REDACTED]", p_kev.value.object.get("detail").?.string);

    const audit_raw_b64 = try wiz.formatAuditLogJson(a, &n.b64, uri, "bad_cid_secret", &n.b64);
    defer a.free(audit_raw_b64);
    try expectNoSecretLeak(audit_raw_b64, &tok);
    var parsed2 = try std.json.parseFromSlice(std.json.Value, a, audit_raw_b64, .{});
    defer parsed2.deinit();
    try t.expectEqualStrings("[REDACTED]", parsed2.value.object.get("event").?.string);
    try t.expectEqualStrings("[REDACTED]", parsed2.value.object.get("cluster_id").?.string);
    try t.expectEqualStrings("[REDACTED]", parsed2.value.object.get("detail").?.string);

    const desc = tok.mdnsDescriptor();
    const wire = try desc.encodeTxtWire(a);
    defer a.free(wire);
    try expectNoSecretLeak(wire, &tok);
    try t.expectEqualStrings("_tensorfold-cluster._tcp.local", net.MdnsDescriptor.serviceType());
}

test "shell-safe join command, absent/rogue coordinator refusal, and mutual authenticated session" {
    const a = t.allocator;
    const now: i64 = 1_760_000_000;

    var coord_state: wiz.ClusterState = .{};
    defer coord_state.deinit(a);
    var coord_ctx: wiz.RunContext = .{ .default_host = "127.0.0.1", .now_unix_s = now, .state = &coord_state };

    var init_txt: std.Io.Writer.Allocating = .init(a);
    defer init_txt.deinit();
    var err_out: std.Io.Writer.Allocating = .init(a);
    defer err_out.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "init", "--name", "two-node", "--iface", "en5", "--port", "7420", "--transport", "usb4", "--ttl", "600" }, &coord_ctx, &init_txt.writer, &err_out.writer));
    const line_start = std.mem.indexOf(u8, init_txt.written(), "join: ").? + 6;
    const line_end = std.mem.indexOfScalarPos(u8, init_txt.written(), line_start, '\n').?;
    const txt_argv = try splitPosixSingleQuoted(a, init_txt.written()[line_start..line_end]);
    defer {
        for (txt_argv) |s| a.free(s);
        a.free(txt_argv);
    }
    try t.expectEqual(@as(usize, 4), txt_argv.len);
    const join_uri = txt_argv[3];

    var verified = try wiz.verifyTokenUri(a, join_uri, now + 5);
    defer verified.deinit(a);

    var worker_state: wiz.ClusterState = .{};
    defer worker_state.deinit(a);
    var worker_ctx: wiz.RunContext = .{ .local_node_name = "studio-b", .local_endpoint = "[fe80::2]:7420", .local_caps = net.TransportCaps.forMode(.usb4, false, true), .now_unix_s = now + 10, .peer_exchange = null, .state = &worker_state };

    var dry_json: std.Io.Writer.Allocating = .init(a);
    defer dry_json.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "join", join_uri, "--dry-run", "--json" }, &worker_ctx, &dry_json.writer, &err_out.writer));
    try expectNoSecretLeak(dry_json.written(), &verified);
    var p_dry = try std.json.parseFromSlice(std.json.Value, a, dry_json.written(), .{});
    defer p_dry.deinit();
    try t.expect(p_dry.value.object.get("token_valid").?.bool);
    try t.expect(!p_dry.value.object.get("peer_authenticated").?.bool);
    try t.expect(!p_dry.value.object.get("authenticated").?.bool);
    try t.expect(!p_dry.value.object.get("session_established").?.bool);
    try t.expectEqual(wiz.Role.uninitialized, worker_state.role);

    var absent_out: std.Io.Writer.Allocating = .init(a);
    defer absent_out.deinit();
    var absent_err: std.Io.Writer.Allocating = .init(a);
    defer absent_err.deinit();
    try t.expectEqual(@as(u8, 1), try wiz.dispatch(a, t.io, &.{ "cluster", "join", join_uri }, &worker_ctx, &absent_out.writer, &absent_err.writer));
    try t.expect(std.mem.indexOf(u8, absent_err.written(), "unavailable") != null);
    try t.expectEqual(wiz.Role.uninitialized, worker_state.role);
    try t.expect(!worker_state.hasSessionKey());

    var rogue_state: wiz.ClusterState = .{};
    defer rogue_state.deinit(a);
    var rogue_ctx: wiz.RunContext = .{ .now_unix_s = now, .state = &rogue_state };
    var rogue_out: std.Io.Writer.Allocating = .init(a);
    defer rogue_out.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "init", "--name", "two-node", "--transport", "usb4" }, &rogue_ctx, &rogue_out.writer, &err_out.writer));
    rogue_state.cluster_id = coord_state.cluster_id;
    var rogue_acc: wiz.CoordinatorAcceptor = .{ .a = a, .io = t.io, .state = &rogue_state, .now_unix_s = now + 10 };
    defer rogue_acc.deinit();
    worker_ctx.peer_exchange = rogue_acc.exchange();

    var bad_out: std.Io.Writer.Allocating = .init(a);
    defer bad_out.deinit();
    var bad_err: std.Io.Writer.Allocating = .init(a);
    defer bad_err.deinit();
    try t.expectEqual(@as(u8, 1), try wiz.dispatch(a, t.io, &.{ "cluster", "join", join_uri }, &worker_ctx, &bad_out.writer, &bad_err.writer));
    try expectNoSecretLeak(bad_err.written(), &verified);
    try t.expectEqual(wiz.Role.uninitialized, worker_state.role);
    try t.expect(!worker_state.hasSessionKey());
    try t.expectEqual(@as(usize, 0), rogue_state.peers.items.len);

    var real_acc: wiz.CoordinatorAcceptor = .{ .a = a, .io = t.io, .state = &coord_state, .now_unix_s = now + 10 };
    defer real_acc.deinit();
    worker_ctx.peer_exchange = real_acc.exchange();

    var join_json: std.Io.Writer.Allocating = .init(a);
    defer join_json.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "join", join_uri, "--iface", "en6", "--json" }, &worker_ctx, &join_json.writer, &err_out.writer));
    try expectNoSecretLeak(join_json.written(), &verified);
    try t.expectEqual(wiz.Role.worker, worker_state.role);
    try t.expect(worker_state.hasSessionKey() and coord_state.hasSessionKey());
    try t.expectEqualSlices(u8, &coord_state.session_key.?, &worker_state.session_key.?);
    try expectNoKeyLeak(join_json.written(), &worker_state.session_key.?);
    try t.expectEqual(@as(usize, 1), coord_state.peers.items.len);

    var p_join = try std.json.parseFromSlice(std.json.Value, a, join_json.written(), .{});
    defer p_join.deinit();
    try t.expect(p_join.value.object.get("peer_authenticated").?.bool);
    try t.expect(p_join.value.object.get("session_established").?.bool);
    try t.expectEqualStrings(&coord_state.sessionFingerprintHex().?, p_join.value.object.get("session_fingerprint").?.string);

    var status_json: std.Io.Writer.Allocating = .init(a);
    defer status_json.deinit();
    coord_ctx.now_unix_s = now + 600;
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "status", "--json" }, &coord_ctx, &status_json.writer, &err_out.writer));
    try expectNoSecretLeak(status_json.written(), &verified);
    try expectNoKeyLeak(status_json.written(), &coord_state.session_key.?);
    var p_status = try std.json.parseFromSlice(std.json.Value, a, status_json.written(), .{});
    defer p_status.deinit();
    try t.expect(!p_status.value.object.get("token_active").?.bool);
    try t.expect(p_status.value.object.get("session_established").?.bool);
    try t.expectEqualStrings("[REDACTED]", p_status.value.object.get("token_secret").?.string);
}

test "coordinator acceptor rejects replay, wrong joiner proof, nonce echo, and expired tokens" {
    const a = t.allocator;
    const now: i64 = 1_760_000_000;
    var coord_state: wiz.ClusterState = .{};
    defer coord_state.deinit(a);
    var coord_ctx: wiz.RunContext = .{ .now_unix_s = now, .state = &coord_state };
    var init_json: std.Io.Writer.Allocating = .init(a);
    defer init_json.deinit();
    var err_out: std.Io.Writer.Allocating = .init(a);
    defer err_out.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "init", "--name", "acc-guard", "--transport", "usb4", "--ttl", "120", "--json" }, &coord_ctx, &init_json.writer, &err_out.writer));
    var p_init = try std.json.parseFromSlice(std.json.Value, a, init_json.written(), .{});
    defer p_init.deinit();
    const join_uri = p_init.value.object.get("join_uri").?.string;
    const cmd_argv = try splitPosixSingleQuoted(a, p_init.value.object.get("join_command").?.string);
    defer {
        for (cmd_argv) |s| a.free(s);
        a.free(cmd_argv);
    }
    try t.expectEqualStrings(join_uri, cmd_argv[3]);

    var acc: wiz.CoordinatorAcceptor = .{ .a = a, .io = t.io, .state = &coord_state, .now_unix_s = now + 5 };
    defer acc.deinit();
    var j_nonce: wiz.Nonce = undefined;
    try t.io.randomSecure(&j_nonce);
    const ch = try acc.begin(.{ .cluster_id = coord_state.cluster_id, .requested_transport = .thunderbolt, .joiner_nonce = j_nonce, .joiner_name = "peer-1", .joiner_endpoint = "127.0.0.1:7430" });
    var bad_proof = ch.coordinator_proof;
    bad_proof[0] ^= 0xff;
    try t.expectError(error.PeerAuthFailed, acc.finish(.{ .joiner_proof = bad_proof }));
    try t.expectError(error.NoPendingChallenge, acc.finish(.{ .joiner_proof = bad_proof }));
    try t.expectEqual(@as(usize, 0), coord_state.peers.items.len);

    acc.now_unix_s = now + 120;
    try t.expectError(error.TokenExpired, acc.begin(.{ .cluster_id = coord_state.cluster_id, .requested_transport = .thunderbolt, .joiner_nonce = j_nonce, .joiner_name = "peer-1", .joiner_endpoint = "127.0.0.1:7430" }));

    const EchoMock = struct {
        finish_called: bool = false,
        fn beginFn(ctx: *anyopaque, hello: wiz.PeerHello) anyerror!wiz.PeerChallenge {
            _ = ctx;
            return .{ .coordinator_nonce = hello.joiner_nonce, .coordinator_proof = @splat(0x42) };
        }
        fn finishFn(ctx: *anyopaque, confirm: wiz.PeerConfirm) anyerror!void {
            _ = confirm;
            @as(*@This(), @ptrCast(@alignCast(ctx))).finish_called = true;
        }
    };
    var mock: EchoMock = .{};
    var w_state: wiz.ClusterState = .{};
    defer w_state.deinit(a);
    var w_ctx: wiz.RunContext = .{ .local_caps = net.TransportCaps.forMode(.usb4, false, true), .now_unix_s = now + 5, .peer_exchange = .{ .ctx = &mock, .begin = EchoMock.beginFn, .finish = EchoMock.finishFn }, .state = &w_state };
    var w_out: std.Io.Writer.Allocating = .init(a);
    defer w_out.deinit();
    var w_err: std.Io.Writer.Allocating = .init(a);
    defer w_err.deinit();
    try t.expectEqual(@as(u8, 1), try wiz.dispatch(a, t.io, &.{ "cluster", "join", join_uri }, &w_ctx, &w_out.writer, &w_err.writer));
    try t.expect(!mock.finish_called);
    try t.expectEqual(wiz.Role.uninitialized, w_state.role);
}

test "session key fingerprinting borrows key by pointer and clears state on overwrite and deinit" {
    const a = t.allocator;
    var state: wiz.ClusterState = .{};
    defer state.deinit(a);
    try t.expectEqual(@as(?[16]u8, null), state.sessionFingerprintHex());

    var sk1: wiz.Secret = @splat(0x11);
    var sk2: wiz.Secret = @splat(0x22);
    defer std.crypto.secureZero(u8, &sk1);
    defer std.crypto.secureZero(u8, &sk2);

    state.installSessionKey(&sk1);
    const fp1 = state.sessionFingerprintHex().?;
    state.installSessionKey(&sk2);
    const fp2 = state.sessionFingerprintHex().?;
    try t.expect(!std.mem.eql(u8, &fp1, &fp2));

    var ctx: wiz.RunContext = .{ .now_unix_s = 1_760_000_000, .state = &state };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err_w: std.Io.Writer.Allocating = .init(a);
    defer err_w.deinit();
    try t.expectEqual(@as(u8, 0), try wiz.dispatch(a, t.io, &.{ "cluster", "status", "--json" }, &ctx, &out.writer, &err_w.writer));
    try expectNoKeyLeak(out.written(), &sk2);
    var p = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer p.deinit();
    try t.expectEqualStrings(&fp2, p.value.object.get("session_fingerprint").?.string);

    state.deinit(a);
    try t.expectEqual(@as(?wiz.Secret, null), state.session_key);
    try t.expectEqual(@as(?[16]u8, null), state.sessionFingerprintHex());
}
