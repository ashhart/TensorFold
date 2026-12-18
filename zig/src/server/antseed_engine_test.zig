//! Host tests for Antseed engine upgrades: `/v1/capabilities`, signed witness receipts, `e2e_v4`, and `tf_act_v1`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const listener = @import("listener.zig");
const capabilities = @import("capabilities_route.zig");
const witness = @import("witness.zig");
const receipt = @import("witness_receipt.zig");
const e2e_v4 = @import("e2e_v4.zig");
const tf_act = @import("tf_act_v1.zig");
const fixture = @import("witness_fixture.zig");
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const posix = @import("sys").posix;
const t = std.testing;
const Allocator = std.mem.Allocator;

const CapEngine = struct {
    lanes: u32 = 4,
    window: u32 = 32768,
    reported_window: ?u32 = null,
    prompt_cache: bool = true,
    cache_salt: bool = true,
    reasoning: bool = true,
    mem: ?api.Memory = .{ .active = 2 * 1024 * 1024 * 1024, .limit = 10 * 1024 * 1024 * 1024 },

    fn engine(e: *CapEngine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ptr: *anyopaque) *CapEngine {
        return @ptrCast(@alignCast(ptr));
    }
    fn info(ptr: *anyopaque) api.Info {
        const e = cast(ptr);
        return .{ .lanes = e.lanes, .context_window = e.window, .reported_context_window = e.reported_window, .prompt_cache = e.prompt_cache, .cache_salt = e.cache_salt, .reasoning = e.reasoning };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(ptr: *anyopaque, _: bool) ?api.Memory {
        return cast(ptr).mem;
    }
};

fn httpGet(a: Allocator, port: u16, req_path: []const u8) ![]const u8 {
    const raw = try std.fmt.allocPrint(a, "GET {s} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", .{req_path});
    const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const len = std.Io.Threaded.addressToPosix(&address, &storage);
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.Socket;
    const fd: posix.socket_t = @intCast(rc);
    defer _ = posix.system.close(fd);
    if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.Connect;
    var sent: usize = 0;
    while (sent < raw.len) {
        const n = posix.system.write(fd, raw[sent..].ptr, raw.len - sent);
        if (posix.errno(n) != .SUCCESS or n == 0) return error.Write;
        sent += @intCast(n);
    }
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
        if (try posix.poll(&fds, 5000) == 0) return error.Timeout;
        const n = posix.system.read(fd, &buf, buf.len);
        if (posix.errno(n) != .SUCCESS) return error.Read;
        if (n == 0) return out.items;
        try out.appendSlice(a, buf[0..@intCast(n)]);
    }
}

test "antseed engine: GET /v1/capabilities normalizes backends and reports honest live fields over HTTP" {
    try t.expectEqualStrings("mlx_tf", capabilities.normalizeBackend("metal"));
    try t.expectEqualStrings("mlx_tf", capabilities.normalizeBackend("MLX-Metal"));
    try t.expectEqualStrings("cuda", capabilities.normalizeBackend("cuda"));
    try t.expectEqualStrings("vulkan_tf", capabilities.normalizeBackend("vulkan"));
    try t.expectEqualStrings("rocm", capabilities.normalizeBackend("rocm"));
    try t.expectEqualStrings("cpu", capabilities.normalizeBackend(""));
    try t.expectEqual(@as(u64, 0), capabilities.freeMemMib(.{ .active = 9 << 30, .limit = 4 << 30 }));
    try t.expectEqual(@as(u64, 0), capabilities.freeMemMib(null));
    // Unisolated prompt cache without cache_salt must NEVER advertise session_kv_cache: true
    try t.expect(!capabilities.sessionKvCache(.{ .prompt_cache = true, .cache_salt = false }, .{}));
    try t.expect(capabilities.sessionKvCache(.{ .prompt_cache = true, .cache_salt = true }, .{}));
    try t.expect(!capabilities.sessionKvCache(.{ .prompt_cache = true, .cache_salt = true, .prompt_cache_plan = .{ .source = .explicit, .budget_bytes = 0, .explicit_budget = true } }, .{}));

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][2][]const u8{ .{ "metal", "mlx_tf" }, .{ "cuda", "cuda" }, .{ "vulkan", "vulkan_tf" } }) |pair| {
        var eng: CapEngine = .{ .reported_window = 65536 };
        const srv = try server.Server.init(t.allocator, t.io, eng.engine(), ByteText.model(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .enable_thinking = true,
            .use_drafts = false,
            .keep_warm_s = 0,
            .identity = .{ .backend = pair[0], .device = "Apple M4 Max", .version = "1.9.0" },
        }, null);
        defer srv.deinit();
        const lis = try listener.Listener.open(.{ .ip4 = .loopback(0) });
        var stop: std.atomic.Value(bool) = .init(false);
        const accept = try std.Thread.spawn(.{}, server.Server.serve, .{ srv, lis, &stop });
        defer {
            stop.store(true, .release);
            accept.join();
            while (srv.open_connections.load(.acquire) > 0) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
            lis.close();
        }
        const reply = try httpGet(a, lis.port(), capabilities.path);
        try fixture.expectStatus(reply, 200);
        const v = try fixture.payload(a, reply);
        try t.expectEqualStrings(pair[1], v.strField("backend").?);
        try t.expectEqual(@as(?i64, 4), v.get("max_parallel").?.int64());
        try t.expectEqual(@as(?i64, 65536), v.get("context_tokens").?.int64());
        try t.expectEqual(false, v.get("thinking_supported").?.bool);
        try t.expectEqual(true, v.get("session_kv_cache").?.bool);
        try t.expectEqual(true, v.get("confidential").?.bool);
        try t.expectEqual(false, v.get("execution_witness").?.bool);
        try t.expectEqual(false, v.get("e2e_v4").?.bool);
        try t.expectEqual(false, v.get("e2e_v4_key_exchange").?.bool);
        try t.expectEqual(false, v.get("tf_act_v1").?.bool);
        try t.expectEqual(true, v.get("tf_act_v1_codec").?.bool);
        try t.expectEqual(@as(?i64, 8192), v.get("free_mem_mib").?.int64());
        try t.expectEqualStrings("Apple M4 Max", v.strField("device").?);
        try t.expectEqualStrings("1.9.0", v.strField("version").?);

        srv.config.cortheon = true;
        try t.expectEqual(false, (try fixture.payload(a, try httpGet(a, lis.port(), capabilities.path))).get("confidential").?.bool);
        srv.config.cortheon = false;
        srv.config.vision_urls = true;
        try t.expectEqual(false, (try fixture.payload(a, try httpGet(a, lis.port(), capabilities.path))).get("confidential").?.bool);
        srv.config.vision_urls = false;
        srv.config.request_log = "/tmp/req.log";
        try t.expectEqual(false, (try fixture.payload(a, try httpGet(a, lis.port(), capabilities.path))).get("confidential").?.bool);
        srv.draining.store(true, .seq_cst);
        try fixture.expectStatus(try httpGet(a, lis.port(), capabilities.path), 503);
    }
}

test "antseed engine: witness_receipt signs, verifies, rejects tampering and guards logprob rows" {
    const w_hex: [64]u8 = @splat('a');
    const b_hex: [64]u8 = @splat('b');
    const i_hex: [32]u8 = @splat('c');
    const msg = try receipt.receiptMessage(&w_hex, &b_hex, 42, 17, &receipt.zero_topk_hex, &i_hex, 3);
    try t.expectEqual(@as(usize, 341), msg.len);
    const digest = receipt.receiptDigest(&w_hex, &b_hex, 42, 17, &receipt.zero_topk_hex, &i_hex, 3);
    var msg_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&msg, &msg_sha, .{});
    try t.expectEqualSlices(u8, &digest, &msg_sha);
    try t.expectEqualStrings("fc2c58d290c3657fe524709df5f7364bfef8ad7945573b2078903f3292fedc3e", &std.fmt.bytesToHex(digest, .lower));

    var kp = try receipt.Ecdsa.KeyPair.generateDeterministic(@splat(0x42));
    defer std.crypto.secureZero(u8, &kp.secret_key.bytes);
    const pub_hex = receipt.pubkeyHex(&kp);
    try t.expectEqualStrings("042ca00e33928e5b66cc63a70e91c78f5d9e0db34711f9108778151912d389c589c6c886572fd6dad9d01e0b98c5fec3276e9a2e4b89705140f564f7eb65016b95", &pub_hex);
    const sig_hex = try receipt.signReceipt(&kp, &w_hex, &b_hex, 42, 17, &receipt.zero_topk_hex, &i_hex, 3, null);
    try t.expectEqualStrings("28b9d0bf8c75f65a21b553e7d048d637a0c5d43a2b1082cd2c8a41affb61a4832ee00bb9d1760eea74300a391acb950c5606df318b987098110ca8531b50805b", &sig_hex);
    try receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &b_hex, 42, 17, &receipt.zero_topk_hex, &i_hex, 3);
    const k_sig = try e2e_v4.signKeyAnnouncement(&kp, &w_hex, "5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b", &i_hex, 3, 1700003600, null);
    try t.expectEqualStrings("720182c4962deff5efeb8df531925720ebf43d67e8139bd974c37af4799e149343623f962e13aebba0777b5398a7d9c55a5cfee3f1f0ce426e8fd2f7be0bbccd", &k_sig);
    try e2e_v4.verifyKeyAnnouncement(&pub_hex, &k_sig, &w_hex, "5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b", &i_hex, 3, 1700003600);

    var bad_w = w_hex;
    bad_w[0] = 'f';
    var bad_b = b_hex;
    bad_b[0] = 'f';
    var bad_t = receipt.zero_topk_hex;
    bad_t[0] = '1';
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &bad_w, &b_hex, 42, 17, &receipt.zero_topk_hex, &i_hex, 3));
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &bad_b, 42, 17, &receipt.zero_topk_hex, &i_hex, 3));
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &b_hex, 43, 17, &receipt.zero_topk_hex, &i_hex, 3));
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &b_hex, 42, 18, &receipt.zero_topk_hex, &i_hex, 3));
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &b_hex, 42, 17, &bad_t, &i_hex, 3));

    const s0a = [_]receipt.LogitEntry{ .{ .token_id = 9, .logit = -1.25 }, .{ .token_id = 3, .logit = -0.0 } };
    const s0b = [_]receipt.LogitEntry{ .{ .token_id = 3, .logit = 0.0 }, .{ .token_id = 9, .logit = -1.25 } };
    const s1 = [_]receipt.LogitEntry{.{ .token_id = 1, .logit = 2.5 }};
    const h1 = try receipt.computeTopKLogitSha256(t.allocator, &.{ &s0a, &s1 });
    const h2 = try receipt.computeTopKLogitSha256(t.allocator, &.{ &s0b, &s1 });
    try t.expectEqualSlices(u8, &h1, &h2);
    try t.expectEqualSlices(u8, &@as([32]u8, @splat(0)), &try receipt.computeTopKLogitSha256(t.allocator, &.{}));
    const bad_nan = [_]receipt.LogitEntry{.{ .token_id = 1, .logit = std.math.nan(f32) }};
    const bad_inf = [_]receipt.LogitEntry{.{ .token_id = 1, .logit = std.math.inf(f32) }};
    try t.expectError(error.NonFiniteLogit, receipt.computeTopKLogitSha256(t.allocator, &.{&bad_nan}));
    try t.expectError(error.NonFiniteLogit, receipt.computeTopKLogitSha256(t.allocator, &.{&bad_inf}));
    const oob_row: api.LogprobRow = .{ .token = 1, .logprob = -0.5, .count = 25 };
    try t.expectEqualStrings(&receipt.zero_topk_hex, &try receipt.computeLogprobRowsHex(t.allocator, &.{oob_row}));
}

test "antseed engine: e2e_v4 HTTP /v1/e2e/key and signed execution_witness reply receipt verify end-to-end" {
    var c = try fixture.Checkpoint.init();
    defer c.deinit();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var off_eng: fixture.Engine = .{};
    var off: fixture.Harness = .{};
    try off.start(&off_eng, null, null, .{});
    defer off.deinit();
    try fixture.expectStatus(try off.ask(a, "GET", e2e_v4.path, "", "localhost", ""), 404);

    var eng: fixture.Engine = .{};
    var h: fixture.Harness = .{};
    try h.start(&eng, null, &c, .{ .execution_witness = true, .unix_socket = "test" });
    defer h.deinit();
    try fixture.expectStatus(try h.ask(a, "GET", e2e_v4.path, "", "localhost", ""), 503);
    h.state.?.start(h.srv);
    _ = fixture.settled(h.state.?, h.srv);

    const cap = try fixture.payload(a, try h.ask(a, "GET", capabilities.path, "", "localhost", ""));
    try t.expect(cap.get("execution_witness").?.bool and cap.get("e2e_v4_key_exchange").?.bool and !cap.get("e2e_v4").?.bool);
    const w_doc = try fixture.payload(a, try h.ask(a, "GET", witness.path, "", "localhost", ""));
    const k_reply = try h.ask(a, "GET", e2e_v4.path, "", "localhost", "");
    try fixture.expectStatus(k_reply, 200);
    const k_doc = try fixture.payload(a, k_reply);
    try t.expectEqual(@as(?i64, 4), k_doc.get("version").?.int64());
    try t.expectEqualStrings(w_doc.strField("signing_pubkey").?, k_doc.strField("signing_pubkey").?);
    try t.expectEqualStrings(w_doc.strField("witness").?, k_doc.strField("witness").?);
    try e2e_v4.verifyKeyAnnouncement(
        k_doc.strField("signing_pubkey").?,
        k_doc.strField("signature").?,
        k_doc.strField("witness").?,
        k_doc.strField("e2e_pubkey").?,
        k_doc.strField("instance").?,
        @intCast(k_doc.get("epoch").?.int64().?),
        @intCast(k_doc.get("expires_at").?.int64().?),
    );
    try t.expectError(error.SignatureVerificationFailed, e2e_v4.verifyKeyAnnouncement(
        k_doc.strField("signing_pubkey").?,
        k_doc.strField("signature").?,
        k_doc.strField("witness").?,
        k_doc.strField("e2e_pubkey").?,
        k_doc.strField("instance").?,
        @intCast(k_doc.get("epoch").?.int64().? + 1),
        @intCast(k_doc.get("expires_at").?.int64().?),
    ));

    const comp = try fixture.payload(a, try h.ask(a, "POST", "/v1/completions", "", "localhost", "{\"model\":\"m\",\"prompt\":[104,105],\"max_tokens\":1,\"temperature\":0,\"execution_witness\":true}"));
    const ew = comp.get("execution_witness").?;
    try t.expectEqual(@as(?i64, 2), ew.get("prompt_tokens").?.int64());
    try t.expectEqual(@as(?i64, 1), ew.get("completion_tokens").?.int64());
    try t.expectEqualStrings(&receipt.zero_topk_hex, ew.strField("topk_logit_sha256").?);
    try receipt.verifyReceipt(
        ew.strField("signing_pubkey").?,
        ew.strField("receipt_sig").?,
        ew.strField("witness").?,
        ew.strField("binding").?,
        @intCast(ew.get("prompt_tokens").?.int64().?),
        @intCast(ew.get("completion_tokens").?.int64().?),
        ew.strField("topk_logit_sha256").?,
        ew.strField("instance").?,
        @intCast(ew.get("epoch").?.int64().?),
    );
}

test "antseed engine: e2e_v4 dedicated mlock page, AIP-8 AEAD round trip, tamper rejections, and golden vector" {
    const X25519 = std.crypto.dh.X25519;
    var buyer_seed: [32]u8 = undefined;
    var engine_seed: [32]u8 = undefined;
    for (0..32) |i| {
        buyer_seed[i] = @intCast(i + 1);
        engine_seed[i] = @intCast(i + 0x21);
    }
    const buyer_kp = X25519.KeyPair.generateDeterministic(buyer_seed);
    const eng_state = try e2e_v4.State.initDeterministic(engine_seed);
    defer eng_state.deinit();
    const other_state = try e2e_v4.State.init(t.io);
    try t.expectEqual(@as(usize, 0), @intFromPtr(eng_state) % std.heap.pageSize());
    try t.expectEqual(@as(usize, 0), @intFromPtr(other_state) % std.heap.pageSize());
    try t.expect(@intFromPtr(eng_state) != @intFromPtr(other_state));
    other_state.deinit();
    try t.expectEqualStrings("07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c", &std.fmt.bytesToHex(buyer_kp.public_key, .lower));
    try t.expectEqualStrings("5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b", &eng_state.pubkeyHex());

    const req_route = "POST /v1/chat/completions";
    const model = "qwen3-32b";
    const witness_hex: [64]u8 = @splat('a');
    const req_pt = "{\"model\":\"qwen3-32b\",\"prompt\":\"hi\"}";
    var sealed_req = try e2e_v4.sealRequest(t.allocator, buyer_kp.secret_key, buyer_kp.public_key, eng_state.keypair.public_key, req_route, model, &witness_hex, req_pt);
    defer t.allocator.free(sealed_req.sealed);
    defer sealed_req.keys.zeroize();
    try t.expectEqualStrings("4a03fc82ee263dc9b9227b032c3f0d1295adff94c881c32464bb99e7ced7d4f9", &std.fmt.bytesToHex(sealed_req.keys.req_key, .lower));
    try t.expectEqualStrings("2f210d1bf75315912c6390818dd3e5d7942588576dbd78d13a58455804869f18", &std.fmt.bytesToHex(sealed_req.keys.resp_key, .lower));
    var req_hex_buf: [256]u8 = undefined;
    try t.expectEqualStrings("eae58d6d96f8039da4a9b6b208e0731a6ff4dae7dc1180a5afe884f9e45e5d748fc5ba82f72a82e7d55f63348ddc0054f9e71f", std.fmt.bufPrint(&req_hex_buf, "{x}", .{sealed_req.sealed}) catch unreachable);

    var opened_req = try e2e_v4.openRequest(t.allocator, eng_state.keypair.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, req_route, model, &witness_hex, sealed_req.sealed);
    defer t.allocator.free(opened_req.plaintext);
    defer opened_req.keys.zeroize();
    try t.expectEqualStrings(req_pt, opened_req.plaintext);

    var bad_witness = witness_hex;
    bad_witness[0] = 'b';
    try t.expectError(error.AuthenticationFailed, e2e_v4.openRequest(t.allocator, eng_state.keypair.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, req_route, model, &bad_witness, sealed_req.sealed));
    try t.expectError(error.AuthenticationFailed, e2e_v4.openRequest(t.allocator, eng_state.keypair.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, req_route, "other-model", &witness_hex, sealed_req.sealed));
    try t.expectError(error.AuthenticationFailed, e2e_v4.openRequest(t.allocator, eng_state.keypair.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, "POST /v1/completions", model, &witness_hex, sealed_req.sealed));
    const tampered = try t.allocator.dupe(u8, sealed_req.sealed);
    defer t.allocator.free(tampered);
    tampered[0] ^= 0x01;
    try t.expectError(error.AuthenticationFailed, e2e_v4.openRequest(t.allocator, eng_state.keypair.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, req_route, model, &witness_hex, tampered));
    try t.expectError(error.IdentityElement, e2e_v4.deriveSessionKeys(t.allocator, eng_state.keypair.secret_key, @splat(0), @splat(0), eng_state.keypair.public_key, model, &witness_hex));

    const resp_salt = [16]u8{ 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f };
    var resp_key = e2e_v4.deriveResponseSessionKey(opened_req.keys.resp_key, resp_salt);
    defer e2e_v4.zeroize(&resp_key);
    try t.expectEqualStrings("95c55be981730f68cdf12fa6af93d759424c35f1d01370175ac04d47993069e5", &std.fmt.bytesToHex(resp_key, .lower));
    const c0 = try e2e_v4.sealResponse(t.allocator, resp_key, 200, 0, false, "data: {\"delta\":\"hello\"}");
    defer t.allocator.free(c0);
    const c1 = try e2e_v4.sealResponse(t.allocator, resp_key, 200, 1, true, "");
    defer t.allocator.free(c1);
    var r0_hex: [128]u8 = undefined;
    var r1_hex: [64]u8 = undefined;
    try t.expectEqualStrings("06b9654d71f2c6efbbb42939d1d65c9bcfa2b2dab952af5d7a5fa5c33f6e43cb869eb5455c2908", std.fmt.bufPrint(&r0_hex, "{x}", .{c0}) catch unreachable);
    try t.expectEqualStrings("a73a6bb75d1e1ddd98f7c69fde2ca0bb", std.fmt.bufPrint(&r1_hex, "{x}", .{c1}) catch unreachable);
    const p0 = try e2e_v4.openResponse(t.allocator, resp_key, 200, 0, false, c0);
    defer t.allocator.free(p0);
    const p1 = try e2e_v4.openResponse(t.allocator, resp_key, 200, 1, true, c1);
    defer t.allocator.free(p1);
    try t.expectEqualStrings("data: {\"delta\":\"hello\"}", p0);
    try t.expectEqual(@as(usize, 0), p1.len);
    try t.expectError(error.AuthenticationFailed, e2e_v4.openResponse(t.allocator, resp_key, 500, 0, false, c0));
    try t.expectError(error.AuthenticationFailed, e2e_v4.openResponse(t.allocator, resp_key, 200, 1, false, c0));
    try t.expectError(error.AuthenticationFailed, e2e_v4.openResponse(t.allocator, resp_key, 200, 0, true, c0));
    var bad_keys = try e2e_v4.deriveSessionKeys(t.allocator, buyer_kp.secret_key, eng_state.keypair.public_key, buyer_kp.public_key, eng_state.keypair.public_key, model, &bad_witness);
    defer bad_keys.zeroize();
    var bad_resp_key = e2e_v4.deriveResponseSessionKey(bad_keys.resp_key, resp_salt);
    defer e2e_v4.zeroize(&bad_resp_key);
    try t.expectError(error.AuthenticationFailed, e2e_v4.openResponse(t.allocator, bad_resp_key, 200, 0, false, c0));
}

test "antseed engine: tf_act_v1 INT8_BLK64, BF16 clamping, tamper rejections, and golden vector" {
    const circuit_id = [16]u8{ 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff };
    const vals = [_]f32{ 1.5, -2.25, 0.0, 0.5 };
    const q_payload = try tf_act.quantizeInt8Blk64(t.allocator, &vals);
    defer t.allocator.free(q_payload);
    var p_hex: [32]u8 = undefined;
    try t.expectEqualStrings("4522913c5581001c", std.fmt.bufPrint(&p_hex, "{x}", .{q_payload}) catch unreachable);

    const tree_mask = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    const wire = try tf_act.encodeActivationFrame(t.allocator, .{
        .circuit_id = circuit_id,
        .stage_from = 0,
        .stage_to = 1,
        .pos_offset = 12,
        .seq_len = 2,
        .d_model = 2,
        .dtype = .int8_blk64,
        .tree_mask = &tree_mask,
        .payload = q_payload,
    });
    defer t.allocator.free(wire);
    var f_hex: [256]u8 = undefined;
    try t.expectEqualStrings(
        "5446414301010000000100112233445566778899aabbccddeeff0000000c00000002000000020000000400000008fc7cd7defd77aa10577174371947db0a6092ebb452c00852b2c1b2bbe7cb4f95deadbeef4522913c5581001c",
        std.fmt.bufPrint(&f_hex, "{x}", .{wire}) catch unreachable,
    );
    const decoded = try tf_act.decodeActivationFrame(wire);
    try t.expectEqual(@as(u16, 1), decoded.stage_to);
    try t.expectEqualSlices(u8, &tree_mask, decoded.tree_mask);
    const restored = try tf_act.dequantizeFramePayload(t.allocator, decoded);
    defer t.allocator.free(restored);
    for (vals, restored) |orig, got| try t.expect(@abs(orig - got) < 0.02);

    for ([_]usize{ 6, 78, wire.len - 1 }) |flip_idx| {
        const bad = try t.allocator.dupe(u8, wire);
        defer t.allocator.free(bad);
        bad[flip_idx] ^= 0x01;
        try t.expectError(error.ChecksumMismatch, tf_act.decodeActivationFrame(bad));
    }

    const flt_max = std.math.floatMax(f32);
    const bf_vals = [_]f32{ 1.5, -2.25, flt_max, -flt_max };
    const bf_packed = try tf_act.encodeBf16(t.allocator, &bf_vals);
    defer t.allocator.free(bf_packed);
    var bf_hex: [32]u8 = undefined;
    try t.expectEqualStrings("c03f10c07f7f7fff", std.fmt.bufPrint(&bf_hex, "{x}", .{bf_packed}) catch unreachable);
    const bf_out = try tf_act.decodeBf16(t.allocator, bf_packed, 4);
    defer t.allocator.free(bf_out);
    try t.expectEqual(@as(f32, 1.5), bf_out[0]);
    try t.expect(std.math.isFinite(bf_out[2]) and std.math.isFinite(bf_out[3]));
    const bf_wire = try tf_act.encodeActivationFrame(t.allocator, .{
        .circuit_id = circuit_id,
        .stage_from = 1,
        .stage_to = 2,
        .pos_offset = 0,
        .seq_len = 2,
        .d_model = 2,
        .dtype = .bf16,
        .payload = bf_packed,
    });
    defer t.allocator.free(bf_wire);
    const bf_restored = try tf_act.dequantizeFramePayload(t.allocator, try tf_act.decodeActivationFrame(bf_wire));
    defer t.allocator.free(bf_restored);
    try t.expectEqualSlices(f32, bf_out, bf_restored);

    var multi: [70]f32 = undefined;
    for (&multi, 0..) |*slot, idx| slot.* = if (idx < 64) 0.0 else @as(f32, @floatFromInt(idx)) - 66.5;
    const multi_q = try tf_act.quantizeInt8Blk64(t.allocator, &multi);
    defer t.allocator.free(multi_q);
    try t.expectEqual(@as(usize, 68 + 4 + 6), multi_q.len);
    const multi_d = try tf_act.dequantizeInt8Blk64(t.allocator, multi_q, 70);
    defer t.allocator.free(multi_d);
    for (multi, multi_d) |orig, got| try t.expect(@abs(orig - got) < 0.05);

    var overflow_blk: [5]u8 = undefined;
    std.mem.writeInt(u32, overflow_blk[0..4], @bitCast(flt_max), .little);
    overflow_blk[4] = 2;
    try t.expectError(error.NonFiniteValue, tf_act.dequantizeInt8Blk64(t.allocator, &overflow_blk, 1));
    try t.expectError(error.NonFiniteValue, tf_act.decodeBf16(t.allocator, &.{ 0x80, 0x7f }, 1));
    try t.expectError(error.NonFiniteValue, tf_act.quantizeInt8Blk64(t.allocator, &.{std.math.nan(f32)}));
    try t.expectError(error.NonFiniteValue, tf_act.encodeBf16(t.allocator, &.{std.math.inf(f32)}));
}
