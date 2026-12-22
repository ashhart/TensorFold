//! Host tests for Antseed engine upgrades: `/v1/capabilities`, signed witness receipts, `e2e_v4`, and `tf_act_v1`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const listener = @import("listener.zig");
const capabilities = @import("capabilities_route.zig");
const witness = @import("witness.zig");
const witness_parts = @import("witness_parts.zig");
const receipt = @import("witness_receipt.zig");
const e2e_v4 = @import("e2e_v4.zig");
const tf_act = @import("tf_act_v1.zig");
const tf_grad = @import("tf_grad_v1.zig");
const forge_execute = @import("forge_execute.zig");
const swarm_hop = @import("swarm_hop.zig");
const auth = @import("auth.zig");
const cli = @import("cli.zig");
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
        try t.expectEqual(false, v.get("forge_execute").?.bool);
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

fn httpRaw(a: Allocator, port: u16, req_bytes: []const u8) ![]const u8 {
    const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const len = std.Io.Threaded.addressToPosix(&address, &storage);
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.Socket;
    const fd: posix.socket_t = @intCast(rc);
    defer _ = posix.system.close(fd);
    if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.Connect;
    var sent: usize = 0;
    while (sent < req_bytes.len) {
        const n = posix.system.write(fd, req_bytes[sent..].ptr, req_bytes.len - sent);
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

fn httpPost(a: Allocator, port: u16, req_path: []const u8, content_type: []const u8, extra_headers: []const u8, body: []const u8) ![]const u8 {
    const head = try std.fmt.allocPrint(
        a,
        "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n",
        .{ req_path, content_type, body.len, extra_headers },
    );
    const full = try std.mem.concat(a, u8, &.{ head, body });
    return httpRaw(a, port, full);
}

fn replyHeader(reply: []const u8, name: []const u8) ?[]const u8 {
    const sep = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return null;
    var lines = std.mem.splitSequence(u8, reply[0..sep], "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(line[0..colon], name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

fn replyBody(reply: []const u8) []const u8 {
    const sep = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return "";
    return reply[sep + 4 ..];
}

test "antseed engine: witness_receipt token-bound signing and tf_grad_v1 dense codec" {
    const w_hex: [64]u8 = @splat('a');
    const b_hex: [64]u8 = @splat('b');
    const i_hex: [32]u8 = @splat('c');
    const toks = [_][]const u8{ "hello", "world" };
    const ids = [_]u32{ 101, 202 };
    const et_no_ids = try receipt.hashEmittedTokensHex(&toks, null);
    const et_with_ids = try receipt.hashEmittedTokensHex(&toks, &ids);
    try t.expect(!std.mem.eql(u8, &et_no_ids, &et_with_ids));

    var kp = try receipt.Ecdsa.KeyPair.generateDeterministic(@splat(0x42));
    defer std.crypto.secureZero(u8, &kp.secret_key.bytes);
    const pub_hex = receipt.pubkeyHex(&kp);
    const sig_hex = try receipt.signReceiptWithTokens(&kp, &w_hex, &b_hex, 8, 2, &receipt.zero_topk_hex, &i_hex, 1, &et_with_ids, null);
    try receipt.verifyReceiptWithTokens(&pub_hex, &sig_hex, &w_hex, &b_hex, 8, 2, &receipt.zero_topk_hex, &i_hex, 1, &et_with_ids);
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceiptWithTokens(&pub_hex, &sig_hex, &w_hex, &b_hex, 8, 2, &receipt.zero_topk_hex, &i_hex, 1, &et_no_ids));
    try t.expectError(error.SignatureVerificationFailed, receipt.verifyReceipt(&pub_hex, &sig_hex, &w_hex, &b_hex, 8, 2, &receipt.zero_topk_hex, &i_hex, 1));

    // TF-GRAD/v1 encode/decode + tamper rejections
    const grads = [_]f32{ 0.5, -1.25, 0.0, 2.0, -0.75 };
    const frame = try tf_grad.encodeDense(t.allocator, &grads, 3, 4);
    defer t.allocator.free(frame);
    var dec = try tf_grad.decode(t.allocator, frame, grads.len);
    defer dec.deinit(t.allocator);
    try t.expectEqual(@as(u32, 3), dec.step_index);
    try t.expectEqual(@as(u32, 4), dec.inner_steps);
    try t.expectEqual(@as(u32, grads.len), dec.total_params);
    for (grads, dec.values) |orig, got| try t.expect(@abs(orig - got) < 0.03);

    const bad_digest = try t.allocator.dupe(u8, frame);
    defer t.allocator.free(bad_digest);
    bad_digest[bad_digest.len - 1] ^= 0x01;
    try t.expectError(error.ChecksumMismatch, tf_grad.decode(t.allocator, bad_digest, grads.len));

    const bad_reserved = try t.allocator.dupe(u8, frame);
    defer t.allocator.free(bad_reserved);
    bad_reserved[31] = 1;
    try t.expectError(error.NonZeroReserved, tf_grad.decode(t.allocator, bad_reserved, grads.len));

    const trailing = try std.mem.concat(t.allocator, u8, &.{ frame, &[_]u8{0x00} });
    defer t.allocator.free(trailing);
    try t.expectError(error.TrailingGarbage, tf_grad.decode(t.allocator, trailing, grads.len));
    try t.expectError(error.LengthMismatch, tf_grad.decode(t.allocator, frame, grads.len + 1));
    try t.expectError(error.NonFiniteNumber, tf_grad.encodeDense(t.allocator, &.{std.math.nan(f32)}, 0, 1));
}

test "antseed engine: POST /v1/forge/execute runs all 4 workloads, binds P-256 witness receipts, and enforces guards" {
    var c = try fixture.Checkpoint.init();
    defer c.deinit();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Disabled by default -> 404; enabled without hook or cpu-reference -> 503 forge_backend_unavailable.
    {
        var eng0: fixture.Engine = .{};
        var h0: fixture.Harness = .{};
        try h0.start(&eng0, null, null, .{});
        defer h0.deinit();
        try fixture.expectStatus(try httpPost(a, h0.listener.port(), forge_execute.path, "application/json", "", "{}"), 404);
        h0.srv.config.forge.enabled = true;
        try t.expectEqual(false, (try fixture.payload(a, try httpGet(a, h0.listener.port(), capabilities.path))).get("forge_execute").?.bool);
        try fixture.expectStatus(try httpPost(a, h0.listener.port(), forge_execute.path, "application/json", "", "{}"), 503);
    }

    var eng: fixture.Engine = .{};
    var h: fixture.Harness = .{};
    try h.start(&eng, null, &c, .{ .execution_witness = true, .unix_socket = "test" });
    defer h.deinit();
    h.srv.config.forge = .{ .enabled = true, .allow_cpu_reference = true };
    try t.expectEqual(true, (try fixture.payload(a, try httpGet(a, h.listener.port(), capabilities.path))).get("forge_execute").?.bool);

    const job_hash: [64]u8 = @splat('a');
    const model_sha: [40]u8 = @splat('b');
    const merkle: [64]u8 = @splat('c');
    const zero_sha: [64]u8 = @splat('0');
    const train_body = try std.fmt.allocPrint(
        a,
        "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j1\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"disagg_train\",\"backend\":\"mlx_tf\",\"slotIndex\":0,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"slotSpec\":{{\"totalParams\":16,\"innerSteps\":2,\"targetQuorum\":1,\"overcommitExtra\":0,\"outerLr\":0.1,\"outerMomentum\":0,\"maxRounds\":2,\"byzantineMode\":\"trimmed_mean\",\"maxByzantineFraction\":0.25}}}}",
        .{ job_hash, model_sha, merkle },
    );

    // Witness still pending -> must fail closed with 503.
    try fixture.expectStatus(try httpPost(a, h.listener.port(), forge_execute.path, "application/json", "", train_body), 503);

    h.state.?.start(h.srv);
    _ = fixture.settled(h.state.?, h.srv);

    // Wrong content-type -> 415.
    try fixture.expectStatus(try httpPost(a, h.listener.port(), forge_execute.path, "text/plain", "", train_body), 415);

    // Run all 4 workloads (including large synthetic_batch budget 1000x8192 and domain-separated round checkpoint) and verify P-256 receipts.
    const w_raw = [_]f32{ 1.0, -0.5, 0.25, 0.75 };
    const w_b64 = try forge_execute.encodeBase64(a, std.mem.sliceAsBytes(&w_raw));
    const valid_ckpt = forge_execute.computeCheckpointSha256Hex(2, std.mem.sliceAsBytes(&w_raw));
    // Golden vector computed independently by TypeScript `@tensorfold/forge` `computeCheckpointSha256(2, new Float32Array([1.0, -0.5, 0.25, 0.75]))`.
    try t.expectEqualStrings("398a44e170343b2af4ffd19475833b39e5332a400624b6d38deed3bd481e1b64", &valid_ckpt);
    const bodies = [_][]const u8{
        train_body,
        try std.fmt.allocPrint(
            a,
            "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j1c\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"disagg_train\",\"backend\":\"mlx_tf\",\"slotIndex\":0,\"roundIndex\":2,\"effectiveMemBudgetMib\":1024,\"checkpointSha256\":\"{s}\",\"baseWeightsF32Base64\":\"{s}\",\"slotSpec\":{{\"totalParams\":4,\"innerSteps\":2,\"targetQuorum\":1,\"overcommitExtra\":0,\"outerLr\":0.1,\"outerMomentum\":0,\"maxRounds\":4,\"byzantineMode\":\"trimmed_mean\",\"maxByzantineFraction\":0.25}}}}",
            .{ job_hash, model_sha, merkle, valid_ckpt[0..], w_b64 },
        ),
        try std.fmt.allocPrint(
            a,
            "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j2\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"quant_slice\",\"backend\":\"mlx_tf\",\"slotIndex\":1,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"slotSpec\":{{\"layerStart\":0,\"layerEnd\":3,\"expertsPerLayer\":2,\"targetBitWidths\":[4,8]}}}}",
            .{ job_hash, model_sha, merkle },
        ),
        try std.fmt.allocPrint(
            a,
            "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j3\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"calib_stats\",\"backend\":\"cuda\",\"slotIndex\":2,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"slotSpec\":{{\"shardCount\":2,\"hiddenDim\":8,\"sampleCount\":8}}}}",
            .{ job_hash, model_sha, merkle },
        ),
        try std.fmt.allocPrint(
            a,
            "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j4\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"synthetic_batch\",\"backend\":\"vulkan_tf\",\"slotIndex\":3,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"slotSpec\":{{\"batchCount\":1,\"promptsPerBatch\":1000,\"maxTokensPerPrompt\":8192,\"seedPrefixHex\":\"deadbeef01020304\"}}}}",
            .{ job_hash, model_sha, merkle },
        ),
    };

    for (bodies) |body| {
        const reply = try httpPost(a, h.listener.port(), forge_execute.path, "application/json", "", body);
        try fixture.expectStatus(reply, 200);
        const doc = try fixture.payload(a, reply);
        const wr = doc.get("witness_receipt").?;
        try receipt.verifyReceipt(
            wr.strField("signingPubKeyHex").?,
            wr.strField("signatureHex").?,
            wr.strField("witnessHex").?,
            wr.strField("bindingHex").?,
            @intCast(wr.get("promptTokens").?.int64().?),
            @intCast(wr.get("completionTokens").?.int64().?),
            wr.strField("topkLogitSha256").?,
            wr.strField("instanceHex").?,
            @intCast(wr.get("epoch").?.int64().?),
        );
    }

    // Mismatched checkpointSha256 or raw-bytes SHA without checkpoint domain/round -> 400; boolean outerLr -> 400.
    const bad_ckpt = try std.fmt.allocPrint(
        a,
        "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j5\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"disagg_train\",\"backend\":\"mlx_tf\",\"slotIndex\":0,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"checkpointSha256\":\"{s}\",\"baseWeightsF32Base64\":\"{s}\",\"slotSpec\":{{\"totalParams\":4,\"innerSteps\":2,\"targetQuorum\":1,\"overcommitExtra\":0,\"outerLr\":0.1,\"outerMomentum\":0,\"maxRounds\":2,\"byzantineMode\":\"trimmed_mean\",\"maxByzantineFraction\":0.25}}}}",
        .{ job_hash, model_sha, merkle, zero_sha, w_b64 },
    );
    try fixture.expectStatus(try httpPost(a, h.listener.port(), forge_execute.path, "application/json", "", bad_ckpt), 400);
    const bool_lr = try std.fmt.allocPrint(
        a,
        "{{\"version\":1,\"jobHash\":\"{s}\",\"jobId\":\"j6\",\"modelId\":\"m\",\"modelCommitSha\":\"{s}\",\"weightsMerkleRoot\":\"{s}\",\"workloadKind\":\"disagg_train\",\"backend\":\"mlx_tf\",\"slotIndex\":0,\"roundIndex\":0,\"effectiveMemBudgetMib\":1024,\"slotSpec\":{{\"totalParams\":4,\"innerSteps\":2,\"targetQuorum\":1,\"overcommitExtra\":0,\"outerLr\":true,\"outerMomentum\":0,\"maxRounds\":2,\"byzantineMode\":\"trimmed_mean\",\"maxByzantineFraction\":0.25}}}}",
        .{ job_hash, model_sha, merkle },
    );
    try fixture.expectStatus(try httpPost(a, h.listener.port(), forge_execute.path, "application/json", "", bool_lr), 400);

    // Draining server -> 503 (routed through request_gate).
    h.srv.draining.store(true, .seq_cst);
    try fixture.expectStatus(try httpPost(a, h.listener.port(), forge_execute.path, "application/json", "", train_body), 503);
}

test "antseed engine: POST /v1/swarm/hop handles TF-ACT/v1 hops, token-bound witness, 409 KV eviction, 503 states, and auth scopes" {
    var c = try fixture.Checkpoint.init();
    defer c.deinit();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Disabled by default -> 404.
    {
        var eng0: fixture.Engine = .{};
        var h0: fixture.Harness = .{};
        try h0.start(&eng0, null, null, .{});
        defer h0.deinit();
        try fixture.expectStatus(try httpPost(a, h0.listener.port(), swarm_hop.path, "application/octet-stream", "", ""), 404);
    }

    // Keyed final stage with witness enabled.
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    try tmp_dir.dir.writeFile(t.io, .{ .sub_path = "keys.txt", .data = "infer[inference]: key-infer-1\nreader[read]: key-read-1\n" });
    const keys_path = try std.fs.path.join(a, &.{ try tmp_dir.dir.realPathFileAlloc(t.io, ".", a), "keys.txt" });
    const keys_pathz = try a.dupeSentinel(u8, keys_path, 0);
    _ = @import("sys").c.chmod(keys_pathz, 0o600);
    var problem: []const u8 = "";
    var key_store = try auth.Store.init(t.allocator, &.{}, "", keys_path, false, &problem);
    defer key_store.deinit();

    var eng: fixture.Engine = .{};
    const srv = try server.Server.init(t.allocator, t.io, eng.engine(), ByteText.model(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .keep_warm_s = 0,
        .swarm = .{ .enabled = true, .stage_index = 1, .final_stage = true, .layer_start = 16, .layer_end = 31 },
    }, &key_store);
    defer srv.deinit();
    const w_text = try witness_parts.Text.stamp(t.allocator, t.io, c.path, null);
    defer w_text.deinit();
    const w_bin = try c.binary();
    defer w_bin.close(t.io);
    const w_state = try witness.State.init(t.allocator, t.io, srv, .{ .execution_witness = true, .api_key = &.{"k"} }, w_bin, w_text);
    defer w_state.deinit();
    srv.witness = w_state;
    w_state.start(srv);
    _ = fixture.settled(w_state, srv);

    const lis = try listener.Listener.open(.{ .ip4 = .loopback(0) });
    var stop: std.atomic.Value(bool) = .init(false);
    const accept = try std.Thread.spawn(.{}, server.Server.serve, .{ srv, lis, &stop });
    defer {
        stop.store(true, .release);
        accept.join();
        while (srv.open_connections.load(.acquire) > 0) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        lis.close();
    }

    const circuit_id = [16]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const vals = [_]f32{ 0.5, -0.25, 1.0, 0.75, -0.5, 0.25, 0.1, -0.9 };
    const q_payload = try tf_act.quantizeInt8Blk64(a, &vals);
    const in_frame = try tf_act.encodeActivationFrame(a, .{
        .circuit_id = circuit_id,
        .stage_from = 0,
        .stage_to = 1,
        .pos_offset = 0,
        .seq_len = 2,
        .d_model = 4,
        .dtype = .int8_blk64,
        .payload = q_payload,
    });

    // Missing key -> 401; [read] key -> 403; [inference] key -> 200.
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", "", in_frame), 401);
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", "Authorization: Bearer key-read-1\r\n", in_frame), 403);
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/json", "Authorization: Bearer key-infer-1\r\n", in_frame), 415);

    const auth_hdr = "Authorization: Bearer key-infer-1\r\nx-tf-prompt-tokens: 6\r\n";
    const ok_reply = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame);
    try fixture.expectStatus(ok_reply, 200);
    try t.expectEqualStrings("active", replyHeader(ok_reply, "x-tf-stage-state").?);
    try t.expectEqualStrings("6", replyHeader(ok_reply, "x-tf-prompt-tokens").?);
    try t.expectEqualStrings("2", replyHeader(ok_reply, "x-tf-completion-tokens").?);
    try t.expect(replyHeader(ok_reply, "x-tf-emitted-tokens") != null);
    try t.expect(replyHeader(ok_reply, "x-tf-emitted-token-ids") != null);
    try t.expect(replyHeader(ok_reply, "x-tf-topk-logits") != null);
    try t.expect(replyHeader(ok_reply, "x-tf-witness-receipt") != null);
    const out_frame = try tf_act.decodeActivationFrame(replyBody(ok_reply));
    try t.expectEqual(@as(u16, 1), out_frame.stage_from);
    try t.expectEqual(@as(u16, 2), out_frame.stage_to);

    // Continuation pos_offset=2 succeeds, even when draining; new pos_offset=0 fails with 503 draining.
    const cont_frame = try tf_act.encodeActivationFrame(a, .{
        .circuit_id = circuit_id,
        .stage_from = 0,
        .stage_to = 1,
        .pos_offset = 2,
        .seq_len = 2,
        .d_model = 4,
        .dtype = .int8_blk64,
        .payload = q_payload,
    });
    srv.swarm_state.setStageState(.draining);
    const drain_cont = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, cont_frame);
    try fixture.expectStatus(drain_cont, 200);
    try t.expectEqualStrings("draining", replyHeader(drain_cont, "x-tf-stage-state").?);
    const drain_new = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame);
    try fixture.expectStatus(drain_new, 503);
    try t.expectEqualStrings("draining", replyHeader(drain_new, "x-tf-stage-state").?);

    // Evict circuit -> continuation returns 409 circuit_state_evicted.
    srv.swarm_state.setStageState(.active);
    srv.swarm_state.evictCircuit(t.io, circuit_id);
    const evicted = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, cont_frame);
    try fixture.expectStatus(evicted, 409);

    // Overflowing pos_offset + seq_len -> 400 (no u32 overflow crash).
    const overflow_frame = try tf_act.encodeActivationFrame(a, .{
        .circuit_id = circuit_id,
        .stage_from = 0,
        .stage_to = 1,
        .pos_offset = std.math.maxInt(u32),
        .seq_len = 2,
        .d_model = 4,
        .dtype = .int8_blk64,
        .payload = q_payload,
    });
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, overflow_frame), 400);

    // Final-stage seq_len exceeding max_emit_tokens -> 413 (prevents memory amplification / header overflow).
    const huge_vals = try a.alloc(f32, swarm_hop.max_emit_tokens + 1);
    @memset(huge_vals, 0.25);
    const huge_payload = try tf_act.quantizeInt8Blk64(a, huge_vals);
    const huge_frame = try tf_act.encodeActivationFrame(a, .{
        .circuit_id = circuit_id,
        .stage_from = 0,
        .stage_to = 1,
        .pos_offset = 0,
        .seq_len = swarm_hop.max_emit_tokens + 1,
        .d_model = 1,
        .dtype = .int8_blk64,
        .payload = huge_payload,
    });
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", "Authorization: Bearer key-infer-1\r\n", huge_frame), 413);

    // Hook returning invalid UTF-8 token -> 500 (never hashes invalid UTF-8 differently from TS, and never commits KV state).
    const BadUtf8Hook = struct {
        fn exec(_: *anyopaque, ha: Allocator, input: *const swarm_hop.HookInput) anyerror!swarm_hop.HookOutput {
            input.kv_summary[0] = 999.0;
            const acts = try ha.dupe(f32, input.activations);
            var toks = try ha.alloc([]u8, 1);
            toks[0] = try ha.dupe(u8, &[_]u8{ 0xff, 0xfe });
            return .{ .activations = acts, .emitted_tokens = toks };
        }
    };
    const ObserveKvHook = struct {
        observed_kv0: f32 = -1.0,
        fn exec(ctx: *anyopaque, ha: Allocator, input: *const swarm_hop.HookInput) anyerror!swarm_hop.HookOutput {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.observed_kv0 = input.kv_summary[0];
            const acts = try ha.dupe(f32, input.activations);
            var toks = try ha.alloc([]u8, 1);
            toks[0] = try ha.dupe(u8, "ok");
            return .{ .activations = acts, .emitted_tokens = toks };
        }
    };
    var dummy_ctx: u8 = 0;
    srv.swarm_hook = .{ .ctx = &dummy_ctx, .execute = BadUtf8Hook.exec };
    defer srv.swarm_hook = null;
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame), 500);
    var obs_kv: ObserveKvHook = .{};
    srv.swarm_hook = .{ .ctx = &obs_kv, .execute = ObserveKvHook.exec };
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, cont_frame), 200);
    try t.expectEqual(@as(f32, 0.0), obs_kv.observed_kv0);
    // Hook emitting headers exceeding 12 KiB budget -> 500 emitted_headers_too_large.
    const HugeHdrHook = struct {
        fn exec(_: *anyopaque, ha: Allocator, input: *const swarm_hop.HookInput) anyerror!swarm_hop.HookOutput {
            const acts = try ha.dupe(f32, input.activations);
            var toks = try ha.alloc([]u8, 1);
            toks[0] = try ha.alloc(u8, 10 * 1024);
            @memset(toks[0], 'x');
            return .{ .activations = acts, .emitted_tokens = toks };
        }
    };
    srv.swarm_hook = .{ .ctx = &dummy_ctx, .execute = HugeHdrHook.exec };
    try fixture.expectStatus(try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame), 500);

    // Concurrent hop on the same circuit -> second request rejected with 409 circuit_busy without blocking global mutex.
    const BarrierCtx = struct {
        io: std.Io,
        entered: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),
        fn exec(ctx: *anyopaque, ha: Allocator, input: *const swarm_hop.HookInput) anyerror!swarm_hop.HookOutput {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.entered.store(true, .release);
            while (!self.release.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(2), .awake) catch {};
            const acts = try ha.dupe(f32, input.activations);
            var toks = try ha.alloc([]u8, 1);
            toks[0] = try ha.dupe(u8, "ok");
            return .{ .activations = acts, .emitted_tokens = toks };
        }
    };
    var barrier: BarrierCtx = .{ .io = t.io };
    srv.swarm_hook = .{ .ctx = &barrier, .execute = BarrierCtx.exec };
    const WorkerCtx = struct {
        port: u16,
        frame: []const u8,
        hdr: []const u8,
        status: std.atomic.Value(u16) = .init(0),
        fn run(w: *@This()) void {
            var wa: std.heap.ArenaAllocator = .init(t.allocator);
            defer wa.deinit();
            const reply = httpPost(wa.allocator(), w.port, swarm_hop.path, "application/octet-stream", w.hdr, w.frame) catch return;
            if (std.mem.indexOf(u8, reply, "HTTP/1.1 200 ") != null) w.status.store(200, .release);
        }
    };
    var wctx: WorkerCtx = .{ .port = lis.port(), .frame = in_frame, .hdr = auth_hdr };
    const slow_thread = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    while (!barrier.entered.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(2), .awake) catch {};
    const busy_reply = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame);
    try fixture.expectStatus(busy_reply, 409);
    try t.expect(std.mem.indexOf(u8, replyBody(busy_reply), "circuit_busy") != null);
    barrier.release.store(true, .release);
    slow_thread.join();
    try t.expectEqual(@as(u16, 200), wctx.status.load(.acquire));
    srv.swarm_hook = null;

    // Paused -> 503 stage_paused.
    srv.swarm_state.setStageState(.paused);
    const paused = try httpPost(a, lis.port(), swarm_hop.path, "application/octet-stream", auth_hdr, in_frame);
    try fixture.expectStatus(paused, 503);
    try t.expectEqualStrings("paused", replyHeader(paused, "x-tf-stage-state").?);
}

test "antseed engine: forge & swarm CLI flags validate ranges and bind into witness preparation digest" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const parsed = try cli.parse(a, &.{ "m", "--forge-execute", "--forge-cpu-reference", "--swarm-stage", "1", "--swarm-final-stage", "--swarm-layer-start", "16", "--swarm-layer-end", "31", "--swarm-circuit-ttl-ms", "60000" }, &u);
    try t.expect(parsed.forge_execute);
    try t.expect(parsed.forge_cpu_reference);
    try t.expectEqual(@as(?u16, 1), parsed.swarm_stage);
    try t.expect(parsed.swarm_final_stage);
    try t.expectEqual(@as(u32, 16), parsed.swarm_layer_start);
    try t.expectEqual(@as(u32, 31), parsed.swarm_layer_end);
    try t.expectEqual(@as(u64, 60_000), parsed.swarm_circuit_ttl_ms);

    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--forge-cpu-reference" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--swarm-final-stage" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--swarm-layer-start", "0" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--swarm-circuit-ttl-ms", "5000" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--swarm-stage", "0", "--swarm-layer-start", "16", "--swarm-layer-end", "8" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--swarm-stage", "0", "--swarm-circuit-ttl-ms", "50" }, &u));

    const p0 = try witness_parts.preparation(a, .{ .served_name = "m", .model_ids = &.{"m"} }, ByteText.model());
    const pf_hook = try witness_parts.preparation(a, .{ .served_name = "m", .model_ids = &.{"m"}, .forge = .{ .enabled = true, .allow_cpu_reference = false } }, ByteText.model());
    const pf_cpu = try witness_parts.preparation(a, .{ .served_name = "m", .model_ids = &.{"m"}, .forge = .{ .enabled = true, .allow_cpu_reference = true } }, ByteText.model());
    const p1 = try witness_parts.preparation(a, .{ .served_name = "m", .model_ids = &.{"m"}, .swarm = .{ .enabled = true, .stage_index = 0, .layer_start = 0, .layer_end = 15 } }, ByteText.model());
    const p2 = try witness_parts.preparation(a, .{ .served_name = "m", .model_ids = &.{"m"}, .swarm = .{ .enabled = true, .stage_index = 1, .final_stage = true, .layer_start = 16, .layer_end = 31 } }, ByteText.model());
    try t.expect(!std.mem.eql(u8, &p0, &pf_hook));
    try t.expect(!std.mem.eql(u8, &pf_hook, &pf_cpu));
    try t.expect(!std.mem.eql(u8, &p0, &p1));
    try t.expect(!std.mem.eql(u8, &p1, &p2));
}
