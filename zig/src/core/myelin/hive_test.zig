//! Host unit tests for Myelin Hive settings, schema, JS<->Zig Ed25519 parity, and sync controller.
const std = @import("std");
const builtin = @import("builtin");
const settings = @import("hive_settings.zig");
const schema = @import("hive_schema.zig");
const verify = @import("hive_verify.zig");
const sync = @import("hive_sync.zig");
const t = std.testing;

const Ed25519 = std.crypto.sign.Ed25519;

// Real manifest emitted by Website/myelin-worker/src/store.js + protocol.js (Node Web Crypto Ed25519).
const js_worker_seed_hex = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";
const js_worker_pub_hex = "23ac0770a1060241604a8e60a47166e3e5b4034d4ee321dbe19b342e85b21544";
const js_worker_expected_id = "a2adfa3ac058ddd72cb05c42f532d8ab2e6d4558c18af6288d8dad07ec066ff3";
const js_worker_manifest_json =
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

fn testPubKey() [32]u8 {
    var pub_bytes: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&pub_bytes, js_worker_pub_hex) catch unreachable;
    return pub_bytes;
}

fn testKeyPair() Ed25519.KeyPair {
    var seed: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&seed, js_worker_seed_hex) catch unreachable;
    return Ed25519.KeyPair.generateDeterministic(seed) catch unreachable;
}

const MockTransport = struct {
    calls: u32 = 0,
    get_calls: u32 = 0,
    post_calls: u32 = 0,
    last_post_body: ?[]u8 = null,
    get_status: u16 = 200,
    get_body: []const u8 = js_worker_manifest_json,
    post_status: u16 = 202,
    post_body: []const u8 = "{\"status\":\"candidate\",\"confirmations\":1}",

    fn transport(self: *MockTransport) sync.Transport {
        return .{ .ctx = self, .send_fn = sendFn };
    }

    fn deinit(self: *MockTransport, a: std.mem.Allocator) void {
        if (self.last_post_body) |b| a.free(b);
        self.last_post_body = null;
    }

    fn sendFn(ctx: *anyopaque, a: std.mem.Allocator, req: sync.TransportRequest) anyerror!sync.TransportResponse {
        const self: *MockTransport = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        switch (req.method) {
            .GET => {
                self.get_calls += 1;
                return .{ .status = self.get_status, .body = try a.dupe(u8, self.get_body) };
            },
            .POST => {
                self.post_calls += 1;
                if (self.last_post_body) |old| a.free(old);
                self.last_post_body = if (req.body) |b| try a.dupe(u8, b) else null;
                return .{ .status = self.post_status, .body = try a.dupe(u8, self.post_body) };
            },
            else => return error.UnsupportedMethod,
        }
    }
};

const MockGate = struct {
    decision: sync.VerifyDecision = .{ .verified_faster = .{ .local_baseline_us = 100.0, .local_candidate_us = 75.0 } },
    verify_calls: u32 = 0,
    promote_calls: u32 = 0,

    fn gate(self: *MockGate) sync.LocalGate {
        return .{ .ctx = self, .verify_0ulp_and_abba = verifyFn, .promote = promoteFn };
    }

    fn verifyFn(ctx: *anyopaque, _: []const u8, _: *const schema.ManifestEntry) sync.VerifyDecision {
        const self: *MockGate = @ptrCast(@alignCast(ctx));
        self.verify_calls += 1;
        return self.decision;
    }

    fn promoteFn(ctx: *anyopaque, _: []const u8, _: *const schema.ManifestEntry, _: f64, _: f64) anyerror!void {
        const self: *MockGate = @ptrCast(@alignCast(ctx));
        self.promote_calls += 1;
    }
};

test "myelin hive settings: default off, effectiveMode overrides, atomic save, fail-closed load" {
    const a = t.allocator;
    const io = t.io;

    const def: settings.Settings = .{};
    try t.expectEqual(settings.Mode.off, def.mode);
    try t.expectEqual(@as(u32, 30), def.interval_minutes);
    try t.expectEqualStrings(settings.default_endpoint, def.endpoint);

    // Effective mode ALWAYS forced off under --confidential or HF_HUB_OFFLINE.
    try t.expectEqual(settings.Mode.off, settings.effectiveMode(.contribute, true, false));
    try t.expectEqual(settings.Mode.off, settings.effectiveMode(.fetch, true, false));
    try t.expectEqual(settings.Mode.off, settings.effectiveMode(.contribute, false, true));
    try t.expectEqual(settings.Mode.off, settings.effectiveMode(.fetch, false, true));
    try t.expectEqual(settings.Mode.fetch, settings.effectiveMode(.fetch, false, false));
    try t.expectEqual(settings.Mode.contribute, settings.effectiveMode(.contribute, false, false));

    try t.expect(!settings.parseHubOfflineValue(null));
    try t.expect(!settings.parseHubOfflineValue(""));
    try t.expect(!settings.parseHubOfflineValue("0"));
    try t.expect(!settings.parseHubOfflineValue("false"));
    try t.expect(settings.parseHubOfflineValue("1"));
    try t.expect(settings.parseHubOfflineValue("true"));

    // Interval clamping [5..1440].
    try t.expectEqual(@as(u32, 5), settings.clampInterval(0));
    try t.expectEqual(@as(u32, 5), settings.clampInterval(1));
    try t.expectEqual(@as(u32, 30), settings.clampInterval(30));
    try t.expectEqual(@as(u32, 1440), settings.clampInterval(9999));

    // Endpoint validation enforces HTTPS unless loopback explicitly allowed.
    _ = try settings.validateEndpointUrl("https://tensorfold.dev/api/myelin/v1", false);
    try t.expectError(error.InsecureScheme, settings.validateEndpointUrl("http://tensorfold.dev/api/myelin/v1", false));
    try t.expectError(error.InsecureScheme, settings.validateEndpointUrl("http://127.0.0.1:8080/api/myelin/v1", false));
    _ = try settings.validateEndpointUrl("http://127.0.0.1:8080/api/myelin/v1", true);
    try t.expectError(error.EmbeddedCredentials, settings.validateEndpointUrl("https://u\x40example.invalid/api", false));
    try t.expectError(error.QueryOrFragmentNotAllowed, settings.validateEndpointUrl("https://tensorfold.dev/api?x=1", false));

    // Atomic save + reload + permissions + fail-closed malformed/oversized/symlink.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const cfg_dir = try std.fs.path.join(a, &.{ root, "tensorfold" });
    defer a.free(cfg_dir);
    const cfg_path = try std.fs.path.join(a, &.{ cfg_dir, "settings.json" });
    defer a.free(cfg_path);

    // Missing file returns default .off.
    var missing = settings.load(a, io, cfg_path);
    defer missing.deinit(a);
    try t.expectEqual(settings.LoadStatus.not_found, missing.status);
    try t.expectEqual(settings.Mode.off, missing.settings.mode);

    // Save + reload round-trip.
    try settings.save(a, io, cfg_path, .{ .mode = .fetch, .interval_minutes = 45 });
    var reloaded = settings.load(a, io, cfg_path);
    defer reloaded.deinit(a);
    try t.expectEqual(settings.LoadStatus.ok, reloaded.status);
    try t.expectEqual(settings.Mode.fetch, reloaded.settings.mode);
    try t.expectEqual(@as(u32, 45), reloaded.settings.interval_minutes);

    if (comptime builtin.os.tag != .windows) {
        const dir_st = try std.Io.Dir.cwd().statFile(io, cfg_dir, .{ .follow_symlinks = false });
        try t.expectEqual(@as(u32, 0o700), dir_st.permissions.toMode() & 0o777);
        const file_st = try std.Io.Dir.cwd().statFile(io, cfg_path, .{ .follow_symlinks = false });
        try t.expectEqual(@as(u32, 0o600), file_st.permissions.toMode() & 0o777);

        // Symlink refusal on BOTH load and save.
        const target_path = try std.fs.path.join(a, &.{ root, "victim.json" });
        defer a.free(target_path);
        try tmp.dir.writeFile(io, .{ .sub_path = "victim.json", .data = "{\"version\":1,\"hive\":{\"mode\":\"contribute\"}}" });
        const link_path = try std.fs.path.join(a, &.{ root, "link-settings.json" });
        defer a.free(link_path);
        try std.Io.Dir.cwd().symLink(io, target_path, link_path, .{});
        var sym_res = settings.load(a, io, link_path);
        defer sym_res.deinit(a);
        try t.expectEqual(settings.LoadStatus.failed_closed_symlink, sym_res.status);
        try t.expectEqual(settings.Mode.off, sym_res.settings.mode);
        try t.expectError(error.UnsafeSettingsPath, settings.save(a, io, link_path, .{ .mode = .fetch }));
    }

    // Malformed & oversized files fail closed to .off.
    const bad_path = try std.fs.path.join(a, &.{ root, "bad.json" });
    defer a.free(bad_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.json", .data = "{\"version\":1,\"hive\":{\"mode\":\"contribute\",\"extra\":1}}" });
    var bad_res = settings.load(a, io, bad_path);
    defer bad_res.deinit(a);
    try t.expectEqual(settings.LoadStatus.failed_closed_invalid, bad_res.status);
    try t.expectEqual(settings.Mode.off, bad_res.settings.mode);

    const big_buf = try a.alloc(u8, settings.max_settings_bytes + 64);
    defer a.free(big_buf);
    @memset(big_buf, ' ');
    try tmp.dir.writeFile(io, .{ .sub_path = "big.json", .data = big_buf });
    const big_path = try std.fs.path.join(a, &.{ root, "big.json" });
    defer a.free(big_path);
    var big_res = settings.load(a, io, big_path);
    defer big_res.deinit(a);
    try t.expectEqual(settings.LoadStatus.failed_closed_oversize, big_res.status);
    try t.expectEqual(settings.Mode.off, big_res.settings.mode);
}

test "myelin hive schema: JS<->Zig Ed25519 cross-verification, anti-rollback, anti-downgrade, strict allowlist" {
    const a = t.allocator;

    // 1. Key derivation matches Node Web Crypto byte-for-byte; pinned production key is valid Ed25519.
    const kp = testKeyPair();
    try t.expectEqualSlices(u8, &testPubKey(), &kp.public_key.bytes);
    try t.expectEqualStrings(schema.default_pinned_pub_key_hex, &std.fmt.bytesToHex(schema.default_pinned_pub_key, .lower));
    _ = try Ed25519.PublicKey.fromBytes(schema.default_pinned_pub_key);

    // 2. Deterministic schedule ID matches Website/myelin-worker/src/protocol.js byte-for-byte.
    const dna: schema.ScheduleDna = .{
        .template_id = 7,
        .tile_m = 16,
        .tile_n = 64,
        .tile_k = 64,
        .simdgroups = 4,
        .unroll = 2,
        .use_nax = true,
        .epilogue = .none,
    };
    const id = try schema.computeScheduleId(a, "apple-m5-ultra-g17", "myelin-v1", "day0_qmm", "mlx_q4_g64", dna, "m=1,n=4096,k=14336,g=64");
    try t.expectEqualStrings(js_worker_expected_id, &id);

    // 3. Real JS Worker-signed manifest verifies cleanly in Zig via native Ed25519!
    var verified = try verify.verifyEnvelope(a, js_worker_manifest_json, "apple-m5-ultra-g17", testPubKey(), 0);
    defer verified.deinit(a);
    try t.expectEqual(@as(u64, 1), verified.revision);
    try t.expectEqual(@as(usize, 1), verified.winners.len);
    try t.expectEqualStrings("day0_qmm", verified.winners[0].op_kind);
    try t.expectEqual(@as(u16, 7), verified.winners[0].schedule_dna.template_id);

    // 4. Unconfigured zero pinned key ALWAYS refuses.
    try t.expectError(error.UnconfiguredPinnedKey, verify.verifyEnvelope(a, js_worker_manifest_json, "apple-m5-ultra-g17", sync.unconfigured_pinned_pub_key, 0));

    // 5. Anti-rollback refusal (last_seen_revision = 2 > manifest revision = 1).
    try t.expectError(error.ManifestRollback, verify.verifyEnvelope(a, js_worker_manifest_json, "apple-m5-ultra-g17", testPubKey(), 2));

    // 6. Cross-chip replay refusal.
    try t.expectError(error.ChipSkuMismatch, verify.verifyEnvelope(a, js_worker_manifest_json, "nvidia-rtx-5090", testPubKey(), 0));

    // 7. Wrong pinned key refusal.
    var wrong_pk = testPubKey();
    wrong_pk[0] ^= 0xff;
    try t.expectError(error.PublicKeyMismatch, verify.verifyEnvelope(a, js_worker_manifest_json, "apple-m5-ultra-g17", wrong_pk, 0));

    // 8. Anti-downgrade refusal (`signed: false`).
    const unsigned_json = try std.mem.replaceOwned(u8, a, js_worker_manifest_json, "\"signed\":true", "\"signed\":false");
    defer a.free(unsigned_json);
    try t.expectError(error.UnsignedManifest, verify.verifyEnvelope(a, unsigned_json, "apple-m5-ultra-g17", testPubKey(), 0));

    // 9. Single-byte tamper breaks Ed25519 verification.
    const tampered_json = try std.mem.replaceOwned(u8, a, js_worker_manifest_json, "\"gain_pct\":25.5", "\"gain_pct\":99.9");
    defer a.free(tampered_json);
    try t.expectError(error.SignatureVerificationFailed, verify.verifyEnvelope(a, tampered_json, "apple-m5-ultra-g17", testPubKey(), 0));

    // 10. Raw GPU code & extra fields in ScheduleDna rejected.
    var bad_dna_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"template_id\":1,\"metal_source\":\"kernel void evil(){}\"}", .{});
    defer bad_dna_parsed.deinit();
    try t.expectError(error.UnexpectedField, schema.parseScheduleDnaValue(bad_dna_parsed.value));

    var missing_tid = try std.json.parseFromSlice(std.json.Value, a, "{\"tile_m\":16}", .{});
    defer missing_tid.deinit();
    try t.expectError(error.InvalidScheduleDna, schema.parseScheduleDnaValue(missing_tid.value));

    var bad_ep = try std.json.parseFromSlice(std.json.Value, a, "{\"template_id\":1,\"epilogue\":\"custom_shader\"}", .{});
    defer bad_ep.deinit();
    try t.expectError(error.InvalidScheduleDna, schema.parseScheduleDnaValue(bad_ep.value));

    // 11. Strict quantization / chip / submission validators.
    try t.expect(schema.isValidQuantization("mlx_q4_g64"));
    try t.expect(schema.isValidQuantization("exl3_4_25bpw"));
    try t.expect(schema.isValidQuantization("tfq3"));
    try t.expect(!schema.isValidQuantization("my-secret-model-quant"));
    try t.expect(!schema.isValidChipSku("../etc/passwd"));
}

test "myelin hive sync: zero-network when off, confidential/offline override, local 0-ULP gate, fetch vs contribute push" {
    const a = t.allocator;
    const witness = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const base_dna: schema.ScheduleDna = .{ .template_id = 11, .tile_m = 16, .tile_n = 64, .simdgroups = 4 };
    const local_win_new_slot: schema.Submission = .{
        .chip_sku = "apple-m5-ultra-g17",
        .quantization = "mxfp4",
        .codegen_rev = "myelin-v1",
        .op_kind = "day0_moe_decode",
        .shape_key = "e=128,k=8,h=4096,ff=2048",
        .schedule_dna = base_dna,
        .baseline_us = 200.0,
        .candidate_us = 180.0, // +10% >= 2%
        .exact_0ulp = true,
        .witness_digest = witness,
    };
    const local_win_too_small: schema.Submission = .{
        .chip_sku = "apple-m5-ultra-g17",
        .quantization = "mlx_q4_g64",
        .codegen_rev = "myelin-v1",
        .op_kind = "day0_qmm",
        .shape_key = "m=1,n=4096,k=14336,g=64",
        .schedule_dna = .{ .template_id = 8, .tile_m = 16, .tile_n = 64 },
        .baseline_us = 100.0,
        .candidate_us = 73.5, // +26.5% is only +1.0% over current Hive best 25.5% (< 2.0% delta!)
        .exact_0ulp = true,
        .witness_digest = witness,
    };
    const local_win_not_exact: schema.Submission = .{
        .chip_sku = "apple-m5-ultra-g17",
        .quantization = "mxfp4",
        .codegen_rev = "myelin-v1",
        .op_kind = "day0_gemm",
        .shape_key = "m=64,n=4096,k=4096",
        .schedule_dna = base_dna,
        .baseline_us = 100.0,
        .candidate_us = 50.0,
        .exact_0ulp = false,
        .witness_digest = witness,
    };

    // 1. Default .off makes ZERO transport calls on tick and refuses forceSyncNow.
    {
        var mock: MockTransport = .{};
        defer mock.deinit(a);
        var ctrl = try sync.Controller.init("apple-m5-ultra-g17", .{}, false, false, testPubKey());
        defer ctrl.deinit(a);
        const tick_res = try ctrl.tick(a, 10_000, mock.transport(), null, &.{local_win_new_slot});
        try t.expect(tick_res.skipped);
        try t.expectEqual(@as(u32, 0), mock.calls);
        try t.expectError(error.HiveDisabled, ctrl.forceSyncNow(a, 10_000, mock.transport(), null, &.{}));
        try t.expectEqual(@as(u32, 0), mock.calls);
    }

    // 2. --confidential and HF_HUB_OFFLINE block even saved .contribute with ZERO transport calls.
    {
        var mock: MockTransport = .{};
        defer mock.deinit(a);
        var ctrl_conf = try sync.Controller.init("apple-m5-ultra-g17", .{ .mode = .contribute }, true, false, testPubKey());
        defer ctrl_conf.deinit(a);
        try t.expectError(error.ConfidentialBlocked, ctrl_conf.forceSyncNow(a, 10_000, mock.transport(), null, &.{local_win_new_slot}));
        try t.expectEqual(@as(u32, 0), mock.calls);

        var ctrl_off = try sync.Controller.init("apple-m5-ultra-g17", .{ .mode = .contribute }, false, true, testPubKey());
        defer ctrl_off.deinit(a);
        try t.expectError(error.OfflineBlocked, ctrl_off.forceSyncNow(a, 10_000, mock.transport(), null, &.{local_win_new_slot}));
        try t.expectEqual(@as(u32, 0), mock.calls);
    }

    // 3. Local 0-ULP gate refusal: bad remote winner is NEVER promoted!
    {
        var mock: MockTransport = .{};
        defer mock.deinit(a);
        var gate: MockGate = .{ .decision = .rejected_not_exact };
        var ctrl = try sync.Controller.init("apple-m5-ultra-g17", .{ .mode = .fetch }, false, false, testPubKey());
        defer ctrl.deinit(a);

        const res = try ctrl.forceSyncNow(a, 10_000, mock.transport(), gate.gate(), &.{local_win_new_slot});
        try t.expectEqual(@as(u32, 1), mock.get_calls);
        try t.expectEqual(@as(u32, 0), mock.post_calls); // .fetch NEVER pushes!
        try t.expectEqual(@as(u32, 1), gate.verify_calls);
        try t.expectEqual(@as(u32, 0), gate.promote_calls);
        try t.expectEqual(@as(u32, 1), res.winners_rejected);
        try t.expectEqual(@as(u32, 0), res.winners_promoted);

        // Periodic interval respected: immediate next tick is skipped (0 extra transport calls).
        const soon = try ctrl.tick(a, 10_000 + 60_000, mock.transport(), gate.gate(), &.{});
        try t.expect(soon.skipped);
        try t.expectEqual(@as(u32, 1), mock.calls);
    }

    // 4. .contribute mode promotes verified 0-ULP remote winners and pushes ONLY >=2% 0-ULP winners!
    {
        var mock: MockTransport = .{};
        defer mock.deinit(a);
        var gate: MockGate = .{};
        var ctrl = try sync.Controller.init("apple-m5-ultra-g17", .{ .mode = .contribute }, false, false, testPubKey());
        defer ctrl.deinit(a);

        const res = try ctrl.forceSyncNow(a, 100_000, mock.transport(), gate.gate(), &.{
            local_win_new_slot,
            local_win_too_small,
            local_win_not_exact,
        });
        try t.expectEqual(@as(u32, 1), gate.promote_calls);
        try t.expectEqual(@as(u32, 1), res.winners_promoted);
        try t.expectEqual(@as(u32, 1), res.pushed);
        try t.expectEqual(@as(u32, 2), res.push_skipped);
        try t.expectEqual(@as(u32, 1), mock.post_calls);

        // Verify pushed JSON contains ONLY strict allowlisted fields (no model_name/path/source).
        const body = mock.last_post_body orelse return error.MissingPostBody;
        try t.expect(std.mem.indexOf(u8, body, "\"exact_0ulp\":true") != null);
        try t.expect(std.mem.indexOf(u8, body, "\"op_kind\":\"day0_moe_decode\"") != null);
        try t.expect(std.mem.indexOf(u8, body, "model_name") == null);
    }

    // 5. HTTP redirect (302) is strictly refused (anti-SSRF).
    {
        var mock: MockTransport = .{ .get_status = 302, .get_body = "" };
        defer mock.deinit(a);
        var ctrl = try sync.Controller.init("apple-m5-ultra-g17", .{ .mode = .fetch }, false, false, testPubKey());
        defer ctrl.deinit(a);
        try t.expectError(error.RedirectRefused, ctrl.forceSyncNow(a, 10_000, mock.transport(), null, &.{}));
    }
}

test "hive adversarial hardening: no leak on malformed endpoint-first JSON, rejects empty DNS labels and sub-0.01us" {
    const a = t.allocator;
    // Malformed settings where endpoint allocates before invalid mode must fail closed with zero leak.
    var bad = settings.parseSettingsJson(a, "{\"version\":1,\"hive\":{\"endpoint\":\"https://tensorfold.dev/api/myelin/v1\",\"mode\":123}}", false);
    defer bad.deinit(a);
    try t.expectEqual(settings.LoadStatus.failed_closed_invalid, bad.status);
    try t.expectEqual(settings.Mode.off, bad.settings.mode);

    // Reject empty DNS labels in endpoint URL.
    try t.expectError(error.EmptyHost, settings.validateEndpointUrl("https://a..b/api", false));

    // Reject sub-0.01us timings that round to zero.
    const sub_zero: schema.Submission = .{
        .chip_sku = "apple-m5-ultra-g17",
        .quantization = "mlx_q4_g64",
        .codegen_rev = "myelin-v1",
        .op_kind = "day0_qmm",
        .shape_key = "m=1,n=4096,k=14336,g=64",
        .schedule_dna = .{ .template_id = 7 },
        .baseline_us = 0.004,
        .candidate_us = 0.001,
        .exact_0ulp = true,
        .witness_digest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    };
    try t.expectError(error.InvalidTimings, schema.validateSubmission(sub_zero, 2.0));
}
