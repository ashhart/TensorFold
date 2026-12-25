//! Host unit tests for `tensorfold verify` CLI, diff localization, seal tamper checks, and loopback HTTP.

const std = @import("std");
const verify = @import("verify.zig");
const seal = verify.seal;
const client = verify.client;
const Allocator = std.mem.Allocator;

const FaultMode = enum {
    none,
    repeat_drift_idx5,
    drafted_mismatch_idx3,
    resumed_mismatch_idx2,
    concurrent_lane2_idx4,
    logit_drift_repeat,
};

const MockEngine = struct {
    fault: FaultMode = .none,
    concurrent_calls: std.atomic.Value(u32) = .init(0),
    saw_draft_true: std.atomic.Value(bool) = .init(false),
    saw_draft_false: std.atomic.Value(bool) = .init(false),
    saw_cache_salt: std.atomic.Value(bool) = .init(false),

    fn responder(self: *MockEngine) client.Responder {
        return .{ .ctx = self, .call_fn = callImpl };
    }

    fn callImpl(ctx: *anyopaque, a: Allocator, req: client.Request) client.CallError!seal.Reply {
        const self: *MockEngine = @ptrCast(@alignCast(ctx));
        if (req.draft) |d| {
            if (d) self.saw_draft_true.store(true, .release) else self.saw_draft_false.store(true, .release);
        }
        if (req.cache_salt != null) self.saw_cache_salt.store(true, .release);
        if (std.mem.eql(u8, req.check_tag, "concurrent_batch")) {
            _ = self.concurrent_calls.fetchAdd(1, .acq_rel);
        }

        // Derive deterministic base tokens from the last message content so each prompt has its own sequence.
        const last_msg = req.messages[req.messages.len - 1].content;
        var seed: u32 = 100;
        for (last_msg) |ch| seed = (seed *% 31 +% ch) % 500 + 100;

        const count: usize = @min(req.max_tokens, 8);
        const ids = try a.alloc(u32, count);
        for (ids, 0..) |*slot, i| slot.* = seed + @as(u32, @intCast(i));

        var content_str: []const u8 = "deterministic exact output";
        var logit_byte: u8 = 0x11;

        switch (self.fault) {
            .none => {},
            .repeat_drift_idx5 => if (std.mem.eql(u8, req.check_tag, "repeat_2") and count > 5) {
                ids[5] = 9999;
                content_str = "deterministic drifted output";
            },
            .drafted_mismatch_idx3 => if (std.mem.eql(u8, req.check_tag, "drafted_on") and count > 3) {
                ids[3] = 8888;
                content_str = "drafted drifted output";
            },
            .resumed_mismatch_idx2 => if (std.mem.eql(u8, req.check_tag, "resumed_warm") and count > 2) {
                ids[2] = 7777;
                content_str = "resumed drifted output";
            },
            .concurrent_lane2_idx4 => if (std.mem.eql(u8, req.check_tag, "concurrent_batch") and
                req.lane_index == 2 and count > 4)
            {
                ids[4] = 6666;
                content_str = "concurrent lane 2 drifted";
            },
            .logit_drift_repeat => if (std.mem.eql(u8, req.check_tag, "repeat_2")) {
                logit_byte = 0x22;
            },
        }

        const content = try a.dupe(u8, content_str);
        const cached: u64 = if (std.mem.eql(u8, req.check_tag, "resumed_warm")) 128 else 0;
        var logit_sha: ?[64]u8 = null;
        if (req.logprobs) {
            const tag = [_]u8{ logit_byte, @intCast(seed & 0xff) };
            logit_sha = seal.sha256Hex(&tag);
        }

        return .{
            .token_evidence = .token_ids,
            .token_ids = ids,
            .token_sha256 = seal.tokenIdsSha256Hex(ids),
            .content = content,
            .content_sha256 = seal.sha256Hex(content),
            .logit_sha256 = logit_sha,
            .prompt_tokens = 160,
            .completion_tokens = count,
            .cached_tokens = cached,
            .drafts_enabled = req.draft orelse false,
            .drafted_tokens = if (req.draft == true) count else 0,
        };
    }
};

test "verify parseArgs accepts valid flags and rejects malformed combinations" {
    try std.testing.expect(verify.parseArgs(&.{}) == null);
    try std.testing.expectEqual(verify.Action.help, verify.parseArgs(&.{"--help"}).?.action);
    try std.testing.expectEqual(verify.Action.help, verify.parseArgs(&.{"-h"}).?.action);
    try std.testing.expect(verify.parseArgs(&.{ "--help", "--json" }) == null);

    const basic = verify.parseArgs(&.{ "--model", "qwen-27b" }).?;
    try std.testing.expectEqual(verify.Action.run, basic.action);
    try std.testing.expectEqualStrings(verify.default_url, basic.url);
    try std.testing.expectEqualStrings("qwen-27b", basic.model);
    try std.testing.expectEqual(verify.default_max_tokens, basic.max_tokens);
    try std.testing.expectEqual(verify.default_concurrency, basic.concurrency);
    try std.testing.expect(basic.checks.repeat_deterministic and basic.checks.drafted_equals_plain);
    try std.testing.expect(basic.checks.resumed_equals_fresh and basic.checks.concurrent_equals_solo);

    const subset = verify.parseArgs(&.{
        "--url",
        "http://127.0.0.1:9000/",
        "--model",
        "flash-next",
        "--max-tokens",
        "32",
        "--concurrency",
        "4",
        "--checks",
        "repeat,drafted",
        "--logprobs",
        "--out",
        "seal.json",
        "--json",
    }).?;
    try std.testing.expectEqualStrings("http://127.0.0.1:9000", subset.url);
    try std.testing.expectEqual(@as(u32, 32), subset.max_tokens);
    try std.testing.expect(subset.logprobs and subset.json);
    try std.testing.expect(subset.checks.repeat_deterministic and subset.checks.drafted_equals_plain);
    try std.testing.expect(!subset.checks.resumed_equals_fresh and !subset.checks.concurrent_equals_solo);
    try std.testing.expectEqualStrings("seal.json", subset.out_path.?);

    const check_seal = verify.parseArgs(&.{ "--check-seal", "receipt.json", "--json" }).?;
    try std.testing.expectEqual(verify.Action.check_seal, check_seal.action);
    try std.testing.expectEqualStrings("receipt.json", check_seal.check_seal_path.?);
    try std.testing.expect(check_seal.json);

    // Invalid inputs refused
    try std.testing.expect(verify.parseArgs(&.{ "--url", "http://127.0.0.1:8080" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--url", "ftp://bad", "--model", "m" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--url", "http://user:pass@127.0.0.1:8080", "--model", "m" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--model", "m", "--concurrency", "1" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--model", "m", "--max-tokens", "0" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--model", "m", "--checks", "bogus" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--check-seal", "a.json", "--model", "m" }) == null);
    try std.testing.expect(verify.parseArgs(&.{ "--model", "bad\nmodel" }) == null);
}

test "verify all-pass exactness suite produces verifiable PASS seal and exit code 0" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var mock: MockEngine = .{ .fault = .none };
    const opts: verify.Options = .{ .model = "demo-exact", .max_tokens = 8, .concurrency = 4, .logprobs = true };
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const io = std.testing.io;
    const rc = try verify.runWithResponders(a, io, &out.writer, &err_w.writer, opts, mock.responder(), null);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expectEqual(@as(usize, 0), err_w.written().len);
    const pass_line = "Verdict: PASS (4/4 checks passed, 0 token diffs)";
    try std.testing.expect(std.mem.indexOf(u8, out.written(), pass_line) != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "(cached: 128 tok)") != null);
    try std.testing.expectEqual(@as(u32, 4), mock.concurrent_calls.load(.acquire));
    try std.testing.expect(mock.saw_draft_true.load(.acquire) and mock.saw_draft_false.load(.acquire));
    try std.testing.expect(mock.saw_cache_salt.load(.acquire));

    const receipt = try verify.runSuite(a, opts, mock.responder(), null);
    try std.testing.expectEqualStrings("PASS", receipt.verdict);
    try std.testing.expectEqual(@as(u32, 4), receipt.checks_enabled);
    try std.testing.expectEqual(@as(u32, 4), receipt.checks_passed);
    try std.testing.expectEqual(@as(u32, 0), receipt.checks_failed);
    try std.testing.expectEqual(@as(usize, 0), receipt.total_token_diffs);
    for (receipt.checks) |c| {
        try std.testing.expect(c.passed);
        try std.testing.expect(c.baseline_logit_sha256 != null);
        try std.testing.expectEqualStrings(c.baseline_logit_sha256.?, c.candidate_logit_sha256.?);
    }

    const encoded = try seal.encodeJsonAlloc(a, receipt);
    const verified = try seal.verifySealJson(a, encoded);
    try std.testing.expectEqual(seal.VerifySealStatus.valid, verified.status);
    try std.testing.expectEqualStrings("PASS", verified.verdict);
}

test "verify catches planted 1-token drift in repeat_deterministic with exact diff position" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var mock: MockEngine = .{ .fault = .repeat_drift_idx5 };
    const opts: verify.Options = .{ .model = "demo-exact", .max_tokens = 8, .concurrency = 4 };
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const io = std.testing.io;
    const rc = try verify.runWithResponders(a, io, &out.writer, &err_w.writer, opts, mock.responder(), null);
    try std.testing.expectEqual(@as(u8, 1), rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "[FAIL] repeat_deterministic") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "at index 5") != null);

    const receipt = try verify.runSuite(a, opts, mock.responder(), null);
    try std.testing.expectEqualStrings("FAIL", receipt.verdict);
    try std.testing.expectEqual(@as(u32, 1), receipt.checks_failed);
    try std.testing.expectEqual(@as(usize, 1), receipt.total_token_diffs);
    const rep = receipt.checks[0];
    try std.testing.expect(!rep.passed);
    try std.testing.expectEqual(seal.DiffKind.token_mismatch, rep.diff.?.kind);
    try std.testing.expectEqual(@as(?usize, 5), rep.diff.?.first_diff_index);
    try std.testing.expectEqual(@as(?u32, 9999), rep.diff.?.actual_token);
    try std.testing.expect(rep.diff.?.expected_token.? != 9999);
}

test "verify catches drafted_equals_plain, resumed_equals_fresh, concurrent_equals_solo, and logit drift" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Drafted vs plain mismatch
    {
        var mock: MockEngine = .{ .fault = .drafted_mismatch_idx3 };
        const receipt = try verify.runSuite(a, .{ .model = "m", .max_tokens = 8 }, mock.responder(), null);
        try std.testing.expectEqualStrings("FAIL", receipt.verdict);
        const chk = receipt.checks[1];
        try std.testing.expectEqual(seal.CheckName.drafted_equals_plain, chk.name);
        try std.testing.expect(!chk.passed);
        try std.testing.expectEqual(@as(?usize, 3), chk.diff.?.first_diff_index);
        try std.testing.expectEqual(@as(?u32, 8888), chk.diff.?.actual_token);
    }

    // 2. Resumed vs fresh mismatch
    {
        var mock: MockEngine = .{ .fault = .resumed_mismatch_idx2 };
        const receipt = try verify.runSuite(a, .{ .model = "m", .max_tokens = 8 }, mock.responder(), null);
        try std.testing.expectEqualStrings("FAIL", receipt.verdict);
        const chk = receipt.checks[2];
        try std.testing.expectEqual(seal.CheckName.resumed_equals_fresh, chk.name);
        try std.testing.expect(!chk.passed);
        try std.testing.expectEqual(@as(?usize, 2), chk.diff.?.first_diff_index);
        try std.testing.expectEqual(@as(?u32, 7777), chk.diff.?.actual_token);
        try std.testing.expectEqual(@as(?u64, 128), chk.cached_tokens);
    }

    // 3. Concurrent vs solo mismatch on lane 2
    {
        var mock: MockEngine = .{ .fault = .concurrent_lane2_idx4 };
        const opts: verify.Options = .{ .model = "m", .max_tokens = 8, .concurrency = 4 };
        const receipt = try verify.runSuite(a, opts, mock.responder(), null);
        try std.testing.expectEqualStrings("FAIL", receipt.verdict);
        const chk = receipt.checks[3];
        try std.testing.expectEqual(seal.CheckName.concurrent_equals_solo, chk.name);
        try std.testing.expect(!chk.passed);
        try std.testing.expectEqual(@as(?u32, 2), chk.diff.?.lane_index);
        try std.testing.expectEqual(@as(?usize, 4), chk.diff.?.first_diff_index);
        try std.testing.expectEqual(@as(?u32, 6666), chk.diff.?.actual_token);
    }

    // 4. Optional logit hash drift caught even when tokens match
    {
        var mock: MockEngine = .{ .fault = .logit_drift_repeat };
        const opts: verify.Options = .{ .model = "m", .max_tokens = 8, .logprobs = true };
        const receipt = try verify.runSuite(a, opts, mock.responder(), null);
        try std.testing.expectEqualStrings("FAIL", receipt.verdict);
        try std.testing.expectEqual(seal.DiffKind.logit_sha_mismatch, receipt.checks[0].diff.?.kind);
    }
}

test "verify JSON seal tamper detection catches altered verdict, counts, digests, and forged inconsistency" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var mock: MockEngine = .{ .fault = .repeat_drift_idx5 };
    const receipt = try verify.runSuite(a, .{ .model = "m", .max_tokens = 8 }, mock.responder(), null);
    const valid_json = try seal.encodeJsonAlloc(a, receipt);
    try std.testing.expectEqual(seal.VerifySealStatus.valid, (try seal.verifySealJson(a, valid_json)).status);

    // Tamper 1: flip FAIL -> PASS without updating seal_sha256
    const fail_text = "\"verdict\": \"FAIL\"";
    const tampered_verdict = try std.mem.replaceOwned(u8, a, valid_json, fail_text, "\"verdict\": \"PASS\"");
    const res1 = try seal.verifySealJson(a, tampered_verdict);
    try std.testing.expectEqual(seal.VerifySealStatus.seal_mismatch, res1.status);

    // Tamper 2: alter total_token_diffs
    const one_diff = "\"total_token_diffs\": 1";
    const tampered_diffs = try std.mem.replaceOwned(u8, a, valid_json, one_diff, "\"total_token_diffs\": 0");
    const res2 = try seal.verifySealJson(a, tampered_diffs);
    try std.testing.expectEqual(seal.VerifySealStatus.seal_mismatch, res2.status);

    // Tamper 3: forge a matching seal_sha256 over inconsistent verdict ("PASS" despite failed check)
    var forged = receipt;
    forged.verdict = "PASS";
    forged.seal_sha256 = seal.computeSealSha256(forged);
    const forged_json = try seal.encodeJsonAlloc(a, forged);
    const res3 = try seal.verifySealJson(a, forged_json);
    try std.testing.expectEqual(seal.VerifySealStatus.verdict_inconsistent, res3.status);

    // CLI --check-seal against valid vs tampered files on disk
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const ok_path = try std.fs.path.join(a, &.{ dir_path, "ok.json" });
    const bad_path = try std.fs.path.join(a, &.{ dir_path, "tampered.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ok_path, .data = valid_json });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bad_path, .data = tampered_verdict });

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const rc_ok = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{ "--check-seal", ok_path });
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Seal: VALID") != null);

    var out2: std.Io.Writer.Allocating = .init(a);
    var err2: std.Io.Writer.Allocating = .init(a);
    const rc_bad = try verify.run(a, io, &out2.writer, &err2.writer, &env, &.{ "--check-seal", bad_path });
    try std.testing.expectEqual(@as(u8, 1), rc_bad);
    try std.testing.expect(std.mem.indexOf(u8, err2.written(), "Seal: INVALID (seal_mismatch)") != null);
}

test "verify reads a crafted seal whose diff counts sum past 2^64 without overflowing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const most = std.math.maxInt(usize);
    const checks = [2]seal.CheckResult{
        .{ .name = .repeat_deterministic, .passed = false, .token_diffs = most },
        .{ .name = .drafted_equals_plain, .passed = false, .token_diffs = most },
    };
    var crafted = seal.buildReceipt("http://u", "m", seal.sha256Hex("p"), 8, 4, &checks);
    try std.testing.expectEqual(@as(usize, most), crafted.total_token_diffs);
    crafted.total_token_diffs = 0;
    crafted.seal_sha256 = seal.computeSealSha256(crafted);
    const res = try seal.verifySealJson(a, try seal.encodeJsonAlloc(a, crafted));
    try std.testing.expectEqual(seal.VerifySealStatus.verdict_inconsistent, res.status);
}

const fixture_pair = "\"token\":\"exact\",\"logprob\":-0.125";
const fixture_row = "{{" ++ fixture_pair ++ ",\"top_logprobs\":[{{" ++ fixture_pair ++ "}}]}}";

const LoopbackServer = struct {
    server: std.Io.net.Server,
    io: std.Io,
    threaded: *std.Io.Threaded,
    stop: std.atomic.Value(bool) = .init(false),
    reject_cache_salt: bool = false,
    drift_draft: bool = false,
    disable_drafts: bool = false,
    expected_auth: []const u8 = "Bearer test-secret-key",
    saw_auth: std.atomic.Value(bool) = .init(false),
    requests: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,

    fn start(reject_cache_salt: bool, drift_draft: bool) !*LoopbackServer {
        const a = std.heap.page_allocator;
        const threaded = try a.create(std.Io.Threaded);
        threaded.* = std.Io.Threaded.init(a, .{});
        const io = threaded.io();
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(LoopbackServer);
        self.* = .{
            .server = srv,
            .io = io,
            .threaded = threaded,
            .reject_cache_salt = reject_cache_salt,
            .drift_draft = drift_draft,
        };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const LoopbackServer) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *LoopbackServer) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |t| t.join();
        self.server.deinit(self.io);
        self.threaded.deinit();
        std.heap.page_allocator.destroy(self.threaded);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *LoopbackServer) void {
        var workers: [32]std.Thread = undefined;
        var count: usize = 0;
        defer for (workers[0..count]) |w| w.join();
        while (!self.stop.load(.acquire)) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire)) {
                stream.close(self.io);
                return;
            }
            if (count < workers.len) {
                workers[count] = std.Thread.spawn(.{}, handleConn, .{ self, stream }) catch {
                    stream.close(self.io);
                    continue;
                };
                count += 1;
            } else {
                handleConn(self, stream);
            }
        }
    }

    fn handleConn(self: *LoopbackServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var buf: [16 << 10]u8 = undefined;
        var r = stream.reader(self.io, &buf);
        const head = r.interface.takeDelimiterInclusive('\n') catch return;
        _ = head;
        var content_len: usize = 0;
        while (true) {
            const line = r.interface.takeDelimiterInclusive('\n') catch return;
            const trimmed = std.mem.trimEnd(u8, line, "\r\n");
            if (trimmed.len == 0) break;
            if (std.ascii.startsWithIgnoreCase(trimmed, "content-length:")) {
                const v = std.mem.trim(u8, trimmed["content-length:".len..], " \t");
                content_len = std.fmt.parseInt(usize, v, 10) catch 0;
            } else if (std.ascii.startsWithIgnoreCase(trimmed, "authorization:")) {
                const v = std.mem.trim(u8, trimmed["authorization:".len..], " \t");
                if (std.mem.eql(u8, v, self.expected_auth)) self.saw_auth.store(true, .release);
            }
        }
        var body_buf: [16 << 10]u8 = undefined;
        const body = if (content_len > 0 and content_len <= body_buf.len) blk: {
            r.interface.readSliceAll(body_buf[0..content_len]) catch return;
            break :blk body_buf[0..content_len];
        } else "";

        _ = self.requests.fetchAdd(1, .acq_rel);

        var out_buf: [4096]u8 = undefined;
        var w = stream.writer(self.io, &out_buf);
        if (self.reject_cache_salt and std.mem.indexOf(u8, body, "\"cache_salt\"") != null) {
            const err_body = "{\"error\":{\"message\":\"cache_salt is not supported by backend\"}}";
            w.interface.print(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n" ++
                    "Content-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ err_body.len, err_body },
            ) catch return;
            w.interface.flush() catch {};
            return;
        }

        const is_draft = std.mem.indexOf(u8, body, "\"draft\":true") != null;
        const active_draft = is_draft and !self.disable_drafts;
        const ids = if (self.drift_draft and active_draft) [_]u32{ 11, 22, 999, 44 } else [_]u32{ 11, 22, 33, 44 };
        const sha = seal.tokenIdsSha256Hex(&ids);
        var json_buf: [2048]u8 = undefined;
        const drafted_n: u64 = if (active_draft) 4 else 0;
        const rounds_n: u64 = if (active_draft) 2 else 0;
        const resp_body = std.fmt.bufPrint(
            &json_buf,
            "{{\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"exact reply\"}}," ++
                "\"logprobs\":{{\"content\":[" ++ fixture_row ++ "," ++ fixture_row ++ "," ++ fixture_row ++ "," ++
                fixture_row ++ "]}}}}]," ++
                "\"usage\":{{\"prompt_tokens\":32,\"completion_tokens\":4," ++
                "\"prompt_tokens_details\":{{\"cached_tokens\":16}}}},\"tensorfold\":{{\"token_ids\":[{d}," ++
                "{d},{d},{d}],\"token_sha256\":\"{s}\",\"token_sha\":\"{s}\",\"drafts\":{s}}}," ++
                "\"speculative\":{{\"rounds\":{d},\"drafted\":{d},\"accepted\":{d}}}}}",
            .{
                ids[0],
                ids[1],
                ids[2],
                ids[3],
                &sha,
                sha[0..12],
                if (active_draft) "true" else "false",
                rounds_n,
                drafted_n,
                drafted_n,
            },
        ) catch return;

        w.interface.print(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ resp_body.len, resp_body },
        ) catch return;
        w.interface.flush() catch {};
    }
};

test "verify runs end-to-end over loopback HTTP, writes seal file, and catches drafted HTTP drift" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const out_path = try std.fs.path.join(a, &.{ dir_path, "http-seal.json" });

    // Passing HTTP server with UnsupportedCacheSalt fallback exercised automatically.
    const srv_ok = try LoopbackServer.start(true, false);
    defer srv_ok.shutdown();
    const url_ok = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv_ok.port()});

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try env.put("TENSORFOLD_API_KEY", "test-secret-key");

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc_ok = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--url",
        url_ok,
        "--model",
        "http-demo",
        "--max-tokens",
        "4",
        "--concurrency",
        "4",
        "--logprobs",
        "--out",
        out_path,
        "--json",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expect(srv_ok.saw_auth.load(.acquire));
    try std.testing.expect(srv_ok.requests.load(.acquire) >= 14);

    // Offline --check-seal verifies the written JSON receipt file.
    var check_out: std.Io.Writer.Allocating = .init(a);
    var check_err: std.Io.Writer.Allocating = .init(a);
    const rc_seal = try verify.run(a, io, &check_out.writer, &check_err.writer, &env, &.{ "--check-seal", out_path });
    try std.testing.expectEqual(@as(u8, 0), rc_seal);
    try std.testing.expect(std.mem.indexOf(u8, check_out.written(), "Seal: VALID (verdict: PASS)") != null);

    // Drifting HTTP server catches drafted_equals_plain mismatch at token index 2 and returns exit code 1.
    const srv_bad = try LoopbackServer.start(false, true);
    defer srv_bad.shutdown();
    const url_bad = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv_bad.port()});
    var bad_out: std.Io.Writer.Allocating = .init(a);
    var bad_err: std.Io.Writer.Allocating = .init(a);
    const rc_bad = try verify.run(a, io, &bad_out.writer, &bad_err.writer, &env, &.{
        "--url",
        url_bad,
        "--model",
        "http-demo",
        "--checks",
        "drafted",
        "--max-tokens",
        "4",
    });
    try std.testing.expectEqual(@as(u8, 1), rc_bad);
    try std.testing.expect(std.mem.indexOf(u8, bad_out.written(), "[FAIL] drafted_equals_plain") != null);
    try std.testing.expect(std.mem.indexOf(u8, bad_out.written(), "at index 2 (expected 33, got 999)") != null);

    // Server with --no-drafts returns identical tokens with drafts=false and drafted=0: must fail closed.
    const srv_nodraft = try LoopbackServer.start(false, false);
    defer srv_nodraft.shutdown();
    srv_nodraft.disable_drafts = true;
    const url_nodraft = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv_nodraft.port()});
    var nd_out: std.Io.Writer.Allocating = .init(a);
    var nd_err: std.Io.Writer.Allocating = .init(a);
    const rc_nd = try verify.run(a, io, &nd_out.writer, &nd_err.writer, &env, &.{
        "--url",
        url_nodraft,
        "--model",
        "http-demo",
        "--checks",
        "drafted",
        "--max-tokens",
        "4",
    });
    try std.testing.expectEqual(@as(u8, 1), rc_nd);
    try std.testing.expect(std.mem.indexOf(u8, nd_out.written(), "[FAIL] drafted_equals_plain") != null);
    try std.testing.expect(std.mem.indexOf(u8, nd_out.written(), "server has drafting disabled") != null);
}

test {
    _ = @import("verify_evidence_test.zig");
    _ = @import("verify_audit_test.zig");
    _ = @import("verify_kl_pack_test.zig");
}
