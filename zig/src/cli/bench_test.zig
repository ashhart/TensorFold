//! Host unit and loopback HTTP mock-server tests for `tensorfold bench`.

const std = @import("std");
const bench = @import("bench.zig");
const args_mod = bench.args_mod;
const types = bench.types;
const client = bench.client;
const Allocator = std.mem.Allocator;

const Fault = enum {
    none,
    repeat_drift,
    draft_drift,
    compare_drift,
    concurrency_lane1_error,
    drafts_disabled,
};

const MockServer = struct {
    fault: Fault = .none,
    is_compare: bool = false,
    calls: std.atomic.Value(u32) = .init(0),

    fn transport(self: *MockServer) client.Transport {
        return .{ .ctx = self, .probe_fn = probeImpl, .chat_fn = chatImpl };
    }

    fn probeImpl(_: *anyopaque, _: Allocator) types.TargetInfo {
        return .{
            .url = "http://127.0.0.1:8080",
            .model = "TensorFold/Demo-7B",
            .version = "1.4.7",
            .backend = "cuda",
            .device = "Mock GPU",
            .max_batch_size = 16,
            .peak_memory_bytes = 8 * 1024 * 1024 * 1024,
            .active_memory_bytes = 6 * 1024 * 1024 * 1024,
            .revision = "0123456789abcdef0123456789abcdef01234567",
            .quantization = "bf16",
            .health_ok = true,
        };
    }

    fn chatImpl(ctx: *anyopaque, a: Allocator, req: client.ChatRequest) client.ChatOutcome {
        const self: *MockServer = @ptrCast(@alignCast(ctx));
        _ = self.calls.fetchAdd(1, .acq_rel);
        if (self.fault == .concurrency_lane1_error and
            std.mem.eql(u8, req.case_tag, "concurrency") and req.lane_index == 1)
        {
            return .{ .err = error.HttpRefused, .detail = "HTTP 503: overloaded" };
        }
        const ids_base = [_]u32{ 101, 202, 303, 404, 505, 606, 707, 808 };
        const ids = a.dupe(u32, &ids_base) catch return .{ .err = error.OutOfMemory };
        var content: []const u8 = "deterministic mock output";
        if (self.fault == .repeat_drift and std.mem.eql(u8, req.case_tag, "exact_repeat_2")) {
            ids[3] = 9999;
            content = "drifted repeat output";
        } else if (self.fault == .draft_drift and std.mem.eql(u8, req.case_tag, "exact_spec")) {
            ids[2] = 8888;
            content = "drifted spec output";
        } else if (self.fault == .compare_drift and self.is_compare) {
            ids[1] = 7777;
            content = "drifted compare output";
        }
        const is_warm = std.mem.eql(u8, req.case_tag, "cache_warm");
        const is_spec = req.draft == true and self.fault != .drafts_disabled;
        const gaps = a.dupe(f64, &[_]f64{ 4.0, 5.0, 6.0, 10.0 }) catch return .{ .err = error.OutOfMemory };
        const p_toks: u64 = if (std.mem.eql(u8, req.case_tag, "pp512"))
            512
        else if (std.mem.eql(u8, req.case_tag, "pp2048"))
            2048
        else if (is_warm or std.mem.eql(u8, req.case_tag, "cache_cold"))
            1024
        else
            64;
        const cached: u64 = if (is_warm) 900 else 0;
        const ttft: f64 = if (is_warm) 10.0 else if (p_toks >= 2048) 200.0 else 50.0;
        const decode_span: f64 = if (is_spec) 35.0 else 70.0;
        return .{
            .reply = .{
                .content = a.dupe(u8, content) catch return .{ .err = error.OutOfMemory },
                .token_ids = ids,
                .token_sha256 = types.tokenIdsSha256Hex(ids),
                .content_sha256 = types.sha256Hex(content),
                .token_evidence = .token_ids,
                .prompt_tokens = p_toks,
                .completion_tokens = ids.len,
                .cached_tokens = cached,
                .ttft_ms = ttft,
                .decode_span_ms = decode_span,
                .wall_ms = ttft + decode_span,
                .gaps_ms = gaps,
                .deliveries = @intCast(ids.len),
                .server_prefill_ms = if (p_toks >= 512) ttft * 0.9 else null,
                .server_decode_tps = if (is_spec) 200.0 else 100.0,
                .drafts_enabled = is_spec,
                .spec_rounds = if (is_spec) 4 else 0,
                .spec_drafted = if (is_spec) 8 else 0,
                .spec_accepted = if (is_spec) 6 else 0,
                .finish_reason = "length",
            },
        };
    }
};

test "bench parseArgs accepts valid flags and refuses invalid URLs, ranges, and combinations" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectEqual(args_mod.Action.help, args_mod.parseArgs(a, &.{"--help"}).?.action);
    try std.testing.expectEqual(args_mod.Action.help, args_mod.parseArgs(a, &.{"-h"}).?.action);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--help", "--json" }) == null);

    const def = args_mod.parseArgs(a, &.{}).?;
    try std.testing.expectEqualStrings(args_mod.default_url, def.url);
    try std.testing.expectEqual(args_mod.SuiteKind.standard, def.suite);
    try std.testing.expectEqual(@as(u32, 128), def.max_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 16 }, def.concurrency);
    try std.testing.expectEqualSlices(u32, &.{ 512, 2048, 8192 }, def.prompt_tokens);

    const full = args_mod.parseArgs(a, &.{
        "--url=http://127.0.0.1:9090/",
        "--model",
        "demo-model",
        "--api-key-file",
        "secret.key",
        "--compare-url",
        "https://example.com:8443/",
        "--suite",
        "exactness",
        "--concurrency",
        "1,2,8",
        "--prompt-tokens",
        "256,1024",
        "--max-tokens",
        "64",
        "--timeout",
        "30",
        "--seed",
        "42",
        "--out",
        "bench.json",
        "--markdown",
        "bench.md",
        "--json",
    }).?;
    try std.testing.expectEqualStrings("http://127.0.0.1:9090", full.url);
    try std.testing.expectEqualStrings("https://example.com:8443", full.compare_url.?);
    try std.testing.expectEqual(args_mod.SuiteKind.exactness, full.suite);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 8 }, full.concurrency);
    try std.testing.expectEqualSlices(u32, &.{ 256, 1024 }, full.prompt_tokens);
    try std.testing.expectEqual(@as(u32, 64), full.max_tokens);
    try std.testing.expectEqual(@as(u64, 42), full.seed);
    try std.testing.expect(full.json);

    const cmd = try args_mod.formatReproducibleCommand(a, full, "demo-model");
    try std.testing.expect(std.mem.indexOf(u8, cmd, "secret.key") == null);
    try std.testing.expect(std.mem.indexOf(u8, cmd, "--api-key-file '<redacted>'") != null);

    // Invalid inputs must be rejected.
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--url", "ftp://127.0.0.1:8080" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--url", "file:///etc/passwd" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--url", "http://user:pw@127.0.0.1:8080" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--url", "http://127.0.0.1:8080?x=1" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--url", "http://127.0.0.1:8080#frag" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--suite", "invalid" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--concurrency", "0" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--concurrency", "4,4" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--concurrency", "65" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--prompt-tokens", "32" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--prompt-tokens", "512,512" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--max-tokens", "2" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--timeout", "0" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{ "--compare-api-key-file", "k" }) == null);
    try std.testing.expect(args_mod.parseArgs(a, &.{"--unknown-flag"}) == null);
}

test "bench deterministic prompt generator scales with target tokens and fixes suite digest" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const p1 = try types.generatePrompt(a, 20261220, "pp512", 512);
    const p2 = try types.generatePrompt(a, 20261220, "pp512", 512);
    const p_other_seed = try types.generatePrompt(a, 999, "pp512", 512);
    const p_big = try types.generatePrompt(a, 20261220, "pp2048", 2048);

    try std.testing.expectEqualStrings(p1, p2);
    try std.testing.expect(!std.mem.eql(u8, p1, p_other_seed));
    try std.testing.expect(p_big.len > p1.len * 3);

    const d1 = types.computeSuiteSha256(.{});
    const d2 = types.computeSuiteSha256(.{});
    const d3 = types.computeSuiteSha256(.{ .seed = 7 });
    try std.testing.expectEqualStrings(&d1, &d2);
    try std.testing.expect(!std.mem.eql(u8, &d1, &d3));
}

test "bench metrics, concurrency error accounting, and exactness divergence detection" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    // 1. All-pass standard run with --compare-url.
    {
        var mock: MockServer = .{};
        var cmp: MockServer = .{ .is_compare = true };
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        const opts: bench.Options = .{
            .suite = .standard,
            .prompt_tokens = &.{ 512, 2048 },
            .concurrency = &.{ 1, 2 },
            .max_tokens = 8,
            .compare_url = "http://127.0.0.1:8081",
            .json = true,
        };
        const rc = try bench.runWithTransports(a, io, &out.writer, &err_w.writer, opts, mock.transport(), cmp.transport());
        try std.testing.expectEqual(@as(u8, 0), rc);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        const root = parsed.value.object;
        try std.testing.expectEqualStrings("PASS", root.get("verdict").?.string);
        try std.testing.expect(root.get("exact").?.bool);
        try std.testing.expectEqual(@as(i64, 0), root.get("errors").?.integer);
        try std.testing.expectEqual(@as(usize, 2), root.get("prefill").?.array.items.len);
        const dec = root.get("decode").?.object;
        try std.testing.expect(dec.get("decode_tok_s").?.float > 50.0);
        try std.testing.expect(dec.get("itl_p95_ms").?.float >= dec.get("itl_p50_ms").?.float);
        const cache = root.get("cache").?.object;
        try std.testing.expect(cache.get("ttft_speedup").?.float > 4.0);
        try std.testing.expect(cache.get("token_parity").?.bool);
        const ex = root.get("exactness").?.object;
        try std.testing.expectEqual(@as(i64, 3), ex.get("checks_passed").?.integer);
        try std.testing.expectEqual(@as(i64, 0), ex.get("checks_failed").?.integer);
    }

    // 2. Planted concurrency failure must increment errors and fail verdict.
    {
        var mock: MockServer = .{ .fault = .concurrency_lane1_error };
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        const opts: bench.Options = .{ .suite = .concurrency, .concurrency = &.{2}, .max_tokens = 8, .json = true };
        const rc = try bench.runWithTransports(a, io, &out.writer, &err_w.writer, opts, mock.transport(), null);
        try std.testing.expectEqual(@as(u8, 1), rc);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        const root = parsed.value.object;
        try std.testing.expectEqualStrings("FAIL", root.get("verdict").?.string);
        try std.testing.expectEqual(@as(i64, 1), root.get("errors").?.integer);
        const c0 = root.get("concurrency").?.array.items[0].object;
        try std.testing.expectEqual(@as(i64, 1), c0.get("requests_ok").?.integer);
        try std.testing.expectEqual(@as(i64, 1), c0.get("requests_failed").?.integer);
    }

    // 3. Planted exactness divergences (repeat, draft_vs_plain, compare_url) must fail closed.
    for ([_]Fault{ .repeat_drift, .draft_drift, .compare_drift }) |fault| {
        var mock: MockServer = .{ .fault = fault };
        var cmp: MockServer = .{ .fault = fault, .is_compare = true };
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        const opts: bench.Options = .{
            .suite = .exactness,
            .max_tokens = 8,
            .compare_url = if (fault == .compare_drift) "http://127.0.0.1:8082" else null,
            .json = true,
        };
        const cmp_t: ?client.Transport = if (fault == .compare_drift) cmp.transport() else null;
        const rc = try bench.runWithTransports(a, io, &out.writer, &err_w.writer, opts, mock.transport(), cmp_t);
        try std.testing.expectEqual(@as(u8, 1), rc);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        const root = parsed.value.object;
        try std.testing.expectEqualStrings("FAIL", root.get("verdict").?.string);
        try std.testing.expect(!root.get("exact").?.bool);
    }

    // 4. Drafts disabled must not fabricate speedup.
    {
        var mock: MockServer = .{ .fault = .drafts_disabled };
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        const opts: bench.Options = .{ .suite = .exactness, .max_tokens = 8, .json = true };
        const rc = try bench.runWithTransports(a, io, &out.writer, &err_w.writer, opts, mock.transport(), null);
        try std.testing.expectEqual(@as(u8, 0), rc);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        const checks = parsed.value.object.get("exactness").?.object.get("checks").?.array.items;
        try std.testing.expectEqualStrings("pass_drafts_disabled", checks[1].object.get("status").?.string);
        try std.testing.expect(checks[1].object.get("speedup").? == .null);
    }
}

const LoopbackBenchServer = struct {
    server: std.Io.net.Server,
    io: std.Io,
    threaded: *std.Io.Threaded,
    stop: std.atomic.Value(bool) = .init(false),
    expected_auth: []const u8,
    saw_auth: std.atomic.Value(bool) = .init(false),
    echo_secret_on_error: bool = false,
    corrupt_token_sha: bool = false,
    thread: ?std.Thread = null,

    fn start(expected_auth: []const u8) !*LoopbackBenchServer {
        const a = std.heap.page_allocator;
        const threaded = try a.create(std.Io.Threaded);
        threaded.* = std.Io.Threaded.init(a, .{});
        const io = threaded.io();
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(LoopbackBenchServer);
        self.* = .{ .server = srv, .io = io, .threaded = threaded, .expected_auth = expected_auth };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const LoopbackBenchServer) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *LoopbackBenchServer) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |t| t.join();
        self.server.deinit(self.io);
        self.threaded.deinit();
        std.heap.page_allocator.destroy(self.threaded);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *LoopbackBenchServer) void {
        var workers: [64]std.Thread = undefined;
        var n: usize = 0;
        defer for (workers[0..n]) |w| w.join();
        while (!self.stop.load(.acquire)) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire)) {
                stream.close(self.io);
                return;
            }
            if (n < workers.len) {
                workers[n] = std.Thread.spawn(.{}, handleConn, .{ self, stream }) catch {
                    stream.close(self.io);
                    continue;
                };
                n += 1;
            } else {
                handleConn(self, stream);
            }
        }
    }

    fn handleConn(self: *LoopbackBenchServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var rbuf: [16 << 10]u8 = undefined;
        var r = stream.reader(self.io, &rbuf);
        const req_line = r.interface.takeDelimiterInclusive('\n') catch return;
        var content_len: usize = 0;
        var auth_val: [256]u8 = undefined;
        var auth_len: usize = 0;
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
                auth_len = @min(v.len, auth_val.len);
                @memcpy(auth_val[0..auth_len], v[0..auth_len]);
            }
        }
        var body_buf: [64 << 10]u8 = undefined;
        const read_len = @min(content_len, body_buf.len);
        if (read_len > 0) r.interface.readSliceAll(body_buf[0..read_len]) catch return;
        const body = body_buf[0..read_len];

        var wbuf: [8 << 10]u8 = undefined;
        var w = stream.writer(self.io, &wbuf);

        if (std.mem.startsWith(u8, req_line, "GET /health ")) {
            const hb =
                "{\"status\":\"ok\",\"model\":\"TensorFold/Loopback-7B\",\"version\":\"1.4.7\"," ++
                "\"backend\":\"cuda\",\"device\":\"Loopback GPU\",\"max_batch_size\":16," ++
                "\"memory\":{\"active\":4294967296,\"peak\":5368709120,\"limit\":17179869184}}";
            w.interface.print(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ hb.len, hb },
            ) catch return;
            w.interface.flush() catch {};
            return;
        }
        if (std.mem.startsWith(u8, req_line, "GET /v1/benchmark/manifest ")) {
            const mb =
                "{\"schema_version\":1,\"runtime\":{\"tensorfold_version\":\"1.4.7\",\"backend\":\"cuda\"}," ++
                "\"model\":{\"revision\":\"0123456789abcdef0123456789abcdef01234567\"," ++
                "\"config_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"," ++
                "\"quantization\":\"bf16\"},\"hardware\":{\"cpu_model\":\"Mock CPU\"," ++
                "\"system_memory_bytes\":34359738368,\"gpu_count\":1," ++
                "\"gpus\":[{\"name\":\"Loopback GPU\",\"memory_bytes\":17179869184,\"cores\":64}]}}";
            w.interface.print(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ mb.len, mb },
            ) catch return;
            w.interface.flush() catch {};
            return;
        }
        if (self.echo_secret_on_error) {
            var eb: [512]u8 = undefined;
            const err_body = std.fmt.bufPrint(
                &eb,
                "{{\"error\":{{\"message\":\"rejected header {s}\"}}}}",
                .{auth_val[0..auth_len]},
            ) catch return;
            w.interface.print(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ err_body.len, err_body },
            ) catch return;
            w.interface.flush() catch {};
            return;
        }
        const is_warm = std.mem.indexOf(u8, body, "tf-bench-cache-warm-") != null;
        const is_draft = std.mem.indexOf(u8, body, "\"draft\":true") != null;
        const ids = [_]u32{ 11, 22, 33, 44 };
        var sha = types.tokenIdsSha256Hex(&ids);
        if (self.corrupt_token_sha) sha[0] = if (sha[0] == 'a') 'b' else 'a';
        const cached: u64 = if (is_warm) 400 else 0;
        const pref_s: []const u8 = if (is_warm) "0.005" else "0.025";
        var sse_buf: [2048]u8 = undefined;
        const sse = std.fmt.bufPrint(
            &sse_buf,
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"hello \"}}}}]}}\n\n" ++
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"world\"}},\"finish_reason\":\"length\"}}]," ++
                "\"usage\":{{\"prompt_tokens\":512,\"completion_tokens\":4," ++
                "\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}," ++
                "\"tensorfold\":{{\"token_ids\":[11,22,33,44],\"token_sha256\":\"{s}\"," ++
                "\"prefill_seconds\":{s},\"tokens_per_second\":{s},\"drafts\":{s}}}," ++
                "\"speculative\":{{\"rounds\":2,\"drafted\":{d},\"accepted\":{d}}}}}\n\n" ++
                "data: [DONE]\n\n",
            .{
                cached,
                &sha,
                pref_s,
                if (is_draft) "180.0" else "90.0",
                if (is_draft) "true" else "false",
                if (is_draft) @as(u64, 4) else @as(u64, 0),
                if (is_draft) @as(u64, 4) else @as(u64, 0),
            },
        ) catch return;
        w.interface.print(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ sse.len, sse },
        ) catch return;
        w.interface.flush() catch {};
    }
};

test "bench loopback HTTP end-to-end emits JSON + Markdown, redacts secrets, and rejects tampered SHA" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    const secret = "tf-secret-bench-token-88219";
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const key_path = try std.fs.path.join(a, &.{ dir, "api.key" });
    const out_json = try std.fs.path.join(a, &.{ dir, "bench-result.json" });
    const out_md = try std.fs.path.join(a, &.{ dir, "bench-table.md" });
    try tmp.dir.writeFile(io, .{ .sub_path = "api.key", .data = secret ++ "\n" });

    const srv = try LoopbackBenchServer.start("Bearer " ++ secret);
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const rc = try bench.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--url",
        url,
        "--api-key-file",
        key_path,
        "--suite",
        "standard",
        "--prompt-tokens",
        "64,128",
        "--concurrency",
        "1,2",
        "--max-tokens",
        "4",
        "--out",
        out_json,
        "--markdown",
        out_md,
        "--json",
    });
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(srv.saw_auth.load(.acquire));

    const json_text = try std.Io.Dir.cwd().readFileAlloc(io, out_json, a, .limited(1 << 20));
    const md_text = try std.Io.Dir.cwd().readFileAlloc(io, out_md, a, .limited(1 << 20));

    // Secret and private key file path must never appear in stdout, JSON, or Markdown.
    for ([_][]const u8{ out.written(), err_w.written(), json_text, md_text }) |blob| {
        try std.testing.expect(std.mem.indexOf(u8, blob, secret) == null);
        try std.testing.expect(std.mem.indexOf(u8, blob, key_path) == null);
    }

    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_text, .{});
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 1), root.get("schema_version").?.integer);
    try std.testing.expectEqualStrings("tensorfold-bench-v1", root.get("kind").?.string);
    try std.testing.expectEqualStrings("PASS", root.get("verdict").?.string);
    try std.testing.expect(root.get("exact").?.bool);
    try std.testing.expectEqualStrings("TensorFold/Loopback-7B", root.get("target").?.object.get("model").?.string);
    try std.testing.expectEqual(@as(i64, 5368709120), root.get("target").?.object.get("peak_memory_bytes").?.integer);
    try std.testing.expect(root.get("summary").?.object.get("overall") != null);
    try std.testing.expect(root.get("summary").?.object.get("sweep") != null);
    try std.testing.expect(root.get("summary").?.object.get("load") != null);

    try std.testing.expect(std.mem.indexOf(u8, md_text, "## Cold Prefill") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "## Sustained Single-Stream Decode") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "## Concurrent Multi-Stream Throughput") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "## Multi-Turn Prefix-Cache Reuse") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "## Bit-Exactness Witness") != null);

    // Server echoing Authorization header in an HTTP 400 body must be scrubbed before output.
    srv.echo_secret_on_error = true;
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const rc_err = try bench.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--url",
        url,
        "--api-key-file",
        key_path,
        "--suite",
        "decode",
        "--max-tokens",
        "4",
        "--json",
    });
    try std.testing.expectEqual(@as(u8, 1), rc_err);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "<redacted>") != null or std.mem.indexOf(u8, out.written(), "[REDACTED]") != null);

    // Server returning mismatched token_sha256 vs token_ids must fail closed.
    srv.echo_secret_on_error = false;
    srv.corrupt_token_sha = true;
    out.clearRetainingCapacity();
    const rc_sha = try bench.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--url",
        url,
        "--api-key-file",
        key_path,
        "--suite",
        "exactness",
        "--max-tokens",
        "4",
        "--json",
    });
    try std.testing.expectEqual(@as(u8, 1), rc_sha);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "TokenShaMismatch") != null);
}

test {
    _ = @import("bench_deadline_test.zig");
}

test {
    _ = @import("bench_v2_test.zig");
}

test {
    _ = @import("bench_v3_test.zig");
}
