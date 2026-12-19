//! Host unit tests for `tensorfold top` HUD parsing, rendering, security, deadlines, and loopback HTTP.

const std = @import("std");
const hud = @import("top_hud.zig");
const render = @import("top_hud_render.zig");
const Allocator = std.mem.Allocator;

const FakeFetcher = struct {
    health_status: u16 = 200,
    health_body: []const u8 = "",
    metrics_status: u16 = 200,
    metrics_body: []const u8 = "",
    models_status: u16 = 200,
    models_body: []const u8 = "",
    status_status: u16 = 404,
    status_body: []const u8 = "",
    fail_all: bool = false,
    calls: u32 = 0,

    fn fetcher(self: *FakeFetcher) hud.Fetcher {
        return .{ .ctx = self, .get_fn = getImpl };
    }

    fn getImpl(ctx: *anyopaque, a: Allocator, path: []const u8) hud.FetchError!hud.FetchResult {
        const self: *FakeFetcher = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        if (self.fail_all) return error.ConnectFailed;
        if (std.mem.eql(u8, path, "/health")) return .{ .status = self.health_status, .body = try a.dupe(u8, self.health_body) };
        if (std.mem.eql(u8, path, "/metrics")) return .{ .status = self.metrics_status, .body = try a.dupe(u8, self.metrics_body) };
        if (std.mem.eql(u8, path, "/v1/models")) return .{ .status = self.models_status, .body = try a.dupe(u8, self.models_body) };
        if (std.mem.eql(u8, path, "/v1/status")) return .{ .status = self.status_status, .body = try a.dupe(u8, self.status_body) };
        return .{ .status = 404, .body = try a.dupe(u8, "") };
    }
};

test "top CLI: defaults, host/port, interval bounds, help, and NO_COLOR" {
    const a = std.testing.allocator;
    var env = std.process.Environ.Map.init(a);
    defer env.deinit();

    var def = try hud.parseArgs(a, &.{}, &env);
    defer def.deinit(a);
    try std.testing.expectEqual(hud.Action.run, def.action);
    try std.testing.expectEqualStrings("http://127.0.0.1:8080", def.url);
    try std.testing.expectEqual(@as(u32, 1000), def.interval_ms);
    try std.testing.expect(!def.once and !def.json and !def.no_color);

    var hp = try hud.parseArgs(a, &.{ "--host", "localhost", "--port", "9090", "--interval=250", "--once", "--json" }, &env);
    defer hp.deinit(a);
    try std.testing.expectEqualStrings("http://localhost:9090", hp.url);
    try std.testing.expectEqual(@as(u32, 250), hp.interval_ms);
    try std.testing.expect(hp.once and hp.json);

    var ipv6 = try hud.parseArgs(a, &.{ "--host", "::1", "--port", "8081" }, &env);
    defer ipv6.deinit(a);
    try std.testing.expectEqualStrings("http://[::1]:8081", ipv6.url);

    var https_opt = try hud.parseArgs(a, &.{ "--url", "https://inference.example:8443/", "--no-color" }, &env);
    defer https_opt.deinit(a);
    try std.testing.expectEqualStrings("https://inference.example:8443", https_opt.url);
    try std.testing.expect(https_opt.no_color);

    var help_opt = try hud.parseArgs(a, &.{"--help"}, &env);
    defer help_opt.deinit(a);
    try std.testing.expectEqual(hud.Action.help, help_opt.action);

    try env.put("NO_COLOR", "");
    var empty_nc = try hud.parseArgs(a, &.{}, &env);
    defer empty_nc.deinit(a);
    try std.testing.expect(!empty_nc.no_color);

    try env.put("NO_COLOR", "1");
    var set_nc = try hud.parseArgs(a, &.{}, &env);
    defer set_nc.deinit(a);
    try std.testing.expect(set_nc.no_color);
}

test "top CLI: strict URL, loopback, host, port, and interval refusals" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.NonLoopbackHttp, hud.parseArgs(a, &.{ "--url", "http://remote.example:8080" }, null));
    try std.testing.expectError(error.NonLoopbackHttp, hud.parseArgs(a, &.{ "--host", "remote.example", "--port", "8080" }, null));
    try std.testing.expectError(error.InvalidUrl, hud.parseArgs(a, &.{ "--url", "ftp://127.0.0.1:8080" }, null));
    try std.testing.expectError(error.InvalidUrl, hud.parseArgs(a, &.{ "--url", "http://user:pass@127.0.0.1:8080" }, null));
    try std.testing.expectError(error.InvalidUrl, hud.parseArgs(a, &.{ "--url", "http://127.0.0.1:8080?x=1" }, null));
    try std.testing.expectError(error.InvalidUrl, hud.parseArgs(a, &.{ "--url", "http://127.0.0.1:8080#frag" }, null));
    try std.testing.expectError(error.ConflictingTarget, hud.parseArgs(a, &.{ "--url", "http://127.0.0.1:8080", "--port", "8081" }, null));
    try std.testing.expectError(error.InvalidPort, hud.parseArgs(a, &.{ "--port", "0" }, null));
    try std.testing.expectError(error.InvalidPort, hud.parseArgs(a, &.{ "--port", "70000" }, null));
    try std.testing.expectError(error.InvalidInterval, hud.parseArgs(a, &.{ "--interval", "50" }, null));
    try std.testing.expectError(error.InvalidInterval, hud.parseArgs(a, &.{ "--interval", "60001" }, null));
    try std.testing.expectError(error.InvalidArgs, hud.parseArgs(a, &.{"--unknown"}, null));
}

test "top HUD: TFQ normalization strips numbered variants in format AND displayed model names" {
    const a = std.testing.allocator;
    const v3 = "TFQ" ++ "3";
    const v5 = "TFQ" ++ "5";
    const v6 = "TFQ" ++ "6";
    const p6 = "TFP" ++ "6";
    for ([_][]const u8{ v3, v5, v6, p6, "tfq" ++ "5", "TFQ", "tfq-mixed" }) |raw| {
        try std.testing.expectEqualStrings("TFQ", hud.normalizeFormat(raw));
    }
    try std.testing.expectEqualStrings("BF16", hud.normalizeFormat("bf16"));
    try std.testing.expectEqualStrings("FP8", hud.normalizeFormat("fp8"));
    try std.testing.expectEqualStrings("GGUF", hud.normalizeFormat("gguf"));

    const cases = [_]struct { raw: []const u8, want: []const u8 }{
        .{ .raw = "acme/Qwen3-32B-" ++ v5, .want = "acme/Qwen3-32B-TFQ" },
        .{ .raw = "Qwen3+" ++ v5, .want = "Qwen3+TFQ" },
        .{ .raw = "Qwen3 (" ++ p6 ++ ")", .want = "Qwen3 (TFQ)" },
        .{ .raw = "Model[" ++ v6 ++ "]", .want = "Model[TFQ]" },
        .{ .raw = "Qwen3" ++ v5, .want = "Qwen3TFQ" },
    };
    try std.testing.expectEqualStrings("TFQ", hud.inferFormatFromModel("Qwen3+" ++ v5));
    try std.testing.expectEqualStrings("TFQ", hud.inferFormatFromModel("Qwen3 (" ++ p6 ++ ")"));
    try std.testing.expectEqualStrings("unknown", hud.inferFormatFromModel("FastFP16"));
    for (cases) |tc| {
        const health = try std.fmt.allocPrint(a, "{{\"status\":\"ok\",\"model\":\"{s}\",\"format\":\"{s}\",\"backend\":\"metal\"}}", .{ tc.raw, p6 });
        defer a.free(health);
        var snap = try hud.buildSnapshot(a, health, null, null);
        defer snap.deinit(a);
        var ansi: std.Io.Writer.Allocating = .init(a);
        defer ansi.deinit();
        try render.renderHud(&ansi.writer, snap, true);
        var plain: std.Io.Writer.Allocating = .init(a);
        defer plain.deinit();
        try render.renderHud(&plain.writer, snap, false);
        const js = try render.renderJson(a, snap);
        defer a.free(js);
        for ([_][]const u8{ ansi.written(), plain.written(), js }) |rendered| {
            try std.testing.expect(std.mem.indexOf(u8, rendered, tc.want) != null);
            for ([_][]const u8{ v3, v5, v6, p6 }) |bad| try std.testing.expect(std.mem.indexOf(u8, rendered, bad) == null);
        }
    }
}

test "top HUD: parses real /health, /metrics, and /v1/models payloads" {
    const a = std.testing.allocator;
    const health =
        \\{"status":"ok","model":"Qwen3-32B","format":"TFQ","max_batch_size":8,"warming":false,
        \\"backend":"cuda","device":"RTX 5090","version":"0.17.0","exact":true,
        \\"memory":{"active":15569256448,"cache":2147483648,"peak":16106127360,"limit":25769803776},
        \\"live":{"connections":3,"waiting":1,"decode_tokens_per_second":148.5,"prefill_tokens_per_second":4250.2}}
    ;
    const metrics =
        \\tensorfold:requests_running 2
        \\tensorfold:requests_waiting 1
        \\tensorfold:lanes 8
        \\tensorfold:prefix_cache_queries_total 1000
        \\tensorfold:prefix_cache_hits_total 875
        \\tensorfold:mtp_drafted_total 400
        \\tensorfold:mtp_accepted_total 312
        \\tensorfold:decode_rounds_total 100
        \\tensorfold:cache_restore_seconds_sum 0.0142
        \\tensorfold:cache_restore_seconds_count 10
        \\tensorfold:attention_seconds_sum 0.0685
        \\tensorfold:attention_seconds_count 10
        \\
    ;
    const models =
        \\{"object":"list","data":[{"id":"Other","context_length":4096},{"id":"Qwen3-32B","context_length":131072,"owned_by":"tensorfold"}]}
    ;

    var snap = try hud.buildSnapshot(a, health, metrics, models);
    defer snap.deinit(a);

    try std.testing.expectEqualStrings("ok", snap.status);
    try std.testing.expectEqualStrings("TFQ", snap.format);
    try std.testing.expectEqualStrings("cuda", snap.backend);
    try std.testing.expectEqualStrings("VRAM", snap.memory_kind);
    try std.testing.expectEqual(hud.ExactStatus.verified, snap.exact_status);
    try std.testing.expectEqual(@as(u64, 2), snap.active_streams);
    try std.testing.expectEqual(@as(u64, 1), snap.queued_streams);
    try std.testing.expectEqual(@as(?u64, 8), snap.max_lanes);
    try std.testing.expectEqual(@as(?u64, 131072), snap.context_length);
    try std.testing.expectApproxEqAbs(@as(f64, 4250.2), snap.prefill_tok_s.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 148.5), snap.decode_tok_s.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 87.5), snap.prefix_cache_hit_pct.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 1.42), snap.cache_restore_ms.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 6.85), snap.attention_ms.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 78.0), snap.draft_acceptance_pct.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), snap.mean_draft_len.?, 0.01);
}

test "top HUD: memory classification respects CPU RAM semantics and unknown uncertainty" {
    const a = std.testing.allocator;
    const cpu_health = "{\"status\":\"ok\",\"model\":\"Cpu-7B\",\"backend\":\"cpu\",\"memory\":{\"active\":4294967296,\"peak\":5368709120}}";
    const linux_cpu_metrics =
        \\tensorfold:device_memory_bytes 4294967296
        \\tensorfold:process_resident_bytes 4294967296
        \\
    ;
    var cpu_linux = try hud.buildSnapshot(a, cpu_health, linux_cpu_metrics, null);
    defer cpu_linux.deinit(a);
    try std.testing.expectEqualStrings("RAM", cpu_linux.memory_kind);

    const mac_cpu_metrics =
        \\tensorfold:device_memory_bytes 4294967296
        \\tensorfold:process_footprint_bytes 4294967296
        \\
    ;
    var cpu_mac = try hud.buildSnapshot(a, cpu_health, mac_cpu_metrics, null);
    defer cpu_mac.deinit(a);
    try std.testing.expectEqualStrings("RAM", cpu_mac.memory_kind);

    var unknown_dev = try hud.buildSnapshot(a, "{\"status\":\"ok\"}", "tensorfold:device_memory_bytes 1073741824\n", null);
    defer unknown_dev.deinit(a);
    try std.testing.expectEqualStrings("Memory", unknown_dev.memory_kind);

    var vulkan_dev = try hud.buildSnapshot(a, "{\"status\":\"ok\",\"backend\":\"vulkan\"}", "tensorfold:device_memory_bytes 1073741824\n", null);
    defer vulkan_dev.deinit(a);
    try std.testing.expectEqualStrings("GPU", vulkan_dev.memory_kind);

    var metal_dev = try hud.buildSnapshot(a, "{\"status\":\"ok\",\"backend\":\"metal\"}", "tensorfold:process_footprint_bytes 8589934592\n", null);
    defer metal_dev.deinit(a);
    try std.testing.expectEqualStrings("Unified", metal_dev.memory_kind);
}

test "top HUD: UTF-8 scalar boundary truncation and malformed UTF-8 JSON safety" {
    const a = std.testing.allocator;
    const cases = [_]struct { pad: usize, ch: []const u8 }{
        .{ .pad = 255, .ch = "\xc3\xa9" },
        .{ .pad = 254, .ch = "\xe4\xb8\xad" },
        .{ .pad = 253, .ch = "\xf0\x9f\x9a\x80" },
    };
    for (cases) |tc| {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        try raw.appendNTimes(a, 'a', tc.pad);
        try raw.appendSlice(a, tc.ch);
        try raw.appendSlice(a, "tail");
        const clean = try render.sanitizeText(a, raw.items);
        defer a.free(clean);
        try std.testing.expect(clean.len <= 256);
        try std.testing.expect(std.unicode.utf8ValidateSlice(clean));
        try std.testing.expectEqual(tc.pad, clean.len);
    }

    var snap = try hud.Snapshot.initEmpty(a);
    defer snap.deinit(a);
    a.free(snap.model);
    snap.model = try a.dupe(u8, "Direct\xff\xfe\xc3Bad\t\"\\");
    const encoded = try render.renderJson(a, snap);
    defer a.free(encoded);
    try std.testing.expect(std.unicode.utf8ValidateSlice(encoded));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, encoded, .{});
    defer parsed.deinit();
    try std.testing.expect(std.mem.indexOf(u8, parsed.value.object.get("model").?.string, "\xef\xbf\xbd") != null);
}

test "top HUD: keyed /health, router /health, and malformed inputs degrade safely" {
    const a = std.testing.allocator;
    const keyed_metrics =
        \\tensorfold:server_info{model="Llama-3-8B",backend="metal",version="0.17.0",instance="abc"} 1
        \\tensorfold:scheduler_tokens_total{mode="prefill_compute"} 2000
        \\tensorfold:scheduler_tokens_total{mode="prefill_cache"} 6000
        \\tensorfold:prefill_busy_seconds_total 0.5
        \\tensorfold:generation_tokens_total 500
        \\tensorfold:request_decode_seconds_sum 5.0
        \\
    ;
    var keyed = try hud.buildSnapshot(a, "{\"status\":\"ok\"}", keyed_metrics, "{\"object\":\"list\",\"data\":[{\"id\":\"Llama-3-8B\",\"max_model_len\":32768}]}");
    defer keyed.deinit(a);
    try std.testing.expectEqualStrings("Llama-3-8B", keyed.model);
    try std.testing.expectApproxEqAbs(@as(f64, 4000.0), keyed.prefill_tok_s.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), keyed.decode_tok_s.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 75.0), keyed.prefix_cache_hit_pct.?, 0.01);

    const router_health = "{\"status\":\"ok\",\"router\":true,\"loaded\":[{\"id\":\"alpha-TFQ\",\"state\":\"ready\",\"requests_in_progress\":3}]}";
    var router = try hud.buildSnapshot(a, router_health, null, null);
    defer router.deinit(a);
    try std.testing.expectEqualStrings("alpha-TFQ", router.model);
    try std.testing.expectEqual(@as(u64, 3), router.active_streams);

    const weird_metrics = "tensorfold:cache_restore_ms NaN\ntensorfold:attention_ms +Inf\ntensorfold:pair_failed{reason=\"x\"} 1\n";
    var bad = try hud.buildSnapshot(a, "{bad", weird_metrics, "{\"data\":[{\"id\":\"safe\x1b[2Jmodel\"}]}");
    defer bad.deinit(a);
    try std.testing.expect(!bad.health_ok and bad.metrics_ok);
    try std.testing.expect(bad.cache_restore_ms == null and bad.attention_ms == null);
    try std.testing.expectEqual(hud.ExactStatus.failed, bad.exact_status);
    try std.testing.expect(std.mem.indexOfScalar(u8, bad.model, 0x1b) == null);
}

test "top HUD: ANSI/plain HUD, non-finite JSON rejection, key privacy, and --help" {
    const a = std.testing.allocator;
    const health =
        \\{"status":"ok","model":"Gemma-27B","format":"TFQ","backend":"metal","device":"M4 Max","exact":true,
        \\"max_batch_size":4,"memory":{"active":15569256448,"peak":16106127360,"limit":25769803776},
        \\"live":{"connections":2,"waiting":1,"decode_tokens_per_second":92.4,"prefill_tokens_per_second":1840.0,
        \\"cache_restore_ms":1.25,"attention_ms":7.40}}
    ;
    var snap = try hud.buildSnapshot(a, health, "tensorfold:mtp_drafted_total 120\ntensorfold:mtp_accepted_total 96\ntensorfold:decode_rounds_total 40\n", null);
    defer snap.deinit(a);

    var ansi: std.Io.Writer.Allocating = .init(a);
    defer ansi.deinit();
    try render.renderHud(&ansi.writer, snap, true);
    try std.testing.expect(std.mem.indexOf(u8, ansi.written(), "\x1b[") != null);
    for ([_][]const u8{ "Gemma-27B", "TFQ", "[EXACT]", "1.25 ms", "7.40 ms", "80.0%", "3.00", "14.50 / 24.00 GiB" }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, ansi.written(), needle) != null);
    }

    var plain: std.Io.Writer.Allocating = .init(a);
    defer plain.deinit();
    try render.renderHud(&plain.writer, snap, false);
    try std.testing.expect(std.mem.indexOfScalar(u8, plain.written(), 0x1b) == null);

    snap.decode_tok_s = std.math.nan(f64);
    try std.testing.expectError(error.NonFiniteFloat, render.renderJson(a, snap));
    snap.decode_tok_s = std.math.inf(f64);
    try std.testing.expectError(error.NonFiniteFloat, render.renderJson(a, snap));

    var env = std.process.Environ.Map.init(a);
    defer env.deinit();
    const secret = "fixture-bearer-credential-9911";
    try env.put("TENSORFOLD_API_KEY", " , " ++ secret ++ " , second-key ");
    try std.testing.expectEqualStrings(secret, hud.resolveApiKey(&env).?);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err_w: std.Io.Writer.Allocating = .init(a);
    defer err_w.deinit();
    try std.testing.expectEqual(@as(u8, 0), try hud.run(a, std.testing.io, &out.writer, &err_w.writer, &env, &.{"--help"}));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), secret) == null);
}

const MockMode = enum { ok, stall_silent, stall_head, stall_body, stall_metrics_only };

const LoopbackMock = struct {
    server: std.Io.net.Server,
    io: std.Io,
    mode: MockMode,
    stop: std.atomic.Value(bool) = .init(false),
    saw_auth: std.atomic.Value(bool) = .init(false),
    accepted: std.atomic.Value(u32) = .init(0),
    expected_auth: []const u8,
    thread: ?std.Thread = null,

    fn start(a: Allocator, io: std.Io, mode: MockMode, expected_auth: []const u8) !*LoopbackMock {
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(LoopbackMock);
        self.* = .{ .server = srv, .io = io, .mode = mode, .expected_auth = expected_auth };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const LoopbackMock) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *LoopbackMock, a: Allocator) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |t| t.join();
        self.server.deinit(self.io);
        a.destroy(self);
    }

    fn acceptLoop(self: *LoopbackMock) void {
        var workers: [8]std.Thread = undefined;
        var n: usize = 0;
        defer for (workers[0..n]) |w| w.join();
        while (!self.stop.load(.acquire)) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire) or n == workers.len) {
                stream.close(self.io);
                return;
            }
            _ = self.accepted.fetchAdd(1, .acq_rel);
            workers[n] = std.Thread.spawn(.{}, handle, .{ self, stream }) catch {
                stream.close(self.io);
                continue;
            };
            n += 1;
        }
    }

    fn handle(self: *LoopbackMock, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var buf: [4096]u8 = undefined;
        var r = stream.reader(self.io, &buf);
        const first = r.interface.takeDelimiterInclusive('\n') catch return;
        const path = blk: {
            var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, first, "\r\n"), ' ');
            _ = it.next();
            break :blk it.next() orelse "/";
        };
        while (true) {
            const line = r.interface.takeDelimiterInclusive('\n') catch return;
            const trimmed = std.mem.trimEnd(u8, line, "\r\n");
            if (trimmed.len == 0) break;
            if (std.ascii.startsWithIgnoreCase(trimmed, "authorization:")) {
                const v = std.mem.trim(u8, trimmed["authorization:".len..], " \t");
                if (std.mem.eql(u8, v, self.expected_auth)) self.saw_auth.store(true, .release);
            }
        }
        var out_buf: [4096]u8 = undefined;
        var w = stream.writer(self.io, &out_buf);
        if (self.mode == .stall_silent) {
            while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
            return;
        }
        if (self.mode == .stall_head or (self.mode == .stall_metrics_only and std.mem.eql(u8, path, "/metrics"))) {
            w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n") catch return;
            w.interface.flush() catch return;
            while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
            return;
        }
        if (self.mode == .stall_body) {
            w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"status\":") catch return;
            w.interface.flush() catch return;
            while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
            return;
        }
        if (std.mem.eql(u8, path, "/v1/status")) {
            w.interface.writeAll("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch return;
            w.interface.flush() catch {};
            return;
        }
        const body = if (std.mem.eql(u8, path, "/health"))
            "{\"status\":\"ok\",\"model\":\"Test-7B\",\"backend\":\"cpu\",\"exact\":true,\"live\":{\"decode_tokens_per_second\":55.0,\"prefill_tokens_per_second\":620.0}}"
        else if (std.mem.eql(u8, path, "/metrics"))
            "tensorfold:requests_running 1\ntensorfold:device_memory_bytes 2147483648\n"
        else
            "{\"object\":\"list\",\"data\":[{\"id\":\"Test-7B\",\"context_length\":8192}]}";
        const ctype = if (std.mem.eql(u8, path, "/metrics")) "text/plain" else "application/json";
        w.interface.print("HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ctype, body.len, body }) catch return;
        w.interface.flush() catch {};
    }
};

test "top CLI: HTTP timeout fires on stalled headers and stalled bodies, and degrades gracefully" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    for ([_]MockMode{ .stall_silent, .stall_head, .stall_body }) |mode| {
        const mock = try LoopbackMock.start(a, io, mode, "");
        defer mock.shutdown(a);
        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock.port()});
        defer a.free(url);
        var http: hud.HttpFetcher = .{ .io = io, .base_url = url, .timeout_ms = 250 };
        const t0 = std.Io.Clock.awake.now(io);
        try std.testing.expectError(error.Timeout, http.fetcher().get(a, "/health"));
        const ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms);
        try std.testing.expect(ms >= 200 and ms < 3000);
    }

    const partial = try LoopbackMock.start(a, io, .stall_metrics_only, "");
    defer partial.shutdown(a);
    const purl = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{partial.port()});
    defer a.free(purl);
    var phttp: hud.HttpFetcher = .{ .io = io, .base_url = purl, .timeout_ms = 250 };
    var snap = try hud.pollOnce(a, phttp.fetcher());
    defer snap.deinit(a);
    try std.testing.expect(snap.health_ok and !snap.metrics_ok and snap.models_ok);
    try std.testing.expectEqualStrings("Test-7B", snap.model);

    var single: std.Io.Threaded = .init_single_threaded;
    var closed: hud.HttpFetcher = .{ .io = single.io(), .base_url = purl, .timeout_ms = 250 };
    try std.testing.expectError(error.DeadlineUnavailable, closed.fetcher().get(a, "/health"));
}

test "top CLI: end-to-end loopback HTTP delivers auth without ever printing credential" {
    const a = std.testing.allocator;
    const secret = "loopback-fixture-cred-42";
    const mock = try LoopbackMock.start(a, std.testing.io, .ok, "Bearer " ++ secret);
    defer mock.shutdown(a);

    var env = std.process.Environ.Map.init(a);
    defer env.deinit();
    try env.put("TENSORFOLD_API_KEY", secret);
    try env.put("NO_COLOR", "1");

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock.port()});
    defer a.free(url);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err_w: std.Io.Writer.Allocating = .init(a);
    defer err_w.deinit();

    try std.testing.expectEqual(@as(u8, 0), try hud.run(a, std.testing.io, &out.writer, &err_w.writer, &env, &.{ "--url", url, "--once" }));
    try std.testing.expect(mock.saw_auth.load(.acquire));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Test-7B") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "RAM") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), secret) == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), 0x1b) == null);
}

test "top CLI: multi-tick loop, partial 401/503, and missing memory limit render cleanly" {
    const a = std.testing.allocator;
    var env = std.process.Environ.Map.init(a);
    defer env.deinit();
    const auth_val = "test-" ++ "bearer-val";
    try env.put("TENSORFOLD_API_KEY", auth_val);

    var fake: FakeFetcher = .{
        .health_status = 200,
        .health_body = "{\"status\":\"ok\",\"model\":\"Solo\",\"backend\":\"cpu\",\"memory\":{\"active\":6442450944,\"peak\":7516192768}}",
        .metrics_status = 401,
        .metrics_body = "unauthorized",
        .models_status = 503,
        .models_body = "unavailable",
    };
    var opts = try hud.parseArgs(a, &.{ "--interval", "100", "--no-color" }, &env);
    defer opts.deinit(a);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err_w: std.Io.Writer.Allocating = .init(a);
    defer err_w.deinit();
    try std.testing.expectEqual(@as(u8, 0), try hud.runWithFetcher(a, std.testing.io, &out.writer, &err_w.writer, opts, fake.fetcher(), 2));
    try std.testing.expectEqual(@as(u32, 8), fake.calls);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "6.00 GiB used (peak 7.00 GiB, limit n/a)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), auth_val) == null);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), auth_val) == null);
}

test "top HUD: iterative string-aware JSON depth guard bounds /health and /v1/models at 128" {
    const a = std.testing.allocator;
    const makeNested = struct {
        fn build(alloc: Allocator, prefix: []const u8, depth: usize, suffix: []const u8) ![]u8 {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(alloc);
            try out.appendSlice(alloc, prefix);
            try out.appendNTimes(alloc, '[', depth);
            try out.append(alloc, '0');
            try out.appendNTimes(alloc, ']', depth);
            try out.appendSlice(alloc, suffix);
            return out.toOwnedSlice(alloc);
        }
    }.build;

    const h128 = try makeNested(a, "{\"status\":\"ok\",\"model\":\"Ok128\",\"ext\":", 127, "}");
    defer a.free(h128);
    var ok_h = try hud.buildSnapshot(a, h128, null, null);
    defer ok_h.deinit(a);
    try std.testing.expect(ok_h.health_ok);
    try std.testing.expectEqualStrings("Ok128", ok_h.model);

    const m128 = try makeNested(a, "{\"data\":[{\"id\":\"Mod128\",\"ext\":", 125, "}]}");
    defer a.free(m128);
    var ok_m = try hud.buildSnapshot(a, null, null, m128);
    defer ok_m.deinit(a);
    try std.testing.expect(ok_m.models_ok);
    try std.testing.expectEqualStrings("Mod128", ok_m.model);

    for ([_]struct { h: usize, m: usize }{ .{ .h = 128, .m = 126 }, .{ .h = 256, .m = 256 } }) |ov| {
        const h_over = try makeNested(a, "{\"status\":\"ok\",\"model\":\"TooDeep\",\"ext\":", ov.h, "}");
        defer a.free(h_over);
        const m_over = try makeNested(a, "{\"data\":[{\"id\":\"TooDeep\",\"ext\":", ov.m, "}]}");
        defer a.free(m_over);
        try std.testing.expect(!hud.checkJsonDepth(h_over, hud.max_json_depth));
        try std.testing.expect(!hud.checkJsonDepth(m_over, hud.max_json_depth));
        var deg = try hud.buildSnapshot(a, h_over, "tensorfold:requests_running 1\n", m_over);
        defer deg.deinit(a);
        try std.testing.expect(!deg.health_ok and !deg.models_ok and deg.metrics_ok);
    }

    var quoted: std.ArrayList(u8) = .empty;
    defer quoted.deinit(a);
    try quoted.appendSlice(a, "{\"status\":\"ok\",\"model\":\"Q");
    try quoted.appendNTimes(a, '[', 200);
    try quoted.appendSlice(a, "\\\"");
    try quoted.appendNTimes(a, '{', 200);
    try quoted.appendSlice(a, "\"}");
    var qsnap = try hud.buildSnapshot(a, quoted.items, null, null);
    defer qsnap.deinit(a);
    try std.testing.expect(qsnap.health_ok);
}

test "top HUD: /v1/status polls roofline and autotune receipts and degrades on 404" {
    const a = std.testing.allocator;
    const seal = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var fake: FakeFetcher = .{
        .health_body = "{\"status\":\"ok\",\"model\":\"Qwen3-32B\",\"backend\":\"metal\",\"exact\":true}",
        .status_status = 200,
        .status_body = "{\"roofline\":{\"bandwidth_gbps\":412.5,\"silicon_ceiling_gbps\":500.0},\"autotune\":{\"state\":\"idle\",\"verified_speedup_percent\":5.4,\"exactness_seal_sha256\":\"" ++ seal ++ "\"}}",
    };
    var snap = try hud.pollOnce(a, fake.fetcher());
    defer snap.deinit(a);
    try std.testing.expect(snap.health_ok and snap.status_ok and snap.roofline.autotune_verified);
    try std.testing.expectApproxEqAbs(@as(f64, 82.5), snap.roofline.silicon_ceiling_pct.?, 0.01);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try render.renderHud(&out.writer, snap, false);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Roofline: Ceiling 82.5%   Seal [VERIFIED:0123456789ab]   Tune +5.4% verified") != null);
    fake.status_status = 404;
    var degraded = try hud.pollOnce(a, fake.fetcher());
    defer degraded.deinit(a);
    try std.testing.expect(degraded.health_ok and !degraded.status_ok and degraded.roofline.silicon_ceiling_pct == null);
}

test {
    _ = render.roofline;
}
