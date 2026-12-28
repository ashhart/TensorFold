//! `tensorfold verify` over loopback HTTP: each coverage condition and the byte-exact logprob alternatives.

const std = @import("std");
const verify = @import("verify.zig");
const seal = verify.seal;
const t = std.testing;
const Allocator = std.mem.Allocator;

/// How the loopback server misbehaves; the zero value serves a well-behaved batched, caching, drafting server.
const Knobs = struct {
    reject_cache_salt: bool = false,
    ignore_salt: bool = false,
    no_cache: bool = false,
    drift_draft: bool = false,
    disable_drafts: bool = false,
    zero_accept: bool = false,
    early_stop: bool = false,
    serial: bool = false,
    alt_c3_on_draft: bool = false,
    textual_logprobs: bool = false,
    decode_ms: u32 = 40,
};

const LoopbackServer = struct {
    server: std.Io.net.Server,
    io: std.Io,
    threaded: *std.Io.Threaded,
    knobs: Knobs,
    stop: std.atomic.Value(bool) = .init(false),
    expected_auth: []const u8 = "Bearer test-secret-key",
    saw_auth: std.atomic.Value(bool) = .init(false),
    requests: std.atomic.Value(u32) = .init(0),
    decode_lock: std.Io.Mutex = .init,
    cache_lock: std.Io.Mutex = .init,
    seen: std.StringHashMapUnmanaged(void) = .empty,
    cold_salts: std.StringHashMapUnmanaged(void) = .empty,
    thread: ?std.Thread = null,

    fn start(knobs: Knobs) !*LoopbackServer {
        const a = std.heap.page_allocator;
        const threaded = try a.create(std.Io.Threaded);
        threaded.* = std.Io.Threaded.init(a, .{});
        const io = threaded.io();
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(LoopbackServer);
        self.* = .{ .server = srv, .io = io, .threaded = threaded, .knobs = knobs };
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
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        self.threaded.deinit();
        const a = std.heap.page_allocator;
        self.seen.deinit(a);
        self.cold_salts.deinit(a);
        a.destroy(self.threaded);
        a.destroy(self);
    }

    fn acceptLoop(self: *LoopbackServer) void {
        var workers: [64]std.Thread = undefined;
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

    /// Records the prompt under its salt as the cache would, returning how many tokens a resume would read.
    fn cacheRead(self: *LoopbackServer, salt: []const u8, first: []const u8) u64 {
        const a = std.heap.page_allocator;
        self.cache_lock.lockUncancelable(self.io);
        defer self.cache_lock.unlock(self.io);
        if (std.mem.startsWith(u8, salt, "tf-verify-cold-")) {
            self.cold_salts.put(a, a.dupe(u8, salt) catch return 0, {}) catch {};
        }
        const scope = if (self.knobs.ignore_salt) "" else salt;
        const key = std.fmt.allocPrint(a, "{s}\x00{s}", .{ scope, first }) catch return 0;
        const got = self.seen.getOrPut(a, key) catch return 0;
        if (self.knobs.no_cache) return 0;
        return if (got.found_existing) 16 else 0;
    }

    fn handleConn(self: *LoopbackServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var buf: [16 << 10]u8 = undefined;
        var r = stream.reader(self.io, &buf);
        _ = r.interface.takeDelimiterInclusive('\n') catch return;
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
        if (content_len == 0 or content_len > 64 << 10) return;
        const body = a.alloc(u8, content_len) catch return;
        r.interface.readSliceAll(body) catch return;
        _ = self.requests.fetchAdd(1, .acq_rel);

        var out_buf: [4096]u8 = undefined;
        var w = stream.writer(self.io, &out_buf);
        const reply = self.respond(a, body) catch return;
        w.interface.print(
            "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ reply.status, if (reply.status == 200) "OK" else "Bad Request", reply.body.len, reply.body },
        ) catch return;
        w.interface.flush() catch {};
    }

    const Reply = struct { status: u16, body: []const u8 };

    fn respond(self: *LoopbackServer, a: Allocator, body: []const u8) !Reply {
        const req = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
        const salt: []const u8 = if (req.get("cache_salt")) |v| v.string else "";
        if (self.knobs.reject_cache_salt and salt.len > 0) {
            return .{ .status = 400, .body = "{\"error\":{\"message\":\"cache_salt is not supported by backend\"}}" };
        }
        const max_tokens: usize = @intCast(req.get("max_tokens").?.integer);
        const first = req.get("messages").?.array.items[0].object.get("content").?.string;
        const wants_logprobs = if (req.get("logprobs")) |v| v.bool else false;
        const is_draft = if (req.get("draft")) |v| v == .bool and v.bool else false;
        const active_draft = is_draft and !self.knobs.disable_drafts;
        const cached = self.cacheRead(salt, first);

        const n: usize = if (self.knobs.early_stop) 1 else @min(max_tokens, 64);
        const ids = try a.alloc(u32, n);
        for (ids, 1..) |*id, i| id.* = @intCast(11 * i);
        if (self.knobs.drift_draft and active_draft and n > 2) ids[2] = 999;
        const sha = seal.tokenIdsSha256Hex(ids);

        // the decode: serial servers run one at a time, batched ones together, and report their own seconds
        if (self.knobs.serial) self.decode_lock.lockUncancelable(self.io);
        std.Io.sleep(self.io, .fromMilliseconds(self.knobs.decode_ms), .awake) catch {};
        if (self.knobs.serial) self.decode_lock.unlock(self.io);

        var out: std.Io.Writer.Allocating = .init(a);
        const o = &out.writer;
        try o.writeAll("{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"exact reply\"},");
        try o.print("\"finish_reason\":\"{s}\"", .{if (self.knobs.early_stop) "stop" else "length"});
        if (wants_logprobs) {
            const alt_byte: u8 = if (self.knobs.alt_c3_on_draft and active_draft) 0xC3 else 0xC2;
            try o.writeAll(",\"logprobs\":{\"content\":[");
            for (0..n) |i| {
                if (i > 0) try o.writeByte(',');
                if (self.knobs.textual_logprobs) {
                    try o.writeAll("{\"token\":\"exact\",\"logprob\":-0.125,\"top_logprobs\":" ++
                        "[{\"token\":\"\\ufffd\",\"logprob\":-0.5}]}");
                } else {
                    try o.print("{{\"token\":\"exact\",\"logprob\":-0.125,\"bytes\":[101,120,97,99,116]," ++
                        "\"top_logprobs\":[{{\"token\":\"\\ufffd\",\"logprob\":-0.5,\"bytes\":[{d}]}}]}}", .{alt_byte});
                }
            }
            try o.writeAll("]}");
        }
        try o.print("}}],\"usage\":{{\"prompt_tokens\":32,\"completion_tokens\":{d}," ++
            "\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"tensorfold\":{{\"token_ids\":[", .{ n, cached });
        for (ids, 0..) |id, i| try o.print("{s}{d}", .{ if (i > 0) "," else "", id });
        const drafted: usize = if (active_draft) n else 0;
        const accepted: usize = if (self.knobs.zero_accept) 0 else drafted;
        try o.print("],\"token_sha256\":\"{s}\",\"token_sha\":\"{s}\",\"drafts\":{s},\"seconds\":{d}}}," ++
            "\"speculative\":{{\"rounds\":{d},\"drafted\":{d},\"accepted\":{d}}}}}", .{
            &sha,
            sha[0..12],
            if (active_draft) "true" else "false",
            @as(f64, @floatFromInt(self.knobs.decode_ms)) / 1000.0,
            if (active_draft) n else 0,
            drafted,
            accepted,
        });
        return .{ .status = 200, .body = out.written() };
    }
};

const Run = struct { rc: u8, out: []const u8 };

fn runVerify(a: Allocator, srv: *LoopbackServer, extra: []const []const u8) !Run {
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try env.put("TENSORFOLD_API_KEY", "test-secret-key");
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "--url", url, "--model", "http-demo" });
    try args.appendSlice(a, extra);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try verify.run(a, t.io, &out.writer, &err_w.writer, &env, args.items);
    return .{ .rc = rc, .out = out.written() };
}

fn expectHas(text: []const u8, needle: []const u8) !void {
    if (std.mem.indexOf(u8, text, needle) == null) {
        std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
        return error.TestExpectedSubstring;
    }
}

test "verify http: the control suite passes, seals, and a second run's fresh salt stays cold" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const out_path = try std.fs.path.join(a, &.{ dir_path, "http-seal.json" });

    const srv = try LoopbackServer.start(.{});
    defer srv.shutdown();
    const all = [_][]const u8{ "--max-tokens", "4", "--concurrency", "4", "--logprobs" };
    const first = try runVerify(a, srv, &(all ++ [_][]const u8{ "--out", out_path }));
    try t.expectEqual(@as(u8, 0), first.rc);
    try expectHas(first.out, "Verdict: PASS (4/4 checks passed, 0 token diffs)");
    try expectHas(first.out, "(accepted: 4/4 drafted)");
    try expectHas(first.out, "(cached: 16 tok)");
    try expectHas(first.out, "(shared decode >= ");
    try t.expect(srv.saw_auth.load(.acquire));
    try t.expect(srv.requests.load(.acquire) >= 15);

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var check_out: std.Io.Writer.Allocating = .init(a);
    var check_err: std.Io.Writer.Allocating = .init(a);
    const rc_seal = try verify.run(a, t.io, &check_out.writer, &check_err.writer, &env, &.{ "--check-seal", out_path });
    try t.expectEqual(@as(u8, 0), rc_seal);
    try expectHas(check_out.written(), "Seal: VALID (verdict: PASS)");

    // the same server again: a new per-run salt keeps the fresh request cold, so the resume is still shown
    const again = try runVerify(a, srv, &.{ "--checks", "resumed", "--max-tokens", "4" });
    try t.expectEqual(@as(u8, 0), again.rc);
    try t.expectEqual(@as(u32, 2), srv.cold_salts.count());
}

test "verify http: a fresh request warmed by an earlier run is UNPROVEN, not PASS" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]Knobs{ .{ .reject_cache_salt = true }, .{ .ignore_salt = true } }) |knobs| {
        const srv = try LoopbackServer.start(knobs);
        defer srv.shutdown();
        const args = [_][]const u8{ "--checks", "resumed", "--max-tokens", "4" };
        try t.expectEqual(@as(u8, 0), (try runVerify(a, srv, &args)).rc);
        const warm_on_warm = try runVerify(a, srv, &args);
        try t.expectEqual(verify.unproven_exit, warm_on_warm.rc);
        try expectHas(warm_on_warm.out, "[UNPROVEN] resumed_equals_fresh");
        try expectHas(warm_on_warm.out, "the fresh run read 16 cached prompt tokens");
        try expectHas(warm_on_warm.out, "Verdict: UNPROVEN (0/1 checks passed, 1 unproven, 0 token diffs)");
    }
}

test "verify http: a resume that reads no cached token is UNPROVEN" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const srv = try LoopbackServer.start(.{ .no_cache = true });
    defer srv.shutdown();
    const run = try runVerify(a, srv, &.{ "--checks", "resumed", "--max-tokens", "4" });
    try t.expectEqual(verify.unproven_exit, run.rc);
    try expectHas(run.out, "the resumed run read 0 cached prompt tokens");
}

test "verify http: an ignore_eos reply stopping at 1 of 64 tokens fails every check" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const srv = try LoopbackServer.start(.{ .early_stop = true, .decode_ms = 1 });
    defer srv.shutdown();
    const run = try runVerify(a, srv, &.{ "--checks", "repeat,concurrent", "--max-tokens", "64", "--concurrency", "2" });
    try t.expectEqual(@as(u8, 1), run.rc);
    try expectHas(run.out, "[FAIL] repeat_deterministic");
    try expectHas(run.out, "[FAIL] concurrent_equals_solo");
    try expectHas(run.out, "incomplete_reply");
    try expectHas(run.out, "ran 1 of 64 tokens and finished on stop, not length");
}

test "verify http: drafts that are all rejected leave drafted_equals_plain UNPROVEN" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const srv = try LoopbackServer.start(.{ .zero_accept = true, .decode_ms = 1 });
    defer srv.shutdown();
    const run = try runVerify(a, srv, &.{ "--checks", "drafted", "--max-tokens", "4" });
    try t.expectEqual(verify.unproven_exit, run.rc);
    try expectHas(run.out, "[UNPROVEN] drafted_equals_plain");
    try expectHas(run.out, "0 of 4 drafted tokens accepted: rejection-only coverage");
}

test "verify http: a serial server shows no shared decode, so concurrent_equals_solo is UNPROVEN" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const args = [_][]const u8{ "--checks", "concurrent", "--max-tokens", "4", "--concurrency", "3" };
    const serial = try LoopbackServer.start(.{ .serial = true });
    defer serial.shutdown();
    const run = try runVerify(a, serial, &args);
    try t.expectEqual(verify.unproven_exit, run.rc);
    try expectHas(run.out, "[UNPROVEN] concurrent_equals_solo");
    try expectHas(run.out, "lane decode times fit end to end");

    const batched = try LoopbackServer.start(.{});
    defer batched.shutdown();
    const ok = try runVerify(a, batched, &args);
    try t.expectEqual(@as(u8, 0), ok.rc);
    try expectHas(ok.out, "[PASS] concurrent_equals_solo");
}

test "verify http: a drafted token mismatch still fails with its exact position" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const srv = try LoopbackServer.start(.{ .drift_draft = true, .decode_ms = 1 });
    defer srv.shutdown();
    const bad = try runVerify(a, srv, &.{ "--checks", "drafted", "--max-tokens", "4" });
    try t.expectEqual(@as(u8, 1), bad.rc);
    try expectHas(bad.out, "[FAIL] drafted_equals_plain");
    try expectHas(bad.out, "at index 2 (expected 33, got 999)");

    const nodraft = try LoopbackServer.start(.{ .disable_drafts = true, .decode_ms = 1 });
    defer nodraft.shutdown();
    const off = try runVerify(a, nodraft, &.{ "--checks", "drafted", "--max-tokens", "4" });
    try t.expectEqual(@as(u8, 1), off.rc);
    try expectHas(off.out, "server has drafting disabled");
}

test "verify http: alternatives with bytes 0xC2 and 0xC3 both shown as U+FFFD never compare equal" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const args = [_][]const u8{ "--checks", "drafted", "--max-tokens", "4", "--logprobs" };
    const srv = try LoopbackServer.start(.{ .alt_c3_on_draft = true, .decode_ms = 1 });
    defer srv.shutdown();
    const bytes = try runVerify(a, srv, &args);
    try t.expectEqual(@as(u8, 1), bytes.rc);
    try expectHas(bytes.out, "[FAIL] drafted_equals_plain");
    try expectHas(bytes.out, "logit_sha_mismatch");

    // with no bytes to tell them apart the text matches, which certifies nothing
    const text = try LoopbackServer.start(.{ .alt_c3_on_draft = true, .textual_logprobs = true, .decode_ms = 1 });
    defer text.shutdown();
    const shown = try runVerify(a, text, &args);
    try t.expectEqual(verify.unproven_exit, shown.rc);
    try expectHas(shown.out, "logprob entries carry neither bytes nor token_id");
}
