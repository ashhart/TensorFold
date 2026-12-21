//! Host unit and loopback HTTP/SSE tests for `tensorfold doctor --url <URL>`.

const std = @import("std");
const doctor = @import("doctor.zig");
const url_mod = @import("doctor_url.zig");
const checks = doctor.checks;
const t = std.testing;

const CanaryFault = enum {
    healthy,
    buffered_sse,
    unparsed_tool,
    answer_in_thinking,
    leaked_template,
    timing_mismatch,
};

const LoopbackCanary = struct {
    server: std.Io.net.Server,
    io: std.Io,
    threaded: *std.Io.Threaded,
    fault: CanaryFault,
    stop: std.atomic.Value(bool) = .init(false),
    prefix_hits: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,

    fn start(fault: CanaryFault) !*LoopbackCanary {
        const a = std.heap.page_allocator;
        const threaded = try a.create(std.Io.Threaded);
        threaded.* = std.Io.Threaded.init(a, .{});
        const io = threaded.io();
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(LoopbackCanary);
        self.* = .{ .server = srv, .io = io, .threaded = threaded, .fault = fault };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const LoopbackCanary) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *LoopbackCanary) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        self.threaded.deinit();
        std.heap.page_allocator.destroy(self.threaded);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *LoopbackCanary) void {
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

    fn handleConn(self: *LoopbackCanary, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var rbuf: [16 << 10]u8 = undefined;
        var r = stream.reader(self.io, &rbuf);
        const req_line = r.interface.takeDelimiterInclusive('\n') catch return;
        var content_len: usize = 0;
        while (true) {
            const line = r.interface.takeDelimiterInclusive('\n') catch return;
            const trimmed = std.mem.trimEnd(u8, line, "\r\n");
            if (trimmed.len == 0) break;
            if (std.ascii.startsWithIgnoreCase(trimmed, "content-length:")) {
                const v = std.mem.trim(u8, trimmed["content-length:".len..], " \t");
                content_len = std.fmt.parseInt(usize, v, 10) catch 0;
            }
        }
        var bbuf: [16 << 10]u8 = undefined;
        const body = if (content_len > 0 and content_len <= bbuf.len) blk: {
            r.interface.readSliceAll(bbuf[0..content_len]) catch return;
            break :blk bbuf[0..content_len];
        } else "";

        var wbuf: [4096]u8 = undefined;
        var w = stream.writer(self.io, &wbuf);

        if (std.mem.indexOf(u8, req_line, "/v1/models") != null) {
            const mbody = "{\"object\":\"list\",\"data\":[{\"id\":\"canary-model\",\"object\":\"model\"}]}";
            sendJson(&w.interface, mbody);
            return;
        }
        if (std.mem.indexOf(u8, body, "\"stream\":true") != null) {
            w.interface.writeAll(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" ++
                    "Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
            ) catch return;
            w.interface.flush() catch return;
            const chunks = [_][]const u8{ "1", " 2", " 3", " 4", " 5", " 6" };
            if (self.fault == .buffered_sse) {
                std.Io.sleep(self.io, .fromMilliseconds(60), .awake) catch return;
                for (chunks) |tok| {
                    w.interface.print(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\n",
                        .{tok},
                    ) catch return;
                }
                w.interface.writeAll("data: [DONE]\n\n") catch return;
                w.interface.flush() catch return;
            } else {
                for (chunks) |tok| {
                    w.interface.print(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\n",
                        .{tok},
                    ) catch return;
                    w.interface.flush() catch return;
                    std.Io.sleep(self.io, .fromMilliseconds(12), .awake) catch return;
                }
                w.interface.writeAll("data: [DONE]\n\n") catch return;
                w.interface.flush() catch return;
            }
            return;
        }

        const timings = if (self.fault == .timing_mismatch)
            "\"timings\":{\"tokenize_s\":0.010,\"prefill_s\":0.040,\"ttft_s\":0.080}"
        else
            "\"timings\":{\"tokenize_s\":0.010,\"prefill_s\":0.040,\"ttft_s\":0.0502}";

        if (std.mem.indexOf(u8, body, "echo_checksum") != null) {
            var jbuf: [1024]u8 = undefined;
            const resp = switch (self.fault) {
                .unparsed_tool => std.fmt.bufPrint(
                    &jbuf,
                    "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\"," ++
                        "\"content\":\"<tool_call>echo_checksum</tool_call>\"}}}}],{s}}}",
                    .{timings},
                ) catch return,
                .answer_in_thinking => std.fmt.bufPrint(
                    &jbuf,
                    "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\"," ++
                        "\"content\":\"\",\"reasoning_content\":\"thinking only\"}}}}],{s}}}",
                    .{timings},
                ) catch return,
                else => std.fmt.bufPrint(
                    &jbuf,
                    "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":null," ++
                        "\"tool_calls\":[{{\"id\":\"call_1\",\"type\":\"function\"," ++
                        "\"function\":{{\"name\":\"echo_checksum\"," ++
                        "\"arguments\":\"{{\\\"tag\\\":\\\"tf-probe\\\",\\\"n\\\":7}}\"}}}}]}}}}],{s}}}",
                    .{timings},
                ) catch return,
            };
            sendJson(&w.interface, resp);
            return;
        }

        if (std.mem.indexOf(u8, body, "Deterministic serving canary prefix") != null) {
            const hit = self.prefix_hits.fetchAdd(1, .acq_rel);
            const cached: u64 = if (hit == 0) 0 else 96;
            if (hit == 0) std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            var jbuf: [512]u8 = undefined;
            const resp = std.fmt.bufPrint(
                &jbuf,
                "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"summary ok\"}}}}]," ++
                    "\"usage\":{{\"prompt_tokens\":128,\"completion_tokens\":4," ++
                    "\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},{s}}}",
                .{ cached, timings },
            ) catch return;
            sendJson(&w.interface, resp);
            return;
        }

        var rjbuf: [512]u8 = undefined;
        const reply_text = if (self.fault == .leaked_template) "42<|im_end|>" else "42";
        const resp = std.fmt.bufPrint(
            &rjbuf,
            "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{s}\"}}}}],{s}}}",
            .{ reply_text, timings },
        ) catch return;
        sendJson(&w.interface, resp);
    }

    fn sendJson(w: *std.Io.Writer, payload: []const u8) void {
        w.print(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload.len, payload },
        ) catch return;
        w.flush() catch {};
    }
};

test "doctor --url: pure evaluators enforce 1% timing consistency and 0.2*cores load ceiling" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t_ok = try url_mod.evaluateTimingConsistency(a, .{ .tokenize_s = 0.01, .prefill_s = 0.09, .ttft_s = 0.1005 });
    try t.expectEqual(checks.Status.ok, t_ok.status);

    const t_bad = try url_mod.evaluateTimingConsistency(a, .{ .tokenize_s = 0.01, .prefill_s = 0.09, .ttft_s = 0.105 });
    try t.expectEqual(checks.Status.fail, t_bad.status);

    const load_ok = try url_mod.evaluateHostLoad(a, .{ .load_1m = 1.5, .logical_cores = 8 }, false);
    try t.expectEqual(checks.Status.ok, load_ok.status);

    const load_warn = try url_mod.evaluateHostLoad(a, .{ .load_1m = 2.0, .logical_cores = 8 }, false);
    try t.expectEqual(checks.Status.warn, load_warn.status);

    const load_strict = try url_mod.evaluateHostLoad(a, .{ .load_1m = 2.0, .logical_cores = 8 }, true);
    try t.expectEqual(checks.Status.fail, load_strict.status);
}

test "doctor --url: healthy loopback server passes all 7 serving canary checks" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const srv = try LoopbackCanary.start(.healthy);
    defer srv.shutdown();
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});

    const rep = try url_mod.runCanaryWithLoad(a, io, .{
        .url = base_url,
        .timeout_s = 10,
    }, .{ .load_1m = 0.4, .logical_cores = 8 });
    try t.expectEqual(@as(u8, 0), rep.exit_code);
    try t.expectEqual(@as(u32, 7), rep.ok_count);
    try t.expectEqual(@as(u32, 0), rep.fail_count);
    try t.expect(!rep.stream_buffered);
    try t.expectEqual(@as(u64, 96), rep.prefix_cached_tokens);
    try t.expectEqualStrings("canary-model", rep.model);

    const json = try url_mod.renderJsonAlloc(a, rep);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    try t.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
}

test "doctor --url: catches stream_buffered SSE, unparsed tool markup, template leak, and >1% timing drift" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const cases = [_]struct { fault: CanaryFault, expect_id: []const u8 }{
        .{ .fault = .buffered_sse, .expect_id = "sse_stream_flush" },
        .{ .fault = .unparsed_tool, .expect_id = "tool_call_wire" },
        .{ .fault = .answer_in_thinking, .expect_id = "tool_call_wire" },
        .{ .fault = .leaked_template, .expect_id = "chat_template_replay" },
        .{ .fault = .timing_mismatch, .expect_id = "timing_consistency" },
    };
    for (cases) |c| {
        const srv = try LoopbackCanary.start(c.fault);
        defer srv.shutdown();
        const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});
        const rep = try url_mod.runCanaryWithLoad(a, io, .{
            .url = base_url,
            .timeout_s = 10,
        }, .{ .load_1m = 0.2, .logical_cores = 8 });
        try t.expectEqual(@as(u8, 1), rep.exit_code);
        if (c.fault == .buffered_sse) try t.expect(rep.stream_buffered);
        var saw_fail = false;
        for (rep.checks) |row| {
            if (std.mem.eql(u8, row.id, c.expect_id) and row.status == .fail) saw_fail = true;
        }
        try t.expect(saw_fail);
    }

    // Verify doctor.parseArgs validates --url and rejects malformed URLs.
    const parsed = doctor.parseArgs(&.{ "--url", "http://127.0.0.1:8080/", "--model", "demo", "--json" }).?;
    try t.expectEqualStrings("http://127.0.0.1:8080", parsed.url.?);
    try t.expectEqualStrings("demo", parsed.model.?);
    try t.expect(parsed.json);
    try t.expect(doctor.parseArgs(&.{ "--url", "ftp://bad" }) == null);
    try t.expect(doctor.parseArgs(&.{ "--url", "http://user:pass@127.0.0.1:8080" }) == null);
}

test "doctor --url: tool_call evaluator rejects empty {}, wrong values, wrong types, and bad envelope" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const bad_bodies = [_][]const u8{
        // Empty arguments object {} missing required tag and n.
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\"," ++
            "\"function\":{\"name\":\"echo_checksum\",\"arguments\":\"{}\"}}]}}]}",
        // Wrong tag value.
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\"," ++
            "\"function\":{\"name\":\"echo_checksum\"," ++
            "\"arguments\":\"{\\\"tag\\\":\\\"wrong\\\",\\\"n\\\":7}\"}}]}}]}",
        // Wrong type for n (string instead of integer).
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\"," ++
            "\"function\":{\"name\":\"echo_checksum\"," ++
            "\"arguments\":\"{\\\"tag\\\":\\\"tf-probe\\\",\\\"n\\\":\\\"7\\\"}\"}}]}}]}",
        // Wrong integer value for n.
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\"," ++
            "\"function\":{\"name\":\"echo_checksum\"," ++
            "\"arguments\":\"{\\\"tag\\\":\\\"tf-probe\\\",\\\"n\\\":8}\"}}]}}]}",
        // Missing envelope type='function'.
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\"," ++
            "\"function\":{\"name\":\"echo_checksum\"," ++
            "\"arguments\":\"{\\\"tag\\\":\\\"tf-probe\\\",\\\"n\\\":7}\"}}]}}]}",
    };
    for (bad_bodies) |body| {
        const res = try url_mod.evaluateToolWireBody(a, body);
        try t.expectEqual(checks.Status.fail, res.row.status);
    }

    const good_body =
        "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\"," ++
        "\"function\":{\"name\":\"echo_checksum\"," ++
        "\"arguments\":\"{\\\"tag\\\":\\\"tf-probe\\\",\\\"n\\\":7}\"}}]}}]}";
    const ok_res = try url_mod.evaluateToolWireBody(a, good_body);
    try t.expectEqual(checks.Status.ok, ok_res.row.status);
}
