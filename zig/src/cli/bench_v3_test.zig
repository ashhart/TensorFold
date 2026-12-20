//! Nullable decode observations, publication privacy and concurrency allocation-failure ownership.
const std = @import("std");
const bench = @import("bench.zig");
const types = bench.types;
const client = bench.client;
const suites = @import("bench_suites.zig");
const redact = @import("bench_redact.zig");
const t = std.testing;

const Mock = struct {
    reply: client.StreamReply,
    metadata: []const u8 = "fixture-model",
    failure: ?[]const u8 = null,
    raw_seen: bool = false,
    model_only: bool = false,
    fn transport(m: *Mock) client.Transport {
        return .{ .ctx = m, .probe_fn = probe, .chat_fn = chat };
    }
    fn probe(ptr: *anyopaque, _: std.mem.Allocator) types.TargetInfo {
        const m: *Mock = @ptrCast(@alignCast(ptr));
        if (m.model_only) return .{ .url = "http://localhost", .model = m.metadata };
        return .{ .url = m.metadata, .model = m.metadata, .version = m.metadata, .device = m.metadata };
    }
    fn chat(ptr: *anyopaque, _: std.mem.Allocator, req: client.ChatRequest) client.ChatOutcome {
        const m: *Mock = @ptrCast(@alignCast(ptr));
        m.raw_seen = std.mem.eql(u8, req.model, m.metadata);
        if (m.failure) |detail| return .{ .err = error.InvalidResponse, .detail = detail };
        return .{ .reply = m.reply };
    }
};

fn replyWithoutTiming(a: std.mem.Allocator, mode: usize) !client.StreamReply {
    var acc: client.sse.StreamAcc = .{ .a = a };
    const chunks = [_][]const u8{
        "{\"usage\":{\"completion_tokens\":2},\"tensorfold\":{\"token_ids\":[10,20]},\"choices\":[{\"message\":{\"content\":\"ab\"},\"finish_reason\":\"stop\"}]}",
        "{\"usage\":{\"completion_tokens\":2},\"tensorfold\":{\"token_ids\":[10,20]},\"choices\":[{\"delta\":{\"content\":\"ab\"},\"finish_reason\":\"stop\"}]}",
        "{\"usage\":{\"completion_tokens\":2},\"tensorfold\":{\"token_ids\":[10,20]},\"choices\":[{\"finish_reason\":\"stop\"}]}",
    };
    try acc.ingestChunk(chunks[mode], 200_000_000);
    return acc.finalize(0, 210_000_000);
}

test "bench V3 non-streamed, one-delivery SSE and token-ID-only responses preserve missing decode timing" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (0..3) |mode| {
        var mock: Mock = .{ .reply = try replyWithoutTiming(a, mode) };
        try t.expectEqual(@as(?f64, null), mock.reply.decode_span_ms);
        var errors: u32 = 0;
        const decoded = try suites.runDecode(a, .{ .suite = .decode }, mock.metadata, mock.transport(), "fixture", &errors);
        try t.expect(decoded.ok and errors == 0);
        try t.expect(decoded.decode_ms == null and decoded.decode_tok_s == null);
        try t.expect(decoded.itl_p50_ms == null and decoded.itl_p95_ms == null and decoded.itl_mean_ms == null);
        var out: std.Io.Writer.Allocating = .init(a);
        var err: std.Io.Writer.Allocating = .init(a);
        try t.expectEqual(@as(u8, 0), try bench.runWithSecrets(a, t.io, &out.writer, &err.writer, .{ .suite = .decode, .json = true }, mock.transport(), null, &.{}));
        const doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        const dec = doc.value.object.get("decode").?.object;
        for ([_][]const u8{ "decode_ms", "decode_tok_s", "itl_p50_ms", "itl_p95_ms", "itl_mean_ms" }) |key|
            try t.expect(dec.get(key).? == .null);
        try t.expect(doc.value.object.get("summary").?.object.get("overall").?.object.get("tps").? == .null);
    }
}

test "bench V3 server decode timing authorizes a rate but cannot manufacture latency percentiles" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2) };
    mock.reply.decode_span_ms = 10;
    mock.reply.server_decode_ms = 10;
    var errors: u32 = 0;
    const decoded = try suites.runDecode(a, .{ .suite = .decode }, mock.metadata, mock.transport(), "fixture", &errors);
    try t.expectEqual(@as(?f64, 200), decoded.decode_tok_s);
    try t.expect(decoded.itl_p50_ms == null and decoded.itl_p95_ms == null and decoded.itl_mean_ms == null);
}

test "bench V3 publication sanitizes local paths, URL credentials and unrelated credential fragments without active keys" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const user_path = try std.fs.path.join(a, &.{ "/", "Users", "fixture", "private", "model.gguf" });
    const user_prefix = try std.fs.path.join(a, &.{ "/", "Users", "fixture" });
    const source = try std.fmt.allocPrint(a, "{s} C:\\fixture\\private\\model.gguf /models/private-demo.gguf " ++
        "https://fixture-user:fixture-password@server.example/v1?token=fixture-query " ++
        "https://fixture-user:fixture-delim;secret@server.example/v1 ?unknown=fixture-unknown api_key=fixture-api token=fixture-token Authorization: Bearer fixture-authorization", .{user_path});
    const cleaned = try redact.text(a, source, &.{});
    for ([_][]const u8{ user_prefix, "C:\\fixture", "/models/", "fixture-password", "fixture-delim", "fixture-query", "fixture-unknown", "fixture-api", "fixture-token", "fixture-authorization" }) |private|
        try t.expect(std.mem.indexOf(u8, cleaned, private) == null);
    try t.expect(std.mem.indexOf(u8, cleaned, "https://server.example/v1") != null);
    const diagnostic = client.formatHttpErrorDetail(a, 403, source, &.{});
    for ([_][]const u8{ user_prefix, "fixture-password", "fixture-delim", "fixture-query", "fixture-unknown", "fixture-api", "fixture-token", "fixture-authorization" }) |private|
        try t.expect(std.mem.indexOf(u8, diagnostic, private) == null);
    var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = source, .failure = source };
    for ([_]Mode{ .json, .markdown, .terminal }) |format| {
        const published = try publication(a, &mock, &.{}, format);
        try t.expect(mock.raw_seen);
        for ([_][]const u8{ "fixture-password", "fixture-delim", "fixture-query", "fixture-unknown", "fixture-api", "fixture-token", "fixture-authorization", user_prefix, "C:\\fixture" }) |private|
            try t.expect(std.mem.indexOf(u8, published, private) == null);
    }
}

test "bench V3 active keys with apostrophes are scrubbed before command shell quoting and notes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const key = "fixture'key";
    var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = key };
    for ([_]Mode{ .json, .markdown, .terminal }) |format| {
        const published = try publication(a, &mock, &.{key}, format);
        try t.expect(mock.raw_seen);
        try t.expect(std.mem.indexOf(u8, published, key) == null);
        try t.expect(std.mem.indexOf(u8, published, "fixture'\\''key") == null);
    }
}

fn concurrencyOom(a: std.mem.Allocator) !void {
    const Transport = struct {
        fn probe(_: *anyopaque, _: std.mem.Allocator) types.TargetInfo {
            return .{ .url = "http://localhost" };
        }
        fn chat(_: *anyopaque, _: std.mem.Allocator, _: client.ChatRequest) client.ChatOutcome {
            return .{ .err = error.InvalidResponse, .detail = "fixture failure" };
        }
    };
    var errors: u32 = 0;
    const levels = try suites.runConcurrency(a, t.io, .{ .concurrency = &.{ 2, 3 } }, "m", .{ .ctx = undefined, .probe_fn = Transport.probe, .chat_fn = Transport.chat }, &errors);
    defer {
        for (levels) |level| if (level.first_error) |message| a.free(message);
        a.free(levels);
    }
    try t.expectEqual(@as(usize, 2), levels.len);
    try t.expectEqual(@as(u32, 5), errors);
}

test "bench V3 concurrency allocator failures unwind with every started worker joined and no leaks" {
    try t.checkAllAllocationFailures(t.allocator, concurrencyOom, .{});
}

const Mode = enum { json, markdown, terminal };
fn publication(a: std.mem.Allocator, mock: *Mock, secrets: []const []const u8, mode: Mode) ![]const u8 {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "receipt.md" });
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    _ = try bench.runWithSecrets(a, t.io, &out.writer, &err.writer, .{ .suite = .decode, .json = mode == .json, .markdown_path = if (mode == .markdown) path else null }, mock.transport(), null, secrets);
    return if (mode == .markdown) try tmp.dir.readFileAlloc(t.io, "receipt.md", a, .limited(1 << 20)) else out.written();
}

test "bench V3 review quoted local paths hide complete basenames in every publication format" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const inputs = [_][]const u8{
        "\"C:\\fixture\\private space\\sensitive-model.gguf\"",
        "\"/srv/fixture'confidential-model.gguf\"",
    };
    var private = false;
    for (inputs, 0..) |raw, variant| {
        var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = raw };
        for ([_]Mode{ .json, .markdown, .terminal }) |format| {
            const output = try publication(a, &mock, &.{}, format);
            const leaked = std.mem.indexOf(u8, output, "model.gguf") != null;
            std.debug.print("review path variant {d}, format {s}: basename leaked={any}\n", .{ variant, @tagName(format), leaked });
            private = private or leaked;
            try t.expect(mock.raw_seen);
        }
        const body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = raw } }, .{});
        const diagnostic = client.formatHttpErrorDetail(a, 403, body, &.{});
        const leaked = std.mem.indexOf(u8, diagnostic, "model.gguf") != null;
        std.debug.print("review path variant {d}, HTTP diagnostic: basename leaked={any}\n", .{ variant, leaked });
        private = private or leaked;
    }
    try t.expect(!private);
}

test "bench V3 review file write errors hide complete destination paths" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "fixture space/private-output.json");
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "fixture space", "private-output.json" });
    var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2) };
    var private = false;
    for ([_]bool{ false, true }) |markdown| {
        var out: std.Io.Writer.Allocating = .init(a);
        var err: std.Io.Writer.Allocating = .init(a);
        const code = try bench.runWithSecrets(a, t.io, &out.writer, &err.writer, .{
            .suite = .decode,
            .out_path = if (markdown) null else path,
            .markdown_path = if (markdown) path else null,
        }, mock.transport(), null, &.{});
        try t.expectEqual(@as(u8, 1), code);
        const leaked = std.mem.indexOf(u8, err.written(), "private-output.json") != null;
        std.debug.print("review file error markdown={any}: basename leaked={any}\n", .{ markdown, leaked });
        private = private or leaked;
    }
    try t.expect(!private);
}

test "bench V3 review actual renderers and concurrency preserve unavailable decode rates" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (0..3) |variant| {
        var mock: Mock = .{ .reply = try replyWithoutTiming(a, variant) };
        for ([_]Mode{ .json, .markdown, .terminal }) |format| {
            const output = try publication(a, &mock, &.{}, format);
            if (format == .json) {
                const doc = try std.json.parseFromSlice(std.json.Value, a, output, .{});
                const row = doc.value.object.get("results").?.array.items[0].object;
                const metrics = row.get("m").?.object;
                for ([_][]const u8{ "tps", "gap_p50", "gap_p95" }) |key| try t.expect(metrics.get(key).? == .null);
                try t.expect(row.get("same").? == .null and row.get("compared_by").? == .null);
            } else {
                try t.expect(std.mem.indexOf(u8, output, "unavailable") != null);
                try t.expect(std.mem.indexOf(u8, output, "2000000") == null);
            }
        }
    }
    const Positive = struct {
        fn probe(_: *anyopaque, _: std.mem.Allocator) types.TargetInfo {
            return .{ .url = "http://localhost", .model = "fixture" };
        }
        fn chat(_: *anyopaque, _: std.mem.Allocator, _: client.ChatRequest) client.ChatOutcome {
            return .{ .reply = .{ .completion_tokens = 2, .wall_ms = 10 } };
        }
    };
    var errors: u32 = 0;
    const levels = try suites.runConcurrency(a, t.io, .{ .concurrency = &.{2} }, "fixture", .{
        .ctx = undefined,
        .probe_fn = Positive.probe,
        .chat_fn = Positive.chat,
    }, &errors);
    try t.expectEqual(@as(u32, 0), errors);
    try t.expect(levels[0].aggregate_tok_s > 0);
    try t.expect(levels[0].per_stream_tok_s == null);
}

fn parsedPublication(a: std.mem.Allocator, mock: *Mock, mode: Mode, explicit_model: bool) ![]const u8 {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "receipt.md" });
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ "--suite", "decode" });
    if (explicit_model) try argv.appendSlice(a, &.{ "--model", mock.metadata });
    if (mode == .json) try argv.append(a, "--json");
    if (mode == .markdown) try argv.appendSlice(a, &.{ "--markdown", path });
    const opts = bench.parseArgs(a, argv.items) orelse return error.InvalidArguments;
    if (explicit_model) try t.expectEqualStrings(mock.metadata, opts.model.?);
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const code = try bench.runWithSecrets(a, t.io, &out.writer, &err.writer, opts, mock.transport(), null, &.{});
    try t.expectEqual(@as(u8, if (mock.failure != null) 1 else 0), code);
    try t.expect(mock.raw_seen);
    try t.expectEqual(@as(usize, 0), err.written().len);
    return if (mode == .markdown) try tmp.dir.readFileAlloc(t.io, "receipt.md", a, .limited(1 << 20)) else out.written();
}

test "bench V3 parsed argv paths with spaces and apostrophes hide every component in all publications and HTTP errors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const paths = [_][]const u8{
        "/srv/fixture space/private-model.gguf",
        "C:\\fixture\\private space\\private-model.gguf",
        "/srv/fixture'private-model.gguf",
    };
    var leaked = false;
    for (paths, 0..) |raw, variant| {
        const message = try std.fmt.allocPrint(a, "cannot open {s}; request refused", .{raw});
        const body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = message } }, .{});
        for ([_][]const u8{ message, body }) |error_body| {
            const diagnostic = client.formatHttpErrorDetail(a, 403, error_body, &.{});
            const unsafe = std.mem.indexOf(u8, diagnostic, "private-model.gguf") != null;
            std.debug.print("argv path {d}, HTTP diagnostic: basename leaked={any}\n", .{ variant, unsafe });
            leaked = leaked or unsafe;
            try t.expect(std.mem.indexOf(u8, diagnostic, "request refused") != null);
            var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = raw, .failure = diagnostic };
            for ([_]bool{ false, true }) |failure| {
                mock.failure = if (failure) diagnostic else null;
                for ([_]bool{ true, false }) |explicit_model| {
                    for ([_]Mode{ .json, .markdown, .terminal }) |mode| {
                        const output = try parsedPublication(a, &mock, mode, explicit_model);
                        const unsafe_output = std.mem.indexOf(u8, output, "private-model.gguf") != null;
                        std.debug.print("argv path {d}, {s}, explicit={any}, failure={any}: basename leaked={any}\n", .{
                            variant, @tagName(mode), explicit_model, failure, unsafe_output,
                        });
                        leaked = leaked or unsafe_output;
                        if (!unsafe_output) try t.expect(std.mem.indexOf(u8, output, "<local-path>") != null);
                        if (mode == .json and !unsafe_output) {
                            const doc = try std.json.parseFromSlice(std.json.Value, a, output, .{});
                            try t.expectEqualStrings("<local-path>", doc.value.object.get("target").?.object.get("model").?.string);
                            try t.expect(std.mem.indexOf(u8, doc.value.object.get("command").?.string, "--model '<local-path>'") != null);
                        }
                    }
                }
            }
        }
        const opts = bench.parseArgs(a, &.{ "--suite", "decode", "--model", raw }) orelse return error.InvalidArguments;
        const command = try bench.args_mod.formatReproducibleCommand(a, opts, opts.model.?);
        leaked = leaked or std.mem.indexOf(u8, command, "private-model.gguf") != null;
    }
    try t.expect(!leaked);
}

test "bench V3 parsed argv preserves public model IDs and transport while hiding semantic local path values" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const public_ids = [_][]const u8{
        "Qwen/Qwen3.8-27B", "meta-llama/Llama-3.3-70B-Instruct", "nemochonk-nano-95b", "gpt-oss-120b",
    };
    const paths = [_][]const u8{
        "/private-model.gguf",             "~/private-model.gguf",         "./private-model.gguf",        "../private-model.gguf",
        "\\\\fixture\\private-model.gguf", "D:/private-model.gguf",        "fixture\\private-model.gguf", "fixture/private space",
        "fixture/private'model",           "fixture/nested/private-model", "fixture/private-model.gguf",  "fixture/private-model.safetensors",
        "fixture/private-model.bin",
    };
    for ([_]bool{ true, false }) |explicit_model| {
        for ([_]Mode{ .json, .markdown, .terminal }) |mode| {
            for (public_ids) |id| {
                var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = id, .model_only = true };
                const output = try parsedPublication(a, &mock, mode, explicit_model);
                try t.expect(std.mem.indexOf(u8, output, id) != null);
                try t.expect(std.mem.indexOf(u8, output, "<local-path>") == null);
            }
            for (paths) |raw| {
                var mock: Mock = .{ .reply = try replyWithoutTiming(a, 2), .metadata = raw, .model_only = true };
                const output = try parsedPublication(a, &mock, mode, explicit_model);
                try t.expect(std.mem.indexOf(u8, output, "private-model") == null);
                if (mode == .json) {
                    const doc = try std.json.parseFromSlice(std.json.Value, a, output, .{});
                    try t.expectEqualStrings("<local-path>", doc.value.object.get("target").?.object.get("model").?.string);
                }
            }
        }
    }
}

test "bench V3 HTTP paths span internal spaces and apostrophes while preserving structural delimiters and context" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const paths = [_][]const u8{
        "/srv/fixture space/private-model.gguf",  "C:\\fixture\\private space\\private-model.gguf",
        "/srv/fixture'private-model.gguf",        "/srv/fixture private folder/private-model.gguf",
        "/srv/fixture private-model.gguf",        "/srv/fixture.gguf space/private-model.gguf",
        "/srv/fixture private-model.safetensors", "/srv/fixture private-model.bin",
    };
    for (paths) |path| {
        for ([_][]const u8{ "\n", "\r", "\"", "`", ";", ",", ")", "]", "}", "" }) |delimiter| {
            const message = try std.fmt.allocPrint(a, "cannot open {s}{s} request refused", .{ path, delimiter });
            const body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = message } }, .{});
            const diagnostic = client.formatHttpErrorDetail(a, 403, body, &.{});
            try t.expect(std.mem.indexOf(u8, diagnostic, "private-model") == null);
            try t.expect(std.mem.indexOf(u8, diagnostic, "fixture") == null);
            try t.expect(std.mem.indexOf(u8, diagnostic, "request refused") != null);
            try t.expect(std.mem.indexOf(u8, diagnostic, delimiter) != null);
        }
    }
}
