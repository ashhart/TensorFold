//! Canonical evidence and honest, redacted benchmark receipt regressions without sockets.
const std = @import("std");
const bench = @import("bench.zig");
const client = bench.client;
const types = bench.types;
const t = std.testing;

const Mock = struct {
    kind: types.TokenEvidence = .token_ids,
    count: u64 = 2,
    ids: []const u32 = &.{ 10, 20 },
    prompt: u64 = 0,
    secret: []const u8 = "fixture-secret-value",
    fn transport(m: *Mock) client.Transport {
        return .{ .ctx = m, .probe_fn = probe, .chat_fn = chat };
    }
    fn probe(p: *anyopaque, _: std.mem.Allocator) types.TargetInfo {
        const m: *Mock = @ptrCast(@alignCast(p));
        return .{
            .url = "http://localhost:8080",
            .model = m.secret,
            .version = m.secret,
            .backend = m.secret,
            .device = m.secret,
            .revision = m.secret,
            .quantization = m.secret,
            .cpu_model = m.secret,
            .gpu_name = m.secret,
            .system_memory_bytes = 12345678,
            .peak_memory_bytes = 256,
        };
    }
    fn chat(p: *anyopaque, _: std.mem.Allocator, _: client.ChatRequest) client.ChatOutcome {
        const m: *Mock = @ptrCast(@alignCast(p));
        return .{ .reply = .{
            .content = "reply",
            .token_ids = m.ids,
            .token_sha256 = types.tokenIdsSha256Hex(m.ids),
            .content_sha256 = types.sha256Hex("reply"),
            .token_evidence = m.kind,
            .prompt_tokens = m.prompt,
            .completion_tokens = m.count,
            .server_prefill_ms = 4,
            .ttft_ms = 5,
            .decode_span_ms = 10,
            .wall_ms = 15,
            .drafts_enabled = true,
            .spec_drafted = 2,
            .spec_accepted = 2,
        } };
    }
};

test "bench V2 rejects empty, unfinished and incomplete ID streams" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sse = client.sse;
    var empty: sse.StreamAcc = .{ .a = a };
    try t.expectError(error.InvalidResponse, empty.finalize(0, 10));
    var partial: sse.StreamAcc = .{ .a = a };
    try partial.ingestChunk("{\"usage\":{\"completion_tokens\":3},\"tensorfold\":{\"token_ids\":[10]},\"choices\":[{\"finish_reason\":\"stop\"}]}", 1);
    try t.expectError(error.InvalidResponse, partial.finalize(0, 10));
    var unfinished: sse.StreamAcc = .{ .a = a };
    try unfinished.ingestChunk("{\"usage\":{\"completion_tokens\":1},\"tensorfold\":{\"token_ids\":[10]}}", 1);
    try t.expectError(error.InvalidResponse, unfinished.finalize(0, 10));
    var complete: sse.StreamAcc = .{ .a = a };
    try complete.ingestChunk("{\"usage\":{\"completion_tokens\":2},\"tensorfold\":{\"token_ids\":[10,20]},\"choices\":[{\"finish_reason\":\"stop\"}]}", 1);
    const reply = try complete.finalize(0, 10);
    try t.expectEqualSlices(u32, &.{ 10, 20 }, reply.token_ids);
    try t.expectEqual(@as(u64, 2), reply.completion_tokens);
}

test "bench V2 parity refuses content-only, empty and partial evidence in exactness and cache suites" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const invalid = [_]Mock{
        .{ .kind = .content_only },
        .{ .count = 0, .ids = &.{} },
        .{ .count = 3 },
    };
    for (invalid) |item| {
        var m = item;
        var errors: u32 = 0;
        var notes: std.ArrayList([]const u8) = .empty;
        const exact = try bench.suites.runExactness(a, .{}, "fixture", m.transport(), m.transport(), &errors, &notes);
        try t.expect(!exact.exact);
        try t.expect(exact.checks_failed > 0);
        const cache = try bench.suites.runCache(a, .{}, "fixture", m.transport(), "nonce", &errors, &notes);
        try t.expect(!cache.token_parity);
    }
    for ([_]types.TokenEvidence{ .token_ids, .canonical_hash }) |kind| {
        var valid: Mock = .{ .kind = kind };
        var errors: u32 = 0;
        var notes: std.ArrayList([]const u8) = .empty;
        const exact = try bench.suites.runExactness(a, .{}, "fixture", valid.transport(), valid.transport(), &errors, &notes);
        try t.expect(exact.exact);
        try t.expectEqual(@as(u32, 0), errors);
    }
}

test "bench V2 missing prompt usage and measured memory remain distinct in JSON and Web receipts" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m: Mock = .{};
    var out = std.Io.Writer.Allocating.init(a);
    var err = std.Io.Writer.Allocating.init(a);
    const code = try bench.runWithTransports(a, t.io, &out.writer, &err.writer, .{
        .suite = .standard,
        .prompt_tokens = &.{64},
        .concurrency = &.{1},
        .json = true,
    }, m.transport(), null);
    try t.expectEqual(@as(u8, 0), code);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const root = parsed.value.object;
    const prefill = root.get("prefill").?.array.items[0].object;
    try t.expect(prefill.get("prompt_tokens").? == .null);
    try t.expect(prefill.get("uncached_prompt_tokens").? == .null);
    try t.expect(prefill.get("prefill_tok_s").? == .null);
    const memory = root.get("memory").?.object;
    try t.expectEqual(@as(i64, 256), memory.get("engine_peak_bytes").?.integer);
    try t.expect(memory.get("system_peak_bytes").? == .null);
    try t.expect(memory.get("samples").? == .null);
    const decode = root.get("results").?.array.items[0].object;
    try t.expect(decode.get("same").? == .null);
    try t.expect(decode.get("compared_by").? == .null);
}

test "bench V2 focused decode exposes no parity result and redacts metadata in every renderer" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "receipt.md" });
    var m: Mock = .{};
    for ([_]bool{ false, true }) |json| {
        var out = std.Io.Writer.Allocating.init(a);
        var err = std.Io.Writer.Allocating.init(a);
        const opts: bench.Options = .{ .suite = .decode, .json = json, .markdown_path = path };
        const code = if (comptime @hasDecl(bench, "runWithSecrets"))
            try bench.runWithSecrets(a, t.io, &out.writer, &err.writer, opts, m.transport(), null, &.{m.secret})
        else
            try bench.runWithTransports(a, t.io, &out.writer, &err.writer, opts, m.transport(), null);
        try t.expectEqual(@as(u8, 0), code);
        try t.expect(std.mem.indexOf(u8, out.written(), m.secret) == null);
        const md = try std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 20));
        try t.expect(std.mem.indexOf(u8, md, m.secret) == null);
        if (json) {
            const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
            try t.expect(parsed.value.object.get("exact").? == .null);
            const row = parsed.value.object.get("results").?.array.items[0].object;
            try t.expect(row.get("same").? == .null and row.get("compared_by").? == .null);
        }
    }
}

test "bench V2 reproducible cache command quotes shell arguments and retains timeout and workload size" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const command = try bench.args_mod.formatReproducibleCommand(a, .{
        .url = "http://localhost:8080/a&b",
        .compare_url = "https://server.example/a;b",
        .suite = .cache,
        .timeout_s = 17,
        .prompt_tokens = &.{128},
    }, "model 'quoted' $(literal)");
    try t.expect(std.mem.indexOf(u8, command, "--url 'http://localhost:8080/a&b'") != null);
    try t.expect(std.mem.indexOf(u8, command, "--compare-url 'https://server.example/a;b'") != null);
    try t.expect(std.mem.indexOf(u8, command, "--model 'model '\\''quoted'\\'' $(literal)'") != null);
    try t.expect(std.mem.indexOf(u8, command, "--timeout 17") != null);
    try t.expect(std.mem.indexOf(u8, command, "--prompt-tokens 128") != null);
}
