//! `tensorfold verify` coverage: equal replies PASS only when the checked mode provably ran, else FAIL/UNPROVEN.

const std = @import("std");
const verify = @import("verify.zig");
const seal = verify.seal;
const client = verify.client;
const coverage = verify.coverage;
const t = std.testing;
const Allocator = std.mem.Allocator;

const Fault = enum { none, warm_on_warm, zero_cache, early_stop, zero_accept, serial, token_mismatch };

/// An in-process server: every reply full-length and equal, each fault taking away one kind of evidence.
const Matrix = struct {
    fault: Fault = .none,

    fn responder(self: *Matrix) client.Responder {
        return .{ .ctx = self, .call_fn = call };
    }

    fn call(ctx: *anyopaque, a: Allocator, req: client.Request) client.CallError!seal.Reply {
        const self: *Matrix = @ptrCast(@alignCast(ctx));
        const n: usize = if (self.fault == .early_stop) 1 else req.max_tokens;
        const ids = try a.alloc(u32, n);
        for (ids, 0..) |*id, i| id.* = @intCast(40 + i);
        if (self.fault == .token_mismatch and std.mem.eql(u8, req.check_tag, "repeat_2")) ids[n - 1] = 7;
        const tag = req.check_tag;
        const fresh = std.mem.eql(u8, tag, "resumed_fresh");
        const warm = std.mem.eql(u8, tag, "resumed_warm");
        const cached: u64 = switch (self.fault) {
            .warm_on_warm => if (fresh or warm) 16 else 0,
            .zero_cache => 0,
            else => if (warm) 16 else 0,
        };
        const lane: u64 = req.lane_index;
        const batched = std.mem.eql(u8, tag, "concurrent_batch");
        // serial lanes decode 100ns each, one after another; batched lanes share one 100ns window
        const start: u64 = if (self.fault == .serial) lane * 100 else 0;
        const drafted = req.draft == true;
        return .{
            .token_evidence = .token_ids,
            .token_ids = ids,
            .token_sha256 = seal.tokenIdsSha256Hex(ids),
            .content = "same",
            .content_sha256 = seal.sha256Hex("same"),
            .completion_tokens = n,
            .cached_tokens = cached,
            .finish_reason = if (self.fault == .early_stop) "stop" else "length",
            .drafts_enabled = drafted,
            .drafted_tokens = if (drafted) n else 0,
            .accepted_tokens = if (!drafted or self.fault == .zero_accept) 0 else n,
            .decode_ns = if (batched) 100 else null,
            .sent_ns = if (batched) start else null,
            .received_ns = if (batched) start + 100 else null,
        };
    }
};

const Case = struct { fault: Fault, verdict: []const u8, rc: u8, check: seal.CheckName, says: []const u8 };

const cases = [_]Case{
    .{ .fault = .none, .verdict = "PASS", .rc = 0, .check = .repeat_deterministic, .says = "" },
    .{ .fault = .warm_on_warm, .verdict = "UNPROVEN", .rc = 3, .check = .resumed_equals_fresh, .says = "fresh run read 16" },
    .{ .fault = .zero_cache, .verdict = "UNPROVEN", .rc = 3, .check = .resumed_equals_fresh, .says = "resumed run read 0" },
    .{ .fault = .early_stop, .verdict = "FAIL", .rc = 1, .check = .repeat_deterministic, .says = "ran 1 of 64 tokens" },
    .{ .fault = .zero_accept, .verdict = "UNPROVEN", .rc = 3, .check = .drafted_equals_plain, .says = "0 of 64 drafted" },
    .{ .fault = .serial, .verdict = "UNPROVEN", .rc = 3, .check = .concurrent_equals_solo, .says = "fit end to end" },
    .{ .fault = .token_mismatch, .verdict = "FAIL", .rc = 1, .check = .repeat_deterministic, .says = "token IDs diverged" },
};

fn checkOf(r: seal.SealReceipt, name: seal.CheckName) seal.CheckResult {
    for (r.checks) |c| if (c.name == name) return c;
    unreachable;
}

test "verify coverage: the seven matrix conditions give PASS, UNPROVEN or FAIL, and each seal verifies" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const opts: verify.Options = .{ .model = "m", .max_tokens = 64, .concurrency = 4, .salt_nonce = "n1" };
    for (cases) |case| {
        var m: Matrix = .{ .fault = case.fault };
        const r = try verify.runSuite(a, opts, m.responder(), null);
        try t.expectEqualStrings(case.verdict, r.verdict);
        const c = checkOf(r, case.check);
        try t.expectEqual(case.rc == 0, c.passed);
        if (case.says.len > 0) {
            const text = if (c.unproven) |u| u else c.diff.?.detail;
            try t.expect(std.mem.indexOf(u8, text, case.says) != null);
        }
        if (case.rc == 3) {
            try t.expect(c.diff == null and c.unproven != null);
            try t.expectEqual(@as(u32, 3), r.checks_passed);
            try t.expectEqual(@as(u32, 0), r.checks_failed);
        }
        const verified = try seal.verifySealJson(a, try seal.encodeJsonAlloc(a, r));
        try t.expectEqual(seal.VerifySealStatus.valid, verified.status);

        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        try t.expectEqual(case.rc, try verify.runWithResponders(a, t.io, &out.writer, &err_w.writer, opts, m.responder(), null));
    }
}

test "verify coverage: the control records accepted drafts, both cache counts and the shared decode bound" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m: Matrix = .{};
    const r = try verify.runSuite(a, .{ .model = "m", .max_tokens = 8, .concurrency = 4 }, m.responder(), null);
    try t.expectEqualStrings("PASS", r.verdict);
    try t.expectEqual(@as(?u64, 8), checkOf(r, .drafted_equals_plain).accepted_tokens);
    try t.expectEqual(@as(?u64, 8), checkOf(r, .drafted_equals_plain).drafted_tokens);
    try t.expectEqual(@as(?u64, 0), checkOf(r, .resumed_equals_fresh).fresh_cached_tokens);
    try t.expectEqual(@as(?u64, 16), checkOf(r, .resumed_equals_fresh).cached_tokens);
    // four 100ns decodes inside one 100ns span overlap by at least 300ns
    try t.expectEqual(@as(?u64, 300), checkOf(r, .concurrent_equals_solo).overlap_ns);
}

test "verify coverage: an UNPROVEN seal cannot be relabelled PASS, and coverage fields are bound" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m: Matrix = .{ .fault = .zero_accept };
    const r = try verify.runSuite(a, .{ .model = "m", .max_tokens = 4, .concurrency = 2 }, m.responder(), null);
    try t.expectEqualStrings("UNPROVEN", r.verdict);
    var forged = r;
    forged.verdict = "PASS";
    forged.seal_sha256 = seal.computeSealSha256(forged);
    const res = try seal.verifySealJson(a, try seal.encodeJsonAlloc(a, forged));
    try t.expectEqual(seal.VerifySealStatus.verdict_inconsistent, res.status);

    const text = try seal.encodeJsonAlloc(a, r);
    const edited = try std.mem.replaceOwned(u8, a, text, "\"accepted_tokens\": 0", "\"accepted_tokens\": 1");
    try t.expect(!std.mem.eql(u8, text, edited));
    try t.expectEqual(seal.VerifySealStatus.seal_mismatch, (try seal.verifySealJson(a, edited)).status);
}

fn reply(n: u64, finish: ?[]const u8) seal.Reply {
    return .{
        .token_evidence = .canonical_hash,
        .token_sha256 = @splat('a'),
        .content_sha256 = @splat('b'),
        .completion_tokens = n,
        .finish_reason = finish,
    };
}

test "verify coverage: a fixed budget needs every token and finish_reason length" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect(try coverage.requireBudget(a, reply(64, "length"), 64, null) == null);
    for ([_]seal.Reply{ reply(1, "stop"), reply(63, "length"), reply(64, "stop"), reply(64, null) }) |r| {
        const d = (try coverage.requireBudget(a, r, 64, 2)).?;
        try t.expectEqual(seal.DiffKind.incomplete_reply, d.kind);
        try t.expectEqual(@as(?u32, 2), d.lane_index);
        try t.expectEqual(@as(usize, 64), d.expected_len);
    }
    const odd = (try coverage.requireBudget(a, reply(3, "\x1b[2J"), 4, null)).?;
    try t.expect(std.mem.indexOf(u8, odd.detail, "(unprintable)") != null);
}

test "verify coverage: cache, draft and overlap gaps name the missing evidence" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cold = reply(4, "length");
    var warm = reply(4, "length");
    try t.expect(try coverage.cacheGap(a, cold, warm) != null);
    cold.cached_tokens = 0;
    try t.expect(try coverage.cacheGap(a, cold, warm) != null);
    warm.cached_tokens = 0;
    try t.expect(try coverage.cacheGap(a, cold, warm) != null);
    warm.cached_tokens = 12;
    try t.expect(try coverage.cacheGap(a, cold, warm) == null);
    cold.cached_tokens = 12;
    try t.expect(try coverage.cacheGap(a, cold, warm) != null);

    var drafted = reply(4, "length");
    drafted.drafted_tokens = 4;
    try t.expect(try coverage.draftGap(a, drafted) != null);
    drafted.accepted_tokens = 0;
    try t.expect(try coverage.draftGap(a, drafted) != null);
    drafted.accepted_tokens = 1;
    try t.expect(try coverage.draftGap(a, drafted) == null);
    drafted.accepted_tokens = 5;
    drafted.drafts_enabled = true;
    const plain = reply(4, "length");
    const over = seal.requireDraftEvidence(plain, drafted).?;
    try t.expectEqualStrings("speculative.accepted exceeds speculative.drafted", over.detail);

    var lanes: [3]seal.Reply = @splat(reply(4, "length"));
    try t.expect(coverage.overlap(&lanes).gap != null);
    for (&lanes, 0..) |*l, i| {
        l.sent_ns = i * 10;
        l.received_ns = 200 + i * 10;
        l.decode_ns = 150;
    }
    try t.expectEqual(@as(?u64, 450 - 220), coverage.overlap(&lanes).ns);
    // back to back: each 150ns decode in its own 150ns window, so nothing need overlap
    for (&lanes, 0..) |*l, i| {
        l.sent_ns = i * 150;
        l.received_ns = (i + 1) * 150;
    }
    try t.expect(coverage.overlap(&lanes).ns == null);
    lanes[1].decode_ns = 151;
    try t.expect(std.mem.indexOf(u8, coverage.overlap(&lanes).gap.?, "outlasts its own exchange") != null);
}

const ids_4 = "\"token_ids\":[11,22,33,44]";

fn withAlt(a: Allocator, alt: []const u8) ![]const u8 {
    const row = try std.fmt.allocPrint(a, "{{\"token\":\"x\",\"logprob\":-0.25,\"bytes\":[120],\"top_logprobs\":[{s}]}}", .{alt});
    const rows = try std.mem.join(a, ",", &.{ row, row, row, row });
    return std.fmt.allocPrint(
        a,
        "{{\"choices\":[{{\"message\":{{\"content\":\"xxxx\"}},\"finish_reason\":\"length\",\"logprobs\":" ++
            "{{\"content\":[{s}]}}}}],\"tensorfold\":{{{s}}},\"usage\":{{\"completion_tokens\":4}}}}",
        .{ rows, ids_4 },
    );
}

fn digestOf(a: Allocator, alt: []const u8) !seal.Reply {
    return client.parseCompletionResponse(a, try withAlt(a, alt), .{ .logprobs = true, .top_logprobs = 5 });
}

test "verify coverage: logprob alternatives compare by raw bytes, token ID and rank, not display text" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c2 = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"bytes\":[194]}");
    const c3 = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"bytes\":[195]}");
    try t.expect(!std.mem.eql(u8, &c2.logit_sha256.?, &c3.logit_sha256.?));
    try t.expectEqual(@as(u64, 0), c2.logprob_unverified);
    try t.expectEqualStrings("length", c2.finish_reason.?);
    const c2_again = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"bytes\":[194]}");
    try t.expectEqualStrings(&c2.logit_sha256.?, &c2_again.logit_sha256.?);

    const id7 = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"token_id\":7}");
    const id8 = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"token_id\":8}");
    try t.expect(!std.mem.eql(u8, &id7.logit_sha256.?, &id8.logit_sha256.?));
    try t.expectEqual(@as(u64, 0), id7.logprob_unverified);

    // text alone cannot tell the two apart: they match, and every one of the four is marked unverified
    const bare = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5}");
    const bare_null = try digestOf(a, "{\"token\":\"\\ufffd\",\"logprob\":-1.5,\"bytes\":null}");
    try t.expectEqual(@as(u64, 4), bare.logprob_unverified);
    try t.expectEqualStrings(&bare.logit_sha256.?, &bare_null.logit_sha256.?);
    try t.expect(!std.mem.eql(u8, &bare.logit_sha256.?, &c2.logit_sha256.?));

    // the same entries in a swapped order hold different ranks
    const ab = try digestOf(a, "{\"token\":\"a\",\"logprob\":-1,\"bytes\":[97]},{\"token\":\"b\",\"logprob\":-1,\"bytes\":[98]}");
    const ba = try digestOf(a, "{\"token\":\"b\",\"logprob\":-1,\"bytes\":[98]},{\"token\":\"a\",\"logprob\":-1,\"bytes\":[97]}");
    try t.expect(!std.mem.eql(u8, &ab.logit_sha256.?, &ba.logit_sha256.?));

    for ([_][]const u8{
        "{\"token\":\"x\",\"logprob\":-1,\"bytes\":[256]}",
        "{\"token\":\"x\",\"logprob\":-1,\"bytes\":[-1]}",
        "{\"token\":\"x\",\"logprob\":-1,\"bytes\":\"x\"}",
        "{\"token\":\"x\",\"logprob\":-1,\"token_id\":-3}",
        "{\"token\":\"x\",\"logprob\":-1,\"token_id\":\"7\"}",
    }) |bad| try t.expectError(error.MissingLogprobEvidence, digestOf(a, bad));
}

test "verify coverage: the wire parser reads finish_reason, accepted drafts, decode seconds and cached counts" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const full = "{\"choices\":[{\"message\":{\"content\":\"x\"},\"finish_reason\":\"length\"}]," ++
        "\"tensorfold\":{" ++ ids_4 ++ ",\"seconds\":0.25},\"speculative\":{\"drafted\":4,\"accepted\":3}," ++
        "\"usage\":{\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":9}}}";
    const r = try client.parseCompletionResponse(a, full, .{});
    try t.expectEqualStrings("length", r.finish_reason.?);
    try t.expectEqual(@as(?u64, 3), r.accepted_tokens);
    try t.expectEqual(@as(?u64, 250 * std.time.ns_per_ms), r.decode_ns);
    try t.expectEqual(@as(?u64, 9), r.cached_tokens);

    const bare = "{\"choices\":[{\"message\":{\"content\":\"x\"}}],\"tensorfold\":{" ++ ids_4 ++ ",\"seconds\":-1}}";
    const b = try client.parseCompletionResponse(a, bare, .{});
    try t.expect(b.finish_reason == null and b.accepted_tokens == null and b.decode_ns == null);
    try t.expect(b.cached_tokens == null);

    for ([_][]const u8{
        "{\"choices\":[{\"message\":{\"content\":\"x\"},\"finish_reason\":7}],\"tensorfold\":{" ++ ids_4 ++ "}}",
        "{\"choices\":[{\"message\":{\"content\":\"x\"}}],\"tensorfold\":{" ++ ids_4 ++
            "},\"speculative\":{\"accepted\":-1}}",
        "{\"choices\":[{\"message\":{\"content\":\"x\"}}],\"tensorfold\":{" ++ ids_4 ++
            "},\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":\"9\"}}}",
    }) |bad| try t.expectError(error.InvalidResponse, client.parseCompletionResponse(a, bad, .{}));
}
