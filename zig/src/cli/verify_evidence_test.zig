//! `tensorfold verify` refuses replies without token or requested logprob evidence, and bounds every request in time.

const std = @import("std");
const verify = @import("verify.zig");
const seal = verify.seal;
const client = verify.client;
const Allocator = std.mem.Allocator;
const t = std.testing;

const ids_4 = "\"token_ids\":[11,22,33,44]";
const usage_4 = "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":4}";
const message = "{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"exact reply\"}";

fn body(a: Allocator, choice_tail: []const u8, tf: []const u8, usage: []const u8) ![]const u8 {
    const sep = if (usage.len > 0) "," else "";
    const shape = "{{\"choices\":[{s}{s}}}],\"tensorfold\":{{{s}}}{s}{s}}}";
    return std.fmt.allocPrint(a, shape, .{ message, choice_tail, tf, sep, usage });
}

fn parse(a: Allocator, text: []const u8, want: client.Want) client.CallError!seal.Reply {
    return client.parseCompletionResponse(a, text, want);
}

test "verify evidence: content, short fingerprints and partial IDs never stand in for the token stream" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const full = seal.tokenIdsSha256Hex(&.{ 11, 22, 33, 44 });
    const plain: client.Want = .{};

    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", "", usage_4), plain));
    const short = try std.fmt.allocPrint(a, "\"token_sha\":\"{s}\"", .{full[0..12]});
    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", short, usage_4), plain));
    const whole_short = try std.fmt.allocPrint(a, "\"token_sha\":\"{s}\"", .{&full});
    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", whole_short, usage_4), plain));

    const digest_only = try std.fmt.allocPrint(a, "\"token_sha256\":\"{s}\"", .{&full});
    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", digest_only, ""), plain));
    const by_digest = try parse(a, try body(a, "", digest_only, usage_4), plain);
    try t.expectEqual(seal.TokenEvidence.canonical_hash, by_digest.token_evidence);
    try t.expectEqualStrings(&full, &by_digest.token_sha256);
    try t.expectEqual(@as(u64, 4), by_digest.completion_tokens);

    const ids_3 = "\"token_ids\":[11,22,33]";
    try t.expectError(error.TokenCountMismatch, parse(a, try body(a, "", ids_3, usage_4), plain));
    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", "\"token_ids\":[]", usage_4), plain));
    const other = seal.tokenIdsSha256Hex(&.{ 11, 22 });
    const wrong = try std.fmt.allocPrint(a, "{s},\"token_sha256\":\"{s}\"", .{ ids_4, &other });
    try t.expectError(error.TokenShaMismatch, parse(a, try body(a, "", wrong, usage_4), plain));
    const upper_hex: [64]u8 = @splat('A');
    const upper = try std.fmt.allocPrint(a, "{s},\"token_sha256\":\"{s}\"", .{ ids_4, &upper_hex });
    try t.expectError(error.InvalidResponse, parse(a, try body(a, "", upper, usage_4), plain));

    const by_ids = try parse(a, try body(a, "", ids_4, usage_4), plain);
    try t.expectEqual(seal.TokenEvidence.token_ids, by_ids.token_evidence);
    try t.expectEqualStrings(&full, &by_ids.token_sha256);
    try t.expectEqual(@as(?[64]u8, null), by_ids.logit_sha256);
}

const no_ids = "\"token_ids\":[]";
const usage_0 = "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":0}";
const empty_rows = ",\"logprobs\":{\"content\":[]}";

test "verify evidence: nonempty content with no token ids and a zero or absent count is no evidence" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const asked: client.Want = .{ .logprobs = true, .top_logprobs = 5 };
    for ([_][]const u8{ usage_0, "" }) |usage| {
        try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", no_ids, usage), .{}));
        try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, empty_rows, no_ids, usage), asked));
    }
    // a hash of the empty stream with a zero count is no evidence either
    const empty_sha = seal.tokenIdsSha256Hex(&.{});
    const empty_digest = try std.fmt.allocPrint(a, "\"token_sha256\":\"{s}\"", .{&empty_sha});
    try t.expectError(error.MissingTokenEvidence, parse(a, try body(a, "", empty_digest, usage_0), .{}));
    // full token ids with no logprob rows at all fail the requested logprobs
    try t.expectError(error.MissingLogprobEvidence, parse(a, try body(a, empty_rows, ids_4, usage_4), asked));
}

test "verify evidence: an explicit count must match the ids; an absent one takes their length" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectError(error.TokenCountMismatch, parse(a, try body(a, "", ids_4, usage_0), .{}));
    const usage_5 = "\"usage\":{\"completion_tokens\":5}";
    try t.expectError(error.TokenCountMismatch, parse(a, try body(a, "", ids_4, usage_5), .{}));
    for ([_][]const u8{ "", "\"usage\":{\"prompt_tokens\":8}", "\"usage\":{\"completion_tokens\":null}" }) |usage| {
        const r = try parse(a, try body(a, "", ids_4, usage), .{});
        try t.expectEqual(@as(u64, 4), r.completion_tokens);
    }
    for ([_][]const u8{ "\"usage\":{\"completion_tokens\":-4}", "\"usage\":{\"completion_tokens\":\"4\"}" }) |usage| {
        try t.expectError(error.InvalidResponse, parse(a, try body(a, "", ids_4, usage), .{}));
    }
}

fn hashOnly(sha: [64]u8, count: u64) seal.Reply {
    return .{
        .token_evidence = .canonical_hash,
        .token_sha256 = sha,
        .content = "same",
        .content_sha256 = seal.sha256Hex("same"),
        .completion_tokens = count,
    };
}

test "verify evidence: equal hashes with unequal counts, or equal text without tokens, never compare equal" {
    const sha = seal.tokenIdsSha256Hex(&.{ 1, 2, 3, 4 });
    try t.expect(seal.compareReplies(hashOnly(sha, 4), hashOnly(sha, 4), null).diff == null);
    const counts = seal.compareReplies(hashOnly(sha, 4), hashOnly(sha, 5), 2).diff.?;
    try t.expectEqual(seal.DiffKind.token_count_mismatch, counts.kind);
    try t.expectEqual(@as(usize, 4), counts.expected_len);
    try t.expectEqual(@as(usize, 5), counts.actual_len);
    const ids = [_]u32{ 1, 2, 3, 4 };
    var by_ids = hashOnly(sha, 4);
    by_ids.token_evidence = .token_ids;
    by_ids.token_ids = &ids;
    const short = seal.compareReplies(by_ids, hashOnly(sha, 3), null).diff.?;
    try t.expectEqual(seal.DiffKind.token_count_mismatch, short.kind);
    var bare = hashOnly(seal.tokenIdsSha256Hex(&.{}), 0);
    bare.token_evidence = .token_ids;
    try t.expectEqual(seal.DiffKind.empty_reply, seal.compareReplies(bare, bare, null).diff.?.kind);
    try t.expectEqual(seal.DiffKind.missing_evidence, seal.requireEvidence(bare, bare, false, null).?.kind);
    const zero = seal.requireEvidence(hashOnly(sha, 0), by_ids, false, null).?;
    try t.expectEqual(seal.DiffKind.missing_evidence, zero.kind);
}

fn row(a: Allocator, logprob: []const u8, alts: usize) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.print("{{\"token\":\"x\",\"logprob\":{s},\"top_logprobs\":[", .{logprob});
    for (0..alts) |i| {
        try out.writer.print("{s}{{\"token\":\"x\",\"logprob\":{s}}}", .{ if (i > 0) "," else "", logprob });
    }
    try out.writer.writeAll("]}");
    return out.written();
}

fn withRows(a: Allocator, rows: []const []const u8) ![]const u8 {
    const joined = try std.mem.join(a, ",", rows);
    const tail = try std.fmt.allocPrint(a, ",\"logprobs\":{{\"content\":[{s}]}}", .{joined});
    return body(a, tail, ids_4, usage_4);
}

test "verify evidence: requested logprobs need one well-formed row per token, in a digest that keeps every bit" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want: client.Want = .{ .logprobs = true, .top_logprobs = 5 };
    const r = try row(a, "-0.125", 5);

    try t.expectError(error.MissingLogprobEvidence, parse(a, try body(a, "", ids_4, usage_4), want));
    try t.expectError(error.MissingLogprobEvidence, parse(a, try body(a, ",\"logprobs\":null", ids_4, usage_4), want));
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{r}), want));
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{ r, r, r, r, r }), want));
    const no_logprob = try row(a, "null", 5);
    const six_alts = try row(a, "-0.125", 6);
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{ r, r, r, no_logprob }), want));
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{ r, r, r, six_alts }), want));
    const no_alts = "{\"token\":\"x\",\"logprob\":-0.125}";
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{ r, r, no_alts, r }), want));
    try t.expectError(error.MissingLogprobEvidence, parse(a, try withRows(a, &.{ r, r, "7", r }), want));

    const whole = try parse(a, try withRows(a, &.{ r, r, r, r }), want);
    const fewer_alts = try parse(a, try withRows(a, &.{ r, r, r, try row(a, "-0.125", 0) }), want);
    const one_ulp = try parse(a, try withRows(a, &.{ r, r, r, try row(a, "-0.12500000000000003", 5) }), want);
    try t.expect(whole.logit_sha256 != null);
    try t.expect(!std.mem.eql(u8, &whole.logit_sha256.?, &fewer_alts.logit_sha256.?));
    try t.expect(!std.mem.eql(u8, &whole.logit_sha256.?, &one_ulp.logit_sha256.?));
    const again = try parse(a, try withRows(a, &.{ r, r, r, r }), want);
    try t.expectEqualStrings(&whole.logit_sha256.?, &again.logit_sha256.?);
}

const Bare = struct {
    full_ids: bool = true,

    fn responder(self: *Bare) client.Responder {
        return .{ .ctx = self, .call_fn = call };
    }

    fn call(ctx: *anyopaque, a: Allocator, req: client.Request) client.CallError!seal.Reply {
        const self: *Bare = @ptrCast(@alignCast(ctx));
        const ids = try a.dupe(u32, &.{ 5, 6, 7, 8 });
        _ = req;
        return .{
            .token_evidence = .token_ids,
            .token_ids = if (self.full_ids) ids else ids[0..2],
            .token_sha256 = seal.tokenIdsSha256Hex(ids),
            .content = "same",
            .content_sha256 = seal.sha256Hex("same"),
            .completion_tokens = 4,
        };
    }
};

test "verify evidence: a suite fails, never passes, when both sides lack requested logprobs or full token IDs" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var bare: Bare = .{};

    const plain = try verify.runSuite(a, .{ .model = "m", .max_tokens = 4 }, bare.responder(), null);
    try t.expectEqualStrings("PASS", plain.verdict);

    const asked = try verify.runSuite(a, .{ .model = "m", .max_tokens = 4, .logprobs = true }, bare.responder(), null);
    try t.expectEqualStrings("FAIL", asked.verdict);
    try t.expectEqual(@as(u32, 0), asked.checks_passed);
    for (asked.checks) |c| {
        try t.expectEqual(seal.DiffKind.missing_evidence, c.diff.?.kind);
        try t.expectEqualStrings("requested logprobs are missing", c.diff.?.detail);
    }
    const encoded = try seal.encodeJsonAlloc(a, asked);
    try t.expectEqual(seal.VerifySealStatus.valid, (try seal.verifySealJson(a, encoded)).status);

    bare.full_ids = false;
    const partial = try verify.runSuite(a, .{ .model = "m", .max_tokens = 4 }, bare.responder(), null);
    try t.expectEqualStrings("FAIL", partial.verdict);
    for (partial.checks) |c| try t.expectEqual(seal.DiffKind.missing_evidence, c.diff.?.kind);
}

test "verify evidence: --timeout accepts 1 to 3600 seconds and defaults to 120" {
    try t.expectEqual(@as(u32, 120), verify.parseArgs(&.{ "--model", "m" }).?.timeout_s);
    try t.expectEqual(@as(u32, 7), verify.parseArgs(&.{ "--model", "m", "--timeout", "7" }).?.timeout_s);
    try t.expectEqual(@as(u32, 3600), verify.parseArgs(&.{ "--model", "m", "--timeout", "3600" }).?.timeout_s);
    for ([_][]const u8{ "0", "3601", "-1", "1.5", "" }) |bad| {
        try t.expect(verify.parseArgs(&.{ "--model", "m", "--timeout", bad }) == null);
    }
    try t.expect(verify.parseArgs(&.{ "--model", "m", "--timeout" }) == null);
    try t.expect(verify.parseArgs(&.{ "--check-seal", "s.json", "--timeout", "5" }) == null);
}

test {
    _ = @import("verify_deadline_test.zig");
}
