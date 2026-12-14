//! Host tests for a `tensorfold tune` corpus reply: ids, serve's per-token rows digest, timing and refusals.
const std = @import("std");
const reply = @import("tune_serve_reply.zig");
const digest = @import("logprob_rows_digest.zig");
const api = @import("engine_api");

const a = std.testing.allocator;

fn body(comptime ids: []const u8, comptime sha: []const u8, comptime logprobs: []const u8, comptime times: []const u8) []const u8 {
    return "{\"id\":\"x\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hi\"}," ++ logprobs ++
        "\"finish_reason\":\"stop\"}],\"tensorfold\":{\"token_ids\":" ++ ids ++ sha ++ times ++ "}}";
}

const lp = "\"logprobs\":{\"content\":[{\"token\":\"hi\",\"logprob\":-0.125,\"top_logprobs\":[]}]},";
const zeros: [62]u8 = @splat('0');
const rows_hex = "ab" ++ zeros;
const rows = ",\"logprob_rows_sha256\":\"" ++ rows_hex ++ "\"";
const timing = rows ++ ",\"seconds\":0.5,\"time_to_first_token\":0.025";

test "tune serve: a reply gives its ids, serve's rows digest, its decode seconds and first-token time" {
    const sha = comptime blk: {
        @setEvalBranchQuota(100_000);
        break :blk reply.tokenSha256(&.{ 17, 4, 99 });
    };
    const text = body("[17,4,99]", ",\"token_sha256\":\"" ++ sha ++ "\"", lp, timing);
    const r = try reply.parse(a, text);
    defer a.free(r.tokens);
    try std.testing.expectEqualSlices(u32, &.{ 17, 4, 99 }, r.tokens);
    try std.testing.expectEqual(@as(u8, 0xab), r.logits_sha256[0]);
    try std.testing.expectEqual(@as(u64, 500 * std.time.ns_per_ms), r.decode_ns);
    try std.testing.expectEqual(@as(u64, 25 * std.time.ns_per_ms), r.ttft_ns);
    const no_ttft = try reply.parse(a, body("[1]", "", lp, rows ++ ",\"seconds\":0.75"));
    defer a.free(no_ttft.tokens);
    try std.testing.expectEqual(@as(u64, 0), no_ttft.ttft_ns);
}

test "tune serve: shown entries alone are no evidence; a missing or malformed rows digest is refused" {
    // the entries a client sees, complete or not, never stand in for serve's digest of every token's own row
    const no_rows = ",\"seconds\":0.5";
    try std.testing.expectError(error.LogitEvidenceUnavailable, reply.parse(a, body("[1]", "", lp, no_rows)));
    try std.testing.expectError(error.LogitEvidenceUnavailable, reply.parse(a, body("[1,2]", "", "", timing)));
    const short = ",\"logprob_rows_sha256\":\"abcd\",\"seconds\":0.5";
    try std.testing.expectError(error.MalformedReply, reply.parse(a, body("[1]", "", lp, short)));
    const upper = ",\"logprob_rows_sha256\":\"AB" ++ zeros ++ "\",\"seconds\":0.5";
    try std.testing.expectError(error.MalformedReply, reply.parse(a, body("[1]", "", lp, upper)));
    const number = ",\"logprob_rows_sha256\":7,\"seconds\":0.5";
    try std.testing.expectError(error.MalformedReply, reply.parse(a, body("[1]", "", lp, number)));
}

test "tune serve: a reply without ids or timing, or whose ids disagree with its hash, is refused" {
    try std.testing.expectError(error.MissingTokenIds, reply.parse(a, "{\"choices\":[{\"message\":{}}],\"tensorfold\":{\"seconds\":1}}"));
    try std.testing.expectError(error.MissingTiming, reply.parse(a, body("[1]", "", lp, rows)));
    try std.testing.expectError(error.MissingTiming, reply.parse(a, body("[1]", "", lp, rows ++ ",\"seconds\":-1")));
    const wrong = ",\"token_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"";
    try std.testing.expectError(error.TokenIdsDisagree, reply.parse(a, body("[1]", wrong, lp, timing)));
    try std.testing.expectError(error.MalformedReply, reply.parse(a, body("[1.5]", "", lp, timing)));
    try std.testing.expectError(error.MalformedReply, reply.parse(a, body("[-1]", "", lp, timing)));
    try std.testing.expectError(error.MalformedReply, reply.parse(a, "not json"));
    try std.testing.expectError(error.MalformedReply, reply.parse(a, "{\"choices\":[]}"));
}

fn row(token: u32, logprob: f32, alts: []const struct { u32, f32 }) api.LogprobRow {
    var r: api.LogprobRow = .{ .token = token, .logprob = logprob, .count = @intCast(alts.len) };
    for (alts, 0..) |x, i| {
        r.ids[i] = x[0];
        r.logprobs[i] = x[1];
    }
    return r;
}

test "tune serve: serve digests one row per token in order, and none for missing, extra, reordered or foreign rows" {
    const tokens = [_]u32{ 7, 9, 7 };
    const r0 = row(7, -0.25, &.{ .{ 7, -0.25 }, .{ 3, -1.5 } });
    const r1 = row(9, -0.5, &.{ .{ 9, -0.5 }, .{ 7, -0.75 } });
    const r2 = row(7, -0.125, &.{ .{ 7, -0.125 }, .{ 9, -2.0 } });
    const whole = digest.digest(&tokens, &.{ r0, r1, r2 }).?;
    try std.testing.expectEqualStrings(&whole, &digest.digest(&tokens, &.{ r0, r1, r2 }).?);
    // partial, extra, reordered and a row standing for another position's token
    try std.testing.expect(digest.digest(&tokens, &.{ r0, r1 }) == null);
    try std.testing.expect(digest.digest(&tokens, &.{ r0, r1, r2, r2 }) == null);
    try std.testing.expect(digest.digest(&tokens, &.{ r1, r0, r2 }) == null);
    try std.testing.expect(digest.digest(&tokens, &.{ r0, r0, r2 }) == null);
    // a duplicated row for the same token at another position still binds that position's own values
    try std.testing.expect(!std.mem.eql(u8, &whole, &digest.digest(&tokens, &.{ r0, r1, r0 }).?));
    // one bit of one alternative, the alternative count, or the forced flag changes the digest
    var flipped = r2;
    flipped.logprobs[1] = @bitCast(@as(u32, @bitCast(r2.logprobs[1])) ^ 1);
    try std.testing.expect(!std.mem.eql(u8, &whole, &digest.digest(&tokens, &.{ r0, r1, flipped }).?));
    var fewer = r2;
    fewer.count = 1;
    try std.testing.expect(!std.mem.eql(u8, &whole, &digest.digest(&tokens, &.{ r0, r1, fewer }).?));
    var forced = r2;
    forced.forced = true;
    try std.testing.expect(!std.mem.eql(u8, &whole, &digest.digest(&tokens, &.{ r0, r1, forced }).?));
    try std.testing.expect(digest.digest(&.{}, &.{}) != null);
}

test "tune serve: the request is greedy, unstreamed and asks for token ids and the most logprobs" {
    const text = try reply.requestBody(a, "Say \"hi\"", 64);
    defer a.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqualStrings(reply.served_name, o.get("model").?.string);
    try std.testing.expectEqual(@as(i64, 0), o.get("temperature").?.integer);
    try std.testing.expect(!o.get("stream").?.bool);
    try std.testing.expect(o.get("return_token_ids").?.bool and o.get("logprobs").?.bool);
    try std.testing.expectEqual(@as(i64, reply.top_logprobs), o.get("top_logprobs").?.integer);
    try std.testing.expectEqual(@as(i64, 64), o.get("max_tokens").?.integer);
    try std.testing.expectEqualStrings("Say \"hi\"", o.get("messages").?.array.items[0].object.get("content").?.string);
}
