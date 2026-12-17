//! Publication gate tests: plan check, 0-token divergence, binding, integrity, acceptance, speed, canonical JSON.

const std = @import("std");
const forge = @import("plan.zig");
const receipt = @import("receipt.zig");
const receipt_parse = @import("receipt_parse.zig");
const testing = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

const rig = @import("test_rig.zig");
const Rig = rig.Rig;
const weights = rig.weights;
const art_len = rig.art_len;
const expected_doc = rig.expected_doc;

test "an exact, bound, intact and faster adapter gets the canonical sealed receipt" {
    var r: Rig = undefined;
    try r.init();
    const seal = try r.verify(null);
    try testing.expectEqual(@as(u64, 1500), seal.mean_len_milli);
    try testing.expectEqual(@as(u64, 1600), seal.speedup_milli);
    try testing.expectEqual(@as(u64, 7168), seal.params);
    try testing.expectEqualSlices(u8, &r.plan.digest, &seal.plan_sha256);
    var buf: [expected_doc.len]u8 = undefined;
    const doc = try receipt.format(&seal, &buf);
    try testing.expectEqualStrings(expected_doc, doc);
    try testing.expectEqual(expected_doc.len, try receipt.formatLen(&seal));
    var names: [expected_doc.len]u8 = undefined;
    try testing.expectEqualDeep(seal, try receipt_parse.check(doc, &r.plan, &names, null));
}

test "any single token mismatch is a divergence that names the first differing token" {
    var r: Rig = undefined;
    try r.init();
    var cand = r.tokens;
    r.m.candidate_tokens = &cand;
    for ([_]usize{ 0, 1, 74, 149 }) |at| {
        cand = r.tokens;
        cand[at] +%= 1;
        var f: receipt.Failure = undefined;
        try testing.expectError(error.ExactnessDivergence, r.verify(&f));
        try testing.expectEqual(@as(u64, at), f.token_index);
        try testing.expectEqual(@as(?u32, r.tokens[at]), f.expected);
        try testing.expectEqual(@as(?u32, cand[at]), f.got);
    }
    cand = r.tokens;
    cand[40] +%= 1;
    cand[90] +%= 1;
    var f: receipt.Failure = undefined;
    try testing.expectError(error.ExactnessDivergence, r.verify(&f));
    try testing.expectEqual(@as(u64, 40), f.token_index);
}

test "a stream that stops early or runs on is a divergence, and an empty stream proves nothing" {
    var r: Rig = undefined;
    try r.init();
    r.m.candidate_tokens = r.tokens[0..149];
    var f: receipt.Failure = undefined;
    try testing.expectError(error.ExactnessDivergence, r.verify(&f));
    try testing.expectEqual(@as(u64, 149), f.token_index);
    try testing.expectEqual(@as(?u32, r.tokens[149]), f.expected);
    try testing.expectEqual(@as(?u32, null), f.got);
    r.m.candidate_tokens = &r.tokens;
    r.m.baseline_tokens = r.tokens[0..149];
    try testing.expectError(error.ExactnessDivergence, r.verify(&f));
    try testing.expectEqual(@as(?u32, null), f.expected);
    try testing.expectEqual(@as(?u32, r.tokens[149]), f.got);
    r.m.baseline_tokens = r.tokens[0..0];
    try r.expectRefused(error.EmptyStream);
    r.m.baseline_tokens = &r.tokens;
    r.m.candidate_tokens = r.tokens[0..0];
    try r.expectRefused(error.EmptyStream);
}

test "the adapter and the plan must both be bound to the model's weights" {
    var r: Rig = undefined;
    try r.init();
    r.model.weight_sha256[31] ^= 1;
    try r.expectRefused(error.WeightMismatch);
    r.model.weight_sha256 = weights;
    r.adapter.target_weight_sha256[0] ^= 0x80;
    try r.expectRefused(error.WeightMismatch);
    r.adapter.target_weight_sha256 = weights;
    const good = r.plan;
    r.plan.request.geometry.target_weight_sha256[7] ^= 2;
    try r.expectRefused(error.PlanMismatch);
    r.plan = try forge.plan(r.plan.request, r.plan.options);
    try r.expectRefused(error.WeightMismatch);
    r.plan = good;
    _ = try r.verify(null);
}

test "size, magic, declared digest and trailer each guard the artifact bytes" {
    var r: Rig = undefined;
    try r.init();
    r.adapter.bytes = r.art[0 .. art_len - 1];
    try r.expectRefused(error.AdapterSizeMismatch);
    r.adapter.bytes = &r.art;
    r.plan.artifact_bytes += 1;
    try r.expectRefused(error.PlanMismatch);
    r.plan.artifact_bytes -= 1;
    r.art[7] = '2';
    r.reseal();
    try r.expectRefused(error.AdapterFormat);
    r.art[7] = '1';
    r.reseal();
    r.adapter.sha256[5] ^= 1;
    try r.expectRefused(error.AdapterDigestMismatch);
    r.adapter.sha256[5] ^= 1;
    r.adapter.sha256[31] ^= 0x40;
    try r.expectRefused(error.AdapterDigestMismatch);
    r.reseal();
    r.art[100] ^= 1;
    try r.expectRefused(error.AdapterDigestMismatch);
    Sha256.hash(&r.art, &r.adapter.sha256, .{});
    try r.expectRefused(error.AdapterTrailerMismatch);
    r.art[art_len - 1] ^= 1;
    r.art[100] ^= 1;
    Sha256.hash(&r.art, &r.adapter.sha256, .{});
    try r.expectRefused(error.AdapterTrailerMismatch);
    r.reseal();
    _ = try r.verify(null);
}

test "acceptance floor is exact: 150 tokens in 100 rounds pass 1.5x, 101 rounds do not" {
    var r: Rig = undefined;
    try r.init();
    r.m.verify_rounds = 101;
    try r.expectRefused(error.AcceptanceBelowFloor);
    r.m.verify_rounds = 100;
    try testing.expectError(error.AcceptanceBelowFloor, receipt.verify(r.model, r.adapter, &r.plan, r.m, .{
        .min_accept_len_milli = 1501,
    }, null));
    for ([_]u32{ 0, 999, 1000 }) |floor| try testing.expectError(error.InvalidPolicy, receipt.verify(
        r.model,
        r.adapter,
        &r.plan,
        r.m,
        .{ .min_accept_len_milli = floor },
        null,
    ));
    r.m.verify_rounds = 30;
    const seal = try receipt.verify(r.model, r.adapter, &r.plan, r.m, .{ .min_accept_len_milli = 5000 }, null);
    try testing.expectEqual(@as(u64, 5000), seal.mean_len_milli);
    try testing.expectEqual(@as(u32, 5000), seal.floor_milli);
}

test "round counts and wall clocks must be physically possible" {
    var r: Rig = undefined;
    try r.init();
    for ([_]u64{ 0, 151, 29 }) |rounds| {
        r.m.verify_rounds = rounds;
        try r.expectRefused(error.InvalidMeasurement);
    }
    r.m.verify_rounds = 1;
    r.useTokens(5);
    try testing.expectEqual(@as(u64, 5000), (try r.verify(null)).mean_len_milli);
    r.useTokens(6);
    try r.expectRefused(error.InvalidMeasurement);
    r.useTokens(rig.n_tokens);
    r.m.verify_rounds = 100;
    const walls = [_]*u64{
        &r.m.baseline.tokens,  &r.m.baseline.elapsed_ns,
        &r.m.candidate.tokens, &r.m.candidate.elapsed_ns,
    };
    for (walls) |w| {
        const keep = w.*;
        w.* = 0;
        try r.expectRefused(error.InvalidMeasurement);
        w.* = keep;
    }
    _ = try r.verify(null);
}

test "net speedup must be strictly positive, compared exactly" {
    var r: Rig = undefined;
    try r.init();
    r.m.candidate = r.m.baseline;
    try r.expectRefused(error.NoSpeedup);
    r.m.candidate = .{ .tokens = 2000, .elapsed_ns = 40_000_000_000 };
    try r.expectRefused(error.NoSpeedup);
    r.m.candidate.elapsed_ns -= 1;
    const seal = try r.verify(null);
    try testing.expectEqual(@as(u64, 1000), seal.speedup_milli);
    r.m.candidate = .{ .tokens = 999, .elapsed_ns = 20_000_000_000 };
    try r.expectRefused(error.NoSpeedup);
    r.m.candidate = .{ .tokens = std.math.maxInt(u64), .elapsed_ns = 1 };
    try r.expectRefused(error.Overflow);
    r.m.baseline = .{ .tokens = 1 << 63, .elapsed_ns = 1 };
    try r.expectRefused(error.Overflow);
    r.m.baseline = .{ .tokens = 18_446_743, .elapsed_ns = 1 };
    r.m.candidate = .{ .tokens = 18_446_744, .elapsed_ns = 1 };
    try testing.expectEqual(@as(u64, 18_446_744_000_000_000_000), (try r.verify(null)).candidate_tok_s_milli);
    r.m.candidate.tokens += 1;
    try r.expectRefused(error.Overflow);
}

test "rank, depth or params changed after the plan was built are refused; a rebuilt plan is sealed as built" {
    var r: Rig = undefined;
    try r.init();
    const good = r.plan;
    r.plan.request.adapter_rank = 16;
    try r.expectRefused(error.PlanMismatch);
    r.plan = good;
    r.plan.request.draft_depth = 9;
    try r.expectRefused(error.PlanMismatch);
    r.plan = good;
    r.plan.params = 12345;
    try r.expectRefused(error.PlanMismatch);
    r.plan = good;
    r.plan.request.adapter_rank = 16;
    r.plan.request.draft_depth = 9;
    r.plan.params = 12345;
    try r.expectRefused(error.PlanMismatch);
    r.plan = try forge.plan(r.plan.request, r.plan.options);
    try r.expectRefused(error.AdapterSizeMismatch);
    var req = good.request;
    req.draft_depth = 9;
    r.plan = try forge.plan(req, good.options);
    const seal = try r.verify(null);
    try testing.expectEqual(@as(u8, 9), seal.draft_depth);
    try testing.expectEqual(@as(u16, 8), seal.rank);
    try testing.expectEqualSlices(u8, &r.plan.digest, &seal.plan_sha256);
    try testing.expect(!std.mem.eql(u8, &good.digest, &seal.plan_sha256));
}

test "the seal states the rank, depth and params of the rebuilt plan it was verified against" {
    var r: Rig = undefined;
    try r.init();
    var req = r.plan.request;
    req.adapter_rank = 16;
    req.draft_depth = 9;
    r.plan = try forge.plan(req, r.plan.options);
    const art = try testing.allocator.alloc(u8, r.plan.artifact_bytes);
    defer testing.allocator.free(art);
    for (art, 0..) |*b, i| b.* = @truncate(i *% 13 +% 5);
    @memcpy(art[0..8], forge.artifact_magic);
    Sha256.hash(art[0 .. art.len - 32], art[art.len - 32 ..][0..32], .{});
    Sha256.hash(art, &r.adapter.sha256, .{});
    r.adapter.bytes = art;
    const seal = try r.verify(null);
    try testing.expectEqual(@as(u16, 16), seal.rank);
    try testing.expectEqual(@as(u8, 9), seal.draft_depth);
    try testing.expectEqual(r.plan.params, seal.params);
    try testing.expectEqual(@as(u64, 2 * 7168), seal.params);
    try testing.expectEqual(r.plan.artifact_bytes, seal.adapter_bytes);
    const doc = try receipt.formatAlloc(testing.allocator, &seal);
    defer testing.allocator.free(doc);
    const names = try testing.allocator.alloc(u8, doc.len);
    defer testing.allocator.free(names);
    try testing.expectEqualDeep(seal, try receipt_parse.check(doc, &r.plan, names, null));
}

test "the first failing check is the one reported" {
    var r: Rig = undefined;
    try r.init();
    r.m.verify_rounds = 0;
    r.m.candidate_tokens = r.tokens[0..10];
    r.adapter.sha256[0] ^= 1;
    r.model.weight_sha256[0] ^= 1;
    r.plan.steps += 1;
    r.cand_logits[0] = -r.cand_logits[0];
    try r.expectRefused(error.PlanMismatch);
    r.plan.steps -= 1;
    try r.expectRefused(error.WeightMismatch);
    r.model.weight_sha256 = weights;
    try r.expectRefused(error.AdapterDigestMismatch);
    r.reseal();
    try r.expectRefused(error.ExactnessDivergence);
    r.m.candidate_tokens = &r.tokens;
    try r.expectRefused(error.LogitDivergence);
    r.cand_logits = r.base_logits;
    try r.expectRefused(error.InvalidMeasurement);
}

fn sealWithNames(model: []const u8, adapter: []const u8) !receipt.Seal {
    var r: Rig = undefined;
    try r.init();
    var s = try r.verify(null);
    s.model_name = model;
    s.adapter_name = adapter;
    return s;
}

fn nameJson(name: []const u8, buf: []u8) ![]const u8 {
    const s = try sealWithNames(name, "a");
    const doc = try receipt.format(&s, buf);
    const start = std.mem.indexOf(u8, doc, "\"name\":").? + 7;
    const end = std.mem.indexOfPos(u8, doc, start, ",\"weight_sha256\"").?;
    return doc[start..end];
}

test "names are escaped per RFC 8259: quotes, backslash, every C0 control; UTF-8 and DEL verbatim" {
    var buf: [2048]u8 = undefined;
    try testing.expectEqualStrings("\"a\\\"b\\\\c/d\"", try nameJson("a\"b\\c/d", &buf));
    try testing.expectEqualStrings("\"\\b\\f\\n\\r\\t\"", try nameJson("\x08\x0c\n\r\t", &buf));
    try testing.expectEqualStrings("\"\x7f\u{e9}\u{10FFFF}\"", try nameJson("\x7f\u{e9}\u{10FFFF}", &buf));
    try testing.expectEqualStrings("\"\"", try nameJson("", &buf));
    var c0: [32]u8 = undefined;
    for (&c0, 0..) |*b, i| b.* = @intCast(i);
    const short = [_]u8{ 0x08, 0x0c, '\n', '\r', '\t' };
    const got = try nameJson(&c0, &buf);
    var at: usize = 1;
    for (c0) |c| {
        if (std.mem.indexOfScalar(u8, &short, c) != null) {
            try testing.expectEqual(@as(u8, '\\'), got[at]);
            at += 2;
            continue;
        }
        var want: [6]u8 = undefined;
        _ = try std.fmt.bufPrint(&want, "\\u{x:0>4}", .{c});
        try testing.expectEqualStrings(&want, got[at..][0..6]);
        at += 6;
    }
    try testing.expectEqual(got.len - 1, at);
}

test "invalid UTF-8 in either name is refused, never escaped or replaced" {
    var buf: [2048]u8 = undefined;
    const bad = [_][]const u8{
        "\x80",             "a\xc0\xafb", "\xed\xa0\x80", "\xe2\x82",
        "\xf4\x90\x80\x80", "\xff",       "ok\xc3",       "\xf0\x9f\x98",
    };
    for (bad) |b| {
        const m = try sealWithNames(b, "a");
        try testing.expectError(error.InvalidUtf8, receipt.format(&m, &buf));
        try testing.expectError(error.InvalidUtf8, receipt.formatLen(&m));
        const a = try sealWithNames("a", b);
        try testing.expectError(error.InvalidUtf8, receipt.format(&a, &buf));
        try testing.expectError(error.InvalidUtf8, receipt.formatAlloc(testing.allocator, &a));
    }
}

test "every buffer shorter than the receipt fails NoSpaceLeft; the exact size succeeds" {
    var r: Rig = undefined;
    try r.init();
    const seal = try r.verify(null);
    var buf: [expected_doc.len + 1]u8 = undefined;
    for (0..expected_doc.len) |n| try testing.expectError(error.NoSpaceLeft, receipt.format(&seal, buf[0..n]));
    try testing.expectEqualStrings(expected_doc, try receipt.format(&seal, buf[0..expected_doc.len]));
    try testing.expectEqualStrings(expected_doc, try receipt.format(&seal, &buf));
}

fn allocReceipt(gpa: std.mem.Allocator, seal: *const receipt.Seal) !void {
    const doc = try receipt.formatAlloc(gpa, seal);
    defer gpa.free(doc);
    try testing.expectEqualStrings(expected_doc, doc);
}

test "formatAlloc sizes exactly and leaks nothing under every allocation failure" {
    var r: Rig = undefined;
    try r.init();
    const seal = try r.verify(null);
    try testing.checkAllAllocationFailures(testing.allocator, allocReceipt, .{&seal});
}

test "the stream digest covers every token and its order" {
    const a = [_]u32{ 1, 2, 3 };
    const b = [_]u32{ 1, 3, 2 };
    try testing.expect(!std.mem.eql(u8, &receipt.streamDigest(&a), &receipt.streamDigest(&b)));
    try testing.expect(!std.mem.eql(u8, &receipt.streamDigest(&a), &receipt.streamDigest(a[0..2])));
    try testing.expectEqual(@as(?usize, null), receipt.firstDivergence(&a, &a));
    try testing.expectEqual(@as(?usize, 1), receipt.firstDivergence(&a, &b));
}
