//! Strict receipt tests: each member missing, duplicated or retyped; every prefix and bit; bad syntax and values.

const std = @import("std");
const forge = @import("plan.zig");
const receipt = @import("receipt.zig");
const rp = @import("receipt_parse.zig");
const rig = @import("test_rig.zig");
const Rig = rig.Rig;
const testing = std.testing;
const gpa = testing.allocator;
const doc0 = rig.expected_doc;

/// Parses `doc` and returns where it was refused; a document that parses fails the test.
fn refusal(doc: []const u8) !rp.Where {
    const names = try gpa.alloc(u8, doc.len);
    defer gpa.free(names);
    var w: rp.Where = undefined;
    if (rp.parse(doc, names, &w)) |_| return error.TestUnexpectedSuccess else |e| {
        try testing.expectEqual(e, w.err);
        return w;
    }
}

fn expectWhere(doc: []const u8, err: rp.Error, object: []const u8, key: []const u8) !void {
    const w = try refusal(doc);
    errdefer std.debug.print("got {t} at {s}.{s} for {s}\n", .{ w.err, w.object, w.key, doc });
    try testing.expectEqual(err, w.err);
    try testing.expectEqualStrings(object, w.object);
    try testing.expectEqualStrings(key, w.key);
}

/// `doc0` with `anchor` (which must occur once) replaced, refused with `err` at `object.key`.
fn expectEdit(anchor: []const u8, with: []const u8, err: rp.Error, object: []const u8, key: []const u8) !void {
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, doc0, anchor));
    const doc = try std.mem.replaceOwned(u8, gpa, doc0, anchor, with);
    defer gpa.free(doc);
    try expectWhere(doc, err, object, key);
}

fn expectErr(anchor: []const u8, with: []const u8, err: rp.Error) !void {
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, doc0, anchor));
    const doc = try std.mem.replaceOwned(u8, gpa, doc0, anchor, with);
    defer gpa.free(doc);
    try testing.expectEqual(err, (try refusal(doc)).err);
}

const Member = struct { start: usize, end: usize = 0, value: usize, key: []const u8, object: []const u8 };

/// Every `"key":value` member of the canonical document, with the object that holds it.
fn members(doc: []const u8, out: []Member) usize {
    var n: usize = 0;
    var objects: [8][]const u8 = undefined;
    var open: [8]?usize = @splat(null);
    var depth: usize = 0;
    var i: usize = 0;
    while (i < doc.len) : (i += 1) switch (doc[i]) {
        '"' => {
            var j = i + 1;
            while (doc[j] != '"') j += if (doc[j] == '\\') 2 else 1;
            if (doc[i - 1] == '{' or doc[i - 1] == ',') {
                out[n] = .{ .start = i, .value = j + 2, .key = doc[i + 1 .. j], .object = objects[depth - 1] };
                open[depth - 1] = n;
                n += 1;
            }
            i = j;
        },
        '{' => {
            objects[depth] = if (depth == 0) "root" else out[open[depth - 1].?].key;
            depth += 1;
        },
        ',', '}' => {
            if (open[depth - 1]) |m| out[m].end = i;
            open[depth - 1] = null;
            if (doc[i] == '}') depth -= 1;
        },
        else => {},
    };
    return n;
}

fn splice(doc: []const u8, from: usize, to: usize, with: []const u8) ![]u8 {
    return std.mem.concat(gpa, u8, &.{ doc[0..from], with, doc[to..] });
}

test "the canonical receipt parses to exactly what verify sealed, and check binds it to the plan" {
    var r: Rig = undefined;
    try r.init();
    const seal = try r.verify(null);
    var names: [doc0.len]u8 = undefined;
    try testing.expectEqualDeep(seal, try rp.parse(doc0, &names, null));
    try testing.expectEqualDeep(seal, try rp.check(doc0, &r.plan, &names, null));
    var short: [10]u8 = undefined;
    try testing.expectError(error.NoSpaceLeft, rp.parse(doc0, &short, null));
}

test "every member, nested or not, is required: removing any one is MissingField at that key" {
    var ms: [64]Member = undefined;
    const n = members(doc0, &ms);
    try testing.expectEqual(@as(usize, 8 + 2 + 2 + 6 + 4 + 6 + 3 + 3), n);
    for (ms[0..n]) |m| {
        const first = doc0[m.start - 1] == '{';
        const doc = try if (first) splice(doc0, m.start, m.end + 1, "") else splice(doc0, m.start - 1, m.end, "");
        defer gpa.free(doc);
        try expectWhere(doc, error.MissingField, m.object, m.key);
    }
    try expectWhere("{}", error.MissingField, "root", "format");
}

test "every member repeated is DuplicateKey, and every value of the wrong kind is WrongType" {
    var ms: [64]Member = undefined;
    const n = members(doc0, &ms);
    for (ms[0..n]) |m| {
        const dup = try std.mem.concat(gpa, u8, &.{ doc0[0..m.end], ",", doc0[m.start..m.end], doc0[m.end..] });
        defer gpa.free(dup);
        try expectWhere(dup, error.DuplicateKey, m.object, m.key);
        const kinds = switch (doc0[m.value]) {
            '"' => &[_][]const u8{ "7", "{}", "[]", "null" },
            '{' => &[_][]const u8{ "\"x\"", "1", "[]", "true" },
            else => &[_][]const u8{ "\"7\"", "{}", "[1]", "false" },
        };
        for (kinds) |k| {
            const doc = try splice(doc0, m.value, m.end, k);
            defer gpa.free(doc);
            try expectWhere(doc, error.WrongType, m.object, m.key);
        }
    }
}

test "every proper prefix is Truncated and every single-bit flip is refused" {
    for (0..doc0.len) |cut| try testing.expectEqual(error.Truncated, (try refusal(doc0[0..cut])).err);
    for ([_][]const u8{ "{\"format\":t", "{\"format\":fal", "{\"format\":nul" }) |cut| {
        try testing.expectEqual(error.Truncated, (try refusal(cut)).err);
    }
    const rank = doc0[0 .. std.mem.indexOf(u8, doc0, "\"rank\":").? + 7];
    for ([_][]const u8{ "-", "1.", "1e", "1E+", "0.5e-" }) |cut| {
        const doc = try std.mem.concat(gpa, u8, &.{ rank, cut });
        defer gpa.free(doc);
        try testing.expectEqual(error.Truncated, (try refusal(doc)).err);
    }
    try testing.expectEqual(error.WrongType, (try refusal("{\"format\":null")).err);
    var doc = doc0.*;
    for (0..doc.len) |i| for (0..8) |b| {
        doc[i] ^= @as(u8, 1) << @intCast(b);
        _ = try refusal(&doc);
        doc[i] = doc0[i];
    };
}

test "malformed JSON is refused as Malformed, never repaired" {
    try expectErr("{\"format\":\"tfq.solospec.receipt", "{'format':\"tfq.solospec.receipt", error.Malformed);
    try expectErr("{\"format\":\"tfq.solospec.receipt", "{7:\"tfq.solospec.receipt", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\"8", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":08", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":8.", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":-", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":1e", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":xyz", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":tru", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":nul1", error.Malformed);
    try expectErr("\"rank\":8", "\"rank\":fals", error.Malformed);
    try expectErr(",\"params\":7168}", ",\"params\":7168,}", error.Malformed);
    try expectErr("tfq-27b", "tfq\x01-27b", error.Malformed);
    try expectErr("tfq-27b", "tfq\x1f-27b", error.Malformed);
    try expectErr("\\tv1", "\\qv1", error.Malformed);
    try expectErr("\\u0001", "\\ud800", error.Malformed);
    try expectErr("\\u0001", "\\udc00", error.Malformed);
    try expectErr("\\u0001", "\\ud800\\u0041", error.Malformed);
    try expectErr("\\u0001", "\\u00g1", error.Malformed);
    const tail = [_][]const u8{ "x", "{}", "}", "\x00" };
    for (tail) |t| {
        const doc = try std.mem.concat(gpa, u8, &.{ doc0, t });
        defer gpa.free(doc);
        try expectWhere(doc, error.Malformed, "root", "");
    }
}

test "integers must be plain unsigned decimals that fit their field" {
    for ([_][]const u8{ "8.0", "8e0", "8E+0", "-8", "-0", "0.5" }) |v| {
        const with = try std.mem.concat(gpa, u8, &.{ "\"rank\":", v });
        defer gpa.free(with);
        try expectEdit("\"rank\":8", with, error.WrongType, "adapter", "rank");
    }
    try expectEdit("\"rank\":8", "\"rank\":65536", error.NumberOutOfRange, "adapter", "rank");
    try expectEdit("\"draft_depth\":4", "\"draft_depth\":256", error.NumberOutOfRange, "adapter", "draft_depth");
    const floor = "\"floor_milli\":1500";
    try expectEdit(floor, "\"floor_milli\":4294967296", error.NumberOutOfRange, "acceptance", "floor_milli");
    const bytes = "\"bytes\":15392";
    try expectEdit(bytes, "\"bytes\":18446744073709551616", error.NumberOutOfRange, "adapter", "bytes");
    try expectEdit("\"bytes\":15392", "\"bytes\":18446744073709551615", error.SealMismatch, "root", "seal");
}

test "names must be valid UTF-8, digests 64 lowercase hex digits, formats and dtype known" {
    for ([_][]const u8{ "tfq\xff", "tfq\xc0\xaf", "tfq\xed\xa0\x80", "tfq\xe2\x82" }) |bad| {
        const with = try std.mem.concat(gpa, u8, &.{ bad, "-27b" });
        defer gpa.free(with);
        try expectEdit("tfq-27b", with, error.InvalidUtf8, "target", "name");
    }
    const w = "\"weight_sha256\":\"0102";
    try expectEdit(w, "\"weight_sha256\":\"0A02", error.InvalidDigest, "target", "weight_sha256");
    try expectEdit(w, "\"weight_sha256\":\"0g02", error.InvalidDigest, "target", "weight_sha256");
    try expectEdit(w, "\"weight_sha256\":\"010", error.InvalidDigest, "target", "weight_sha256");
    try expectEdit(w, "\"weight_sha256\":\"010203", error.InvalidDigest, "target", "weight_sha256");
    try expectEdit("receipt.v2", "receipt.v1", error.UnsupportedFormat, "root", "format");
    try expectEdit("\"tfq.solospec.receipt.v2\"", "\"\"", error.UnsupportedFormat, "root", "format");
    try expectEdit("plan.v1", "plan.v2", error.UnsupportedFormat, "plan", "format");
    try expectEdit("\"dtype\":\"f32\"", "\"dtype\":\"f64\"", error.InvalidValue, "logits", "dtype");
    try expectEdit("\"dtype\":\"f32\"", "\"dtype\":\"F32\"", error.InvalidValue, "logits", "dtype");
    const div = "\"divergent_tokens\":0";
    try expectEdit(div, "\"divergent_tokens\":1", error.InvalidValue, "exactness", "divergent_tokens");
    try expectEdit("\"divergent_bits\":0", "\"divergent_bits\":3", error.InvalidValue, "logits", "divergent_bits");
}

test "unknown members are refused at any depth, however long the key" {
    try expectEdit(",\"params\":7168", ",\"params\":7168,\"x\":1", error.UnknownField, "adapter", "");
    try expectEdit("\"rank\":8", "\"ranks\":8", error.UnknownField, "adapter", "");
    try expectEdit("\"rank\":8", "\"ran\":8", error.UnknownField, "adapter", "");
    const root = "{\"format\":\"tfq.solospec.receipt";
    try expectEdit(root, "{\"note\":\"hi\",\"format\":\"tfq.solospec.receipt", error.UnknownField, "root", "");
    const long_key = ",\"a_key_much_longer_than_any_schema_key\":0";
    const with = try std.mem.concat(gpa, u8, &.{ ",\"rows\":150", long_key });
    defer gpa.free(with);
    try expectEdit(",\"rows\":150", with, error.UnknownField, "logits", "");
}

test "any stated value changed without resealing breaks the seal" {
    try expectEdit("\"params\":7168", "\"params\":7169", error.SealMismatch, "root", "seal");
    try expectEdit("\"tokens\":150", "\"tokens\":151", error.SealMismatch, "root", "seal");
    try expectEdit("\"vocab\":64", "\"vocab\":65", error.SealMismatch, "root", "seal");
    try expectEdit("c6a\"}", "c6b\"}", error.SealMismatch, "root", "seal");
    try expectEdit("solo/", "solO/", error.SealMismatch, "root", "seal");
}

test "sealed but not byte-canonical: whitespace, member order or a needless escape" {
    try expectEdit("\"rank\":8", "\"rank\": 8", error.NonCanonical, "root", "");
    try expectEdit("\"rank\":8,\"draft_depth\":4", "\"draft_depth\":4,\"rank\":8", error.NonCanonical, "root", "");
    try expectEdit("tfq-27b", "\\u0074fq-27b", error.NonCanonical, "root", "");
    try expectEdit("solo/", "solo\\/", error.NonCanonical, "root", "");
    try expectEdit("\"seal\":", "\"seal\" :", error.NonCanonical, "root", "");
    try expectEdit("\"rank\":8", "\"rank\":\t8", error.NonCanonical, "root", "");
    try expectEdit("\"rank\":8", "\"rank\":\r\n8", error.NonCanonical, "root", "");
    try expectEdit("\u{1F600}", "\\ud83d\\ude00", error.NonCanonical, "root", "");
    try expectEdit("\u{1F600}", "\\uD83D\\uDE00", error.NonCanonical, "root", "");
    try expectEdit("\\u0001", "\\u0001\\u0000", error.SealMismatch, "root", "seal");
    const doc = try std.mem.concat(gpa, u8, &.{ doc0, "\n" });
    defer gpa.free(doc);
    try expectWhere(doc, error.NonCanonical, "root", "");
}

/// A correctly sealed canonical receipt of `v`, which `format` writes without judging it.
fn expectSealRefused(v: receipt.Seal, err: rp.Error, object: []const u8, key: []const u8) !void {
    const doc = try receipt.formatAlloc(gpa, &v);
    defer gpa.free(doc);
    try expectWhere(doc, err, object, key);
}

test "sealed receipts whose fields contradict each other or leave their domain are refused" {
    var r: Rig = undefined;
    try r.init();
    const s = try r.verify(null);
    const C = struct { v: receipt.Seal, err: rp.Error, object: []const u8, key: []const u8 };
    var cases: [40]C = undefined;
    var n: usize = 0;
    const add = struct {
        fn f(c: []C, k: *usize, v: receipt.Seal, err: rp.Error, object: []const u8, key: []const u8) void {
            c[k.*] = .{ .v = v, .err = err, .object = object, .key = key };
            k.* += 1;
        }
    }.f;
    var v = s;
    v.logit_rows = 151;
    add(&cases, &n, v, error.Inconsistent, "logits", "rows");
    v = s;
    v.logit_rows = 149;
    v.logit_bytes = 149 * 64 * 4;
    add(&cases, &n, v, error.Inconsistent, "logits", "rows");
    for ([_]u64{ s.logit_bytes - 1, s.logit_bytes + 1 }) |x| {
        v = s;
        v.logit_bytes = x;
        add(&cases, &n, v, error.Inconsistent, "logits", "bytes");
    }
    v = s;
    v.logit_dtype = .bf16;
    add(&cases, &n, v, error.Inconsistent, "logits", "bytes");
    for ([_]u64{ 1499, 1501 }) |x| {
        v = s;
        v.mean_len_milli = x;
        add(&cases, &n, v, error.Inconsistent, "acceptance", "mean_len_milli");
    }
    v = s;
    v.rounds = 151;
    add(&cases, &n, v, error.Inconsistent, "acceptance", "rounds");
    v = s;
    v.rounds = 29;
    add(&cases, &n, v, error.Inconsistent, "acceptance", "rounds");
    v = s;
    v.floor_milli = 1501;
    add(&cases, &n, v, error.Inconsistent, "acceptance", "floor_milli");
    v = s;
    v.candidate_tok_s_milli = 49_999;
    add(&cases, &n, v, error.Inconsistent, "speed", "candidate_tok_s_milli");
    for ([_]u64{ 999, 1598, 1601, 1_000_000 }) |x| {
        v = s;
        v.speedup_milli = x;
        add(&cases, &n, v, error.Inconsistent, "speed", "speedup_milli");
    }
    v = s;
    v.candidate_tok_s_milli = v.baseline_tok_s_milli;
    v.speedup_milli = 999;
    add(&cases, &n, v, error.Inconsistent, "speed", "speedup_milli");
    v = s;
    v.floor_milli = 1000;
    add(&cases, &n, v, error.InvalidValue, "acceptance", "floor_milli");
    v = s;
    v.rounds = 0;
    add(&cases, &n, v, error.InvalidValue, "acceptance", "rounds");
    for ([_]u16{ 7, 129 }) |x| {
        v = s;
        v.rank = x;
        add(&cases, &n, v, error.InvalidValue, "adapter", "rank");
    }
    for ([_]u8{ 0, 17 }) |x| {
        v = s;
        v.draft_depth = x;
        add(&cases, &n, v, error.InvalidValue, "adapter", "draft_depth");
    }
    v = s;
    v.params = 0;
    add(&cases, &n, v, error.InvalidValue, "adapter", "params");
    v = s;
    v.adapter_bytes = 0;
    add(&cases, &n, v, error.InvalidValue, "adapter", "bytes");
    v = s;
    v.tokens = 0;
    add(&cases, &n, v, error.InvalidValue, "exactness", "tokens");
    v = s;
    v.logit_vocab = 0;
    add(&cases, &n, v, error.InvalidValue, "logits", "vocab");
    v = s;
    v.weight_sha256 = @splat(0);
    add(&cases, &n, v, error.InvalidValue, "target", "weight_sha256");
    v = s;
    v.rounds = 150;
    v.mean_len_milli = 1000;
    add(&cases, &n, v, error.Inconsistent, "acceptance", "floor_milli");
    v = s;
    v.baseline_tok_s_milli = 49_999;
    v.speedup_milli = 1599;
    add(&cases, &n, v, error.Inconsistent, "speed", "speedup_milli");
    v = s;
    v.candidate_tok_s_milli = 79_999;
    v.speedup_milli = 1600;
    add(&cases, &n, v, error.Inconsistent, "speed", "speedup_milli");
    for (cases[0..n]) |c| try expectSealRefused(c.v, c.err, c.object, c.key);
}

fn expectSealAccepted(v: receipt.Seal) !void {
    const doc = try receipt.formatAlloc(gpa, &v);
    defer gpa.free(doc);
    var names: [2048]u8 = undefined;
    try testing.expectEqualDeep(v, try rp.parse(doc, &names, null));
}

test "the closest values the rules allow are accepted" {
    var r: Rig = undefined;
    try r.init();
    const s = try r.verify(null);
    var v = s;
    v.speedup_milli = 1599;
    try expectSealAccepted(v);
    v = s;
    v.baseline_tok_s_milli = 49_999;
    try expectSealAccepted(v);
    v = s;
    v.candidate_tok_s_milli = 79_999;
    v.speedup_milli = 1599;
    try expectSealAccepted(v);
    v = s;
    v.candidate_tok_s_milli = v.baseline_tok_s_milli;
    v.speedup_milli = 1000;
    try expectSealAccepted(v);
    v = s;
    v.rounds = 30;
    v.mean_len_milli = 5000;
    try expectSealAccepted(v);
    v = s;
    v.floor_milli = 1001;
    try expectSealAccepted(v);
    v = s;
    v.weight_sha256 = @splat(0);
    v.weight_sha256[0] = 1;
    try expectSealAccepted(v);
    for ([_]u16{ 8, 128 }) |x| {
        v = s;
        v.rank = x;
        try expectSealAccepted(v);
    }
    for ([_]u8{ 1, 16 }) |x| {
        v = s;
        v.draft_depth = x;
        try expectSealAccepted(v);
    }
}

test "names with every escape the writer emits decode back to the same bytes" {
    var r: Rig = undefined;
    try r.init();
    var v = try r.verify(null);
    var c0: [32]u8 = undefined;
    for (&c0, 0..) |*b, i| b.* = @intCast(i);
    v.model_name = &c0;
    v.adapter_name = "q\"b\\s/\x7f\u{e9}\u{10FFFF}";
    const doc = try receipt.formatAlloc(gpa, &v);
    defer gpa.free(doc);
    var names: [2048]u8 = undefined;
    const got = try rp.parse(doc, &names, null);
    try testing.expectEqualStrings(&c0, got.model_name);
    try testing.expectEqualStrings(v.adapter_name, got.adapter_name);
}

fn expectPlanRefused(v: receipt.Seal, p: *const forge.Plan, key: []const u8, object: []const u8) !void {
    const doc = try receipt.formatAlloc(gpa, &v);
    defer gpa.free(doc);
    var names: [2048]u8 = undefined;
    var w: rp.Where = undefined;
    try testing.expectError(error.PlanMismatch, rp.check(doc, p, &names, &w));
    try testing.expectEqualStrings(object, w.object);
    try testing.expectEqualStrings(key, w.key);
}

test "check refuses a receipt for another plan, a tampered plan, and every plan-bound field that differs" {
    var r: Rig = undefined;
    try r.init();
    const s = try r.verify(null);
    var names: [doc0.len]u8 = undefined;
    var tampered = r.plan;
    tampered.request.adapter_rank = 16;
    var w: rp.Where = undefined;
    try testing.expectError(error.PlanMismatch, rp.check(doc0, &tampered, &names, &w));
    try testing.expectEqualStrings("plan", w.object);
    var req = r.plan.request;
    req.draft_depth = 9;
    const other = try forge.plan(req, r.plan.options);
    try testing.expectError(error.PlanMismatch, rp.check(doc0, &other, &names, null));
    var v = s;
    v.rank = 16;
    try expectPlanRefused(v, &r.plan, "rank", "adapter");
    v = s;
    v.draft_depth = 3;
    try expectPlanRefused(v, &r.plan, "draft_depth", "adapter");
    v = s;
    v.params += 1;
    try expectPlanRefused(v, &r.plan, "params", "adapter");
    v = s;
    v.adapter_bytes += 1;
    try expectPlanRefused(v, &r.plan, "bytes", "adapter");
    v = s;
    v.weight_sha256[0] ^= 1;
    try expectPlanRefused(v, &r.plan, "weight_sha256", "target");
    v = s;
    v.logit_vocab = 65;
    v.logit_bytes = 150 * 65 * 4;
    try expectPlanRefused(v, &r.plan, "vocab", "logits");
    v = s;
    v.plan_sha256[31] ^= 1;
    try expectPlanRefused(v, &r.plan, "sha256", "plan");
}

test "every receipt verify seals parses back to the same seal under check" {
    var r: Rig = undefined;
    try r.init();
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rand = prng.random();
    var sealed: usize = 0;
    for (0..400) |_| {
        r.m.verify_rounds = rand.intRangeAtMost(u64, 30, 150);
        for ([_]*receipt.Wall{ &r.m.baseline, &r.m.candidate }) |w| w.* = .{
            .tokens = rand.intRangeAtMost(u64, 1, 1 << 40),
            .elapsed_ns = rand.intRangeAtMost(u64, 1, 1 << 50),
        };
        const floor = rand.intRangeAtMost(u32, 1001, 5000);
        const policy: receipt.Policy = .{ .min_accept_len_milli = floor };
        const seal = receipt.verify(r.model, r.adapter, &r.plan, r.m, policy, null) catch continue;
        const doc = try receipt.formatAlloc(gpa, &seal);
        defer gpa.free(doc);
        const names = try gpa.alloc(u8, doc.len);
        defer gpa.free(names);
        try testing.expectEqualDeep(seal, try rp.check(doc, &r.plan, names, null));
        sealed += 1;
    }
    try testing.expect(sealed >= 50);
}
