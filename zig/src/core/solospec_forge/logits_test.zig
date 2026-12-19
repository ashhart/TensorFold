//! Logit evidence tests: identical tokens are not enough; every target logit must match bit for bit.

const std = @import("std");
const receipt = @import("receipt.zig");
const logits = @import("logits.zig");
const rig = @import("test_rig.zig");
const Rig = rig.Rig;
const testing = std.testing;

fn nextUp(x: f32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) + 1);
}

test "identical tokens with one logit 1 ULP apart are refused, at any row, either direction" {
    var r: Rig = undefined;
    try r.init();
    _ = try r.verify(null);
    for ([_]usize{ 0, 1, 63, 64, 4800, rig.n_logits - 1 }) |i| {
        r.cand_logits = r.base_logits;
        r.cand_logits[i] = nextUp(r.base_logits[i]);
        const same = receipt.firstDivergence(r.m.baseline_tokens, r.m.candidate_tokens);
        try testing.expectEqual(@as(?usize, null), same);
        var f: receipt.Failure = undefined;
        try testing.expectError(error.LogitDivergence, r.verify(&f));
        try testing.expectEqual(error.LogitDivergence, f.err);
        try testing.expectEqual(@as(u64, i / rig.vocab), f.token_index);
        try testing.expectEqual(@as(u64, i), f.logit.index);
        try testing.expectEqual(@as(u32, @bitCast(r.base_logits[i])), f.logit.expected_bits);
        try testing.expectEqual(f.logit.expected_bits + 1, f.logit.got_bits);
        r.cand_logits[i] = r.base_logits[i];
        r.base_logits[i] = nextUp(r.base_logits[i]);
        try r.expectRefused(error.LogitDivergence);
        r.base_logits[i] = r.cand_logits[i];
    }
    r.cand_logits = r.base_logits;
    _ = try r.verify(null);
}

test "+0 and -0 compare equal as floats but are refused as different bits" {
    var r: Rig = undefined;
    try r.init();
    r.base_logits[77] = 0.0;
    r.cand_logits[77] = -0.0;
    try testing.expect(r.base_logits[77] == r.cand_logits[77]);
    var f: receipt.Failure = undefined;
    try testing.expectError(error.LogitDivergence, r.verify(&f));
    try testing.expectEqual(@as(u32, 0x8000_0000), f.logit.got_bits);
    r.cand_logits[77] = 0.0;
    _ = try r.verify(null);
}

test "NaN on either side is refused even with identical bits; infinities that match are kept" {
    var r: Rig = undefined;
    try r.init();
    const nan: f32 = @bitCast(@as(u32, 0x7fc0_0001));
    r.base_logits[5] = nan;
    r.cand_logits[5] = nan;
    var f: receipt.Failure = undefined;
    try testing.expectError(error.NanLogit, r.verify(&f));
    try testing.expectEqual(@as(u64, 5), f.logit.index);
    r.base_logits[5] = 1;
    try r.expectRefused(error.NanLogit);
    r.cand_logits[5] = 1;
    r.base_logits[5] = -std.math.nan(f32);
    try r.expectRefused(error.NanLogit);
    r.base_logits[5] = -std.math.inf(f32);
    r.cand_logits[5] = -std.math.inf(f32);
    r.base_logits[6] = std.math.inf(f32);
    r.cand_logits[6] = std.math.inf(f32);
    _ = try r.verify(null);
    r.cand_logits[6] = std.math.floatMax(f32);
    try r.expectRefused(error.LogitDivergence);
}

test "missing logit evidence on either side is refused" {
    var r: Rig = undefined;
    try r.init();
    r.m.baseline_logits = null;
    try r.expectRefused(error.MissingLogits);
    r.m.baseline_logits = rig.trace(&r.base_logits);
    r.m.candidate_logits = null;
    try r.expectRefused(error.MissingLogits);
    r.m.baseline_logits = null;
    try r.expectRefused(error.MissingLogits);
}

test "dtype and shape must match each other, the token count and the plan's vocab" {
    var r: Rig = undefined;
    try r.init();
    const as_u16: []const u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(&r.cand_logits));
    r.m.candidate_logits = .{ .rows = rig.n_tokens, .vocab = 2 * rig.vocab, .values = .{ .bf16 = as_u16 } };
    try r.expectRefused(error.LogitDtypeMismatch);
    const half = as_u16[0..rig.n_logits];
    r.m.candidate_logits = .{ .rows = rig.n_tokens, .vocab = rig.vocab, .values = .{ .bf16 = half } };
    try r.expectRefused(error.LogitDtypeMismatch);
    const shapes = [_][2]u64{ .{ 149, 64 }, .{ 151, 64 }, .{ 150, 63 }, .{ 150, 65 }, .{ 75, 128 }, .{ 300, 32 } };
    for (shapes) |s| {
        r.m.candidate_logits = .{ .rows = s[0], .vocab = s[1], .values = .{ .f32 = &r.cand_logits } };
        try r.expectRefused(error.LogitShapeMismatch);
        r.m.candidate_logits = rig.trace(&r.cand_logits);
        r.m.baseline_logits = .{ .rows = s[0], .vocab = s[1], .values = .{ .f32 = &r.base_logits } };
        try r.expectRefused(error.LogitShapeMismatch);
        r.m.baseline_logits = rig.trace(&r.base_logits);
    }
    r.m.candidate_logits = rig.trace(r.cand_logits[0 .. rig.n_logits - 1]);
    try r.expectRefused(error.LogitShapeMismatch);
    var long: [rig.n_logits + 1]f32 = undefined;
    @memcpy(long[0..rig.n_logits], &r.base_logits);
    r.m.candidate_logits = rig.trace(&long);
    try r.expectRefused(error.LogitShapeMismatch);
    r.m.candidate_logits = .{ .rows = std.math.maxInt(u64), .vocab = 2, .values = .{ .f32 = &r.cand_logits } };
    try r.expectRefused(error.LogitShapeMismatch);
    r.m.candidate_logits = rig.trace(&r.cand_logits);
    r.m.baseline_tokens = r.tokens[0..149];
    r.m.candidate_tokens = r.tokens[0..149];
    try r.expectRefused(error.LogitShapeMismatch);
}

test "a shape whose element count wraps u64 is refused, not matched modulo 2^64" {
    const none: []const f32 = &.{};
    const wrap: logits.Trace = .{ .rows = 1 << 63, .vocab = 2, .values = .{ .f32 = none } };
    var at: logits.Mismatch = .{};
    try testing.expectError(error.LogitShapeMismatch, logits.compare(wrap, wrap, 1 << 63, 2, &at));
    try testing.expectEqual(@as(?u64, null), wrap.byteLen());
    const one = [_]f32{1.5};
    const fits: logits.Trace = .{ .rows = 1, .vocab = 1, .values = .{ .f32 = &one } };
    try logits.compare(fits, fits, 1, 1, &at);
}

test "a token outside the plan's vocab is refused before any logit is read" {
    var r: Rig = undefined;
    try r.init();
    var toks = r.tokens;
    toks[42] = rig.vocab;
    r.m.baseline_tokens = &toks;
    r.m.candidate_tokens = &toks;
    r.m.baseline_logits = null;
    var f: receipt.Failure = undefined;
    try testing.expectError(error.TokenOutOfVocab, r.verify(&f));
    try testing.expectEqual(@as(u64, 42), f.token_index);
    try testing.expectEqual(@as(?u32, rig.vocab), f.got);
    toks[42] = rig.vocab - 1;
    try r.expectRefused(error.MissingLogits);
}

test "bf16 and f16 traces: equal bits pass, 1 ULP or a sign bit is refused" {
    var a16 = [_]u16{ 0x3f80, 0xbf80, 0x0000, 0x7f80 };
    var b16 = a16;
    var at: logits.Mismatch = .{};
    const t = struct {
        fn bf(v: []const u16) logits.Trace {
            return .{ .rows = 2, .vocab = 2, .values = .{ .bf16 = v } };
        }
        fn hf(v: []const f16) logits.Trace {
            return .{ .rows = 2, .vocab = 2, .values = .{ .f16 = v } };
        }
    };
    try logits.compare(t.bf(&a16), t.bf(&b16), 2, 2, &at);
    b16[2] = 0x8000;
    try testing.expectError(error.LogitDivergence, logits.compare(t.bf(&a16), t.bf(&b16), 2, 2, &at));
    try testing.expectEqual(@as(u64, 2), at.index);
    b16[2] = 0;
    b16[0] = 0x3f81;
    try testing.expectError(error.LogitDivergence, logits.compare(t.bf(&a16), t.bf(&b16), 2, 2, &at));
    b16[0] = 0x7f81;
    try testing.expectError(error.NanLogit, logits.compare(t.bf(&a16), t.bf(&b16), 2, 2, &at));
    var h: [4]f16 = .{ 1.0, -2.5, 0.0, std.math.inf(f16) };
    var g = h;
    try logits.compare(t.hf(&h), t.hf(&g), 2, 2, &at);
    g[1] = @bitCast(@as(u16, @bitCast(h[1])) - 1);
    try testing.expectError(error.LogitDivergence, logits.compare(t.hf(&h), t.hf(&g), 2, 2, &at));
    try testing.expectEqual(@as(u32, 0xc100), at.expected_bits);
    try testing.expectEqual(@as(u32, 0xc0ff), at.got_bits);
    g[1] = h[1];
    g[3] = @bitCast(@as(u16, 0x7c01));
    try testing.expectError(error.NanLogit, logits.compare(t.hf(&h), t.hf(&g), 2, 2, &at));
    try testing.expectError(error.LogitDtypeMismatch, logits.compare(t.hf(&h), t.bf(&a16), 2, 2, &at));
}

test "the logit digest binds dtype, both dims and every bit, and the seal carries it" {
    var r: Rig = undefined;
    try r.init();
    const seal = try r.verify(null);
    const want = "536a68d6f41429d7677861c74e521f2490459784e8a1b96df2238e0891e08430";
    try testing.expectEqualStrings(want, &std.fmt.bytesToHex(seal.logit_sha256, .lower));
    try testing.expectEqual(logits.Dtype.f32, seal.logit_dtype);
    try testing.expectEqual(@as(u64, 150), seal.logit_rows);
    try testing.expectEqual(@as(u64, 64), seal.logit_vocab);
    try testing.expectEqual(@as(u64, 150 * 64 * 4), seal.logit_bytes);
    const base = logits.digest(rig.trace(&r.base_logits));
    const reshaped = logits.digest(.{ .rows = 75, .vocab = 128, .values = .{ .f32 = &r.base_logits } });
    try testing.expect(!std.mem.eql(u8, &base, &reshaped));
    for ([_]usize{ 0, 4799, rig.n_logits - 1 }) |i| {
        r.cand_logits = r.base_logits;
        r.cand_logits[i] = nextUp(r.cand_logits[i]);
        try testing.expect(!std.mem.eql(u8, &base, &logits.digest(rig.trace(&r.cand_logits))));
    }
    const bits = [_]u16{ 0x3c00, 0x4000 };
    const half: [2]f16 = @bitCast(bits);
    const as_bf = logits.digest(.{ .rows = 1, .vocab = 2, .values = .{ .bf16 = &bits } });
    const as_f16 = logits.digest(.{ .rows = 1, .vocab = 2, .values = .{ .f16 = &half } });
    try testing.expect(!std.mem.eql(u8, &as_bf, &as_f16));
}

test "a bf16 trace seals with its own dtype and byte count" {
    var r: Rig = undefined;
    try r.init();
    var bf: [rig.n_logits]u16 = undefined;
    for (&bf, r.base_logits) |*b, x| b.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    const t: logits.Trace = .{ .rows = rig.n_tokens, .vocab = rig.vocab, .values = .{ .bf16 = &bf } };
    r.m.baseline_logits = t;
    r.m.candidate_logits = t;
    const seal = try r.verify(null);
    try testing.expectEqual(logits.Dtype.bf16, seal.logit_dtype);
    try testing.expectEqual(@as(u64, rig.n_logits * 2), seal.logit_bytes);
    try testing.expectEqualSlices(u8, &logits.digest(t), &seal.logit_sha256);
}
