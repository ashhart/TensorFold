//! Ergo reference arithmetic and unchanged shared shader bytes, without a device.
const std = @import("std");
const e = @import("ergo.zig");
const k = @import("kernels_ergo.zig");
const shared = @import("kernels_ops.zig");
const phase = @import("ergo_rope64.zig");
const weight_loader = @import("weights.zig");
const spv = @import("spv.zig");
const t = std.testing;

test "Ergo round: FP32 coefficients from FP64 trig precede BF16 rotated QK" {
    var v = [_]f32{ 1, 1 };
    e.interleavedRopeRef(&v, 1, 1_000_000, true);
    try t.expectEqualSlices(f32, &.{ -0.30078125, 1.3828125 }, &v);
}

test "Ergo round: QK scaling belongs before attention, not in its score multiplier" {
    const base: f32 = 1 / @sqrt(@as(f32, 128));
    try t.expectEqual(base, e.attentionScale(128, true, 1.25));
    try t.expectEqual(base, e.attentionScale(128, false, 1.25));
    if (comptime @hasDecl(e, "qkScale")) {
        try t.expectEqual(@as(f32, 1.1171875), e.qkScale(false, 1.25));
        const x: f32 = 1.03125;
        const got = e.scaleQkRef(x, e.qkScale(false, 1.25));
        try t.expectEqual(e.bf16RoundF32(x * @as(f32, 1.1171875)), got);
        try t.expectEqual(@as(f32, 1.1484375), got);
        try t.expect(got != e.bf16RoundF32(x * @sqrt(@as(f32, 1.25))));
        try t.expect(got != x * @sqrt(@as(f32, 1.25)));
    }
}

test "Ergo round: long phase separates FP64-to-FP32 coefficients from BF16 and FP32 trig" {
    var v: [128]f32 = @splat(0);
    v[2] = 1;
    v[3] = 1;
    e.interleavedRopeRef(&v, 1_048_575, 1_000_000, true);
    try t.expectEqualSlices(f32, &.{ 0.55859375, -1.296875 }, v[2..4]);
    const freq: f32 = @floatCast(1.0 / std.math.pow(f64, 1_000_000, 1.0 / 64.0));
    const angle = @as(f64, 1_048_575) * @as(f64, freq);
    const c: f32 = @floatCast(@cos(angle));
    const s: f32 = @floatCast(@sin(angle));
    const old_c = e.bf16RoundF32(c);
    const old_s = e.bf16RoundF32(s);
    try t.expectEqual(@as(f32, 0.5625), e.bf16RoundF32(old_c - old_s));
    const angle32: f32 = @as(f32, 1_048_575) * freq;
    try t.expectEqual(@as(f32, 0.55078125), e.bf16RoundF32(@cos(angle32) - @sin(angle32)));
    try t.expect(v[2] != e.bf16RoundF32(old_c - old_s));
    try t.expect(v[2] != e.bf16RoundF32(@cos(angle32) - @sin(angle32)));
}

test "Ergo round: reduced-interval FP64 trig narrows bit-exactly to FP32" {
    var misses32: usize = 0;
    for ([_]u32{ 0, 1, 42, 8191, 32769, 131071, 524287, 1048575 }) |pos| {
        for (0..64) |i| {
            const freq: f32 = @floatCast(1.0 / std.math.pow(f64, 1_000_000, @as(f64, @floatFromInt(i)) / 64));
            const angle = @as(f64, @floatFromInt(pos)) * @as(f64, freq);
            const cs = phase.trig(phase.Host{}, angle);
            try t.expectEqual(@as(f32, @floatCast(@cos(angle))), @as(f32, @floatCast(cs.cos)));
            try t.expectEqual(@as(f32, @floatCast(@sin(angle))), @as(f32, @floatCast(cs.sin)));
            const old_angle: f32 = @as(f32, @floatFromInt(pos)) * freq;
            misses32 += @intFromBool(@as(f32, @floatCast(cs.cos)) != @cos(old_angle));
        }
    }
    try t.expect(misses32 > 0);
}

test "Ergo round: phase qualification uses the actual weight-loader frequency table" {
    var c = std.mem.zeroes(@import("config.zig").ModelConfig);
    c.rope_dims = 128;
    c.rope_theta = 1_000_000;
    c.rope_type = .default;
    var f: [64]f32 = undefined;
    weight_loader.computeRopeInvFreqs(c, null, &f);
    for (f, 0..) |value, i| {
        const want: f32 = @floatCast(1.0 / std.math.pow(f64, 1_000_000, @as(f64, @floatFromInt(i)) / 64));
        try t.expectEqual(want, value);
    }
}

test "Ergo round: normalized and scaled router weights round back through BF16" {
    var ids: [2]u32 = undefined;
    var weights: [2]f32 = undefined;
    e.sigmoidTopkRouterRef(&.{ 0, 1 }, &.{ 0, 0 }, e.DEFAULT_ROUTED_SCALING_FACTOR, &ids, &weights);
    try t.expectEqualSlices(u32, &.{ 1, 0 }, &ids);
    try t.expectEqualSlices(f32, &.{ 1.6796875, 1.1484375 }, &weights);
}

test "Ergo round: router divides then multiplies before BF16 rounding" {
    const logits = [_]f32{ -5.85282039642334, 5.352944374084473 };
    var ids: [2]u32 = undefined;
    var weights: [2]f32 = undefined;
    e.sigmoidTopkRouterRef(&logits, &.{ 0, 0 }, e.DEFAULT_ROUTED_SCALING_FACTOR, &ids, &weights);
    try t.expectEqualSlices(u32, &.{ 1, 0 }, &ids);
    try t.expectEqualSlices(f32, &.{ 2.828125, 0.00811767578125 }, &weights);
    const p0: f32 = 1 / (1 + @exp(-logits[1]));
    const p1: f32 = 1 / (1 + @exp(-logits[0]));
    const sum: f32 = p0 + p1;
    const old_mult: f32 = e.DEFAULT_ROUTED_SCALING_FACTOR / sum;
    try t.expectEqual(@as(f32, 2.8125), e.bf16RoundF32(p0 * old_mult));
    try t.expect(weights[0] != e.bf16RoundF32(p0 * old_mult));
}

test "Ergo round: router epsilon is added to the denominator" {
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    e.sigmoidTopkRouterRef(&.{-60}, &.{0}, e.DEFAULT_ROUTED_SCALING_FACTOR, &ids, &weights);
    const p: f32 = 1 / (1 + @exp(@as(f32, 60)));
    const want = e.bf16RoundF32((p / (p + @as(f32, 1e-20))) * e.DEFAULT_ROUTED_SCALING_FACTOR);
    try t.expect(want > 0);
    try t.expectEqual(want, weights[0]);
}

fn record(name: []const u8, words: []u32) !void {
    defer t.allocator.free(words);
    try spv.validateModule(words);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(words), &digest, .{});
    std.debug.print("SHADER {s} words={d} sha={s}\n", .{ name, words.len, std.fmt.bytesToHex(digest, .lower) });
    var rows = std.mem.tokenizeScalar(u8, @embedFile("ergo_shader_goldens.tsv"), '\n');
    while (rows.next()) |row| {
        var cols = std.mem.splitScalar(u8, row, '\t');
        if (std.mem.eql(u8, cols.next().?, name)) return t.expectEqualStrings(cols.next().?, &std.fmt.bytesToHex(digest, .lower));
    }
    return error.MissingShaderGolden;
}

test "Ergo round: generated shader identities" {
    try record("ergo-rms", try k.spvErgoRmsNormBf16(t.allocator));
    try record("ergo-residual", try k.spvErgoResidualNorm(t.allocator));
    try record("ergo-qk", try k.spvErgoQkNormInterleavedRope(t.allocator));
    try record("ergo-router", try k.spvErgoSigmoidTopkRouter(t.allocator));
    try record("ergo-relu", try k.spvErgoRelu2(t.allocator));
    try record("ergo-expert", try k.spvErgoExpertRmsNormSum(t.allocator));
}

test "Ergo round: unchanged shared shader identities" {
    try record("shared-rms", try shared.buildRmsNorm(t.allocator, .bf16));
    try record("shared-rope", try shared.buildRopeKvWrite(t.allocator));
    try record("shared-decode", try shared.buildGqaDecodeAttn(t.allocator));
    try record("shared-prefill", try shared.buildGqaPrefillAttn(t.allocator));
}
