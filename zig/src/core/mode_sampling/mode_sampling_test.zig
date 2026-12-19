const std = @import("std");
const d = @import("defaults.zig");
const r = @import("resolve.zig");
const t = std.testing;
const a = t.allocator;

const standard: d.SamplingDefaults = .{
    .temperature = 0.7,
    .top_p = 0.8,
    .top_k = 20,
    .min_p = 0.05,
    .repetition_penalty = 1.1,
    .presence_penalty = 1.5,
    .frequency_penalty = -0.25,
};
const thinking: d.SamplingDefaults = .{
    .temperature = 1.0,
    .top_p = 0.95,
    .top_k = 40,
    .min_p = 0.1,
    .repetition_penalty = 0.9,
    .presence_penalty = -1.0,
    .frequency_penalty = 0.5,
};
const card: d.CardDefaults = .{ .standard = standard, .thinking = thinking };

fn expectFields(expected: d.SamplingDefaults, actual: r.ResolvedSampling) !void {
    inline for (@typeInfo(d.SamplingDefaults).@"struct".field_names) |field| {
        try t.expectEqual(@field(expected, field).?, @field(actual, field));
    }
}

test "omitted fields select only the active mode" {
    for ([_]d.Mode{ .standard, .thinking }) |mode| {
        var got = try r.resolve(a, .{}, card, mode);
        defer got.deinit(a);
        try expectFields(card.forMode(mode), got);
    }
    var isolated = try r.resolve(a, .{}, .{ .thinking = thinking }, .standard);
    defer isolated.deinit(a);
    try t.expectEqualDeep(r.ResolvedSampling{}, isolated);
}

test "every explicit field wins independently, including greedy and disabled filters and penalties" {
    const explicit: d.SamplingDefaults = .{
        .temperature = 0,
        .top_p = 1,
        .top_k = 0,
        .min_p = 0,
        .repetition_penalty = 1,
        .presence_penalty = 0,
        .frequency_penalty = 0,
    };
    inline for (@typeInfo(d.SamplingDefaults).@"struct".field_names) |field| {
        var request: r.RequestOverrides = .{};
        @field(request.sampling, field) = @field(explicit, field);
        for ([_]d.Mode{ .standard, .thinking }) |mode| {
            var got = try r.resolve(a, request, card, mode);
            defer got.deinit(a);
            var expected = card.forMode(mode);
            @field(expected, field) = @field(explicit, field);
            try expectFields(expected, got);
        }
    }
    var got = try r.resolve(a, .{ .sampling = explicit }, card, .thinking);
    defer got.deinit(a);
    try t.expectEqualDeep(r.ResolvedSampling{}, got);
}

test "absent metadata and omitted request retain neutral server values" {
    const empty = try d.parseMetadata(a, null);
    var got = try r.resolve(a, .{}, empty, .thinking);
    defer got.deinit(a);
    try t.expectEqualDeep(r.ResolvedSampling{}, got);
    const config = try d.parseGenerationConfig(a, "{\"temperature\":null,\"top_p\":null,\"extra\":123}");
    try t.expectEqualDeep(d.CardDefaults{}, config);
}

test "JSON common values and sparse per-mode overlays preserve all seven fields" {
    const config = try d.parseGenerationConfig(a,
        \\{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.05,
        \\ "repetition_penalty":1.1,"presence_penalty":1.5,"frequency_penalty":-0.25,
        \\ "mode_sampling":{"standard":{"top_k":null},"thinking":{"temperature":1,"top_k":40}}}
    );
    try t.expectEqualDeep(standard, config.standard);
    var expected = standard;
    expected.temperature = 1;
    expected.top_k = 40;
    try t.expectEqualDeep(expected, config.thinking);
    var greedy = try r.resolve(a, .{ .sampling = .{ .temperature = 0 } }, config, .thinking);
    defer greedy.deinit(a);
    try t.expectEqual(@as(f64, 0), greedy.temperature);
    try t.expectEqual(@as(u32, 40), greedy.top_k);
}

test "checkpoint metadata overlays generation defaults for each mode without cross-mode leakage" {
    const config = try d.parseMetadata(a,
        \\{"generation_config":{"temperature":0.5,"top_p":0.9,
        \\ "mode_sampling":{"thinking":{"temperature":1}}},
        \\ "mode_sampling":{"standard":{"top_p":0.8},"thinking":{"min_p":0.1}}}
    );
    try t.expectEqual(@as(?f64, 0.5), config.standard.temperature);
    try t.expectEqual(@as(?f64, 0.8), config.standard.top_p);
    try t.expectEqual(@as(?f64, null), config.standard.min_p);
    try t.expectEqual(@as(?f64, 1), config.thinking.temperature);
    try t.expectEqual(@as(?f64, 0.9), config.thinking.top_p);
    try t.expectEqual(@as(?f64, 0.1), config.thinking.min_p);
    try t.expectEqualDeep(d.CardDefaults{}, try d.parseMetadata(a, "{\"generation_config\":null}"));
}

test "invalid JSON, duplicate fields, shapes, numeric types and inactive mode values fail closed" {
    const invalid = [_][]const u8{
        "",                                                        "{",                                                     "[]",                            "null",                                 "1",
        "{\"temperature\":0,\"temperature\":1}",                   "{\"temperature\":\"NaN\"}",                             "{\"temperature\":NaN}",         "{\"top_p\":Infinity}",                 "{\"temperature\":\"0.5\"}",
        "{\"temperature\":true}",                                  "{\"temperature\":{}}",                                  "{\"temperature\":-0.01}",       "{\"temperature\":1e999}",              "{\"top_p\":0}",
        "{\"top_p\":-1}",                                          "{\"top_p\":1.0000000001}",                              "{\"min_p\":-0.1}",              "{\"min_p\":1.0000000001}",             "{\"top_k\":-1}",
        "{\"top_k\":1.5}",                                         "{\"top_k\":1.0}",                                       "{\"top_k\":4294967296}",        "{\"top_k\":1e999}",                    "{\"top_k\":\"20\"}",
        "{\"repetition_penalty\":0}",                              "{\"repetition_penalty\":-1}",                           "{\"repetition_penalty\":1e39}", "{\"repetition_penalty\":1e-50}",       "{\"presence_penalty\":2.00000001}",
        "{\"frequency_penalty\":-2.00000001}",                     "{\"frequency_penalty\":1e999}",                         "{\"mode_sampling\":[]}",        "{\"mode_sampling\":{\"unknown\":{}}}", "{\"mode_sampling\":{\"standard\":false}}",
        "{\"mode_sampling\":{\"thinking\":{\"temperature\":-1}}}", "{\"mode_sampling\":{\"thinking\":{},\"thinking\":{}}}",
    };
    for (invalid) |input| {
        if (d.parseGenerationConfig(a, input)) |_| return error.AcceptedInvalidConfig else |_| {}
    }
    try t.expectError(error.ExpectedObject, d.parseMetadata(a, "{\"generation_config\":[]} "));
    try t.expectError(error.InvalidTemperature, d.parseMetadata(
        a,
        "{\"generation_config\":{\"temperature\":-1},\"mode_sampling\":{\"standard\":{\"temperature\":0}}}",
    ));
}

test "numeric boundaries and signed zeros survive parsing" {
    const config = try d.parseGenerationConfig(a,
        \\{"temperature":-0.0,"top_p":1,"top_k":4294967295,"min_p":-0.0,
        \\ "repetition_penalty":0.5,"presence_penalty":-2,"frequency_penalty":2}
    );
    try t.expectEqual(@as(u64, 0x8000000000000000), @as(u64, @bitCast(config.standard.temperature.?)));
    try t.expectEqual(@as(u64, 0x8000000000000000), @as(u64, @bitCast(config.standard.min_p.?)));
    try t.expectEqual(@as(?u32, std.math.maxInt(u32)), config.standard.top_k);
    try t.expectEqual(@as(?f32, -2), config.standard.presence_penalty);
    try t.expectEqual(@as(?f32, 2), config.standard.frequency_penalty);
}

test "typed requests and cards reject non-finite fields even when overridden or inactive" {
    inline for (@typeInfo(d.SamplingDefaults).@"struct".field_names) |field| {
        if (comptime !std.mem.eql(u8, field, "top_k")) {
            const T = @typeInfo(@FieldType(d.SamplingDefaults, field)).optional.child;
            for ([_]T{ std.math.nan(T), std.math.inf(T), -std.math.inf(T) }) |bad| {
                var invalid: d.SamplingDefaults = .{};
                @field(invalid, field) = bad;
                if (r.resolve(a, .{ .sampling = invalid }, card, .standard)) |got| {
                    var owned = got;
                    owned.deinit(a);
                    return error.AcceptedInvalidRequest;
                } else |_| {}
                if (r.resolve(a, .{ .sampling = standard }, .{ .thinking = invalid }, .standard)) |got| {
                    var owned = got;
                    owned.deinit(a);
                    return error.AcceptedInvalidCard;
                } else |_| {}
            }
        }
    }
    try t.expectError(error.InvalidTemperature, r.resolve(a, .{ .sampling = .{ .temperature = -1 } }, .{}, .standard));
    try t.expectError(error.InvalidTopP, r.resolve(a, .{ .sampling = .{ .top_p = 0 } }, .{}, .standard));
    try t.expectError(error.InvalidMinP, r.resolve(a, .{ .sampling = .{ .min_p = 2 } }, .{}, .standard));
    try t.expectError(error.InvalidRepetition, r.resolve(a, .{ .sampling = .{ .repetition_penalty = 0 } }, .{}, .standard));
    try t.expectError(error.InvalidAdditivePenalty, r.resolve(a, .{ .sampling = .{ .presence_penalty = 3 } }, .{}, .standard));
}

test "bias sorting deduplicates exact bits without modifying or borrowing the request" {
    var input = [_]r.BiasEntry{
        .{ .token_id = 9, .bias = -100 }, .{ .token_id = 2, .bias = 100 },
        .{ .token_id = 9, .bias = -100 }, .{ .token_id = 0, .bias = -0.0 },
    };
    var got = try r.resolve(a, .{ .logit_bias = &input }, .{}, .standard);
    defer got.deinit(a);
    try t.expectEqual(@as(usize, 3), got.logit_bias.len);
    try t.expectEqual(@as(u32, 0), got.logit_bias[0].token_id);
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(got.logit_bias[0].bias)));
    try t.expectEqual(@as(u32, 2), got.logit_bias[1].token_id);
    try t.expectEqual(@as(u32, 9), input[0].token_id);
    input[0].bias = 50;
    try t.expectEqual(@as(f32, -100), got.logit_bias[2].bias);
}

test "bias conflicts include distinct signed zero bits and every non-finite bias is rejected" {
    for ([_]f32{ 1, -0.0 }) |conflict| {
        try t.expectError(error.ConflictingBias, r.canonicalizeBias(a, &.{
            .{ .token_id = 2, .bias = 0 }, .{ .token_id = 2, .bias = conflict },
        }));
    }
    for ([_]f32{ -100.01, 100.01, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try t.expectError(error.InvalidBias, r.canonicalizeBias(a, &.{.{ .token_id = 0, .bias = bad }}));
    }
}

test "digest matches independent little-endian SHA256 vector and covers maximum token ID" {
    var fields = standard;
    fields.top_p = 0.9;
    fields.top_k = 40;
    var got = try r.resolve(a, .{ .sampling = fields, .logit_bias = &.{
        .{ .token_id = std.math.maxInt(u32), .bias = 100 },
        .{ .token_id = 7, .bias = -0.0 },
        .{ .token_id = 0, .bias = -100 },
    } }, .{}, .standard);
    defer got.deinit(a);
    const hex = std.fmt.bytesToHex(try got.digest(), .lower);
    try t.expectEqualStrings("1b01ee195154ef0698bb969a9878d907fde9bf33c700b38c8cfbcf207fbfaf88", &hex);
}

test "all scalar bits, bias bits, token IDs and pair count participate in the digest" {
    var got = try r.resolve(a, .{}, card, .standard);
    defer got.deinit(a);
    const digest = try got.digest();
    inline for (@typeInfo(d.SamplingDefaults).@"struct".field_names) |field| {
        var changed = got;
        const T = @TypeOf(@field(changed, field));
        const U = if (T == f64) u64 else u32;
        if (comptime T == u32) {
            @field(changed, field) ^= 1;
        } else {
            @field(changed, field) = @bitCast(@as(U, @bitCast(@field(changed, field))) ^ 1);
        }
        try t.expectError(error.SamplingMismatch, changed.assertDigest(digest));
    }
    var biases = [_]r.BiasEntry{.{ .token_id = 1, .bias = 0.5 }};
    var with_bias = got;
    with_bias.logit_bias = &biases;
    const biased = try with_bias.digest();
    biases[0].bias = @bitCast(@as(u32, @bitCast(biases[0].bias)) ^ 1);
    try t.expectError(error.SamplingMismatch, with_bias.assertDigest(biased));
    biases[0].bias = 0.5;
    biases[0].token_id = 2;
    try t.expectError(error.SamplingMismatch, with_bias.assertDigest(biased));
    try t.expectError(error.SamplingMismatch, got.assertDigest(biased));
}

test "canonical digest ignores mode and omission provenance but distinguishes signed zeros" {
    var from_card = try r.resolve(a, .{}, .{ .standard = standard }, .standard);
    defer from_card.deinit(a);
    var from_request = try r.resolve(a, .{ .sampling = standard }, .{}, .thinking);
    defer from_request.deinit(a);
    try from_request.assertDigest(try from_card.digest());
    const neutral: r.ResolvedSampling = .{};
    var negative_zero = neutral;
    negative_zero.temperature = -0.0;
    try t.expectError(error.SamplingMismatch, negative_zero.assertDigest(try neutral.digest()));
    negative_zero = neutral;
    negative_zero.logit_bias = &.{.{ .token_id = 0, .bias = -0.0 }};
    var positive_zero = negative_zero;
    positive_zero.logit_bias = &.{.{ .token_id = 0, .bias = 0.0 }};
    try t.expectError(error.SamplingMismatch, negative_zero.assertDigest(try positive_zero.digest()));
}

test "serial cached and drafted preparations share digest and exact FP32 row bits" {
    const input = [_]f32{ 0.1, -1.3, 1.1, -0.0, 3.25 };
    const seen = [_]bool{ true, true, true, false, false };
    const counts = [_]u32{ 1, 3, 0, 0, 10 };
    const expected = [_]u32{ 0xbe22e8b9, 0xc0051eb8, 0x3f666666, 0x80000000, 0xc2c43333 };
    const biases = [_]r.BiasEntry{
        .{ .token_id = 4, .bias = -100 }, .{ .token_id = 2, .bias = -0.1 },
        .{ .token_id = 0, .bias = 0.2 },  .{ .token_id = 4, .bias = -100 },
    };
    const fields: d.SamplingDefaults = .{ .repetition_penalty = 1.1, .presence_penalty = 0.35, .frequency_penalty = 0.1 };
    var serial = try r.resolve(a, .{ .sampling = fields, .logit_bias = &biases }, .{}, .standard);
    defer serial.deinit(a);
    var cached = try r.resolve(a, .{ .logit_bias = biases[0..3] }, .{ .thinking = fields }, .thinking);
    defer cached.deinit(a);
    const sorted = [_]r.BiasEntry{ biases[2], biases[1], biases[0] };
    var drafted = try r.resolve(a, .{ .sampling = fields, .logit_bias = &sorted }, .{}, .thinking);
    defer drafted.deinit(a);
    const digest = try serial.digest();
    for ([_]r.ResolvedSampling{ serial, cached, drafted }) |prepared| {
        try prepared.assertDigest(digest);
        var row = input;
        try prepared.apply(&row, &seen, &counts);
        for (row, expected) |value, bits| try t.expectEqual(bits, @as(u32, @bitCast(value)));
    }
}

test "penalty stages round in FP32 without fused multiply-add" {
    const config: r.ResolvedSampling = .{ .presence_penalty = -1, .frequency_penalty = 0.1 };
    var row = [_]f32{0};
    try config.apply(&row, &.{false}, &.{10});
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(row[0])));
    const fused = @mulAdd(f32, 0.1, 10, -1);
    try t.expect(fused != 0);
}

test "bias addition has one FP32 rounding and identity penalties preserve untouched bits" {
    var row = [_]f32{ 1, -0.0, -std.math.inf(f32) };
    try r.applyLogitBias(&.{.{ .token_id = 0, .bias = 0x1p-24 }}, &row);
    try t.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(row[0])));
    const before = row;
    try (r.ResolvedSampling{}).apply(&row, &.{ true, true, true }, &.{ 2, 1, 1 });
    try t.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&row));
}

test "invalid contracts and row bounds are rejected before any logit changes" {
    const invalid = [_]r.ResolvedSampling{
        .{ .temperature = -1 },
        .{ .logit_bias = &.{ .{ .token_id = 1, .bias = 1 }, .{ .token_id = 0, .bias = 2 } } },
        .{ .logit_bias = &.{ .{ .token_id = 0, .bias = 1 }, .{ .token_id = 0, .bias = 1 } } },
        .{ .logit_bias = &.{.{ .token_id = 0, .bias = std.math.nan(f32) }} },
    };
    for (invalid) |config| {
        var row = [_]f32{ 1, 2 };
        if (config.apply(&row, &.{ true, true }, &.{ 1, 2 })) |_| return error.AcceptedInvalidContract else |_| {}
        try t.expectEqualSlices(f32, &.{ 1, 2 }, &row);
        if (config.digest()) |_| return error.AcceptedInvalidDigest else |_| {}
    }
    var row = [_]f32{ 1, 2 };
    const bounds: r.ResolvedSampling = .{ .repetition_penalty = 2, .logit_bias = &.{
        .{ .token_id = 0, .bias = 1 }, .{ .token_id = 2, .bias = 2 },
    } };
    try t.expectError(error.BiasTokenOutOfRange, bounds.apply(&row, &.{ true, true }, &.{ 1, 2 }));
    try t.expectError(error.BiasTokenOutOfRange, r.applyLogitBias(bounds.logit_bias, &row));
    try t.expectError(error.HistoryLengthMismatch, bounds.apply(&row, &.{}, &.{ 1, 2 }));
    try t.expectEqualSlices(f32, &.{ 1, 2 }, &row);
    var empty: [0]f32 = .{};
    try (r.ResolvedSampling{}).apply(&empty, &.{}, &.{});
}

fn allocationScenario(allocator: std.mem.Allocator) !void {
    const config = try d.parseMetadata(allocator,
        \\{"generation_config":{"top_p":0.9},"mode_sampling":{"thinking":{"temperature":1}}}
    );
    var got = try r.resolve(allocator, .{ .logit_bias = &.{
        .{ .token_id = 2, .bias = 1 }, .{ .token_id = 0, .bias = 2 }, .{ .token_id = 2, .bias = 1 },
    } }, config, .thinking);
    defer got.deinit(allocator);
    _ = try got.digest();
}

test "all allocation failure points clean up JSON parsing and canonical bias ownership" {
    try t.checkAllAllocationFailures(a, allocationScenario, .{});
}
