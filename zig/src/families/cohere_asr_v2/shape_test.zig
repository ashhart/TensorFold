//! Request admission against both released configs: exact plans, the encoder's own mask lengths, named refusals.
const std = @import("std");
const cfg = @import("config.zig");
const shape = @import("shape.zig");
const encoder = @import("encoder.zig");
const t = std.testing;

const big = @embedFile("fixtures/transcribe-2.0.config.json");
const nano = @embedFile("fixtures/transcribe-2.0-nano.config.json");

fn load(json: []const u8) !cfg.Config {
    var p: cfg.Problem = .{};
    return cfg.parse(t.allocator, json, &p);
}

fn plan(c: cfg.Config, r: shape.Request, limits: shape.Limits) !shape.Plan {
    var p: shape.Problem = .{};
    return shape.admit(c, r, limits, &p) catch |e| {
        std.debug.print("refused: {s}\n", .{p.text()});
        return e;
    };
}

fn expectRefused(c: cfg.Config, r: shape.Request, limits: shape.Limits, want: shape.Error, part: []const u8) !void {
    var p: shape.Problem = .{};
    if (shape.admit(c, r, limits, &p)) |_| return error.Admitted else |e| {
        if (e != want or std.mem.indexOf(u8, p.text(), part) == null) {
            std.debug.print("got {s} \"{s}\", want {s} naming \"{s}\"\n", .{ @errorName(e), p.text(), @errorName(want), part });
            return error.WrongRefusal;
        }
    }
}

test "cohere_asr_v2 shape: a padded two-item batch on both releases sizes every buffer exactly" {
    const r: shape.Request = .{ .mel_frames = &.{ 3000, 1600 }, .prompt = 9, .new_tokens = 439, .alignment = true };
    const want_big: shape.Plan = .{
        .batch = 2,
        .mel_frames = 3000,
        .frames = 375,
        .positions = 448,
        .mel = 768_000,
        .encoder_hidden = 960_000,
        .encoder_scores = 2_250_000,
        .cross_kv = 12_288_000,
        .self_kv = 7_340_032,
        .prefill_logits = 294_912,
        .step_logits = 32_768,
        .timestamp_logits = 11_223_750,
        .boundary_logits = 12_000,
    };
    const got_big = try plan(try load(big), r, .{});
    try t.expectEqual(want_big, got_big);
    try t.expectEqual(@as(u64, 35_169_462), try got_big.elements());
    var want_nano = want_big;
    want_nano.encoder_hidden = 576_000;
    want_nano.cross_kv = 6_144_000;
    want_nano.self_kv = 3_670_016;
    const got_nano = try plan(try load(nano), r, .{});
    try t.expectEqual(want_nano, got_nano);
    try t.expectEqual(@as(u64, 24_971_446), try got_nano.elements());
}

test "cohere_asr_v2 shape: item order and repeats never change the plan, and alignment off drops only its heads" {
    const c = try load(big);
    const a = try plan(c, .{ .mel_frames = &.{ 1600, 3000, 7 }, .prompt = 4, .new_tokens = 60, .alignment = true }, .{});
    const b = try plan(c, .{ .mel_frames = &.{ 7, 1600, 3000 }, .prompt = 4, .new_tokens = 60, .alignment = true }, .{});
    try t.expectEqual(a, b);
    try t.expectEqual(a, try plan(c, .{ .mel_frames = &.{ 7, 1600, 3000 }, .prompt = 4, .new_tokens = 60, .alignment = true }, .{}));
    var off = try plan(c, .{ .mel_frames = &.{ 1600, 3000, 7 }, .prompt = 4, .new_tokens = 60 }, .{});
    try t.expectEqual(@as(u64, 0), off.timestamp_logits + off.boundary_logits);
    off.timestamp_logits = a.timestamp_logits;
    off.boundary_logits = a.boundary_logits;
    try t.expectEqual(a, off);
}

test "cohere_asr_v2 shape: per-item encoder frames are the encoder's own float mask lengths" {
    for ([_][]const u8{ big, nano }) |json| {
        const c = try load(json);
        for (1..4097) |n| try t.expectEqual(@as(u64, encoder.maskLength(c.encoder, n)), shape.validFrames(c, @intCast(n)));
        try t.expectEqual(@as(u64, 0), shape.validFrames(c, 0));
        try t.expectEqual(@as(u64, 1), shape.validFrames(c, 1));
        try t.expectEqual(@as(u64, 200), shape.validFrames(c, 1600));
    }
}

test "cohere_asr_v2 shape: positions up to max_position_embeddings are admitted and one past is refused" {
    const c = try load(big);
    const edge = try plan(c, .{ .mel_frames = &.{100}, .prompt = 4000, .new_tokens = 96 }, .{});
    try t.expectEqual(@as(u64, c.decoder.max_pos), edge.positions);
    try expectRefused(c, .{ .mel_frames = &.{100}, .prompt = 4000, .new_tokens = 97 }, .{}, error.TooLong, "4097 positions, past max_position_embeddings 4096");
    try expectRefused(c, .{ .mel_frames = &.{100}, .prompt = std.math.maxInt(u32), .new_tokens = std.math.maxInt(u32) }, .{}, error.TooLong, "max_position_embeddings");
}

test "cohere_asr_v2 shape: empty, silent, oversized and over-budget requests refuse by name" {
    const c = try load(big);
    const ok: shape.Request = .{ .mel_frames = &.{ 3000, 1600 }, .prompt = 9, .new_tokens = 439, .alignment = true };
    try expectRefused(c, .{ .mel_frames = &.{}, .prompt = 9, .new_tokens = 1 }, .{}, error.NoAudio, "no audio");
    try expectRefused(c, .{ .mel_frames = &.{ 3000, 0 }, .prompt = 9, .new_tokens = 1 }, .{}, error.NoAudio, "item 1 has 0 mel frames");
    try expectRefused(c, ok, .{ .max_batch = 1 }, error.TooLong, "batch 2 is past the limit 1");
    try expectRefused(c, ok, .{ .max_mel_frames = 2999 }, error.TooLong, "item 0 has 3000 mel frames, past the limit 2999");
    _ = try plan(c, ok, .{ .max_mel_frames = 3000 });
    try expectRefused(c, .{ .mel_frames = &.{3000}, .prompt = 0, .new_tokens = 1 }, .{}, error.BadRequest, "prompt is empty");
    try expectRefused(c, .{ .mel_frames = &.{3000}, .prompt = 1, .new_tokens = 0 }, .{}, error.BadRequest, "new_tokens is 0");
    _ = try plan(c, ok, .{ .max_elements = 35_169_462 });
    try expectRefused(c, ok, .{ .max_elements = 35_169_461 }, error.OverBudget, "needs 35169462 elements, past the budget 35169461");
    var huge = c;
    huge.encoder.heads = std.math.maxInt(u32);
    const wide: [8]u32 = @splat(shape.exact_mel_frames);
    try expectRefused(huge, .{ .mel_frames = &wide, .prompt = 1, .new_tokens = 1 }, .{}, error.Overflow, "the encoder attention scores overflow");
}

test "cohere_asr_v2 shape: valid and physical frames agree up to 2^24 mel frames; past it refuses at any raised limit" {
    for ([_][]const u8{ big, nano }) |json| {
        const c = try load(json);
        var n: u32 = 1;
        while (n <= shape.exact_mel_frames) : (n += 1) try t.expectEqual(shape.physicalFrames(c, n), shape.validFrames(c, n));
        const edge = shape.exact_mel_frames;
        _ = try plan(c, .{ .mel_frames = &.{edge}, .prompt = 1, .new_tokens = 1 }, .{});
        _ = try plan(c, .{ .mel_frames = &.{edge}, .prompt = 1, .new_tokens = 1 }, .{ .max_mel_frames = std.math.maxInt(u32) });
        for ([_]u32{ edge + 1, edge + 3, std.math.maxInt(u32) }) |past| {
            const r: shape.Request = .{ .mel_frames = &.{ 100, past }, .prompt = 1, .new_tokens = 1 };
            try expectRefused(c, r, .{}, error.TooLong, "past the limit 16777216");
            try expectRefused(c, r, .{ .max_mel_frames = std.math.maxInt(u32) }, error.TooLong, "item 1 has");
            try expectRefused(c, r, .{ .max_mel_frames = std.math.maxInt(u32) }, error.TooLong, "past the 16777216 the encoder's FP32 mask counts exactly");
        }
    }
    // the divergence the bound keeps out: one mel frame past 2^24, integer extent 2,097,153 against FP32 2,097,152
    const c = try load(big);
    try t.expectEqual(@as(u64, 2_097_153), shape.physicalFrames(c, shape.exact_mel_frames + 1));
    try t.expectEqual(@as(u64, 2_097_152), shape.validFrames(c, shape.exact_mel_frames + 1));
}

test "cohere_asr_v2 shape: a batch length is counted exactly to u32 max and refused by name one past it" {
    var p: shape.Problem = .{};
    const max: usize = std.math.maxInt(u32);
    try t.expectEqual(@as(u32, 0), try shape.batchCount(0, &p));
    try t.expectEqual(@as(u32, std.math.maxInt(u32)), try shape.batchCount(max, &p));
    for ([_]usize{ max + 1, max * 2, std.math.maxInt(usize) }) |len| {
        try t.expectError(error.TooLong, shape.batchCount(len, &p));
        try t.expect(std.mem.indexOf(u8, p.text(), "past the 4294967295 items a plan counts") != null);
    }
}

test "cohere_asr_v2 shape: a prompt opens with decoder_start_token_id and stays inside the vocabulary" {
    const c = try load(big);
    var p: shape.Problem = .{};
    try shape.admitPrompt(c, &.{ 13764, 5, 16383 }, &p);
    try t.expectError(error.BadRequest, shape.admitPrompt(c, &.{}, &p));
    try t.expectError(error.BadRequest, shape.admitPrompt(c, &.{ 4, 5 }, &p));
    try t.expectEqualStrings("prompt: opens with 4, not decoder_start_token_id 13764", p.text());
    try t.expectError(error.BadRequest, shape.admitPrompt(c, &.{ 13764, 16384 }, &p));
    try t.expectEqualStrings("prompt: token 1 is 16384, past the 16384-token vocabulary", p.text());
}
