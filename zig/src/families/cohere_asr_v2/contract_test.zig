//! The Day-0 contract around config.json: detection that leaves other models alone, the front end and its refusals.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");
const detect = @import("detect.zig");
const frontend = @import("frontend.zig");
const fixture = @import("fixture.zig");
const t = std.testing;

const big = @embedFile("fixtures/transcribe-2.0.config.json");
const nano = @embedFile("fixtures/transcribe-2.0-nano.config.json");

/// Top levels of other model families as their config.json files give them, and text that is no config at all.
const others = [_][]const u8{
    \\{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 151936}
    ,
    \\{"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 2688}
    ,
    \\{"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper", "num_mel_bins": 128}
    ,
    \\{"model_type": "speech-encoder-decoder", "encoder": {"model_type": "wav2vec2"}, "decoder": {"model_type": "bert"}}
    ,
    \\{"architectures": ["CohereForCausalLM"], "model_type": "cohere", "vocab_size": 256000}
    ,
    \\{"architectures": ["Cohere2ForCausalLM"], "model_type": "cohere2"}
    ,
    \\{"model_type": 7, "architectures": "CohereAsrV2ForConditionalGeneration", "encoder_config": []}
    ,
    "",
    "{\"model_type\": ",
    "[\"cohere_asr_v2\"]",
    "\"cohere_asr_v2\"",
    "{}",
};

fn kindOf(json: []const u8) !detect.Kind {
    return detect.detect(t.allocator, json);
}

test "both releases and both synthetic checkpoints are detected as v2, and their configs are admitted" {
    for ([_][]const u8{ big, nano, fixture.tiny, fixture.flipped }) |json| {
        try t.expectEqual(detect.Kind.v2, try kindOf(json));
        _ = try fixture.parse(json);
    }
    try t.expectEqual(detect.Kind.v2, try kindOf("{\"model_type\": \"cohere_asr_v2\"}"));
    try t.expectEqual(detect.Kind.v2, try kindOf("{\"architectures\": [\"CohereAsrV2ForConditionalGeneration\"]}"));
    try t.expectEqual(detect.Kind.v2, try kindOf("{\"encoder_config\": {\"model_type\": \"cohere_asr_v2_encoder\"}}"));
    try t.expect(detect.refusal(.v2) != null);
}

test "v1 is detected by its model_type or class, and parse refuses it by name" {
    const v1 = [_][]const u8{
        "{\"model_type\": \"cohere_asr\", \"architectures\": [\"CohereAsrForConditionalGeneration\"]}",
        "{\"model_type\": \"cohere_asr\"}",
        "{\"architectures\": [\"CohereAsrForConditionalGeneration\"]}",
    };
    for (v1) |json| {
        try t.expectEqual(detect.Kind.v1, try kindOf(json));
        var p: cfg.Problem = .{};
        // without a model_type the parser refuses its absence first
        const want: anyerror = if (std.mem.indexOf(u8, json, "model_type") != null) error.NotCohereAsrV2 else error.BadConfig;
        try t.expectError(want, cfg.parse(t.allocator, json, &p));
    }
    try t.expect(std.mem.indexOf(u8, detect.refusal(.v1).?, "v1") != null);
}

test "markers that disagree are conflicting, never v2: parse refuses each such config" {
    const mixed = [_][]const u8{
        "{\"model_type\": \"cohere_asr_v2\", \"architectures\": [\"LlamaForCausalLM\"]}",
        "{\"model_type\": \"llama\", \"encoder_config\": {\"model_type\": \"cohere_asr_v2_encoder\"}}",
        "{\"model_type\": \"cohere_asr_v2\", \"architectures\": [\"CohereAsrForConditionalGeneration\"]}",
        "{\"model_type\": \"cohere_asr\", \"encoder_config\": {\"model_type\": \"cohere_asr_v2_encoder\"}}",
        "{\"model_type\": \"cohere_asr_v2\", \"architectures\": [\"CohereAsrV2ForConditionalGeneration\", \"X\"]}",
        "{\"model_type\": \"cohere_asr_v2\", \"encoder_config\": {\"model_type\": \"parakeet_encoder\"}}",
    };
    for (mixed) |json| {
        try t.expectEqual(detect.Kind.conflicting, try kindOf(json));
        var p: cfg.Problem = .{};
        if (cfg.parse(t.allocator, json, &p)) |_| return error.Admitted else |_| {}
    }
    try t.expect(std.mem.indexOf(u8, detect.refusal(.conflicting).?, "must agree") != null);
}

test "other families and text that is no config are left alone: other, with no refusal" {
    for (others) |json| {
        try t.expectEqual(detect.Kind.other, try kindOf(json));
        var p: cfg.Problem = .{};
        if (cfg.parse(t.allocator, json, &p)) |_| return error.Admitted else |_| {}
    }
    try t.expectEqual(@as(?[]const u8, null), detect.refusal(.other));
}

test "detection never leaks and reports only OutOfMemory when allocation fails" {
    for ([_][]const u8{ big, others[0], "{\"model_type\": " }) |json| {
        var fail: std.testing.FailingAllocator = .init(t.allocator, .{ .fail_index = 0 });
        if (detect.detect(fail.allocator(), json)) |k| {
            try t.expectEqual(detect.Kind.other, k); // the parser may fail before allocating
        } else |e| try t.expectEqual(error.OutOfMemory, e);
    }
}

fn front(json: []const u8, enc: cfg.Encoder) !frontend.Frontend {
    var p: frontend.Problem = .{};
    return frontend.parse(t.allocator, json, enc, &p) catch |e| {
        std.debug.print("refused: {s}\n", .{p.text()});
        return e;
    };
}

fn expectFrontRefused(json: []const u8, enc: cfg.Encoder, want: anyerror, part: []const u8) !void {
    var p: frontend.Problem = .{};
    if (frontend.parse(t.allocator, json, enc, &p)) |_| return error.Admitted else |e| {
        if (e != want or std.mem.indexOf(u8, p.text(), part) == null) {
            std.debug.print("got {s} \"{s}\", want {s} naming \"{s}\"\n", .{ @errorName(e), p.text(), @errorName(want), part });
            return error.WrongRefusal;
        }
    }
}

test "a 16 kHz, 128-mel front end is admitted for both releases; its featurizer is the Hub's extra 128 x 257 + 400" {
    const release =
        \\{"feature_extractor_type": "SequenceFeatureExtractor", "sampling_rate": 16000, "feature_size": 128,
        \\ "n_fft": 512, "hop_length": 160, "win_length": 400, "padding_value": 0.0, "return_attention_mask": true}
    ;
    for ([_][]const u8{ big, nano }) |json| {
        const c = try fixture.parse(json);
        const f = try front(release, c.encoder);
        try t.expectEqual(frontend.Frontend{ .sample_rate = 16000, .mels = 128, .n_fft = 512, .hop = 160, .win = 400 }, f);
        try t.expectEqual(@as(usize, 128 * 257 + 400), f.mels * f.bins() + f.win);
        try t.expectEqual(f, try front("{\"sampling_rate\": 16000, \"feature_size\": 128}", c.encoder));
    }
}

test "malformed and other sample rates are refused, naming sampling_rate" {
    const enc = (try fixture.parse(big)).encoder;
    const cases = [_]struct { []const u8, anyerror, []const u8 }{
        .{ "0", error.BadConfig, "sampling_rate is 0, outside 1..384000" },
        .{ "-16000", error.BadConfig, "sampling_rate is -16000" },
        .{ "16000.0", error.BadConfig, "sampling_rate is a float" },
        .{ "\"16000\"", error.BadConfig, "sampling_rate is a string" },
        .{ "null", error.BadConfig, "sampling_rate is null" },
        .{ "1e999", error.BadConfig, "sampling_rate is a number past 64 bits" },
        .{ "384001", error.BadConfig, "outside 1..384000" },
        .{ "44100", error.Unsupported, "sampling_rate is 44100 Hz, the host front end runs 16000 Hz" },
        .{ "8000", error.Unsupported, "8000 Hz" },
    };
    for (cases) |cs| {
        const json = try std.fmt.allocPrint(t.allocator, "{{\"sampling_rate\": {s}, \"feature_size\": 128}}", .{cs[0]});
        defer t.allocator.free(json);
        try expectFrontRefused(json, enc, cs[1], cs[2]);
    }
    try expectFrontRefused("{\"feature_size\": 128}", enc, error.BadConfig, "sampling_rate is missing");
}

test "malformed front-end dimensions are refused, naming the key" {
    const enc = (try fixture.parse(big)).encoder;
    const base = "{\"sampling_rate\": 16000, ";
    const cases = [_]struct { []const u8, anyerror, []const u8 }{
        .{ "\"feature_size\": 80}", error.Layout, "feature_size 80 is not the encoder's num_mel_bins 128" },
        .{ "\"feature_size\": 0}", error.BadConfig, "feature_size is 0" },
        .{ "\"feature_size\": 128.5}", error.BadConfig, "feature_size is a float" },
        .{ "\"feature_size\": 65537}", error.BadConfig, "outside 1..65536" },
        .{ "\"feature_size\": 128, \"n_fft\": 400}", error.Unsupported, "n_fft is 400, the host front end computes 512" },
        .{ "\"feature_size\": 128, \"n_fft\": null}", error.BadConfig, "n_fft is null" },
        .{ "\"feature_size\": 128, \"hop_length\": 0}", error.BadConfig, "hop_length is 0" },
        .{ "\"feature_size\": 128, \"hop_length\": 320}", error.Unsupported, "hop_length is 320" },
        .{ "\"feature_size\": 128, \"win_length\": 512}", error.Unsupported, "win_length is 512" },
        .{ "\"feature_size\": 128, \"win_length\": \"400\"}", error.BadConfig, "win_length is a string" },
    };
    for (cases) |cs| {
        const json = try std.mem.concat(t.allocator, u8, &.{ base, cs[0] });
        defer t.allocator.free(json);
        try expectFrontRefused(json, enc, cs[1], cs[2]);
    }
    try expectFrontRefused("{\"sampling_rate\": 16000}", enc, error.BadConfig, "feature_size is missing");
    try expectFrontRefused("[16000]", enc, error.BadConfig, "not an object");
    try expectFrontRefused("{\"sampling_rate\": 16000,", enc, error.BadConfig, "not JSON");
    try expectFrontRefused("{\"sampling_rate\": 16000, \"sampling_rate\": 8000}", enc, error.BadConfig, "DuplicateField");
}

fn entry(shape: []const usize) layout.Entry {
    var e: layout.Entry = .{ .bf16 = true, .i64_scalar = false, .rank = @intCast(shape.len), .shape = @splat(1) };
    @memcpy(e.shape[0..shape.len], shape);
    return e;
}

test "the stored featurizer must match the front end; an absent one is fine" {
    const f: frontend.Frontend = .{ .sample_rate = 16000, .mels = 128, .n_fft = 512, .hop = 160, .win = 400 };
    const names = [_][]const u8{ "preprocessor.featurizer.fb", "preprocessor.featurizer.window", "model.decoder.norm.weight" };
    var p: layout.Problem = .{};
    try frontend.featurizer(f, &names, &.{ entry(&.{ 1, 128, 257 }), entry(&.{400}), entry(&.{7}) }, &p);
    try frontend.featurizer(f, names[2..], &.{entry(&.{7})}, &p);
    const bad = [_]struct { [2]layout.Entry, []const u8 }{
        .{ .{ entry(&.{ 1, 80, 257 }), entry(&.{400}) }, "fb: shape { 1, 80, 257 }, the front end implies { 1, 128, 257 }" },
        .{ .{ entry(&.{ 1, 128, 201 }), entry(&.{400}) }, "fb: shape" },
        .{ .{ entry(&.{ 128, 257 }), entry(&.{400}) }, "fb: shape { 128, 257 }" },
        .{ .{ entry(&.{ 1, 128, 257 }), entry(&.{512}) }, "window: shape { 512 }, the front end implies { 400 }" },
    };
    for (bad) |b| {
        try t.expectError(error.BadShape, frontend.featurizer(f, names[0..2], &b[0], &p));
        try t.expect(std.mem.indexOf(u8, p.text(), b[1]) != null);
    }
}

test "a request's audio is taken at the front end's rate only" {
    const f: frontend.Frontend = .{ .sample_rate = 16000, .mels = 128, .n_fft = 512, .hop = 160, .win = 400 };
    var p: frontend.Problem = .{};
    try frontend.admitRate(f, 16000, &p);
    try t.expectError(error.BadAudio, frontend.admitRate(f, 0, &p));
    try t.expectEqualStrings("audio: a sample rate of 0 Hz", p.text());
    for ([_]u32{ 8000, 15999, 16001, 22050, 44100, 48000, std.math.maxInt(u32) }) |rate| {
        try t.expectError(error.BadAudio, frontend.admitRate(f, rate, &p));
        try t.expect(std.mem.indexOf(u8, p.text(), "does not resample") != null);
    }
}

test "malformed vocabularies are refused by the config, and a header's embedding at another vocab by the layout" {
    const edits = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"vocab_size\": 16384,\n  \"tie", "\"vocab_size\": 0,\n  \"tie", "vocab_size is 0" },
        .{ "\"vocab_size\": 16384,\n  \"tie", "\"vocab_size\": 1048577,\n  \"tie", "vocab_size is 1048577" },
        .{ "\"vocab_size\": 16384,\n  \"tie", "\"vocab_size\": 16384.0,\n  \"tie", "vocab_size is a float" },
        .{ "\"vocab_size\": 16384,\n    \"hidden_size\": 1024", "\"vocab_size\": -1,\n    \"hidden_size\": 1024", "vocab_size is -1" },
    };
    for (edits) |e| {
        const at = std.mem.indexOf(u8, big, e[0]) orelse return error.NoSuchText;
        const json = try std.mem.concat(t.allocator, u8, &.{ big[0..at], e[1], big[at + e[0].len ..] });
        defer t.allocator.free(json);
        var p: cfg.Problem = .{};
        try t.expectError(error.BadConfig, cfg.parse(t.allocator, json, &p));
        try t.expect(std.mem.indexOf(u8, p.text(), e[2]) != null);
    }
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const c = try fixture.parse(fixture.tiny);
    const list = try layout.specs(arena.allocator(), c);
    const names = try arena.allocator().alloc([]const u8, list.len);
    const entries = try arena.allocator().alloc(layout.Entry, list.len);
    for (list, names, entries) |s, *n, *e| {
        n.* = s.name;
        e.* = entry(s.shape[0..s.rank]);
    }
    var p: layout.Problem = .{};
    try layout.check(list, c, names, entries, &p);
    const at = for (names, 0..) |n, i| {
        if (std.mem.eql(u8, n, "model.decoder.embed_tokens.weight")) break i;
    } else return error.NoEmbedding;
    entries[at] = entry(&.{ c.decoder.vocab + 1, c.decoder.hidden });
    try t.expectError(error.BadShape, layout.check(list, c, names, entries, &p));
    try t.expect(std.mem.indexOf(u8, p.text(), "embed_tokens.weight: shape { 41, 16 }") != null);
}
