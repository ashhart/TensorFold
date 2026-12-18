//! Day-0 detection: model_index.json picks a dormant family only by exact pipeline, transformer and scheduler classes.
const std = @import("std");
const t = std.testing;
const d = @import("detect.zig");
const samples = @import("config_test.zig");
const edited = samples.edited;

pub const flux_index =
    \\{"_class_name": "Flux3KleinPipeline", "_diffusers_version": "0.38.0", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    \\ "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    \\ "transformer": ["diffusers", "Flux3Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]}
;

pub const qwen_index =
    \\{"_class_name": "QwenImage21Pipeline", "_diffusers_version": "0.38.0", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    \\ "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"], "tokenizer": ["transformers", "Qwen2Tokenizer"],
    \\ "transformer": ["diffusers", "QwenImage21Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLQwenImage"]}
;

test "Day-0 detect: the two pipelines name their own families, and the table is consistent both ways" {
    try t.expectEqual(@as(?d.Family, .flux3_klein), try d.index(t.allocator, flux_index));
    try t.expectEqual(@as(?d.Family, .qwen_image_2_1), try d.index(t.allocator, qwen_index));
    for (std.enums.values(d.Family)) |family| {
        const e = d.entry(family);
        try t.expectEqual(family, e.family);
        try t.expectEqual(@as(?d.Family, family), d.byPipeline(e.pipeline_class));
        try t.expectEqual(@as(?d.Family, family), d.byTransformer(e.transformer_class));
    }
    try t.expectEqual(d.entries.len, std.enums.values(d.Family).len);
    try t.expect(!d.served);
}

test "Day-0 detect: other pipelines, and near misses of the two names, are not Day-0 checkpoints" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "MOSSImagePipeline", "WanPipeline", "QwenImagePipeline", "Flux2KleinPipeline", "flux3kleinpipeline", "Flux3KleinPipeline ", "QwenImage21Pipeline2" }) |name| {
        const text = try edited(a, flux_index, "\"Flux3KleinPipeline\"", try std.fmt.allocPrint(a, "\"{s}\"", .{name}));
        try t.expectEqual(@as(?d.Family, null), try d.index(t.allocator, text));
        try t.expectEqual(@as(?d.Family, null), d.byPipeline(name));
    }
    try t.expectEqual(@as(?d.Family, null), d.byTransformer("QwenImageTransformer2DModel"));
    try t.expectEqual(@as(?d.Family, null), d.byTransformer(""));
}

test "Day-0 detect: a Day-0 index with a wrong, missing or malformed component pair is refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { []const u8, []const u8, anyerror };
    for ([_]Case{
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[\"diffusers\", \"QwenImage21Transformer2DModel\"]", error.ComponentMismatch },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[\"diffusers\", \"Flux2Transformer2DModel\"]", error.ComponentMismatch },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[\"diffusers\"]", error.ComponentNotPair },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[\"diffusers\", \"Flux3Transformer2DModel\", \"x\"]", error.ComponentNotPair },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "\"Flux3Transformer2DModel\"", error.ComponentNotPair },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[\"\", \"Flux3Transformer2DModel\"]", error.ComponentNotPair },
        .{ "[\"diffusers\", \"Flux3Transformer2DModel\"]", "[null, \"Flux3Transformer2DModel\"]", error.ComponentNotPair },
        .{ "\"transformer\": [\"diffusers\", \"Flux3Transformer2DModel\"], ", "", error.MissingComponent },
        .{ "[\"diffusers\", \"FlowMatchEulerDiscreteScheduler\"]", "[\"diffusers\", \"DDIMScheduler\"]", error.ComponentMismatch },
        .{ "\"scheduler\": [\"diffusers\", \"FlowMatchEulerDiscreteScheduler\"],", "", error.MissingComponent },
        .{ "\"_class_name\": \"Flux3KleinPipeline\"", "\"_class_name\": \"\"", error.BadConfig },
        .{ "\"_class_name\": \"Flux3KleinPipeline\"", "\"_class_name\": 7", error.BadConfig },
        .{ "\"_class_name\": \"Flux3KleinPipeline\", ", "", error.BadConfig },
        .{ "\"AutoencoderKLFlux2\"]}", "\"AutoencoderKLFlux2\"]", error.BadConfig },
    }) |c| {
        const text = try edited(a, flux_index, c[0], c[1]);
        try t.expectError(c[2], d.index(t.allocator, text));
    }
    try t.expectError(error.BadConfig, d.index(t.allocator, "[]"));
    try t.expectError(error.BadConfig, d.index(t.allocator, ""));
}

test "Day-0 detect: the whole contract returns the validated geometry, or the transformer config's own error" {
    const flux = (try d.detect(t.allocator, flux_index, samples.flux_sample)).?;
    try t.expectEqual(@as(u32, 3072), flux.flux3_klein.hidden);
    const qwen = (try d.detect(t.allocator, qwen_index, samples.qwen_sample)).?;
    try t.expect(@import("qwen_image_2_1.zig").isReleased(&qwen.qwen_image_2_1));
    try t.expectError(error.NotFlux3Klein, d.detect(t.allocator, flux_index, samples.qwen_sample));
    try t.expectError(error.NotQwenImage21, d.detect(t.allocator, qwen_index, samples.flux_sample));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const broken = try edited(arena.allocator(), samples.flux_sample, "[32, 32, 32, 32]", "[32, 32, 32, 30]");
    try t.expectError(error.RopeMismatch, d.detect(t.allocator, flux_index, broken));
    const other = try edited(arena.allocator(), flux_index, "\"Flux3KleinPipeline\"", "\"MOSSImagePipeline\"");
    try t.expect((try d.detect(t.allocator, other, "not json")) == null);
}
