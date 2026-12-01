//! GLM-5.3's config, the widths and shapes the family refuses, the MTP layer's count and the folder test.
const std = @import("std");
const cfg = @import("config.zig");
const fx = @import("fixtures.zig");

const t = std.testing;
const block = "\"quantization\": {";

test "glm_ax: GLM-5.3's config parses to its shape at 4 bits in groups of 64" {
    const c = try cfg.parse(t.allocator, fx.config);
    try t.expectEqual(@as(u32, 78), c.layers);
    try t.expectEqual(@as(u32, 6144), c.hidden);
    try t.expectEqual(@as(u32, 256), c.experts);
    try t.expectEqual(@as(u32, 3), c.dense_layers);
    try t.expectEqual(@as(usize, 21), c.full.count());
    try t.expectEqual(@as(u32, 0), c.mtp);
    try t.expectEqual(@as(u32, 2), c.indexFrom(5));
    try t.expectEqual(@as(u32, 74), c.indexFrom(77));
    try t.expectEqual([3]u32{ 154820, 154827, 154829 }, c.eos);
    try t.expectEqual(@as(f64, 8e6), c.rope_theta);
    try t.expectEqual(@as(u32, 1048576), cfg.max_context);
    try t.expectEqualStrings("mlx-q4g64", cfg.format);
}

test "glm_ax: another width, another mode or no quantization block is refused by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { from: []const u8, to: []const u8, want: anyerror };
    for ([_]Case{
        .{ .from = "\"bits\": 4", .to = "\"bits\": 8", .want = error.UnsupportedGlmQuantization },
        .{ .from = "\"group_size\": 64", .to = "\"group_size\": 32", .want = error.UnsupportedGlmQuantization },
        .{ .from = "\"bits\": 4, ", .to = "", .want = error.UnsupportedGlmQuantization },
        .{ .from = "\"mode\": \"affine\"", .to = "\"mode\": \"mxfp4\"", .want = error.NotMlxAffine },
        .{ .from = block, .to = "\"quantization_off\": {", .want = error.NotMlxAffine },
        .{ .from = block, .to = "\"quantization\": 4, \"was\": {", .want = error.NotMlxAffine },
        .{ .from = block, .to = block ++ "\"lm_head\": {\"group_size\": 64, \"bits\": 8},", .want = error.UnsupportedGlmQuantization },
    }) |case| try t.expectError(case.want, cfg.parse(a, try fx.edit(a, fx.config, case.from, case.to)));
    _ = try cfg.parse(a, try fx.edit(a, fx.config, block, block ++ "\"lm_head\": {\"group_size\": 64, \"bits\": 4},"));
}

test "glm_ax: another model type, shape, rope, expert grouping or a malformed field is refused by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { from: []const u8, to: []const u8, want: anyerror };
    for ([_]Case{
        .{ .from = "\"glm_moe_dsa\"", .to = "\"glm5_next\"", .want = error.NotGlmMoeDsa },
        .{ .from = "\"hidden_size\": 6144", .to = "\"hidden_size\": 4096", .want = error.UnsupportedGlmShape },
        .{ .from = "\"n_group\": 1", .to = "\"n_group\": 8", .want = error.UnsupportedGlmShape },
        .{ .from = "\"n_shared_experts\": 1", .to = "\"n_shared_experts\": 2", .want = error.UnsupportedGlmShape },
        .{ .from = "\"scoring_func\": \"sigmoid\"", .to = "\"scoring_func\": \"softmax\"", .want = error.UnsupportedGlmShape },
        .{ .from = "\"intermediate_size\": 12288", .to = "\"intermediate_size\": 12300", .want = error.UnsupportedGlmShape },
        .{ .from = "\"rope_type\": \"default\"", .to = "\"rope_type\": \"yarn\"", .want = error.UnsupportedRope },
        .{ .from = "\"num_hidden_layers\": 78", .to = "\"num_hidden_layers\": 77", .want = error.BadConfig },
        .{ .from = "\"vocab_size\": 154880", .to = "\"vocab_size\": -1", .want = error.BadConfig },
        .{ .from = "\"vocab_size\": 154880", .to = "\"vocab_size\": \"154880\"", .want = error.BadConfig },
        .{ .from = "\"shared\"", .to = "\"none\"", .want = error.BadConfig },
        .{ .from = "\"num_experts_per_tok\": 8", .to = "\"num_experts_per_tok\": 512", .want = error.BadConfig },
    }) |case| try t.expectError(case.want, cfg.parse(a, try fx.edit(a, fx.config, case.from, case.to)));
    try t.expectError(error.BadConfig, cfg.parse(a, "[]"));
}

test "glm_ax: the MTP head beside the pack is one more layer with its own indexer, and none without it" {
    const c = try cfg.parse(t.allocator, fx.config);
    const with = try cfg.headed(c, true);
    try t.expectEqual(@as(u32, 1), with.mtp);
    try t.expect(with.full.isSet(c.layers));
    try t.expectEqual(c.layers, with.indexFrom(c.layers));
    const back = try cfg.headed(with, false);
    try t.expectEqual(@as(u32, 0), back.mtp);
    try t.expect(!back.full.isSet(c.layers));
    var deep = c;
    deep.layers = cfg.max_layers;
    try t.expectError(error.BadConfig, cfg.headed(deep, true));
}

test "glm_ax: an MLX folder opens here; an EXLR8 manifest or a config without the block stays glm_dsa's" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try t.expect(!cfg.opens(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try fx.edit(a, fx.config, block, "\"quantization_off\": {") });
    try t.expect(!cfg.opens(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try fx.edit(a, fx.config, "\"bits\": 4", "\"bits\": 8") });
    try t.expect(cfg.opens(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = fx.config });
    try t.expect(cfg.opens(a, t.io, dir));
    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = cfg.exlr8_manifest, .data = "{}" });
    try t.expect(!cfg.opens(a, t.io, dir));
}
