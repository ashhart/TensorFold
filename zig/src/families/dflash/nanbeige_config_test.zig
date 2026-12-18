//! The published Nanbeige4.3-3B DFlash2 config: a full-attention draft over the target's 44 logical steps.
const std = @import("std");
const config = @import("config.zig");
const fixture = config.nanbeige_fixture;

test "Nanbeige's DFlash2 reads as five full-attention layers over taps 1,10,22,32,40 of 44 steps" {
    const c = try config.parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(config.Variant.dflash2, c.variant);
    try std.testing.expect(c.allFull() and !c.causal);
    try std.testing.expectEqualSlices(u32, config.nanbeige_tap_ids[0..5], c.tapIds());
    try std.testing.expectEqual(@as(u32, 44), c.target_layers);
    try std.testing.expectEqual(@as(u32, 166143), c.mask);
    try std.testing.expectEqual(@as(u32, 7), c.depth());
    try std.testing.expectEqual(@as(u32, 15360), c.tapWidth());
    try std.testing.expectEqual(@as(usize, 81), c.tensorCount());
    try c.bind(3072, 166144, 44);
    try std.testing.expectError(error.DraftForAnotherTarget, c.bind(3072, 166144, 22));
}

test "a full-attention draft spans the served context, every layer the whole of it" {
    var c = try config.parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(@as(u32, 8), c.span());
    c.history = 8192 + 8;
    try std.testing.expectEqual(@as(u32, 8200), c.span());
    for (0..c.layers) |i| try std.testing.expectEqual(@as(u32, 8200), c.layerWindow(i));
    try c.requireStock();
}

test "a full-attention draft refuses another shape, tap, window or causal reading by name" {
    const a = std.testing.allocator;
    const Case = struct { from: []const u8, to: []const u8, err: anyerror };
    const cases = [_]Case{
        .{ .from = "\"rms_norm_eps\": 1e-05", .to = "\"rms_norm_eps\": 1e-06", .err = error.NotStockDFlash2 },
        .{ .from = "      40\n", .to = "      41\n", .err = error.NotStockDFlash2 },
        .{ .from = "      22,\n", .to = "      21,\n", .err = error.NotStockDFlash2 },
        .{ .from = "\"num_target_layers\": 44", .to = "\"num_target_layers\": 22", .err = error.BadDraftConfig },
        .{ .from = "\"mask_token_id\": 166143", .to = "\"mask_token_id\": 166100", .err = error.NotStockDFlash2 },
        .{ .from = "\"sliding_window\": null", .to = "\"sliding_window\": 2048", .err = error.BadDraftConfig },
        .{ .from = "\"use_sliding_window\": false", .to = "\"use_sliding_window\": true", .err = error.BadDraftConfig },
        .{ .from = "\"attention_mode\": \"gqa\"", .to = "\"attention_mode\": \"mha\"", .err = error.BadDraftConfig },
        .{ .from = "\"attention_bias\": false", .to = "\"attention_bias\": false, \"is_causal\": true", .err = error.BadDraftConfig },
        .{ .from = "\"draft_vocab_size\": 166144", .to = "\"draft_vocab_size\": 32000", .err = error.BadDraftConfig },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, fixture, k.from, k.to);
        defer a.free(json);
        try std.testing.expect(!std.mem.eql(u8, json, fixture));
        try std.testing.expectError(k.err, config.parse(a, json));
    }
    // one sliding layer among full ones is neither reading: refused, not half-admitted
    const mixed = try std.mem.replaceOwned(u8, a, fixture, "\"full_attention\",\n    \"full_attention\"\n", "\"full_attention\",\n    \"sliding_attention\"\n");
    defer a.free(mixed);
    try std.testing.expect(!std.mem.eql(u8, mixed, fixture));
    try std.testing.expectError(error.BadDraftConfig, config.parse(a, mixed));
}

test "a full-attention draft names one layer type a layer: a short or long layer_types is refused by name" {
    const a = std.testing.allocator;
    const five = "[\n    \"full_attention\",\n    \"full_attention\",\n    \"full_attention\",\n    \"full_attention\",\n    \"full_attention\"\n  ]";
    const lists = [_][]const u8{
        "[\"full_attention\"]",
        "[\"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]",
        "[\"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]",
    };
    for (lists) |list| {
        const json = try std.mem.replaceOwned(u8, a, fixture, five, list);
        defer a.free(json);
        try std.testing.expect(!std.mem.eql(u8, json, fixture));
        try std.testing.expectError(error.DraftLayerTypes, config.parse(a, json));
    }
}

test "the stock sliding drafts keep their own span: a full flag never leaks into them" {
    var c = try config.parse(std.testing.allocator, config.fixture);
    try std.testing.expect(!c.allFull());
    c.history = 32768;
    try std.testing.expectEqual(@as(u32, 2048), c.span());
}
