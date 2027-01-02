//! DFlash2 on Nemotron without a GPU: the published drafter's config by field, and a ring's runs.
const std = @import("std");
const config = @import("cuda_dflash2_config.zig");
const dflash2 = @import("cuda_dflash2.zig");
const open = @import("cuda_drafter_open.zig");

/// leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2's config.json at 1f5c1ff56801.
const published =
    \\{"hidden_size":2688,"vocab_size":131072,"draft_vocab_size":131072,"max_position_embeddings":1048576,
    \\ "initializer_range":0.02,"num_hidden_layers":5,"model_type":"qwen3","tie_word_embeddings":false,
    \\ "intermediate_size":7168,"hidden_act":"silu","rms_norm_eps":1e-05,"use_gemma_norm":false,
    \\ "num_attention_heads":32,"attention_bias":false,"attention_dropout":0.0,"is_causal":true,
    \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\ "sliding_window":2048,"use_sliding_window":true,"max_window_layers":5,"rope_theta":10000000,
    \\ "partial_rotary_factor":1.0,
    \\ "rope_scaling":{"rope_theta":10000000,"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false},
    \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false},
    \\ "rope_is_neox_style":true,"is_neox_style":true,"attention_sink_bias":false,"pad_token_id":null,
    \\ "bos_token_id":null,"eos_token_id":null,"num_key_value_heads":2,"head_dim":128,"block_size":8,
    \\ "num_target_layers":null,"has_embed_tokens":false,
    \\ "dflash_config":{"block_size":8,"target_layer_ids":[20,27,34,43,49],"num_target_layers":null,
    \\  "mask_token_id":18,"mask_token":"<|MASK|>","attention_mode":"gqa","conv_kernel_size":2,"conv_group_size":16,
    \\  "selector_rank":256,"selector_top_k":16,"output_multiplier":1.0,"final_logit_softcapping":null,
    \\  "projector_type":null,"attention_sink_bias":false,"attention_value_scale":null},
    \\ "architectures":["DFlash2DraftModel"]}
;
const target: config.Target = .{ .hidden = 2688, .vocab = 131072, .layers = 52 };

test "Nemotron DFlash2: the published config reads to its own shape, every field known" {
    var field: []const u8 = "";
    const c = try config.parse(std.testing.allocator, published, target, &field);
    try std.testing.expectEqualSlices(u32, &.{ 20, 27, 34, 43, 49 }, c.tapIds());
    try std.testing.expectEqual([6]u32{ 2688, 5, 32, 2, 8, 7 }, .{ c.hidden, c.layers, c.heads, c.kv_heads, c.block, c.depth() });
    try std.testing.expectEqual([4]u32{ 256, 16, 18, 2048 }, .{ c.rank, c.topk, c.mask, c.window });
    try std.testing.expect(c.causal);
    try std.testing.expectEqual(@as(f64, 1e7), c.theta);
    try std.testing.expectEqual(@as(usize, 2080), dflash2.ringRows(c)); // the window and the widest verify past it
}

test "Nemotron DFlash2: a field the pass does not honour is refused by its name, an unknown one too" {
    const a = std.testing.allocator;
    const Case = struct { from: []const u8, to: []const u8, field: []const u8 };
    const cases = [_]Case{
        .{ .from = "\"output_multiplier\":1.0", .to = "\"output_multiplier\":2.0", .field = "output_multiplier" },
        .{ .from = "\"final_logit_softcapping\":null", .to = "\"final_logit_softcapping\":30.0", .field = "final_logit_softcapping" },
        .{ .from = "\"projector_type\":null", .to = "\"projector_type\":\"lilicorr\"", .field = "projector_type" },
        .{ .from = "\"attention_value_scale\":null", .to = "\"attention_value_scale\":0.5", .field = "attention_value_scale" },
        .{ .from = "\"has_embed_tokens\":false", .to = "\"has_embed_tokens\":true", .field = "has_embed_tokens" },
        .{ .from = "\"use_gemma_norm\":false", .to = "\"use_gemma_norm\":true", .field = "use_gemma_norm" },
        .{ .from = "\"attention_mode\":\"gqa\"", .to = "\"attention_mode\":\"mla\"", .field = "attention_mode" },
        .{ .from = "\"mask_token\":", .to = "\"mask_tokens\":", .field = "an unknown dflash_config field" },
        .{ .from = "\"initializer_range\":", .to = "\"residual_scale\":", .field = "an unknown top-level field" },
        .{ .from = "\"rope_type\":\"default\",\"use_fope\":false},\n \"rope_is", .to = "\"rope_type\":\"yarn\",\"use_fope\":false},\n \"rope_is", .field = "rope_parameters" },
        .{ .from = "\"max_window_layers\":5,\"rope_theta\":10000000", .to = "\"max_window_layers\":5,\"rope_theta\":10000", .field = "rope_parameters" },
        .{ .from = "[\"sliding_attention\",", .to = "[\"full_attention\",", .field = "layer_types" },
        .{ .from = "[20,27,34,43,49]", .to = "[20,27,34,43,52]", .field = "target_layer_ids" },
        .{ .from = "\"draft_vocab_size\":131072", .to = "\"draft_vocab_size\":65280", .field = "draft_vocab_size" },
        .{ .from = "\"head_dim\":128,\"block_size\":8", .to = "\"head_dim\":128,\"block_size\":16", .field = "block_size" },
        .{ .from = "\"head_dim\":128", .to = "\"head_dim\":64", .field = "head_dim" },
        .{ .from = "\"selector_top_k\":16", .to = "\"selector_top_k\":20", .field = "selector_top_k" },
        .{ .from = "DFlash2DraftModel", .to = "DFlashDraftModel", .field = "architectures" },
        .{ .from = "\"is_causal\":true,", .to = "", .field = "is_causal" },
    };
    for (cases) |k| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, published, k.from));
        const text = try std.mem.replaceOwned(u8, a, published, k.from, k.to);
        defer a.free(text);
        var field: []const u8 = "";
        try std.testing.expectError(error.DFlash2Config, config.parse(a, text, target, &field));
        try std.testing.expectEqualStrings(k.field, field);
    }
}

test "Nemotron DFlash2: a mask past the vocabulary, a tap named twice and another target's drafter are refused" {
    const a = std.testing.allocator;
    var field: []const u8 = "";
    const mask = try std.mem.replaceOwned(u8, a, published, "\"mask_token_id\":18", "\"mask_token_id\":131072");
    defer a.free(mask);
    try std.testing.expectError(error.DFlash2Config, config.parse(a, mask, target, &field));
    const twice = try std.mem.replaceOwned(u8, a, published, "[20,27,34,43,49]", "[20,27,34,43,43]");
    defer a.free(twice);
    try std.testing.expectError(error.DFlash2Config, config.parse(a, twice, target, &field));
    for ([_]config.Target{ .{ .hidden = 4096, .vocab = 131072, .layers = 86 }, .{ .hidden = 2688, .vocab = 65280, .layers = 52 } }) |other| {
        try std.testing.expectError(error.DraftForAnotherTarget, config.parse(a, published, other, &field));
        try std.testing.expect(dflash2.words(error.DraftForAnotherTarget) != null);
    }
    for ([_][]const u8{ "\"num_target_layers\":N,\"has_embed", "\"num_target_layers\":N,\n  \"mask" }) |place| for ([_][]const u8{ "52", "86" }) |layers| {
        const was = try std.mem.replaceOwned(u8, a, place, "N", "null");
        defer a.free(was);
        const now = try std.mem.replaceOwned(u8, a, place, "N", layers);
        defer a.free(now);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, published, was));
        const text = try std.mem.replaceOwned(u8, a, published, was, now);
        defer a.free(text);
        if (std.mem.eql(u8, layers, "52")) _ = try config.parse(a, text, target, &field) else try std.testing.expectError(error.DraftForAnotherTarget, config.parse(a, text, target, &field));
    };
    try std.testing.expect(std.mem.indexOf(u8, dflash2.words(error.DrafterBitsUnsupported).?, "on Nemotron") != null); // not the dense engine's
}

test "Nemotron DFlash2: --drafter's kind follows the config's architecture, LiLiCorr's for any other" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expectEqualStrings("LiLiCorr", open.kind(a, io, dir)); // no config: LiLiCorr's own refusal words it
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = published });
    try std.testing.expectEqualStrings("DFlash2", open.kind(a, io, dir));
    const weigh = @import("cuda_native.zig").drafterWeightBytes;
    try std.testing.expectError(error.DFlash2Weights, weigh(a, io, .{ .drafts = true, .rank = @as(u32, 0), .drafter = @as(?[]const u8, dir) }));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "12345" });
    try std.testing.expectEqual(@as(u64, 5), try weigh(a, io, .{ .drafts = true, .rank = @as(u32, 0), .drafter = @as(?[]const u8, dir) }));
    try std.testing.expectEqual(@as(u64, 0), try weigh(a, io, .{ .drafts = false, .rank = @as(u32, 0), .drafter = @as(?[]const u8, dir) }));
    try std.testing.expectEqual(@as(u64, 0), try weigh(a, io, .{ .drafts = true, .rank = @as(u32, 0), .drafter = @as(?[]const u8, null) }));
    const copies = @import("cuda_native.zig").copiesBeside;
    try std.testing.expect(copies(null) and copies("DFlash2") and !copies("LiLiCorr"));
    const correlator = "{\"architectures\":[\"DFlash2DraftModel\"],\"dflash_config\":{\"lilicorr_enabled\":true,\"lilicorr_candidate_topk\":4}}";
    try std.testing.expect(!config.isDFlash2(a, correlator) and config.isDFlash2(a, published));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"architectures\":[\"LiLiCorrDraftModel\"],\"dflash_config\":{\"selector_rank\":256}}" });
    try std.testing.expectEqualStrings("LiLiCorr", open.kind(a, io, dir));
    try std.testing.expectEqual(@as(u64, 0), try open.weightBytes(a, io, dir)); // counted as before: not at all
}

test "Nemotron DFlash2: a span of ring rows comes out in order, in two runs where the ring wraps" {
    for ([_][5]usize{ .{ 3, 4, 3, 4, 0 }, .{ 2078, 8, 2078, 2, 6 }, .{ 2080, 8, 0, 8, 0 }, .{ 4159, 1, 2079, 1, 0 } }) |k| {
        const r = dflash2.spans(k[0], k[1], 2080);
        try std.testing.expectEqual([4]usize{ k[2], k[3], 0, k[4] }, .{ r[0].from, r[0].n, r[1].from, r[1].n });
        try std.testing.expectEqual([2]usize{ 0, k[3] }, .{ r[0].to, r[1].to });
    }
}

test "Nemotron DFlash2: a round without drafts owes its rows, within what the taps' ring keeps, and plain competes" {
    const lanes = @import("lanes");
    const df = @import("dflash");
    var field: []const u8 = "";
    var g: df.weights.Graph = undefined;
    g.config = try config.parse(std.testing.allocator, published, target, &field);
    var x: dflash2.Draft = undefined;
    x.absorb_ms = 0.45;
    for (x.holds[0..4], [_]u32{ 1, 2, 4, 8 }, [_]f64{ 6, 6.5, 7, 8 }) |*h, n, ms| h.* = .{ .streams = n, .depth = 7, .ms = dflash2.stackCost(ms, 0.4 + 0.05 * @as(f64, @floatFromInt(n)), x.absorb_ms) };
    for ([_]u32{ 8, 9, 12, 16 }, [_]usize{ 0, 1, 3, 4 }) |streams, more| try std.testing.expectEqual(more, dflash2.secondPasses(&x.holds, streams, x.absorb_ms));
    x.timed = x.holds.len;
    x.inner = .{ .gpa = std.testing.allocator, .ops = undefined, .graph = &g, .source = undefined, .depth = 7, .step_ms = 1, .entries = &.{} };
    x.wire();
    const f = x.drafter().facts();
    try std.testing.expect(f.plain_guard and f.fixed_block and f.lazy_rows > 0 and x.drafter().lazy);
    try std.testing.expectEqual(@as(f64, 0.45), f.absorb_ms);
    try std.testing.expectEqual(@as(usize, f.depth), f.prior.len); // a rate for each depth the published block drafts
    // a shared round prices one pass of its streams' blocks and one of their rows, less the lone absorb it is charged
    try std.testing.expect(f.limit_shared_drafts and f.copy_first and f.zero_streams and f.copy_match == 12);
    try std.testing.expect(f.lone_chances and !f.chances and x.drafter().vtable.chances != null); // alone, the block's own
    try std.testing.expectEqual(@as(f64, 6), lanes.hold_price.holdMs(f.hold_costs, 1, 7));
    try std.testing.expectApproxEqAbs(@as(f64, 8 + 7 * 0.05), lanes.hold_price.holdMs(f.hold_costs, 8, 7), 1e-9);
    for ([_]usize{ 9, 12, 16 }, [_]f64{ 8 + 6, 8 + 7, 8 + 8 }) |n, passes| // past a full stack, a second pass
        try std.testing.expectApproxEqAbs(passes + 0.45 + @as(f64, @floatFromInt(n - 2)) * 0.05, lanes.hold_price.holdMs(f.hold_costs, n, 7), 1e-9);
    const verified = @import("cuda_state.zig").max_rows; // the round's own rows, taken with the owed ones
    try std.testing.expect(f.lazy_rows <= lanes.drafter.owed_max and f.lazy_rows + verified <= dflash2.ringRows(g.config));
    for ([_]u64{ g.config.block, g.config.span() }) |span| { // the load times eight rows, past a short window
        var old = dflash2.Draft.kept(1, 0, span);
        for (1..9) |end| {
            const next = dflash2.Draft.kept(1, end, span);
            try std.testing.expectEqual(@max(old.begin, next.end -| (span - 1)), next.begin); // append's rule
            try std.testing.expect(next.end == old.end + 1 and next.end - next.begin < span);
            old = next;
        }
    }
    g.config.window = g.config.block; // the shortest window a config may ask for: fewer rows are owed, none overwritten
    const short = dflash2.Draft.facts(&x.inner);
    try std.testing.expect(short.lazy_rows > 0 and short.lazy_rows + verified <= dflash2.ringRows(g.config));
}

test "Nemotron DFlash2: a shared round's blocks share a pass in NVFP4, and run one by one in BF16" {
    try std.testing.expectEqual(8, dflash2.stackOf(.prepared_q4_reference));
    try std.testing.expectEqual(1, dflash2.stackOf(.bf16_reference));
}

test "Nemotron DFlash2: split prompt chunks and the MTP head's flags are refused beside it, and beside it alone" {
    const native = @import("cuda_native.zig");
    const plain: native.Options = .{ .context = 8192, .drafts = true };
    var split = plain;
    split.segments = 2;
    var depth = plain;
    depth.mtp_drafts = 3;
    var stop = plain;
    stop.mtp_confidence = 0.5;
    try native.besideDrafter("DFlash2", plain);
    try std.testing.expectError(error.TapsNeedOneSegment, native.besideDrafter("DFlash2", split));
    for ([_]native.Options{ depth, stop }) |o| try std.testing.expectError(error.DFlash2MtpFlags, native.besideDrafter("DFlash2", o));
    for ([_]native.Options{ split, depth, stop }) |o| for ([_]?[]const u8{ null, "LiLiCorr" }) |k| try native.besideDrafter(k, o);
    for ([_]anyerror{ error.TapsNeedOneSegment, error.DFlash2MtpFlags, error.DFlash2BesideHead }) |e| try std.testing.expect(dflash2.words(e) != null);
    try std.testing.expectEqual(null, dflash2.words(error.BadDraftConfig)); // LiLiCorr's refusal keeps its own line
}
