//! Host unit tests (no GPU) for Meta fractional_q4 config/layout, DFlash-2 config, and GGUF v3 control vectors.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const df2_cfg = @import("cuda_df2_config.zig");
const cvec = @import("cuda_cvec.zig");

const stock_q4_json =
    \\{
    \\  "model_type": "muse_glimmer",
    \\  "dtype": "bfloat16",
    \\  "quantization_config": {
    \\    "quant_method": "fractional_q4",
    \\    "bits": 4,
    \\    "group_size": 256,
    \\    "format": "packed"
    \\  },
    \\  "text_config": {
    \\    "num_hidden_layers": 52,
    \\    "hidden_size": 6656,
    \\    "intermediate_size": 19968,
    \\    "num_attention_heads": 32,
    \\    "num_key_value_heads": 2,
    \\    "head_dim": 128,
    \\    "vocab_size": 202048,
    \\    "max_position_embeddings": 131072,
    \\    "rms_norm_eps": 1e-5,
    \\    "post_norm_eps": 1e-8,
    \\    "sliding_window": 2048,
    \\    "qk_scale_factor": 3.87,
    \\    "output_multiplier": 0.19611613513818404,
    \\    "final_logit_softcapping": 20.0,
    \\    "layer_types": [
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention",
    \\      "sliding_attention","sliding_attention","sliding_attention","full_attention"
    \\    ]
    \\  }
    \\}
;

test "muse_glimmer fractional_q4: parses 30B config and accounts ~14.2 GiB weights" {
    const a = std.testing.allocator;
    const c = try cfg_mod.Config.parse(a, stock_q4_json, null);
    try std.testing.expectEqual(cfg_mod.Quant.fractional_q4, c.quant);
    try std.testing.expectEqual(cfg_mod.Dtype.bf16, c.dtype);
    const bytes = try layout.textWeightBytes(&c);
    const gib = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
    try std.testing.expect(gib > 13.0 and gib < 14.0);
}

test "muse_glimmer fractional_q4: fail-closed rejects bad bits or group_size" {
    const a = std.testing.allocator;
    const bad_bits =
        \\{"model_type":"muse_glimmer","dtype":"bfloat16",
        \\"quantization_config":{"quant_method":"fractional_q4","bits":3,"group_size":256,"format":"packed"},
        \\"text_config":{"num_hidden_layers":2,"hidden_size":256,"intermediate_size":512,"num_attention_heads":2,
        \\"num_key_value_heads":1,"head_dim":128,"vocab_size":256,"layer_types":["sliding_attention","full_attention"]}}
    ;
    try std.testing.expectError(error.UnsupportedDtype, cfg_mod.Config.parse(a, bad_bits, null));
    const bad_gs =
        \\{"model_type":"muse_glimmer","dtype":"bfloat16",
        \\"quantization_config":{"quant_method":"fractional_q4","bits":4,"group_size":128,"format":"packed"},
        \\"text_config":{"num_hidden_layers":2,"hidden_size":256,"intermediate_size":512,"num_attention_heads":2,
        \\"num_key_value_heads":1,"head_dim":128,"vocab_size":256,"layer_types":["sliding_attention","full_attention"]}}
    ;
    try std.testing.expectError(error.UnsupportedDtype, cfg_mod.Config.parse(a, bad_gs, null));
}

test "muse_glimmer DFlash-2 config: parses INT4 assistant and accounts ~1.7 GiB" {
    const a = std.testing.allocator;
    const json =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "num_hidden_layers": 5,
        \\  "hidden_size": 6656,
        \\  "intermediate_size": 19968,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "vocab_size": 202048,
        \\  "sliding_window": 2048,
        \\  "quantization_config": {"quant_method": "fractional_q4"},
        \\  "dflash_config": {
        \\    "block_size": 16,
        \\    "mask_token_id": 201818,
        \\    "target_layer_ids": [1, 13, 25, 37, 49],
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16
        \\  }
        \\}
    ;
    const dc = try df2_cfg.DConfig.parse(a, json);
    try std.testing.expectEqual(@as(u32, 5), dc.layers);
    try std.testing.expectEqual(@as(u32, 5), dc.ntaps);
    try std.testing.expectEqual(@as(?i32, 0), dc.tapIndexOf(1));
    try std.testing.expectEqual(@as(?i32, 4), dc.tapIndexOf(49));
    try std.testing.expectEqual(@as(?i32, null), dc.tapIndexOf(2));
    try std.testing.expectEqual(cfg_mod.Quant.fractional_q4, dc.quant);
    const bytes = try dc.weightBytes();
    const gib = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
    try std.testing.expect(gib > 1.5 and gib < 2.2);
}

fn appendU32(buf: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try buf.appendSlice(a, &b);
}

fn appendU64(buf: *std.ArrayList(u8), a: std.mem.Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try buf.appendSlice(a, &b);
}

fn appendGgufStr(buf: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try appendU64(buf, a, s.len);
    try buf.appendSlice(a, s);
}

fn buildSynthGguf(a: std.mem.Allocator, vals: []const f32, with_arch: bool) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, "GGUF");
    try appendU32(&buf, a, 3);
    try appendU64(&buf, a, 1);
    try appendU64(&buf, a, if (with_arch) 1 else 0);
    if (with_arch) {
        try appendGgufStr(&buf, a, "general.architecture");
        try appendU32(&buf, a, 8);
        try appendGgufStr(&buf, a, "controlvector");
    }
    try appendGgufStr(&buf, a, "direction.1");
    try appendU32(&buf, a, 1);
    try appendU64(&buf, a, vals.len);
    try appendU32(&buf, a, 0);
    try appendU64(&buf, a, 0);
    while (buf.items.len % 32 != 0) try buf.append(a, 0);
    for (vals) |v| try appendU32(&buf, a, @bitCast(v));
    return buf.toOwnedSlice(a);
}

test "muse_glimmer cvec: parses GGUF v3, unit-normalizes, and rejects bad inputs" {
    const a = std.testing.allocator;
    const raw = try buildSynthGguf(a, &.{ 3.0, 4.0, 0.0, 0.0 }, true);
    defer a.free(raw);
    const parsed = try cvec.parseGgufVectors(a, raw, 4, 4);
    defer a.free(parsed.host_f32);
    try std.testing.expectEqual(@as(usize, 1), parsed.count);
    try std.testing.expect(parsed.slot_for_layer[0] == null);
    const slot1 = parsed.slot_for_layer[1].?;
    const v1 = parsed.host_f32[slot1 * 4 ..][0..4];
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), v1[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), v1[1], 1e-6);

    const rng = try cvec.parseLayerRange("1:51");
    try std.testing.expectEqual(@as(usize, 1), rng.first);
    try std.testing.expectEqual(@as(usize, 51), rng.last);
    try std.testing.expectError(error.BadControlVector, cvec.parseLayerRange("10:5"));
    try std.testing.expectError(error.BadControlVector, cvec.parseGgufVectors(a, "NOPE12345678901234567890", 4, 4));

    const no_arch = try buildSynthGguf(a, &.{ 3.0, 4.0, 0.0, 0.0 }, false);
    defer a.free(no_arch);
    try std.testing.expectError(error.BadControlVector, cvec.parseGgufVectors(a, no_arch, 4, 4));

    const nan_raw = try buildSynthGguf(a, &.{ std.math.nan(f32), 1.0, 0.0, 0.0 }, true);
    defer a.free(nan_raw);
    try std.testing.expectError(error.BadControlVector, cvec.parseGgufVectors(a, nan_raw, 4, 4));
}

test "cuda snapshot ring spans handle linear and wrapped sliding windows" {
    const snap = @import("cuda_snapshot.zig");
    const c_mod = @import("cuda_config.zig");

    // Pre-wrap: at=500, window=2048, ring=2560 -> [0..500)
    const s0 = snap.ringSpans(500, 2048, 2560);
    try std.testing.expectEqual(@as(usize, 0), s0.start_slot);
    try std.testing.expectEqual(@as(usize, 500), s0.first_rows);
    try std.testing.expectEqual(@as(usize, 0), s0.second_rows);

    // Wrapped: at=4000, window=2048, ring=2560 -> lo=1952, start=1952, first=608, second=1440
    const s1 = snap.ringSpans(4000, 2048, 2560);
    try std.testing.expectEqual(@as(usize, 1952), s1.start_slot);
    try std.testing.expectEqual(@as(usize, 608), s1.first_rows);
    try std.testing.expectEqual(@as(usize, 1440), s1.second_rows);
    try std.testing.expectEqual(@as(usize, 2048), s1.first_rows + s1.second_rows);

    // Power-of-2 drafter ring (4096): at=5000, window=2048 -> lo=2952, first=1144, second=904
    const s2 = snap.ringSpans(5000, 2048, 4096);
    try std.testing.expectEqual(@as(usize, 2952), s2.start_slot);
    try std.testing.expectEqual(@as(usize, 1144), s2.first_rows);
    try std.testing.expectEqual(@as(usize, 904), s2.second_rows);

    // Byte bound scales with full layers + capped sliding layers + logits
    var cfg: c_mod.Config = .{
        .layers = 52,
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .intermediate = 19968,
        .vocab = 202048,
        .max_position = 1048576,
        .sliding_window = 2048,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.19611613513818404,
        .final_logit_softcapping = 20.0,
    };
    for (0..cfg.layers) |li| cfg.layer_kind[li] = if ((li + 1) % 4 == 0) .full else .sliding;
    const b1000 = snap.bound(&cfg, null, 1000);
    const b5000 = snap.bound(&cfg, null, 5000);
    try std.testing.expect(b5000 > b1000);
    const want_delta: u64 = 13 * (5000 - 1000) * 512 * 2 + 39 * (2048 - 1000) * 512 * 2;
    try std.testing.expectEqual(want_delta, b5000 - b1000);
}

test "gpu_rule subset sampling matches full vocab gpu_full.draw bit-for-bit" {
    const lanes = @import("lanes");
    const gpa = std.testing.allocator;
    var logits: [1024]f32 = undefined;
    var state: u64 = 0x1234_5678_9abc_def0;
    for (&logits, 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const raw: i32 = @intCast((state >> 48) & 0xFFFF);
        v.* = @as(f32, @floatFromInt(raw - 32768)) / 4096.0;
        if (i == 77 or i == 199) v.* = 5.25; // explicit exact tie
    }
    const smp: lanes.Sampling = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 64, .min_p = 0.02, .seed = 42 };
    const inv_t: f32 = @floatCast(1.0 / smp.temperature);

    // Exact top-64 sorted in (key(v * inv_t) desc, id asc) order, matching tf_mg_topk_f32_p1/p2.
    var cands: [64]lanes.gpu_rule.Cand = undefined;
    _ = lanes.gpu_rule.topCands(&logits, inv_t, &cands);
    var vals: [64]f32 = undefined;
    var ids: [64]u32 = undefined;
    for (cands, 0..) |c, i| {
        vals[i] = logits[c.i];
        ids[i] = c.i;
    }

    for (0..32) |pos| {
        const want = try lanes.gpu_full.draw(gpa, &logits, smp, @intCast(pos), null);
        const got = try lanes.gpu_rule.sample(gpa, &vals, smp, @intCast(pos), &ids);
        try std.testing.expectEqual(want, got);
    }
}

test "cuda_tree: buildTreeMeta, packPathNibbles, isChainDraftParents, and makeParams contracts" {
    const t = std.testing;
    const tr = @import("cuda_tree.zig");
    const parents = [_]i32{ -1, 0, 0, 1, 2, 3 };
    var rope: [6]i64 = undefined;
    var masks: [6]u16 = undefined;
    try tr.buildTreeMeta(100, &parents, &rope, &masks);
    try t.expectEqualSlices(i64, &.{ 100, 101, 101, 102, 102, 103 }, &rope);
    try t.expectEqualSlices(u16, &.{ 0b000001, 0b000011, 0b000101, 0b001011, 0b010101, 0b101011 }, &masks);
    try t.expectError(error.BadWindow, tr.buildTreeMeta(100, &.{ 0, 0 }, &rope, &masks));
    try t.expectError(error.BadWindow, tr.buildTreeMeta(100, &.{ -1, 1 }, &rope, &masks));

    try t.expect(tr.isChainDraftParents(&.{ -1, 0, 1, 2 }));
    try t.expect(!tr.isChainDraftParents(&.{ -1, -1, 0, 1 }));
    try t.expect(tr.isContiguousPath(&.{ 0, 1, 2 }));
    try t.expect(!tr.isContiguousPath(&.{ 0, 2, 4 }));

    const nibs = try tr.packPathNibbles(&.{ 0, 2, 4 }, 6);
    try t.expectEqual(@as(u64, 0x420), nibs);
    try t.expectError(error.BadWindow, tr.packPathNibbles(&.{ 1, 2 }, 6));
    try t.expectError(error.BadWindow, tr.packPathNibbles(&.{ 0, 4, 2 }, 6));

    const pg = tr.makeParams(50, null, 15);
    try t.expectEqual(@as(f32, 0.0), pg.noise_w);
    const ps = tr.makeParams(50, .{ .temperature = 1.0, .seed = 42, .top_p = 0.95, .top_k = 64 }, 15);
    try t.expectEqual(@as(u64, 42), ps.seed);
    try t.expectEqual(@as(f32, 0.7), ps.noise_w);
}

test "muse_glimmer exl3: parses BobClawblaw mcg EXL3 config" {
    const a = std.testing.allocator;
    const exl3_json = try std.mem.replaceOwned(
        u8,
        a,
        stock_q4_json,
        "\"quant_method\": \"fractional_q4\",\n    \"bits\": 4,\n    \"group_size\": 256,\n    \"format\": \"packed\"",
        "\"quant_method\": \"exl3\",\n    \"bits\": 4.0,\n    \"codebook\": \"mcg\"",
    );
    defer a.free(exl3_json);
    const c = try cfg_mod.Config.parse(a, exl3_json, null);
    try std.testing.expectEqual(cfg_mod.Quant.exl3, c.quant);
    try std.testing.expectEqual(cfg_mod.Dtype.bf16, c.dtype);
}
