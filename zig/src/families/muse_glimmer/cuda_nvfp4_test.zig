//! Host tests for Muse-Glimmer ModelOpt NVFP4: config admission, refusals, byte accounting and module order.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const nv = @import("cuda_nvfp4.zig");
const df2_cfg = @import("cuda_df2_config.zig");
const t = std.testing;

fn targetJson(gpa: std.mem.Allocator, quant: []const u8, hidden: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa,
        \\{{"architectures":["MuseGlimmerForConditionalGeneration"],"dtype":"bfloat16","model_type":"muse_glimmer",
        \\"quantization_config":{s},"vision_config":{{"hidden_size":1536}},
        \\"text_config":{{"head_dim":128,"hidden_size":{d},"intermediate_size":19968,"max_position_embeddings":1048576,
        \\"model_type":"muse_glimmer_text","num_attention_heads":32,"num_hidden_layers":52,"num_key_value_heads":2,
        \\"rms_norm_eps":1e-5,"sliding_window":2048,"vocab_size":202048,"layer_types":[
    , .{ quant, hidden });
    for (0..52) |i| try out.appendSlice(gpa, if (i == 0) "\"sliding_attention\"" else if (i % 4 == 3) ",\"full_attention\"" else ",\"sliding_attention\"");
    try out.appendSlice(gpa, "]}}");
    return out.toOwnedSlice(gpa);
}

const mixed =
    \\{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","kv_cache_quant_algo":null,
    \\"quantized_layers":{"lm_head":{"quant_algo":"W4A16_NVFP4","group_size":16}}}
;

test "muse_glimmer nvfp4 config: ModelOpt MIXED_PRECISION, NVFP4 and W4A16_NVFP4 admit as modelopt_nvfp4" {
    for ([_][]const u8{
        mixed,
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16}
        ,
        \\{"quant_method":"modelopt","quant_algo":"NVFP4","kv_cache_quant_algo":null}
        ,
    }) |q| {
        const json = try targetJson(t.allocator, q, 6656);
        defer t.allocator.free(json);
        const c = try cfg_mod.Config.parse(t.allocator, json, null);
        try t.expectEqual(cfg_mod.Quant.modelopt_nvfp4, c.quant);
        try t.expectEqual(cfg_mod.Dtype.bf16, c.dtype);
    }
}

test "muse_glimmer nvfp4 config: refuses KV quantization, other algorithms, other groups and lane-misaligned widths" {
    for ([_][]const u8{
        \\{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","kv_cache_quant_algo":"FP8"}
        ,
        \\{"quant_method":"modelopt","quant_algo":"FP8"}
        ,
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":32}
        ,
        \\{"quant_method":"modelopt"}
        ,
    }) |q| {
        const json = try targetJson(t.allocator, q, 6656);
        defer t.allocator.free(json);
        try t.expectError(error.UnsupportedDtype, cfg_mod.Config.parse(t.allocator, json, null));
    }
    const odd = try targetJson(t.allocator, mixed, 6656 + 32);
    defer t.allocator.free(odd);
    try t.expectError(error.InvalidConfig, cfg_mod.Config.parse(t.allocator, odd, null));
}

test "muse_glimmer nvfp4 layout: packed rows pad to 128 and the 30B text weights are 14.59 GiB" {
    try t.expectEqual(@as(u64, 128 * (32 + 4)), try layout.nvfp4MatrixBytes(1, 64));
    try t.expectEqual(@as(u64, 256 * (32 + 4)), try layout.nvfp4MatrixBytes(129, 64));
    try t.expectEqual(@as(u64, 128 * (3328 + 416)), try layout.nvfp4MatrixBytes(128, 6656));
    const json = try targetJson(t.allocator, mixed, 6656);
    defer t.allocator.free(json);
    const c = try cfg_mod.Config.parse(t.allocator, json, null);
    try t.expectEqual(@as(u64, 15_670_553_600), try layout.textWeightBytes(&c));
}

test "muse_glimmer nvfp4 modules: embed, lm_head, then eight projections a layer with their [n, k]" {
    const json = try targetJson(t.allocator, mixed, 6656);
    defer t.allocator.free(json);
    const c = try cfg_mod.Config.parse(t.allocator, json, null);
    var it = nv.ModuleNames.init(&c);
    var n: usize = 0;
    var buf: [256]u8 = undefined;
    while (it.next()) |m| : (n += 1) {
        const name = m.name(&buf);
        if (n == 0) try t.expectEqualStrings("model.language_model.embed_tokens", name);
        if (n == 1) try t.expectEqualStrings("lm_head", name);
        if (n == 2) try t.expectEqualStrings("model.language_model.layers.0.self_attn.q_proj", name);
        if (n == 2 + 8 * 51 + 7) {
            try t.expectEqualStrings("model.language_model.layers.51.mlp.down_proj", name);
            try t.expectEqual([2]usize{ 6656, 19968 }, [2]usize{ m.n, m.k });
        }
        try t.expect(m.k % cfg_mod.nvfp4_lane_inputs == 0);
    }
    try t.expectEqual(@as(usize, 2 + 8 * 52), n);
}

const assistant =
    \\{"architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"hidden_size":6656,"intermediate_size":19968,
    \\"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":202048,"sliding_window":2048,
    \\"quantization_config":{QUANT},
    \\"dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],
    \\"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}
;

fn assistantJson(gpa: std.mem.Allocator, quant: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, gpa, assistant, "{QUANT}", quant);
}

test "muse_glimmer nvfp4 assistant: W4A16_NVFP4 parses and accounts 1.74 GiB; other ModelOpt recipes refuse" {
    const ok = try assistantJson(t.allocator,
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16,"kv_cache_quant_algo":null}
    );
    defer t.allocator.free(ok);
    const dc = try df2_cfg.DConfig.parse(t.allocator, ok);
    try t.expectEqual(cfg_mod.Quant.modelopt_nvfp4, dc.quant);
    try t.expectEqual(@as(u64, 1_870_207_488), try dc.weightBytes());
    for ([_][]const u8{
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":32}
        ,
        \\{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}
        ,
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16,"kv_cache_quant_algo":"FP8"}
        ,
        \\{"quant_method":"gptq"}
        ,
    }) |q| {
        const bad = try assistantJson(t.allocator, q);
        defer t.allocator.free(bad);
        try t.expectError(error.UnsupportedDtype, df2_cfg.DConfig.parse(t.allocator, bad));
    }
}

test "muse_glimmer assistant logit scale: 1.0 and no softcap for every format unless the assistant sets its own" {
    for ([_][]const u8{
        \\null
        ,
        \\{"quant_method":"fractional_q4","bits":4,"group_size":256,"format":"packed"}
        ,
        \\{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16,"kv_cache_quant_algo":null}
        ,
    }) |q| {
        const json = try assistantJson(t.allocator, q);
        defer t.allocator.free(json);
        const dc = try df2_cfg.DConfig.parse(t.allocator, json);
        try t.expectEqual(@as(f32, 1.0), dc.out_mult);
        try t.expectEqual(@as(f32, 0.0), dc.softcap);
    }
    const own = try std.mem.replaceOwned(u8, t.allocator, assistant, "\"sliding_window\":2048,",
        \\"sliding_window":2048,"output_multiplier":0.5,"final_logit_softcapping":30,
    );
    defer t.allocator.free(own);
    const with_quant = try std.mem.replaceOwned(u8, t.allocator, own, "{QUANT}", "null");
    defer t.allocator.free(with_quant);
    const dc = try df2_cfg.DConfig.parse(t.allocator, with_quant);
    try t.expectEqual(@as(f32, 0.5), dc.out_mult);
    try t.expectEqual(@as(f32, 30.0), dc.softcap);
}
