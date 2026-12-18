//! Bolt config checks beside the released uniform/Super config suite.
const std = @import("std");
const cfg = @import("config.zig");
const bolt_checks = @import("config_bolt.zig");
const Why = cfg.Why;
const parse = cfg.parse;
const Kind = cfg.Kind;
const Moe = cfg.Moe;
const Config = cfg.Config;
const Format = cfg.Format;
const bolt =
    \\{"model_type": "nemotron_h_omni", "eos_token_id": 11, "llm_config": {"model_type": "nemotron_h_puzzle",
    \\ "hidden_size": 4096, "vocab_size": 131072, "mamba_num_heads": 128, "mamba_head_dim": 64, "n_groups": 8,
    \\ "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
    \\ "num_experts": 512, "moe_latent_size": 1024, "moe_shared_expert_intermediate_size": 5376,
    \\ "routed_scaling_factor": 5.0, "eos_token_id": 2, "time_step_limit": [0.0, {"__float__": "Infinity"}],
    \\ "block_configs": [{"block_type": "mamba"},
    \\  {"block_type": "moe", "moe_intermediate_size": 2048, "n_routed_experts": 240, "num_experts_per_tok": 9},
    \\  {"block_type": "attention"},
    \\  {"block_type": "moe", "moe_intermediate_size": 2560, "n_routed_experts": 496, "num_experts_per_tok": 9}]},
    \\ "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
;
test "a Bolt config: omni wrapper, puzzle blocks with their own experts and widths, LatentMoE" {
    var why: Why = .{};
    const c = try parse(std.testing.allocator, bolt, &why);
    try std.testing.expectEqual(@as(usize, 4), c.layers);
    try std.testing.expectEqual(Kind.attention, c.kinds[2]);
    try std.testing.expectEqual(@as(usize, 9), c.top_k);
    try std.testing.expectEqual(@as(usize, 9), c.slots());
    try std.testing.expectEqual(@as(usize, 1024), c.expertDims());
    try std.testing.expectEqual(Moe{ .experts = 240, .width = 2048 }, c.layerMoe(1));
    try std.testing.expectEqual(Moe{ .experts = 496, .width = 2560 }, c.layerMoe(3));
    try std.testing.expectEqual(@as(usize, 496), c.experts);
    try std.testing.expectEqual(@as(usize, 2560), c.expert_width);
    try std.testing.expectEqual(@as(usize, 18560), c.projDim());
    try std.testing.expect(c.isEos(2) and c.isEos(11));
    try std.testing.expectEqual(std.math.inf(f32), c.dt_max);
    try std.testing.expectEqual(Format.modelopt, c.format);
    try std.testing.expect(c.omni and c.bolt and c.shares == 1);
}

test "a negative moe_latent_size is refused before it is cast to a width" {
    const a = std.testing.allocator;
    const text = try std.mem.replaceOwned(u8, a, bolt, "\"moe_latent_size\": 1024", "\"moe_latent_size\": -1024");
    defer a.free(text);
    try std.testing.expect(!std.mem.eql(u8, text, bolt));
    var why: Why = .{};
    try std.testing.expectError(error.BadConfig, parse(a, text, &why));
}

test "a top-k above any one layer's expert count is refused, though the largest layer holds enough" {
    const a = std.testing.allocator;
    const small = "\"moe_intermediate_size\": 2048, \"n_routed_experts\": 240, \"num_experts_per_tok\": 9";
    const text = try std.mem.replaceOwned(u8, a, bolt, small, "\"moe_intermediate_size\": 2048, \"n_routed_experts\": 8, \"num_experts_per_tok\": 9");
    defer a.free(text);
    try std.testing.expect(!std.mem.eql(u8, text, bolt));
    var why: Why = .{};
    try std.testing.expectError(error.BadConfig, parse(a, text, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "layer 1 picks 9 of its 8 experts") != null);
}

test "an expert count off the router gemv's 4-row tile is refused before load; Bolt's own counts are not" {
    const a = std.testing.allocator;
    var why: Why = .{};
    const own = try parse(a, bolt, &why);
    try std.testing.expectEqual(@as(?usize, null), bolt_checks.offTile(own));
    const small = "\"n_routed_experts\": 240";
    for ([_][]const u8{ "241", "242", "243", "244" }) |e| {
        const odd = try std.fmt.allocPrint(a, "\"n_routed_experts\": {s}", .{e});
        defer a.free(odd);
        const text = try std.mem.replaceOwned(u8, a, bolt, small, odd);
        defer a.free(text);
        try std.testing.expect(!std.mem.eql(u8, text, bolt));
        const c = try parse(a, text, &why);
        // E = 241 clamps its last tile to rows 237..240 over 236..239; 244 ends on a whole tile
        const want: ?usize = if (c.moe[1].experts % 4 == 0) null else 1;
        try std.testing.expectEqual(want, bolt_checks.offTile(c));
    }
}

test "Bolt is refused on a tensor-unit chip before loading; Lightning is not" {
    var why: Why = .{};
    const c = try parse(std.testing.allocator, bolt, &why);
    try std.testing.expectError(error.BoltNeedsRowKernels, cfg.checkDevice(c, true));
    try cfg.checkDevice(c, false);
    const l = try parse(std.testing.allocator, cfg.lightning, &why);
    try cfg.checkDevice(l, true);
}

test "the Bolt checkpoint's own config.json, when it is on this machine" {
    const io = std.testing.io;
    const dir = "/storage/models/nemotron-bolt-74b-24gb";
    std.Io.Dir.cwd().access(io, dir ++ "/config.json", .{}) catch return error.SkipZigTest;
    const c = try Config.read(std.testing.allocator, io, dir);
    try std.testing.expectEqual(@as(usize, 88), c.layers);
    try std.testing.expectEqual(@as(usize, 40), c.count(.moe));
    try std.testing.expectEqual(@as(usize, 8), c.count(.attention));
    try std.testing.expectEqual(@as(usize, 496), c.experts);
    try std.testing.expectEqual(Moe{ .experts = 240, .width = 2048 }, c.layerMoe(1));
}

test "a Bolt block_type that is not a string is refused as BadConfig" {
    const a = std.testing.allocator;
    const text = try std.mem.replaceOwned(u8, a, bolt, "\"block_type\": \"mamba\"", "\"block_type\": 7");
    defer a.free(text);
    try std.testing.expect(!std.mem.eql(u8, text, bolt));
    var why: Why = .{};
    try std.testing.expectError(error.BadConfig, parse(a, text, &why));
}
