//! Load-time bounds for Ergo: the router kernels' threadgroup arrays.
const std = @import("std");
const shaders = @import("shaders");
const ModelConfig = @import("config.zig").ModelConfig;

fn parseErgo(experts: u32, top_k: u32) !ModelConfig {
    var buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&buf,
        \\{{"model_type": "ergo", "hidden_size": 8192, "num_hidden_layers": 64, "vocab_size": 262144,
        \\ "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        \\ "num_routed_experts": {d}, "num_experts_per_tok": {d}}}
    , .{ experts, top_k });
    return ModelConfig.parseJson(std.testing.allocator, json);
}

test "Ergo router bounds: the published config and the array sizes load, one past either is refused by name" {
    const published = try parseErgo(256, 8);
    try std.testing.expectEqual(@as(usize, 256), published.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), published.num_experts_per_tok);
    const widest = try parseErgo(shaders.ergo_max_router_experts, shaders.ergo_max_router_topk);
    try std.testing.expectEqual(@as(usize, shaders.ergo_max_router_experts), widest.n_routed_experts);
    try std.testing.expectEqual(@as(usize, shaders.ergo_max_router_topk), widest.num_experts_per_tok);
    try std.testing.expectError(error.TooManyRouterExperts, parseErgo(shaders.ergo_max_router_experts + 1, 8));
    try std.testing.expectError(error.RouterTopKTooLarge, parseErgo(256, shaders.ergo_max_router_topk + 1));
}
