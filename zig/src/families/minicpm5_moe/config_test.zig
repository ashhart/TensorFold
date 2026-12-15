//! The release config.json admitted with its own values; every planted change refused by the key it touches.
const std = @import("std");
const cfg = @import("config.zig");

pub const release = @embedFile("fixtures/config.json");

fn admit(a: std.mem.Allocator, raw: []const u8) !struct { c: ?cfg.Config, why: []const u8 } {
    var why: []const u8 = "";
    const c = try cfg.parse(a, raw, &why);
    return .{ .c = c, .why = why };
}

/// The release config with `from` replaced by `to` once; a missing `from` fails the test.
pub fn edited(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, release, from) orelse return error.TestFixtureEdit;
    return std.mem.concat(a, u8, &.{ release[0..at], to, release[at + from.len ..] });
}

test "config: the release's config.json is admitted with every value it states" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try admit(arena.allocator(), release);
    const c = got.c orelse return error.TestUnexpectedRefusal;
    try std.testing.expectEqual(@as(u32, 2048), c.hidden);
    try std.testing.expectEqual(@as(u32, 8192), c.intermediate);
    try std.testing.expectEqual(@as(u32, 28), c.layers);
    try std.testing.expectEqual(@as(u32, 32), c.heads);
    try std.testing.expectEqual(@as(u32, 2), c.kv_heads);
    try std.testing.expectEqual(@as(u32, 128), c.head_dim);
    try std.testing.expectEqual(@as(u32, 130560), c.vocab);
    try std.testing.expectEqual(@as(u32, 524288), c.window);
    try std.testing.expectEqual(@as(f64, 1e-6), c.eps);
    try std.testing.expectEqual(@as(f64, 5000000), c.rope_theta);
    try std.testing.expect(!c.tie and c.gated);
    try std.testing.expectEqual(@as(u32, 160), c.experts);
    try std.testing.expectEqual(@as(u32, 1), c.shared);
    try std.testing.expectEqual(@as(u32, 16), c.top_k);
    try std.testing.expectEqual(@as(u32, 512), c.moe_inter);
    try std.testing.expectEqual(@as(u32, 1), c.dense_layers);
    try std.testing.expectEqual(@as(f64, 3.66), c.routed_scale);
    try std.testing.expectEqualSlices(u32, &.{ 1, 130073 }, c.eosIds());
    try std.testing.expectEqual(@as(u64, 8192), c.qRows());
    try std.testing.expectEqual(@as(u64, 256), c.kvRows());
    try std.testing.expectEqual(@as(u32, 512), c.sharedInter());
    try std.testing.expectEqual(@as(u32, 27), c.moeLayers());
    try std.testing.expect(!c.isMoe(0));
    for (1..28) |l| try std.testing.expect(c.isMoe(l));
}

test "config: planted changes are refused by the key they touch" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { from: []const u8, to: []const u8, why: []const u8 }{
        .{ .from = "\"use_cache\": true,", .to = "\"use_cache\": true, \"scale_emb\": 12,", .why = "config key \"scale_emb\" is not implemented for minicpm5_moe" },
        .{ .from = "\"use_cache\": true,", .to = "\"use_cache\": true, \"norm_topk_prob\": false,", .why = "config key \"norm_topk_prob\" is not implemented" },
        .{ .from = "\"model_type\": \"minicpm5_moe\"", .to = "\"model_type\": \"minicpm4\"", .why = "config key \"model_type\" must be \"minicpm5_moe\"" },
        .{ .from = "\"MiniCPM5MoEForCausalLM\"", .to = "\"MiniCPMForCausalLM\"", .why = "config key \"architectures\"" },
        .{ .from = "\"hidden_act\": \"silu\"", .to = "\"hidden_act\": \"gelu\"", .why = "config key \"hidden_act\" must be \"silu\"" },
        .{ .from = "\"rope_scaling\": null", .to = "\"rope_scaling\": {\"type\": \"yarn\"}", .why = "config key \"rope_scaling\" must be null" },
        .{ .from = "\"torch_dtype\": \"bfloat16\"", .to = "\"torch_dtype\": \"float16\"", .why = "config key \"torch_dtype\" must be \"bfloat16\"" },
        .{ .from = "\"num_key_value_heads\": 2", .to = "\"num_key_value_heads\": 3", .why = "config key \"num_key_value_heads\" must be a divisor" },
        .{ .from = "\"num_experts_per_tok\": 16", .to = "\"num_experts_per_tok\": 161", .why = "\"num_experts_per_tok\" must be an integer from 1 to 64" },
        .{ .from = "\"num_experts_per_tok\": 16", .to = "\"num_experts_per_tok\": 0", .why = "\"num_experts_per_tok\" must be an integer from 1 to 64" },
        .{ .from = "\"first_k_dense_replace\": 1", .to = "\"first_k_dense_replace\": 29", .why = "\"first_k_dense_replace\" must be at most num_hidden_layers" },
        .{ .from = "\"routed_scaling_factor\": 3.66,", .to = "", .why = "config.json has no \"routed_scaling_factor\"" },
        .{ .from = "\"routed_scaling_factor\": 3.66", .to = "\"routed_scaling_factor\": -1", .why = "\"routed_scaling_factor\" must be a value in (0, 1000)" },
        .{ .from = "\"use_gated_attention\": true", .to = "\"use_gated_attention\": 1", .why = "\"use_gated_attention\" must be true or false" },
        .{ .from = "\"head_dim\": 128", .to = "\"head_dim\": 127", .why = "\"head_dim\" must be an even width" },
        .{ .from = "[1, 130073]", .to = "[1, 130560]", .why = "\"eos_token_id\" must be an id or a list" },
        .{ .from = "\"n_shared_experts\": 1", .to = "\"n_shared_experts\": 1.5", .why = "\"n_shared_experts\" must be an integer" },
    };
    for (cases) |case| {
        const got = try admit(a, try edited(a, case.from, case.to));
        if (got.c != null) {
            std.debug.print("admitted after {s} -> {s}\n", .{ case.from, case.to });
            return error.TestExpectedRefusal;
        }
        if (std.mem.indexOf(u8, got.why, case.why) == null) {
            std.debug.print("{s} -> {s}: got \"{s}\"\n", .{ case.from, case.to, got.why });
            return error.TestWrongRefusal;
        }
    }
    try std.testing.expectEqualStrings("config.json is not valid JSON", (try admit(a, "{")).why);
}
