//! Every model_type the engine recognised before unknown types were refused, still parsed to the same architecture.
const std = @import("std");
const config = @import("config.zig");
const Arch = config.Arch;
const json = @import("config_json.zig");
const ergo_sample = @import("ergo_config_test.zig").sample_json;

const Row = struct { model_type: []const u8, arch: Arch };

/// One row per model_type string the parser compared against, with the architecture it parsed to.
const rows = [_]Row{
    .{ .model_type = "nemotron_h", .arch = .nemotron_h },
    .{ .model_type = "llama", .arch = .qwen2_dense },
    .{ .model_type = "mistral", .arch = .qwen2_dense },
    .{ .model_type = "mixtral", .arch = .qwen2_dense },
    .{ .model_type = "qwen2", .arch = .qwen2_dense },
    .{ .model_type = "qwen3", .arch = .qwen2_dense },
    .{ .model_type = "qwen3_moe", .arch = .qwen2_dense },
    .{ .model_type = "gemma2", .arch = .qwen2_dense },
    .{ .model_type = "gemma3", .arch = .qwen2_dense },
    .{ .model_type = "gemma3_text", .arch = .qwen2_dense },
    .{ .model_type = "gemma4", .arch = .qwen2_dense },
    .{ .model_type = "gemma4_text", .arch = .qwen2_dense },
    .{ .model_type = "gemma4_unified", .arch = .qwen2_dense },
    .{ .model_type = "gemma4_unified_text", .arch = .qwen2_dense },
    .{ .model_type = "deepseek_v2", .arch = .qwen2_dense },
    .{ .model_type = "deepseek_v3", .arch = .qwen2_dense },
    .{ .model_type = "deepseek_v32", .arch = .qwen2_dense },
    .{ .model_type = "glm", .arch = .qwen2_dense },
    .{ .model_type = "glm4", .arch = .qwen2_dense },
    .{ .model_type = "glm4_moe", .arch = .qwen2_dense },
    .{ .model_type = "glm4_moe_lite", .arch = .qwen2_dense },
    .{ .model_type = "glm_moe_dsa", .arch = .qwen2_dense },
    .{ .model_type = "glm5", .arch = .qwen2_dense },
    .{ .model_type = "lfm2", .arch = .qwen2_dense },
    .{ .model_type = "lfm2_vl", .arch = .qwen2_dense },
    .{ .model_type = "lfm2_moe", .arch = .qwen2_dense },
    .{ .model_type = "qwen3_5", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_5_text", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_5_vl", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_5_vl_text", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_vl", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_vl_text", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_vl_moe", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_vl_moe_text", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_5_moe", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_5_moe_text", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_next", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_6_moe", .arch = .qwen35_hybrid },
    .{ .model_type = "qwen3_6_moe_text", .arch = .qwen35_hybrid },
};

const body = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4";

fn parsed(model_type: []const u8, nested: bool) !Arch {
    const a = std.testing.allocator;
    const bytes = if (nested)
        try std.fmt.allocPrint(a, "{{\"model_type\":\"wrapper\",\"text_config\":{{\"model_type\":\"{s}\",{s}}}}}", .{ model_type, body })
    else
        try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s}}}", .{ model_type, body });
    defer a.free(bytes);
    return (try json.parse(a, bytes)).arch;
}

test "config parses every model_type it recognised to the same architecture, at the root and under text_config" {
    for (rows) |row| {
        errdefer std.debug.print("model_type {s}\n", .{row.model_type});
        try std.testing.expectEqual(row.arch, try parsed(row.model_type, false));
        try std.testing.expectEqual(row.arch, try parsed(row.model_type, true));
    }
    try std.testing.expectEqual(Arch.ergo, (try json.parse(std.testing.allocator, ergo_sample)).arch);
    // no model_type at all is still a Qwen3.5 config
    const absent = "{" ++ body ++ "}";
    try std.testing.expectEqual(Arch.qwen35_hybrid, (try json.parse(std.testing.allocator, absent)).arch);
}

test "config refuses an unknown model_type under text_config as at the root" {
    try std.testing.expectError(error.UnsupportedModelType, parsed("qwen4_moe", false));
    try std.testing.expectError(error.UnsupportedModelType, parsed("qwen4_moe", true));
}

test "config refuses unknown types containing a familiar family name" {
    for ([_][]const u8{ "unknown_qwen3_5", "qwen3_5_future", "qwen3_vl_future" }) |kind| {
        try std.testing.expectError(error.UnsupportedModelType, parsed(kind, false));
        try std.testing.expectError(error.UnsupportedModelType, parsed(kind, true));
    }
}

test "config ends a Gemma 2 turn at <end_of_turn> 107, not at <start_of_turn> 106, and a Gemma 3 turn at 106" {
    const a = std.testing.allocator;
    const gemma2 = try json.parse(a, "{\"model_type\":\"gemma2\",\"eos_token_id\":1," ++ big_vocab ++ "}");
    try std.testing.expect(gemma2.isEos(1));
    try std.testing.expect(gemma2.isEos(107));
    try std.testing.expect(!gemma2.isEos(106));
    const gemma3 = try json.parse(a, "{\"model_type\":\"gemma3_text\",\"eos_token_id\":[1,106]," ++ big_vocab ++ "}");
    try std.testing.expect(gemma3.isEos(106));
    try std.testing.expect(!gemma3.isEos(107));
}

const big_vocab = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":256000," ++
    "\"num_attention_heads\":8,\"num_key_value_heads\":4,\"head_dim\":128";
