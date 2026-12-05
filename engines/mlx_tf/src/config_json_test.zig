//! Host parse tests for the model_type -> arch decision in config_json.zig.
const std = @import("std");
const json = @import("config_json.zig");
const config = @import("config.zig");
const Arch = config.Arch;
const parseJson = json.Methods.parseJson;

fn parseType(a: std.mem.Allocator, bytes: []const u8) !Arch {
    const cfg = try parseJson(a, bytes);
    return cfg.arch;
}

fn typeDoc(a: std.mem.Allocator, mtype: []const u8) []u8 {
    return std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000}}", .{mtype}) catch unreachable;
}

test "model_type: every recognised alias still parses to its arch" {
    const a = std.testing.allocator;
    const cases = [_]struct { mtype: []const u8, arch: Arch }{
        .{ .mtype = "llama", .arch = .qwen2_dense },
        .{ .mtype = "mistral", .arch = .qwen2_dense },
        .{ .mtype = "mixtral", .arch = .qwen2_dense },
        .{ .mtype = "qwen2", .arch = .qwen2_dense },
        .{ .mtype = "qwen3", .arch = .qwen2_dense },
        .{ .mtype = "qwen3_moe", .arch = .qwen2_dense },
        .{ .mtype = "gemma2", .arch = .qwen2_dense },
        .{ .mtype = "gemma3", .arch = .qwen2_dense },
        .{ .mtype = "gemma3_text", .arch = .qwen2_dense },
        .{ .mtype = "gemma4", .arch = .qwen2_dense },
        .{ .mtype = "gemma4_text", .arch = .qwen2_dense },
        .{ .mtype = "gemma4_unified", .arch = .qwen2_dense },
        .{ .mtype = "gemma4_unified_text", .arch = .qwen2_dense },
        .{ .mtype = "deepseek_v2", .arch = .qwen2_dense },
        .{ .mtype = "deepseek_v3", .arch = .qwen2_dense },
        .{ .mtype = "deepseek_v32", .arch = .qwen2_dense },
        .{ .mtype = "glm4", .arch = .qwen2_dense },
        .{ .mtype = "glm", .arch = .qwen2_dense },
        .{ .mtype = "glm4_moe", .arch = .qwen2_dense },
        .{ .mtype = "glm4_moe_lite", .arch = .qwen2_dense },
        .{ .mtype = "glm_moe_dsa", .arch = .qwen2_dense },
        .{ .mtype = "glm5", .arch = .qwen2_dense },
        .{ .mtype = "lfm2", .arch = .qwen2_dense },
        .{ .mtype = "lfm2_vl", .arch = .qwen2_dense },
        .{ .mtype = "lfm2_moe", .arch = .qwen2_dense },
        .{ .mtype = "nemotron_h", .arch = .nemotron_h },
        .{ .mtype = "ergo", .arch = .ergo },
        .{ .mtype = "qwen3_5", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_5_text", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_5_moe", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_5_moe_text", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_next", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_6_moe", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_6_moe_text", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_vl", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_vl_text", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_vl_moe", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_vl_moe_text", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_5_vl", .arch = .qwen35_hybrid },
        .{ .mtype = "qwen3_5_vl_text", .arch = .qwen35_hybrid },
    };
    for (cases) |c| {
        const bytes = typeDoc(a, c.mtype);
        defer a.free(bytes);
        try std.testing.expectEqual(c.arch, parseType(a, bytes));
    }
}

test "model_type: an unrecognised type is refused instead of served as Qwen3.5" {
    const a = std.testing.allocator;
    const unknown = [_][]const u8{ "qwen4_moe", "qwen4_exp", "qwen4_exp_text", "qwen3_8", "lfm3", "dots_ocr" };
    for (unknown) |mtype| {
        const bytes = typeDoc(a, mtype);
        defer a.free(bytes);
        try std.testing.expectError(error.UnsupportedModelType, parseType(a, bytes));
    }
}

test "model_type: absent key keeps the Qwen3.5 default and text_config wins" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(Arch.qwen35_hybrid, try parseType(a, "{\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000}"));
    try std.testing.expectEqual(Arch.qwen35_hybrid, try parseType(a, "{\"model_type\":\"qwen3_5\",\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000,\"text_config\":{\"model_type\":\"qwen3_5_text\",\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000}}"));
    try std.testing.expectEqual(Arch.ergo, try parseType(a, "{\"architectures\":[\"ErgoForCausalLM\"],\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000}"));
    try std.testing.expectError(error.UnsupportedModelType, parseType(a, "{\"model_type\":\"qwen3_5\",\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000,\"text_config\":{\"model_type\":\"qwen4_moe\",\"hidden_size\":1024,\"num_attention_heads\":8,\"num_hidden_layers\":4,\"vocab_size\":32000}}"));
}
