//! config.json admission on the host: a model_type the engine does not know is refused by name (#6501), every recognised alias still parses.
const std = @import("std");
const config = @import("config.zig");
const json = @import("config_json.zig").Methods;
const t = std.testing;

fn archOf(a: std.mem.Allocator, mtype: []const u8) !config.Arch {
    const src = try std.fmt.allocPrint(a,
        \\{{"model_type":"{s}","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5}}
    , .{mtype});
    defer a.free(src);
    return (try json.parseJson(a, src)).arch;
}

test "model_type refusal: an unknown type is refused, not served as a Qwen3.5 hybrid" {
    try t.expectError(error.UnsupportedModelType, archOf(t.allocator, "qwen4_moe"));
    try t.expectError(error.UnsupportedModelType, archOf(t.allocator, "smollm3"));
}

test "model_type routing: every recognised alias still parses" {
    try t.expectEqual(config.Arch.qwen2_dense, try archOf(t.allocator, "llama"));
    try t.expectEqual(config.Arch.qwen2_dense, try archOf(t.allocator, "qwen3_moe"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_5"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_5_text"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_next"));
    // the VL text towers that load beside a vision_config keep the hybrid route they had
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_vl"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_vl_text"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_vl_moe_text"));
    try t.expectEqual(config.Arch.qwen35_hybrid, try archOf(t.allocator, "qwen3_5_vl_text"));
}

test "model_type default: a config without model_type is still the Qwen3.5 hybrid" {
    const c = try json.parseJson(t.allocator,
        \\{"hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5}
    );
    try t.expectEqual(config.Arch.qwen35_hybrid, c.arch);
}

test "model_type source: text_config's type wins over the root's, as a VL checkpoint needs" {
    const c = try json.parseJson(t.allocator,
        \\{"model_type":"qwen3_vl","text_config":{"model_type":"qwen3_vl_text","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5},"vision_config":{"model_type":"qwen3_vl"}}
    );
    try t.expectEqual(config.Arch.qwen35_hybrid, c.arch);
    try t.expectError(error.UnsupportedModelType, json.parseJson(t.allocator,
        \\{"model_type":"qwen3_vl","text_config":{"model_type":"qwen4_vl_text","hidden_size":1024,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8}}
    ));
}
