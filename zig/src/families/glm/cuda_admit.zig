//! GLM's CUDA admission from config.json: TFQ by its files, EXL3 by its block, the rest ModelOpt.
const std = @import("std");
const core = @import("core");
const exl3 = @import("cuda_exl3.zig");
const formats = @import("cuda_formats.zig");

/// Whether the engine reads this checkpoint; `is_tfq` from cuda_tfq3.isTfq3 (its tables, not config.json).
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8, is_tfq: bool, why: *core.modelopt.Why) !void {
    if (is_tfq or plain(gpa, config_json)) return;
    return if (exl3.isExl3(gpa, config_json)) exl3.admit(gpa, config_json, why) else formats.admit(gpa, config_json, why);
}

/// GLM-5.4's bf16 release: a glm_loop config that names no quantization anywhere.
pub fn plain(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    const t = root.get("model_type") orelse return false;
    if (t != .string or !std.mem.eql(u8, t.string, @import("config_loop.zig").model_type)) return false;
    const text = root.get("text_config") orelse return false;
    return !root.contains("quantization_config") and text == .object and !text.object.contains("quantization_config");
}

const testing = std.testing;

test "GLM-5.4 config: a bf16 glm_loop checkpoint is admitted; another type's, or a quantization block, is not plain" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try admit(gpa, @embedFile("glm54_config_fixture.json"), false, &why);
    for ([_][]const u8{
        "{\"model_type\": \"glm5_next\", \"text_config\": {}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\"}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {\"quantization_config\": {\"quant_method\": \"awq\"}}}",
        "{\"model_type\": \"glm_loop\"}",
        "[]",
    }) |text| try testing.expect(!plain(gpa, text));
}

/// The quantization block of 0xSero/GLM-5.3-Flash-EXL3-Spark at 2642851741 (its other fields left out).
pub const spark_mul1 =
    \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 2.05,
    \\ "head_bits": 5, "out_scales": "always", "codebook": "mul1"}}
;

test "GLM EXL3: the CUDA checkpoints served on 2866350d5c are still admitted" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const kept = [_][]const u8{
        // the Mia-AiLab pack: mcg routed experts, the rest bf16
        \\{"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mcg", "head_bits": 16}}
        ,
        // the 3.5 bpw routed-experts-only pack: an average, no "bits"
        \\{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5039, "codebook": "mcg", "head_bits": 16, "scope": "glm53_routed_experts_only"}}
        ,
        // GLM-5.3-Flash NVFP4 (ModelOpt), one GB10 and two
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
        \\ {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}
        ,
        // ModelOpt MIXED_PRECISION
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
        \\ "model.language_model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}}}}
    };
    for (kept) |text| try admit(gpa, text, false, &why);
    // TFQ-4.5bit: its tables decide, whatever config.json declares
    for (kept ++ [_][]const u8{ spark_mul1, "{}" }) |text| try admit(gpa, text, true, &why);
}

test "GLM EXL3: an all-EXL3 mul1 checkpoint is refused by name, before any weight is read" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try testing.expectError(error.UnsupportedQuant, admit(gpa, spark_mul1, false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
    // a mul1 block under text_config is the same kind
    try testing.expectError(error.UnsupportedQuant, admit(gpa, "{\"text_config\": {\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mul1\"}}}", false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
}
