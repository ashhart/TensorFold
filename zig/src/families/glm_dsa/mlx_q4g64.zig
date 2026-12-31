//! MLX affine 4-bit/64 (mlx-q4g64) config contract, linear shape math, and Metal refusal detection for GLM-5.3 (#5285).
const std = @import("std");

pub const Mode = enum { affine };

pub const Spec = struct {
    bits: u8 = 4,
    group_size: u16 = 64,
    mode: Mode = .affine,
};

pub const QuantKind = enum { none, mlx_q4g64, mlx_other };

pub const CheckpointFormat = enum { exlr8, split_tfq_v6, split_tfq_v5, mlx_q4g64, mlx_other, unknown };

pub const ParseError = error{
    BadConfig,
    NotGlmMoeDsa,
    MissingMlxQuantization,
    UnsupportedMlxBits,
    UnsupportedMlxGroupSize,
    UnsupportedMlxMode,
    OutOfMemory,
};

pub const PackedShape = struct {
    words_cols: usize,
    scales_cols: usize,
    weight_bytes: usize,
    scale_bytes: usize,
    bias_bytes: usize,
    total_bytes: usize,
};

const max_config_bytes: usize = 256 << 10;

/// Parse and validate MLX affine 4-bit/64 quantization fields from a glm_moe_dsa config.json.
pub fn parseQuantSpec(gpa: std.mem.Allocator, json: []const u8) ParseError!Spec {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadConfig,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfig;
    const root = parsed.value.object;
    const mt = root.get("model_type") orelse return error.NotGlmMoeDsa;
    if (mt != .string or !std.mem.eql(u8, mt.string, "glm_moe_dsa")) return error.NotGlmMoeDsa;

    const qval = root.get("quantization") orelse root.get("quantization_config") orelse return error.MissingMlxQuantization;
    if (qval != .object) return error.BadConfig;
    const q = qval.object;

    if (q.get("quant_method")) |qm| {
        if (qm != .string) return error.BadConfig;
        if (!std.mem.eql(u8, qm.string, "mlx") and !std.mem.eql(u8, qm.string, "mlx-q4g64")) {
            return error.MissingMlxQuantization;
        }
    }

    const bits_val = q.get("bits") orelse return error.BadConfig;
    if (bits_val != .integer or bits_val.integer <= 0) return error.BadConfig;
    const bits: u64 = @intCast(bits_val.integer);
    if (bits != 4) return error.UnsupportedMlxBits;

    const group_val = q.get("group_size") orelse return error.BadConfig;
    if (group_val != .integer or group_val.integer <= 0) return error.BadConfig;
    const group_size: u64 = @intCast(group_val.integer);
    if (group_size != 64) return error.UnsupportedMlxGroupSize;

    if (q.get("mode")) |mode_val| {
        if (mode_val != .string or !std.mem.eql(u8, mode_val.string, "affine")) {
            return error.UnsupportedMlxMode;
        }
    }

    try overrides(q);
    return .{ .bits = 4, .group_size = 64, .mode = .affine };
}

/// Object-valued module overrides must be affine 4-bit/64 too (glm_ax `width`); `false` exclusions are skipped.
fn overrides(q: std.json.ObjectMap) ParseError!void {
    var it = q.iterator();
    while (it.next()) |e| if (e.value_ptr.* == .object) try override(e.value_ptr.object);
}

/// One module's override: a missing or different bits, group_size or mode makes the pack mixed-width MLX.
fn override(o: std.json.ObjectMap) ParseError!void {
    if (o.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return error.UnsupportedMlxMode;
    const b = o.get("bits") orelse return error.UnsupportedMlxBits;
    if (b != .integer or b.integer != 4) return error.UnsupportedMlxBits;
    const g = o.get("group_size") orelse return error.UnsupportedMlxGroupSize;
    if (g != .integer or g.integer != 64) return error.UnsupportedMlxGroupSize;
}

/// Non-throwing classification of a config.json buffer for Metal checkpoint admission.
pub fn classifyConfigJson(gpa: std.mem.Allocator, json: []const u8) QuantKind {
    _ = parseQuantSpec(gpa, json) catch |err| switch (err) {
        error.UnsupportedMlxBits, error.UnsupportedMlxGroupSize, error.UnsupportedMlxMode => return .mlx_other,
        else => return .none,
    };
    return .mlx_q4g64;
}

/// Inspect config.json inside `dir` (bounded to 256 KiB) without reading weight shards.
pub fn detectInDir(io: std.Io, dir: std.Io.Dir) QuantKind {
    const gpa = std.heap.page_allocator;
    const data = dir.readFileAlloc(io, "config.json", gpa, .limited(max_config_bytes)) catch return .none;
    defer gpa.free(data);
    return classifyConfigJson(gpa, data);
}

/// Packed uint32 weight words and BF16 per-group scales/biases for one MLX affine linear projection.
pub fn packedLinearShape(out_features: usize, in_features: usize, spec: Spec) error{InvalidLinearShape}!PackedShape {
    if (out_features == 0 or in_features == 0) return error.InvalidLinearShape;
    if (spec.bits != 4 or spec.group_size != 64 or spec.mode != .affine) return error.InvalidLinearShape;
    if (in_features % spec.group_size != 0) return error.InvalidLinearShape;
    const total_bits = std.math.mul(usize, in_features, spec.bits) catch return error.InvalidLinearShape;
    if (total_bits % 32 != 0) return error.InvalidLinearShape;
    const words_cols = total_bits / 32;
    const scales_cols = in_features / spec.group_size;
    const words_count = std.math.mul(usize, out_features, words_cols) catch return error.InvalidLinearShape;
    const scales_count = std.math.mul(usize, out_features, scales_cols) catch return error.InvalidLinearShape;
    const weight_bytes = std.math.mul(usize, words_count, @sizeOf(u32)) catch return error.InvalidLinearShape;
    const scale_bytes = std.math.mul(usize, scales_count, @sizeOf(u16)) catch return error.InvalidLinearShape;
    const bias_bytes = scale_bytes;
    const sb = std.math.add(usize, scale_bytes, bias_bytes) catch return error.InvalidLinearShape;
    const total_bytes = std.math.add(usize, weight_bytes, sb) catch return error.InvalidLinearShape;
    return .{
        .words_cols = words_cols,
        .scales_cols = scales_cols,
        .weight_bytes = weight_bytes,
        .scale_bytes = scale_bytes,
        .bias_bytes = bias_bytes,
        .total_bytes = total_bytes,
    };
}

const testing = std.testing;

test "glm_dsa mlx_q4g64: accepts valid MLX affine 4-bit/64 quantization and quantization_config forms" {
    const gpa = testing.allocator;
    const c1 =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":64,"mode":"affine"}}
    ;
    const c2 =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":64,"model.embed_tokens":false}}
    ;
    const c3 =
        \\{"model_type":"glm_moe_dsa","quantization_config":{"quant_method":"mlx","bits":4,"group_size":64}}
    ;
    for ([_][]const u8{ c1, c2, c3 }) |raw| {
        const s = try parseQuantSpec(gpa, raw);
        try testing.expectEqual(Spec{ .bits = 4, .group_size = 64, .mode = .affine }, s);
        try testing.expectEqual(QuantKind.mlx_q4g64, classifyConfigJson(gpa, raw));
    }
}

test "glm_dsa mlx_q4g64: rejects unsupported bits/group_size/mode, non-MLX quant_method, and explicit nulls" {
    const gpa = testing.allocator;
    const bad_bits =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":8,"group_size":64,"mode":"affine"}}
    ;
    try testing.expectError(error.UnsupportedMlxBits, parseQuantSpec(gpa, bad_bits));
    try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, bad_bits));

    const bad_group =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":128,"mode":"affine"}}
    ;
    try testing.expectError(error.UnsupportedMlxGroupSize, parseQuantSpec(gpa, bad_group));
    try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, bad_group));

    const bad_mode =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":64,"mode":"mxfp4"}}
    ;
    try testing.expectError(error.UnsupportedMlxMode, parseQuantSpec(gpa, bad_mode));
    try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, bad_mode));

    const null_mode =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":64,"mode":null}}
    ;
    try testing.expectError(error.UnsupportedMlxMode, parseQuantSpec(gpa, null_mode));
    try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, null_mode));

    // Non-MLX quant_method values (EXL3, ModelOpt, FITQ) must never classify as MLX.
    for ([_][]const u8{
        \\{"model_type":"glm_moe_dsa","quantization_config":{"quant_method":"exl3","bits":4,"group_size":64}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization_config":{"quant_method":"modelopt","bits":4,"group_size":64}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization_config":{"quant_method":"fitq","bits":4,"group_size":64}}
        ,
        \\{"model_type":"glm_moe_dsa"}
        ,
        \\{"model_type":"qwen4","quantization":{"bits":4,"group_size":64}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":null}
        ,
    }) |raw| {
        try testing.expectEqual(QuantKind.none, classifyConfigJson(gpa, raw));
    }

    try testing.expectError(error.BadConfig, parseQuantSpec(gpa, "{\"model_type\":\"glm_moe_dsa\",\"quantization\":null}"));
    try testing.expectError(error.NotGlmMoeDsa, parseQuantSpec(gpa, "{\"model_type\":\"qwen4\",\"quantization\":{\"bits\":4,\"group_size\":64}}"));
}

test "glm_dsa mlx_q4g64: per-module overrides must be affine 4-bit/64; boolean exclusions stay 4-bit/64" {
    const gpa = testing.allocator;
    // (a) A mixed-width pack: an 8-bit head under 4-bit/64 defaults is MLX, but not mlx-q4g64.
    const head8 =
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"mode":"affine","lm_head":{"group_size":64,"bits":8}}}
    ;
    try testing.expectError(error.UnsupportedMlxBits, parseQuantSpec(gpa, head8));
    try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, head8));
    // Any other mismatched or incomplete override is mixed-width too, also in quantization_config.
    for ([_][]const u8{
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"model.layers.0.mlp.gate":{"group_size":32,"bits":4}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"group_size":64,"bits":4,"mode":"mxfp4"}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"group_size":64}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"bits":4}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"group_size":"64","bits":4}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization_config":{"quant_method":"mlx","group_size":64,"bits":4,"lm_head":{"group_size":64,"bits":6}}}
        ,
    }) |raw| try testing.expectEqual(QuantKind.mlx_other, classifyConfigJson(gpa, raw));

    // (b) uniform affine 4-bit/64 overrides and (c) `false` exclusions, alone or together, stay mlx-q4g64.
    for ([_][]const u8{
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"group_size":64,"bits":4}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":{"group_size":64,"bits":4,"mode":"affine"}}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":false}}
        ,
        \\{"model_type":"glm_moe_dsa","quantization":{"group_size":64,"bits":4,"lm_head":false,"model.embed_tokens":{"group_size":64,"bits":4}}}
        ,
    }) |raw| {
        try testing.expectEqual(Spec{}, try parseQuantSpec(gpa, raw));
        try testing.expectEqual(QuantKind.mlx_q4g64, classifyConfigJson(gpa, raw));
    }
}

test "glm_dsa mlx_q4g64: packed linear shape math matches GLM-5.3 dimensions and rejects bad shapes" {
    const spec: Spec = .{};
    // GLM-5.3 MoE expert gate_proj: [2048, 6144] -> 768 u32 words/row, 96 BF16 scales + 96 BF16 biases per row.
    const expert = try packedLinearShape(2048, 6144, spec);
    try testing.expectEqual(@as(usize, 768), expert.words_cols);
    try testing.expectEqual(@as(usize, 96), expert.scales_cols);
    try testing.expectEqual(@as(usize, 2048 * 768 * 4), expert.weight_bytes);
    try testing.expectEqual(@as(usize, 2048 * 96 * 2), expert.scale_bytes);
    try testing.expectEqual(expert.scale_bytes, expert.bias_bytes);
    try testing.expectEqual(expert.weight_bytes + 2 * expert.scale_bytes, expert.total_bytes);

    // Invalid dimensions and overflow fail closed.
    try testing.expectError(error.InvalidLinearShape, packedLinearShape(0, 6144, spec));
    try testing.expectError(error.InvalidLinearShape, packedLinearShape(2048, 0, spec));
    try testing.expectError(error.InvalidLinearShape, packedLinearShape(2048, 6140, spec));
    try testing.expectError(error.InvalidLinearShape, packedLinearShape(std.math.maxInt(usize), 64, spec));
}

test "glm_dsa mlx_q4g64: allocation failures in parseQuantSpec leave zero leaks" {
    const raw =
        \\{"model_type":"glm_moe_dsa","quantization":{"bits":4,"group_size":64,"mode":"affine"}}
    ;
    const Case = struct {
        fn run(gpa: std.mem.Allocator, json: []const u8) !void {
            _ = try parseQuantSpec(gpa, json);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Case.run, .{raw});
}
