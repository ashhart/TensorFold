//! Checkpoint geometry for the Xe2 Flash Next kernel images.
const std = @import("std");

const Pack = @import("xpu_tfqpacks.zig").Pack;

pub const Format = enum { mlx_q4, fp8, tfq };

pub const Shape = struct {
    layers: usize,
    hidden: u32,
    low: u32,
    experts: u32,
    topk: u32,
    expert_width: u32,
    q_heads: usize,
    v_heads: usize,
    format: Format = .mlx_q4,
    pack: Pack = .ultra,

    pub fn qwen4(s: Shape) bool {
        return s.format != .mlx_q4;
    }

    pub fn name(s: Shape) []const u8 {
        return switch (s.format) {
            .mlx_q4 => if (s.layers == 40) "Qwen4-35B-A3B MLX-Q4-G32" else "Qwen3.8 Flash Next",
            .fp8 => "Qwen4-35B-A3B FP8 W8A16",
            .tfq => s.pack.name(),
        };
    }

    pub fn wide(s: Shape) u32 {
        return s.hidden * 4;
    }

    pub fn linear(s: Shape) usize {
        return s.layers * 3 / 4;
    }

    pub fn attention(s: Shape) usize {
        return s.layers / 4;
    }
};

pub const flash_next: Shape = .{ .layers = 48, .hidden = 2560, .low = 320, .experts = 512, .topk = 10, .expert_width = 640, .q_heads = 24, .v_heads = 48 };
pub const qwen4_fp8: Shape = .{ .layers = 40, .hidden = 2048, .low = 256, .experts = 256, .topk = 8, .expert_width = 512, .q_heads = 16, .v_heads = 32, .format = .fp8 };
pub const qwen4_q4g32: Shape = .{ .layers = 40, .hidden = 2048, .low = 256, .experts = 256, .topk = 8, .expert_width = 512, .q_heads = 16, .v_heads = 32, .format = .mlx_q4 };

fn fp8Block(q: std.json.ObjectMap) bool {
    const block = q.get("weight_block_size") orelse return false;
    if (block != .array or block.array.items.len != 2) return false;
    for (block.array.items) |item| if (!isInteger(item, 128)) return false;
    return true;
}

fn q4Group32(q: std.json.ObjectMap) bool {
    const bits = q.get("bits") orelse return false;
    const group = q.get("group_size") orelse return false;
    if (!isInteger(bits, 4) or !isInteger(group, 32)) return false;
    if (q.get("mode")) |mode| return mode == .string and std.mem.eql(u8, mode.string, "affine");
    return true;
}

fn isInteger(value: std.json.Value, expected: usize) bool {
    return value == .integer and value.integer >= 0 and @as(u64, @intCast(value.integer)) == expected;
}

fn expect(map: std.json.ObjectMap, key: []const u8, expected: usize) !void {
    if (!isInteger(map.get(key) orelse return error.UnsupportedXpuFlashNextShape, expected)) return error.UnsupportedXpuFlashNextShape;
}

fn expectString(map: std.json.ObjectMap, key: []const u8, expected: []const u8) !void {
    const v = map.get(key) orelse return error.UnsupportedXpuFlashNextShape;
    if (v != .string or !std.mem.eql(u8, v.string, expected)) return error.UnsupportedXpuFlashNextShape;
}

fn expectNumber(map: std.json.ObjectMap, key: []const u8, expected: f64) !void {
    const v = map.get(key) orelse return error.UnsupportedXpuFlashNextShape;
    const number: f64 = switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => return error.UnsupportedXpuFlashNextShape,
    };
    if (number != expected) return error.UnsupportedXpuFlashNextShape;
}

fn expectFalse(map: std.json.ObjectMap, key: []const u8) !void {
    const v = map.get(key) orelse return error.UnsupportedXpuFlashNextShape;
    if (v != .bool or v.bool) return error.UnsupportedXpuFlashNextShape;
}

fn arithmetic(t: std.json.ObjectMap) !void {
    try expectString(t, "model_type", "qwen4_moe_text");
    try expectString(t, "hidden_act", "silu");
    try expectString(t, "output_gate_type", "sigmoid");
    try expectString(t, "mamba_ssm_dtype", "float32");
    try expectFalse(t, "attention_bias");
    try expectFalse(t, "tie_word_embeddings");
    try expectNumber(t, "rms_norm_eps", 1e-6);
    try expectNumber(t, "partial_rotary_factor", 0.25);
    const rope = t.get("rope_parameters") orelse return error.UnsupportedXpuFlashNextShape;
    if (rope != .object) return error.UnsupportedXpuFlashNextShape;
    try expectString(rope.object, "rope_type", "default");
    try expectNumber(rope.object, "rope_theta", 10_000_000);
    try expectNumber(rope.object, "partial_rotary_factor", 0.25);
}

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Shape {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    const sidecar = try std.fs.path.join(gpa, &.{ dir, "moe_L00.tffp6" });
    defer gpa.free(sidecar);
    const stat = std.Io.Dir.cwd().statFile(io, sidecar, .{}) catch |err| switch (err) {
        error.FileNotFound => return parse(gpa, bytes),
        else => return err,
    };
    return parseWithSidecar(gpa, bytes, try Pack.candidate(stat.size));
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Shape {
    return parseWithSidecar(gpa, bytes, null);
}

pub fn parseWithSidecar(gpa: std.mem.Allocator, bytes: []const u8, pack: ?Pack) !Shape {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedXpuFlashNextShape;
    const root = parsed.value.object;
    const tag = root.get("model_type") orelse return error.UnsupportedXpuFlashNextShape;
    if (tag != .string) return error.UnsupportedXpuFlashNextShape;
    if (std.mem.eql(u8, tag.string, "qwen4_exp")) return flash_next;
    if (!std.mem.eql(u8, tag.string, "qwen4_moe")) return error.UnsupportedXpuFlashNextShape;

    const s: Shape = if (pack) |tier| blk: {
        if (root.contains("quantization_config") or root.contains("quantization")) return error.UnsupportedQwen4XpuFormat;
        var tfq = qwen4_fp8;
        tfq.format = .tfq;
        tfq.pack = tier;
        break :blk tfq;
    } else blk: {
        const quant = root.get("quantization_config") orelse root.get("quantization") orelse return error.UnsupportedQwen4XpuFormat;
        if (quant != .object) return error.UnsupportedQwen4XpuFormat;
        const method = quant.object.get("quant_method");
        break :blk if (method) |m| (if (m != .string) return error.UnsupportedQwen4XpuFormat else if (std.mem.eql(u8, m.string, "fp8") and fp8Block(quant.object)) qwen4_fp8 else if (std.mem.eql(u8, m.string, "affine") and q4Group32(quant.object)) qwen4_q4g32 else return error.UnsupportedQwen4XpuFormat) else if (q4Group32(quant.object)) qwen4_q4g32 else return error.UnsupportedQwen4XpuFormat;
    };

    const config = root.get("text_config") orelse return error.UnsupportedXpuFlashNextShape;
    if (config != .object) return error.UnsupportedXpuFlashNextShape;
    const t = config.object;
    try arithmetic(t);
    try expect(t, "hidden_size", s.hidden);
    try expect(t, "num_hidden_layers", s.layers);
    try expect(t, "num_attention_heads", s.q_heads);
    try expect(t, "num_key_value_heads", 2);
    try expect(t, "head_dim", 256);
    try expect(t, "linear_num_key_heads", 16);
    try expect(t, "linear_num_value_heads", s.v_heads);
    try expect(t, "linear_key_head_dim", 128);
    try expect(t, "linear_value_head_dim", 128);
    try expect(t, "linear_conv_kernel_dim", 4);
    try expect(t, "num_experts", s.experts);
    try expect(t, "num_experts_per_tok", s.topk);
    try expect(t, "moe_intermediate_size", s.expert_width);
    try expect(t, "shared_expert_intermediate_size", s.expert_width);
    try expect(t, "hc_count", 4);
    try expect(t, "hc_lowrank", s.low);
    try expect(t, "vocab_size", 248320);
    try expect(t, "indexer_n_heads", 4);
    try expect(t, "indexer_kv_heads", 1);
    try expect(t, "indexer_head_dim", 128);
    try expect(t, "indexer_budget", 2048);
    try expect(t, "indexer_compress_ratio", 4);
    try expect(t, "ngram_size", 3);
    try expect(t, "heads_per_ngram", 8);
    try expect(t, "ple_embed_dim", s.hidden);
    try expect(t, "ple_conv_kernel_size", 4);
    const ple = t.get("ple_layer_ids") orelse return error.UnsupportedXpuFlashNextShape;
    if (ple != .array or ple.array.items.len != 1 or !isInteger(ple.array.items[0], 2)) return error.UnsupportedXpuFlashNextShape;
    const kinds = t.get("layer_types") orelse return error.UnsupportedXpuFlashNextShape;
    if (kinds != .array or kinds.array.items.len != s.layers) return error.UnsupportedXpuFlashNextShape;
    for (kinds.array.items, 0..) |kind, i| {
        const expected = if (i % 4 == 3) "full_attention" else "linear_attention";
        if (kind != .string or !std.mem.eql(u8, kind.string, expected)) return error.UnsupportedXpuFlashNextShape;
    }
    return s;
}
