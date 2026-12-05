//! Unwired helper: Hugging Face config.json architecture parser and exact GGUF Q8_0/Q4_0 block dequantizers.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Architecture = enum {
    llama,
    qwen2,
    qwen3,
    qwen3_moe,
    mistral,
    gemma2,
    gemma3,
    deepseek_v3,
    glm4,
    mamba2,
    hybrid_moe,
    unknown,

    pub fn fromName(raw: []const u8) Architecture {
        if (std.ascii.eqlIgnoreCase(raw, "llama") or std.ascii.eqlIgnoreCase(raw, "LlamaForCausalLM")) return .llama;
        if (std.ascii.eqlIgnoreCase(raw, "qwen2") or std.ascii.eqlIgnoreCase(raw, "Qwen2ForCausalLM")) return .qwen2;
        if (std.ascii.eqlIgnoreCase(raw, "qwen3") or std.ascii.eqlIgnoreCase(raw, "Qwen3ForCausalLM")) return .qwen3;
        if (std.ascii.eqlIgnoreCase(raw, "qwen3_moe") or std.ascii.eqlIgnoreCase(raw, "Qwen3MoeForCausalLM")) return .qwen3_moe;
        if (std.ascii.eqlIgnoreCase(raw, "mistral") or std.ascii.eqlIgnoreCase(raw, "MistralForCausalLM")) return .mistral;
        if (std.ascii.eqlIgnoreCase(raw, "gemma2") or std.ascii.eqlIgnoreCase(raw, "Gemma2ForCausalLM")) return .gemma2;
        if (std.ascii.eqlIgnoreCase(raw, "gemma3") or std.ascii.eqlIgnoreCase(raw, "Gemma3ForCausalLM")) return .gemma3;
        if (std.ascii.eqlIgnoreCase(raw, "deepseek_v3") or std.ascii.eqlIgnoreCase(raw, "DeepseekV3ForCausalLM")) return .deepseek_v3;
        if (std.ascii.eqlIgnoreCase(raw, "glm4") or std.ascii.eqlIgnoreCase(raw, "Glm4ForCausalLM")) return .glm4;
        if (std.ascii.eqlIgnoreCase(raw, "mamba2") or std.ascii.eqlIgnoreCase(raw, "Mamba2ForCausalLM")) return .mamba2;
        if (std.ascii.eqlIgnoreCase(raw, "hybrid_moe")) return .hybrid_moe;
        return .unknown;
    }
};

pub const BlockKind = enum { dense_swiglu, moe_swiglu, sliding_window_gqa, mla_moe, ssm_mamba2 };

pub const ModelBlueprint = struct {
    arch: Architecture,
    block_kind: BlockKind,
    num_layers: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    max_position_embeddings: u32 = 32768,
    rope_theta: f64 = 10000.0,
    rms_norm_eps: f64 = 1e-6,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    sliding_window: u32 = 0,
    bits_per_weight: f32 = 16.0,

    /// Estimates parameter byte footprint using exact Q/O (`num_heads * head_dim`) and K/V (`num_kv_heads * head_dim`).
    pub fn estimatedWeightBytes(self: ModelBlueprint) u64 {
        const d: u128 = self.hidden_size;
        const q_dim: u128 = @as(u128, self.num_heads) * @as(u128, self.head_dim);
        const kv_dim: u128 = @as(u128, self.num_kv_heads) * @as(u128, self.head_dim);
        const inter: u128 = self.intermediate_size;
        const layers: u128 = self.num_layers;
        const vocab: u128 = self.vocab_size;
        const attn_params = 2 * d * q_dim + 2 * d * kv_dim;
        const ffn_single = 3 * d * inter;
        const ffn_params = if (self.num_experts > 0) ffn_single * self.num_experts else ffn_single;
        const total_params = (attn_params + ffn_params) * layers + 2 * vocab * d;
        const bytes = @as(f64, @floatFromInt(total_params)) * (@as(f64, self.bits_per_weight) / 8.0);
        if (!std.math.isFinite(bytes) or bytes <= 0) return 0;
        if (bytes >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
        return @intFromFloat(bytes);
    }

    pub fn kvBytesPerToken(self: ModelBlueprint, kv_bytes_per_elem: u64) u64 {
        const prod: u128 = 2 * @as(u128, self.num_layers) * @as(u128, self.num_kv_heads) * @as(u128, self.head_dim) * kv_bytes_per_elem;
        return @intCast(@min(prod, std.math.maxInt(u64)));
    }
};

/// Parses a Hugging Face config.json into a ModelBlueprint, refusing negative or out-of-range integer fields.
pub fn parseHfConfig(a: Allocator, json_bytes: []const u8) !ModelBlueprint {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const obj = parsed.value.object;

    var arch: Architecture = .unknown;
    if (obj.get("model_type")) |mt| if (mt == .string) {
        arch = Architecture.fromName(mt.string);
    };
    if (arch == .unknown) if (obj.get("architectures")) |arr| if (arr == .array and arr.array.items.len > 0) {
        if (arr.array.items[0] == .string) arch = Architecture.fromName(arr.array.items[0].string);
    };

    const num_layers = (try readU32(obj, "num_hidden_layers")) orelse return error.MissingField;
    const hidden = (try readU32(obj, "hidden_size")) orelse return error.MissingField;
    const heads = (try readU32(obj, "num_attention_heads")) orelse return error.MissingField;
    if (num_layers == 0 or hidden == 0 or heads == 0) return error.InvalidConfig;
    const inter = (try readU32(obj, "intermediate_size")) orelse (std.math.mul(u32, hidden, 4) catch return error.InvalidField);
    const kv_heads = (try readU32(obj, "num_key_value_heads")) orelse heads;
    const head_dim = (try readU32(obj, "head_dim")) orelse (hidden / heads);
    if (head_dim == 0) return error.InvalidConfig;
    const vocab = (try readU32(obj, "vocab_size")) orelse 32000;
    const max_pos = (try readU32(obj, "max_position_embeddings")) orelse 32768;
    const rope_theta = (try readF64(obj, "rope_theta")) orelse 10000.0;
    const norm_eps = (try readF64(obj, "rms_norm_eps")) orelse 1e-6;
    const experts = (try readU32(obj, "num_experts")) orelse (try readU32(obj, "n_routed_experts")) orelse 0;
    const top_k = (try readU32(obj, "num_experts_per_tok")) orelse 0;
    const sw = (try readU32(obj, "sliding_window")) orelse 0;

    const kind: BlockKind = switch (arch) {
        .mamba2 => .ssm_mamba2,
        .deepseek_v3 => .mla_moe,
        .qwen3_moe, .hybrid_moe => .moe_swiglu,
        .gemma2, .gemma3 => if (sw > 0) .sliding_window_gqa else .dense_swiglu,
        else => if (experts > 0) .moe_swiglu else if (sw > 0) .sliding_window_gqa else .dense_swiglu,
    };

    return .{
        .arch = arch,
        .block_kind = kind,
        .num_layers = num_layers,
        .hidden_size = hidden,
        .intermediate_size = inter,
        .num_heads = heads,
        .num_kv_heads = kv_heads,
        .head_dim = head_dim,
        .vocab_size = vocab,
        .max_position_embeddings = max_pos,
        .rope_theta = rope_theta,
        .rms_norm_eps = norm_eps,
        .num_experts = experts,
        .num_experts_per_tok = top_k,
        .sliding_window = sw,
    };
}

pub const GgufQuant = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,
    bf16 = 30,

    pub fn blockElements(self: GgufQuant) u32 {
        return switch (self) {
            .f32, .f16, .bf16 => 1,
            .q4_0, .q8_0 => 32,
        };
    }

    pub fn blockBytes(self: GgufQuant) u32 {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q4_0 => 18,
            .q8_0 => 34,
        };
    }

    pub fn avgBitsPerWeight(self: GgufQuant) f32 {
        return (@as(f32, @floatFromInt(self.blockBytes())) * 8.0) / @as(f32, @floatFromInt(self.blockElements()));
    }
};

/// Exact IEEE-754 binary16 to binary32 bit conversion (zero precision loss).
pub fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// Exact BF16 to binary32 bit widening (zero precision loss).
pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact dequantization of one GGUF Q8_0 block (2B f16 scale + 32 x i8 quants) to 32 f32 values.
pub fn dequantQ8_0Block(block: *const [34]u8, out: *[32]f32) void {
    const scale_bits = std.mem.readInt(u16, block[0..2], .little);
    const scale = f16ToF32(scale_bits);
    for (0..32) |i| {
        const q: i8 = @bitCast(block[2 + i]);
        out[i] = scale * @as(f32, @floatFromInt(q));
    }
}

/// Exact dequantization of one GGUF Q4_0 block (2B f16 scale + 16 packed nibbles) to 32 f32 values.
pub fn dequantQ4_0Block(block: *const [18]u8, out: *[32]f32) void {
    const scale_bits = std.mem.readInt(u16, block[0..2], .little);
    const scale = f16ToF32(scale_bits);
    for (0..16) |i| {
        const packed_byte = block[2 + i];
        const lo: i32 = @as(i32, packed_byte & 0x0F) - 8;
        const hi: i32 = @as(i32, packed_byte >> 4) - 8;
        out[i] = scale * @as(f32, @floatFromInt(lo));
        out[i + 16] = scale * @as(f32, @floatFromInt(hi));
    }
}

fn readU32(obj: std.json.ObjectMap, key: []const u8) error{InvalidField}!?u32 {
    const val = obj.get(key) orelse return null;
    if (val != .integer) return error.InvalidField;
    if (val.integer < 0 or val.integer > std.math.maxInt(u32)) return error.InvalidField;
    return @intCast(val.integer);
}

fn readF64(obj: std.json.ObjectMap, key: []const u8) error{InvalidField}!?f64 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| if (std.math.isFinite(f)) f else error.InvalidField,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidField,
    };
}

test "day0_loader parses HF configs, uses num_heads*head_dim for Q/O width, and rejects untrusted overflows" {
    const qwen_moe =
        \\{"model_type":"qwen3_moe","num_hidden_layers":48,"hidden_size":2048,"intermediate_size":768,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"vocab_size":151936,"num_experts":128,"num_experts_per_tok":8,"rope_theta":1000000}
    ;
    const bp = try parseHfConfig(std.testing.allocator, qwen_moe);
    try std.testing.expectEqual(Architecture.qwen3_moe, bp.arch);
    try std.testing.expectEqual(BlockKind.moe_swiglu, bp.block_kind);
    try std.testing.expectEqual(@as(u32, 128), bp.head_dim);

    const gemma =
        \\{"architectures":["Gemma3ForCausalLM"],"num_hidden_layers":1,"hidden_size":2560,"intermediate_size":1024,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":1000,"sliding_window":1024}
    ;
    const gbp = try parseHfConfig(std.testing.allocator, gemma);
    try std.testing.expectEqual(Architecture.gemma3, gbp.arch);
    try std.testing.expectEqual(BlockKind.sliding_window_gqa, gbp.block_kind);
    const expected_params: u64 = (2 * 2560 * 2048 + 2 * 2560 * 1024) + (3 * 2560 * 1024) + (2 * 1000 * 2560);
    try std.testing.expectEqual(expected_params * 2, gbp.estimatedWeightBytes());

    const overflow_cfg =
        \\{"model_type":"llama","num_hidden_layers":5000000000,"hidden_size":2048,"num_attention_heads":16}
    ;
    try std.testing.expectError(error.InvalidField, parseHfConfig(std.testing.allocator, overflow_cfg));

    const neg_cfg =
        \\{"model_type":"llama","num_hidden_layers":-2,"hidden_size":2048,"num_attention_heads":16}
    ;
    try std.testing.expectError(error.InvalidField, parseHfConfig(std.testing.allocator, neg_cfg));
}

test "day0_loader Q8_0, Q4_0, and BF16 block dequant matches exact IEEE-754 arithmetic" {
    var q8_blk: [34]u8 = @splat(0);
    const half_scale: f16 = 0.5;
    std.mem.writeInt(u16, q8_blk[0..2], @bitCast(half_scale), .little);
    q8_blk[2] = @bitCast(@as(i8, 4));
    q8_blk[3] = @bitCast(@as(i8, -6));
    var out: [32]f32 = undefined;
    dequantQ8_0Block(&q8_blk, &out);
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, -3.0), out[1]);

    var q4_blk: [18]u8 = @splat(0);
    const unit_scale: f16 = 1.0;
    std.mem.writeInt(u16, q4_blk[0..2], @bitCast(unit_scale), .little);
    q4_blk[2] = (10 << 4) | 6;
    dequantQ4_0Block(&q4_blk, &out);
    try std.testing.expectEqual(@as(f32, -2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0), out[16]);

    try std.testing.expectEqual(@as(f32, 4.5), GgufQuant.q4_0.avgBitsPerWeight());
    try std.testing.expectEqual(@as(f32, 8.5), GgufQuant.q8_0.avgBitsPerWeight());
    try std.testing.expectEqual(@as(f32, 1.5), bf16ToF32(0x3FC0));
}
