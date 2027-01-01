//! Clean-room Phase-1 text-only routing and bounds checks for MiniCPM-o 5.5 checkpoints on Qwen3.5-MoE backbones.
const std = @import("std");

pub const Error = error{
    NotMiniCpmO,
    UnsupportedMiniCpmOArchitecture,
    UnsupportedMiniCpmOTextBackbone,
    UnsupportedMiniCpmOVersion,
    UnsupportedMiniCpmOMrope,
    InvalidMiniCpmOConfig,
    OverflowMiniCpmOConfig,
};

pub const TextRoute = struct {
    text_tower: std.json.ObjectMap,
    has_vision: bool,
    has_audio: bool,
    has_tts: bool,
    canvas_mrope: bool,
    version: ?[]const u8,
};

/// Non-text multimodal tensor prefixes skipped during Phase-1 text-only serving of MiniCPM-o 5.5 checkpoints.
pub const non_text_prefixes = [_][]const u8{
    "vpm.",
    "resampler.",
    "apm.",
    "audio_projection_layer.",
    "tts.",
    "llm.mtp.",
};

pub const max_layers: usize = 128;
pub const max_experts: usize = 256;
pub const max_top_k: usize = 15;

/// True when `root` declares `model_type == "minicpmo"`.
pub fn isMiniCpmO(root: std.json.ObjectMap) bool {
    const v = root.get("model_type") orelse return false;
    return v == .string and std.mem.eql(u8, v.string, "minicpmo");
}

/// Actionable Phase-1 fail-closed refusal when multimodal flags or inputs target a MiniCPM-o 5.5 checkpoint.
pub fn multimodalRefusal() []const u8 {
    return "MiniCPM-o 5.5 Phase 1 supports text-only serving; vision, audio, TTS, and canvas multimodal inputs are not enabled yet (serve without --vision)";
}

/// True when `root` declares neither `quantization` nor `quantization_config` (raw BF16 checkpoint).
pub fn isUnquantizedBf16(root: std.json.ObjectMap) bool {
    const has_q = if (root.get("quantization")) |v| v != .null else false;
    const has_qc = if (root.get("quantization_config")) |v| v != .null else false;
    return !has_q and !has_qc;
}

/// Actionable Phase-1 fail-closed refusal when an unquantized BF16 MiniCPM-o 5.5 MoE targets CUDA.
pub fn cudaBf16Refusal() []const u8 {
    return "MiniCPM-o 5.5 unquantized BF16 MoE is not supported on CUDA in Phase 1; use a quantized checkpoint (MLX affine, ModelOpt, or EXL3) or serve BF16 on HIP/Metal";
}

/// Returns `cudaBf16Refusal()` when `dir/config.json` is an unquantized BF16 MiniCPM-o 5.5 checkpoint, else null.
pub fn cudaUnquantizedRefusalForDir(io: std.Io, dir: []const u8) ?[]const u8 {
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return null;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.page_allocator, .limited(2 * 1024 * 1024)) catch return null;
    defer std.heap.page_allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    if (!isMiniCpmO(root)) return null;
    return if (isUnquantizedBf16(root)) cudaBf16Refusal() else null;
}

/// True when `name` belongs to a non-text MiniCPM-o 5.5 tower (vision, audio, TTS, or MTP side weights).
pub fn isNonTextTensor(name: []const u8) bool {
    for (non_text_prefixes) |p| if (std.mem.startsWith(u8, name, p)) return true;
    return false;
}

/// Bounded check of `dir/config.json` to identify a MiniCPM-o checkpoint directory for Phase-1 multimodal refusals.
pub fn isMiniCpmODir(io: std.Io, dir: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return false;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.page_allocator, .limited(2 * 1024 * 1024)) catch return false;
    defer std.heap.page_allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, raw, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and isMiniCpmO(parsed.value.object);
}

/// Resolves a text-weight namespace across bare, `language_model.`, and MiniCPM-o `llm.` prefixes, refusing ambiguity.
pub fn textNamespace(comptime has_fn: anytype, source: anytype, suffix: []const u8) ![]const u8 {
    var found: ?[]const u8 = null;
    for ([_][]const u8{ "", "language_model.", "llm." }) |prefix| {
        var name: [96]u8 = undefined;
        const key = std.fmt.bufPrint(&name, "{s}{s}", .{ prefix, suffix }) catch return error.MissingTextNamespace;
        if (has_fn(source, key)) {
            if (found != null) return error.AmbiguousTextNamespace;
            found = prefix;
        }
    }
    return found orelse error.MissingTextNamespace;
}

/// Validates a MiniCPM-o 5.5 config and extracts its `qwen3_5_moe` text tower (flat, `llm_config`, or `text_config`).
pub fn resolveTextRoute(root: std.json.ObjectMap) Error!TextRoute {
    if (!isMiniCpmO(root)) return error.NotMiniCpmO;
    if (root.get("architectures")) |arch| {
        if (arch != .array or arch.array.items.len == 0) return error.UnsupportedMiniCpmOArchitecture;
        var ok = false;
        for (arch.array.items) |item| {
            if (item != .string) return error.UnsupportedMiniCpmOArchitecture;
            if (std.mem.eql(u8, item.string, "MiniCPMO")) ok = true;
        }
        if (!ok) return error.UnsupportedMiniCpmOArchitecture;
    }
    const ver: ?[]const u8 = if (root.get("version")) |v| blk: {
        if (v != .string) return error.UnsupportedMiniCpmOVersion;
        if (!std.mem.eql(u8, v.string, "5.5")) return error.UnsupportedMiniCpmOVersion;
        break :blk v.string;
    } else null;
    const canvas_mrope = if (root.get("mrope_mode")) |m| blk: {
        if (m != .string) return error.UnsupportedMiniCpmOMrope;
        if (std.mem.eql(u8, m.string, "canvas")) break :blk true;
        if (std.mem.eql(u8, m.string, "default") or std.mem.eql(u8, m.string, "mrope")) break :blk false;
        return error.UnsupportedMiniCpmOMrope;
    } else false;
    const has_llm = if (root.get("llm_config")) |v| v != .null else false;
    const has_text = if (root.get("text_config")) |v| v != .null else false;
    if (has_llm and has_text) return error.InvalidMiniCpmOConfig;
    const tower: std.json.ObjectMap = if (has_llm) blk: {
        const v = root.get("llm_config").?;
        if (v != .object) return error.InvalidMiniCpmOConfig;
        break :blk v.object;
    } else if (has_text) blk: {
        const v = root.get("text_config").?;
        if (v != .object) return error.InvalidMiniCpmOConfig;
        break :blk v.object;
    } else root;
    const nested = has_llm or has_text;
    const root_tmt = if (root.get("text_model_type")) |v| blk: {
        if (v != .string) return error.UnsupportedMiniCpmOTextBackbone;
        break :blk v.string;
    } else null;
    const nested_mt = if (nested) if (tower.get("model_type")) |v| blk: {
        if (v != .string) return error.UnsupportedMiniCpmOTextBackbone;
        break :blk v.string;
    } else null else null;
    const chosen = root_tmt orelse nested_mt orelse return error.UnsupportedMiniCpmOTextBackbone;
    if (!isSupportedTextBackbone(chosen, nested)) return error.UnsupportedMiniCpmOTextBackbone;
    if (root_tmt != null and nested_mt != null and !std.mem.eql(u8, root_tmt.?, nested_mt.?)) return error.UnsupportedMiniCpmOTextBackbone;
    const has_vision = try optionalBool(root, "init_vision", false);
    const has_audio = try optionalBool(root, "init_audio", false);
    const has_tts = try optionalBool(root, "init_tts", false);
    try validateGeometry(tower);
    return .{ .text_tower = tower, .has_vision = has_vision, .has_audio = has_audio, .has_tts = has_tts, .canvas_mrope = canvas_mrope, .version = ver };
}

/// Returns `"qwen3_5_moe"` when `root` is a valid MiniCPM-o 5.5 Qwen3.5-MoE checkpoint, else null (fail closed).
pub fn routedModelType(root: std.json.ObjectMap) ?[]const u8 {
    if (!isMiniCpmO(root)) return null;
    _ = resolveTextRoute(root) catch return null;
    return "qwen3_5_moe";
}

fn isSupportedTextBackbone(name: []const u8, nested: bool) bool {
    if (std.mem.eql(u8, name, "qwen3_5_moe_text")) return true;
    return nested and std.mem.eql(u8, name, "qwen3_5_moe");
}

fn optionalBool(o: std.json.ObjectMap, key: []const u8, fallback: bool) Error!bool {
    const v = o.get(key) orelse return fallback;
    if (v == .null) return fallback;
    if (v != .bool) return error.InvalidMiniCpmOConfig;
    return v.bool;
}

fn posInt(o: std.json.ObjectMap, key: []const u8) Error!usize {
    const v = o.get(key) orelse return error.InvalidMiniCpmOConfig;
    if (v != .integer or v.integer < 1 or v.integer > std.math.maxInt(u32)) return error.InvalidMiniCpmOConfig;
    return @intCast(v.integer);
}

fn validateGeometry(t: std.json.ObjectMap) Error!void {
    const hidden = try posInt(t, "hidden_size");
    const layers = try posInt(t, "num_hidden_layers");
    const vocab = try posInt(t, "vocab_size");
    const heads = try posInt(t, "num_attention_heads");
    const kv_heads = try posInt(t, "num_key_value_heads");
    const experts = try posInt(t, "num_experts");
    const top_k = try posInt(t, "num_experts_per_tok");
    const moe_inter = try posInt(t, "moe_intermediate_size");
    const shared_inter = try posInt(t, "shared_expert_intermediate_size");
    const k_heads = try posInt(t, "linear_num_key_heads");
    const v_heads = try posInt(t, "linear_num_value_heads");
    const dk = try posInt(t, "linear_key_head_dim");
    const dv = try posInt(t, "linear_value_head_dim");
    const conv = try posInt(t, "linear_conv_kernel_dim");
    const head_dim: usize = if (t.get("head_dim")) |v| blk: {
        if (v == .null or (v == .integer and v.integer == 0)) break :blk hidden / heads;
        if (v != .integer or v.integer < 1 or v.integer > std.math.maxInt(u32)) return error.InvalidMiniCpmOConfig;
        break :blk @intCast(v.integer);
    } else hidden / heads;
    if (t.get("max_position_embeddings")) |v| {
        if (v != .integer or v.integer < 1 or v.integer > std.math.maxInt(u32)) return error.InvalidMiniCpmOConfig;
    }
    if (layers > max_layers or head_dim == 0 or heads % kv_heads != 0 or v_heads % k_heads != 0) return error.InvalidMiniCpmOConfig;
    if (experts > max_experts or top_k >= experts or top_k > max_top_k or moe_inter != shared_inter) return error.InvalidMiniCpmOConfig;
    const q = std.math.mul(usize, heads, head_dim) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, q, 2) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, kv_heads, head_dim) catch return error.OverflowMiniCpmOConfig;
    const k_dim = std.math.mul(usize, k_heads, dk) catch return error.OverflowMiniCpmOConfig;
    const v_dim = std.math.mul(usize, v_heads, dv) catch return error.OverflowMiniCpmOConfig;
    const qkv = std.math.add(usize, std.math.mul(usize, k_dim, 2) catch return error.OverflowMiniCpmOConfig, v_dim) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, qkv, conv) catch return error.OverflowMiniCpmOConfig;
    const state = std.math.mul(usize, v_dim, dk) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, state, 4) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, hidden, shared_inter) catch return error.OverflowMiniCpmOConfig;
    _ = std.math.mul(usize, hidden, vocab) catch return error.OverflowMiniCpmOConfig;
}

const minicpmo_55_fixture =
    \\{
    \\  "architectures": ["MiniCPMO"],
    \\  "model_type": "minicpmo",
    \\  "text_model_type": "qwen3_5_moe_text",
    \\  "version": "5.5",
    \\  "mrope_mode": "canvas",
    \\  "init_vision": true,
    \\  "init_audio": true,
    \\  "init_tts": true,
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "intermediate_size": 512,
    \\  "linear_conv_kernel_dim": 4,
    \\  "linear_key_head_dim": 128,
    \\  "linear_num_key_heads": 16,
    \\  "linear_num_value_heads": 32,
    \\  "linear_value_head_dim": 128,
    \\  "vocab_size": 248168,
    \\  "max_position_embeddings": 262144,
    \\  "tie_word_embeddings": false
    \\}
;

test "minicpmo 5.5: official flat config and nested llm_config route cleanly to qwen3_5_moe" {
    const gpa = std.testing.allocator;
    const flat = try std.json.parseFromSlice(std.json.Value, gpa, minicpmo_55_fixture, .{});
    defer flat.deinit();
    const route = try resolveTextRoute(flat.value.object);
    try std.testing.expect(route.has_vision and route.has_audio and route.has_tts and route.canvas_mrope);
    try std.testing.expectEqualStrings("5.5", route.version.?);
    try std.testing.expectEqualStrings("qwen3_5_moe", routedModelType(flat.value.object).?);

    const nested_json =
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","version":"5.5","llm_config":{
        \\"model_type":"qwen3_5_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,
        \\"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"linear_conv_kernel_dim":4,
        \\"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,
        \\"linear_value_head_dim":128,"vocab_size":248168}}
    ;
    const nested = try std.json.parseFromSlice(std.json.Value, gpa, nested_json, .{});
    defer nested.deinit();
    const nroute = try resolveTextRoute(nested.value.object);
    try std.testing.expect(!nroute.has_vision and !nroute.has_audio and !nroute.canvas_mrope);
    try std.testing.expectEqualStrings("qwen3_5_moe", routedModelType(nested.value.object).?);
}

test "minicpmo 5.5: incompatible backbones, bad metadata, and overflowing dims fail closed" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { old: []const u8, new: []const u8, err: Error }{
        .{ .old = "\"model_type\": \"minicpmo\"", .new = "\"model_type\": \"qwen3_5_moe\"", .err = error.NotMiniCpmO },
        .{ .old = "\"MiniCPMO\"", .new = "\"MiniCPMV\"", .err = error.UnsupportedMiniCpmOArchitecture },
        .{ .old = "\"version\": \"5.5\"", .new = "\"version\": \"2.6\"", .err = error.UnsupportedMiniCpmOVersion },
        .{ .old = "\"mrope_mode\": \"canvas\"", .new = "\"mrope_mode\": \"temporal3d\"", .err = error.UnsupportedMiniCpmOMrope },
        .{ .old = "\"text_model_type\": \"qwen3_5_moe_text\"", .new = "\"text_model_type\": \"qwen2\"", .err = error.UnsupportedMiniCpmOTextBackbone },
        .{ .old = "\"init_vision\": true", .new = "\"init_vision\": \"yes\"", .err = error.InvalidMiniCpmOConfig },
        .{ .old = "\"num_experts\": 256", .new = "\"num_experts\": 512", .err = error.InvalidMiniCpmOConfig },
        .{ .old = "\"num_experts_per_tok\": 8", .new = "\"num_experts_per_tok\": 16", .err = error.InvalidMiniCpmOConfig },
        .{ .old = "\"moe_intermediate_size\": 512", .new = "\"moe_intermediate_size\": 1024", .err = error.InvalidMiniCpmOConfig },
        .{ .old = "\"num_key_value_heads\": 2", .new = "\"num_key_value_heads\": 3", .err = error.InvalidMiniCpmOConfig },
        .{ .old = "\"linear_num_value_heads\": 32", .new = "\"linear_num_value_heads\": 4294967295", .err = error.InvalidMiniCpmOConfig },
    };
    const ovf = try std.json.parseFromSlice(std.json.Value, gpa,
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","text_model_type":"qwen3_5_moe_text",
        \\"hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        \\"linear_num_value_heads":2147483648,"linear_value_head_dim":2147483648,"vocab_size":248168}
    , .{});
    defer ovf.deinit();
    try std.testing.expectError(error.OverflowMiniCpmOConfig, resolveTextRoute(ovf.value.object));
    try std.testing.expect(routedModelType(ovf.value.object) == null);
    for (cases) |c| {
        const bad = try std.mem.replaceOwned(u8, gpa, minicpmo_55_fixture, c.old, c.new);
        defer gpa.free(bad);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bad, .{});
        defer parsed.deinit();
        try std.testing.expectError(c.err, resolveTextRoute(parsed.value.object));
        try std.testing.expect(routedModelType(parsed.value.object) == null);
    }
    // Both llm_config and text_config non-null is ambiguous and refused.
    const both = try std.json.parseFromSlice(std.json.Value, gpa, "{\"model_type\":\"minicpmo\",\"llm_config\":{},\"text_config\":{}}", .{});
    defer both.deinit();
    try std.testing.expectError(error.InvalidMiniCpmOConfig, resolveTextRoute(both.value.object));
}

test "minicpmo 5.5: non-text prefixes, llm namespace resolution, and dir check" {
    try std.testing.expect(isNonTextTensor("vpm.embeddings.patch_embedding.weight"));
    try std.testing.expect(isNonTextTensor("resampler.kv_proj.weight"));
    try std.testing.expect(isNonTextTensor("apm.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(isNonTextTensor("audio_projection_layer.linear1.weight"));
    try std.testing.expect(isNonTextTensor("tts.model.layers.0.weight"));
    try std.testing.expect(!isNonTextTensor("llm.model.embed_tokens.weight"));
    try std.testing.expect(!isNonTextTensor("llm.lm_head.weight"));
    try std.testing.expect(std.mem.indexOf(u8, multimodalRefusal(), "text-only") != null);

    const Fake = struct {
        keys: []const []const u8,
        fn has(self: @This(), k: []const u8) bool {
            for (self.keys) |item| if (std.mem.eql(u8, item, k)) return true;
            return false;
        }
    };
    const llm_only: Fake = .{ .keys = &.{"llm.model.embed_tokens.weight"} };
    try std.testing.expectEqualStrings("llm.", try textNamespace(Fake.has, llm_only, "model.embed_tokens.weight"));
    const ambig: Fake = .{ .keys = &.{ "llm.model.embed_tokens.weight", "language_model.model.embed_tokens.weight" } };
    try std.testing.expectError(error.AmbiguousTextNamespace, textNamespace(Fake.has, ambig, "model.embed_tokens.weight"));
    const empty: Fake = .{ .keys = &.{} };
    try std.testing.expectError(error.MissingTextNamespace, textNamespace(Fake.has, empty, "model.embed_tokens.weight"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try std.testing.expect(!isMiniCpmODir(std.testing.io, dir));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = minicpmo_55_fixture });
    try std.testing.expect(isMiniCpmODir(std.testing.io, dir));
    try std.testing.expect(cudaUnquantizedRefusalForDir(std.testing.io, dir) != null);
    const quant_json = try std.mem.replaceOwned(u8, std.testing.allocator, minicpmo_55_fixture, "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": false, \"quantization\": {\"bits\": 4, \"group_size\": 64}");
    defer std.testing.allocator.free(quant_json);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = quant_json });
    try std.testing.expect(cudaUnquantizedRefusalForDir(std.testing.io, dir) == null);
    const flat_p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, minicpmo_55_fixture, .{});
    defer flat_p.deinit();
    try std.testing.expect(isUnquantizedBf16(flat_p.value.object));
    const quant_p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, quant_json, .{});
    defer quant_p.deinit();
    try std.testing.expect(!isUnquantizedBf16(quant_p.value.object));
}
