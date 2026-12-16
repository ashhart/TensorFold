//! GGUF architecture and per-layer configuration metadata.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const Arch = config.Arch;
const LayerKind = config.LayerKind;
const QuantFormat = config.QuantFormat;
const MoeStyle = config.MoeStyle;
const RopeType = config.RopeType;
const max_layers = config.max_layers;
const max_eos = config.max_eos;
const addEos = config.addEos;
const gguf = @import("gguf.zig");
const values = @import("config_values.zig");

pub fn parse(a: std.mem.Allocator, gf: *const gguf.GgufFile) !ModelConfig {
    _ = a;
    const arch_str = gf.getString("general.architecture") orelse return error.UnsupportedArchitecture;
    if (gguf.isInkling2Arch(arch_str)) return error.UnsupportedArchitecture;

    const is_llama = std.mem.eql(u8, arch_str, "llama");
    const is_mistral = std.mem.eql(u8, arch_str, "mistral");
    const is_qwen2 = std.mem.eql(u8, arch_str, "qwen2");
    const is_qwen3 = std.mem.eql(u8, arch_str, "qwen3");
    const is_qwen3moe = std.mem.eql(u8, arch_str, "qwen3moe");
    const is_gemma1 = std.mem.eql(u8, arch_str, "gemma");
    const is_gemma2 = std.mem.eql(u8, arch_str, "gemma2");
    const is_gemma3 = std.mem.eql(u8, arch_str, "gemma3");
    const is_qwen = is_qwen2 or is_qwen3 or is_qwen3moe;
    const is_gemma = is_gemma1 or is_gemma2 or is_gemma3;
    if (!(is_llama or is_mistral or is_qwen or is_gemma)) return error.UnsupportedArchitecture;

    const num_layers = ggufUsize(gf, arch_str, "block_count") orelse return error.MissingMetadata;
    if (num_layers == 0) return error.InvalidMetadata;
    if (num_layers > max_layers) return error.TooManyLayers;

    const hidden_size = ggufUsize(gf, arch_str, "embedding_length") orelse return error.MissingMetadata;
    if (hidden_size == 0) return error.InvalidMetadata;

    const ff_len = ggufUsize(gf, arch_str, "feed_forward_length") orelse 0;
    const exp_ff_len = ggufUsize(gf, arch_str, "expert_feed_forward_length") orelse 0;
    const intermediate_size = if (ff_len > 0) ff_len else if (exp_ff_len > 0) exp_ff_len else return error.MissingMetadata;

    const num_heads = ggufUsize(gf, arch_str, "attention.head_count") orelse return error.MissingMetadata;
    if (num_heads == 0) return error.InvalidMetadata;
    const num_kv_heads = ggufUsize(gf, arch_str, "attention.head_count_kv") orelse num_heads;
    if (num_kv_heads == 0) return error.InvalidMetadata;
    // attention maps query head h to key/value head h / (num_heads / num_kv_heads), the rule config.json enforces
    if (num_kv_heads > num_heads or num_heads % num_kv_heads != 0) return error.InvalidMetadata;
    const key_len = ggufUsize(gf, arch_str, "attention.key_length") orelse 0;
    const head_dim = if (key_len > 0) key_len else (hidden_size / num_heads);
    if (head_dim == 0) return error.InvalidMetadata;

    const vocab_size: usize = blk: {
        if (ggufUsize(gf, arch_str, "vocab_size")) |v| {
            if (v > 0) break :blk v;
        }
        if (gf.tokens_loc) |tl| {
            if (tl.count > 0) break :blk std.math.cast(usize, tl.count) orelse return error.InvalidMetadata;
        }
        if (gf.getTensor("token_embd.weight")) |t| {
            if (t.n_dims >= 2 and t.dims[1] > 0) break :blk std.math.cast(usize, t.dims[1]) orelse return error.InvalidMetadata;
        }
        return error.MissingMetadata;
    };

    const max_position = ggufUsize(gf, arch_str, "context_length") orelse 8192;
    const default_eps: f32 = if (is_llama or is_mistral) 1e-5 else 1e-6;
    const rms_eps: f32 = ggufF32(gf, arch_str, "attention.layer_norm_rms_epsilon") orelse default_eps;

    const default_theta: f64 = if (is_llama and vocab_size >= 128_000)
        500_000.0
    else if (is_qwen or is_gemma3)
        1_000_000.0
    else
        10_000.0;
    const rope_theta: f64 = ggufF64(gf, arch_str, "rope.freq_base") orelse default_theta;
    const rope_dims_raw = ggufUsize(gf, arch_str, "rope.dimension_count") orelse 0;
    const rope_dims: usize = if (rope_dims_raw > 0) rope_dims_raw else head_dim;
    const rope_interleaved = is_llama or is_mistral;

    var rope_type: RopeType = .default;
    if (ggufString(gf, arch_str, "rope.scaling.type")) |st| {
        if (std.mem.eql(u8, st, "linear")) {
            rope_type = .linear;
        } else if (std.mem.eql(u8, st, "yarn")) {
            rope_type = .yarn;
        } else if (std.mem.eql(u8, st, "llama3")) {
            rope_type = .llama3;
        }
    }
    const rope_factor: f64 = ggufF64(gf, arch_str, "rope.scaling.factor") orelse 1.0;
    const rope_orig_max_pos: f64 = ggufF64(gf, arch_str, "rope.scaling.original_context_length") orelse 8192.0;

    const embed_scale: f32 = if (is_gemma) blk: {
        const raw_s: f32 = @sqrt(@as(f32, @floatFromInt(hidden_size)));
        const bits_u: u32 = @bitCast(raw_s);
        break :blk @bitCast((bits_u +% 0x7FFF +% ((bits_u >> 16) & 1)) & 0xFFFF0000);
    } else 1.0;

    const has_post_norms = is_gemma2 or is_gemma3 or (gf.getTensor("blk.0.post_attention_norm.weight") != null);
    const attn_softcap: f32 = ggufF32(gf, arch_str, "attn_logit_softcapping") orelse (if (is_gemma2) @as(f32, 50.0) else @as(f32, 0.0));
    const final_logit_softcap: f32 = ggufF32(gf, arch_str, "final_logit_softcapping") orelse (if (is_gemma2) @as(f32, 30.0) else @as(f32, 0.0));
    const sliding_window: usize = ggufUsize(gf, arch_str, "attention.sliding_window") orelse (if (is_gemma2) 4096 else if (is_gemma3) 1024 else 0);
    const rope_local_theta: f64 = ggufF64(gf, arch_str, "rope.local_freq_base") orelse 10_000.0;
    // Gemma 2 and Gemma 3 27B scale queries by hidden / heads (144 and 168), which their GGUFs do not record.
    const gemma_27b = num_heads == 32 and ((is_gemma2 and hidden_size == 4608) or (is_gemma3 and hidden_size == 5376));
    const query_pre_attn_scalar: f32 = ggufF32(gf, arch_str, "attention.query_pre_attn_scalar") orelse
        (if (gemma_27b) @as(f32, @floatFromInt(hidden_size / num_heads)) else @as(f32, 0.0));

    const has_qk_norm = gf.getTensor("blk.0.attn_q_norm.weight") != null;
    const has_qkv_bias = gf.getTensor("blk.0.attn_q.bias") != null;
    const tie_word_embeddings = gf.getTensor("output.weight") == null;

    const n_routed_experts: usize = ggufUsize(gf, arch_str, "expert_count") orelse 0;
    const num_experts_per_tok: usize = ggufUsize(gf, arch_str, "expert_used_count") orelse 0;
    if (n_routed_experts > 0 and (num_experts_per_tok == 0 or num_experts_per_tok > n_routed_experts)) return error.InvalidMetadata;
    const moe_intermediate_size: usize = if (n_routed_experts > 0)
        (if (exp_ff_len > 0) exp_ff_len else intermediate_size)
    else
        0;
    const moe_style: MoeStyle = if (n_routed_experts > 0) .swiglu_softmax else .none;

    var cfg = ModelConfig{
        .arch = .qwen2_dense,
        .hidden_size = hidden_size,
        .intermediate_size = intermediate_size,
        .num_layers = num_layers,
        .vocab_size = vocab_size,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .moe_style = moe_style,
        .n_routed_experts = n_routed_experts,
        .num_experts_per_tok = num_experts_per_tok,
        .moe_intermediate_size = moe_intermediate_size,
        .norm_topk_prob = true,
        .rms_eps = rms_eps,
        .rope_dims = rope_dims,
        .rope_theta = rope_theta,
        .use_rope = true,
        .rope_interleaved = rope_interleaved,
        .rope_type = rope_type,
        .rope_factor = rope_factor,
        .rope_orig_max_pos = rope_orig_max_pos,
        .sliding_window = sliding_window,
        .attn_softcap = attn_softcap,
        .final_logit_softcap = final_logit_softcap,
        .is_gemma = is_gemma,
        .embed_scale = embed_scale,
        .query_pre_attn_scalar = query_pre_attn_scalar,
        .rms_norm_add_one = false,
        .has_post_norms = has_post_norms,
        .use_geglu = is_gemma,
        .has_dual_rope = is_gemma3,
        .rope_local_theta = rope_local_theta,
        .global_head_dim = head_dim,
        .global_kv_heads = num_kv_heads,
        .tie_word_embeddings = tie_word_embeddings,
        .attn_output_gate = false,
        .has_qk_norm = has_qk_norm,
        .has_qkv_bias = has_qkv_bias,
        .bos_token_id = gf.getU32("tokenizer.ggml.bos_token_id"),
        .max_position = max_position,
    };

    for (0..num_layers) |li| {
        cfg.layer_kinds[li] = .full;
        cfg.layer_head_dim[li] = head_dim;
        cfg.layer_kv_heads[li] = num_kv_heads;
        cfg.layer_is_sliding[li] = if (is_gemma2)
            (li % 2 == 0)
        else if (is_gemma3)
            ((li + 1) % 6 != 0)
        else
            (sliding_window > 0);
    }

    if (n_routed_experts > 0) {
        var has_any_router = false;
        var tbuf: [64]u8 = undefined;
        for (0..num_layers) |li| {
            const tname = std.fmt.bufPrint(&tbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch "";
            if (gf.getTensor(tname) != null) {
                has_any_router = true;
                break;
            }
        }
        for (0..num_layers) |li| {
            if (has_any_router) {
                const tname = std.fmt.bufPrint(&tbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch "";
                cfg.layer_is_moe[li] = gf.getTensor(tname) != null;
            } else {
                cfg.layer_is_moe[li] = true;
            }
        }
    }

    if (gf.getU32("tokenizer.ggml.eos_token_id")) |id| addEos(&cfg, id);
    if (gf.getU32("tokenizer.ggml.eot_token_id")) |id| addEos(&cfg, id);
    if (is_qwen) {
        addEos(&cfg, 151645);
    } else if (is_llama) {
        if (cfg.eos_count == 0) addEos(&cfg, 128001);
        if (cfg.vocab_size > 128009) addEos(&cfg, 128009);
    } else if (is_mistral) {
        if (cfg.eos_count == 0) addEos(&cfg, 2);
    } else if (is_gemma) {
        if (cfg.eos_count == 0) addEos(&cfg, 1);
        // <end_of_turn> is 107 in Gemma and Gemma 2, where 106 is <start_of_turn>, and 106 in Gemma 3
        const turn_end: u32 = if (is_gemma3) 106 else 107;
        if (cfg.vocab_size > turn_end) addEos(&cfg, turn_end);
    }

    // the checks config.json's loader runs: a rotary width past the head, a zero context, a bad epsilon or scale
    values.validateParsedConfig(&cfg, 1.0) catch return error.InvalidMetadata;
    return cfg;
}

fn ggufKey(buf: []u8, arch: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix }) catch "";
}

fn ggufUsize(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?usize {
    var buf: [128]u8 = undefined;
    const v = gf.getU32(ggufKey(&buf, arch, suffix)) orelse return null;
    return @intCast(v);
}

fn ggufF32(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?f32 {
    var buf: [128]u8 = undefined;
    return gf.getF32(ggufKey(&buf, arch, suffix));
}

fn ggufF64(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?f64 {
    var buf: [128]u8 = undefined;
    return gf.getF64(ggufKey(&buf, arch, suffix));
}

fn ggufString(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?[]const u8 {
    var buf: [128]u8 = undefined;
    return gf.getString(ggufKey(&buf, arch, suffix));
}

/// A file-less GGUF holding Llama metadata: 256 wide, 32 heads, and `kv` key/value heads when given.
fn llamaMeta(a: std.mem.Allocator, kv: ?u64) !gguf.GgufFile {
    var gf: gguf.GgufFile = .{ .a = a, .file = .{} };
    errdefer gf.close();
    try putMeta(&gf, "general.architecture", .{ .string_val = try a.dupe(u8, "llama") });
    const ints = [_]struct { []const u8, u64 }{
        .{ "llama.block_count", 2 },
        .{ "llama.embedding_length", 256 },
        .{ "llama.feed_forward_length", 512 },
        .{ "llama.attention.head_count", 32 },
        .{ "llama.vocab_size", 1000 },
    };
    for (ints) |kvp| try putMeta(&gf, kvp[0], .{ .u64_val = kvp[1] });
    if (kv) |n| try putMeta(&gf, "llama.attention.head_count_kv", .{ .u64_val = n });
    return gf;
}

fn putMeta(gf: *gguf.GgufFile, key: []const u8, v: gguf.MetaValue) !void {
    errdefer v.deinit(gf.a);
    const k = try gf.a.dupe(u8, key);
    errdefer gf.a.free(k);
    try gf.meta.put(gf.a, k, v);
}

test "GGUF config: key/value heads must divide the query heads, as config.json requires" {
    const a = std.testing.allocator;
    for ([_]?u64{ null, 1, 4, 8, 32 }) |kv| {
        var gf = try llamaMeta(a, kv);
        defer gf.close();
        const cfg = try parse(a, &gf);
        try std.testing.expectEqual(@as(usize, kv orelse 32), cfg.num_kv_heads);
        try std.testing.expectEqual(cfg.num_kv_heads, cfg.layerKvHeads(1));
        try std.testing.expectEqual(@as(usize, 8), cfg.head_dim);
    }
    // 5 leaves head 31 reading key/value head 31 / (32 / 5) = 5 of 0..4; 33 and 64 exceed the query heads
    for ([_]u64{ 0, 3, 5, 7, 33, 64 }) |kv| {
        var gf = try llamaMeta(a, kv);
        defer gf.close();
        try std.testing.expectError(error.InvalidMetadata, parse(a, &gf));
    }
}

test "GGUF config: values config.json refuses are refused here too" {
    const a = std.testing.allocator;
    const nan = std.math.nan(f32);
    const bad = [_]struct { []const u8, gguf.MetaValue }{
        .{ "llama.rope.dimension_count", .{ .u64_val = 64 } },
        .{ "llama.context_length", .{ .u64_val = 0 } },
        .{ "llama.attention.layer_norm_rms_epsilon", .{ .f32_val = nan } },
        .{ "llama.attention.layer_norm_rms_epsilon", .{ .f32_val = 0 } },
        .{ "llama.attention.layer_norm_rms_epsilon", .{ .f32_val = -1e-5 } },
        .{ "llama.rope.freq_base", .{ .f64_val = 0 } },
        .{ "llama.rope.freq_base", .{ .f64_val = std.math.inf(f64) } },
        .{ "llama.rope.scaling.factor", .{ .f32_val = 0 } },
        .{ "llama.final_logit_softcapping", .{ .f32_val = nan } },
        .{ "llama.attn_logit_softcapping", .{ .f32_val = -30 } },
        .{ "llama.attention.query_pre_attn_scalar", .{ .f32_val = nan } },
    };
    for (bad) |kv| {
        var gf = try llamaMeta(a, 8);
        defer gf.close();
        try putMeta(&gf, kv[0], kv[1]);
        try std.testing.expectError(error.InvalidMetadata, parse(a, &gf));
    }
    // head_dim is 256 / 32 = 8: a partial or full rotary width and a real context length stay accepted
    for ([_]u64{ 4, 8 }) |dims| {
        var gf = try llamaMeta(a, 8);
        defer gf.close();
        try putMeta(&gf, "llama.rope.dimension_count", .{ .u64_val = dims });
        try putMeta(&gf, "llama.context_length", .{ .u64_val = 4096 });
        const cfg = try parse(a, &gf);
        try std.testing.expectEqual(@as(usize, dims), cfg.rope_dims);
        try std.testing.expectEqual(@as(usize, 4096), cfg.max_position);
    }
}

test "GGUF config: both 27B Gemma shapes scale queries by hidden / heads, other Gemma sizes by head width" {
    const a = std.testing.allocator;
    const cases = [_]struct { arch: []const u8, hidden: u64, heads: u64, key_len: u64, scalar: ?f32, want: f32 }{
        .{ .arch = "gemma3", .hidden = 5376, .heads = 32, .key_len = 128, .scalar = null, .want = 168.0 },
        .{ .arch = "gemma2", .hidden = 4608, .heads = 32, .key_len = 128, .scalar = null, .want = 144.0 },
        .{ .arch = "gemma3", .hidden = 3840, .heads = 16, .key_len = 256, .scalar = null, .want = 0.0 },
        .{ .arch = "gemma2", .hidden = 5376, .heads = 32, .key_len = 128, .scalar = null, .want = 0.0 },
        .{ .arch = "gemma3", .hidden = 4608, .heads = 32, .key_len = 128, .scalar = null, .want = 0.0 },
        .{ .arch = "gemma3", .hidden = 5376, .heads = 32, .key_len = 128, .scalar = 256.0, .want = 256.0 },
    };
    var kbuf: [128]u8 = undefined;
    for (cases) |c| {
        var gf: gguf.GgufFile = .{ .a = a, .file = .{} };
        defer gf.close();
        try putMeta(&gf, "general.architecture", .{ .string_val = try a.dupe(u8, c.arch) });
        const ints = [_]struct { []const u8, u64 }{
            .{ "block_count", 2 },                .{ "embedding_length", c.hidden },  .{ "feed_forward_length", 512 },
            .{ "attention.head_count", c.heads }, .{ "attention.head_count_kv", 16 }, .{ "attention.key_length", c.key_len },
            .{ "vocab_size", 1000 },
        };
        for (ints) |kv| try putMeta(&gf, ggufKey(&kbuf, c.arch, kv[0]), .{ .u64_val = kv[1] });
        if (c.scalar) |v| try putMeta(&gf, ggufKey(&kbuf, c.arch, "attention.query_pre_attn_scalar"), .{ .f32_val = v });
        const cfg = try parse(a, &gf);
        try std.testing.expectEqual(c.want, cfg.query_pre_attn_scalar);
    }
}
