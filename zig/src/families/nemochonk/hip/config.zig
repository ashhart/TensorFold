//! Admission for the consolidated Nano preview checkpoint, not the larger Mistral 5 variants.
const std = @import("std");
const shared = @import("nemochonk_config");

pub const Config = shared.Config;
pub const BlockSpec = shared.BlockSpec;
pub const MixerKind = shared.MixerKind;
pub const FfnKind = shared.FfnKind;
pub const isMistralLarge5Params = shared.isMistralLarge5Params;
pub const pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub const max_context = 1 << 20;
pub const max_streams = 8;
pub const max_params_bytes = 4 << 20;
pub const block_count = 40;
pub const gdp_count = 32;
pub const dsa_count = 8;
pub const moe_count = 28;
pub const experts = 512;
pub const topk = 10;
pub const hidden = 3072;
pub const vocab = 262144;
pub const draft_vocab = 32768;
pub const latent = 768;
pub const intermediate = 4096;
pub const index_topk = 2048;
pub const clamp_scale = (Config{}).clamp_scale;

pub const Options = struct {
    context: u32,
    streams: u32 = 1,
    use_mtp: bool = false,
    vision: bool = false,
    world: u32 = 1,
    weight_format: enum { checkpoint, nvfp4, exl3, tfq } = .checkpoint,
    kv_format: enum { bf16, fp16, fp8 } = .bf16,

    pub fn check(o: Options, c: *const Config) !void {
        try validate(c);
        try capacity(o.context, o.streams);
        if (o.world != 1) return error.UnsupportedNemochonkParallelism;
        if (o.vision) return error.UnsupportedNemochonkVision;
        if (o.use_mtp and c.mtp == null) return error.MissingNemochonkMtp;
        if (o.weight_format != .checkpoint or o.kv_format != .bf16) return error.UnsupportedNemochonkFormat;
    }
};

pub fn capacity(context: u32, streams: u32) !void {
    if (context == 0 or context > max_context or streams == 0 or streams > max_streams)
        return error.InvalidNemochonkCapacity;
}

pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(a, &.{ dir, "params.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_params_bytes));
    defer a.free(bytes);
    return parse(a, bytes);
}

const Object = std.json.ObjectMap;
const bad = error.BadNemochonkConfig;
const geometry = error.UnsupportedNemochonkGeometry;
const schedule = error.UnsupportedNemochonkSchedule;
const format = error.UnsupportedNemochonkFormat;

fn object(o: Object, name: []const u8) !Object {
    const v = o.get(name) orelse return bad;
    if (v != .object) return bad;
    return v.object;
}

fn required(o: Object, names: []const []const u8) !void {
    for (names) |name| if ((o.get(name) orelse return bad) == .null) return bad;
}

fn enabled(o: Object, name: []const u8) bool {
    const value = o.get(name) orelse return false;
    return value != .null;
}

fn matches(o: Object, key: []const u8, value: anytype) bool {
    const v = o.get(key) orelse return false;
    return switch (@typeInfo(@TypeOf(value))) {
        .bool => v == .bool and v.bool == value,
        .comptime_int => v == .integer and v.integer == value,
        else => v == .string and std.mem.eql(u8, v.string, value),
    };
}

fn dsaSection(d: Object, mtp: bool) !void {
    try required(d, &.{ "topk", "n_heads", "head_dim", "fp8_indexer" });
    if (d.contains("match_nope") and !matches(d, "match_nope", true)) return geometry;
    if (d.contains("rope_head_dim") and !matches(d, "rope_head_dim", 0)) return geometry;
    if (d.contains("ssmax_scaling") and !matches(d, "ssmax_scaling", false)) return geometry;
    if (d.get("sharing")) |sharing| {
        if (mtp and sharing == .null) return;
        if (mtp or sharing != .string) return schedule;
        var it = std.mem.splitScalar(u8, sharing.string, ',');
        for (pattern) |ch| {
            const item = it.next() orelse return schedule;
            if (!std.mem.eql(u8, item, if (ch == '*') "full" else "off")) return schedule;
        }
        if (it.next() != null) return schedule;
    }
}

/// The published quantization section describes training. Stored projections are BF16, not FP8 payloads.
fn checkFormat(root: Object, moe: Object) !void {
    const q = try object(root, "quantization");
    if (!matches(try object(root, "converted"), "PackMxfp4RoutedExperts", true) or
        !matches(moe, "experts_fake_quant", "mxfp4") or !matches(q, "block_size_in", 32) or
        !matches(q, "block_size_out", 1) or !matches(q, "use_ue8m0_for_qscales", true) or
        !matches(q, "qscheme_weight", "BLOCK") or !matches(q, "qformat_weight", "fp8_e4m3") or
        root.contains("quantization_config")) return format;
    if (q.contains("quantize_kv_a") and !matches(q, "quantize_kv_a", false)) return format;
    if (q.contains("qformat_act") and !matches(q, "qformat_act", "fp8_e4m3")) return format;
    if (q.contains("qscheme_act") and !matches(q, "qscheme_act", "BLOCK")) return format;
    for ([_][]const u8{ "qdynamic_act", "quantize_attn_projections", "quantize_indexer_q_projection" }) |key| {
        if (q.contains(key) and !matches(q, key, true)) return format;
    }
}

/// Check fields the shared parser deliberately defaults or ignores for other family variants.
fn document(root: Object) !void {
    try required(root, &.{
        "dim",        "n_layers",                "head_dim",             "hidden_dim", "n_heads", "n_kv_heads", "norm_eps",
        "vocab_size", "max_position_embeddings", "unemb_logits_in_fp32",
    });
    if (!matches(root, "hybrid_layer_pattern", pattern)) return schedule;
    if (!matches(root, "nope", "nope") or !matches(root, "ffn_type", "squared_relu") or
        !matches(root, "tied_embeddings", false)) return geometry;
    if (root.contains("layer_naming_convention") and !matches(root, "layer_naming_convention", "megatron")) return schedule;
    for ([_][]const u8{
        "ragged_attention", "kv_sharing", "q_lora_rank",         "kv_lora_rank",    "yarn", "qk_rope_head_dim",
        "qk_nope_head_dim", "v_head_dim", "softmax_tanh_gating", "llama_4_scaling",
    }) |key| if (enabled(root, key)) return geometry;
    for ([_][]const u8{ "ssmax_scaling", "lerope" }) |key| {
        if (root.contains(key) and !matches(root, key, false)) return geometry;
    }
    if (enabled(root, "vision_encoder")) {
        const v = try object(root, "vision_encoder");
        if ((v.contains("num_channels") and !matches(v, "num_channels", 3)) or
            (v.contains("mm_projector_id") and !matches(v, "mm_projector_id", "patch_merge")) or
            (v.contains("adapter_bias") and !matches(v, "adapter_bias", false))) return geometry;
    }
    const g = try object(root, "gdp");
    try required(g, &.{ "n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size", "num_householder" });
    if (!matches(g, "output_gate", "mamba2") or !matches(try object(g, "decay"), "activation", "softplus"))
        return geometry;
    const residual = try object(root, "residual");
    if (enabled(residual, "residual_discount")) return geometry;
    const wr = try object(residual, "wide_residual");
    try required(wr, &.{"num_residuals"});
    try required(try object(wr, "retention"), &.{"max_forget"});
    if (wr.contains("wide_embedding") and !matches(wr, "wide_embedding", false)) return geometry;
    const m = try object(root, "moe");
    try required(m, &.{
        "num_experts",        "num_experts_per_tok", "expert_hidden_dim", "expert_latent_dim",
        "num_shared_experts", "shortcut_moe_pos1",   "routed_scale",
    });
    if (!matches(m, "router_bias_space", "score") or !matches(m, "renorm_strategy", "NORMALIZED_SIGMOID"))
        return geometry;
    if (m.contains("first_k_dense_replace") and !matches(m, "first_k_dense_replace", 0)) return geometry;
    for ([_][]const u8{
        "expert_parallel", "expert_model_parallel", "num_expert_groups", "num_expert_groups_per_tok", "route_every_n",
    }) |key| {
        if (m.contains(key) and !matches(m, key, 1)) return geometry;
    }
    for ([_][]const u8{ "expert_latent_rms_norm", "use_load_balancing_bias" }) |key| {
        if (m.contains(key) and !matches(m, key, true)) return geometry;
    }
    try checkFormat(root, m);
    try dsaSection(try object(root, "dsa"), false);
    if (enabled(root, "mtp")) {
        const mtp = try object(root, "mtp");
        try required(mtp, &.{ "n_layers", "depth", "is_moe", "shortcut_moe" });
        if (enabled(mtp, "ragged_attention") or enabled(mtp, "dspark") or
            (mtp.contains("target_activation_layers") and !matches(mtp, "target_activation_layers", "-1")))
            return error.UnsupportedNemochonkMtp;
        if (mtp.contains("nope") and !matches(mtp, "nope", "nope")) return error.UnsupportedNemochonkMtp;
        if (mtp.contains("norm_strategy") and !matches(mtp, "norm_strategy", "megatron"))
            return error.UnsupportedNemochonkMtp;
        try dsaSection(try object(mtp, "dsa"), true);
    }
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
    if (bytes.len > max_params_bytes) return bad;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return bad;
    try document(parsed.value.object);
    const c = try shared.parse(a, bytes);
    try validate(&c);
    return c;
}

/// fp8_kv_cache is checkpoint metadata. The served KV and index planes both use BF16.
pub fn validate(c: *const Config) !void {
    const nano: Config = .{};
    inline for (@typeInfo(Config).@"struct".field_names) |name| {
        if (comptime std.mem.eql(u8, name, "blocks_buf") or std.mem.eql(u8, name, "vision") or
            std.mem.eql(u8, name, "mtp")) continue;
        if (@field(c, name) != @field(nano, name)) return geometry;
    }
    if (c.vision) |v| if (!std.meta.eql(v, shared.VisionConfig{})) return geometry;
    if (c.mtp) |m| {
        const expected: shared.MtpConfig = .{ .shortcut_moe = true };
        if (!std.meta.eql(m, expected)) return error.UnsupportedNemochonkMtp;
    }
    var sub: u32 = 0;
    var gdp: u32 = 0;
    var dsa: u32 = 0;
    var moe: u32 = 0;
    for (c.blocks(), 0..) |b, i| {
        if (sub >= pattern.len or b.block_idx != i or b.mixer_sub != sub) return schedule;
        if (pattern[sub] == 'M') {
            if (b.mixer != .gdp or b.gdp_idx != gdp or b.has_indexer or b.use_sparse) return schedule;
            gdp += 1;
        } else {
            if (b.mixer != .dsa or b.dsa_idx != dsa or !b.has_indexer or !b.use_sparse) return schedule;
            dsa += 1;
        }
        sub += 1;
        if (sub < pattern.len and pattern[sub] == 'E') {
            if (b.ffn != .moe or b.ffn_sub != sub - 1 or b.moe_idx != moe) return schedule;
            moe += 1;
            sub += 1;
        } else if (sub < pattern.len and pattern[sub] == '-') {
            if (b.ffn != .dense or b.ffn_sub != sub) return schedule;
            sub += 1;
        } else if (b.ffn != .none) return schedule;
    }
    if (sub != pattern.len or gdp != gdp_count or dsa != dsa_count or moe != moe_count) return schedule;
}

pub fn testConfig() !Config {
    return parse(std.testing.allocator, fixture);
}

const fixture =
    \\{"dim":3072,"n_layers":72,"n_heads":16,"n_kv_heads":1,"head_dim":256,"hidden_dim":12288,
    \\ "vocab_size":262144,"max_position_embeddings":1048576,"norm_eps":1e-5,
    \\ "unemb_logits_in_fp32":true,"tied_embeddings":false,"nope":"nope","ffn_type":"squared_relu",
    \\ "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    \\ "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,
    \\ "num_householder":3,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus"}},
    \\ "residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
    \\ "moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768,
    \\ "num_shared_experts":1,"shortcut_moe_pos1":true,"routed_scale":3.16,"experts_fake_quant":"mxfp4",
    \\ "router_bias_space":"score","renorm_strategy":"NORMALIZED_SIGMOID"},
    \\ "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"fp8_indexer":true},
    \\ "quantization":{"block_size_in":32,"block_size_out":1,"use_ue8m0_for_qscales":true,
    \\ "qscheme_weight":"BLOCK","qformat_weight":"fp8_e4m3"},"converted":{"PackMxfp4RoutedExperts":true},
    \\ "mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true,
    \\ "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"fp8_indexer":true}}}
;

test "Nano accepts the official fp8_e4m3 metadata with PackMxfp4RoutedExperts and BF16 projections" {
    const c = try parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(40, c.blocks().len);
    try std.testing.expectEqual(5, c.blocks()[3].ffn_sub);
    try std.testing.expectEqual(18528, c.gdpQkvgDbDim());
    try std.testing.expectEqual(4736, c.dsaQkvIxDim());
    try std.testing.expect(c.mtp.?.shortcut_moe);
    try (Options{ .context = 8192, .use_mtp = true, .kv_format = .bf16 }).check(&c);
    try refuse("fp8_e4m3", "fp8_e5m2", error.UnsupportedNemochonkFormat);
    try refuse("\"PackMxfp4RoutedExperts\":true", "\"PackMxfp4RoutedExperts\":false", error.UnsupportedNemochonkFormat);
}

fn refuse(needle: []const u8, replacement: []const u8, expected: anyerror) !void {
    const a = std.testing.allocator;
    const changed = try std.mem.replaceOwned(u8, a, fixture, needle, replacement);
    defer a.free(changed);
    try std.testing.expect(!std.mem.eql(u8, changed, fixture));
    if (parse(a, changed)) |_| return error.TestExpectedError else |err| try std.testing.expectEqual(expected, err);
}

test "Nano rejects missing pins, alternate layer orders, precision changes and unsupported experts" {
    try refuse("\"dim\":3072,", "", error.BadNemochonkConfig);
    try refuse("M-M-M*E", "M-MM-*E", error.UnsupportedNemochonkSchedule);
    try refuse("1048576", "131072", error.UnsupportedNemochonkGeometry);
    try refuse("262144", "131072", error.UnsupportedNemochonkGeometry);
    try refuse("\"num_residuals\":3", "\"num_residuals\":2", error.BadNemochonkConfig);
    try refuse("\"num_householder\":3", "\"num_householder\":1", error.UnsupportedNemochonkGeometry);
    try refuse("\"num_experts_per_tok\":10", "\"num_experts_per_tok\":8", error.UnsupportedNemochonkGeometry);
    try refuse("\"expert_latent_dim\":768", "\"expert_latent_dim\":1536", error.UnsupportedNemochonkGeometry);
    try refuse("\"unemb_logits_in_fp32\":true", "\"unemb_logits_in_fp32\":false", error.UnsupportedNemochonkGeometry);
    try refuse("\"depth\":3", "\"depth\":4", error.UnsupportedNemochonkMtp);
    try refuse("\"n_layers\":1,", "\"n_layers\":2,", error.UnsupportedNemochonkMtp);
    try refuse("mxfp4", "nvfp4", error.UnsupportedNemochonkFormat);
    try refuse("\"block_size_in\":32", "\"block_size_in\":16", error.UnsupportedNemochonkFormat);
    try refuse("\"fp8_indexer\":true", "\"fp8_indexer\":false", error.UnsupportedNemochonkGeometry);
    try refuse("softplus", "sigmoid", error.UnsupportedNemochonkGeometry);
    try refuse("\"topk\":2048", "\"sharing\":\"off,full\",\"topk\":2048", error.UnsupportedNemochonkSchedule);
    try refuse("\"tied_embeddings\":false", "\"tied_embeddings\":true", error.UnsupportedNemochonkGeometry);
}

test "strict parser rejects incompatible optional execution, quantization and MTP settings" {
    try refuse("\"dim\":3072", "\"dim\":3072,\"ssmax_scaling\":true", geometry);
    try refuse("\"dim\":3072", "\"dim\":3072,\"kv_lora_rank\":32", geometry);
    try refuse("\"dim\":3072", "\"dim\":3072,\"qk_rope_head_dim\":64", geometry);
    try refuse("\"dim\":3072", "\"dim\":3072,\"lerope\":true", geometry);
    try refuse("\"hidden_dim\":12288", "\"hidden_dim\":12288,\"squared_relu_tanh_clamp_scale\":8", geometry);
    try refuse("\"num_experts\":512", "\"num_experts\":256", geometry);
    try refuse("\"num_experts\":512", "\"num_experts\":512,\"expert_parallel\":2", geometry);
    try refuse("\"num_experts\":512", "\"num_experts\":512,\"first_k_dense_replace\":4", geometry);
    try refuse("\"routed_scale\":3.16", "\"routed_scale\":2.0", geometry);
    try refuse("\"router_bias_space\":\"score\"", "\"router_bias_space\":\"logit\"", geometry);
    try refuse("\"qscheme_weight\":\"BLOCK\"", "\"qscheme_weight\":\"BLOCK\",\"qscheme_act\":\"TENSOR\"", format);
    try refuse("\"block_size_out\":1", "\"block_size_out\":1,\"quantize_attn_projections\":false", format);
    try refuse("\"block_size_out\":1", "\"block_size_out\":1,\"qdynamic_act\":false", format);
    try refuse("\"block_size_out\":1", "\"block_size_out\":1,\"quantize_kv_a\":true", format);
    try refuse("\"shortcut_moe\":true", "\"shortcut_moe\":false", error.UnsupportedNemochonkMtp);
    try refuse("\"depth\":3", "\"depth\":3,\"target_activation_layers\":\"2\"", error.UnsupportedNemochonkMtp);
    try refuse("\"depth\":3", "\"depth\":3,\"dspark\":{}", error.UnsupportedNemochonkMtp);
    try refuse("\"dim\":3072", "\"dim\":3072,\"vision_encoder\":{\"hidden_size\":1024}", geometry);
    try refuse("\"dim\":3072", "\"dim\":3072,\"vision_encoder\":true", bad);
    var cfg = try testConfig();
    cfg.num_blocks = 39;
    try std.testing.expectError(geometry, (Options{ .context = 1 }).check(&cfg));
}

test "Nano text-only options validate capacity, flags, and optional MTP without enabling vision" {
    const a = std.testing.allocator;
    const before = std.mem.indexOf(u8, fixture, ",\n \"mtp\"").?;
    const target = try std.mem.concat(a, u8, &.{ fixture[0..before], "}" });
    defer a.free(target);
    const c = try parse(a, target);
    try std.testing.expect(c.mtp == null);
    const good: Options = .{ .context = max_context, .streams = 8 };
    try good.check(&c);
    try std.testing.expectError(error.MissingNemochonkMtp, (Options{ .context = 1, .use_mtp = true }).check(&c));
    try std.testing.expectError(error.UnsupportedNemochonkVision, (Options{ .context = 1, .vision = true }).check(&c));
    try std.testing.expectError(error.UnsupportedNemochonkParallelism, (Options{ .context = 1, .world = 2 }).check(&c));
    try std.testing.expectError(format, (Options{ .context = 1, .weight_format = .exl3 }).check(&c));
    try std.testing.expectError(format, (Options{ .context = 1, .kv_format = .fp8 }).check(&c));
    try std.testing.expectError(error.InvalidNemochonkCapacity, capacity(0, 1));
    try std.testing.expectError(error.InvalidNemochonkCapacity, capacity(max_context + 1, 1));
    try std.testing.expectError(error.InvalidNemochonkCapacity, capacity(1, 0));
    try std.testing.expectError(error.InvalidNemochonkCapacity, capacity(1, 9));
}
