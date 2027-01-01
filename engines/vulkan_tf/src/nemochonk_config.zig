//! Mistral 5 (NemoChonk Nano-95B / Flash-422B-A24B / hybrid 24B) configuration from official `params.json`.
const std = @import("std");
const gpu = @import("gpu.zig");

pub const MixerKind = enum { gdp, dsa };
pub const FfnKind = enum { none, dense, moe };
pub const FfnActivation = enum { clamped_relu2, swiglu };

/// Official Mistral 5 model-card sampling defaults (matching server/family_sampling.zig).
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 1.0;
pub const DEFAULT_TOP_K: u32 = 0;
pub const DEFAULT_MIN_P: f32 = 0.005;

pub const BlockSpec = struct {
    block_idx: u32,
    mixer: MixerKind,
    mixer_sub: u32,
    ffn: FfnKind,
    ffn_sub: u32, // for dense FFN: its own sublayer idx; for shortcut MoE: mixer_sub; for none: 0
    has_indexer: bool = false,
    use_sparse: bool = false,
    gdp_idx: u32 = 0, // dense index 0..num_gdp-1 if mixer == .gdp
    dsa_idx: u32 = 0, // dense index 0..num_dsa-1 if mixer == .dsa
    moe_idx: u32 = 0, // dense index 0..num_moe-1 if ffn == .moe
};

pub const MtpConfig = struct {
    n_layers: u32 = 1,
    depth: u32 = 3,
    is_moe: bool = true,
    shortcut_moe: bool = false,
    dsa_topk: u32 = 2048,
    dsa_n_heads: u32 = 4,
    dsa_head_dim: u32 = 128,
    dsa_norm_eps: f32 = 1e-6,
    dsa_fp8_indexer: bool = true,
    dsa_fp8_kv_cache: bool = false,
};

pub const Config = struct {
    hidden: u32 = 3072,
    sublayers: u32 = 72,
    num_blocks: u32 = 40,
    num_gdp: u32 = 32,
    num_dsa: u32 = 8,
    num_moe: u32 = 28,
    num_dense_ffn: u32 = 4,
    vocab: u32 = 262144,
    max_pos: u32 = 1048576,
    norm_eps: f32 = 1e-5,
    dense_inter: u32 = 12288,
    activation: FfnActivation = .clamped_relu2,
    clamp_scale: f32 = 16.0,
    unemb_fp32: bool = true,

    // Wide residual
    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,

    // GDP linear attention
    gdp_heads: u32 = 24,
    gdp_qk_dim: u32 = 128,
    gdp_v_dim: u32 = 64,
    gdp_conv: u32 = 4,
    gdp_householder: u32 = 3,
    gdp_decay_lower_bound: f32 = -1e30,

    // DSA sparse MQA
    attn_heads: u32 = 16,
    kv_heads: u32 = 1,
    head_dim: u32 = 256,
    dsa_topk: u32 = 2048,
    ix_heads: u32 = 4,
    ix_dim: u32 = 128,
    ix_norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,

    // Latent shortcut MoE
    experts: u32 = 512,
    topk: u32 = 10,
    moe_inter: u32 = 4096,
    latent: u32 = 768,
    shared_experts: u32 = 1,
    routed_scale: f32 = 3.16,
    router_bias_on_logits: bool = false,
    shortcut_moe: bool = true,

    // Optional MTP drafter
    mtp: ?MtpConfig = null,

    // Fixed-capacity block specs (max 128 blocks covers up to 256 sublayers cleanly).
    blocks_buf: [128]BlockSpec = undefined,

    pub fn blocks(c: *const Config) []const BlockSpec {
        return c.blocks_buf[0..c.num_blocks];
    }

    pub fn gdpQDim(c: *const Config) u32 {
        return c.gdp_heads * c.gdp_qk_dim;
    }
    pub fn gdpKDim(c: *const Config) u32 {
        return c.gdp_heads * c.gdp_householder * c.gdp_qk_dim;
    }
    pub fn gdpVDim(c: *const Config) u32 {
        return c.gdp_heads * c.gdp_householder * c.gdp_v_dim;
    }
    pub fn gdpOutDim(c: *const Config) u32 {
        return c.gdp_heads * c.gdp_v_dim;
    }
    pub fn gdpQkvgDim(c: *const Config) u32 {
        return c.gdpQDim() + c.gdpKDim() + c.gdpVDim() + c.gdpOutDim();
    }
    pub fn gdpDecayBetaDim(c: *const Config) u32 {
        return c.gdp_heads * (1 + c.gdp_householder);
    }
    pub fn gdpQkvgDbDim(c: *const Config) u32 {
        return c.gdpQkvgDim() + c.gdpDecayBetaDim();
    }
    pub fn dsaQkvDim(c: *const Config) u32 {
        return c.attn_heads * c.head_dim + 2 * c.kv_heads * c.head_dim;
    }
    pub fn dsaQkvIxDim(c: *const Config) u32 {
        return c.dsaQkvDim() + c.ix_dim;
    }
    pub fn dsaOutDim(c: *const Config) u32 {
        return c.attn_heads * c.head_dim;
    }
    pub fn ixWeightScale(c: *const Config) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(c.ix_dim * c.ix_heads)));
    }
    pub fn prefillChunkRows(c: *const Config) u32 {
        return if (c.hidden >= 4096) 512 else 1024;
    }
    pub fn variantName(c: *const Config) []const u8 {
        if (c.num_moe == 0) return "Mistral-5-Hybrid-24B";
        if (c.hidden >= 5120 or c.num_blocks >= 48) return "Mistral-5-Flash-422B-A24B";
        return "Mistral-5-Nano-95B-A7B";
    }

    /// Fail-closed geometry and precision contract check before allocating GPU buffers or shaders.
    pub fn validate(c: *const Config) !void {
        if (c.activation != .clamped_relu2) return error.UnsupportedNemochonkActivation;
        if (c.num_blocks == 0 or c.num_blocks > c.blocks_buf.len) return error.BadNemochonkConfig;
        if (c.hidden == 0 or c.hidden > 8192 or (c.hidden % 64) != 0) return error.BadNemochonkConfig;
        if (c.vocab == 0 or c.max_pos == 0) return error.BadNemochonkConfig;
        if (c.num_residuals != 3) return error.BadNemochonkConfig;
        if (!std.math.isFinite(c.norm_eps) or c.norm_eps <= 0.0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(c.ix_norm_eps) or c.ix_norm_eps <= 0.0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(c.clamp_scale) or c.clamp_scale <= 0.0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(c.max_forget) or c.max_forget < 0.0 or c.max_forget > 1.0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(c.gdp_decay_lower_bound)) return error.BadNemochonkConfig;
        if (c.num_gdp > 0) {
            if (c.gdp_heads == 0 or c.gdp_heads > 128) return error.BadNemochonkConfig;
            if (c.gdp_qk_dim != 128 or c.gdp_v_dim != 64 or c.gdp_conv != 4 or c.gdp_householder != 3) {
                return error.BadNemochonkConfig;
            }
        }
        if (c.num_dsa > 0 or c.mtp != null) {
            if (c.head_dim != 256 or c.kv_heads != 1) return error.BadNemochonkConfig;
            if (c.attn_heads == 0 or c.attn_heads > 64 or (c.attn_heads % 2) != 0) return error.BadNemochonkConfig;
            if (c.ix_heads == 0 or c.ix_heads > 8 or c.ix_dim != 128 or c.dsa_topk == 0) return error.BadNemochonkConfig;
        }
        if (c.num_dense_ffn > 0) {
            if (c.dense_inter == 0 or (c.dense_inter % 64) != 0) return error.BadNemochonkConfig;
        }
        if (c.num_moe > 0 or (c.mtp != null and c.mtp.?.is_moe)) {
            if (c.experts == 0 or c.experts > 512) return error.BadNemochonkConfig;
            if (c.topk == 0 or c.topk > 16 or c.topk > c.experts) return error.BadNemochonkConfig;
            if (c.latent == 0 or c.latent > 4096 or (c.latent % 64) != 0) return error.BadNemochonkConfig;
            if (c.moe_inter == 0 or (c.moe_inter % 64) != 0) return error.BadNemochonkConfig;
            if (c.shared_experts > 1) return error.BadNemochonkConfig;
            if (!std.math.isFinite(c.routed_scale) or c.routed_scale <= 0.0) return error.BadNemochonkConfig;
        }
        if (c.mtp) |mc| {
            if (mc.n_layers != 1 or !mc.is_moe) return error.BadNemochonkConfig;
            if (mc.dsa_n_heads != c.ix_heads or mc.dsa_head_dim != c.ix_dim) return error.BadNemochonkConfig;
            if (mc.dsa_topk == 0 or mc.dsa_topk != c.dsa_topk) return error.BadNemochonkConfig;
            if (!std.math.isFinite(mc.dsa_norm_eps) or mc.dsa_norm_eps <= 0.0 or mc.dsa_norm_eps != c.ix_norm_eps) {
                return error.BadNemochonkConfig;
            }
        }
    }

    fn mulU64(a: u64, b: u64) !u64 {
        return std.math.mul(u64, a, b) catch return error.ContextTooLarge;
    }

    fn addU64(a: u64, b: u64) !u64 {
        return std.math.add(u64, a, b) catch return error.ContextTooLarge;
    }

    /// Estimate exact native BF16 + MXFP4 weights bytes (zero lossy weight quantization).
    pub fn estimateWeightBytes(c: *const Config, load_mtp: bool) !u64 {
        const H: u64 = c.hidden;
        var total: u64 = try mulU64(try mulU64(c.vocab, H), 4);
        const mtp_on = load_mtp and c.mtp != null;
        if (mtp_on) {
            total = try addU64(total, try mulU64(try mulU64(@min(c.vocab, 32768), H), 2));
        }
        if (c.num_gdp > 0) {
            const gdp_qkv = try mulU64(try mulU64(c.gdpQkvgDbDim(), H), 2);
            const gdp_wo = try mulU64(try mulU64(H, c.gdpOutDim()), 2);
            total = try addU64(total, try mulU64(c.num_gdp, try addU64(gdp_qkv, gdp_wo)));
        }
        const dsa_cnt: u64 = @as(u64, c.num_dsa) + @intFromBool(mtp_on);
        if (dsa_cnt > 0) {
            const dsa_qkv = try mulU64(try mulU64(c.dsaQkvIxDim(), H), 2);
            const dsa_wo = try mulU64(try mulU64(H, c.dsaOutDim()), 2);
            const ix_q = try mulU64(c.ix_heads, c.ix_dim);
            const dsa_ix = try mulU64(try mulU64(ix_q, H), 2);
            const dsa_one = try addU64(try addU64(dsa_qkv, dsa_wo), dsa_ix);
            total = try addU64(total, try mulU64(dsa_cnt, dsa_one));
        }
        if (c.num_dense_ffn > 0) {
            const dense_one = try mulU64(try mulU64(c.dense_inter, H), 4);
            total = try addU64(total, try mulU64(c.num_dense_ffn, dense_one));
        }
        const moe_cnt: u64 = @as(u64, c.num_moe) + @intFromBool(mtp_on and c.mtp.?.is_moe);
        if (moe_cnt > 0) {
            const E: u64 = c.experts;
            const L: u64 = c.latent;
            const I: u64 = c.moe_inter;
            const w1_b = try mulU64(I, try addU64(L / 2, L / 32));
            const w2_b = try mulU64(L, try addU64(I / 2, I / 32));
            const mxfp4_one = try mulU64(E, try addU64(w1_b, w2_b));
            const gate_b = try mulU64(try mulU64(E, H), 2);
            const lat_b = try mulU64(try mulU64(L, H), 4);
            var moe_dense = try addU64(gate_b, lat_b);
            if (c.shared_experts > 0) moe_dense = try addU64(moe_dense, try mulU64(try mulU64(I, H), 4));
            total = try addU64(total, try mulU64(moe_cnt, try addU64(mxfp4_one, moe_dense)));
        }
        return total;
    }

    /// Estimate exact BF16 KV + GDP state + scratch VRAM footprint for `max_ctx` tokens.
    pub fn estimateRuntimeBytes(c: *const Config, max_ctx: u32, load_mtp: bool) !u64 {
        if (max_ctx == 0 or max_ctx > c.max_pos) return error.ContextTooLarge;
        const mtp_on = load_mtp and c.mtp != null;
        var total: u64 = 0;
        if (c.num_gdp > 0) {
            const head_ch: u64 = 128 + 3 * 128 + 3 * 64;
            const per_head: u64 = 64 * 128 * 4 + 3 * head_ch * 2 +
                16 * (4 + 3 * 128 * 4 + 3 * 64 * 4 + head_ch * 2);
            const gdp_one = try mulU64(c.gdp_heads, per_head);
            total = try addU64(total, try mulU64(c.num_gdp, gdp_one));
        }
        const dsa_cnt: u64 = @as(u64, c.num_dsa) + @intFromBool(mtp_on);
        if (dsa_cnt > 0) {
            const kv_row: u64 = 1024 + 256;
            total = try addU64(total, try mulU64(dsa_cnt, try mulU64(max_ctx, kv_row)));
        }
        const R: u64 = c.prefillChunkRows();
        const ix_scores: u64 = if (dsa_cnt > 0) try mulU64(try mulU64(@min(R, 32), max_ctx), 4) else 0;
        const logits: u64 = try mulU64(try mulU64(16, c.vocab), 4);
        var act_row: u64 = try mulU64(c.hidden, 24);
        if (c.num_gdp > 0) act_row = try addU64(act_row, try mulU64(c.gdpQkvgDbDim(), 2));
        if (dsa_cnt > 0) act_row = try addU64(act_row, try mulU64(c.dsaQkvIxDim(), 2));
        if (c.num_dense_ffn > 0) act_row = try addU64(act_row, try mulU64(c.dense_inter, 2));
        if (c.num_moe > 0 or (mtp_on and c.mtp.?.is_moe)) {
            act_row = try addU64(act_row, try mulU64(try mulU64(c.topk, c.moe_inter), 2));
        }
        const act_est = try mulU64(R, act_row);
        total = try addU64(total, try addU64(ix_scores, try addU64(logits, act_est)));
        return total;
    }

    /// Fail closed before GPU allocation when context exceeds model limit or total footprint exceeds VRAM.
    pub fn checkVramBudget(c: *const Config, max_ctx: u32, load_mtp: bool, caps: gpu.DeviceCaps) !u64 {
        try c.validate();
        const w_bytes = try c.estimateWeightBytes(load_mtp);
        const r_bytes = try c.estimateRuntimeBytes(max_ctx, load_mtp);
        const need = try addU64(w_bytes, r_bytes);
        if (caps.device_local_bytes > 0 and need > caps.device_local_bytes) {
            return error.InsufficientVram;
        }
        return need;
    }

    pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "params.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }
};

/// True when `bytes` is a Mistral 5 / NemoChonk `params.json` (hybrid_layer_pattern + gdp).
pub fn isMistralLarge5Params(bytes: []const u8) bool {
    return std.mem.indexOf(u8, bytes, "\"hybrid_layer_pattern\"") != null and
        std.mem.indexOf(u8, bytes, "\"gdp\"") != null;
}

fn getInt(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    const v = obj.get(key) orelse return default;
    if (v == .null) return default;
    if (v != .integer or v.integer < 0) return error.BadNemochonkConfig;
    return std.math.cast(u32, v.integer) orelse return error.BadNemochonkConfig;
}

fn getFloat(obj: std.json.ObjectMap, key: []const u8, default: f32) !f32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .null => default,
        else => error.BadNemochonkConfig,
    };
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
    const v = obj.get(key) orelse return default;
    if (v == .null) return default;
    if (v != .bool) return error.BadNemochonkConfig;
    return v.bool;
}

fn parseActivation(root: std.json.ObjectMap) !FfnActivation {
    const val = root.get("activation") orelse root.get("hidden_act") orelse root.get("ffn_activation") orelse return .clamped_relu2;
    if (val == .null) return .clamped_relu2;
    if (val != .string) return error.BadNemochonkConfig;
    const s = val.string;
    if (std.mem.eql(u8, s, "squared_relu") or std.mem.eql(u8, s, "relu2") or std.mem.eql(u8, s, "clamped_relu2")) {
        return .clamped_relu2;
    }
    if (std.mem.eql(u8, s, "swiglu") or std.mem.eql(u8, s, "silu")) return .swiglu;
    return error.UnsupportedNemochonkActivation;
}

fn isSupportedQuantField(root: std.json.ObjectMap, section: []const u8, key: []const u8, value: []const u8) bool {
    if (std.mem.eql(u8, value, "mxfp4") or std.mem.eql(u8, value, "bf16") or std.mem.eql(u8, value, "none")) return true;

    // Nano retains the FP8 weight tag after conversion to BF16 dense weights and packed MXFP4 routed experts.
    if (!std.mem.eql(u8, section, "quantization") or !std.mem.eql(u8, key, "qformat_weight") or
        !std.mem.eql(u8, value, "fp8_e4m3")) return false;
    const converted = root.get("converted") orelse return false;
    if (converted != .object) return false;
    return getBool(converted.object, "PackMxfp4RoutedExperts", false) catch false;
}

fn validateQuantConfig(root: std.json.ObjectMap) !void {
    for ([_][]const u8{ "quantization_config", "quantization" }) |qkey| {
        const qv = root.get(qkey) orelse continue;
        if (qv == .null) continue;
        if (qv != .object) return error.UnsupportedNemochonkQuant;
        if (qv.object.count() == 0) continue;
        var saw_supported = false;
        for ([_][]const u8{ "quant_method", "qformat_weight" }) |key| {
            if (qv.object.get(key)) |mv| {
                if (mv != .string or !isSupportedQuantField(root, qkey, key, mv.string)) {
                    return error.UnsupportedNemochonkQuant;
                }
                saw_supported = true;
            }
        }
        if (!saw_supported) return error.UnsupportedNemochonkQuant;
    }
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadNemochonkConfig;
    const root = parsed.value.object;

    var c = Config{};
    try validateQuantConfig(root);
    c.activation = try parseActivation(root);
    c.hidden = try getInt(root, "dim", c.hidden);
    c.sublayers = try getInt(root, "n_layers", c.sublayers);
    c.head_dim = try getInt(root, "head_dim", c.head_dim);
    c.dense_inter = try getInt(root, "hidden_dim", c.dense_inter);
    c.attn_heads = try getInt(root, "n_heads", c.attn_heads);
    c.kv_heads = try getInt(root, "n_kv_heads", c.kv_heads);
    c.norm_eps = try getFloat(root, "norm_eps", c.norm_eps);
    c.vocab = try getInt(root, "vocab_size", c.vocab);
    c.max_pos = try getInt(root, "max_position_embeddings", c.max_pos);
    c.clamp_scale = try getFloat(root, "squared_relu_tanh_clamp_scale", c.clamp_scale);
    c.unemb_fp32 = try getBool(root, "unemb_logits_in_fp32", c.unemb_fp32);

    const pat_val = root.get("hybrid_layer_pattern") orelse return error.BadNemochonkConfig;
    if (pat_val != .string or pat_val.string.len != c.sublayers) return error.BadNemochonkConfig;
    const pattern = pat_val.string;

    // Parse GDP section
    if (root.get("gdp")) |gv| {
        if (gv != .object) return error.BadNemochonkConfig;
        const g = gv.object;
        c.gdp_heads = try getInt(g, "n_qk_heads", c.gdp_heads);
        const nv = try getInt(g, "n_v_heads", c.gdp_heads);
        if (nv != c.gdp_heads) return error.BadNemochonkConfig;
        c.gdp_qk_dim = try getInt(g, "qk_head_dim", c.gdp_qk_dim);
        c.gdp_v_dim = try getInt(g, "v_head_dim", c.gdp_v_dim);
        c.gdp_conv = try getInt(g, "conv_kernel_size", c.gdp_conv);
        c.gdp_householder = try getInt(g, "num_householder", c.gdp_householder);
        if (g.get("decay")) |dv| if (dv == .object) {
            c.gdp_decay_lower_bound = try getFloat(dv.object, "lower_bound", c.gdp_decay_lower_bound);
        };
        if (g.get("decay_lower_bound")) |_| {
            c.gdp_decay_lower_bound = try getFloat(g, "decay_lower_bound", c.gdp_decay_lower_bound);
        }
    } else return error.BadNemochonkConfig;

    // Parse wide residual section
    if (root.get("residual")) |rv| {
        if (rv == .object) if (rv.object.get("wide_residual")) |wv| if (wv == .object) {
            c.num_residuals = try getInt(wv.object, "num_residuals", c.num_residuals);
            if (wv.object.get("retention")) |retv| if (retv == .object) {
                c.max_forget = try getFloat(retv.object, "max_forget", c.max_forget);
            };
        };
    }

    // Parse optional MoE section (omitted or null on dense hybrid variants)
    if (root.get("moe")) |mv| {
        if (mv != .null) {
            if (mv != .object) return error.BadNemochonkConfig;
            const m = mv.object;
            c.experts = try getInt(m, "num_experts", c.experts);
            c.topk = try getInt(m, "num_experts_per_tok", c.topk);
            c.routed_scale = try getFloat(m, "routed_scale", c.routed_scale);
            c.moe_inter = try getInt(m, "expert_hidden_dim", c.moe_inter);
            c.shared_experts = try getInt(m, "num_shared_experts", c.shared_experts);
            c.latent = try getInt(m, "expert_latent_dim", c.latent);
            c.shortcut_moe = try getBool(m, "shortcut_moe_pos1", c.shortcut_moe);
            if (m.get("router_bias_space")) |rbv| {
                if (rbv != .null) {
                    if (rbv != .string) return error.BadNemochonkConfig;
                    if (std.mem.eql(u8, rbv.string, "logit")) {
                        c.router_bias_on_logits = true;
                    } else if (std.mem.eql(u8, rbv.string, "score") or
                        std.mem.eql(u8, rbv.string, "sigmoid") or std.mem.eql(u8, rbv.string, "prob"))
                    {
                        c.router_bias_on_logits = false;
                    } else {
                        return error.BadNemochonkConfig;
                    }
                }
            }
        }
    }

    // Parse DSA section
    var sharing_str: ?[]const u8 = null;
    if (root.get("dsa")) |dv| {
        if (dv == .object) {
            const d = dv.object;
            c.dsa_topk = try getInt(d, "topk", c.dsa_topk);
            c.ix_heads = try getInt(d, "n_heads", c.ix_heads);
            c.ix_dim = try getInt(d, "head_dim", c.ix_dim);
            c.ix_norm_eps = try getFloat(d, "norm_eps", c.ix_norm_eps);
            c.fp8_indexer = try getBool(d, "fp8_indexer", c.fp8_indexer);
            c.fp8_kv_cache = try getBool(d, "fp8_kv_cache", c.fp8_kv_cache);
            if (d.get("sharing")) |sv| if (sv == .string) {
                sharing_str = sv.string;
            };
        }
    }

    // Parse optional MTP section
    if (root.get("mtp")) |mtpv| {
        if (mtpv == .object) {
            const m = mtpv.object;
            var mc = MtpConfig{
                .dsa_topk = c.dsa_topk,
                .dsa_n_heads = c.ix_heads,
                .dsa_head_dim = c.ix_dim,
                .dsa_norm_eps = c.ix_norm_eps,
            };
            mc.n_layers = try getInt(m, "n_layers", mc.n_layers);
            mc.depth = try getInt(m, "depth", mc.depth);
            mc.is_moe = try getBool(m, "is_moe", mc.is_moe);
            mc.shortcut_moe = try getBool(m, "shortcut_moe", mc.shortcut_moe);
            if (m.get("dsa")) |mdv| if (mdv != .null) {
                if (mdv != .object) return error.BadNemochonkConfig;
                mc.dsa_topk = try getInt(mdv.object, "topk", mc.dsa_topk);
                mc.dsa_n_heads = try getInt(mdv.object, "n_heads", mc.dsa_n_heads);
                mc.dsa_head_dim = try getInt(mdv.object, "head_dim", mc.dsa_head_dim);
                mc.dsa_norm_eps = try getFloat(mdv.object, "norm_eps", mc.dsa_norm_eps);
                mc.dsa_fp8_indexer = try getBool(mdv.object, "fp8_indexer", mc.dsa_fp8_indexer);
                mc.dsa_fp8_kv_cache = try getBool(mdv.object, "fp8_kv_cache", mc.dsa_fp8_kv_cache);
            };
            c.mtp = mc;
        }
    }

    // Parse hybrid_layer_pattern into decoder blocks
    var nb: u32 = 0;
    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    var n_dense: u32 = 0;
    for (pattern, 0..) |ch, idx| {
        const sub: u32 = @intCast(idx);
        switch (ch) {
            'M' => {
                if (nb >= c.blocks_buf.len) return error.BadNemochonkConfig;
                c.blocks_buf[nb] = .{
                    .block_idx = nb,
                    .mixer = .gdp,
                    .mixer_sub = sub,
                    .ffn = .none,
                    .ffn_sub = 0,
                    .gdp_idx = n_gdp,
                };
                nb += 1;
                n_gdp += 1;
            },
            '*' => {
                if (nb >= c.blocks_buf.len) return error.BadNemochonkConfig;
                c.blocks_buf[nb] = .{
                    .block_idx = nb,
                    .mixer = .dsa,
                    .mixer_sub = sub,
                    .ffn = .none,
                    .ffn_sub = 0,
                    .has_indexer = true,
                    .use_sparse = true,
                    .dsa_idx = n_dsa,
                };
                nb += 1;
                n_dsa += 1;
            },
            '-' => {
                if (nb == 0 or c.blocks_buf[nb - 1].ffn != .none) return error.BadNemochonkConfig;
                c.blocks_buf[nb - 1].ffn = .dense;
                c.blocks_buf[nb - 1].ffn_sub = sub;
                n_dense += 1;
            },
            'E' => {
                if (nb == 0 or c.blocks_buf[nb - 1].ffn != .none) return error.BadNemochonkConfig;
                c.blocks_buf[nb - 1].ffn = .moe;
                // Shortcut MoE weights live under the mixer sublayer index in consolidated checkpoints.
                c.blocks_buf[nb - 1].ffn_sub = c.blocks_buf[nb - 1].mixer_sub;
                c.blocks_buf[nb - 1].moe_idx = n_moe;
                n_moe += 1;
            },
            else => return error.BadNemochonkConfig,
        }
    }
    // Check DSA sharing string if provided
    if (sharing_str) |sh| {
        var it = std.mem.splitScalar(u8, sh, ',');
        var sub: u32 = 0;
        while (it.next()) |tok| : (sub += 1) {
            for (c.blocks_buf[0..nb]) |*b| {
                if (b.mixer == .dsa and b.mixer_sub == sub) {
                    b.use_sparse = std.mem.eql(u8, tok, "full") or std.mem.eql(u8, tok, "shared");
                    b.has_indexer = std.mem.eql(u8, tok, "full");
                }
            }
        }
    }

    c.num_blocks = nb;
    c.num_gdp = n_gdp;
    c.num_dsa = n_dsa;
    c.num_moe = n_moe;
    c.num_dense_ffn = n_dense;
    try c.validate();
    return c;
}

test "parse NemoChonk-Nano-95B pattern with packed MXFP4 experts and score-space routing" {
    const sample =
        \\{
        \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization": {"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": true},
        \\  "converted": {"PackMxfp4RoutedExperts": true},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096,
        \\          "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "router_bias_space": "score"},
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
        \\  "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true}
        \\}
    ;
    try std.testing.expect(isMistralLarge5Params(sample));
    const c = try parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 40), c.num_blocks);
    try std.testing.expectEqual(@as(u32, 32), c.num_gdp);
    try std.testing.expectEqual(@as(u32, 8), c.num_dsa);
    try std.testing.expectEqual(@as(u32, 28), c.num_moe);
    try std.testing.expectEqual(@as(u32, 4), c.num_dense_ffn);
    try std.testing.expectEqual(FfnKind.dense, c.blocks()[0].ffn);
    try std.testing.expectEqual(@as(u32, 1), c.blocks()[0].ffn_sub);
    try std.testing.expectEqual(FfnKind.none, c.blocks()[2].ffn);
    try std.testing.expectEqual(MixerKind.dsa, c.blocks()[3].mixer);
    try std.testing.expectEqual(FfnKind.moe, c.blocks()[3].ffn);
    try std.testing.expectEqual(@as(u32, 5), c.blocks()[3].ffn_sub);
    try std.testing.expect(!c.router_bias_on_logits);
    try std.testing.expect(c.mtp != null);
    try std.testing.expectEqual(@as(u32, 3), c.mtp.?.depth);
}
