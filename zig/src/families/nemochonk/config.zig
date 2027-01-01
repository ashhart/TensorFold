//! Mistral 5 Nano (NemoChonk) configuration parsed directly from official HF `params.json`.
const std = @import("std");
const fields = @import("config_fields");
const cf = fields.Family(error.BadNemochonkConfig);

pub const MixerKind = enum { gdp, dsa };
pub const FfnKind = enum { none, dense, moe };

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

pub const VisionConfig = struct {
    hidden: u32 = 2048,
    intermediate: u32 = 6144,
    layers: u32 = 30,
    heads: u32 = 16,
    head_dim: u32 = 128,
    patch: u32 = 14,
    merge: u32 = 2,
    max_size: u32 = 1540,
    rope_theta: f32 = 10000.0,
    pre_proj_norm: bool = true,
    img_token: u32 = 10,
    img_break_token: u32 = 12,
    img_end_token: u32 = 13,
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

    // Optional MTP drafter & Pixtral vision encoder
    mtp: ?MtpConfig = null,
    vision: ?VisionConfig = null,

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
    return cf.optInt(u32, obj, key, .refused, .{}, default);
}

fn getFloat(obj: std.json.ObjectMap, key: []const u8, default: f32) !f32 {
    return @floatCast(try cf.optFloat(obj, key, .absent, default));
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
    return cf.optFlag(obj, key, .refused, default);
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadNemochonkConfig;
    const root = parsed.value.object;

    var c = Config{};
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

    // Parse MoE section
    if (root.get("moe")) |mv| {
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
            if (rbv != .string) return error.BadNemochonkConfig;
            if (std.mem.eql(u8, rbv.string, "logit")) {
                c.router_bias_on_logits = true;
            } else if (std.mem.eql(u8, rbv.string, "score")) {
                c.router_bias_on_logits = false;
            } else return error.BadNemochonkConfig;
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
            var mc = MtpConfig{};
            mc.n_layers = try getInt(m, "n_layers", mc.n_layers);
            mc.depth = try getInt(m, "depth", mc.depth);
            mc.is_moe = try getBool(m, "is_moe", mc.is_moe);
            mc.shortcut_moe = try getBool(m, "shortcut_moe", mc.shortcut_moe);
            if (m.get("dsa")) |mdv| if (mdv == .object) {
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
    if (root.get("vision_encoder")) |vev| {
        if (vev == .object) {
            const vo = vev.object;
            var vc = VisionConfig{};
            vc.hidden = try getInt(vo, "hidden_size", vc.hidden);
            vc.intermediate = try getInt(vo, "intermediate_size", vc.intermediate);
            vc.layers = try getInt(vo, "num_hidden_layers", vc.layers);
            vc.heads = try getInt(vo, "num_attention_heads", vc.heads);
            if (vc.heads > 0) vc.head_dim = vc.hidden / vc.heads;
            vc.patch = try getInt(vo, "patch_size", vc.patch);
            vc.merge = try getInt(vo, "spatial_merge_size", vc.merge);
            vc.max_size = try getInt(vo, "max_image_size", try getInt(vo, "image_size", vc.max_size));
            vc.rope_theta = try getFloat(vo, "rope_theta", vc.rope_theta);
            vc.pre_proj_norm = try getBool(vo, "add_pre_mm_projector_layer_norm", vc.pre_proj_norm);
            vc.img_token = try getInt(vo, "image_token_id", vc.img_token);
            vc.img_break_token = try getInt(vo, "image_break_token_id", vc.img_break_token);
            vc.img_end_token = try getInt(vo, "image_end_token_id", vc.img_end_token);
            c.vision = vc;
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
    try validateShapes(&c);
    return c;
}

fn validateShapes(c: *const Config) !void {
    if (c.hidden == 0 or c.sublayers == 0 or c.num_blocks == 0 or c.vocab == 0 or c.max_pos == 0) return error.BadNemochonkConfig;
    if (c.head_dim == 0 or c.dense_inter == 0 or c.attn_heads == 0 or c.kv_heads == 0) return error.BadNemochonkConfig;
    if (c.attn_heads % c.kv_heads != 0 or c.num_residuals != 3) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.norm_eps) or c.norm_eps <= 0) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.clamp_scale) or c.clamp_scale <= 0) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.ix_norm_eps) or c.ix_norm_eps <= 0) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.routed_scale) or c.routed_scale <= 0) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.max_forget) or c.max_forget < 0 or c.max_forget > 1) return error.BadNemochonkConfig;
    if (!std.math.isFinite(c.gdp_decay_lower_bound)) return error.BadNemochonkConfig;
    if (c.gdp_heads == 0 or c.gdp_qk_dim == 0 or c.gdp_v_dim == 0 or c.gdp_conv == 0 or c.gdp_householder == 0) return error.BadNemochonkConfig;
    if (c.experts == 0 or c.topk == 0 or c.topk > c.experts or c.moe_inter == 0 or c.latent == 0) return error.BadNemochonkConfig;
    if (c.dsa_topk == 0 or c.ix_heads == 0 or c.ix_dim == 0) return error.BadNemochonkConfig;
    const gdp_q = std.math.mul(u32, c.gdp_heads, c.gdp_qk_dim) catch return error.BadNemochonkConfig;
    const gdp_hh = std.math.mul(u32, c.gdp_heads, c.gdp_householder) catch return error.BadNemochonkConfig;
    const gdp_k = std.math.mul(u32, gdp_hh, c.gdp_qk_dim) catch return error.BadNemochonkConfig;
    const gdp_v = std.math.mul(u32, gdp_hh, c.gdp_v_dim) catch return error.BadNemochonkConfig;
    const gdp_out = std.math.mul(u32, c.gdp_heads, c.gdp_v_dim) catch return error.BadNemochonkConfig;
    const qk = std.math.add(u32, gdp_q, gdp_k) catch return error.BadNemochonkConfig;
    const qkv = std.math.add(u32, qk, gdp_v) catch return error.BadNemochonkConfig;
    const qkvg = std.math.add(u32, qkv, gdp_out) catch return error.BadNemochonkConfig;
    const hh1 = std.math.add(u32, 1, c.gdp_householder) catch return error.BadNemochonkConfig;
    const db = std.math.mul(u32, c.gdp_heads, hh1) catch return error.BadNemochonkConfig;
    _ = std.math.add(u32, qkvg, db) catch return error.BadNemochonkConfig;
    const dsa_q = std.math.mul(u32, c.attn_heads, c.head_dim) catch return error.BadNemochonkConfig;
    const dsa_kv = std.math.mul(u32, c.kv_heads, c.head_dim) catch return error.BadNemochonkConfig;
    const dsa_2kv = std.math.mul(u32, 2, dsa_kv) catch return error.BadNemochonkConfig;
    const dsa_qkv = std.math.add(u32, dsa_q, dsa_2kv) catch return error.BadNemochonkConfig;
    _ = std.math.add(u32, dsa_qkv, c.ix_dim) catch return error.BadNemochonkConfig;
    _ = std.math.mul(u32, c.ix_dim, c.ix_heads) catch return error.BadNemochonkConfig;
    if (c.vision) |vc| {
        if (vc.hidden == 0 or vc.intermediate == 0 or vc.layers == 0 or vc.heads == 0) return error.BadNemochonkConfig;
        if (vc.hidden % vc.heads != 0 or vc.patch == 0 or vc.merge == 0 or vc.max_size == 0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(vc.rope_theta) or vc.rope_theta <= 0) return error.BadNemochonkConfig;
    }
    if (c.mtp) |mc| {
        if (mc.n_layers == 0 or mc.depth == 0 or mc.dsa_topk == 0 or mc.dsa_n_heads == 0 or mc.dsa_head_dim == 0) return error.BadNemochonkConfig;
        if (!std.math.isFinite(mc.dsa_norm_eps) or mc.dsa_norm_eps <= 0) return error.BadNemochonkConfig;
        _ = std.math.mul(u32, mc.dsa_n_heads, mc.dsa_head_dim) catch return error.BadNemochonkConfig;
    }
}

test "parse NemoChonk-Nano-95B pattern" {
    const sample =
        \\{
        \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": null}},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true},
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
    try std.testing.expect(c.mtp != null and c.mtp.?.shortcut_moe);
}

test "parse Flash-422B params.json" {
    const sample =
        \\{
        \\  "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
        \\  "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        \\  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        \\  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": -20.0}},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "expert_latent_dim": 1536, "shortcut_moe_pos1": true, "router_bias_space": "logit"},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6},
        \\  "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128}}
        \\}
    ;
    const c = try parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 5632), c.hidden);
    try std.testing.expectEqual(@as(u32, 52), c.num_blocks);
    try std.testing.expectEqual(@as(u32, 40), c.num_gdp);
    try std.testing.expectEqual(@as(u32, 12), c.num_dsa);
    try std.testing.expectEqual(@as(u32, 36), c.num_moe);
    try std.testing.expectEqual(@as(u32, 4), c.num_dense_ffn);
    try std.testing.expectEqual(@as(f32, -20.0), c.gdp_decay_lower_bound);
    try std.testing.expect(c.router_bias_on_logits);
    try std.testing.expect(!c.mtp.?.shortcut_moe);
    try std.testing.expectApproxEqAbs(@as(f32, 0.03125), c.ixWeightScale(), 1e-6);
    try std.testing.expect(c.vision == null);
}

test "parse Pixtral vision_encoder section in params.json" {
    const sample =
        \\{
        \\  "dim": 5632, "n_layers": 8, "head_dim": 256, "hidden_dim": 22528,
        \\  "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "hybrid_layer_pattern": "M-M-M*EM",
        \\  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "expert_latent_dim": 1536},
        \\  "vision_encoder": {
        \\    "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 30,
        \\    "num_attention_heads": 16, "patch_size": 14, "spatial_merge_size": 2,
        \\    "max_image_size": 1540, "rope_theta": 10000.0,
        \\    "add_pre_mm_projector_layer_norm": true,
        \\    "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13
        \\  }
        \\}
    ;
    const c = try parse(std.testing.allocator, sample);
    const vc = c.vision orelse return error.ExpectedVisionConfig;
    try std.testing.expectEqual(@as(u32, 2048), vc.hidden);
    try std.testing.expectEqual(@as(u32, 6144), vc.intermediate);
    try std.testing.expectEqual(@as(u32, 30), vc.layers);
    try std.testing.expectEqual(@as(u32, 16), vc.heads);
    try std.testing.expectEqual(@as(u32, 128), vc.head_dim);
    try std.testing.expectEqual(@as(u32, 14), vc.patch);
    try std.testing.expectEqual(@as(u32, 2), vc.merge);
    try std.testing.expectEqual(@as(u32, 1540), vc.max_size);
    try std.testing.expect(vc.pre_proj_norm);
    try std.testing.expectEqual(@as(u32, 10), vc.img_token);
    try std.testing.expectEqual(@as(u32, 12), vc.img_break_token);
    try std.testing.expectEqual(@as(u32, 13), vc.img_end_token);
}

test "nemochonk config: rejects hostile zero, indivisible, overflowing, non-finite, and unknown router_bias_space params" {
    const gpa = std.testing.allocator;
    const valid =
        \\{"dim":3072,"n_layers":8,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":2,"norm_eps":1e-5,
        \\"vocab_size":262144,"hybrid_layer_pattern":"M-M-M*EM",
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"expert_latent_dim":768,"router_bias_space":"score"},
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6},
        \\"vision_encoder":{"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":30,"num_attention_heads":16,"patch_size":14,"spatial_merge_size":2,"max_image_size":1540,"rope_theta":10000.0}}
    ;
    _ = try parse(gpa, valid);
    const mutations = [_][2][]const u8{
        .{ "\"dim\":3072", "\"dim\":0" },
        .{ "\"n_kv_heads\":2", "\"n_kv_heads\":0" },
        .{ "\"n_kv_heads\":2", "\"n_kv_heads\":3" },
        .{ "\"norm_eps\":1e-5", "\"norm_eps\":0.0" },
        .{ "\"norm_eps\":1e-5", "\"norm_eps\":-1e-5" },
        .{ "\"num_experts_per_tok\":10", "\"num_experts_per_tok\":513" },
        .{ "\"num_experts_per_tok\":10", "\"num_experts_per_tok\":0" },
        .{ "\"router_bias_space\":\"score\"", "\"router_bias_space\":\"unknown\"" },
        .{ "\"router_bias_space\":\"score\"", "\"router_bias_space\":123" },
        .{ "\"dsa\":{\"topk\":2048,\"n_heads\":4", "\"dsa\":{\"topk\":2048,\"n_heads\":0" },
        .{ "\"qk_head_dim\":128", "\"qk_head_dim\":400000000" },
        .{ "\"head_dim\":256", "\"head_dim\":300000000" },
        .{ "\"num_attention_heads\":16", "\"num_attention_heads\":0" },
        .{ "\"num_attention_heads\":16", "\"num_attention_heads\":15" },
        .{ "\"patch_size\":14", "\"patch_size\":0" },
        .{ "\"spatial_merge_size\":2", "\"spatial_merge_size\":0" },
        .{ "\"num_residuals\":3", "\"num_residuals\":2" },
        .{ "\"num_residuals\":3", "\"num_residuals\":0" },
        .{ "\"num_residuals\":3", "\"num_residuals\":4" },
        .{ "\"norm_eps\":1e-5", "\"norm_eps\":1e40" },
        .{ "\"routed_scale\":3.16", "\"routed_scale\":1e40" },
    };
    for (mutations) |m| {
        const bad = try std.mem.replaceOwned(u8, gpa, valid, m[0], m[1]);
        defer gpa.free(bad);
        try std.testing.expectError(error.BadNemochonkConfig, parse(gpa, bad));
    }
}
