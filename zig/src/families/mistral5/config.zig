//! Mistral 5 (NemoChonk Flash 422B / Nano 95B) configuration parsed from Mistral's params.json.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const SublayerKind = enum {
    gdp,
    sparse_mqa,
    moe,
    dense_ffn,
};

pub const DsaShareMode = enum {
    off,
    full,
    shared,
};

pub const RouterBiasSpace = enum {
    logit,
    score,
};

pub const MtpNormStrategy = enum {
    megatron,
    eagle,
};

pub const LayerSpec = struct {
    /// Execution order index (0..55 for Flash, 0..43 for Nano).
    index: usize,
    /// Original hybrid_layer_pattern index used in Megatron tensor names (`layers.{ckpt_index}.*`).
    ckpt_index: usize,
    mixer: ?SublayerKind,
    ffn: ?SublayerKind,
    ffn_sublayer: ?usize,
    use_sparse: bool = false,
    has_indexer: bool = false,
    /// Index into mqa_caches whose Lightning Indexer top-k buffer this layer reuses when `has_indexer == false`.
    dsa_share_source: ?usize = null,
};

pub const GdpConfig = struct {
    n_qk_heads: u32 = 40,
    n_v_heads: u32 = 40,
    qk_head_dim: u32 = 128,
    v_head_dim: u32 = 64,
    conv_kernel_size: u32 = 4,
    num_householder: u32 = 3,
    /// Lower bound on log-decay (`-20.0` for Flash, `null` for Nano).
    decay_lower_bound: ?f32 = null,

    pub fn effectiveLowerBound(self: GdpConfig) f32 {
        return self.decay_lower_bound orelse -1.0e30;
    }
};

pub const DsaConfig = struct {
    topk: u32 = 2048,
    n_heads: u32 = 8,
    head_dim: u32 = 128,
    norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,
};

pub const MoeConfig = struct {
    num_experts: u32 = 512,
    num_experts_per_tok: u32 = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: u32 = 7168,
    num_shared_experts: u32 = 1,
    expert_latent_dim: u32 = 1536,
    expert_latent_rms_norm: bool = true,
    shortcut_moe_pos1: bool = true,
    use_load_balancing_bias: bool = true,
    router_bias_space: RouterBiasSpace = .logit,
};

pub const WideResidualConfig = struct {
    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,
    retention_init: f32 = 0.999,
    write_init_scale: f32 = 0.01,
};

pub const VisionConfig = struct {
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
    num_hidden_layers: u32 = 30,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_attention_heads: u32 = 16,
    spatial_merge_size: u32 = 2,
    patch_size: u32 = 14,
    max_image_size: u32 = 1540,
    rope_theta: f32 = 10000.0,
    add_pre_mm_projector_layer_norm: bool = true,
    adapter_bias: bool = false,
    projector_gelu_tanh_approximate: bool = true,
};

pub const MtpConfig = struct {
    n_layers: u32 = 1,
    depth: u32 = 3,
    is_moe: bool = true,
    shortcut_moe: bool = false,
    norm_strategy: MtpNormStrategy = .megatron,
    dsa: DsaConfig = .{ .fp8_kv_cache = false },
};

pub const Config = struct {
    dim: u32,
    n_layers: u32,
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_position_embeddings: u32,
    squared_relu_tanh_clamp_scale: f32,
    unemb_logits_in_fp32: bool,
    gdp: GdpConfig,
    dsa: DsaConfig,
    moe: MoeConfig,
    wide_residual: WideResidualConfig,
    vision: ?VisionConfig,
    mtp: ?MtpConfig,
    pattern: []const u8,
    layers: []const LayerSpec,

    pub fn deinit(self: *Config, a: Allocator) void {
        a.free(self.pattern);
        a.free(self.layers);
        self.* = undefined;
    }

    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !Config {
        const path = try std.fs.path.join(a, &.{ dir, "params.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20));
        defer a.free(text);
        return parse(a, text);
    }

    pub fn parse(a: Allocator, text: []const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadParams;
        const o = parsed.value.object;

        const pat_v = o.get("hybrid_layer_pattern") orelse return error.MissingPattern;
        if (pat_v != .string or pat_v.string.len == 0) return error.BadPattern;
        const pattern = try a.dupe(u8, pat_v.string);
        errdefer a.free(pattern);

        var gdp: GdpConfig = .{};
        if (o.get("gdp")) |gv| if (gv == .object) {
            gdp.n_qk_heads = getU32(gv.object, "n_qk_heads", gdp.n_qk_heads);
            gdp.n_v_heads = getU32(gv.object, "n_v_heads", gdp.n_v_heads);
            gdp.qk_head_dim = getU32(gv.object, "qk_head_dim", gdp.qk_head_dim);
            gdp.v_head_dim = getU32(gv.object, "v_head_dim", gdp.v_head_dim);
            gdp.conv_kernel_size = getU32(gv.object, "conv_kernel_size", gdp.conv_kernel_size);
            gdp.num_householder = getU32(gv.object, "num_householder", gdp.num_householder);
            if (gv.object.get("decay")) |dv| if (dv == .object) {
                if (dv.object.get("lower_bound")) |lb| {
                    gdp.decay_lower_bound = switch (lb) {
                        .float => |f| @floatCast(f),
                        .integer => |i| @floatFromInt(i),
                        else => null,
                    };
                }
            };
        };

        var dsa: DsaConfig = .{};
        var sharing_csv: ?[]const u8 = null;
        if (o.get("dsa")) |dv| if (dv == .object) {
            dsa = parseDsa(dv.object, .{});
            if (dv.object.get("sharing")) |sv| if (sv == .string) {
                sharing_csv = sv.string;
            };
        };

        const layers = try decodePatternWithSharing(a, pattern, sharing_csv);
        errdefer a.free(layers);

        var moe: MoeConfig = .{};
        if (o.get("moe")) |mv| if (mv == .object) {
            moe.num_experts = getU32(mv.object, "num_experts", moe.num_experts);
            moe.num_experts_per_tok = getU32(mv.object, "num_experts_per_tok", moe.num_experts_per_tok);
            moe.routed_scale = getF32(mv.object, "routed_scale", moe.routed_scale);
            moe.expert_hidden_dim = getU32(mv.object, "expert_hidden_dim", moe.expert_hidden_dim);
            moe.num_shared_experts = getU32(mv.object, "num_shared_experts", moe.num_shared_experts);
            moe.expert_latent_dim = getU32(mv.object, "expert_latent_dim", moe.expert_latent_dim);
            moe.expert_latent_rms_norm = getBool(mv.object, "expert_latent_rms_norm", moe.expert_latent_rms_norm);
            moe.shortcut_moe_pos1 = getBool(mv.object, "shortcut_moe_pos1", moe.shortcut_moe_pos1);
            moe.use_load_balancing_bias = getBool(mv.object, "use_load_balancing_bias", moe.use_load_balancing_bias);
            if (mv.object.get("router_bias_space")) |rv| if (rv == .string) {
                if (std.mem.eql(u8, rv.string, "score")) {
                    moe.router_bias_space = .score;
                } else if (std.mem.eql(u8, rv.string, "logit")) {
                    moe.router_bias_space = .logit;
                } else return error.BadRouterBiasSpace;
            };
        };

        var wr: WideResidualConfig = .{};
        if (o.get("residual")) |rv| if (rv == .object) {
            if (rv.object.get("wide_residual")) |wv| if (wv == .object) {
                wr.num_residuals = getU32(wv.object, "num_residuals", wr.num_residuals);
                wr.write_init_scale = getF32(wv.object, "write_init_scale", wr.write_init_scale);
                if (wv.object.get("retention")) |retv| if (retv == .object) {
                    wr.max_forget = getF32(retv.object, "max_forget", wr.max_forget);
                    wr.retention_init = getF32(retv.object, "init", wr.retention_init);
                };
            };
        };

        var vision: ?VisionConfig = null;
        if (o.get("vision_encoder")) |vv| if (vv == .object) {
            var vc: VisionConfig = .{};
            vc.image_token_id = getU32(vv.object, "image_token_id", vc.image_token_id);
            vc.image_break_token_id = getU32(vv.object, "image_break_token_id", vc.image_break_token_id);
            vc.image_end_token_id = getU32(vv.object, "image_end_token_id", vc.image_end_token_id);
            vc.num_hidden_layers = getU32(vv.object, "num_hidden_layers", vc.num_hidden_layers);
            vc.hidden_size = getU32(vv.object, "hidden_size", vc.hidden_size);
            vc.intermediate_size = getU32(vv.object, "intermediate_size", vc.intermediate_size);
            vc.num_attention_heads = getU32(vv.object, "num_attention_heads", vc.num_attention_heads);
            vc.spatial_merge_size = getU32(vv.object, "spatial_merge_size", vc.spatial_merge_size);
            vc.patch_size = getU32(vv.object, "patch_size", vc.patch_size);
            vc.max_image_size = getU32(vv.object, "max_image_size", vc.max_image_size);
            vc.rope_theta = getF32(vv.object, "rope_theta", vc.rope_theta);
            vc.add_pre_mm_projector_layer_norm = getBool(vv.object, "add_pre_mm_projector_layer_norm", vc.add_pre_mm_projector_layer_norm);
            vc.adapter_bias = getBool(vv.object, "adapter_bias", vc.adapter_bias);
            vc.projector_gelu_tanh_approximate = getBool(vv.object, "projector_gelu_tanh_approximate", vc.projector_gelu_tanh_approximate);
            vision = vc;
        };

        var mtp: ?MtpConfig = null;
        if (o.get("mtp")) |mv| if (mv == .object) {
            var mc: MtpConfig = .{
                .n_layers = getU32(mv.object, "n_layers", 1),
                .depth = getU32(mv.object, "depth", 3),
                .is_moe = getBool(mv.object, "is_moe", true),
                .shortcut_moe = getBool(mv.object, "shortcut_moe", false),
                .dsa = .{
                    .topk = dsa.topk,
                    .n_heads = dsa.n_heads,
                    .head_dim = dsa.head_dim,
                    .norm_eps = dsa.norm_eps,
                    .fp8_indexer = dsa.fp8_indexer,
                    .fp8_kv_cache = false,
                },
            };
            if (mv.object.get("norm_strategy")) |nv| if (nv == .string) {
                mc.norm_strategy = if (std.mem.eql(u8, nv.string, "eagle")) .eagle else .megatron;
            };
            if (mv.object.get("dsa")) |mdv| if (mdv == .object) {
                mc.dsa = parseDsa(mdv.object, mc.dsa);
            };
            mtp = mc;
        };

        if (wr.num_residuals == 0 or wr.num_residuals > 8) return error.UnsupportedWideResidualCount;
        if (moe.num_experts_per_tok == 0 or moe.num_experts_per_tok > 16) return error.UnsupportedRouterTopK;

        return .{
            .dim = getU32(o, "dim", 5632),
            .n_layers = getU32(o, "n_layers", @intCast(pattern.len)),
            .head_dim = getU32(o, "head_dim", 256),
            .hidden_dim = getU32(o, "hidden_dim", 22528),
            .n_heads = getU32(o, "n_heads", 32),
            .n_kv_heads = getU32(o, "n_kv_heads", 1),
            .norm_eps = getF32(o, "norm_eps", 1e-5),
            .vocab_size = getU32(o, "vocab_size", 262144),
            .max_position_embeddings = getU32(o, "max_position_embeddings", 1048576),
            .squared_relu_tanh_clamp_scale = getF32(o, "squared_relu_tanh_clamp_scale", 16.0),
            .unemb_logits_in_fp32 = getBool(o, "unemb_logits_in_fp32", true),
            .gdp = gdp,
            .dsa = dsa,
            .moe = moe,
            .wide_residual = wr,
            .vision = vision,
            .mtp = mtp,
            .pattern = pattern,
            .layers = layers,
        };
    }

    pub fn countKind(self: *const Config, kind: SublayerKind) usize {
        var n: usize = 0;
        for (self.layers) |l| {
            if (l.mixer) |m| if (m == kind) {
                n += 1;
            };
            if (l.ffn) |f| if (f == kind) {
                n += 1;
            };
        }
        return n;
    }

    /// Bytes per token for main FP8 MQA KV + FP8 indexer K cache across all sparse_mqa layers.
    pub fn kvBytesPerToken(self: *const Config, include_mtp: bool) usize {
        var per_tok: usize = 0;
        const hd: usize = self.head_dim;
        const idx_d: usize = self.dsa.head_dim;
        const kv_elem_bytes: usize = if (self.dsa.fp8_kv_cache) 1 else 2;
        const kv_scale_bytes: usize = if (self.dsa.fp8_kv_cache) 8 else 0;
        const idx_bytes: usize = if (self.dsa.fp8_indexer) (idx_d + 4) else (idx_d * 2);
        for (self.layers) |l| {
            if (l.mixer == .sparse_mqa) {
                per_tok += 2 * hd * kv_elem_bytes + kv_scale_bytes;
                if (l.has_indexer) per_tok += idx_bytes;
            }
        }
        if (include_mtp) {
            if (self.mtp) |m| {
                const mkv_elem: usize = if (m.dsa.fp8_kv_cache) 1 else 2;
                const mkv_scale: usize = if (m.dsa.fp8_kv_cache) 8 else 0;
                const midx: usize = if (m.dsa.fp8_indexer) (@as(usize, m.dsa.head_dim) + 4) else (@as(usize, m.dsa.head_dim) * 2);
                per_tok += @as(usize, m.n_layers) * (2 * hd * mkv_elem + mkv_scale + midx);
            }
        }
        return per_tok;
    }

    /// Fixed GDP recurrent + conv state bytes per stream across all GDP layers.
    pub fn gdpStateBytesPerStream(self: *const Config, mtp_snap_depth: usize) usize {
        const n_gdp = self.countKind(.gdp);
        const s_bytes = @as(usize, self.gdp.n_qk_heads) * self.gdp.qk_head_dim * self.gdp.v_head_dim * 4;
        const q_dim = @as(usize, self.gdp.n_qk_heads) * self.gdp.qk_head_dim;
        const k_dim = q_dim * self.gdp.num_householder;
        const v_dim = @as(usize, self.gdp.n_v_heads) * self.gdp.v_head_dim * self.gdp.num_householder;
        const conv_k_minus_1 = @as(usize, self.gdp.conv_kernel_size -| 1);
        const conv_bytes = (q_dim + k_dim + v_dim) * conv_k_minus_1 * 2;
        const copies = 1 + mtp_snap_depth;
        return n_gdp * (s_bytes + conv_bytes) * copies;
    }

    /// Total dynamic state bytes for one stream at `max_seq` (e.g. 460800 for 450K context).
    pub fn estimateStreamMemoryBytes(self: *const Config, max_seq: usize, include_mtp: bool) usize {
        const snap_depth: usize = if (include_mtp and self.mtp != null) self.mtp.?.depth + 1 else 0;
        return max_seq * self.kvBytesPerToken(include_mtp) + self.gdpStateBytesPerStream(snap_depth);
    }
};

fn parseDsa(o: std.json.ObjectMap, base: DsaConfig) DsaConfig {
    return .{
        .topk = getU32(o, "topk", base.topk),
        .n_heads = getU32(o, "n_heads", base.n_heads),
        .head_dim = getU32(o, "head_dim", base.head_dim),
        .norm_eps = getF32(o, "norm_eps", base.norm_eps),
        .fp8_indexer = getBool(o, "fp8_indexer", base.fp8_indexer),
        .fp8_kv_cache = getBool(o, "fp8_kv_cache", base.fp8_kv_cache),
    };
}

/// Groups Mistral's hybrid_layer_pattern into fused checkpoint layers and resolves DSA sharing.
pub fn decodePatternWithSharing(a: Allocator, pattern: []const u8, sharing_csv: ?[]const u8) ![]LayerSpec {
    var share_modes: std.ArrayList(DsaShareMode) = .empty;
    defer share_modes.deinit(a);
    if (sharing_csv) |csv| {
        var it = std.mem.splitScalar(u8, csv, ',');
        while (it.next()) |tok| {
            const tr = std.mem.trim(u8, tok, " \t\r\n");
            if (std.mem.eql(u8, tr, "full")) {
                try share_modes.append(a, .full);
            } else if (std.mem.eql(u8, tr, "shared")) {
                try share_modes.append(a, .shared);
            } else if (std.mem.eql(u8, tr, "off")) {
                try share_modes.append(a, .off);
            } else return error.BadDsaSharing;
        }
        if (share_modes.items.len != pattern.len) return error.BadDsaSharingLength;
    }

    var out: std.ArrayList(LayerSpec) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    var mqa_idx: usize = 0;
    var last_full_mqa: ?usize = null;
    while (i < pattern.len) {
        const ckpt_idx = i;
        switch (pattern[i]) {
            'M', '*' => {
                const mixer: SublayerKind = if (pattern[i] == 'M') .gdp else .sparse_mqa;
                i += 1;
                var ffn: ?SublayerKind = null;
                var ffn_sub: ?usize = null;
                if (i < pattern.len and pattern[i] == 'E') {
                    ffn = .moe;
                    ffn_sub = i;
                    i += 1;
                }
                var use_sparse = false;
                var has_indexer = false;
                var share_src: ?usize = null;
                if (mixer == .sparse_mqa) {
                    const mode: DsaShareMode = if (share_modes.items.len > 0) share_modes.items[ckpt_idx] else .full;
                    switch (mode) {
                        .full => {
                            use_sparse = true;
                            has_indexer = true;
                            last_full_mqa = mqa_idx;
                        },
                        .shared => {
                            use_sparse = true;
                            has_indexer = false;
                            share_src = last_full_mqa orelse return error.MissingDsaShareSource;
                        },
                        .off => {
                            use_sparse = false;
                            has_indexer = false;
                        },
                    }
                    mqa_idx += 1;
                }
                try out.append(a, .{
                    .index = out.items.len,
                    .ckpt_index = ckpt_idx,
                    .mixer = mixer,
                    .ffn = ffn,
                    .ffn_sublayer = ffn_sub,
                    .use_sparse = use_sparse,
                    .has_indexer = has_indexer,
                    .dsa_share_source = share_src,
                });
            },
            '-' => {
                i += 1;
                try out.append(a, .{
                    .index = out.items.len,
                    .ckpt_index = ckpt_idx,
                    .mixer = null,
                    .ffn = .dense_ffn,
                    .ffn_sublayer = ckpt_idx,
                });
            },
            else => return error.BadPattern,
        }
    }
    return out.toOwnedSlice(a);
}

pub fn decodePattern(a: Allocator, pattern: []const u8) ![]LayerSpec {
    return decodePatternWithSharing(a, pattern, null);
}

fn getU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else default;
}

fn getF32(o: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

fn getBool(o: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = o.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

test "mistral5 config: NemoChonk-Flash 92-sublayer pattern, DSA sharing, GDP lower_bound, vision, MTP3, 450K budget" {
    const a = std.testing.allocator;
    const flash_json =
        \\{"dim":5632,"n_layers":92,"head_dim":256,"hidden_dim":22528,"n_heads":32,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,"unemb_logits_in_fp32":true,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":40,"n_v_heads":40,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"activation":"softplus","lower_bound":-20.0}},
        \\"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true,
        \\"sharing":"off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":7168,"num_shared_experts":1,"expert_latent_dim":1536,"router_bias_space":"logit"},
        \\"vision_encoder":{"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,"num_hidden_layers":30,"hidden_size":2048,"intermediate_size":6144,"num_attention_heads":16,"spatial_merge_size":2,"patch_size":14,"max_image_size":1540,"projector_gelu_tanh_approximate":true},
        \\"residual":{"wide_residual":{"num_residuals":3,"write_init_scale":0.01,"retention":{"init":0.999,"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":false}}}
    ;
    var cfg = try Config.parse(a, flash_json);
    defer cfg.deinit(a);

    try std.testing.expectEqual(@as(usize, 56), cfg.layers.len);
    try std.testing.expectEqual(@as(usize, 40), cfg.countKind(.gdp));
    try std.testing.expectEqual(@as(usize, 12), cfg.countKind(.sparse_mqa));
    try std.testing.expectEqual(@as(usize, 36), cfg.countKind(.moe));
    try std.testing.expectEqual(@as(usize, 4), cfg.countKind(.dense_ffn));
    try std.testing.expectEqual(@as(?f32, -20.0), cfg.gdp.decay_lower_bound);
    try std.testing.expectEqual(RouterBiasSpace.logit, cfg.moe.router_bias_space);
    try std.testing.expect(cfg.vision != null);
    try std.testing.expectEqual(@as(u32, 30), cfg.vision.?.num_hidden_layers);
    try std.testing.expect(cfg.mtp != null);
    try std.testing.expectEqual(false, cfg.mtp.?.shortcut_moe);
    try std.testing.expectEqual(false, cfg.mtp.?.dsa.fp8_kv_cache);

    // Every sparse_mqa layer in Flash has sharing="full" -> use_sparse && has_indexer.
    var sparse_count: usize = 0;
    for (cfg.layers) |l| {
        if (l.mixer == .sparse_mqa) {
            try std.testing.expect(l.use_sparse and l.has_indexer);
            try std.testing.expectEqual(@as(?usize, null), l.dsa_share_source);
            sparse_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 12), sparse_count);

    // 450K context per stream must fit comfortably under 4.5 GiB per stream (including MTP KV + GDP state).
    const kv_tok = cfg.kvBytesPerToken(true);
    try std.testing.expectEqual(@as(usize, 12 * (512 + 8 + 132) + (1024 + 132)), kv_tok);
    const stream_450k = cfg.estimateStreamMemoryBytes(460_800, true);
    try std.testing.expect(stream_450k < 4_500_000_000);
}

test "mistral5 config: DSA shared mode links to prior full indexer layer" {
    const a = std.testing.allocator;
    const layers = try decodePatternWithSharing(a, "M*EM*E", "off,full,off,off,shared,off");
    defer a.free(layers);
    try std.testing.expectEqual(@as(usize, 4), layers.len);
    try std.testing.expect(layers[1].has_indexer and layers[1].use_sparse);
    try std.testing.expect(!layers[3].has_indexer and layers[3].use_sparse);
    try std.testing.expectEqual(@as(?usize, 0), layers[3].dsa_share_source);
}

test "mistral5 config: NemoChonk-Nano 72-sublayer pattern keeps score router bias and null lower_bound" {
    const a = std.testing.allocator;
    const nano_json =
        \\{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"activation":"softplus","lower_bound":null}},
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768,"router_bias_space":"score"},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true}}
    ;
    var cfg = try Config.parse(a, nano_json);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(usize, 44), cfg.layers.len);
    try std.testing.expectEqual(@as(?f32, null), cfg.gdp.decay_lower_bound);
    try std.testing.expectEqual(RouterBiasSpace.score, cfg.moe.router_bias_space);
}
