//! Mistral 5 (NemoChonk) configuration parsed from Mistral's params.json.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const SublayerKind = enum {
    gdp, // 'M': Gated Delta Product (num_householder=3)
    sparse_mqa, // '*': NoPE Sparse MQA with DSA topk=2048
    moe, // 'E': Shortcut Latent MXFP4 MoE + shared expert
    dense_ffn, // '-': Non-gated Clamped ReLU^2 FFN
};

pub const LayerSpec = struct {
    /// Execution order index (0..43 for NemoChonk-Nano).
    index: usize,
    /// Original hybrid_layer_pattern index used in Megatron tensor names (`layers.{ckpt_index}.*`).
    ckpt_index: usize,
    mixer: ?SublayerKind, // .gdp, .sparse_mqa, or null (standalone dense FFN)
    ffn: ?SublayerKind, // .moe (fused shortcut MoE), .dense_ffn, or null
    ffn_sublayer: ?usize,
};

pub const GdpConfig = struct {
    n_qk_heads: u32 = 24,
    n_v_heads: u32 = 24,
    qk_head_dim: u32 = 128,
    v_head_dim: u32 = 64,
    conv_kernel_size: u32 = 4,
    num_householder: u32 = 3,
};

pub const DsaConfig = struct {
    topk: u32 = 2048,
    n_heads: u32 = 4,
    head_dim: u32 = 128,
    norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,
};

pub const MoeConfig = struct {
    num_experts: u32 = 512,
    num_experts_per_tok: u32 = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: u32 = 4096,
    num_shared_experts: u32 = 1,
    expert_latent_dim: u32 = 768,
    expert_latent_rms_norm: bool = true,
    shortcut_moe_pos1: bool = true,
    use_load_balancing_bias: bool = true,
};

pub const WideResidualConfig = struct {
    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,
};

pub const MtpConfig = struct {
    n_layers: u32 = 1,
    depth: u32 = 3,
    is_moe: bool = true,
    shortcut_moe: bool = true,
};

pub const Config = struct {
    dim: u32,
    n_layers: u32, // sublayers in hybrid_layer_pattern (72 for Nano)
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_position_embeddings: u32,
    squared_relu_tanh_clamp_scale: f32,
    gdp: GdpConfig,
    dsa: DsaConfig,
    moe: MoeConfig,
    wide_residual: WideResidualConfig,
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

        const layers = try decodePattern(a, pattern);
        errdefer a.free(layers);

        var gdp: GdpConfig = .{};
        if (o.get("gdp")) |gv| if (gv == .object) {
            gdp.n_qk_heads = getU32(gv.object, "n_qk_heads", gdp.n_qk_heads);
            gdp.n_v_heads = getU32(gv.object, "n_v_heads", gdp.n_v_heads);
            gdp.qk_head_dim = getU32(gv.object, "qk_head_dim", gdp.qk_head_dim);
            gdp.v_head_dim = getU32(gv.object, "v_head_dim", gdp.v_head_dim);
            gdp.conv_kernel_size = getU32(gv.object, "conv_kernel_size", gdp.conv_kernel_size);
            gdp.num_householder = getU32(gv.object, "num_householder", gdp.num_householder);
        };

        var dsa: DsaConfig = .{};
        if (o.get("dsa")) |dv| if (dv == .object) {
            dsa.topk = getU32(dv.object, "topk", dsa.topk);
            dsa.n_heads = getU32(dv.object, "n_heads", dsa.n_heads);
            dsa.head_dim = getU32(dv.object, "head_dim", dsa.head_dim);
            dsa.norm_eps = getF32(dv.object, "norm_eps", dsa.norm_eps);
            dsa.fp8_indexer = getBool(dv.object, "fp8_indexer", dsa.fp8_indexer);
            dsa.fp8_kv_cache = getBool(dv.object, "fp8_kv_cache", dsa.fp8_kv_cache);
        };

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
        };

        var wr: WideResidualConfig = .{};
        if (o.get("residual")) |rv| if (rv == .object) {
            if (rv.object.get("wide_residual")) |wv| if (wv == .object) {
                wr.num_residuals = getU32(wv.object, "num_residuals", wr.num_residuals);
                if (wv.object.get("retention")) |retv| if (retv == .object) {
                    wr.max_forget = getF32(retv.object, "max_forget", wr.max_forget);
                };
            };
        };

        var mtp: ?MtpConfig = null;
        if (o.get("mtp")) |mv| if (mv == .object) {
            mtp = .{
                .n_layers = getU32(mv.object, "n_layers", 1),
                .depth = getU32(mv.object, "depth", 3),
                .is_moe = getBool(mv.object, "is_moe", true),
                .shortcut_moe = getBool(mv.object, "shortcut_moe", true),
            };
        };

        return .{
            .dim = getU32(o, "dim", 3072),
            .n_layers = getU32(o, "n_layers", @intCast(pattern.len)),
            .head_dim = getU32(o, "head_dim", 256),
            .hidden_dim = getU32(o, "hidden_dim", 12288),
            .n_heads = getU32(o, "n_heads", 16),
            .n_kv_heads = getU32(o, "n_kv_heads", 1),
            .norm_eps = getF32(o, "norm_eps", 1e-5),
            .vocab_size = getU32(o, "vocab_size", 262144),
            .max_position_embeddings = getU32(o, "max_position_embeddings", 1048576),
            .squared_relu_tanh_clamp_scale = getF32(o, "squared_relu_tanh_clamp_scale", 16.0),
            .gdp = gdp,
            .dsa = dsa,
            .moe = moe,
            .wide_residual = wr,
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
};

/// Groups Mistral's flat hybrid_layer_pattern (e.g. "M-M-M*EMEM...") into checkpoint layers:
/// Only a mixer ('M' or '*') immediately followed by Shortcut MoE ('E') fuses into one layer
/// under the mixer's pattern index (`layers.{idx}.*`). Dense FFN ('-') stays a standalone layer.
pub fn decodePattern(a: Allocator, pattern: []const u8) ![]LayerSpec {
    var out: std.ArrayList(LayerSpec) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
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
                try out.append(a, .{
                    .index = out.items.len,
                    .ckpt_index = ckpt_idx,
                    .mixer = mixer,
                    .ffn = ffn,
                    .ffn_sublayer = ffn_sub,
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

test "mistral5 config: NemoChonk-Nano 72-sublayer pattern decodes to 40 fused layers" {
    const a = std.testing.allocator;
    const nano_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    const fixture =
        \\{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true}}
    ;
    _ = nano_pattern;
    var cfg = try Config.parse(a, fixture);
    defer cfg.deinit(a);

    try std.testing.expectEqual(@as(usize, 44), cfg.layers.len);
    try std.testing.expectEqual(@as(usize, 32), cfg.countKind(.gdp));
    try std.testing.expectEqual(@as(usize, 8), cfg.countKind(.sparse_mqa));
    try std.testing.expectEqual(@as(usize, 28), cfg.countKind(.moe));
    try std.testing.expectEqual(@as(usize, 4), cfg.countKind(.dense_ffn));
    try std.testing.expectEqual(@as(usize, 5), cfg.layers[5].ckpt_index);
    try std.testing.expectEqual(@as(usize, 7), cfg.layers[6].ckpt_index);
}
