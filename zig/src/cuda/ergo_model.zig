//! Ergo architecture, tensor roles and host arithmetic references.
const std = @import("std");

pub const default_rms_norm_eps: f32 = 1e-12;
pub const default_rope_theta: f32 = 1_000_000.0;
pub const default_routed_scaling_factor: f64 = 2.8284271247461903;
pub const default_routed_scaling_factor_f32: f32 = @floatCast(default_routed_scaling_factor);

/// Amazon-FMR/Ergo (`ErgoForCausalLM`) architecture configuration.
pub const ErgoConfig = struct {
    num_hidden_layers: u32 = 64,
    hidden_size: u32 = 8192,
    vocab_size: u32 = 262144,
    max_position_embeddings: u32 = 1048576,
    num_attention_heads: u32 = 64,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    sliding_window: u32 = 512,
    local_layer_period: u32 = 4,
    rope_theta: f32 = default_rope_theta,
    global_attention_scale: f32 = 1.0,
    rms_norm_eps: f32 = default_rms_norm_eps,
    dense_intermediate_size: u32 = 32768,
    num_experts: u32 = 256,
    top_k: u32 = 8,
    moe_intermediate_size: u32 = 4096,
    shared_intermediate_size: u32 = 8192,
    routed_scaling_factor: f32 = default_routed_scaling_factor_f32,
    bos_token_id: u32 = 2,
    pad_token_id: u32 = 0,
    eos_token_ids: [2]u32 = .{ 1, 248 },
    dspark_target_layers: [5]u32 = .{ 1, 16, 31, 46, 61 },

    /// 3:1 local/global schedule: `(l + 1) % 4 != 0` is local (sliding window 512 + interleaved RoPE);
    pub fn isLocalLayer(self: ErgoConfig, layer: u32) bool {
        return ((layer + 1) % self.local_layer_period) != 0;
    }

    pub fn isGlobalLayer(self: ErgoConfig, layer: u32) bool {
        return !self.isLocalLayer(layer);
    }

    /// Layer 0 uses dense non-gated ReLU^2 FFN; layers 1..63 use 256-expert top-8 MoE + shared expert.
    pub fn isMoeLayer(self: ErgoConfig, layer: u32) bool {
        _ = self;
        return layer >= 1;
    }

    pub fn localLayerCount(self: ErgoConfig) u32 {
        var n: u32 = 0;
        for (0..self.num_hidden_layers) |l| {
            if (self.isLocalLayer(@intCast(l))) n += 1;
        }
        return n;
    }

    pub fn globalLayerCount(self: ErgoConfig) u32 {
        return self.num_hidden_layers - self.localLayerCount();
    }

    pub fn qkvDim(self: ErgoConfig) u32 {
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim;
    }

    pub fn attnScale(self: ErgoConfig, layer: u32) f32 {
        const base: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        return if (self.isGlobalLayer(layer)) base * self.global_attention_scale else base;
    }

    pub fn validate(self: ErgoConfig) !void {
        if (self.num_hidden_layers == 0 or self.hidden_size == 0 or (self.hidden_size % 128) != 0) return error.InvalidErgoConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0 or (self.head_dim % 2) != 0) return error.InvalidErgoConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidErgoConfig;
        if (self.local_layer_period == 0 or self.sliding_window == 0) return error.InvalidErgoConfig;
        if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return error.InvalidErgoConfig;
        if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts or self.top_k > 32) return error.InvalidErgoConfig;
        if (self.moe_intermediate_size == 0 or (self.moe_intermediate_size % 128) != 0) return error.InvalidErgoConfig;
    }

    /// Detects whether `config.json` describes an Amazon-FMR/Ergo (`model_type == "ergo"`, `ErgoForCausalLM`).
    pub fn isErgoJson(gpa: std.mem.Allocator, json_bytes: []const u8) bool {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        return isErgoObject(parsed.value.object);
    }

    /// Parses and validates an Ergo `config.json` document.
    pub fn parseJson(gpa: std.mem.Allocator, json_bytes: []const u8) !ErgoConfig {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.InvalidErgoConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidErgoConfig;
        const o = parsed.value.object;
        if (!isErgoObject(o)) return error.NotErgoArchitecture;

        var cfg: ErgoConfig = .{};
        if (jsonU32(o, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (jsonU32(o, "hidden_size")) |v| cfg.hidden_size = v;
        if (jsonU32(o, "vocab_size")) |v| cfg.vocab_size = v;
        if (jsonU32(o, "max_position_embeddings")) |v| cfg.max_position_embeddings = v;
        if (jsonU32(o, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (jsonU32(o, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (jsonU32(o, "head_dim")) |v| cfg.head_dim = v;
        if (jsonU32(o, "sliding_window")) |v| cfg.sliding_window = v;
        if (jsonU32(o, "local_layer_period")) |v| cfg.local_layer_period = v;
        if (jsonF32(o, "rope_theta")) |v| cfg.rope_theta = v;
        if (jsonF32(o, "global_attention_scale")) |v| cfg.global_attention_scale = v;
        if (jsonF32(o, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (jsonU32(o, "intermediate_size")) |v| cfg.dense_intermediate_size = v;
        if (jsonU32(o, "num_experts") orelse jsonU32(o, "num_routed_experts")) |v| cfg.num_experts = v;
        if (jsonU32(o, "num_experts_per_tok") orelse jsonU32(o, "top_k")) |v| cfg.top_k = v;
        if (jsonU32(o, "moe_intermediate_size")) |v| cfg.moe_intermediate_size = v;
        if (jsonU32(o, "shared_intermediate_size") orelse jsonU32(o, "shared_expert_intermediate_size")) |v| cfg.shared_intermediate_size = v;
        if (jsonF32(o, "routed_scaling_factor")) |v| cfg.routed_scaling_factor = v;
        try cfg.validate();
        return cfg;
    }

    /// Hybrid BF16 KV cache byte footprint: 48 fixed sliding-window rings + 16 global NoPE layers.
    pub fn kvCacheBytes(self: ErgoConfig, context_tokens: u64) u64 {
        const per_layer_tok: u64 = 2 * @as(u64, self.num_key_value_heads) * @as(u64, self.head_dim) * 2;
        const local_bytes: u64 = @as(u64, self.localLayerCount()) * @min(context_tokens, @as(u64, self.sliding_window)) * per_layer_tok;
        const global_bytes: u64 = @as(u64, self.globalLayerCount()) * context_tokens * per_layer_tok;
        return local_bytes + global_bytes;
    }
};

fn isErgoObject(o: std.json.ObjectMap) bool {
    const mt = if (o.get("model_type")) |v| (if (v == .string) v.string else "") else "";
    if (!std.mem.eql(u8, mt, "ergo")) return false;
    if (o.get("architectures")) |av| {
        if (av != .array or av.array.items.len == 0) return false;
        for (av.array.items) |item| {
            if (item == .string and std.mem.eql(u8, item.string, "ErgoForCausalLM")) return true;
        }
        return false;
    }
    return true;
}

fn jsonU32(o: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = o.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return std.math.cast(u32, v.integer);
}

fn jsonF32(o: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => null,
    };
}

/// Weight dtype and transpose specification for Ergo checkpoint loading.
pub const WeightDtype = enum { f32, bf16, tfq5 };

pub const WeightRole = enum {
    embedding,
    lm_head,
    final_norm,
    attention_linear,
    dense_ffn,
    router_gate,
    router_bias,
    shared_expert_linear,
    tfq5_routed_expert,
    norm_weight,
    residual_scale,
    expert_output_norm,
    shared_output_norm,
    other,
};

pub const WeightSpec = struct {
    dtype: WeightDtype,
    /// True when checkpoint stores `[in, out]` and MUST be transposed to `[out, in]` on load
    transpose_on_load: bool,
    role: WeightRole,
};

/// Returns the canonical dtype and transpose rule for an Ergo Safetensors / TFP5 tensor name.
pub fn weightLoadSpec(raw_name: []const u8) WeightSpec {
    var name = raw_name;
    if (std.mem.startsWith(u8, name, "model.")) name = name["model.".len..];

    if (std.mem.eql(u8, name, "tok_embeddings.weight")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .embedding };
    }
    if (std.mem.eql(u8, name, "norm.weight")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .final_norm };
    }
    if (std.mem.eql(u8, name, "output.weight")) {
        return .{ .dtype = .bf16, .transpose_on_load = false, .role = .lm_head };
    }
    if (std.mem.endsWith(u8, name, ".feed_forward.gate_kernel") or std.mem.eql(u8, name, "gate_kernel")) {
        return .{ .dtype = .bf16, .transpose_on_load = true, .role = .router_gate };
    }
    if (std.mem.endsWith(u8, name, ".feed_forward.shared_up_proj") or std.mem.endsWith(u8, name, ".feed_forward.shared_down_proj")) {
        return .{ .dtype = .bf16, .transpose_on_load = true, .role = .shared_expert_linear };
    }
    if (std.mem.endsWith(u8, name, ".feed_forward.router_bias")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .router_bias };
    }
    if (std.mem.endsWith(u8, name, ".feed_forward.expert_output_norm.scale")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .expert_output_norm };
    }
    if (std.mem.endsWith(u8, name, ".feed_forward.shared_expert_output_norm.scale")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .shared_output_norm };
    }
    if (std.mem.endsWith(u8, name, ".post_attention_residual.scale") or std.mem.endsWith(u8, name, ".post_ffn_residual.scale")) {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .residual_scale };
    }
    if (std.mem.endsWith(u8, name, ".attention.wqkv.weight") or std.mem.endsWith(u8, name, ".attention.wo.weight")) {
        return .{ .dtype = .bf16, .transpose_on_load = false, .role = .attention_linear };
    }
    if (std.mem.endsWith(u8, name, ".q_norm.weight") or
        std.mem.endsWith(u8, name, ".k_norm.weight") or
        std.mem.endsWith(u8, name, ".attention_norm.weight") or
        std.mem.endsWith(u8, name, ".post_attention_norm.weight") or
        std.mem.endsWith(u8, name, ".ffn_norm.weight") or
        std.mem.endsWith(u8, name, ".post_ffn_norm.weight"))
    {
        return .{ .dtype = .f32, .transpose_on_load = false, .role = .norm_weight };
    }
    if (std.mem.startsWith(u8, name, "layers.0.feed_forward.up") or std.mem.startsWith(u8, name, "layers.0.feed_forward.down")) {
        return .{ .dtype = .bf16, .transpose_on_load = false, .role = .dense_ffn };
    }
    if ((std.mem.endsWith(u8, name, ".up") or std.mem.endsWith(u8, name, ".down")) and name.len >= 4 and (name[0] == 'e' or name[0] == 'E')) {
        return .{ .dtype = .tfq5, .transpose_on_load = false, .role = .tfq5_routed_expert };
    }
    return .{ .dtype = .bf16, .transpose_on_load = false, .role = .other };
}

/// Transposes a 2D BF16 matrix `[rows_in, cols_out]` -> `[cols_out, rows_in]` on load
pub fn transposeBf16Matrix(src: []const u16, dst: []u16, rows_in: usize, cols_out: usize) !void {
    const total = try std.math.mul(usize, rows_in, cols_out);
    if (src.len < total or dst.len < total) return error.InvalidMatrixGeometry;
    for (0..rows_in) |r| {
        const row_base = r * cols_out;
        for (0..cols_out) |c| {
            dst[c * rows_in + r] = src[row_base + c];
        }
    }
}

/// Exact Ergo spherical residual gating & fused boundary math (CPU reference + load-time precomputation).
pub const ErgoResidual = struct {
    pub const Coeffs = struct { alpha: f32, beta: f32 };

    /// Numerically stable spherical coefficients:
    pub fn sphericalCoeffs(s: f32) Coeffs {
        const ems: f32 = @exp(-s);
        const alpha: f32 = 1.0 / (1.0 + ems);
        const beta: f32 = if (s < 1.0)
            @sqrt(@max(0.0, 1.0 - alpha * alpha))
        else
            alpha * @sqrt(2.0 * ems + ems * ems);
        return .{ .alpha = alpha, .beta = beta };
    }

    pub fn roundBf16(x: f32) f32 {
        const bits: u32 = @bitCast(x);
        const r = bits +% 0x7FFF +% ((bits >> 16) & 1);
        return @bitCast(r & 0xFFFF0000);
    }

    /// Reference single-token fused `residual_norm` matching `ergo_residual_norm_f32_bf16_k`.
    pub fn residualNormRefF32(
        branch_bf16: []const f32,
        residual_in: []const f32,
        post_w: []const f32,
        residual_scale: []const f32,
        next_w: ?[]const f32,
        shared_bf16: ?[]const f32,
        shared_scale: ?[]const f32,
        eps: f32,
        residual_out: []f32,
        next_input_bf16: ?[]f32,
        scratch: []f32,
    ) !void {
        const h = branch_bf16.len;
        if (h == 0 or residual_in.len < h or post_w.len < h or residual_scale.len < h or residual_out.len < h or scratch.len < h) {
            return error.InvalidErgoConfig;
        }
        const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(h));
        if (shared_bf16) |sh| {
            if (sh.len < h) return error.InvalidErgoConfig;
            var sum_s: f32 = 0.0;
            for (0..h) |i| sum_s += sh[i] * sh[i];
            const inv_rms_s: f32 = 1.0 / @sqrt(sum_s * inv_h + eps);
            for (0..h) |i| {
                const sw: f32 = if (shared_scale) |ss| ss[i] else 1.0;
                const s_norm = roundBf16(sh[i] * inv_rms_s * sw);
                scratch[i] = roundBf16(branch_bf16[i] + s_norm);
            }
        } else {
            @memcpy(scratch[0..h], branch_bf16[0..h]);
        }

        var sum_b: f32 = 0.0;
        for (0..h) |i| sum_b += scratch[i] * scratch[i];
        const inv_rms_b: f32 = 1.0 / @sqrt(sum_b * inv_h + eps);

        var sum_r: f32 = 0.0;
        for (0..h) |i| {
            const b_norm = scratch[i] * inv_rms_b * post_w[i];
            const c = sphericalCoeffs(residual_scale[i]);
            const res = c.alpha * b_norm + c.beta * residual_in[i];
            residual_out[i] = res;
            sum_r += res * res;
        }

        if (next_w) |nw| if (next_input_bf16) |nxt| {
            if (nw.len < h or nxt.len < h) return error.InvalidErgoConfig;
            const inv_rms_r: f32 = 1.0 / @sqrt(sum_r * inv_h + eps);
            for (0..h) |i| {
                nxt[i] = roundBf16(residual_out[i] * inv_rms_r * nw[i]);
            }
        };
    }
};

/// Exact Ergo sigmoid + router_bias top-k router CPU reference matching `ergo_sigmoid_topk_router_k`.
pub const ErgoRouter = struct {
    pub fn routeTokenRef(
        logits: []const f32,
        router_bias: ?[]const f32,
        top_k: usize,
        routed_scaling_factor: f32,
        out_ids: []i32,
        out_weights: []f32,
    ) !void {
        const ne = logits.len;
        if (ne == 0 or top_k == 0 or top_k > ne or out_ids.len < top_k or out_weights.len < top_k) {
            return error.InvalidErgoConfig;
        }
        if (router_bias) |b| if (b.len < ne) return error.InvalidErgoConfig;

        var probs_buf: [512]f32 = undefined;
        if (ne > probs_buf.len) return error.InvalidErgoConfig;
        for (0..ne) |e| {
            probs_buf[e] = 1.0 / (1.0 + @exp(-logits[e]));
        }

        for (0..top_k) |r| {
            var best_id: i32 = -1;
            var best_sc: f32 = -std.math.floatMax(f32);
            for (0..ne) |e| {
                var taken = false;
                for (0..r) |prev| {
                    if (out_ids[prev] == @as(i32, @intCast(e))) {
                        taken = true;
                        break;
                    }
                }
                if (taken) continue;
                const bias: f32 = if (router_bias) |b| b[e] else 0.0;
                const sc = probs_buf[e] + bias;
                if (best_id < 0 or sc > best_sc or (sc == best_sc and @as(i32, @intCast(e)) < best_id)) {
                    best_sc = sc;
                    best_id = @intCast(e);
                }
            }
            out_ids[r] = best_id;
        }

        var prob_sum: f32 = 0.0;
        for (0..top_k) |r| prob_sum += probs_buf[@intCast(out_ids[r])];
        const scale: f32 = if (prob_sum > 0.0) routed_scaling_factor / prob_sum else 0.0;
        for (0..top_k) |r| {
            out_weights[r] = probs_buf[@intCast(out_ids[r])] * scale;
        }
    }
};
