//! Ergo architecture, tensor roles and host arithmetic references.
const std = @import("std");
const bf16_round = @import("bf16_round");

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
    global_attention_scale_f64: f64 = 1.0, // config.json's value: qk_scale is its fp64 square root (ergo_round)
    rms_norm_eps: f32 = default_rms_norm_eps,
    dense_intermediate_size: u32 = 32768,
    num_dense_blocks: u32 = 1,
    moe_expert_output_rms_norm: bool = true,
    num_experts: u32 = 256,
    top_k: u32 = 8,
    moe_intermediate_size: u32 = 4096,
    shared_intermediate_size: u32 = 8192,
    routed_scaling_factor: f32 = default_routed_scaling_factor_f32,
    bos_token_id: u32 = 2,
    pad_token_id: u32 = 0,
    eos_token_ids: [2]u32 = .{ 1, 248 },
    dspark_target_layers: [5]u32 = .{ 1, 16, 31, 46, 61 },

    /// Uses the configured interval of global layers; other layers use local attention.
    pub fn isLocalLayer(self: ErgoConfig, layer: u32) bool {
        return ((layer + 1) % self.local_layer_period) != 0;
    }

    pub fn isGlobalLayer(self: ErgoConfig, layer: u32) bool {
        return !self.isLocalLayer(layer);
    }

    /// Layers before num_dense_blocks use the dense FFN; later layers use routed experts.
    pub fn isMoeLayer(self: ErgoConfig, layer: u32) bool {
        return layer >= self.num_dense_blocks;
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

    /// head_dim^-0.5 on every layer: a global layer scales Q and K by `qkScale` instead.
    pub fn attnScale(self: ErgoConfig, layer: u32) f32 {
        _ = layer;
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
    }

    /// The bf16 qk_scale `ergo_qk_norm_nope_k` takes on a global layer (0 on a local one).
    pub fn qkScale(self: ErgoConfig, layer: u32) error{InvalidErgoConfig}!f32 {
        return if (self.isGlobalLayer(layer)) @import("ergo_round.zig").qkScale(self.global_attention_scale_f64) else 0;
    }

    pub fn validate(self: ErgoConfig) !void {
        if (self.num_experts == 0 or self.num_experts > 256) return Required.bad("num_experts");
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > 128) return Required.bad("num_hidden_layers");
        if (self.num_dense_blocks > self.num_hidden_layers) return Required.bad("num_dense_blocks");
        if (!self.moe_expert_output_rms_norm) return Required.bad("moe_expert_output_rms_norm");
        if (self.hidden_size == 0 or (self.hidden_size % 128) != 0) return error.InvalidErgoConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0 or (self.head_dim % 2) != 0) return error.InvalidErgoConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidErgoConfig;
        if (self.local_layer_period == 0 or self.sliding_window == 0) return error.InvalidErgoConfig;
        if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return error.InvalidErgoConfig;
        if (self.top_k == 0 or self.top_k > self.num_experts or self.top_k > 32) return error.InvalidErgoConfig;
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
        const model_type_value = o.get("model_type") orelse return Required.bad("model_type");
        if (model_type_value != .string) return Required.bad("model_type");
        if (!isErgoObject(o)) return error.NotErgoArchitecture;

        var cfg: ErgoConfig = .{};
        cfg.num_hidden_layers = try Required.integer(o, "num_hidden_layers", 1);
        cfg.hidden_size = try Required.integer(o, "hidden_size", 1);
        cfg.vocab_size = try Required.integer(o, "vocab_size", 1);
        cfg.max_position_embeddings = try Required.integer(o, "max_position_embeddings", 1);
        cfg.num_attention_heads = try Required.integer(o, "num_attention_heads", 1);
        cfg.num_key_value_heads = try Required.integer(o, "num_key_value_heads", 1);
        cfg.head_dim = try Required.integer(o, "head_dim", 1);
        cfg.sliding_window = try Required.integer(o, "local_attention_window", 1);
        cfg.local_layer_period = try Required.integer(o, "global_attention_every_n_layers", 1);
        cfg.rope_theta = try Required.number(o, "rope_theta");
        cfg.global_attention_scale = try Required.scale(o, "global_attention_scale");
        cfg.global_attention_scale_f64 = switch (o.get("global_attention_scale").?) { // read and checked above
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            .null => 1.0, // the published configs: no extra scale
            else => return Required.bad("global_attention_scale"),
        };
        cfg.rms_norm_eps = try Required.number(o, "rms_norm_eps");
        cfg.dense_intermediate_size = try Required.integer(o, "first_dense_intermediate_size", 1);
        cfg.num_experts = try Required.integer(o, "num_experts", 1);
        cfg.top_k = try Required.integer(o, "num_experts_per_tok", 1);
        cfg.moe_intermediate_size = try Required.integer(o, "moe_intermediate_size", 1);
        cfg.shared_intermediate_size = try Required.integer(o, "shared_intermediate_size", 1);
        cfg.routed_scaling_factor = try Required.number(o, "moe_routed_scaling_factor");
        cfg.num_dense_blocks = try Required.integer(o, "num_dense_blocks", 0);
        cfg.moe_expert_output_rms_norm = try Required.flag(o, "moe_expert_output_rms_norm");
        try Required.routing(o);
        try cfg.validate();
        return cfg;
    }

    /// BF16 KV footprint from configured local windows and full-context global layers.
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

const Required = struct {
    const fields = @import("config_fields");
    const Fault = error{ InvalidErgoConfig_model_type, InvalidErgoConfig_num_hidden_layers, InvalidErgoConfig_hidden_size, InvalidErgoConfig_vocab_size, InvalidErgoConfig_max_position_embeddings, InvalidErgoConfig_num_attention_heads, InvalidErgoConfig_num_key_value_heads, InvalidErgoConfig_head_dim, InvalidErgoConfig_local_attention_window, InvalidErgoConfig_global_attention_every_n_layers, InvalidErgoConfig_rope_theta, InvalidErgoConfig_global_attention_scale, InvalidErgoConfig_rms_norm_eps, InvalidErgoConfig_first_dense_intermediate_size, InvalidErgoConfig_num_experts, InvalidErgoConfig_num_experts_per_tok, InvalidErgoConfig_moe_intermediate_size, InvalidErgoConfig_shared_intermediate_size, InvalidErgoConfig_moe_routed_scaling_factor, InvalidErgoConfig_moe_expert_output_rms_norm, InvalidErgoConfig_num_dense_blocks, InvalidErgoConfig_moe_routing_method };
    fn bad(comptime key: []const u8) Fault {
        return @field(Fault, "InvalidErgoConfig_" ++ key);
    }
    fn integer(o: std.json.ObjectMap, comptime key: []const u8, min: i64) Fault!u32 {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        return reader.requiredInt(u32, key, .{ .min = min, .max = std.math.maxInt(u32) }) catch bad(key);
    }
    /// A present scale; the published configs write null, which is no extra scale (1.0), as mlx_tf reads it.
    fn scale(o: std.json.ObjectMap, comptime key: []const u8) Fault!f32 {
        if (o.get(key)) |v| if (v == .null) return 1.0;
        return number(o, key);
    }
    fn number(o: std.json.ObjectMap, comptime key: []const u8) Fault!f32 {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        const value = reader.requiredFloat(key) catch return bad(key);
        const narrow: f32 = @floatCast(value);
        if (!std.math.isFinite(value) or !std.math.isFinite(narrow)) return bad(key);
        if ((std.mem.eql(u8, key, "rms_norm_eps") or std.mem.eql(u8, key, "rope_theta")) and narrow <= 0) return bad(key);
        return narrow;
    }
    fn flag(o: std.json.ObjectMap, comptime key: []const u8) Fault!bool {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        const v = reader.value(key) catch return bad(key);
        return fields.flag(v, reader.at(key), &problem) catch bad(key);
    }
    fn routing(o: std.json.ObjectMap) Fault!void {
        const v = o.get("moe_routing_method") orelse return bad("moe_routing_method");
        if (v != .string or !std.mem.eql(u8, v.string, "sigmoid_topk")) return bad("moe_routing_method");
    }
};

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

/// Ergo spherical coefficients and a host residual reference with explicit BF16 storage nodes.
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
        return bf16_round.value(bf16_round.bits(x));
    }

    /// Serial FP32 residual reference; CUDA reduces its norms in a different order.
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

/// Serial FP32 router helper; CUDA requires a separate reference for warp ordering and nonfinite selection.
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
        for (0..top_k) |r| { // the reference's order and bf16 weight (ergo_round.routerWeight)
            out_weights[r] = @import("ergo_round.zig").routerWeight(probs_buf[@intCast(out_ids[r])], prob_sum, routed_scaling_factor);
        }
    }
};
