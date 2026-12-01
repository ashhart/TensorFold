//! Native Amazon-FMR/Ergo (`ErgoForCausalLM`) CUDA serving runtime, launch wrappers,
//! configuration & transpose-aware weight loading spec, and exact CPU reference math.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const tfq5 = @import("tfq5.zig");
pub const kernel_src = @import("ergo_kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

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
    /// `(l + 1) % 4 == 0` (layers 3, 7, ..., 63) is global full-causal NoPE.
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

    /// Detects whether `config.json` describes an Amazon-FMR/Ergo (`model_type == "ergo"`, `ErgoForCausalLM`) checkpoint.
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
    /// (`gate_kernel [H, E]`, `shared_up_proj [H, S]`, `shared_down_proj [S, H]`).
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
        return .{ .dtype = .bf16, .transpose_on_load = false, .role = .shared_output_norm };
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
    if (std.mem.startsWith(u8, name, "layers.0.feed_forward.up_proj") or std.mem.startsWith(u8, name, "layers.0.feed_forward.down_proj")) {
        return .{ .dtype = .bf16, .transpose_on_load = false, .role = .dense_ffn };
    }
    if ((std.mem.endsWith(u8, name, ".up") or std.mem.endsWith(u8, name, ".down")) and name.len >= 4 and (name[0] == 'e' or name[0] == 'E')) {
        return .{ .dtype = .tfq5, .transpose_on_load = false, .role = .tfq5_routed_expert };
    }
    return .{ .dtype = .bf16, .transpose_on_load = false, .role = .other };
}

/// Transposes a 2D BF16 matrix `[rows_in, cols_out]` -> `[cols_out, rows_in]` on load
/// (required for `gate_kernel`, `shared_up_proj`, and `shared_down_proj`).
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
    /// `alpha = sigmoid(s)`, `beta = sqrt(1 - alpha^2)` for `s < 1`,
    /// `beta = alpha * sqrt(2*exp(-s) + exp(-2*s))` for `s >= 1` (prevents catastrophic cancellation at large `s`).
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

/// Compiled Ergo CUDA serving module (`kernels.ergo` fatbin or PTX) and launch wrappers.
pub const ErgoKernels = struct {
    d: *const Driver,
    mod: Module,
    residual_norm: Function,
    qk_norm_rope: Function,
    qk_norm_nope: Function,
    sigmoid_topk_router: Function,
    relu2_bf16: Function,
    expert_rmsnorm_sum: Function,

    /// Loads Ergo kernels from TensorFold's embedded `kernels.ergo` fatbin.
    pub fn load(d: *const Driver) !ErgoKernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.ergo);
        errdefer mod.unload();
        return fromModule(d, mod);
    }

    /// Loads Ergo kernels from JIT-compiled PTX text (e.g. NVRTC output of `kernel_src.cuda_source`).
    pub fn loadPtx(d: *const Driver, ptx: [:0]const u8, log: []u8) !ErgoKernels {
        var mod = try Module.loadPtx(d, ptx, log);
        errdefer mod.unload();
        return fromModule(d, mod);
    }

    fn fromModule(d: *const Driver, mod: Module) !ErgoKernels {
        return .{
            .d = d,
            .mod = mod,
            .residual_norm = try mod.function("ergo_residual_norm_f32_bf16_k"),
            .qk_norm_rope = try mod.function("ergo_qk_norm_interleaved_rope_k"),
            .qk_norm_nope = try mod.function("ergo_qk_norm_nope_k"),
            .sigmoid_topk_router = try mod.function("ergo_sigmoid_topk_router_k"),
            .relu2_bf16 = try mod.function("ergo_relu2_bf16_k"),
            .expert_rmsnorm_sum = try mod.function("ergo_expert_rmsnorm_weighted_sum_bf16_k"),
        };
    }

    pub fn unload(self: *ErgoKernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    pub const ResidualNormArgs = struct {
        branch_bf16: u64,
        residual_in: u64,
        post_w: u64,
        residual_scale: u64,
        next_w: u64 = 0,
        shared_bf16: u64 = 0,
        shared_scale: u64 = 0,
        residual_out: u64,
        next_input_bf16: u64 = 0,
        num_tokens: u32,
        hidden: u32,
        branch_stride: u32 = 0,
        res_stride: u32 = 0,
        shared_stride: u32 = 0,
        next_stride: u32 = 0,
        eps: f32 = default_rms_norm_eps,
        post_w_bf16: bool = false,
        next_w_bf16: bool = false,
        shared_scale_bf16: bool = true,
    };

    /// Launches `ergo_residual_norm_f32_bf16_k` (exact fused sublayer boundary).
    pub fn residualNorm(self: *const ErgoKernels, stream: Stream, p: ResidualNormArgs) !void {
        if (p.num_tokens == 0 or p.hidden == 0) return error.InvalidErgoConfig;
        const b_stride = if (p.branch_stride != 0) p.branch_stride else p.hidden;
        const r_stride = if (p.res_stride != 0) p.res_stride else p.hidden;
        const sh_stride = if (p.shared_stride != 0) p.shared_stride else p.hidden;
        const n_stride = if (p.next_stride != 0) p.next_stride else p.hidden;
        const flags: u32 = @as(u32, @intFromBool(p.post_w_bf16)) |
            (@as(u32, @intFromBool(p.next_w_bf16)) << 1) |
            (@as(u32, @intFromBool(p.shared_scale_bf16)) << 2);
        var a: launch_.Args = .{};
        a.add(p.branch_bf16);
        a.add(p.residual_in);
        a.add(p.post_w);
        a.add(p.residual_scale);
        a.add(p.next_w);
        a.add(p.shared_bf16);
        a.add(p.shared_scale);
        a.add(p.residual_out);
        a.add(p.next_input_bf16);
        a.add(p.hidden);
        a.add(b_stride);
        a.add(r_stride);
        a.add(sh_stride);
        a.add(n_stride);
        a.add(p.eps);
        a.add(flags);
        try launch_.launch(self.residual_norm, .{ .grid = .{ .x = p.num_tokens }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Launches `ergo_qk_norm_interleaved_rope_k` for local layers (`(l + 1) % 4 != 0`).
    pub fn qkNormInterleavedRope(
        self: *const ErgoKernels,
        stream: Stream,
        q_bf16: u64,
        k_bf16: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        positions: u64,
        num_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_stride: u32,
        k_stride: u32,
        eps: f32,
        rope_theta: f32,
        q_norm_bf16: bool,
        k_norm_bf16: bool,
    ) !void {
        if (num_tokens == 0 or num_q_heads == 0 or num_kv_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(q_norm_bf16)) | (@as(u32, @intFromBool(k_norm_bf16)) << 1);
        var a: launch_.Args = .{};
        a.add(q_bf16);
        a.add(k_bf16);
        a.add(q_norm_w);
        a.add(k_norm_w);
        a.add(positions);
        a.add(num_q_heads);
        a.add(num_kv_heads);
        a.add(head_dim);
        a.add(q_stride);
        a.add(k_stride);
        a.add(eps);
        a.add(rope_theta);
        a.add(flags);
        try launch_.launch(
            self.qk_norm_rope,
            .{ .grid = .{ .x = num_q_heads + num_kv_heads, .y = num_tokens }, .block = .{ .x = 32 } },
            stream,
            &a,
        );
    }

    /// Launches `ergo_qk_norm_nope_k` for global NoPE layers (`(l + 1) % 4 == 0`).
    pub fn qkNormNope(
        self: *const ErgoKernels,
        stream: Stream,
        q_bf16: u64,
        k_bf16: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        num_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_stride: u32,
        k_stride: u32,
        eps: f32,
        q_norm_bf16: bool,
        k_norm_bf16: bool,
    ) !void {
        if (num_tokens == 0 or num_q_heads == 0 or num_kv_heads == 0 or head_dim == 0) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(q_norm_bf16)) | (@as(u32, @intFromBool(k_norm_bf16)) << 1);
        var a: launch_.Args = .{};
        a.add(q_bf16);
        a.add(k_bf16);
        a.add(q_norm_w);
        a.add(k_norm_w);
        a.add(num_q_heads);
        a.add(num_kv_heads);
        a.add(head_dim);
        a.add(q_stride);
        a.add(k_stride);
        a.add(eps);
        a.add(flags);
        try launch_.launch(
            self.qk_norm_nope,
            .{ .grid = .{ .x = num_q_heads + num_kv_heads, .y = num_tokens }, .block = .{ .x = 32 } },
            stream,
            &a,
        );
    }

    /// Launches `ergo_sigmoid_topk_router_k` (FP32 logits + sigmoid + bias top-8 selection + renorm * 2*sqrt(2)).
    pub fn sigmoidTopkRouter(
        self: *const ErgoKernels,
        stream: Stream,
        logits: u64,
        router_bias: u64,
        top_ids: u64,
        top_weights: u64,
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        logit_stride: u32,
        out_stride: u32,
        routed_scaling_factor: f32,
    ) !void {
        if (num_tokens == 0 or num_experts == 0 or top_k == 0 or top_k > 32 or logit_stride < num_experts or out_stride < top_k) {
            return error.InvalidErgoConfig;
        }
        var a: launch_.Args = .{};
        a.add(logits);
        a.add(router_bias);
        a.add(top_ids);
        a.add(top_weights);
        a.add(num_tokens);
        a.add(num_experts);
        a.add(top_k);
        a.add(logit_stride);
        a.add(out_stride);
        a.add(routed_scaling_factor);
        try launch_.launch(self.sigmoid_topk_router, .{ .grid = .{ .x = num_tokens }, .block = .{ .x = 32 } }, stream, &a);
    }

    /// Launches `ergo_relu2_bf16_k` (`bf16(relu(f32(x))^2)`) for Layer 0 dense FFN and shared expert.
    pub fn relu2Bf16(self: *const ErgoKernels, stream: Stream, x_in: u64, y_out: u64, count: u64) !void {
        if (count == 0) return;
        const blocks: u32 = @intCast(@min(@as(u64, 65535), (count + 255) / 256));
        var a: launch_.Args = .{};
        a.add(x_in);
        a.add(y_out);
        a.add(count);
        try launch_.launch(self.relu2_bf16, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Launches `ergo_expert_rmsnorm_weighted_sum_bf16_k` (standalone per-expert output RMSNorm + weighted top-k sum).
    pub fn expertRmsNormWeightedSum(
        self: *const ErgoKernels,
        stream: Stream,
        ey: u64,
        expert_norm_w: u64,
        picks: u64,
        weights: u64,
        out: u64,
        rows: u32,
        dims: u32,
        num_experts: u32,
        top_k: u32,
        pick_stride: u32,
        weight_stride: u32,
        slot_stride: u32,
        out_stride: u32,
        eps: f32,
        in_f32: bool,
        out_f32: bool,
        norm_w_bf16: bool,
    ) !void {
        if (rows == 0 or dims == 0 or num_experts == 0 or top_k == 0 or top_k > 32 or out_stride < dims) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(in_f32)) |
            (@as(u32, @intFromBool(out_f32)) << 1) |
            (@as(u32, @intFromBool(norm_w_bf16)) << 2);
        var a: launch_.Args = .{};
        a.add(ey);
        a.add(expert_norm_w);
        a.add(picks);
        a.add(weights);
        a.add(out);
        a.add(dims);
        a.add(num_experts);
        a.add(top_k);
        a.add(pick_stride);
        a.add(weight_stride);
        a.add(slot_stride);
        a.add(out_stride);
        a.add(eps);
        a.add(flags);
        try launch_.launch(self.expert_rmsnorm_sum, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Runs the complete Ergo 2-projection TFQ5 routed MoE layer (router -> optional EP remap -> TFQ5 up_relu2 + down_rmsnorm_sum).
    pub fn moeLayerTfq5(
        self: *const ErgoKernels,
        tfq5_k: *const tfq5.Kernels,
        stream: Stream,
        l: tfq5.MoeLayer,
        x: u64,
        x_stride: usize,
        router_logits: u64,
        router_bias: u64,
        expert_norm_w: u64,
        picks_global: u64,
        picks_local: u64,
        weights: u64,
        out: u64,
        out_stride: u32,
        rows: u32,
        cfg: ErgoConfig,
        in_f32: bool,
        out_f32: bool,
        norm_w_bf16: bool,
    ) !void {
        if (l.has_gate) return error.InvalidErgoConfig;
        try self.sigmoidTopkRouter(
            stream,
            router_logits,
            router_bias,
            picks_global,
            weights,
            rows,
            cfg.num_experts,
            cfg.top_k,
            cfg.num_experts,
            cfg.top_k,
            cfg.routed_scaling_factor,
        );
        const picks_for_moe: u64 = if (l.total_experts > l.experts and l.experts > 0) blk: {
            try tfq5_k.remapOwnPicks(stream, picks_global, picks_local, rows * cfg.top_k, l.first_expert, l.experts);
            break :blk picks_local;
        } else picks_global;
        try tfq5_k.moeErgo(
            stream,
            l,
            x,
            x_stride,
            expert_norm_w,
            picks_for_moe,
            cfg.top_k,
            weights,
            cfg.top_k,
            out,
            out_stride,
            rows,
            cfg.top_k,
            cfg.rms_norm_eps,
            in_f32,
            out_f32,
            norm_w_bf16,
        );
    }
};

test "CUDA Ergo: ErgoResidual exact spherical coeffs across s < 1, s = 1, and large s = 20 cancellation check" {
    const samples = [_]f32{ -20.0, -5.0, -1.0, 0.0, 0.5, 0.9999, 1.0, 1.0001, 2.0, 5.0, 10.0, 20.0, 35.0 };
    for (samples) |s| {
        const c = ErgoResidual.sphericalCoeffs(s);
        try std.testing.expect(std.math.isFinite(c.alpha) and std.math.isFinite(c.beta));
        try std.testing.expect(c.alpha >= 0.0 and c.alpha <= 1.0);
        try std.testing.expect(c.beta > 0.0 and c.beta <= 1.0);

        const s64: f64 = s;
        const a64: f64 = 1.0 / (1.0 + @exp(-s64));
        const ems64: f64 = @exp(-s64);
        const b64: f64 = if (s64 < 1.0) @sqrt(1.0 - a64 * a64) else a64 * @sqrt(2.0 * ems64 + ems64 * ems64);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(a64)), c.alpha, 1e-5);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(b64)), c.beta, 1e-5);

        const norm2: f64 = @as(f64, c.alpha) * @as(f64, c.alpha) + @as(f64, c.beta) * @as(f64, c.beta);
        try std.testing.expectApproxEqAbs(1.0, norm2, 1e-5);
    }

    // Explicit large-s cancellation regression check: s = 20.0
    const c20 = ErgoResidual.sphericalCoeffs(20.0);
    const naive_a20: f32 = 1.0 / (1.0 + @exp(@as(f32, -20.0)));
    const naive_b20: f32 = @sqrt(@max(0.0, 1.0 - naive_a20 * naive_a20));
    try std.testing.expectEqual(@as(f32, 0.0), naive_b20);
    try std.testing.expect(c20.beta > 6.4e-5 and c20.beta < 6.5e-5);

    // Continuity at the s = 1.0 branch boundary
    const c_below = ErgoResidual.sphericalCoeffs(0.999999);
    const c_at = ErgoResidual.sphericalCoeffs(1.0);
    try std.testing.expectApproxEqAbs(c_below.beta, c_at.beta, 1e-5);
}

test "CUDA Ergo: 3:1 local/global schedule, MoE layers, config JSON parsing, and KV budget" {
    const cfg: ErgoConfig = .{};
    try cfg.validate();
    try std.testing.expectEqual(@as(u32, 48), cfg.localLayerCount());
    try std.testing.expectEqual(@as(u32, 16), cfg.globalLayerCount());
    try std.testing.expectEqual(@as(u32, 10240), cfg.qkvDim());
    try std.testing.expect(!cfg.isMoeLayer(0));
    try std.testing.expect(cfg.isMoeLayer(1));
    try std.testing.expect(cfg.isMoeLayer(63));

    for (0..64) |l_usize| {
        const l: u32 = @intCast(l_usize);
        const expect_local = ((l + 1) % 4) != 0;
        try std.testing.expectEqual(expect_local, cfg.isLocalLayer(l));
        try std.testing.expectEqual(!expect_local, cfg.isGlobalLayer(l));
    }
    try std.testing.expect(cfg.isGlobalLayer(3));
    try std.testing.expect(cfg.isGlobalLayer(7));
    try std.testing.expect(cfg.isGlobalLayer(63));
    try std.testing.expect(cfg.isLocalLayer(0));
    try std.testing.expect(cfg.isLocalLayer(62));

    const kv_1m = cfg.kvCacheBytes(1048576);
    const expected_global: u64 = 16 * 1048576 * 4096;
    const expected_local: u64 = 48 * 512 * 4096;
    try std.testing.expectEqual(expected_global + expected_local, kv_1m);

    const sample_json =
        \\{
        \\  "model_type": "ergo",
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "num_hidden_layers": 64,
        \\  "hidden_size": 8192,
        \\  "vocab_size": 262144,
        \\  "max_position_embeddings": 1048576,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "sliding_window": 512,
        \\  "rope_theta": 1000000.0,
        \\  "rms_norm_eps": 1e-12,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "routed_scaling_factor": 2.8284271247461903
        \\}
    ;
    try std.testing.expect(ErgoConfig.isErgoJson(std.testing.allocator, sample_json));
    const parsed = try ErgoConfig.parseJson(std.testing.allocator, sample_json);
    try std.testing.expectEqual(@as(u32, 64), parsed.num_hidden_layers);
    try std.testing.expectEqual(@as(f32, 1e-12), parsed.rms_norm_eps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), parsed.routed_scaling_factor, 1e-6);

    try std.testing.expect(!ErgoConfig.isErgoJson(std.testing.allocator, "{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"]}"));
    try std.testing.expectError(error.NotErgoArchitecture, ErgoConfig.parseJson(std.testing.allocator, "{\"model_type\":\"ergo\",\"architectures\":[\"OtherArch\"]}"));
}

test "CUDA Ergo: sigmoid + bias top-8 routing with 2*sqrt(2) scale and unbiased probability renorm" {
    var logits: [256]f32 = @splat(-4.0);
    var bias: [256]f32 = @splat(0.0);

    for (0..8) |i| logits[i] = 1.0 + 0.1 * @as(f32, @floatFromInt(i));
    logits[42] = -0.5;
    bias[42] = 5.0;

    var ids: [8]i32 = undefined;
    var weights: [8]f32 = undefined;
    try ErgoRouter.routeTokenRef(&logits, &bias, 8, default_routed_scaling_factor_f32, &ids, &weights);

    try std.testing.expectEqual(@as(i32, 42), ids[0]);
    try std.testing.expectEqual(@as(i32, 7), ids[1]);
    try std.testing.expectEqual(@as(i32, 1), ids[7]);

    var sum_w: f64 = 0.0;
    for (weights) |w| sum_w += w;
    try std.testing.expectApproxEqAbs(default_routed_scaling_factor, sum_w, 1e-5);
    try std.testing.expect(weights[0] < weights[1]);
}

test "CUDA Ergo: transpose-aware weight loading specification and BF16 matrix transpose" {
    const gk = weightLoadSpec("layers.1.feed_forward.gate_kernel");
    try std.testing.expect(gk.transpose_on_load and gk.dtype == .bf16 and gk.role == .router_gate);

    const su = weightLoadSpec("layers.15.feed_forward.shared_up_proj");
    try std.testing.expect(su.transpose_on_load and su.dtype == .bf16 and su.role == .shared_expert_linear);

    const sd = weightLoadSpec("layers.63.feed_forward.shared_down_proj");
    try std.testing.expect(sd.transpose_on_load and sd.dtype == .bf16 and sd.role == .shared_expert_linear);

    const emb = weightLoadSpec("tok_embeddings.weight");
    try std.testing.expect(!emb.transpose_on_load and emb.dtype == .f32 and emb.role == .embedding);

    const wqkv = weightLoadSpec("layers.0.attention.wqkv.weight");
    try std.testing.expect(!wqkv.transpose_on_load and wqkv.dtype == .bf16 and wqkv.role == .attention_linear);

    const tfq_up = weightLoadSpec("e000.up");
    try std.testing.expect(!tfq_up.transpose_on_load and tfq_up.dtype == .tfq5 and tfq_up.role == .tfq5_routed_expert);

    const src = [_]u16{ 1, 2, 3, 4, 5, 6 };
    var dst: [6]u16 = undefined;
    try transposeBf16Matrix(&src, &dst, 2, 3);
    try std.testing.expectEqualSlices(u16, &[_]u16{ 1, 4, 2, 5, 3, 6 }, &dst);
}

test "CUDA Ergo: fused residualNormRefF32 with and without shared expert" {
    const branch = [_]f32{ 1.0, -2.0, 0.5, 1.5 };
    const shared = [_]f32{ -0.5, 1.0, 2.0, -1.0 };
    const res_in = [_]f32{ 0.25, 0.5, -0.75, 1.0 };
    const post_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const next_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const sh_sc = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const r_sc = [_]f32{ -1.0, 0.0, 1.0, 20.0 };
    var res_out: [4]f32 = undefined;
    var nxt_out: [4]f32 = undefined;
    var scratch: [4]f32 = undefined;

    try ErgoResidual.residualNormRefF32(&branch, &res_in, &post_w, &r_sc, &next_w, null, null, default_rms_norm_eps, &res_out, &nxt_out, &scratch);
    for (res_out) |v| try std.testing.expect(std.math.isFinite(v));
    for (nxt_out) |v| try std.testing.expect(std.math.isFinite(v));

    var res_sh: [4]f32 = undefined;
    var nxt_sh: [4]f32 = undefined;
    try ErgoResidual.residualNormRefF32(&branch, &res_in, &post_w, &r_sc, &next_w, &shared, &sh_sc, default_rms_norm_eps, &res_sh, &nxt_sh, &scratch);
    try std.testing.expect(res_sh[0] != res_out[0]);
}
