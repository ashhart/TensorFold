//! Helpers for Day-0 Vulkan loading: RoPE tables, norm layout, VRAM upload, and per-shape pipelines.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const dm = @import("day0_model.zig");
const tuner_mod = @import("day0_tuner.zig");
const verify_mod = @import("day0_verify.zig");
const gpu = @import("gpu.zig");
const st = @import("safetensors.zig");
const Allocator = std.mem.Allocator;

pub const UploadedTensor = struct {
    ref: gpu.BufferRef,
    dtype: st.DType,
    rank: usize,
    shape: [6]usize,
};

/// Pure-Zig norm layout detector (`pre_norm`, `sandwich`, `post_only`) matching Gemma/OLMo2/Llama.
pub fn detectNormLayout(has_input: bool, has_pre_ffn: bool, has_post_ffn: bool) dm.NormLayout {
    if (has_pre_ffn and has_post_ffn) return .sandwich;
    if (!has_input and has_post_ffn) return .post_only;
    return .pre_norm;
}

/// Returns true when QK-norm spans the full `heads * head_dim` projection (e.g. OLMo2) instead of per-head.
pub fn detectQkNormFull(q_norm_len: usize, q_dim: u32, head_dim: u32) bool {
    return q_norm_len == q_dim and q_dim != head_dim;
}

/// Preserves exact FP16 storage for FP16 checkpoints instead of silently truncating to BF16.
pub fn detectCheckpointFloatDType(ac_dtype: admit.Dtype, saw_f16: bool, saw_bf16: bool) cg.FloatDType {
    if (ac_dtype == .f16) return .f16;
    if (saw_f16 and !saw_bf16) return .f16;
    return .bf16;
}

/// Fail-closed runtime support check for Day-0 Vulkan execution (never silently skips unsupported layers).
pub fn checkRuntimeSupport(ac: admit.Config, why: *[]const u8) bool {
    if (ac.moe != null) {
        why.* = "Day-0 Vulkan runtime does not yet execute sparse MoE layers";
        return false;
    }
    return true;
}

/// Computes exact FP32 RoPE inverse frequencies for default, linear, llama3, yarn, and longrope; returns mscale.
pub fn computeRopeInvFreq(ac: admit.Config, rot_dim: u32, out: []f32) f32 {
    const theta: f64 = ac.rope_theta;
    const dim_f: f64 = @floatFromInt(rot_dim);
    const r = ac.rope;
    var mscale: f32 = 1.0;

    switch (r.kind) {
        .default => computeSimpleInvFreq(ac.rope_theta, rot_dim, out),
        .linear => {
            const f: f64 = r.factor;
            for (0..out.len) |d| {
                out[d] = @floatCast(1.0 / (f * std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(d))) / dim_f)));
            }
        },
        .llama3 => {
            const factor: f64 = r.factor;
            const lo_wl: f64 = @as(f64, r.orig_max_pos) / @as(f64, r.low_freq);
            const hi_wl: f64 = @as(f64, r.orig_max_pos) / @as(f64, r.high_freq);
            for (0..out.len) |d| {
                var inv = 1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(d))) / dim_f);
                const wl = (2.0 * std.math.pi) / inv;
                if (wl > lo_wl) {
                    inv /= factor;
                } else if (wl > hi_wl) {
                    const sm = (@as(f64, r.orig_max_pos) / wl - r.low_freq) / (r.high_freq - r.low_freq);
                    inv = (1.0 - sm) * (inv / factor) + sm * inv;
                }
                out[d] = @floatCast(inv);
            }
        },
        .yarn => {
            const factor: f64 = r.factor;
            const orig: f64 = r.orig_max_pos;
            const low = @max(@floor(dim_f * @log(orig / (@as(f64, r.beta_fast) * 2.0 * std.math.pi)) / (2.0 * @log(theta))), 0.0);
            var high = @min(@ceil(dim_f * @log(orig / (@as(f64, r.beta_slow) * 2.0 * std.math.pi)) / (2.0 * @log(theta))), dim_f - 1.0);
            if (low == high) high += 0.001;
            for (0..out.len) |d| {
                const df: f64 = @floatFromInt(d);
                const pos_freq: f32 = @floatCast(std.math.pow(f64, theta, 2.0 * df / dim_f));
                const extra: f32 = 1.0 / pos_freq;
                const inter: f32 = 1.0 / (@as(f32, @floatCast(factor)) * pos_freq);
                const ef: f32 = 1.0 - @as(f32, @floatCast(std.math.clamp((df - low) / (high - low), 0.0, 1.0)));
                out[d] = inter * (1.0 - ef) + extra * ef;
            }
            if (r.attention_factor > 0.0) {
                mscale = r.attention_factor;
            } else if (factor > 1.0) {
                const m1 = 0.1 * @as(f64, r.mscale) * @log(factor) + 1.0;
                const m2 = if (r.mscale_all_dim > 0.0) (0.1 * @as(f64, r.mscale_all_dim) * @log(factor) + 1.0) else 1.0;
                mscale = @floatCast(m1 / m2);
            }
        },
        .longrope => {
            const use_long = @as(f32, @floatFromInt(ac.max_pos)) > r.orig_max_pos;
            const factors = (if (use_long) r.long_factor else r.short_factor) orelse r.long_factor orelse r.short_factor.?;
            for (0..out.len) |d| {
                const base = 1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(d))) / dim_f);
                out[d] = @floatCast(base / @as(f64, factors[d]));
            }
            const scale_ratio = @as(f64, @floatFromInt(ac.max_pos)) / @as(f64, r.orig_max_pos);
            if (scale_ratio > 1.0) {
                mscale = @floatCast(@sqrt(1.0 + @log(scale_ratio) / @log(@as(f64, r.orig_max_pos))));
            }
        },
    }
    return mscale;
}

pub fn computeSimpleInvFreq(theta_f32: f32, rot_dim: u32, out: []f32) void {
    const theta: f64 = theta_f32;
    const dim_f: f64 = @floatFromInt(rot_dim);
    for (0..out.len) |d| {
        out[d] = @floatCast(1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(d))) / dim_f));
    }
}

fn registerLinearSpec(
    a: Allocator,
    ctx: *gpu.Context,
    p: *dm.Day0Pipelines,
    dtype: cg.FloatDType,
    lw: dm.LinearWeight,
    k_dim: u32,
    n_dim: u32,
    caps: cg.SubgroupCaps,
    tuner: *tuner_mod.Day0Tuner,
) !void {
    switch (lw) {
        .dense => {
            if (p.findDenseTarget(k_dim, n_dim) != null) return;
            if (p.linear_count >= dm.max_linear_specs) return;
            const key: cg.KernelKey = .{ .kind = .day0_gemv, .k = k_dim, .n = n_dim, .dtype = dtype };
            const ti = tuner.registerTarget(key, try buildAndCompile(a, ctx, key, caps, "day0_gemv")) orelse return;
            p.linear_specs[p.linear_count] = .{ .is_quant = false, .k = k_dim, .n = n_dim, .target_idx = ti };
            p.linear_count += 1;
        },
        .quant => |q| {
            if (p.findQuantTarget(q.format, q.bits, q.group, k_dim, n_dim) != null) return;
            if (p.linear_count >= dm.max_linear_specs) return error.UnsupportedDay0Model;
            const key: cg.KernelKey = .{
                .kind = .day0_qmv,
                .k = k_dim,
                .n = n_dim,
                .dtype = dtype,
                .quant_fmt = q.format,
                .bits = q.bits,
                .group = q.group,
            };
            const ti = tuner.registerTarget(key, try buildAndCompile(a, ctx, key, caps, "day0_qmv")) orelse return error.UnsupportedDay0Model;
            p.linear_specs[p.linear_count] = .{
                .is_quant = true,
                .format = q.format,
                .bits = q.bits,
                .group = q.group,
                .k = k_dim,
                .n = n_dim,
                .target_idx = ti,
            };
            p.linear_count += 1;
        },
    }
}

pub fn compileBasePipelines(
    a: Allocator,
    ctx: *gpu.Context,
    cfg: dm.Day0Config,
    layers: []const dm.LayerWeights,
    lm_head: dm.LinearWeight,
    caps: cg.SubgroupCaps,
    tuner: *tuner_mod.Day0Tuner,
) !dm.Day0Pipelines {
    var p = dm.Day0Pipelines{};
    errdefer p.deinit(ctx);
    p.embed = try buildAndCompile(a, ctx, .{ .kind = .day0_embed, .k = cfg.hidden, .dtype = cfg.dtype, .embed_rms_norm = cfg.embed_rms_norm }, caps, "day0_embed");
    p.act_mul = try buildAndCompile(a, ctx, .{ .kind = .day0_act_mul, .k = cfg.intermediate, .dtype = cfg.dtype, .act = cfg.act }, caps, "day0_act_mul");
    p.rope_kv = try buildAndCompile(a, ctx, .{ .kind = .day0_rope_kv, .k = cfg.head_dim, .n = cfg.heads + cfg.kv_heads, .dtype = cfg.dtype, .weightless_qk_norm = cfg.weightless_qk_norm }, caps, "day0_rope_kv");
    p.logit_post = try buildAndCompile(a, ctx, .{ .kind = .day0_logit_post, .k = cfg.vocab, .dtype = cfg.dtype }, caps, "day0_logit_post");
    p.argmax = try buildAndCompile(a, ctx, .{ .kind = .day0_argmax, .k = cfg.vocab, .dtype = cfg.dtype }, caps, "day0_argmax");

    const scalar_key: cg.KernelKey = .{ .kind = .day0_gemv, .k = cfg.hidden, .n = cfg.hidden, .dtype = cfg.dtype };
    var scalar_g = cg.baselineGenome(scalar_key, caps);
    scalar_g.vec4_loads = false;
    const scalar_words = try cg.synthesize(a, scalar_key, scalar_g, caps);
    defer a.free(scalar_words);
    p.gemv_scalar_fallback = try cg.createPipelineForGenome(ctx, scalar_words, "day0_gemv_s", scalar_g);

    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    try registerLinearSpec(a, ctx, &p, cfg.dtype, lm_head, cfg.hidden, cfg.vocab, caps, tuner);
    for (layers) |lw| {
        if (lw.q_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, q_dim, caps, tuner);
        if (lw.k_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, kv_dim, caps, tuner);
        if (lw.v_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, kv_dim, caps, tuner);
        if (lw.o_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, q_dim, cfg.hidden, caps, tuner);
        if (lw.attn_gate_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, if (lw.attn_gate_per_head) cfg.heads else q_dim, caps, tuner);
        if (lw.gate_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, cfg.intermediate, caps, tuner);
        if (lw.up_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.hidden, cfg.intermediate, caps, tuner);
        if (lw.down_w) |w| try registerLinearSpec(a, ctx, &p, cfg.dtype, w, cfg.intermediate, cfg.hidden, caps, tuner);
        if (lw.linear_attn) |la_w| {
            const la = cfg.linear_attn.?;
            const qkv_d = 2 * la.key_heads * la.key_dim + la.val_heads * la.val_dim;
            const dv_d = la.val_heads * la.val_dim;
            try registerLinearSpec(a, ctx, &p, cfg.dtype, la_w.in_proj_qkv, cfg.hidden, qkv_d, caps, tuner);
            try registerLinearSpec(a, ctx, &p, cfg.dtype, la_w.in_proj_z, cfg.hidden, dv_d, caps, tuner);
            try registerLinearSpec(a, ctx, &p, cfg.dtype, la_w.in_proj_a, cfg.hidden, la.val_heads, caps, tuner);
            try registerLinearSpec(a, ctx, &p, cfg.dtype, la_w.in_proj_b, cfg.hidden, la.val_heads, caps, tuner);
            try registerLinearSpec(a, ctx, &p, cfg.dtype, la_w.out_proj, dv_d, cfg.hidden, caps, tuner);
        }
    }

    const norm_k: cg.KernelKey = .{ .kind = .day0_add_norm, .k = cfg.hidden, .n = 1, .dtype = cfg.dtype, .norm_add_one = cfg.norm_add_one, .is_layernorm = cfg.is_layernorm };
    p.t_add_norm = tuner.registerTarget(norm_k, try buildAndCompile(a, ctx, norm_k, caps, "day0_add_norm"));
    if (cfg.final_norm_plain and cfg.norm_add_one) {
        const fn_k: cg.KernelKey = .{ .kind = .day0_add_norm, .k = cfg.hidden, .n = 1, .dtype = cfg.dtype, .norm_add_one = false, .is_layernorm = cfg.is_layernorm };
        p.final_norm_plain = try buildAndCompile(a, ctx, fn_k, caps, "day0_final_norm");
    }

    const attn_k: cg.KernelKey = .{ .kind = .day0_attn, .k = cfg.head_dim, .n = cfg.heads, .dtype = cfg.dtype };
    p.t_attn = tuner.registerTarget(attn_k, try buildAndCompile(a, ctx, attn_k, caps, "day0_attn"));

    const pf_k: cg.KernelKey = .{ .kind = .day0_prefill, .k = cfg.head_dim, .n = cfg.heads, .dtype = cfg.dtype };
    p.t_prefill = tuner.registerTarget(pf_k, try buildAndCompile(a, ctx, pf_k, caps, "day0_prefill"));

    if (cfg.linear_layers > 0) {
        p.gdn_conv = try buildAndCompile(a, ctx, .{ .kind = .day0_deltanet, .k = cfg.hidden, .n = 1, .dtype = cfg.dtype, .deltanet_stage = 0 }, caps, "day0_gdn_conv");
        p.gdn_step = try buildAndCompile(a, ctx, .{ .kind = .day0_deltanet, .k = cfg.head_dim, .n = 1, .dtype = cfg.dtype, .deltanet_stage = 1 }, caps, "day0_gdn_step");
        p.gdn_norm_gate = try buildAndCompile(a, ctx, .{ .kind = .day0_deltanet, .k = cfg.head_dim, .n = 1, .dtype = cfg.dtype, .deltanet_stage = 2 }, caps, "day0_gdn_ng");
    }
    return p;
}

fn buildAndCompile(a: Allocator, ctx: *gpu.Context, key: cg.KernelKey, caps: cg.SubgroupCaps, name: []const u8) !gpu.Pipeline {
    const g = cg.baselineGenome(key, caps);
    const words = try cg.synthesize(a, key, g, caps);
    defer a.free(words);
    return cg.createPipelineForGenome(ctx, words, name, g);
}

pub fn configFromAdmit(c: admit.Config) dm.Day0Config {
    var attn_layers: u32 = 0;
    var linear_layers: u32 = 0;
    for (0..c.layers) |i| {
        if (c.layerKind(i) == .linear_attention) linear_layers += 1 else attn_layers += 1;
    }
    const fdt: cg.FloatDType = if (c.dtype == .f16) .f16 else .bf16;
    var out = dm.Day0Config{
        .hidden = c.hidden,
        .intermediate = c.intermediate,
        .moe_intermediate = if (c.moe) |e| e.width else 0,
        .shared_intermediate = if (c.moe) |e| e.shared_width else 0,
        .layers = c.layers,
        .attn_layers = attn_layers,
        .linear_layers = linear_layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .rot_dim = c.rotDim(),
        .vocab = c.vocab,
        .max_pos = c.max_pos,
        .eps = c.eps,
        .post_norm_eps = c.post_norm_eps,
        .act = c.act,
        .dtype = fdt,
        .kv_dtype = fdt,
        .rope_theta = c.rope_theta,
        .tie_embeddings = c.tie_embeddings,
        .norm_add_one = c.norm_add_one,
        .final_norm_plain = c.final_norm_plain,
        .embed_rms_norm = c.embed_rms_norm,
        .weightless_qk_norm = c.weightless_qk_norm,
        .is_layernorm = c.is_layernorm,
        .scale_embeddings = c.scale_embeddings,
        .residual_scale = c.residual_scale,
        .attn_scale = c.attn_scale,
        .qk_scale_factor = c.qk_scale_factor,
        .output_multiplier = c.output_multiplier,
        .attn_logit_softcapping = c.attn_logit_softcapping,
        .final_logit_softcapping = c.final_logit_softcapping,
        .logits_scaling = c.logits_scaling,
        .sliding_window = c.sliding_window,
        .attn_output_gate = c.attn_output_gate,
        .linear_attn = c.linear_attn,
        .quant_format = if (c.quant) |q| q.format else .none,
        .quant_bits = if (c.quant) |q| q.bits else 16,
        .quant_group = if (c.quant) |q| q.group else 64,
        .eos_ids = c.eos_ids,
        .eos_count = c.eos_count,
    };
    const mlen = @min(c.model_type.len, out.model_type.len);
    @memcpy(out.model_type[0..mlen], c.model_type[0..mlen]);
    out.model_type_len = mlen;
    return out;
}

pub fn wantsF32(canon: []const u8) bool {
    return std.mem.endsWith(u8, canon, ".linear_attn.A_log") or std.mem.endsWith(u8, canon, ".linear_attn.dt_bias");
}

pub fn convertedBytes(t: st.Tensor, keep_f32: bool) usize {
    if (t.dtype == .u32) return t.bytes.len;
    const numel = t.elemCount();
    return numel * (if (keep_f32) @as(usize, 4) else @as(usize, 2));
}

/// Converts/preserves tensor bytes into exact F32, BF16, or FP16 storage without truncating FP16 to BF16.
pub fn copyTensorBytes(dst: []u8, src: []const u8, src_dtype: st.DType, keep_f32: bool, target_dtype: cg.FloatDType) void {
    const exact_match = src_dtype == .u32 or (src_dtype == .f32 and keep_f32) or
        (!keep_f32 and ((src_dtype == .bf16 and target_dtype == .bf16) or (src_dtype == .f16 and target_dtype == .f16)));
    if (exact_match) {
        @memcpy(dst, src);
        return;
    }
    if (keep_f32) {
        const n = dst.len / 4;
        for (0..n) |i| {
            const v: f32 = switch (src_dtype) {
                .bf16 => verify_mod.bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)),
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)))),
                else => 0.0,
            };
            std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(v), .little);
        }
        return;
    }
    const n = dst.len / 2;
    for (0..n) |i| {
        const v: f32 = switch (src_dtype) {
            .bf16 => verify_mod.bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)))),
            .f32 => @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little)),
            else => 0.0,
        };
        const bits: u16 = switch (target_dtype) {
            .bf16 => verify_mod.f32ToBf16(v),
            .f16 => @bitCast(@as(f16, @floatCast(v))),
        };
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], bits, .little);
    }
}

/// Uploads converted tensor bytes to `DEVICE_LOCAL_BIT` VRAM (direct map on UMA/ReBAR, staging copy on discrete).
pub fn uploadTensor(
    a: Allocator,
    ctx: *gpu.Context,
    dst: gpu.Buffer,
    ten: st.Tensor,
    dst_len: usize,
    keep_f32: bool,
    target_dtype: cg.FloatDType,
) !void {
    if (dst.ptr) |p| {
        copyTensorBytes(p[0..dst_len], ten.bytes, ten.dtype, keep_f32, target_dtype);
        ctx.flushMapped(dst, 0, dst_len);
        return;
    }
    const exact_match = ten.dtype == .u32 or (ten.dtype == .f32 and keep_f32) or
        (!keep_f32 and ((ten.dtype == .bf16 and target_dtype == .bf16) or (ten.dtype == .f16 and target_dtype == .f16)));
    if (exact_match) {
        try ctx.upload(dst, 0, ten.bytes[0..dst_len]);
        return;
    }
    const tmp = try a.alloc(u8, dst_len);
    defer a.free(tmp);
    copyTensorBytes(tmp, ten.bytes, ten.dtype, keep_f32, target_dtype);
    try ctx.upload(dst, 0, tmp);
}

pub fn hasLayerKey(refs: *const std.StringHashMapUnmanaged(UploadedTensor), layer: usize, suffix: []const u8) bool {
    var buf: [160]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ layer, suffix }) catch return false;
    return refs.contains(key);
}

pub fn getInfo(refs: *const std.StringHashMapUnmanaged(UploadedTensor), buf: *[160]u8, i: usize, suffix: []const u8) ?UploadedTensor {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ i, suffix }) catch return null;
    return refs.get(key);
}

pub fn getRef(refs: *const std.StringHashMapUnmanaged(UploadedTensor), buf: *[160]u8, i: usize, suffix: []const u8) ?gpu.BufferRef {
    return if (getInfo(refs, buf, i, suffix)) |ti| ti.ref else null;
}

pub fn resolveLinear(refs: *const std.StringHashMapUnmanaged(UploadedTensor), base: []const u8, k_dim: u32, def_bits: u8, def_group: u16) ?dm.LinearWeight {
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    var b3: [192]u8 = undefined;
    const wk = std.fmt.bufPrint(&b1, "{s}.weight", .{base}) catch return null;
    const wi = refs.get(wk) orelse return null;
    if (wi.dtype != .u32) return .{ .dense = wi.ref };
    const sk = std.fmt.bufPrint(&b2, "{s}.scales", .{base}) catch return null;
    const bk = std.fmt.bufPrint(&b3, "{s}.biases", .{base}) catch return null;
    const si = refs.get(sk) orelse return null;
    const bi = refs.get(bk) orelse return null;
    const w_cols = if (wi.rank >= 2) wi.shape[wi.rank - 1] else 0;
    const s_cols = if (si.rank >= 2) si.shape[si.rank - 1] else 0;
    const bits: u8 = if (k_dim > 0 and w_cols > 0) @intCast((w_cols * 32) / k_dim) else def_bits;
    const grp: u16 = if (k_dim > 0 and s_cols > 0) @intCast(k_dim / s_cols) else def_group;
    return .{ .quant = .{ .w = wi.ref, .scales = si.ref, .biases = bi.ref, .format = .mlx_affine, .bits = bits, .group = grp } };
}

pub fn getLayerLinear(refs: *const std.StringHashMapUnmanaged(UploadedTensor), buf: *[160]u8, i: usize, suffix: []const u8, k_dim: u32, bits: u8, grp: u16) ?dm.LinearWeight {
    const base = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ i, suffix }) catch return null;
    return resolveLinear(refs, base, k_dim, bits, grp);
}

pub fn sliceLinearRows(w: dm.LinearWeight, k_dim: u32, start_row: usize) dm.LinearWeight {
    return switch (w) {
        .dense => |ref| .{ .dense = ref.at(start_row * k_dim * 2) },
        .quant => |q| blk: {
            const nw = (@as(usize, k_dim) * q.bits) / 32;
            const ng = @as(usize, k_dim) / q.group;
            break :blk .{ .quant = .{
                .w = q.w.at(start_row * nw * 4),
                .scales = q.scales.at(start_row * ng * 2),
                .biases = q.biases.at(start_row * ng * 2),
                .format = q.format,
                .bits = q.bits,
                .group = q.group,
            } };
        },
    };
}

/// Wires per-layer weights from uploaded refs, failing closed on unsupported fused output-gate layouts.
pub fn wireLayers(
    a: Allocator,
    ac: admit.Config,
    cfg: *dm.Day0Config,
    refs: *const std.StringHashMapUnmanaged(UploadedTensor),
    why: *[]const u8,
) ![]dm.LayerWeights {
    const layers = try a.alloc(dm.LayerWeights, cfg.layers);
    errdefer a.free(layers);
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const eb = cfg.dtype.elemBytes();
    var kv_idx: u32 = 0;
    var lin_idx: u32 = 0;
    var kbuf: [160]u8 = undefined;

    for (0..cfg.layers) |i| {
        const lkind = ac.layerKind(i);
        const in_norm = getRef(refs, &kbuf, i, "input_layernorm.weight");
        const post_norm = getRef(refs, &kbuf, i, "post_attention_layernorm.weight") orelse return error.MissingDay0Weight;
        if (cfg.norm_layout != .post_only and in_norm == null) return error.MissingDay0Weight;
        var lw: dm.LayerWeights = .{
            .kind = lkind,
            .no_rope = ac.isNoRope(i),
            .in_norm = in_norm,
            .in_norm_b = getRef(refs, &kbuf, i, "input_layernorm.bias"),
            .post_norm = post_norm,
            .post_norm_b = getRef(refs, &kbuf, i, "post_attention_layernorm.bias"),
            .pre_ffn_norm = getRef(refs, &kbuf, i, "pre_feedforward_layernorm.weight"),
            .pre_ffn_norm_b = getRef(refs, &kbuf, i, "pre_feedforward_layernorm.bias"),
            .post_ffn_norm = getRef(refs, &kbuf, i, "post_feedforward_layernorm.weight"),
            .post_ffn_norm_b = getRef(refs, &kbuf, i, "post_feedforward_layernorm.bias"),
        };
        if (lkind == .linear_attention) {
            const la = ac.linear_attn orelse return error.UnsupportedDay0Model;
            const dv_tot = la.val_heads * la.val_dim;
            lw.linear_slot = lin_idx;
            lin_idx += 1;
            const in_a = getLayerLinear(refs, &kbuf, i, "linear_attn.in_proj_a", cfg.hidden, cfg.quant_bits, cfg.quant_group);
            const in_b = getLayerLinear(refs, &kbuf, i, "linear_attn.in_proj_b", cfg.hidden, cfg.quant_bits, cfg.quant_group);
            const in_ba = getLayerLinear(refs, &kbuf, i, "linear_attn.in_proj_ba", cfg.hidden, cfg.quant_bits, cfg.quant_group);
            const a_w = in_a orelse (if (in_ba) |ba| sliceLinearRows(ba, cfg.hidden, 0) else return error.MissingDay0Weight);
            const b_w = in_b orelse (if (in_ba) |ba| sliceLinearRows(ba, cfg.hidden, la.val_heads) else return error.MissingDay0Weight);
            lw.linear_attn = .{
                .in_proj_qkv = getLayerLinear(refs, &kbuf, i, "linear_attn.in_proj_qkv", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .in_proj_z = getLayerLinear(refs, &kbuf, i, "linear_attn.in_proj_z", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .in_proj_a = a_w,
                .in_proj_b = b_w,
                .out_proj = getLayerLinear(refs, &kbuf, i, "linear_attn.out_proj", dv_tot, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .conv_w = getRef(refs, &kbuf, i, "linear_attn.conv1d.weight") orelse return error.MissingDay0Weight,
                .conv_b = getRef(refs, &kbuf, i, "linear_attn.conv1d.bias"),
                .a_log = getRef(refs, &kbuf, i, "linear_attn.A_log") orelse return error.MissingDay0Weight,
                .dt_bias = getRef(refs, &kbuf, i, "linear_attn.dt_bias") orelse return error.MissingDay0Weight,
                .norm_w = getRef(refs, &kbuf, i, "linear_attn.norm.weight") orelse return error.MissingDay0Weight,
            };
        } else {
            lw.kv_slot = kv_idx;
            kv_idx += 1;
            if (getLayerLinear(refs, &kbuf, i, "self_attn.q_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |qw| {
                if (getInfo(refs, &kbuf, i, "self_attn.q_proj.weight")) |qi| {
                    if (qi.shape[0] == 2 * q_dim) {
                        why.* = "Day-0 Vulkan runtime does not yet execute fused doubled q_proj output gate";
                        return error.UnsupportedDay0Model;
                    }
                }
                lw.q_w = qw;
                lw.k_w = getLayerLinear(refs, &kbuf, i, "self_attn.k_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                lw.v_w = getLayerLinear(refs, &kbuf, i, "self_attn.v_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                lw.q_b = getRef(refs, &kbuf, i, "self_attn.q_proj.bias");
                lw.k_b = getRef(refs, &kbuf, i, "self_attn.k_proj.bias");
                lw.v_b = getRef(refs, &kbuf, i, "self_attn.v_proj.bias");
            } else if (getLayerLinear(refs, &kbuf, i, "self_attn.qkv_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |qkv| {
                if (getInfo(refs, &kbuf, i, "self_attn.qkv_proj.weight")) |qi| {
                    if (qi.shape[0] == 2 * q_dim + 2 * kv_dim) {
                        why.* = "Day-0 Vulkan runtime does not yet execute fused doubled qkv_proj output gate";
                        return error.UnsupportedDay0Model;
                    }
                }
                lw.q_w = sliceLinearRows(qkv, cfg.hidden, 0);
                lw.k_w = sliceLinearRows(qkv, cfg.hidden, q_dim);
                lw.v_w = sliceLinearRows(qkv, cfg.hidden, q_dim + kv_dim);
                if (getRef(refs, &kbuf, i, "self_attn.qkv_proj.bias")) |qb| {
                    lw.q_b = qb.at(0);
                    lw.k_b = qb.at(@as(usize, q_dim) * eb);
                    lw.v_b = qb.at(@as(usize, q_dim + kv_dim) * eb);
                }
            } else return error.MissingDay0Weight;

            lw.o_w = getLayerLinear(refs, &kbuf, i, "self_attn.o_proj", q_dim, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
            lw.o_b = getRef(refs, &kbuf, i, "self_attn.o_proj.bias");

            if (getLayerLinear(refs, &kbuf, i, "self_attn.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |gw| {
                lw.attn_gate_w = gw;
                lw.attn_gate_b = getRef(refs, &kbuf, i, "self_attn.gate_proj.bias");
                if (getInfo(refs, &kbuf, i, "self_attn.gate_proj.weight")) |gi| {
                    lw.attn_gate_per_head = (gi.shape[0] == cfg.heads and cfg.heads != q_dim);
                }
                cfg.has_separate_attn_gate = true;
                cfg.attn_output_gate = true;
            }
            const qn_info = getInfo(refs, &kbuf, i, "self_attn.q_norm.weight") orelse getInfo(refs, &kbuf, i, "self_attn.q_layernorm.weight");
            const kn_info = getInfo(refs, &kbuf, i, "self_attn.k_norm.weight") orelse getInfo(refs, &kbuf, i, "self_attn.k_layernorm.weight");
            if (qn_info) |qi| {
                lw.q_norm = qi.ref;
                if (detectQkNormFull(qi.shape[0], q_dim, cfg.head_dim)) cfg.q_norm_full = true;
            }
            if (kn_info) |ki| lw.k_norm = ki.ref;
            if (lw.q_norm != null and lw.k_norm != null) cfg.has_qk_norm = true;
        }
        if (getLayerLinear(refs, &kbuf, i, "mlp.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |mg| {
            lw.gate_w = mg;
            lw.up_w = getLayerLinear(refs, &kbuf, i, "mlp.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group);
            lw.gate_b = getRef(refs, &kbuf, i, "mlp.gate_proj.bias");
            lw.up_b = getRef(refs, &kbuf, i, "mlp.up_proj.bias");
        } else if (getLayerLinear(refs, &kbuf, i, "mlp.gate_up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |mgu| {
            lw.gate_w = sliceLinearRows(mgu, cfg.hidden, 0);
            lw.up_w = sliceLinearRows(mgu, cfg.hidden, cfg.intermediate);
            if (getRef(refs, &kbuf, i, "mlp.gate_up_proj.bias")) |gb| {
                lw.gate_b = gb.at(0);
                lw.up_b = gb.at(@as(usize, cfg.intermediate) * eb);
            }
        }
        lw.down_w = getLayerLinear(refs, &kbuf, i, "mlp.down_proj", cfg.intermediate, cfg.quant_bits, cfg.quant_group);
        lw.down_b = getRef(refs, &kbuf, i, "mlp.down_proj.bias");
        layers[i] = lw;
    }
    return layers;
}
