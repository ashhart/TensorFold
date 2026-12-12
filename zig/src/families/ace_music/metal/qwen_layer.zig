//! Shared Qwen3.5 decoder layer loader and runner for LM, DiT text encoders, and DiT bidirectional backbone.
const std = @import("std");
const st = @import("core").safetensors;
const Gpu = @import("gpu.zig").Gpu;
const k = @import("kernels.zig");

pub const gdn_heads: usize = 16;
pub const gdn_head_dim: usize = 128;
pub const gdn_width: usize = gdn_heads * gdn_head_dim;
pub const gdn_conv_c: usize = gdn_width * 3;
pub const attn_heads: usize = 8;
pub const attn_kv_heads: usize = 2;
pub const attn_head_dim: usize = 256;
pub const attn_rot_dim: usize = 64;
pub const attn_q_dim: usize = attn_heads * attn_head_dim;
pub const attn_kv_dim: usize = attn_kv_heads * attn_head_dim;
pub const rope_theta: f32 = 10_000_000.0;
pub const rms_eps: f32 = 1e-6;

pub const GdnWeights = struct {
    in_qkv: u64,
    in_z: u64,
    in_a: u64,
    in_b: u64,
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    out_proj: u64,
};

pub const AttnWeights = struct {
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    q_norm: u64,
    k_norm: u64,
};

pub const RefinerWeights = struct {
    key: u64,
    value: u64,
    scale: f32,
};

pub const LayerWeights = struct {
    in_norm: u64,
    post_norm: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
    mix: union(enum) { gdn: GdnWeights, attn: AttnWeights },
    refiner: ?RefinerWeights = null,
};

pub const LayerScratch = struct {
    normed: u64,
    rev_in: u64,
    qkv: u64,
    conv_out: u64,
    z_or_q: u64,
    a_or_k: u64,
    b_or_v: u64,
    qk_norm_f32: u64,
    gates_f32: u64,
    gdn_or_attn: u64,
    gated: u64,
    mixed: u64,
    gate_mlp: u64,
    up_mlp: u64,
    cap_rows: usize,
    hidden: usize,
    inter: usize,

    pub fn alloc(g: *Gpu, cap_rows: usize, hidden: usize, inter: usize) !LayerScratch {
        const bf = 2;
        return .{
            .normed = try g.alloc(cap_rows * hidden * bf),
            .rev_in = try g.alloc(cap_rows * hidden * bf),
            .qkv = try g.alloc(cap_rows * gdn_conv_c * bf),
            .conv_out = try g.alloc(cap_rows * gdn_conv_c * bf),
            .z_or_q = try g.alloc(cap_rows * attn_q_dim * 2 * bf),
            .a_or_k = try g.alloc(cap_rows * attn_kv_dim * bf),
            .b_or_v = try g.alloc(cap_rows * attn_kv_dim * bf),
            .qk_norm_f32 = try g.alloc(cap_rows * gdn_width * 2 * 4),
            .gates_f32 = try g.alloc(cap_rows * gdn_heads * 2 * 4),
            .gdn_or_attn = try g.alloc(cap_rows * gdn_width * bf),
            .gated = try g.alloc(cap_rows * attn_q_dim * bf),
            .mixed = try g.alloc(cap_rows * hidden * bf),
            .gate_mlp = try g.alloc(cap_rows * inter * bf),
            .up_mlp = try g.alloc(cap_rows * inter * bf),
            .cap_rows = cap_rows,
            .hidden = hidden,
            .inter = inter,
        };
    }
};

pub const LayerState = struct {
    kv_k: u64 = 0,
    kv_v: u64 = 0,
    conv_state: u64 = 0,
    gdn_state: u64 = 0,
    pos0: usize = 0,
    kv_len: usize = 0,
    use_state: bool = false,
    causal: bool = true,
    reverse_gdn: bool = false,
    audio_start: usize = 0,
    audio_len: usize = 0,
};

pub fn uploadTensor(g: *Gpu, file: *const st.File, name: []const u8, expect: st.DType) !u64 {
    const t = file.get(name) orelse {
        std.log.err("ace_music: missing tensor {s} in {s}", .{ name, file.path });
        return error.MissingTensor;
    };
    if (t.dtype != expect) {
        std.log.err("ace_music: dtype mismatch for {s}: got {t}, want {t}", .{ name, t.dtype, expect });
        return error.BadTensorDType;
    }
    return g.upload(t.bytes);
}

pub fn readScalarF32(file: *const st.File, name: []const u8) !f32 {
    const t = file.get(name) orelse return error.MissingTensor;
    if (t.dtype != .f32 or t.bytes.len != 4) return error.BadTensorDType;
    return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
}

pub fn loadLayer(g: *Gpu, file: *const st.File, prefix: []const u8, idx: usize, has_refiner: bool) !LayerWeights {
    var buf: [160]u8 = undefined;
    const is_attn = (idx % 4) == 3;
    const in_norm = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, idx }), .bf16);
    const post_norm = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, idx }), .bf16);
    const gate_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, idx }), .bf16);
    const up_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, idx }), .bf16);
    const down_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, idx }), .bf16);

    const mix: @FieldType(LayerWeights, "mix") = if (is_attn) .{ .attn = .{
        .q_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, idx }), .bf16),
        .k_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, idx }), .bf16),
        .v_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, idx }), .bf16),
        .o_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, idx }), .bf16),
        .q_norm = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, idx }), .bf16),
        .k_norm = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, idx }), .bf16),
    } } else .{ .gdn = .{
        .in_qkv = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, idx }), .bf16),
        .in_z = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, idx }), .bf16),
        .in_a = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, idx }), .bf16),
        .in_b = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, idx }), .bf16),
        .conv_w = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, idx }), .bf16),
        .a_log = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.A_log", .{ prefix, idx }), .bf16),
        .dt_bias = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, idx }), .bf16),
        .norm_w = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, idx }), .bf16),
        .out_proj = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, idx }), .bf16),
    } };

    const refiner: ?RefinerWeights = if (has_refiner) .{
        .key = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.refiner_key", .{ prefix, idx }), .bf16),
        .value = try uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.refiner_value", .{ prefix, idx }), .bf16),
        .scale = try readScalarF32(file, try std.fmt.bufPrint(&buf, "{s}layers.{d}.refiner_scale", .{ prefix, idx })),
    } else null;

    return .{
        .in_norm = in_norm,
        .post_norm = post_norm,
        .gate_proj = gate_proj,
        .up_proj = up_proj,
        .down_proj = down_proj,
        .mix = mix,
        .refiner = refiner,
    };
}

/// Runs one Qwen3.5 decoder layer in-place on `hidden` ([t, s.hidden] BF16).
pub fn runLayer(g: *Gpu, lw: *const LayerWeights, s: *const LayerScratch, hidden: u64, t: usize, st_cfg: LayerState) void {
    const d = s.hidden;
    k.rmsnorm(g, hidden, null, lw.in_norm, s.normed, t, d, rms_eps);
    switch (lw.mix) {
        .gdn => |w| {
            const scan_in = if (st_cfg.reverse_gdn) blk: {
                k.reverseRows(g, s.normed, s.rev_in, t, d);
                break :blk s.rev_in;
            } else s.normed;
            k.linearBf16(g, w.in_qkv, scan_in, null, s.qkv, t, gdn_conv_c, d, d, gdn_conv_c, false);
            k.linearBf16(g, w.in_z, scan_in, null, s.z_or_q, t, gdn_width, d, d, gdn_width, false);
            k.linearBf16(g, w.in_a, scan_in, null, s.a_or_k, t, gdn_heads, d, d, gdn_heads, false);
            k.linearBf16(g, w.in_b, scan_in, null, s.b_or_v, t, gdn_heads, d, d, gdn_heads, false);
            const cs = if (st_cfg.use_state) st_cfg.conv_state else g.dummy;
            const gs = if (st_cfg.use_state) st_cfg.gdn_state else g.dummy;
            k.conv1dSilu(g, s.qkv, w.conv_w, cs, s.conv_out, t, gdn_conv_c, st_cfg.use_state);
            k.gdnPrep(g, s.conv_out, s.a_or_k, s.b_or_v, w.a_log, w.dt_bias, s.qk_norm_f32, s.gates_f32, t, gdn_heads, gdn_head_dim);
            k.gdnStep(g, s.qk_norm_f32, s.conv_out, s.gates_f32, gs, s.gdn_or_attn, t, gdn_heads, gdn_head_dim, st_cfg.use_state);
            k.gatedNorm(g, s.gdn_or_attn, s.z_or_q, w.norm_w, s.gated, t, gdn_heads, gdn_head_dim, rms_eps);
            if (st_cfg.reverse_gdn) {
                k.linearBf16(g, w.out_proj, s.gated, null, s.rev_in, t, d, gdn_width, gdn_width, d, false);
                k.reverseRows(g, s.rev_in, s.mixed, t, d);
            } else {
                k.linearBf16(g, w.out_proj, s.gated, null, s.mixed, t, d, gdn_width, gdn_width, d, false);
            }
            if (lw.refiner) |rf| {
                k.ditRefiner(g, s.conv_out, rf.key, rf.value, s.mixed, st_cfg.audio_len, st_cfg.audio_start, gdn_heads, gdn_head_dim, gdn_conv_c, st_cfg.reverse_gdn, t, rf.scale);
            }
        },
        .attn => |w| {
            k.linearBf16(g, w.q_proj, s.normed, null, s.z_or_q, t, attn_q_dim * 2, d, d, attn_q_dim * 2, false);
            k.linearBf16(g, w.k_proj, s.normed, null, s.a_or_k, t, attn_kv_dim, d, d, attn_kv_dim, false);
            k.linearBf16(g, w.v_proj, s.normed, null, s.b_or_v, t, attn_kv_dim, d, d, attn_kv_dim, false);
            const k_dst = if (st_cfg.use_state) st_cfg.kv_k else s.a_or_k;
            const v_dst = if (st_cfg.use_state) st_cfg.kv_v else s.b_or_v;
            k.qkRopeGate(g, s.z_or_q, s.a_or_k, s.b_or_v, w.q_norm, w.k_norm, s.gdn_or_attn, s.gated, k_dst, v_dst, t, attn_heads, attn_kv_heads, attn_head_dim, attn_rot_dim, st_cfg.pos0, true, st_cfg.use_state, rope_theta, rms_eps);
            k.attention(g, s.gdn_or_attn, k_dst, v_dst, s.gated, s.conv_out, t, st_cfg.kv_len, st_cfg.pos0, attn_heads, attn_kv_heads, attn_head_dim, st_cfg.causal);
            k.linearBf16(g, w.o_proj, s.conv_out, null, s.mixed, t, d, attn_q_dim, attn_q_dim, d, false);
            if (lw.refiner) |rf| {
                k.ditRefiner(g, s.gdn_or_attn, rf.key, rf.value, s.mixed, st_cfg.audio_len, st_cfg.audio_start, attn_heads, attn_head_dim, attn_q_dim, false, t, rf.scale);
            }
        },
    }
    k.rmsnorm(g, hidden, s.mixed, lw.post_norm, s.normed, t, d, rms_eps);
    k.linearBf16(g, lw.gate_proj, s.normed, null, s.gate_mlp, t, s.inter, d, d, s.inter, false);
    k.linearBf16(g, lw.up_proj, s.normed, null, s.up_mlp, t, s.inter, d, d, s.inter, false);
    k.swiglu(g, s.gate_mlp, s.up_mlp, s.gate_mlp, t * s.inter);
    k.linearBf16(g, lw.down_proj, s.gate_mlp, null, hidden, t, d, s.inter, s.inter, d, true);
}
