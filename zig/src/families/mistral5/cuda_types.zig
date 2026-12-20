//! Mistral 5 CUDA kernel handles, EXL3/MXFP4 layer descriptors, MTP3 weights, and FP32/min_p sampler.
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const mtp_mod = @import("mtp.zig");
const cuda_api = @import("cuda_api.zig");
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;

pub const Fp8Linear = struct {
    w: CUdeviceptr = 0,
    scale: CUdeviceptr = 0,
    exl3_trellis: CUdeviceptr = 0,
    exl3_suh: CUdeviceptr = 0,
    exl3_svh: CUdeviceptr = 0,
    exl3_k2: u8 = 0,
};

pub const Exl3RotInArgs = extern struct {
    x: CUdeviceptr,
    suh: CUdeviceptr,
    xh: CUdeviceptr,
    x_dtype: i32,
    m: i32,
    k: i32,
};

pub const Exl3LinearArgs = extern struct {
    xh: CUdeviceptr,
    t: CUdeviceptr,
    stride_k: i64,
    stride_nb: i64,
    svh: CUdeviceptr,
    bias: CUdeviceptr,
    y: CUdeviceptr,
    z: CUdeviceptr,
    counters: CUdeviceptr,
    y_dtype: i32,
    n: i32,
    sk: i32,
    m: i32,
    k: i32,
};

pub const Exl3ExpertTable = struct {
    w1_trellis_ptrs: CUdeviceptr = 0,
    w1_k2: CUdeviceptr = 0,
    w1_suh: CUdeviceptr = 0,
    w1_svh: CUdeviceptr = 0,
    w2_trellis_ptrs: CUdeviceptr = 0,
    w2_k2: CUdeviceptr = 0,
    w2_suh: CUdeviceptr = 0,
    w2_svh: CUdeviceptr = 0,
    codebook: i32 = 2,
    host_w1_ptrs: []u64 = &.{},
    host_w1_k2: []i32 = &.{},
    host_w2_ptrs: []u64 = &.{},
    host_w2_k2: []i32 = &.{},
};

pub const Kernels = struct {
    mod: cuda_api.CUmodule,
    embed_init_indirect: CUfunction,
    embed_init_rows: CUfunction,
    embed_init_q8_indirect: CUfunction,
    embed_lookup_q8: CUfunction,
    wide_read_rms_norm: CUfunction,
    wide_write: CUfunction,
    rms_norm: CUfunction,
    layer_norm: CUfunction,
    clamped_relu2: CUfunction,
    concat2_bf16: CUfunction,
    gdp_conv1d_silu: CUfunction,
    gdp_conv1d_silu_rows: CUfunction,
    gdp_log_decay: CUfunction,
    gdp_decode: CUfunction,
    gdp_prefill_chunk: CUfunction,
    gdp_rollback: CUfunction,
    gdp_gated_rms_norm: CUfunction,
    quantize_bf16_to_fp8: CUfunction,
    fp8_gemv: CUfunction,
    fp8_gemv_f32out: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_f32out: CUfunction,
    router_topk: CUfunction,
    mxfp4_moe_w1_relu2: CUfunction,
    mxfp4_moe_w2_accum: CUfunction,
    exl3_moe_rot_in: ?CUfunction = null,
    exl3_moe_w1_relu2: ?CUfunction = null,
    exl3_moe_w2_accum: ?CUfunction = null,
    exl3_rot_in: ?CUfunction = null,
    exl3_linear_fns: [17]?CUfunction = @splat(null),
    kv_write_fp8_indirect: CUfunction,
    kv_write_fp8_rows: CUfunction,
    dsa_indexer_topk: CUfunction,
    sparse_mqa_decode_fp8_indirect: CUfunction,
    sparse_mqa_prefill_fp8_rows: CUfunction,
    add_bf16: CUfunction,
    argmax_f32: CUfunction,
    argmax_bf16: CUfunction,

    pub fn load(c: *const Cuda, cubin: []const u8) !Kernels {
        const mod = try c.loadModule(cubin);
        return .{
            .mod = mod,
            .embed_init_indirect = try c.getFn(mod, "tf_ml5_embed_init_indirect"),
            .embed_init_rows = try c.getFn(mod, "tf_ml5_embed_init_rows"),
            .embed_init_q8_indirect = try c.getFn(mod, "tf_ml5_embed_init_q8_indirect"),
            .embed_lookup_q8 = try c.getFn(mod, "tf_ml5_embed_lookup_q8"),
            .wide_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_rms_norm"),
            .wide_write = try c.getFn(mod, "tf_ml5_wide_write"),
            .rms_norm = try c.getFn(mod, "tf_ml5_rms_norm"),
            .layer_norm = try c.getFn(mod, "tf_ml5_layer_norm"),
            .clamped_relu2 = try c.getFn(mod, "tf_ml5_clamped_relu2"),
            .concat2_bf16 = try c.getFn(mod, "tf_ml5_concat2_bf16"),
            .gdp_conv1d_silu = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu"),
            .gdp_conv1d_silu_rows = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu_rows"),
            .gdp_log_decay = try c.getFn(mod, "tf_ml5_gdp_log_decay"),
            .gdp_decode = try c.getFn(mod, "tf_ml5_gdp_decode"),
            .gdp_prefill_chunk = try c.getFn(mod, "tf_ml5_gdp_prefill_chunk"),
            .gdp_rollback = try c.getFn(mod, "tf_ml5_gdp_rollback"),
            .gdp_gated_rms_norm = try c.getFn(mod, "tf_ml5_gdp_gated_rms_norm"),
            .quantize_bf16_to_fp8 = try c.getFn(mod, "tf_ml5_quantize_bf16_to_fp8"),
            .fp8_gemv = try c.getFn(mod, "tf_ml5_fp8_gemv"),
            .fp8_gemv_f32out = try c.getFn(mod, "tf_ml5_fp8_gemv_f32out"),
            .bf16_gemv = try c.getFn(mod, "tf_ml5_bf16_gemv"),
            .bf16_gemv_f32out = try c.getFn(mod, "tf_ml5_bf16_gemv_f32out"),
            .router_topk = try c.getFn(mod, "tf_ml5_router_topk"),
            .mxfp4_moe_w1_relu2 = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_relu2"),
            .mxfp4_moe_w2_accum = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_accum"),
            .exl3_moe_rot_in = c.getOptionalFn(mod, "tf_ml5_exl3_moe_rot_in"),
            .exl3_moe_w1_relu2 = c.getOptionalFn(mod, "tf_ml5_exl3_moe_w1_relu2"),
            .exl3_moe_w2_accum = c.getOptionalFn(mod, "tf_ml5_exl3_moe_w2_accum"),
            .exl3_rot_in = c.getOptionalFn(mod, "tf_exl3_rot_in"),
            .exl3_linear_fns = resolveExl3DenseFns(c, mod),
            .kv_write_fp8_indirect = try c.getFn(mod, "tf_ml5_kv_write_fp8_indirect"),
            .kv_write_fp8_rows = try c.getFn(mod, "tf_ml5_kv_write_fp8_rows"),
            .dsa_indexer_topk = try c.getFn(mod, "tf_ml5_dsa_indexer_topk"),
            .sparse_mqa_decode_fp8_indirect = try c.getFn(mod, "tf_ml5_sparse_mqa_decode_fp8_indirect"),
            .sparse_mqa_prefill_fp8_rows = try c.getFn(mod, "tf_ml5_sparse_mqa_prefill_fp8_rows"),
            .add_bf16 = try c.getFn(mod, "tf_ml5_add_bf16"),
            .argmax_f32 = try c.getFn(mod, "tf_ml5_argmax_f32"),
            .argmax_bf16 = try c.getFn(mod, "tf_ml5_argmax_bf16"),
        };
    }

    pub fn loadExl3Experts(self: *Kernels, c: *const Cuda, cubin: []const u8) !void {
        const mod = try c.loadModule(cubin);
        if (c.getOptionalFn(mod, "tf_ml5_exl3_moe_rot_in")) |f| self.exl3_moe_rot_in = f;
        if (c.getOptionalFn(mod, "tf_ml5_exl3_moe_w1_relu2")) |f| self.exl3_moe_w1_relu2 = f;
        if (c.getOptionalFn(mod, "tf_ml5_exl3_moe_w2_accum")) |f| self.exl3_moe_w2_accum = f;
    }

    pub fn loadExl3Dense(self: *Kernels, c: *const Cuda, cubin: []const u8) !void {
        const mod = try c.loadModule(cubin);
        if (c.getOptionalFn(mod, "tf_exl3_rot_in")) |f| self.exl3_rot_in = f;
        const fns = resolveExl3DenseFns(c, mod);
        for (fns, 0..) |maybe_f, i| {
            if (maybe_f) |f| self.exl3_linear_fns[i] = f;
        }
    }

    pub fn loadGdpOverrides(self: *Kernels, c: *const Cuda, cubin: []const u8) !void {
        const mod = try c.loadModule(cubin);
        if (c.getOptionalFn(mod, "tf_ml5_gdp_conv1d_silu")) |f| self.gdp_conv1d_silu = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_conv1d_silu_rows")) |f| self.gdp_conv1d_silu_rows = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_log_decay")) |f| self.gdp_log_decay = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_decode")) |f| self.gdp_decode = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_prefill_chunk")) |f| self.gdp_prefill_chunk = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_rollback")) |f| self.gdp_rollback = f;
        if (c.getOptionalFn(mod, "tf_ml5_gdp_gated_rms_norm")) |f| self.gdp_gated_rms_norm = f;
    }
};

fn resolveExl3DenseFns(c: *const Cuda, mod: cuda_api.CUmodule) [17]?CUfunction {
    var out: [17]?CUfunction = @splat(null);
    const k2_list = [_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16 };
    inline for (k2_list) |k2| {
        const sym = std.fmt.comptimePrint("tf_exl3_linear_{d}_2_4", .{k2});
        out[k2] = c.getOptionalFn(mod, sym);
    }
    return out;
}

pub const WideConnWeights = struct {
    read_logit: CUdeviceptr = 0,
    write_logit: CUdeviceptr = 0,
    retention_logit: CUdeviceptr = 0,
};

pub const GdpWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo_gate: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    w_decay: CUdeviceptr = 0,
    w_beta: CUdeviceptr = 0,
    q_conv1d: CUdeviceptr = 0,
    k_conv1d: CUdeviceptr = 0,
    v_conv1d: CUdeviceptr = 0,
    a_log: CUdeviceptr = 0,
    dt_bias: CUdeviceptr = 0,
    o_norm: CUdeviceptr = 0,
};

pub const SparseMqaWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    idx_q_norm_w: CUdeviceptr = 0,
    idx_q_norm_b: CUdeviceptr = 0,
    idx_wq_b: Fp8Linear = .{},
    idx_wk: CUdeviceptr = 0,
    idx_k_norm_w: CUdeviceptr = 0,
    idx_k_norm_b: CUdeviceptr = 0,
    idx_weights_proj: CUdeviceptr = 0,
};

pub const DenseFfnWeights = struct {
    w1: Fp8Linear = .{},
    w2: Fp8Linear = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: CUdeviceptr = 0,
    shortcut_pre_norm: CUdeviceptr = 0,
    gate: CUdeviceptr = 0,
    router_biases: CUdeviceptr = 0,
    down_proj: Fp8Linear = .{},
    expert_norm: CUdeviceptr = 0,
    up_proj: Fp8Linear = .{},
    shared_w1: Fp8Linear = .{},
    shared_w2: Fp8Linear = .{},
    w1_codes: CUdeviceptr = 0,
    w1_scales: CUdeviceptr = 0,
    w2_codes: CUdeviceptr = 0,
    w2_scales: CUdeviceptr = 0,
    exl3: Exl3ExpertTable = .{},
    host_router_biases: []f32 = &.{},
};

pub const MtpWeights = struct {
    enabled: bool = false,
    norm_e: CUdeviceptr = 0,
    norm_h: CUdeviceptr = 0,
    linear: Fp8Linear = .{},
    norm: CUdeviceptr = 0,
    attn_norm: CUdeviceptr = 0,
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    moe: MoeWeights = .{},
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: CUdeviceptr = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_state_idx: usize = 0,
    mqa_state_idx: usize = 0,
};

pub const GdpState = struct {
    s_mat: CUdeviceptr = 0,
    q_conv: CUdeviceptr = 0,
    k_conv: CUdeviceptr = 0,
    v_conv: CUdeviceptr = 0,
    rollback: mtp_mod.GdpRollbackRing = .{},
};

pub const MqaCache = struct {
    k_cache: CUdeviceptr = 0,
    k_scale: CUdeviceptr = 0,
    v_cache: CUdeviceptr = 0,
    v_scale: CUdeviceptr = 0,
    k_idx_cache: CUdeviceptr = 0,
    k_idx_scale: CUdeviceptr = 0,
};

pub const Slot = struct {
    gdp_states: []GdpState,
    mqa_caches: []MqaCache,
    mtp_mqa_cache: MqaCache = .{},
    decode_graph: ?cuda_api.CUgraphExec = null,
    prefill_graph: ?cuda_api.CUgraphExec = null,
};

pub const Exl3SlotTarget = struct {
    moe: *MoeWeights,
    expert: usize,
    is_w2: bool,
    kind: enum { trellis, suh, svh },
};

pub const Exl3LinearTarget = struct {
    lin: *Fp8Linear,
    kind: enum { trellis, suh, svh },
};

pub const Target = union(enum) {
    alloc_into: *CUdeviceptr,
    copy_at: CUdeviceptr,
    quant_fp8: *Fp8Linear,
    exl3_linear: Exl3LinearTarget,
    exl3_expert: Exl3SlotTarget,
    router_biases: *MoeWeights,
};

pub fn matchLinear(lin: *Fp8Linear, sub: []const u8, prefix: []const u8) ?Target {
    if (!std.mem.startsWith(u8, sub, prefix)) return null;
    if (sub.len <= prefix.len or sub[prefix.len] != '.') return null;
    const suffix = sub[prefix.len + 1 ..];
    if (std.mem.eql(u8, suffix, "weight")) return .{ .quant_fp8 = lin };
    if (std.mem.eql(u8, suffix, "trellis")) return .{ .exl3_linear = .{ .lin = lin, .kind = .trellis } };
    if (std.mem.eql(u8, suffix, "suh")) return .{ .exl3_linear = .{ .lin = lin, .kind = .suh } };
    if (std.mem.eql(u8, suffix, "svh")) return .{ .exl3_linear = .{ .lin = lin, .kind = .svh } };
    return null;
}

pub fn resolveLayerTarget(
    cfg: *const config_mod.Config,
    fmt: weights_mod.ExpertFormat,
    l: *LayerWeights,
    sub: []const u8,
) ?Target {
    if (std.mem.endsWith(u8, sub, ".qscale_weight")) return null;
    if (std.mem.startsWith(u8, sub, "experts.")) {
        return resolveExpertTarget(cfg, fmt, &l.moe, sub["experts.".len..]);
    }
    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &l.attn_norm };
    if (std.mem.eql(u8, sub, "attention_connection.reader.read_logit")) return .{ .alloc_into = &l.attn_conn.read_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.write_logit")) return .{ .alloc_into = &l.attn_conn.write_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.attn_conn.retention_logit };

    if (l.spec.mixer == .gdp) {
        if (resolveGdpTarget(&l.gdp, sub)) |t| return t;
    } else if (l.spec.mixer == .sparse_mqa) {
        if (resolveMqaTarget(&l.mqa, sub)) |t| return t;
    }

    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &l.ffn_norm };
    if (std.mem.eql(u8, sub, "ffn_connection.reader.read_logit")) return .{ .alloc_into = &l.ffn_conn.read_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.write_logit")) return .{ .alloc_into = &l.ffn_conn.write_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.ffn_conn.retention_logit };

    if (l.spec.ffn == .dense_ffn) {
        if (matchLinear(&l.dense_ffn.w1, sub, "ffn.ffn.w1")) |t| return t;
        if (matchLinear(&l.dense_ffn.w2, sub, "ffn.ffn.w2")) |t| return t;
    } else if (l.spec.ffn == .moe) {
        if (resolveMoeDenseTarget(&l.moe, sub)) |t| return t;
    }
    return null;
}

pub fn resolveMtpTarget(
    cfg: *const config_mod.Config,
    fmt: weights_mod.ExpertFormat,
    mtp: *MtpWeights,
    name: []const u8,
) ?Target {
    if (std.mem.eql(u8, name, "mtp_norm_e.weight")) return .{ .alloc_into = &mtp.norm_e };
    if (std.mem.eql(u8, name, "mtp_norm_h.weight")) return .{ .alloc_into = &mtp.norm_h };
    if (matchLinear(&mtp.linear, name, "mtp_linear")) |t| return t;
    if (std.mem.eql(u8, name, "mtp_norm.weight")) return .{ .alloc_into = &mtp.norm };
    if (!std.mem.startsWith(u8, name, "mtp_layers.0.")) return null;
    const sub = name["mtp_layers.0.".len..];
    if (std.mem.startsWith(u8, sub, "experts.")) {
        return resolveExpertTarget(cfg, fmt, &mtp.moe, sub["experts.".len..]);
    }
    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &mtp.attn_norm };
    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &mtp.ffn_norm };
    if (resolveMqaTarget(&mtp.mqa, sub)) |t| return t;
    if (resolveMoeDenseTarget(&mtp.moe, sub)) |t| return t;
    return null;
}

fn resolveExpertTarget(
    cfg: *const config_mod.Config,
    fmt: weights_mod.ExpertFormat,
    moe: *MoeWeights,
    erest: []const u8,
) ?Target {
    const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
    const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
    if (e >= cfg.moe.num_experts) return null;
    const esub = erest[edot + 1 ..];
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    if (fmt == .exl3_tiered) {
        if (std.mem.eql(u8, esub, "w1.trellis")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .trellis } };
        if (std.mem.eql(u8, esub, "w1.suh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .suh } };
        if (std.mem.eql(u8, esub, "w1.svh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .svh } };
        if (std.mem.eql(u8, esub, "w2.trellis")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .trellis } };
        if (std.mem.eql(u8, esub, "w2.suh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .suh } };
        if (std.mem.eql(u8, esub, "w2.svh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .svh } };
        return null;
    }
    if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = moe.w1_codes + e * hidden_e * (latent / 2) };
    if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = moe.w1_scales + e * hidden_e * (latent / 32) };
    if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = moe.w2_codes + e * latent * (hidden_e / 2) };
    if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = moe.w2_scales + e * latent * (hidden_e / 32) };
    return null;
}

fn resolveGdpTarget(g: *GdpWeights, sub: []const u8) ?Target {
    if (matchLinear(&g.wq, sub, "attention.wq")) |t| return t;
    if (matchLinear(&g.wk, sub, "attention.wk")) |t| return t;
    if (matchLinear(&g.wv, sub, "attention.wv")) |t| return t;
    if (matchLinear(&g.wo_gate, sub, "attention.wo_gate")) |t| return t;
    if (matchLinear(&g.wo, sub, "attention.wo")) |t| return t;
    if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_into = &g.w_decay };
    if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_into = &g.w_beta };
    if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_into = &g.q_conv1d };
    if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_into = &g.k_conv1d };
    if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_into = &g.v_conv1d };
    if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_into = &g.a_log };
    if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_into = &g.dt_bias };
    if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_into = &g.o_norm };
    return null;
}

fn resolveMqaTarget(m: *SparseMqaWeights, sub: []const u8) ?Target {
    if (matchLinear(&m.wq, sub, "attention.wq")) |t| return t;
    if (matchLinear(&m.wk, sub, "attention.wk")) |t| return t;
    if (matchLinear(&m.wv, sub, "attention.wv")) |t| return t;
    if (matchLinear(&m.wo, sub, "attention.wo")) |t| return t;
    if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.weight")) return .{ .alloc_into = &m.idx_q_norm_w };
    if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.bias")) return .{ .alloc_into = &m.idx_q_norm_b };
    if (matchLinear(&m.idx_wq_b, sub, "attention.indexer.wq_b")) |t| return t;
    if (std.mem.eql(u8, sub, "attention.indexer.wk.weight")) return .{ .alloc_into = &m.idx_wk };
    if (std.mem.eql(u8, sub, "attention.indexer.k_norm.weight")) return .{ .alloc_into = &m.idx_k_norm_w };
    if (std.mem.eql(u8, sub, "attention.indexer.k_norm.bias")) return .{ .alloc_into = &m.idx_k_norm_b };
    if (std.mem.eql(u8, sub, "attention.indexer.weights_proj.weight")) return .{ .alloc_into = &m.idx_weights_proj };
    return null;
}

fn resolveMoeDenseTarget(m: *MoeWeights, sub: []const u8) ?Target {
    if (std.mem.eql(u8, sub, "shortcut_moe_reader.read_logit")) return .{ .alloc_into = &m.shortcut_read_logit };
    if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = &m.shortcut_pre_norm };
    if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = &m.gate };
    if (std.mem.eql(u8, sub, "router_biases")) return .{ .router_biases = m };
    if (matchLinear(&m.down_proj, sub, "routed_expert_down_proj")) |t| return t;
    if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &m.expert_norm };
    if (matchLinear(&m.up_proj, sub, "routed_expert_up_proj")) |t| return t;
    if (matchLinear(&m.shared_w1, sub, "shared_experts.w1")) |t| return t;
    if (matchLinear(&m.shared_w2, sub, "shared_experts.w2")) |t| return t;
    return null;
}

/// Samples a token from FP32 logits with temperature, top_p, and Mistral recommended min_p filtering.
pub fn sampleF32Logits(raw: []const f32, temperature: f32, top_p: f32, min_p: f32, rng: *std.Random.DefaultPrng) u32 {
    const K = 128;
    var vals: [K]f32 = @splat(-1e30);
    var ids: [K]u32 = @splat(0);
    for (raw, 0..) |v, i| {
        if (v > vals[K - 1]) {
            var p: usize = K - 1;
            while (p > 0 and v > vals[p - 1]) : (p -= 1) {
                vals[p] = vals[p - 1];
                ids[p] = ids[p - 1];
            }
            vals[p] = v;
            ids[p] = @intCast(i);
        }
    }
    const max_v = vals[0];
    const inv_t = 1.0 / @max(temperature, 1e-5);
    var probs: [K]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..K) |i| {
        const p = @exp((vals[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) return ids[0];
    for (0..K) |i| probs[i] /= sum;

    const min_thresh = probs[0] * std.math.clamp(min_p, 0.0, 1.0);
    const clamped_p = std.math.clamp(top_p, 0.01, 1.0);
    var cum: f32 = 0.0;
    var cutoff: usize = 1;
    for (0..K) |i| {
        if (i > 0 and probs[i] < min_thresh) break;
        cum += probs[i];
        cutoff = i + 1;
        if (cum >= clamped_p) break;
    }
    var sub_sum: f32 = 0.0;
    for (0..cutoff) |i| sub_sum += probs[i];
    const r = rng.random().float(f32) * sub_sum;
    var acc: f32 = 0.0;
    for (0..cutoff) |i| {
        acc += probs[i];
        if (r <= acc) return ids[i];
    }
    return ids[cutoff - 1];
}

test "mistral5 sampler: min_p filters low-probability tail while keeping greedy mode exact" {
    var logits: [16]f32 = @splat(-20.0);
    logits[7] = 10.0;
    logits[3] = 2.0;
    var rng = std.Random.DefaultPrng.init(42);
    const tok = sampleF32Logits(&logits, 1.0, 1.0, 0.005, &rng);
    try std.testing.expectEqual(@as(u32, 7), tok);
}
