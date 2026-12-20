//! Mistral 5 HIP policy, gfx1201 kernel handles, TP2/EP2 per-rank weight descriptors, and shard target resolver.
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const hip_api = @import("hip_api.zig");
const tp_plan = @import("tp_plan.zig");
const kv_nvme = @import("kv_nvme.zig");

pub const HipKernels = @import("hip_kernels.zig").HipKernels;

pub const PlacementMode = enum { auto, vram, expert_tiered };

pub const HipPolicy = struct {
    exl3_int8: bool = true,
    exl3_fp8: bool = true,
    kv_mode: kv_nvme.KvMode = .nvme,
    kv_dir: []const u8 = "/tmp",
    kv_host_mib: usize = 1536,
    kv_hot_blocks: usize = 2048,
    graphs: bool = true,
    dag_overlap: bool = true,
    auto_continue: bool = true,
    shm_ar: bool = true,
    mtp: bool = true,
    mtp_depth: u32 = 3,
    mtp_batch_depth: u32 = 0,
    mtp_adaptive: bool = true,
    mtp_head_bits: u8 = 4,
    mtp_moe_bits: u8 = 0,
    mtp_conf_thresh: f32 = 0.78,
    mtp_conf_thresh_set: bool = false,
    mtp_stoch_thresh: f32 = 0.80,
    mtp_stoch_thresh_set: bool = false,
    mtp_stoch_max_depth: u32 = 7,
    mtp_shortlist: u32 = 49152,
    placement: PlacementMode = .auto,
    w15_i8: bool = true,
    w15_mxfp4: bool = true,
    w15_mxfp4_wmma: bool = true,
    w15_exl3: bool = true,
    w15_mqa: bool = true,

    /// Parses comma-separated policy flags (e.g. `exl3_int8=on,kv=nvme,kv_dir=/tmp,kv_host_mib=1536`).
    pub fn apply(self: *HipPolicy, spec: []const u8) !void {
        if (spec.len == 0) return;
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |raw_entry| {
            const entry = std.mem.trim(u8, raw_entry, " \t");
            if (entry.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, entry, '=') orelse return error.BadPolicyEntry;
            const k = std.mem.trim(u8, entry[0..eq], " \t");
            const v = std.mem.trim(u8, entry[eq + 1 ..], " \t");
            if (std.mem.eql(u8, k, "exl3_int8")) {
                self.exl3_int8 = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "exl3_fp8")) {
                self.exl3_fp8 = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "kv")) {
                if (std.mem.eql(u8, v, "device")) {
                    self.kv_mode = .device;
                } else if (std.mem.eql(u8, v, "host")) {
                    self.kv_mode = .host;
                } else if (std.mem.eql(u8, v, "nvme")) {
                    self.kv_mode = .nvme;
                } else return error.BadPolicyValue;
            } else if (std.mem.eql(u8, k, "kv_dir")) {
                if (v.len == 0) return error.BadPolicyValue;
                self.kv_dir = v;
            } else if (std.mem.eql(u8, k, "kv_host_mib")) {
                self.kv_host_mib = std.fmt.parseInt(usize, v, 10) catch return error.BadPolicyValue;
            } else if (std.mem.eql(u8, k, "kv_hot_blocks")) {
                self.kv_hot_blocks = std.fmt.parseInt(usize, v, 10) catch return error.BadPolicyValue;
            } else if (std.mem.eql(u8, k, "graphs")) {
                self.graphs = if (std.mem.eql(u8, v, "auto")) true else try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "dag_overlap")) {
                self.dag_overlap = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "auto_continue")) {
                self.auto_continue = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "shm_ar")) {
                self.shm_ar = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "mtp")) {
                self.mtp = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "mtp_depth")) {
                const d = std.fmt.parseInt(u32, v, 10) catch return error.BadPolicyValue;
                self.mtp = d > 0;
                if (d > 0) self.mtp_depth = @min(d, 7);
            } else if (std.mem.eql(u8, k, "mtp_batch_depth")) {
                const d = std.fmt.parseInt(u32, v, 10) catch return error.BadPolicyValue;
                self.mtp_batch_depth = @min(d, 7);
            } else if (std.mem.eql(u8, k, "mtp_adaptive")) {
                self.mtp_adaptive = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "mtp_head_bits")) {
                const b = std.fmt.parseInt(u8, v, 10) catch return error.BadPolicyValue;
                if (b != 2 and b != 4 and b != 8) return error.BadPolicyValue;
                self.mtp_head_bits = b;
            } else if (std.mem.eql(u8, k, "mtp_moe_bits")) {
                const b = std.fmt.parseInt(u8, v, 10) catch return error.BadPolicyValue;
                if (b != 2 and b != 4) return error.BadPolicyValue;
                self.mtp_moe_bits = b;
            } else if (std.mem.eql(u8, k, "mtp_conf_thresh")) {
                const t = std.fmt.parseFloat(f32, v) catch return error.BadPolicyValue;
                if (t < 0.0 or !std.math.isFinite(t)) return error.BadPolicyValue;
                self.mtp_conf_thresh = t;
                self.mtp_conf_thresh_set = true;
            } else if (std.mem.eql(u8, k, "mtp_stoch_thresh")) {
                const t = std.fmt.parseFloat(f32, v) catch return error.BadPolicyValue;
                if (t < 0.0 or t > 1.0 or !std.math.isFinite(t)) return error.BadPolicyValue;
                self.mtp_stoch_thresh = t;
                self.mtp_stoch_thresh_set = true;
            } else if (std.mem.eql(u8, k, "mtp_stoch_max_depth")) {
                const d = std.fmt.parseInt(u32, v, 10) catch return error.BadPolicyValue;
                self.mtp_stoch_max_depth = @min(d, 7);
            } else if (std.mem.eql(u8, k, "placement")) {
                if (std.mem.eql(u8, v, "auto")) {
                    self.placement = .auto;
                } else if (std.mem.eql(u8, v, "vram")) {
                    self.placement = .vram;
                } else if (std.mem.eql(u8, v, "expert_tiered")) {
                    self.placement = .expert_tiered;
                } else return error.BadPolicyValue;
            } else if (std.mem.eql(u8, k, "w15_i8")) {
                self.w15_i8 = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "w15_mxfp4")) {
                self.w15_mxfp4 = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "w15_mxfp4_wmma")) {
                self.w15_mxfp4_wmma = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "w15_exl3")) {
                self.w15_exl3 = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "w15_mqa")) {
                self.w15_mqa = try parseOnOff(v);
            } else if (std.mem.eql(u8, k, "mtp_shortlist")) {
                self.mtp_shortlist = std.fmt.parseInt(u32, v, 10) catch return error.BadPolicyValue;
            } else if (std.mem.eql(u8, k, "hc_i8") or std.mem.eql(u8, k, "head_screen")) {
                _ = try parseOnOff(v);
            } else {
                return error.UnknownPolicyKey;
            }
        }
    }
};

fn parseOnOff(v: []const u8) !bool {
    if (std.mem.eql(u8, v, "on") or std.mem.eql(u8, v, "true") or std.mem.eql(u8, v, "1")) return true;
    if (std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "false") or std.mem.eql(u8, v, "0")) return false;
    return error.BadPolicyValue;
}

pub const LinearWeight = struct {
    w: u64 = 0,
    scale: u64 = 0,
    bf16_w: u64 = 0,
    i8w32_w: u64 = 0,
    i8w32_scales: u64 = 0,
    q_codes: u64 = 0,
    q_scales: u64 = 0,
    q_bits: u8 = 0,
    exl3_trellis: u64 = 0,
    exl3_suh: u64 = 0,
    exl3_svh: u64 = 0,
    exl3_k2: u8 = 0,
    exl3_mul24: bool = false,
    exl3_n_tiles: i32 = 0,
};

pub const Exl3ExpertTable = struct {
    w1_trellis_ptrs: u64 = 0,
    w1_k2: u64 = 0,
    w1_suh: u64 = 0,
    w1_svh: u64 = 0,
    w2_trellis_ptrs: u64 = 0,
    w2_k2: u64 = 0,
    w2_suh: u64 = 0,
    w2_svh: u64 = 0,
    w1_mul24: bool = false,
    w2_mul24: bool = false,
    w1_uniform_k2: i32 = 0,
    w2_uniform_k2: i32 = 0,
    host_w1_ptrs: []u64 = &.{},
    host_w1_k2: []i32 = &.{},
    host_w2_ptrs: []u64 = &.{},
    host_w2_k2: []i32 = &.{},
    global_w1_k2: []i32 = &.{},
    global_w2_k2: []i32 = &.{},
};

pub const WideConnWeights = struct {
    read_logit: u64 = 0,
    write_logit: u64 = 0,
    retention_logit: u64 = 0,
};

pub const GdpWeights = struct {
    wq: LinearWeight = .{},
    wk: LinearWeight = .{},
    wv: LinearWeight = .{},
    wo_gate: LinearWeight = .{},
    wo: LinearWeight = .{},
    w_decay: u64 = 0,
    w_beta: u64 = 0,
    q_conv1d: u64 = 0,
    k_conv1d: u64 = 0,
    v_conv1d: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    o_norm: u64 = 0,
};

pub const SparseMqaWeights = struct {
    wq: LinearWeight = .{},
    wk: LinearWeight = .{},
    wv: LinearWeight = .{},
    wo: LinearWeight = .{},
    idx_q_norm_w: u64 = 0,
    idx_q_norm_b: u64 = 0,
    idx_wq_b: LinearWeight = .{},
    idx_wk: u64 = 0,
    idx_k_norm_w: u64 = 0,
    idx_k_norm_b: u64 = 0,
    idx_weights_proj: u64 = 0,
};

pub const DenseFfnWeights = struct {
    w1: LinearWeight = .{},
    w2: LinearWeight = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: u64 = 0,
    shortcut_pre_norm: u64 = 0,
    gate: u64 = 0,
    router_biases: u64 = 0,
    down_proj: LinearWeight = .{},
    expert_norm: u64 = 0,
    up_proj: LinearWeight = .{},
    shared_w1: LinearWeight = .{},
    shared_w2: LinearWeight = .{},
    w1_codes: u64 = 0,
    w1_scales: u64 = 0,
    w2_codes: u64 = 0,
    w2_scales: u64 = 0,
    w1_codes_ptrs: u64 = 0,
    w1_scales_ptrs: u64 = 0,
    w2_codes_ptrs: u64 = 0,
    w2_scales_ptrs: u64 = 0,
    host_w1_codes_ptrs: []u64 = &.{},
    host_w1_scales_ptrs: []u64 = &.{},
    host_w2_codes_ptrs: []u64 = &.{},
    host_w2_scales_ptrs: []u64 = &.{},
    tiered_host_w1_codes: hip_api.CoherentBuf = .{},
    tiered_host_w1_scales: hip_api.CoherentBuf = .{},
    tiered_host_w2_codes: hip_api.CoherentBuf = .{},
    tiered_host_w2_scales: hip_api.CoherentBuf = .{},
    local_expert_map: u64 = 0,
    q2_enabled: bool = false,
    exl3: Exl3ExpertTable = .{},
    host_router_biases: []f32 = &.{},
};

pub const MtpWeights = struct {
    enabled: bool = false,
    norm_e: u64 = 0,
    norm_h: u64 = 0,
    linear: LinearWeight = .{},
    norm: u64 = 0,
    attn_norm: u64 = 0,
    mqa: SparseMqaWeights = .{},
    ffn_norm: u64 = 0,
    moe: MoeWeights = .{},
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: u64 = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: u64 = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_state_idx: usize = 0,
    mqa_state_idx: usize = 0,
};

pub const GdpState = struct {
    s_mat: u64 = 0,
    q_conv: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    s_mat_snaps: u64 = 0,
    q_conv_snaps: u64 = 0,
    k_conv_snaps: u64 = 0,
    v_conv_snaps: u64 = 0,
};

pub const MqaCache = struct {
    k_cache: u64 = 0,
    k_scale: u64 = 0,
    v_cache: u64 = 0,
    v_scale: u64 = 0,
    k_idx_cache: u64 = 0,
    k_idx_scale: u64 = 0,
    stage_k: u64 = 0,
    stage_ks: u64 = 0,
    stage_v: u64 = 0,
    stage_vs: u64 = 0,
    compact_k: u64 = 0,
    compact_ks: u64 = 0,
    compact_v: u64 = 0,
    compact_vs: u64 = 0,
};

pub const BatchDraftBufs = struct {
    p2p_vals: u64 = 0,
    p2p_ids: u64 = 0,
    p2p_flag: u64 = 0,
    p2p_seq: u64 = 0,
    d_draft_ids: u64 = 0,
    d_verify_ids: u64 = 0,
    d_slot_meta: u64 = 0,
    d_mvals: u64 = 0,
    d_mids: u64 = 0,
};

pub const RankSlot = struct {
    gdp_states: []GdpState,
    mqa_caches: []MqaCache,
    mtp_mqa_cache: MqaCache = .{},
    mtp_last_norm: u64 = 0,
    mtp_max_depth: u8 = 0,
    gdp_cur_slot: u32 = 0,
    gdp_ring_stride: u32 = 0,
    gdp_rb_ptrs: u64 = 0,
    gdp_reset_ptrs: u64 = 0,
    slot_max_seq: u32 = 0,
    slot_hot_tokens: u32 = 0,
    slot_idx_vram_tokens: u32 = 0,
    decode_graphs: [4]hip_api.HipGraphExec = @splat(null),
    verify_graphs: [7][4]hip_api.HipGraphExec = @splat(@splat(null)),
    mtp_draft_graphs: [2]hip_api.HipGraphExec = .{ null, null },
    mtp_chain_graphs: [7][4]hip_api.HipGraphExec = @splat(@splat(null)),
    mtp_chain_tail_graphs: [4][4]hip_api.HipGraphExec = @splat(@splat(null)),
    mtp_chain_tail_verify_graphs: [2][4]hip_api.HipGraphExec = @splat(@splat(null)),
    prefill_graphs: [8]hip_api.HipGraphExec = @splat(null),
};

pub const LinearTarget = struct {
    lin: *LinearWeight,
    shard: tp_plan.ShardMode,
};

pub const Exl3LinearTarget = struct {
    lin: *LinearWeight,
    shard: tp_plan.ShardMode,
    kind: enum { trellis, suh, svh, mul1 },
};

pub const I8W32LinearTarget = struct {
    lin: *LinearWeight,
    shard: tp_plan.ShardMode,
    is_scale: bool,
};

pub const Exl3ExpertTarget = struct {
    moe: *MoeWeights,
    expert: usize,
    is_w2: bool,
    kind: enum { trellis, suh, svh, mul1 },
};

pub const Mxfp4ExpertTarget = struct {
    moe: *MoeWeights,
    expert: usize,
    is_w2: bool,
    is_scale: bool,
};

pub const Slice1DTarget = struct {
    dst: *u64,
    shard_rows: bool,
};

pub const Target = union(enum) {
    alloc_into: *u64,
    alloc_slice_rows: *u64,
    alloc_slice_1d: *u64,
    alloc_bf16_linear: LinearTarget,
    quant_fp8: LinearTarget,
    i8w32_linear: I8W32LinearTarget,
    exl3_linear: Exl3LinearTarget,
    exl3_expert: Exl3ExpertTarget,
    mxfp4_expert: Mxfp4ExpertTarget,
    router_biases: *MoeWeights,
};

pub fn matchLinear(lin: *LinearWeight, sub: []const u8, prefix: []const u8, shard: tp_plan.ShardMode) ?Target {
    if (!std.mem.startsWith(u8, sub, prefix)) return null;
    if (sub.len <= prefix.len or sub[prefix.len] != '.') return null;
    const suffix = sub[prefix.len + 1 ..];
    if (std.mem.eql(u8, suffix, "weight")) return .{ .quant_fp8 = .{ .lin = lin, .shard = shard } };
    if (std.mem.eql(u8, suffix, "int8_w32")) return .{ .i8w32_linear = .{ .lin = lin, .shard = shard, .is_scale = false } };
    if (std.mem.eql(u8, suffix, "int8_w32_scales")) return .{ .i8w32_linear = .{ .lin = lin, .shard = shard, .is_scale = true } };
    if (std.mem.eql(u8, suffix, "trellis")) return .{ .exl3_linear = .{ .lin = lin, .shard = shard, .kind = .trellis } };
    if (std.mem.eql(u8, suffix, "suh")) return .{ .exl3_linear = .{ .lin = lin, .shard = shard, .kind = .suh } };
    if (std.mem.eql(u8, suffix, "svh")) return .{ .exl3_linear = .{ .lin = lin, .shard = shard, .kind = .svh } };
    if (std.mem.eql(u8, suffix, "mul1")) return .{ .exl3_linear = .{ .lin = lin, .shard = shard, .kind = .mul1 } };
    return null;
}

pub fn resolveLayerTarget(cfg: *const config_mod.Config, fmt: weights_mod.ExpertFormat, l: *LayerWeights, sub: []const u8) ?Target {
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
        if (matchLinear(&l.dense_ffn.w1, sub, "ffn.ffn.w1", .column_split)) |t| return t;
        if (matchLinear(&l.dense_ffn.w2, sub, "ffn.ffn.w2", .row_split)) |t| return t;
    } else if (l.spec.ffn == .moe) {
        if (resolveMoeDenseTarget(&l.moe, sub)) |t| return t;
    }
    return null;
}

pub fn resolveMtpTarget(cfg: *const config_mod.Config, fmt: weights_mod.ExpertFormat, mtp: *MtpWeights, name: []const u8) ?Target {
    if (std.mem.endsWith(u8, name, ".qscale_weight")) return null;
    if (std.mem.eql(u8, name, "mtp_norm_e.weight")) return .{ .alloc_into = &mtp.norm_e };
    if (std.mem.eql(u8, name, "mtp_norm_h.weight")) return .{ .alloc_into = &mtp.norm_h };
    if (matchLinear(&mtp.linear, name, "mtp_linear", .replicated)) |t| return t;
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

fn resolveExpertTarget(cfg: *const config_mod.Config, fmt: weights_mod.ExpertFormat, moe: *MoeWeights, erest: []const u8) ?Target {
    const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
    const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
    if (e >= cfg.moe.num_experts) return null;
    const esub = erest[edot + 1 ..];
    if (fmt == .exl3_tiered) {
        if (std.mem.eql(u8, esub, "w1.trellis")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .trellis } };
        if (std.mem.eql(u8, esub, "w1.suh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .suh } };
        if (std.mem.eql(u8, esub, "w1.svh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .svh } };
        if (std.mem.eql(u8, esub, "w1.mul1")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .kind = .mul1 } };
        if (std.mem.eql(u8, esub, "w2.trellis")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .trellis } };
        if (std.mem.eql(u8, esub, "w2.suh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .suh } };
        if (std.mem.eql(u8, esub, "w2.svh")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .svh } };
        if (std.mem.eql(u8, esub, "w2.mul1")) return .{ .exl3_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .kind = .mul1 } };
        return null;
    }
    if (std.mem.eql(u8, esub, "w1.weight")) return .{ .mxfp4_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .is_scale = false } };
    if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .mxfp4_expert = .{ .moe = moe, .expert = e, .is_w2 = false, .is_scale = true } };
    if (std.mem.eql(u8, esub, "w2.weight")) return .{ .mxfp4_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .is_scale = false } };
    if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .mxfp4_expert = .{ .moe = moe, .expert = e, .is_w2 = true, .is_scale = true } };
    return null;
}

fn resolveGdpTarget(g: *GdpWeights, sub: []const u8) ?Target {
    if (matchLinear(&g.wq, sub, "attention.wq", .column_split)) |t| return t;
    if (matchLinear(&g.wk, sub, "attention.wk", .column_split)) |t| return t;
    if (matchLinear(&g.wv, sub, "attention.wv", .column_split)) |t| return t;
    if (matchLinear(&g.wo_gate, sub, "attention.wo_gate", .column_split)) |t| return t;
    if (matchLinear(&g.wo, sub, "attention.wo", .row_split)) |t| return t;
    if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_slice_rows = &g.w_decay };
    if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_slice_rows = &g.w_beta };
    if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_slice_rows = &g.q_conv1d };
    if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_slice_rows = &g.k_conv1d };
    if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_slice_rows = &g.v_conv1d };
    if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_slice_1d = &g.a_log };
    if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_slice_1d = &g.dt_bias };
    if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_slice_1d = &g.o_norm };
    return null;
}

fn resolveMqaTarget(m: *SparseMqaWeights, sub: []const u8) ?Target {
    if (matchLinear(&m.wq, sub, "attention.wq", .column_split)) |t| return t;
    if (matchLinear(&m.wk, sub, "attention.wk", .replicated)) |t| return t;
    if (matchLinear(&m.wv, sub, "attention.wv", .replicated)) |t| return t;
    if (matchLinear(&m.wo, sub, "attention.wo", .row_split)) |t| return t;
    if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.weight")) return .{ .alloc_into = &m.idx_q_norm_w };
    if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.bias")) return .{ .alloc_into = &m.idx_q_norm_b };
    if (std.mem.eql(u8, sub, "attention.indexer.wq_b.weight")) return .{ .alloc_bf16_linear = .{ .lin = &m.idx_wq_b, .shard = .replicated } };
    if (matchLinear(&m.idx_wq_b, sub, "attention.indexer.wq_b", .replicated)) |t| return t;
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
    if (std.mem.eql(u8, sub, "routed_expert_down_proj.weight")) return .{ .alloc_bf16_linear = .{ .lin = &m.down_proj, .shard = .replicated } };
    if (matchLinear(&m.down_proj, sub, "routed_expert_down_proj", .replicated)) |t| return t;
    if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &m.expert_norm };
    if (std.mem.eql(u8, sub, "routed_expert_up_proj.weight")) return .{ .alloc_bf16_linear = .{ .lin = &m.up_proj, .shard = .column_split } };
    if (matchLinear(&m.up_proj, sub, "routed_expert_up_proj", .column_split)) |t| return t;
    if (matchLinear(&m.shared_w1, sub, "shared_experts.w1", .column_split)) |t| return t;
    if (matchLinear(&m.shared_w2, sub, "shared_experts.w2", .row_split)) |t| return t;
    return null;
}

test "hip_types: policy parser accepts R9700 exl3_int8 + 500K kv=nvme flags and rejects invalid keys" {
    var p: HipPolicy = .{};
    try std.testing.expect(p.dag_overlap and p.auto_continue and !p.mtp_conf_thresh_set and !p.mtp_stoch_thresh_set);
    try p.apply("exl3_int8=on,hc_i8=on,head_screen=on,dag_overlap=off,auto_continue=off,kv=nvme,kv_dir=/tmp/m5,kv_host_mib=1536,kv_hot_blocks=128,mtp_shortlist=49152,mtp_depth=7,mtp_batch_depth=6,mtp_adaptive=on,mtp_head_bits=2,mtp_moe_bits=2,mtp_conf_thresh=1.5,mtp_stoch_thresh=0.40,mtp_stoch_max_depth=7,placement=expert_tiered");
    try std.testing.expect(p.exl3_int8 and !p.dag_overlap and !p.auto_continue and p.mtp_conf_thresh_set and p.mtp_stoch_thresh_set);
    try std.testing.expectEqual(kv_nvme.KvMode.nvme, p.kv_mode);
    try std.testing.expectEqualStrings("/tmp/m5", p.kv_dir);
    try std.testing.expectEqual(@as(usize, 1536), p.kv_host_mib);
    try std.testing.expectEqual(@as(usize, 128), p.kv_hot_blocks);
    try std.testing.expectEqual(@as(u32, 49152), p.mtp_shortlist);
    try std.testing.expectEqual(@as(u32, 7), p.mtp_depth);
    try std.testing.expectEqual(@as(u32, 6), p.mtp_batch_depth);
    try std.testing.expect(p.mtp_adaptive);
    try std.testing.expectEqual(@as(u8, 2), p.mtp_head_bits);
    try std.testing.expectEqual(@as(u8, 2), p.mtp_moe_bits);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), p.mtp_conf_thresh, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), p.mtp_stoch_thresh, 1e-6);
    try std.testing.expectEqual(@as(u32, 7), p.mtp_stoch_max_depth);
    try std.testing.expectEqual(PlacementMode.expert_tiered, p.placement);
    try std.testing.expectError(error.UnknownPolicyKey, p.apply("bogus=1"));
}

test "hip_types: Kusuriya 3.25bpw (MUL24 + int8_w32) and Track 1 PACK_CONTRACT tensor targets resolve cleanly" {
    const a = std.testing.allocator;
    const cfg_json =
        \\{"dim":3072,"n_layers":4,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"hybrid_layer_pattern":"M-*E","moe":{"num_experts":512,"expert_hidden_dim":4096,"expert_latent_dim":768,"router_bias_space":"score"},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true}}
    ;
    var cfg = try config_mod.Config.parse(a, cfg_json);
    defer cfg.deinit(a);

    var mqa_moe = LayerWeights{ .spec = cfg.layers[2] };
    const t_up = resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "routed_expert_up_proj.weight").?;
    try std.testing.expect(t_up == .alloc_bf16_linear and t_up.alloc_bf16_linear.shard == .column_split);
    try std.testing.expect(resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "routed_expert_down_proj.weight").? == .alloc_bf16_linear);
    try std.testing.expect(resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "attention.indexer.wq_b.weight").? == .alloc_bf16_linear);
    const t_down_ex = resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "routed_expert_down_proj.trellis").?;
    try std.testing.expect(t_down_ex == .exl3_linear and t_down_ex.exl3_linear.shard == .replicated);
    const t_sw1_m = resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "shared_experts.w1.mul1").?;
    try std.testing.expect(t_sw1_m == .exl3_linear and t_sw1_m.exl3_linear.kind == .mul1);
    const t_e_m = resolveLayerTarget(&cfg, .exl3_tiered, &mqa_moe, "experts.0.w2.mul1").?;
    try std.testing.expect(t_e_m == .exl3_expert and t_e_m.exl3_expert.is_w2 and t_e_m.exl3_expert.kind == .mul1);

    var head: LinearWeight = .{};
    const t_o_w = matchLinear(&head, "output.int8_w32", "output", .column_split).?;
    const t_o_s = matchLinear(&head, "output.int8_w32_scales", "output", .column_split).?;
    try std.testing.expect(t_o_w == .i8w32_linear and !t_o_w.i8w32_linear.is_scale and t_o_w.i8w32_linear.shard == .column_split);
    try std.testing.expect(t_o_s == .i8w32_linear and t_o_s.i8w32_linear.is_scale and t_o_s.i8w32_linear.shard == .column_split);

    var mtp = MtpWeights{ .enabled = true };
    try std.testing.expect(resolveMtpTarget(&cfg, .exl3_tiered, &mtp, "mtp_layers.0.shortcut_moe_pre_norm.weight").? == .alloc_into);
    try std.testing.expect(resolveMtpTarget(&cfg, .exl3_tiered, &mtp, "mtp_linear.mul1").? == .exl3_linear);
}
