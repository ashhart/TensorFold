//! Frontier Day-0 primitives: MLA/DSA latent attention, Mamba-2/SSM state-space, paged KV, and verify hooks.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const kernels = @import("day0_frontier_kernels.zig");
pub const paged = @import("day0_paged_spec.zig");
pub const paged_kv_max_streams = paged.paged_kv_max_streams;
pub const paged_kv_page_tokens = paged.paged_kv_page_tokens;
pub const max_verify_rows = paged.max_verify_rows;
pub const PageLoc = paged.PageLoc;
pub const PoolInfo = paged.PoolInfo;
pub const PagedKvTable = paged.PagedKvTable;
pub const SpecVerifyPlan = paged.SpecVerifyPlan;
pub const HiddenTap = paged.HiddenTap;

pub const max_mla_lora_rank: u32 = 2048;
pub const max_mla_q_lora_rank: u32 = 4096;
pub const max_mla_head_dim: u32 = 256;
pub const max_ssm_state_size: u32 = 256;
pub const max_ssm_heads: u32 = 256;
pub const max_ssm_head_dim: u32 = 256;

/// DeepSeek Sparse Attention (DSA) indexer geometry attached to an MLA layer.
pub const DsaConfig = struct {
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,

    pub fn validate(d: DsaConfig) !void {
        if (d.index_n_heads == 0 or d.index_n_heads > 128) return error.InvalidDsaConfig;
        if (d.index_head_dim < 16 or d.index_head_dim > 256 or d.index_head_dim % 2 != 0) return error.InvalidDsaConfig;
        if (d.index_topk == 0 or d.index_topk > 65536) return error.InvalidDsaConfig;
    }
};

/// Multi-Head Latent Attention (MLA) geometry with optional DSA top-K sparse indexing.
pub const MlaConfig = struct {
    kv_lora_rank: u32,
    q_lora_rank: u32 = 0,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    dsa: ?DsaConfig = null,

    pub fn qkHeadDim(m: MlaConfig) u32 {
        return m.qk_nope_head_dim + m.qk_rope_head_dim;
    }

    pub fn kvLatentDim(m: MlaConfig) u32 {
        return m.kv_lora_rank + m.qk_rope_head_dim;
    }

    pub fn validate(m: MlaConfig) !void {
        if (m.kv_lora_rank == 0 or m.kv_lora_rank > max_mla_lora_rank) return error.InvalidMlaConfig;
        if (m.q_lora_rank > max_mla_q_lora_rank) return error.InvalidMlaConfig;
        if (m.qk_nope_head_dim == 0 or m.qk_nope_head_dim > max_mla_head_dim) return error.InvalidMlaConfig;
        if (m.qk_rope_head_dim < 2 or m.qk_rope_head_dim > 128 or m.qk_rope_head_dim % 2 != 0) return error.InvalidMlaConfig;
        if (m.qkHeadDim() > max_mla_head_dim) return error.InvalidMlaConfig;
        if (m.v_head_dim == 0 or m.v_head_dim > max_mla_head_dim) return error.InvalidMlaConfig;
        if (m.dsa) |d| try d.validate();
    }
};

/// Mamba-2 / structured state-space duality (SSM) block geometry.
pub const SsmConfig = struct {
    state_size: u32,
    num_heads: u32,
    head_dim: u32,
    conv_kernel: u32 = 4,
    n_groups: u32 = 1,
    expand: u32 = 2,

    pub fn innerDim(s: SsmConfig) usize {
        return @as(usize, s.num_heads) * s.head_dim;
    }

    pub fn convDim(s: SsmConfig) usize {
        return s.innerDim() + 2 * @as(usize, s.n_groups) * s.state_size;
    }

    pub fn inProjDim(s: SsmConfig) usize {
        return 2 * s.innerDim() + 2 * @as(usize, s.n_groups) * s.state_size + s.num_heads;
    }

    pub fn validate(s: SsmConfig) !void {
        if (s.state_size == 0 or s.state_size > max_ssm_state_size) return error.InvalidSsmConfig;
        if (s.num_heads == 0 or s.num_heads > max_ssm_heads) return error.InvalidSsmConfig;
        if (s.head_dim == 0 or s.head_dim > max_ssm_head_dim) return error.InvalidSsmConfig;
        if (s.conv_kernel < 2 or s.conv_kernel > 8) return error.InvalidSsmConfig;
        if (s.n_groups == 0 or s.n_groups > 64 or s.num_heads % s.n_groups != 0) return error.InvalidSsmConfig;
        if (s.expand == 0 or s.expand > 8) return error.InvalidSsmConfig;
    }
};

/// Applies exact split-half RoPE in place to a single `[rope_dim]` slice at `pos`.
pub fn applyRopeSlice(vec: []f32, pos: u32, rope_theta: f32) void {
    const half = vec.len / 2;
    const p: f64 = @floatFromInt(pos);
    const dim_f: f64 = @floatFromInt(vec.len);
    for (0..half) |i| {
        const exp_val = (2.0 * @as(f64, @floatFromInt(i))) / dim_f;
        const inv_freq = 1.0 / std.math.pow(f64, @as(f64, rope_theta), exp_val);
        const angle = p * inv_freq;
        const c: f32 = @floatCast(@cos(angle));
        const s: f32 = @floatCast(@sin(angle));
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

/// Applies exact RMSNorm on a `[dim]` vector: `dst[i] = x[i] * inv_rms * w[i]`.
pub fn rmsNormRef(x: []const f32, w: []const f32, eps: f32, dst: []f32) void {
    var sum_sq: f32 = 0.0;
    for (x) |v| sum_sq += v * v;
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| dst[i] = x[i] * inv_rms * w[i];
}

/// Computes exact matvec `y[out] = W[out, in] @ x[in]` in FP32.
pub fn matvecRef(w: []const f32, x: []const f32, out_dim: usize, in_dim: usize, y: []f32) void {
    for (0..out_dim) |r| {
        var acc: f32 = 0.0;
        const row = w[r * in_dim .. (r + 1) * in_dim];
        for (0..in_dim) |c| acc += row[c] * x[c];
        y[r] = acc;
    }
}

/// Exact causal DSA indexer scores: `scores[s] = sum_h w[h] * ReLU(q_idx[h] . k_idx[s])`.
pub fn dsaIndexerScoresRef(
    q_idx: []const f32,
    k_idx_cache: []const f32,
    head_weights: []const f32,
    n_heads: usize,
    head_dim: usize,
    seq_len: usize,
    scores_out: []f32,
) void {
    for (0..seq_len) |s| {
        const k_vec = k_idx_cache[s * head_dim .. (s + 1) * head_dim];
        var total: f32 = 0.0;
        for (0..n_heads) |h| {
            const q_vec = q_idx[h * head_dim .. (h + 1) * head_dim];
            var dot: f32 = 0.0;
            for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
            const relu = if (dot > 0.0) dot else 0.0;
            total += head_weights[h] * relu;
        }
        scores_out[s] = total;
    }
}

/// Deterministic top-K selector (descending score, ascending index tie-break), sorted ascending.
pub fn selectTopKIndices(gpa: Allocator, scores: []const f32, top_k: usize, out: []usize) !usize {
    const k = @min(scores.len, @min(top_k, out.len));
    if (k == 0) return 0;
    if (k == scores.len) {
        for (0..k) |i| out[i] = i;
        return k;
    }
    const Entry = struct { idx: usize, score: f32 };
    const entries = try gpa.alloc(Entry, scores.len);
    defer gpa.free(entries);
    for (scores, 0..) |sc, i| entries[i] = .{ .idx = i, .score = sc };
    std.mem.sort(Entry, entries, {}, struct {
        fn less(_: void, a: Entry, b: Entry) bool {
            const a_nan = std.math.isNan(a.score);
            const b_nan = std.math.isNan(b.score);
            if (a_nan != b_nan) return !a_nan;
            if (a_nan) return a.idx < b.idx;
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    }.less);
    for (0..k) |i| out[i] = entries[i].idx;
    std.mem.sort(usize, out[0..k], {}, std.sort.asc(usize));
    return k;
}

/// Weights for one MLA layer (optionally compressed Q + compressed KV latent + RoPE key).
pub const MlaLayerWeights = struct {
    q_a_proj: ?[]const f32 = null,
    q_a_norm: ?[]const f32 = null,
    q_b_proj: []const f32,
    kv_a_proj: []const f32,
    kv_a_norm: []const f32,
    kv_b_proj: []const f32,
    o_proj: []const f32,
};

/// Exact single-token MLA (+ optional DSA sparse index set) forward step over cached KV latents.
pub fn mlaForwardStep(
    gpa: Allocator,
    cfg: MlaConfig,
    heads: u32,
    hidden: u32,
    eps: f32,
    rope_theta: f32,
    w: MlaLayerWeights,
    x: []const f32,
    kv_latent_cache: []f32,
    k_pe_cache: []f32,
    pos: u32,
    selected_positions: ?[]const usize,
    out: []f32,
) !void {
    try cfg.validate();
    if (heads == 0 or hidden == 0) return error.InvalidMlaConfig;
    const h: usize = hidden;
    const nh: usize = heads;
    const qk_nope: usize = cfg.qk_nope_head_dim;
    const qk_rope: usize = cfg.qk_rope_head_dim;
    const qk_dim: usize = cfg.qkHeadDim();
    const vd: usize = cfg.v_head_dim;
    const kv_rank: usize = cfg.kv_lora_rank;
    const seq_len: usize = @as(usize, pos) + 1;
    if (x.len < h or out.len < h) return error.InvalidMlaInput;
    if (kv_latent_cache.len < seq_len * kv_rank or k_pe_cache.len < seq_len * qk_rope) return error.InvalidMlaCache;

    const q_full = try gpa.alloc(f32, nh * qk_dim);
    defer gpa.free(q_full);
    if (cfg.q_lora_rank > 0) {
        const q_a = w.q_a_proj orelse return error.MissingMlaWeight;
        const q_n = w.q_a_norm orelse return error.MissingMlaWeight;
        const qr: usize = cfg.q_lora_rank;
        const q_lat = try gpa.alloc(f32, qr);
        defer gpa.free(q_lat);
        const q_norm = try gpa.alloc(f32, qr);
        defer gpa.free(q_norm);
        matvecRef(q_a, x, qr, h, q_lat);
        rmsNormRef(q_lat, q_n, eps, q_norm);
        matvecRef(w.q_b_proj, q_norm, nh * qk_dim, qr, q_full);
    } else {
        matvecRef(w.q_b_proj, x, nh * qk_dim, h, q_full);
    }
    for (0..nh) |hi| {
        const q_rope_slice = q_full[hi * qk_dim + qk_nope .. hi * qk_dim + qk_dim];
        applyRopeSlice(q_rope_slice, pos, rope_theta);
    }

    const kv_a_out = try gpa.alloc(f32, kv_rank + qk_rope);
    defer gpa.free(kv_a_out);
    matvecRef(w.kv_a_proj, x, kv_rank + qk_rope, h, kv_a_out);
    const dst_lat = kv_latent_cache[@as(usize, pos) * kv_rank .. (@as(usize, pos) + 1) * kv_rank];
    rmsNormRef(kv_a_out[0..kv_rank], w.kv_a_norm, eps, dst_lat);
    const dst_pe = k_pe_cache[@as(usize, pos) * qk_rope .. (@as(usize, pos) + 1) * qk_rope];
    @memcpy(dst_pe, kv_a_out[kv_rank .. kv_rank + qk_rope]);
    applyRopeSlice(dst_pe, pos, rope_theta);

    const active = if (selected_positions) |sp| blk: {
        if (sp.len == 0) {
            @memset(out[0..h], 0.0);
            return;
        }
        for (sp) |s_pos| if (s_pos > pos) return error.InvalidPosition;
        break :blk sp;
    } else blk: {
        const full = try gpa.alloc(usize, seq_len);
        for (0..seq_len) |i| full[i] = i;
        break :blk full;
    };
    defer if (selected_positions == null) gpa.free(active);

    const kv_dec = try gpa.alloc(f32, active.len * nh * (qk_nope + vd));
    defer gpa.free(kv_dec);
    for (active, 0..) |s_pos, ai| {
        const lat = kv_latent_cache[s_pos * kv_rank .. (s_pos + 1) * kv_rank];
        const dst = kv_dec[ai * nh * (qk_nope + vd) .. (ai + 1) * nh * (qk_nope + vd)];
        matvecRef(w.kv_b_proj, lat, nh * (qk_nope + vd), kv_rank, dst);
    }

    const attn_concat = try gpa.alloc(f32, nh * vd);
    defer gpa.free(attn_concat);
    const logits = try gpa.alloc(f32, active.len);
    defer gpa.free(logits);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qk_dim)));

    for (0..nh) |hi| {
        const q_nope = q_full[hi * qk_dim .. hi * qk_dim + qk_nope];
        const q_rope = q_full[hi * qk_dim + qk_nope .. hi * qk_dim + qk_dim];
        var max_l: f32 = -std.math.inf(f32);
        for (active, 0..) |s_pos, ai| {
            const base = (ai * nh + hi) * (qk_nope + vd);
            const k_nope = kv_dec[base .. base + qk_nope];
            const k_pe = k_pe_cache[s_pos * qk_rope .. (s_pos + 1) * qk_rope];
            var dot: f32 = 0.0;
            for (0..qk_nope) |d| dot += q_nope[d] * k_nope[d];
            for (0..qk_rope) |d| dot += q_rope[d] * k_pe[d];
            const sc = dot * scale;
            logits[ai] = sc;
            if (sc > max_l) max_l = sc;
        }
        var sum_e: f32 = 0.0;
        for (0..active.len) |ai| {
            logits[ai] = @exp(logits[ai] - max_l);
            sum_e += logits[ai];
        }
        const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
        const head_out = attn_concat[hi * vd .. (hi + 1) * vd];
        @memset(head_out, 0.0);
        for (0..active.len) |ai| {
            const p = logits[ai] * inv_s;
            const base = (ai * nh + hi) * (qk_nope + vd) + qk_nope;
            for (0..vd) |d| head_out[d] += p * kv_dec[base + d];
        }
    }
    matvecRef(w.o_proj, attn_concat, h, nh * vd, out);
}

/// Bit-exact rollback snapshot for Mamba-2/SSM causal conv1d + recurrent state.
pub const SsmSnapshot = struct {
    conv_buf: []f32,
    ssm_buf: []f32,
    step_pos: u32,

    pub fn deinit(self: *SsmSnapshot, gpa: Allocator) void {
        gpa.free(self.conv_buf);
        gpa.free(self.ssm_buf);
    }
};

/// Mutable recurrent state for one Mamba-2/SSM layer with snapshot/rollback support.
pub const SsmState = struct {
    cfg: SsmConfig,
    conv_buf: []f32,
    ssm_buf: []f32,
    step_pos: u32 = 0,

    pub fn init(gpa: Allocator, cfg: SsmConfig) !SsmState {
        try cfg.validate();
        const conv_len = @as(usize, cfg.conv_kernel - 1) * cfg.convDim();
        const ssm_len = cfg.innerDim() * cfg.state_size;
        const cb = try gpa.alloc(f32, conv_len);
        errdefer gpa.free(cb);
        @memset(cb, 0.0);
        const sb = try gpa.alloc(f32, ssm_len);
        errdefer gpa.free(sb);
        @memset(sb, 0.0);
        return .{ .cfg = cfg, .conv_buf = cb, .ssm_buf = sb };
    }

    pub fn deinit(self: *SsmState, gpa: Allocator) void {
        gpa.free(self.conv_buf);
        gpa.free(self.ssm_buf);
    }

    pub fn snapshot(self: *const SsmState, gpa: Allocator) !SsmSnapshot {
        const cb = try gpa.dupe(f32, self.conv_buf);
        errdefer gpa.free(cb);
        const sb = try gpa.dupe(f32, self.ssm_buf);
        return .{ .conv_buf = cb, .ssm_buf = sb, .step_pos = self.step_pos };
    }

    pub fn restore(self: *SsmState, snap: *const SsmSnapshot) !void {
        if (snap.conv_buf.len != self.conv_buf.len or snap.ssm_buf.len != self.ssm_buf.len) {
            return error.SnapshotSizeMismatch;
        }
        @memcpy(self.conv_buf, snap.conv_buf);
        @memcpy(self.ssm_buf, snap.ssm_buf);
        self.step_pos = snap.step_pos;
    }
};

/// Weights for one Mamba-2/SSM recurrent block.
pub const SsmLayerWeights = struct {
    conv_weight: []const f32,
    conv_bias: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    d_skip: []const f32,
    norm_weight: []const f32,
};

fn siluF32(x: f32) f32 {
    const cx = std.math.clamp(x, -15.0, 15.0);
    return x / (1.0 + @exp(-cx));
}

fn softplusF32(x: f32) f32 {
    if (x > 20.0) return x;
    if (x < -20.0) return @exp(x);
    return @log(1.0 + @exp(x));
}

/// Runs one exact causal Mamba-2/SSM token step updating conv1d + selective scan state in place.
pub fn ssmForwardStep(
    gpa: Allocator,
    state: *SsmState,
    w: SsmLayerWeights,
    z_gate: []const f32,
    xbc_in: []const f32,
    dt_in: []const f32,
    eps: f32,
    y_out: []f32,
) !void {
    const c = state.cfg;
    const conv_dim = c.convDim();
    const d_inner = c.innerDim();
    const k_len: usize = c.conv_kernel;
    const hist: usize = k_len - 1;
    if (xbc_in.len != conv_dim or z_gate.len != d_inner or dt_in.len != c.num_heads or y_out.len != d_inner) {
        return error.InvalidSsmInput;
    }

    const xbc_act = try gpa.alloc(f32, conv_dim);
    defer gpa.free(xbc_act);
    for (0..conv_dim) |ch| {
        var acc: f32 = w.conv_bias[ch];
        for (0..hist) |t| acc += state.conv_buf[t * conv_dim + ch] * w.conv_weight[ch * k_len + t];
        acc += xbc_in[ch] * w.conv_weight[ch * k_len + hist];
        for (0..hist - 1) |t| state.conv_buf[t * conv_dim + ch] = state.conv_buf[(t + 1) * conv_dim + ch];
        state.conv_buf[(hist - 1) * conv_dim + ch] = xbc_in[ch];
        xbc_act[ch] = siluF32(acc);
    }

    const b_off = d_inner;
    const c_off = d_inner + @as(usize, c.n_groups) * c.state_size;
    const heads_per_group = c.num_heads / c.n_groups;
    const d_state: usize = c.state_size;
    const hdim: usize = c.head_dim;

    for (0..c.num_heads) |hi| {
        const g = hi / heads_per_group;
        const dt = softplusF32(dt_in[hi] + w.dt_bias[hi]);
        const a_val = -@exp(w.a_log[hi]);
        const decay = @exp(std.math.clamp(a_val * dt, -30.0, 0.0));
        const b_vec = xbc_act[b_off + g * d_state .. b_off + (g + 1) * d_state];
        const c_vec = xbc_act[c_off + g * d_state .. c_off + (g + 1) * d_state];
        for (0..hdim) |p| {
            const x_val = xbc_act[hi * hdim + p];
            const s_base = (hi * hdim + p) * d_state;
            var y_val: f32 = w.d_skip[hi] * x_val;
            for (0..d_state) |n| {
                const h_new = decay * state.ssm_buf[s_base + n] + dt * b_vec[n] * x_val;
                state.ssm_buf[s_base + n] = h_new;
                y_val += c_vec[n] * h_new;
            }
            y_out[hi * hdim + p] = y_val * siluF32(z_gate[hi * hdim + p]);
        }
    }
    var sum_sq: f32 = 0.0;
    for (y_out) |v| sum_sq += v * v;
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(d_inner)) + eps);
    for (0..d_inner) |i| y_out[i] = y_out[i] * inv_rms * w.norm_weight[i];
    state.step_pos += 1;
}
