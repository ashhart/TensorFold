//! Shared argument structs, encoder state, and EXL3 eligibility helpers for Dory Metal forward.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const exl3 = @import("../../core/exl3_projection.zig");
const config = @import("config.zig");
const schedule = @import("schedule.zig");
const model = @import("metal_model.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");

pub const Config = config.Config;
pub const Model = model.Model;
pub const Glue = model.Glue;

pub const eps: f32 = 1e-6;

pub const B = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};

pub fn b(buf: mtl.Buffer) B {
    return .{ .buf = buf, .off = 0 };
}

pub fn bo(buf: mtl.Buffer, off: usize) B {
    return .{ .buf = buf, .off = off };
}

pub const DoryArgs = extern struct {
    rows: u32,
    width: u32,
    extra: u32 = 0,
    stride: u32 = 0,
    scale: f32 = 0,
    eps: f32 = eps,
};

pub const DoryKvCopyArgs = extern struct {
    p0: u32,
    rows: u32,
    kv_dim: u32,
    n_caches: u32,
};

pub const DoryKvCopyPair = extern struct {
    src_k_el: u64,
    dst_k_el: u64,
    src_v_el: u64,
    dst_v_el: u64,
    ring: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(DoryKvCopyArgs) == 16);
    std.debug.assert(@sizeOf(DoryKvCopyPair) == 40);
}

pub const EmbedExl3Args = extern struct {
    rows: u32,
    width: u32,
    halves: u32,
    codebook: u32,
};

pub const QkArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos: u32,
    ring: u32,
    q_stride: u32,
    kv_stride: u32,
    eps: f32,
    row_off: u32 = 0,
    split_k: u32 = 1,
    plane_rows: u32 = 0,
};

pub const VecArgs = extern struct {
    rows: u32,
    pos: u32,
    heads: u32,
    groups: u32,
    ring: u32,
    window: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
    eps: f32 = 0,
};

pub const max_batch_segs: usize = 64;

pub const SegDesc = extern struct {
    k_ptr: u64,
    v_ptr: u64,
    p0: u32,
    rows: u32,
    row_off: u32,
    ring: u32,
    first: u32,
    blocks: u32,
    chunk: u32,
    pad: u32 = 0,
};

pub const QkBatchArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    q_stride: u32,
    kv_stride: u32,
    n_segs: u32,
    eps: f32,
    split_k: u32 = 1,
    plane_rows: u32 = 0,
    pad: u32 = 0,
};

pub const VecBatchArgs = extern struct {
    heads: u32,
    groups: u32,
    window: u32,
    max_blocks: u32,
    n_segs: u32,
    row_stride: u32,
    scale: f32,
    eps: f32 = 0,
};

pub const PaMergeGateArgs = extern struct {
    rows: i32,
    n_splits: i32,
    eps: f32,
    pad: f32 = 0,
};

pub const PromptSplitArgs = extern struct {
    r: i32,
    p0: i32,
    first_split: i32,
    n_splits: i32,
    kv_chunk: i32,
    pad: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(SegDesc) == 48);
    std.debug.assert(@sizeOf(QkBatchArgs) == 40);
    std.debug.assert(@sizeOf(VecBatchArgs) == 32);
    std.debug.assert(@sizeOf(PaMergeGateArgs) == 16);
}
pub const MvArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
};

pub const Fp8MatmulArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    kb: u32,
    row_block: u32,
    scale_dtype: u32,
    x_stride: u32,
    y_stride: u32,
};

pub const Fp8HeadArgs = extern struct {
    rows: u32,
    vocab: u32,
    k: u32,
    kb: u32,
    row_block: u32,
    scale_dtype: u32,
    part_stride: u32,
    flags: u32,
};

pub const FusedAttnGateArgs = extern struct {
    total_rows: u32,
    heads: u32,
    kv_heads: u32,
    window: u32,
    n_segs: u32,
    split_k: u32,
    plane_rows: u32,
    pad: u32 = 0,
    scale: f32,
    eps: f32,
    q_f_off: u64,
    k_f_off: u64,
    v_f_off: u64,
    g_f_off: u64,
    row_off: [8]u32 = @splat(0),
    rows: [8]u32 = @splat(0),
    pos: [8]u32 = @splat(0),
    ring: [8]u32 = @splat(0),
    chunk: [8]u32 = @splat(0),
    first: [8]u32 = @splat(0),
    v_elem_off: [8]u64 = @splat(0),
};

pub const Exl3RotInArgs = extern struct {
    rows: u32,
    k: u32,
};

pub const Exl3NaxArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
    ks: u64,
    ns: u64,
};

pub const Fp16GemmArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    swz: u32,
    tn: u32,
    tm: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const Exl3QkvgArgs = extern struct {
    rows: u32,
    k: u32,
    nq: u32,
    nk: u32,
    nv: u32,
    ng: u32,
    ksq: u64,
    ksk: u64,
    ksv: u64,
    ksg: u64,
    ns: u64,
};

pub const Exl3GuArgs = extern struct {
    rows: u32,
    k: u32,
    ng: u32,
    nu: u32,
    ksg: u64,
    ksu: u64,
    ns: u64,
};

pub const Exl3RotOutArgs = extern struct {
    rows: u32,
    n0: u32,
    n1: u32 = 0,
    n2: u32 = 0,
    n3: u32 = 0,
};

pub const Exl3M3Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    meta: u32,
    ks: u64,
    ns: u64,
};

pub const Exl3M3GuArgs = extern struct {
    rows: u32,
    k: u32,
    ng: u32,
    nu: u32,
    meta_g: u32,
    meta_u: u32,
    ksg: u64,
    ksu: u64,
    nsg: u64,
    nsu: u64,
};

pub const Exl3M3QkvgArgs = extern struct {
    rows: u32,
    k: u32,
    nq: u32,
    nk: u32,
    nv: u32,
    ng: u32,
    meta_q: u32,
    meta_k: u32,
    meta_v: u32,
    meta_g: u32,
    ksq: u64,
    ksk: u64,
    ksv: u64,
    ksg: u64,
    nsq: u64,
    nsk: u64,
    nsv: u64,
    nsg: u64,
};

pub const InlineTap = struct {
    dst: B,
    n_taps: usize,
    tap_idx: usize,
};

pub fn tapIndexAt(taps: []const u32, step_idx: usize) ?usize {
    for (taps, 0..) |ts, ti| {
        if (ts == step_idx) return ti;
    }
    return null;
}

pub fn exl3NaxEligible(m: exl3.Matrix) bool {
    return model.Exl3NaxPipes.bitsIndex(m.width.halves) != null and
        m.codebook == .mcg and
        m.suh_format == .f16 and
        m.svh_format == .f16 and
        m.bias == null and
        (m.trellis.offset % 4 == 0) and
        (m.nStride() % 4 == 0) and
        ((m.kStride() catch return false) % 4 == 0);
}

/// True when `m` matches the fast Metal 3 simdgroup_matrix EXL3 (K=3/4/5 + generic, f16 scales, 4B-aligned) contract.
pub fn exl3M3Eligible(m: exl3.Matrix) bool {
    return m.width.halves >= 2 and
        m.width.halves <= 16 and
        m.suh_format == .f16 and
        m.svh_format == .f16 and
        m.bias == null and
        (m.n % 32 == 0) and
        (m.k % 128 == 0) and
        (m.trellis.offset % 4 == 0) and
        (m.nStride() % 4 == 0) and
        ((m.kStride() catch return false) % 4 == 0);
}

pub const Exl3FusedKind = enum { none, nax, m3 };

pub fn attnFusedKind(m: *const Model, a: wts.Attn) Exl3FusedKind {
    const c = m.config;
    if (!a.shared_qkvg_suh or c.head_dim != 256 or c.qDim() > 4096 or c.hidden > 4096) return .none;
    if (a.q != .exl3 or a.k != .exl3 or a.v != .exl3 or a.g != .exl3 or a.o != .exl3) return .none;
    const q = a.q.exl3;
    const k = a.k.exl3;
    const v = a.v.exl3;
    const g = a.g.exl3;
    const o = a.o.exl3;
    if (m.exl3_nax != null and
        exl3NaxEligible(q) and exl3NaxEligible(k) and exl3NaxEligible(v) and exl3NaxEligible(g) and exl3NaxEligible(o) and
        q.nStride() == k.nStride() and q.nStride() == v.nStride() and q.nStride() == g.nStride())
    {
        return .nax;
    }
    if (m.exl3_m3 != null and
        exl3M3Eligible(q) and exl3M3Eligible(k) and exl3M3Eligible(v) and exl3M3Eligible(g) and exl3M3Eligible(o))
    {
        return .m3;
    }
    return .none;
}

pub fn mlpFusedKind(m: *const Model, p: wts.Mlp) Exl3FusedKind {
    const c = m.config;
    if (!p.shared_gu_suh or c.intermediate > 7168 or c.hidden > 4096) return .none;
    if (p.gate != .exl3 or p.up != .exl3 or p.down != .exl3) return .none;
    const g = p.gate.exl3;
    const u = p.up.exl3;
    const dn = p.down.exl3;
    if (m.exl3_nax != null and
        exl3NaxEligible(g) and exl3NaxEligible(u) and exl3NaxEligible(dn) and
        g.nStride() == u.nStride())
    {
        return .nax;
    }
    if (m.exl3_m3 != null and
        exl3M3Eligible(g) and exl3M3Eligible(u) and exl3M3Eligible(dn))
    {
        return .m3;
    }
    return .none;
}

pub fn subSharedSuh(m: *const Model, sub_idx: usize) ?exl3.View {
    switch (m.weights.subs[sub_idx]) {
        .attn => |a| return if (attnFusedKind(m, a) != .none) a.q.exl3.suh else null,
        .mlp => |p| return if (mlpFusedKind(m, p) != .none) p.gate.exl3.suh else null,
    }
}

pub fn nextSubSuh(m: *const Model, sched: *const schedule.Schedule, step_idx: usize, leave: bool) ?exl3.View {
    if (leave or step_idx + 1 >= sched.len) return null;
    const next_step = sched.slice()[step_idx + 1];
    if (next_step.enter) return null;
    return subSharedSuh(m, next_step.sub);
}

/// One contiguous run of tokens belonging to one stream cache at starting position `p0`.
pub const Segment = struct {
    cache: *st.Cache,
    p0: usize,
    rows: usize,
    /// Row offset inside `cache.r1_prefix_*` buffers (`0..window_rows - rows`) for 2DSD prefix save/reuse.
    r1_prefix_off: usize = 0,
    /// Optional explicit outer-accepted watermark to sync into isolated r1 output caches before running (when > 0).
    r1_sync_end: usize = 0,
};

/// Per-launch GPU sampling metadata for `tf_dory_sample_full` (bound inline via setBytes, async-CB safe).
pub const SampleSpec = struct {
    seeds: []const u32,
    positions: []const u32,
    cfgs: []const f32,
    kcap: []const u32,
    mask: ?mtl.Buffer = null,
    mask_words: u32 = 0,
    scratch: mtl.Buffer,
};

/// Per-row FP32 GPU sampling spec for `SamplePipes` (`encodeSampleDraws`, used by NAX folded FP32 heads).
pub const DrawSpec = struct {
    sampling: ?lanes.Sampling,
    position: u64,
};

pub const DrawMode = enum { greedy, full, topk, rule_1024 };

pub fn drawMode(spec: DrawSpec, vocab: u32) DrawMode {
    const sd = spec.sampling orelse return .greedy;
    if (sd.temperature <= 0) return .greedy;
    if (lanes.gpu_full.fullVocabulary(sd)) return .full;
    if (sd.top_k <= st.sample_kmax and vocab >= st.sample_slices and vocab <= st.sample_slices * 512 * 16) return .topk;
    return .rule_1024;
}

/// Encodes contiguous runs of GPU greedy argmax or bit-exact keyed-Gumbel FP32 sampling into `out_ids`.
pub const Options = struct {
    /// First row index (in concatenated segments) to project through lm_head.
    head0: usize = 0,
    /// Number of rows to project through lm_head (0 skips lm_head).
    heads: usize = 1,
    /// Optional GPU token-id buffer (replaces copying host tokens into s.ids).
    ids: ?B = null,
    /// Optional precomputed BF16 embeddings (`[total_rows, hidden]`) bypassing or splicing `embed()`.
    embeds_src: ?B = null,
    /// Optional per-row u8 mask (`[total_rows]`): non-zero rows splice from `embeds_src`, zero rows keep `embed()`.
    embeds_mask: ?B = null,
    /// Optional destination buffer for FP32 logits (defaults to s.logits).
    logits_dst: ?B = null,
    /// Optional destination buffer for GPU argmax or sampled token id(s) (`u32 [heads]`).
    argmax_dst: ?B = null,
    /// Optional BF16-raw GPU sampler spec (`tf_dory_sample_full`, zero FP32 logits allocation, grammar masks).
    sample: ?*const SampleSpec = null,
    /// Optional per-row FP32 GPU sampling specs.
    sample_draws: ?[]const DrawSpec = null,
    /// Force decode attention even for rows > batch_rows (for exact decode==prefill tests).
    force_decode_attn: bool = false,
    /// Optional destination buffer for tapped hidden states (`bf16 [rows, taps, hidden]`).
    taps_dst: ?B = null,
    /// Optional override for tap virtual step indices (e.g. `r1_taps` when `loops_override == 1`).
    tap_steps_override: ?[]const u32 = null,
    /// Optional override for recurrent loop count (`1..m.config.loops`) for inner 2DSD cascade.
    loops_override: ?usize = null,
    /// Route output-block KV caches to isolated `cache.r1_out_start` slots instead of `cache.out_start`.
    isolate_r1_out: bool = false,
    /// Start recurrent execution at loop `start_loop` (1 reuses saved `input + loop 0` prefix).
    start_loop: usize = 0,
    /// Save `s.input`, `s.state`, and input-block taps into `seg.cache.r1_prefix_*` after loop 0.
    save_r1_prefix: bool = false,
    /// Copy written rows from `r2` output KV slots into isolated `r1` output KV slots at end of pass.
    sync_r1_out: bool = false,
    /// When true and argmax_dst != null, skip writing FP32 logits and run fused argmax or GPU sampler.
    skip_logits: bool = false,
    /// When true, gather each segment's final row into `heads == segments.len` head logits (batched prefill).
    seg_last_heads: bool = false,
    /// When true, run unfused loop boundaries and separate tap writes (for fused-vs-unfused parity checks).
    disable_loop_fusion: bool = false,
};

pub fn chunkThreads(width: usize, max_width: usize) usize {
    if (width >= 128 and width % 128 == 0 and width <= max_width) {
        const chunks: usize = width / 128;
        return if (chunks >= 32) 1024 else chunks * 32;
    }
    return 256;
}

pub fn allFusedExl3(m: *const Model) bool {
    if (m.exl3_nax == null and m.exl3_m3 == null) return false;
    for (m.weights.subs) |sub| switch (sub) {
        .attn => |a| if (attnFusedKind(m, a) == .none) return false,
        .mlp => |p| if (mlpFusedKind(m, p) == .none) return false,
    };
    return true;
}

pub const AttnOut = enum { raw, gated_done, rot_done };

pub const SkvPlan = struct { kv_blocks: usize, n_splits: usize };

pub const FusedPaMerge = struct {
    sig_buf: mtl.Buffer,
    sig_off: usize,
    o_suh: exl3.View,
    rot_buf: mtl.Buffer,
    rot_off: usize,
};

pub fn skvPlan(full: bool, window: usize, p0: usize, rows: usize, part_slots: usize) ?SkvPlan {
    if (rows < 8 or rows > 512 or p0 + rows < 512) return null;
    if (!full and window < 256) return null;
    const lo_kb: usize = if (full) 0 else ((p0 + 1) -| window) / 128;
    const hi_kb: usize = (p0 + rows - 1) / 128;
    const total_kb: usize = hi_kb - lo_kb + 1;
    var kv_blocks: usize = if (!full) 1 else if (p0 >= 4096) 16 else if (p0 >= 1024) 2 else 1;
    var n_splits: usize = (total_kb + kv_blocks - 1) / kv_blocks;
    while (n_splits >= 2 and (n_splits > 64 or rows * n_splits > part_slots)) {
        kv_blocks *= 2;
        n_splits = (total_kb + kv_blocks - 1) / kv_blocks;
    }
    if (n_splits < 2 or rows * n_splits > part_slots) return null;
    return .{ .kv_blocks = kv_blocks, .n_splits = n_splits };
}

pub const Exl3QkvSums = struct {
    buf: mtl.Buffer,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_g: usize = 0,
    sk: u32 = 1,
    plane_rows: usize = 0,
    live_end: usize = 0,
};

pub const Enc = struct {
    e: mtl.ComputeEncoder,
    m: *const Model,
    s: *st.Scratch,
    force_decode_attn: bool,
    concurrent: bool = true,
    fast_m1: bool = false,

    pub inline fn barrier(x: Enc) void {
        if (x.concurrent) x.e.barrier();
    }

    pub fn exl3Scratch(x: Enc) !exl3.View {
        const buf = x.s.exl3 orelse return error.MissingExl3Scratch;
        return .{ .buffer = buf, .offset = 0 };
    }
};
