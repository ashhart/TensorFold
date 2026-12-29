//! DeepSeek-V4.1 batch-invariance policy, row-count sensitivity audit table and canonical dispatch verifier.
const std = @import("std");

pub const decode_buckets = blk: {
    const rows = @import("rowtab.zig").buckets;
    var all: [rows.len]i64 = undefined;
    for (rows, 0..) |n, i| all[i] = n;
    break :blk all;
};
pub const cohort_widths = [_]u8{ 1, 2, 4, 8 };

/// Opt-in batch-invariance controls; off by default so serving paths keep zero overhead until enabled.
pub const Config = struct {
    batch_invariant: bool = false,
    pin_attn_split: u32 = 1,
    pin_router_tile: i64 = 1,
    disable_release_grouped_dense: bool = true,
    disable_lin2_two_tile: bool = true,
    disable_coal4: bool = true,
    disable_joint_width_coupling: bool = false,

    pub fn invariant() Config {
        return .{ .batch_invariant = true };
    }

    pub fn invariantStrict() Config {
        return .{ .batch_invariant = true, .disable_joint_width_coupling = true };
    }
};

/// Row-count-sensitive kernel and scheduler surfaces audited in DeepSeek-V4.1.
pub const Surface = enum {
    attn_split_cluster,
    release_dense_grouped_splitk,
    release_dense_tile,
    exl3_dense_lin2,
    pfdense_heuristic,
    router_gemv_tile,
    moe_grouped_expert,
    release_moe_tile,
    mhc_wide_boundary,
    split_kv_exchange,
    indexer_row_block,
    joint_draft_pricing,
    plain_streams_cutoff,
    row_bucket_pad,
};

/// How a surface perturbs solo vs concurrent outputs when row count M varies.
pub const Sensitivity = enum {
    reduction_order_switch,
    dispatch_path_switch,
    window_width_amplifier,
};

/// One audited row-count-sensitive site with its legacy threshold and canonical invariant rule.
pub const AuditItem = struct {
    surface: Surface,
    sensitivity: Sensitivity,
    threshold_rows: u32,
    location: []const u8,
    default_rule: []const u8,
    invariant_rule: []const u8,
};

/// Complete audit registry of DeepSeek-V4.1 row-count-dependent dispatch and accumulation surfaces.
pub const audit_surfaces = [_]AuditItem{
    .{
        .surface = .attn_split_cluster,
        .sensitivity = .reduction_order_switch,
        .threshold_rows = 2,
        .location = "block_index.zig:38, block_attn.zig:341, kernels_shapes.zig:96",
        .default_rule = "split=4 cluster for R<=2, split=1 single-CTA for R>=3",
        .invariant_rule = "pin split=1 across all decode row counts",
    },
    .{
        .surface = .release_dense_grouped_splitk,
        .sensitivity = .reduction_order_switch,
        .threshold_rows = 16,
        .location = "release_dense.zig:92, release_proj.cu:121",
        .default_rule = "grouped mxfp4/fp8 with s=1 for m<=16, split-K s=split(k,n) for m>16",
        .invariant_rule = "bypass grouped s=1 shortcut so every m uses split(k,n)",
    },
    .{
        .surface = .release_dense_tile,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "kernels_release.zig:101, release_proj.cu:7",
        .default_rule = "Decode(16x64,KB=128) m<=16, Mid(64x64,KB=64) m<=64, Prompt m>64",
        .invariant_rule = "pin decode 16x64 staged tile across decode widths",
    },
    .{
        .surface = .exl3_dense_lin2,
        .sensitivity = .reduction_order_switch,
        .threshold_rows = 16,
        .location = "exl3_block_lin2.zig:58, exl3_block_dense.zig:348,412",
        .default_rule = "two-tile/cluster lanes2/lanesc for 17<=M<=32 vs 1-tile for M<=16",
        .invariant_rule = "disable two-tile and cluster-smem split-K reduction",
    },
    .{
        .surface = .pfdense_heuristic,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 32,
        .location = "kernels_shapes.zig:414",
        .default_rule = "BM in {128,64,32} selected by wave efficiency over M",
        .invariant_rule = "pin single fixed BM tile cfg independent of M",
    },
    .{
        .surface = .router_gemv_tile,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "block_wide.zig:155, block_moe.zig:167, release_moe.zig:46",
        .default_rule = "narrow(ceilPow2(n),2,0) + folded group n<=16 vs wide(16,8,2) n>16",
        .invariant_rule = "pin narrow(rt=1,nw=2,ew=0) with standalone group for all n",
    },
    .{
        .surface = .moe_grouped_expert,
        .sensitivity = .reduction_order_switch,
        .threshold_rows = 2,
        .location = "block_moe.zig:244, coal4.zig:71",
        .default_rule = "expert-grouped multi-row tiles and optional coal4 free-riding for R>=2",
        .invariant_rule = "per-row canonical expert reduction and coal4 disabled",
    },
    .{
        .surface = .release_moe_tile,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "kernels_release_ex.zig:144, release_moe_tile.cuh:11",
        .default_rule = "decode 16x32 when m*topk<=16*nslots else prompt 64x64",
        .invariant_rule = "pin decode 16x32 expert tile for all decode windows",
    },
    .{
        .surface = .mhc_wide_boundary,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "block_moe.zig:29, block_wide.zig:44,77",
        .default_rule = "mhc_cuda n<=16, Triton SPLIT=true 17..32, SPLIT=false 33..64",
        .invariant_rule = "pin canonical unsplit per-row mHC path across 1..64 rows",
    },
    .{
        .surface = .split_kv_exchange,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "block_attn.zig:107, kv/split.zig:454",
        .default_rule = "kx_dense n<=16 vs kx_union n>16 and nbytes-gated compact/dedup",
        .invariant_rule = "force dense uncompacted exchange independent of batch rows",
    },
    .{
        .surface = .indexer_row_block,
        .sensitivity = .dispatch_path_switch,
        .threshold_rows = 16,
        .location = "block_index.zig:70,121,179, batch.zig:246",
        .default_rule = "row-blocking past index_budget and peer max-pos context bucketing",
        .invariant_rule = "per-row visible bound independent of peer context length",
    },
    .{
        .surface = .joint_draft_pricing,
        .sensitivity = .window_width_amplifier,
        .threshold_rows = 2,
        .location = "draft/depth.zig:312, draft/joint.zig:30,68",
        .default_rule = "peer-coupled jointRate and fairness weights vary k across cohorts",
        .invariant_rule = "target invariant to k; strict mode also decouples per-slot depth",
    },
    .{
        .surface = .plain_streams_cutoff,
        .sensitivity = .window_width_amplifier,
        .threshold_rows = 3,
        .location = "draft/policy.zig:94, draft/lanes.zig:401, serve_lanes.zig:167",
        .default_rule = "cuts all drafts to k=0 once active windows >= plain_streams (3)",
        .invariant_rule = "target invariant to k=0 vs k>0; strict mode disables cutoff",
    },
    .{
        .surface = .row_bucket_pad,
        .sensitivity = .window_width_amplifier,
        .threshold_rows = 2,
        .location = "rowtab.zig:5,19, batch.zig:230, batch_target.zig:73",
        .default_rule = "pads mixed-slot sum(1+k_i) into buckets 1..64",
        .invariant_rule = "dispatch invariant across every bucket 1..64 and padding count",
    },
};

pub const ReleaseTileSize = enum { decode, mid, prompt };
pub const MoeGroupMode = enum { grouped_by_expert, per_row_canonical };
pub const MhcPath = enum { cuda_decode, wide_triton_split, wide_triton_unsplit, mhc_pf, per_row_canonical };
pub const JointDepthMode = enum { solo_only, joint_rate, joint_fair, independent_per_stream };

pub const DispatchInput = struct {
    r1: bool = true,
    release_fp8: bool = true,
    allow_fp8_grp: bool = true,
    lin2_enabled: bool = false,
    coal4_enabled: bool = false,
    mhc_pf_rows: i64 = 0,
    joint_mode: u2 = 2,
    plain_streams: usize = 3,
    cohort_streams: usize = 1,
    topk: usize = 6,
    nslots_experts: usize = 384,
};

pub const DispatchPlan = struct {
    attn_split: u32,
    release_grouped_dense: bool,
    release_dense_size: ReleaseTileSize,
    release_moe_size: ReleaseTileSize,
    router_cfg: [3]i64,
    router_fold_group: bool,
    moe_group_mode: MoeGroupMode,
    mhc_path: MhcPath,
    split_kv_dense: bool,
    allow_lin2_two_tile: bool,
    allow_coal4: bool,
    joint_depth_mode: JointDepthMode,
    plain_cutoff_active: bool,
};

/// Legacy attention split: 4 CTAs/chunk for R<=2, 1 above; invariant mode pins to 1.
pub fn attnSplit(rows: i64, batch_invariant: bool) i64 {
    if (batch_invariant) return 1;
    return if (rows <= 2) 4 else 1;
}

/// Legacy router config: ceilPow2(n) narrow <=16, wide(16,8,2) >16; invariant mode pins narrow(1,2,0).
pub fn routerCfg(rows: i64, batch_invariant: bool) [3]i64 {
    if (batch_invariant) return .{ 1, 2, 0 };
    if (rows > 16) return .{ 16, 8, 2 };
    const clamped: u64 = @intCast(@max(rows, 1));
    const t = std.math.ceilPowerOfTwo(u64, clamped) catch 16;
    return .{ @intCast(t), 2, 0 };
}

/// Whether router tail grouping folds into narrow_kernel; disabled in invariant mode to avoid R=16 switches.
pub fn routerFoldGroup(fold: bool, rc: [3]i64, expert_total: i64, batch_invariant: bool) bool {
    if (batch_invariant) return false;
    return fold and rc[2] == 0 and expert_total <= 512;
}

/// Whether release_dense may take the m<=16 unsplit (s=1) grouped projection shortcut.
pub fn allowReleaseGroupedDense(rows: i64, batch_invariant: bool) bool {
    if (batch_invariant) return false;
    return rows <= 16;
}

/// Resolves all row-count-sensitive DeepSeek-V4.1 dispatch choices for a decode window of `rows`.
pub fn resolveDispatch(rows: i64, cfg: Config, opts: DispatchInput) DispatchPlan {
    const r: i64 = @max(rows, 1);
    const m: usize = @intCast(r);
    if (cfg.batch_invariant) {
        const jmode: JointDepthMode = if (cfg.disable_joint_width_coupling)
            .independent_per_stream
        else switch (opts.joint_mode) {
            0 => .solo_only,
            1 => .joint_rate,
            else => .joint_fair,
        };
        return .{
            .attn_split = if (opts.r1 or opts.release_fp8) cfg.pin_attn_split else 0,
            .release_grouped_dense = !cfg.disable_release_grouped_dense and opts.allow_fp8_grp and r <= 16,
            .release_dense_size = .decode,
            .release_moe_size = .decode,
            .router_cfg = .{ cfg.pin_router_tile, 2, 0 },
            .router_fold_group = false,
            .moe_group_mode = .per_row_canonical,
            .mhc_path = .per_row_canonical,
            .split_kv_dense = true,
            .allow_lin2_two_tile = !cfg.disable_lin2_two_tile and opts.lin2_enabled and r > 16 and r <= 32,
            .allow_coal4 = !cfg.disable_coal4 and opts.coal4_enabled and r >= 2,
            .joint_depth_mode = jmode,
            .plain_cutoff_active = !cfg.disable_joint_width_coupling and opts.plain_streams > 0 and opts.cohort_streams >= opts.plain_streams,
        };
    }
    const rc = routerCfg(r, false);
    const mhc_path: MhcPath = if (opts.mhc_pf_rows > 0 and r >= opts.mhc_pf_rows and r <= 64)
        .mhc_pf
    else if (r <= 16)
        .cuda_decode
    else if (r <= 32)
        .wide_triton_split
    else
        .wide_triton_unsplit;
    const rel_size: ReleaseTileSize = if (m <= 16) .decode else if (m <= 64) .mid else .prompt;
    const rel_moe_size: ReleaseTileSize = if (m * opts.topk <= 16 * opts.nslots_experts) .decode else .prompt;
    const jmode: JointDepthMode = switch (opts.joint_mode) {
        0 => .solo_only,
        1 => .joint_rate,
        else => .joint_fair,
    };
    return .{
        .attn_split = if (opts.r1 or opts.release_fp8) @intCast(attnSplit(r, false)) else 0,
        .release_grouped_dense = opts.release_fp8 and opts.allow_fp8_grp and r <= 16,
        .release_dense_size = rel_size,
        .release_moe_size = rel_moe_size,
        .router_cfg = rc,
        .router_fold_group = routerFoldGroup(true, rc, 385, false),
        .moe_group_mode = if (r >= 2) .grouped_by_expert else .per_row_canonical,
        .mhc_path = mhc_path,
        .split_kv_dense = r <= 16,
        .allow_lin2_two_tile = opts.lin2_enabled and r > 16 and r <= 32,
        .allow_coal4 = opts.coal4_enabled and r >= 2,
        .joint_depth_mode = jmode,
        .plain_cutoff_active = opts.plain_streams > 0 and opts.cohort_streams >= opts.plain_streams,
    };
}

/// First row-count-dependent dispatch mismatch discovered when sweeping `widths` against `widths[0]`.
pub const DispatchDivergence = struct {
    baseline_rows: i64,
    diverging_rows: i64,
    surface: Surface,
};

/// Returns the first diverging kernel surface between two resolved dispatch plans, or null if identical.
pub fn firstDivergingSurface(solo: DispatchPlan, batch: DispatchPlan) ?Surface {
    if (solo.attn_split != batch.attn_split) return .attn_split_cluster;
    if (solo.release_grouped_dense != batch.release_grouped_dense) return .release_dense_grouped_splitk;
    if (solo.release_dense_size != batch.release_dense_size) return .release_dense_tile;
    if (solo.release_moe_size != batch.release_moe_size) return .release_moe_tile;
    if (!std.mem.eql(i64, &solo.router_cfg, &batch.router_cfg) or solo.router_fold_group != batch.router_fold_group) return .router_gemv_tile;
    if (solo.moe_group_mode != batch.moe_group_mode or solo.allow_coal4 != batch.allow_coal4) return .moe_grouped_expert;
    if (solo.mhc_path != batch.mhc_path) return .mhc_wide_boundary;
    if (solo.split_kv_dense != batch.split_kv_dense) return .split_kv_exchange;
    if (solo.allow_lin2_two_tile != batch.allow_lin2_two_tile) return .exl3_dense_lin2;
    if (solo.joint_depth_mode != batch.joint_depth_mode) return .joint_draft_pricing;
    if (solo.plain_cutoff_active != batch.plain_cutoff_active) return .plain_streams_cutoff;
    return null;
}

/// True when two dispatch plans execute identical reduction orders and kernel paths across row counts.
pub fn isRowCountInvariant(solo: DispatchPlan, batch: DispatchPlan) bool {
    return firstDivergingSurface(solo, batch) == null;
}

/// Sweeps `widths` against `widths[0]` and returns the first row-count-dependent dispatch switch, if any.
pub fn verifyDispatchInvariance(cfg: Config, opts: DispatchInput, widths: []const i64) ?DispatchDivergence {
    if (widths.len < 2) return null;
    const base = resolveDispatch(widths[0], cfg, opts);
    for (widths[1..]) |w| {
        const cur = resolveDispatch(w, cfg, opts);
        if (firstDivergingSurface(base, cur)) |surface| {
            return .{ .baseline_rows = widths[0], .diverging_rows = w, .surface = surface };
        }
    }
    return null;
}

/// Exact bit-level ULP distance between two finite IEEE-754 f32 values; NaN/Inf returns maxInt(u32).
pub fn ulpDiff(a: f32, b: f32) u32 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
        return if (@as(u32, @bitCast(a)) == @as(u32, @bitCast(b))) 0 else std.math.maxInt(u32);
    }
    const ia = orderedBits(a);
    const ib = orderedBits(b);
    return if (ia >= ib) ia - ib else ib - ia;
}

fn orderedBits(x: f32) u32 {
    const u: u32 = @bitCast(x);
    return if ((u & 0x8000_0000) != 0) ~u else u ^ 0x8000_0000;
}

pub const top_k: usize = 4;

/// Committed per-step token and top-k logits captured from a DeepSeek-V4.1 forward.
pub const StepRecord = struct {
    token: u32 = 0,
    top1_logit: f32 = 0,
    topk_ids: [top_k]u32 = @splat(0),
    topk_logits: [top_k]f32 = @splat(0),
    row_bucket: u32 = 1,
    cohort_active: u8 = 1,
};

/// Per-stream committed trace backed by caller-owned storage.
pub const StreamTrace = struct {
    stream_id: []const u8 = "reference",
    steps: []StepRecord,
    count: usize = 0,
    reason_tag: u8 = 0,

    pub fn reset(t: *StreamTrace, id: []const u8) void {
        t.stream_id = id;
        t.count = 0;
        t.reason_tag = 0;
    }

    pub fn verifyEmitted(t: *const StreamTrace, emitted: []const u32) !void {
        if (t.count != emitted.len or t.count > t.steps.len) return error.TraceCountMismatch;
        for (t.steps[0..t.count], emitted) |rec, token| {
            if (rec.token != token) return error.TraceTokenMismatch;
        }
    }

    pub fn push(t: *StreamTrace, rec: StepRecord) !void {
        if (t.count >= t.steps.len) return error.TraceBufferTooSmall;
        t.steps[t.count] = rec;
        t.count += 1;
    }
};

pub const DivergenceKind = enum {
    token_mismatch,
    top1_logit_bits,
    topk_id_mismatch,
    topk_logit_bits,
    step_count_mismatch,
    stop_reason_mismatch,
};

/// Exact first divergence between solo and cohort execution for one stream.
pub const Divergence = struct {
    stream_id: []const u8,
    step: usize,
    cohort_width: u8,
    token_solo: u32,
    token_cohort: u32,
    max_abs_diff: f32,
    max_ulp_diff: u32,
    solo_bucket: u32,
    cohort_bucket: u32,
    kind: DivergenceKind,
};

fn stepDiv(id: []const u8, step: usize, w: u8, a: StepRecord, b: StepRecord, d: f32, u: u32, k: DivergenceKind) Divergence {
    return .{
        .stream_id = id,
        .step = step,
        .cohort_width = w,
        .token_solo = a.token,
        .token_cohort = b.token,
        .max_abs_diff = d,
        .max_ulp_diff = u,
        .solo_bucket = a.row_bucket,
        .cohort_bucket = b.row_bucket,
        .kind = k,
    };
}

/// Compares solo and cohort committed traces bit-for-bit across token IDs and top-1/top-k logits.
pub fn compareTraces(solo: *const StreamTrace, cohort: *const StreamTrace, cohort_width: u8) ?Divergence {
    const shared = @min(solo.count, cohort.count);
    for (0..shared) |step| {
        const a = solo.steps[step];
        const b = cohort.steps[step];
        var max_abs: f32 = @abs(a.top1_logit - b.top1_logit);
        var max_ulp: u32 = ulpDiff(a.top1_logit, b.top1_logit);
        var topk_id_diff = false;
        var topk_bit_diff = false;
        for (0..top_k) |k| {
            const d = @abs(a.topk_logits[k] - b.topk_logits[k]);
            const u = ulpDiff(a.topk_logits[k], b.topk_logits[k]);
            if (d > max_abs) max_abs = d;
            if (u > max_ulp) max_ulp = u;
            if (a.topk_ids[k] != b.topk_ids[k]) topk_id_diff = true;
            if (@as(u32, @bitCast(a.topk_logits[k])) != @as(u32, @bitCast(b.topk_logits[k]))) topk_bit_diff = true;
        }
        if (a.token != b.token) return stepDiv(solo.stream_id, step, cohort_width, a, b, max_abs, max_ulp, .token_mismatch);
        if (@as(u32, @bitCast(a.top1_logit)) != @as(u32, @bitCast(b.top1_logit)))
            return stepDiv(solo.stream_id, step, cohort_width, a, b, max_abs, max_ulp, .top1_logit_bits);
        if (topk_id_diff) return stepDiv(solo.stream_id, step, cohort_width, a, b, max_abs, max_ulp, .topk_id_mismatch);
        if (topk_bit_diff) return stepDiv(solo.stream_id, step, cohort_width, a, b, max_abs, max_ulp, .topk_logit_bits);
    }
    if (solo.count != cohort.count) {
        const absent = std.math.maxInt(u32);
        return .{
            .stream_id = solo.stream_id,
            .step = shared,
            .cohort_width = cohort_width,
            .token_solo = if (shared < solo.count) solo.steps[shared].token else absent,
            .token_cohort = if (shared < cohort.count) cohort.steps[shared].token else absent,
            .max_abs_diff = 0,
            .max_ulp_diff = 0,
            .solo_bucket = if (shared < solo.count) solo.steps[shared].row_bucket else 0,
            .cohort_bucket = if (shared < cohort.count) cohort.steps[shared].row_bucket else 0,
            .kind = .step_count_mismatch,
        };
    }
    if (solo.reason_tag != cohort.reason_tag) return .{
        .stream_id = solo.stream_id,
        .step = shared,
        .cohort_width = cohort_width,
        .token_solo = 0,
        .token_cohort = 0,
        .max_abs_diff = 0,
        .max_ulp_diff = 0,
        .solo_bucket = 0,
        .cohort_bucket = 0,
        .kind = .stop_reason_mismatch,
    };
    return null;
}

test "batch_invariance: default preserves legacy switches and opt-in pins every decode bucket" {
    const opts: DispatchInput = .{ .r1 = true, .release_fp8 = true, .allow_fp8_grp = true, .lin2_enabled = true };
    const default_div = verifyDispatchInvariance(.{}, opts, &decode_buckets);
    try std.testing.expect(default_div != null);
    try std.testing.expectEqual(Surface.router_gemv_tile, default_div.?.surface);
    try std.testing.expectEqual(@as(i64, 2), default_div.?.diverging_rows);
    try std.testing.expectEqual(@as(i64, 4), attnSplit(1, false));
    try std.testing.expectEqual(@as(i64, 4), attnSplit(2, false));
    try std.testing.expectEqual(@as(i64, 1), attnSplit(3, false));
    try std.testing.expectEqual(@as(i64, 1), attnSplit(1, true));
    try std.testing.expectEqual(@as(i64, 1), attnSplit(3, true));
    try std.testing.expect(verifyDispatchInvariance(Config.invariant(), opts, &decode_buckets) == null);
    try std.testing.expectEqual(@as(u32, 0), ulpDiff(1.5, 1.5));
    try std.testing.expectEqual(@as(u32, 1), ulpDiff(1.0, std.math.nextAfter(f32, 1.0, 2.0)));
}
