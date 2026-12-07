//! Bit-exact Qwen27 Metal GPU BF16 top-k + binary64 keyed sampler and safe pick-to-id copy.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("qwen_runtime_sources");
const Ref = @import("projection.zig").Ref;

pub const slices: u32 = 32;
pub const kmax: u32 = 64;
pub const invalid_token: u32 = 0xffff_ffff;
pub const max_jobs: usize = 128;

pub const Pick = extern struct { token: u32, nonfinite: u32 };
pub const SliceCand = extern struct { word: u16, pad: u16 = 0, id: u32 };
pub const CopyArgs = extern struct { from_slot: u32, vocab: u32 };

pub const SampleRule = extern struct {
    seed_lo: u32,
    seed_hi: u32,
    pos_lo: u32,
    pos_hi: u32,
    temp_bits: u64,
    top_p_bits: u64,
    min_log_bits: u64,
    top_k: u32,
    vocab: u32,
    stride: u32,
    row_in: u32,
    pick_out: u32,
    has_min_p: u32,

    pub fn init(seed: u64, position: u64, temperature: f64, top_k: u32, top_p: f64, min_p: f64, min_log: f64, vocab: u32, stride: u32, row_in: u32, pick_out: u32) SampleRule {
        const t = @max(temperature, 1e-6);
        return .{
            .seed_lo = @truncate(seed),
            .seed_hi = @truncate(seed >> 32),
            .pos_lo = @truncate(position),
            .pos_hi = @truncate(position >> 32),
            .temp_bits = @bitCast(t),
            .top_p_bits = @bitCast(top_p),
            .min_log_bits = @bitCast(min_log),
            .top_k = top_k,
            .vocab = vocab,
            .stride = stride,
            .row_in = row_in,
            .pick_out = pick_out,
            .has_min_p = if (min_p > 0.0) 1 else 0,
        };
    }
};

comptime {
    if (@sizeOf(Pick) != 8) @compileError("Q27Pick must be 8 bytes");
    if (@sizeOf(SliceCand) != 8) @compileError("Q27SliceCand must be 8 bytes");
    if (@sizeOf(SampleRule) != 64) @compileError("Q27SampleRule must be 64 bytes");
}

/// Greedy always (main's argmax); seeded only under TF_Q27_GPU_SEEDED_DRAW (polys vs host libm).
pub fn supportsSampling(temperature: f64, top_k: u32, vocab: u32) bool {
    if (vocab == 0) return false;
    if (temperature <= 0.0) return true;
    if (!seededDraw()) return false;
    return top_k > 0 and top_k <= kmax;
}

/// TF_Q27_GPU_SEEDED_DRAW=1: the seeded GPU sampler's binary64 polynomials vs host libm.
var seeded_env: ?bool = null;
pub fn seededDraw() bool {
    if (seeded_env == null) seeded_env = (@import("sys").environment.read(bool, "TF_Q27_GPU_SEEDED_DRAW", false) catch false);
    return seeded_env.?;
}

/// Tests: arm and disarm the seeded gate without touching the process environment.
pub fn armSeededForTest() void {
    seeded_env = true;
}
pub fn disarmSeededForTest() void {
    seeded_env = null;
}

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const Ops = struct {
    slices_pipe: mtl.Pipeline,
    sample_pipe: mtl.Pipeline,
    copy_id_pipe: mtl.Pipeline,
    rules_buf: mtl.Buffer,
    cands_buf: mtl.Buffer,
    nf_buf: mtl.Buffer,

    pub fn init(device: mtl.Device, max_rows: usize) !Ops {
        const cap: usize = @max(@as(usize, 1), @min(max_rows, max_jobs));
        const lib = try mtl.Library.fromSource(device, sources.sample, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const slices_pipe = try mtl.Pipeline.init(device, lib, "tf_q27_bf16_topk_slices", false);
        errdefer slices_pipe.deinit();
        const sample_pipe = try mtl.Pipeline.init(device, lib, "tf_q27_bf16_topk_sample_f64", false);
        errdefer sample_pipe.deinit();
        const copy_id_pipe = try mtl.Pipeline.init(device, lib, "tf_q27_copy_pick_to_id", false);
        errdefer copy_id_pipe.deinit();
        const rules_buf = try device.buffer(cap * @sizeOf(SampleRule), opts);
        errdefer rules_buf.deinit();
        const cands_buf = try device.buffer(cap * slices * kmax * @sizeOf(SliceCand), opts);
        errdefer cands_buf.deinit();
        const nf_buf = try device.buffer(cap * slices * @sizeOf(u32), opts);
        errdefer nf_buf.deinit();
        return .{
            .slices_pipe = slices_pipe,
            .sample_pipe = sample_pipe,
            .copy_id_pipe = copy_id_pipe,
            .rules_buf = rules_buf,
            .cands_buf = cands_buf,
            .nf_buf = nf_buf,
        };
    }

    pub fn deinit(o: *Ops) void {
        o.nf_buf.deinit();
        o.cands_buf.deinit();
        o.rules_buf.deinit();
        o.copy_id_pipe.deinit();
        o.sample_pipe.deinit();
        o.slices_pipe.deinit();
    }

    pub fn encodeSampled(o: *const Ops, e: mtl.ComputeEncoder, logits: Ref, picks: mtl.Buffer, rules: []const SampleRule) !void {
        if (rules.len == 0) return;
        if (rules.len * @sizeOf(SampleRule) > o.rules_buf.length()) return error.BadSampleRows;
        @memcpy(o.rules_buf.slice(SampleRule, rules.len), rules);
        e.setPipeline(o.slices_pipe);
        e.setBuffer(logits.buffer, logits.offset, 0);
        e.setBuffer(o.rules_buf, 0, 1);
        e.setBuffer(o.cands_buf, 0, 2);
        e.setBuffer(o.nf_buf, 0, 3);
        e.dispatchGroups(mtl.Size.of(slices, rules.len, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(o.sample_pipe);
        e.setBuffer(o.cands_buf, 0, 0);
        e.setBuffer(o.nf_buf, 0, 1);
        e.setBuffer(o.rules_buf, 0, 2);
        e.setBuffer(picks, 0, 3);
        e.dispatchGroups(mtl.Size.of(rules.len, 1, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn encodeSampledInline(o: *const Ops, e: mtl.ComputeEncoder, logits: Ref, picks: mtl.Buffer, rule: SampleRule) void {
        e.setPipeline(o.slices_pipe);
        e.setBuffer(logits.buffer, logits.offset, 0);
        e.setValue(rule, 1);
        e.setBuffer(o.cands_buf, 0, 2);
        e.setBuffer(o.nf_buf, 0, 3);
        e.dispatchGroups(mtl.Size.of(slices, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(o.sample_pipe);
        e.setBuffer(o.cands_buf, 0, 0);
        e.setBuffer(o.nf_buf, 0, 1);
        e.setValue(rule, 2);
        e.setBuffer(picks, 0, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(64, 1, 1));
    }

    /// The pick's error code lands in `nf_buf[slot]`: 0 ok, 1 nonfinite, 2 out of range.
    pub fn encodeCopyPickToId(o: *const Ops, e: mtl.ComputeEncoder, picks: mtl.Buffer, from_slot: u32, ids: Ref, vocab: u32) void {
        e.setPipeline(o.copy_id_pipe);
        e.setBuffer(picks, 0, 0);
        e.setBuffer(ids.buffer, ids.offset, 1);
        e.setValue(CopyArgs{ .from_slot = from_slot, .vocab = vocab }, 2);
        e.setBuffer(o.nf_buf, from_slot * @sizeOf(u32), 3);
        e.dispatchThreads(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
    }
};

test "qwen27 gpu_draw: supportsSampling accepts greedy and top_k 1..64, refuses wide/zero top_k" {
    // default: seeded GPU draw is off (the polynomials differ from host libm), greedy stays on
    try std.testing.expect(!seededDraw());
    try std.testing.expect(supportsSampling(0.0, 0, 248320));
    try std.testing.expect(!supportsSampling(0.7, 1, 248320));
    try std.testing.expect(!supportsSampling(0.7, 20, 248320));
    try std.testing.expect(!supportsSampling(1.0, 64, 248320));
    try std.testing.expect(!supportsSampling(0.7, 0, 248320));
    try std.testing.expect(!supportsSampling(0.7, 65, 248320));
    try std.testing.expect(!supportsSampling(0.0, 20, 0));
    // the opt-in arms the seeded GPU draw with the same top_k bounds
    seeded_env = true;
    defer seeded_env = null;
    try std.testing.expect(supportsSampling(0.7, 1, 248320));
    try std.testing.expect(supportsSampling(0.7, 20, 248320));
    try std.testing.expect(supportsSampling(1.0, 64, 248320));
    try std.testing.expect(!supportsSampling(0.7, 0, 248320));
    try std.testing.expect(!supportsSampling(0.7, 65, 248320));
    try std.testing.expect(!supportsSampling(0.0, 20, 0));
}
