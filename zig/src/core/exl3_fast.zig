//! Pure Metal 3.2 EXL3 fast pipelines: dense, narrow, batched, indirect MoE (W=8/moe128), SGMM, epilogues.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");

pub const dispatch = @import("core").exl3_fast_dispatch;
pub const encode = @import("exl3_fast_encode.zig");

pub const View = x3.View;
pub const Matrix = x3.Matrix;
pub const Rows = x3.Rows;
pub const Experts = x3.Experts;
pub const ExpertDescriptor = x3.ExpertDescriptor;
pub const format = x3.format;

/// Bytes required for the 6-bucket indirect MoE dispatch plan (`TfMoePlan` in `exl3_fast_moe.metal`).
pub const moe_plan_bytes: usize = 18560;
/// Maximum slot rows supported by `tf_exl3_fast_moe_plan`.
pub const moe_plan_max_rows: usize = 768;
/// Bytes of one `TfMoeRowsPlan` (`exl3_fast_moe_rows.metal`); `encodeRowsPlan` writes the down and gate/up pair.
pub const moe_rows_plan_bytes: usize = 5248;
/// Most picks (rows x top-k) `tf_exl3_fast_moe_rows_plan` groups.
pub const moe_rows_max_slots: usize = 108;

pub const FastArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    input_ids: u32,
    output_ids: u32,
    routed: u32,
    expert_id: u32,
    repeat: u32,
    indexed: u32 = 0,
    experts: u32 = 0,
    splits: u32 = 1,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const GateUpRoutesArgs = extern struct {
    rows: u32,
    picks: u32,
    experts: u32,
    reserved: u32 = 0,
};

/// `tf_exl3_fast_moe_rows_plan`: `slots` picks below `experts`; the gate/up and down passes' output widths.
pub const RowsPlanArgs = extern struct {
    slots: u32,
    experts: u32,
    gu_n: u32,
    dn_n: u32,
};

pub const RotSwiGLU = extern struct {
    rows: u32,
    k: u32,
    weighted: u32,
    experts: u32,
    gateup_experts: u32,
    up_row_off: u32,
    act_quant: u32 = 0,
    limit: f32 = 10.0,
};

pub const RotCombine = extern struct {
    rows: u32,
    n: u32,
    picks: u32,
    experts: u32,
    shared_stride: u32,
    y_stride: u32,
    has_shared: u32 = 1,
    reserved: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(FastArgs) == 104);
    std.debug.assert(@offsetOf(FastArgs, "x_stride") == 72);
    std.debug.assert(@sizeOf(GateUpRoutesArgs) == 16);
    std.debug.assert(@sizeOf(RowsPlanArgs) == 16);
    std.debug.assert(@sizeOf(RotSwiGLU) == 32);
    std.debug.assert(@sizeOf(RotCombine) == 32);
}

pub const LoadOptions = struct {
    /// Explicit `TF_EXL3_FAST_MOE128={0,1}` override; `null` uses chip-aware auto-dispatch.
    moe128: ?bool = null,
    /// Narrow-N threshold (columns) for 16-col narrow dense kernels.
    narrow_n: u32 = dispatch.narrow_n_default,
};

pub const Pipelines = struct {
    rotate_in: mtl.Pipeline,
    rotate_out: mtl.Pipeline,
    rotate_out_reduce: mtl.Pipeline,
    dense: [4][5]mtl.Pipeline,
    narrow: [4][5]mtl.Pipeline,
    batched: [4]mtl.Pipeline,
    routed_narrow: mtl.Pipeline,
    routed_narrow32: mtl.Pipeline,
    /// narrow32 for a halves-5 mcg table, and that table's rows grouped by expert: the plan and its 1..4-row jobs.
    routed_h5mcg32: mtl.Pipeline,
    moe_rows_plan: mtl.Pipeline,
    moe_rows: [4]mtl.Pipeline,
    gateup_routes: mtl.Pipeline,
    moe_plan: mtl.Pipeline,
    moe_buckets: [6]mtl.Pipeline,
    moe_multi_plan: mtl.Pipeline,
    moe_multi_buckets: [5]mtl.Pipeline,
    moe128_buckets: [6]mtl.Pipeline,
    moe128_direct: mtl.Pipeline,
    sgmm_prefill_16: mtl.Pipeline,
    sgmm_prefill_32: mtl.Pipeline,
    sgmm_prefill_64: mtl.Pipeline,
    rot_swiglu_prerotate: mtl.Pipeline,
    rot_combine: mtl.Pipeline,
    rot_combpost: mtl.Pipeline,
    codebook_table: mtl.Buffer,
    prefer_moe128: bool,
    narrow_n: u32,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipelines {
        return loadSource(device, sources.core_exl3_fast, opts);
    }

    pub fn loadSource(device: mtl.Device, src: []const u8, opts: LoadOptions) !Pipelines {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const dense_names = [4][5][:0]const u8{
            .{ "tf_exl3_fast_dense_h6_r1", "tf_exl3_fast_dense_h6_r2", "tf_exl3_fast_dense_h6_r4", "tf_exl3_fast_dense_h6_r5", "tf_exl3_fast_dense_h6_r6" },
            .{ "tf_exl3_fast_dense_h8_r1", "tf_exl3_fast_dense_h8_r2", "tf_exl3_fast_dense_h8_r4", "tf_exl3_fast_dense_h8_r5", "tf_exl3_fast_dense_h8_r6" },
            .{ "tf_exl3_fast_dense_h10_r1", "tf_exl3_fast_dense_h10_r2", "tf_exl3_fast_dense_h10_r4", "tf_exl3_fast_dense_h10_r5", "tf_exl3_fast_dense_h10_r6" },
            .{ "tf_exl3_fast_dense_h12_r1", "tf_exl3_fast_dense_h12_r2", "tf_exl3_fast_dense_h12_r4", "tf_exl3_fast_dense_h12_r5", "tf_exl3_fast_dense_h12_r6" },
        };
        const narrow_names = [4][5][:0]const u8{
            .{ "tf_exl3_fast_narrow_h6_r1", "tf_exl3_fast_narrow_h6_r2", "tf_exl3_fast_narrow_h6_r4", "tf_exl3_fast_narrow_h6_r5", "tf_exl3_fast_narrow_h6_r6" },
            .{ "tf_exl3_fast_narrow_h8_r1", "tf_exl3_fast_narrow_h8_r2", "tf_exl3_fast_narrow_h8_r4", "tf_exl3_fast_narrow_h8_r5", "tf_exl3_fast_narrow_h8_r6" },
            .{ "tf_exl3_fast_narrow_h10_r1", "tf_exl3_fast_narrow_h10_r2", "tf_exl3_fast_narrow_h10_r4", "tf_exl3_fast_narrow_h10_r5", "tf_exl3_fast_narrow_h10_r6" },
            .{ "tf_exl3_fast_narrow_h12_r1", "tf_exl3_fast_narrow_h12_r2", "tf_exl3_fast_narrow_h12_r4", "tf_exl3_fast_narrow_h12_r5", "tf_exl3_fast_narrow_h12_r6" },
        };
        const batched_names = [4][:0]const u8{
            "tf_exl3_fast_batched_r2", "tf_exl3_fast_batched_r4", "tf_exl3_fast_batched_r5", "tf_exl3_fast_batched_r6",
        };
        const moe_names = [6][:0]const u8{
            "tf_exl3_fast_moe_h6_r1", "tf_exl3_fast_moe_h6_r4", "tf_exl3_fast_moe_h5_r4",
            "tf_exl3_fast_moe_h8_r4", "tf_exl3_fast_moe_h4_r4", "tf_exl3_fast_moe_other",
        };
        const moe128_names = [6][:0]const u8{
            "tf_exl3_fast_moe128_h6_r1", "tf_exl3_fast_moe128_h6_r4", "tf_exl3_fast_moe128_h5_r4",
            "tf_exl3_fast_moe128_h8_r4", "tf_exl3_fast_moe128_h4_r4", "tf_exl3_fast_moe128_other",
        };
        const moe_multi_names = [5][:0]const u8{
            "tf_exl3_fast_moe_multi_r1_32", "tf_exl3_fast_moe_multi_h6_r4",
            "tf_exl3_fast_moe_multi_h5_r4", "tf_exl3_fast_moe_multi_h8_r4",
            "tf_exl3_fast_moe_multi_other",
        };

        const moe_rows_names = [4][:0]const u8{
            "tf_exl3_fast_moe_rows_r1", "tf_exl3_fast_moe_rows_r2", "tf_exl3_fast_moe_rows_r3", "tf_exl3_fast_moe_rows_r4",
        };

        var loaded: [96]mtl.Pipeline = undefined;
        var count: usize = 0;
        errdefer for (loaded[0..count]) |pipe| pipe.deinit();

        const one = struct {
            fn f(dev: mtl.Device, l: mtl.Library, name: [:0]const u8, arr: *[96]mtl.Pipeline, n: *usize) !mtl.Pipeline {
                const pipe = try mtl.Pipeline.init(dev, l, name, false);
                arr[n.*] = pipe;
                n.* += 1;
                return pipe;
            }
        }.f;

        var p: Pipelines = undefined;
        p.rotate_in = try one(device, lib, "tf_exl3_fast_rotate_in", &loaded, &count);
        p.rotate_out = try one(device, lib, "tf_exl3_fast_rotate_out", &loaded, &count);
        p.rotate_out_reduce = try one(device, lib, "tf_exl3_rotate_out_reduce", &loaded, &count);
        for (0..4) |hi| {
            for (0..5) |ri| p.dense[hi][ri] = try one(device, lib, dense_names[hi][ri], &loaded, &count);
        }
        for (0..4) |hi| {
            for (0..5) |ri| p.narrow[hi][ri] = try one(device, lib, narrow_names[hi][ri], &loaded, &count);
        }
        for (0..4) |bi| p.batched[bi] = try one(device, lib, batched_names[bi], &loaded, &count);
        p.routed_narrow = try one(device, lib, "tf_exl3_fast_routed_narrow", &loaded, &count);
        p.routed_narrow32 = try one(device, lib, "tf_exl3_fast_routed_narrow32", &loaded, &count);
        p.routed_h5mcg32 = try one(device, lib, "tf_exl3_fast_routed_h5mcg32", &loaded, &count);
        p.moe_rows_plan = try one(device, lib, "tf_exl3_fast_moe_rows_plan", &loaded, &count);
        for (0..4) |bi| p.moe_rows[bi] = try one(device, lib, moe_rows_names[bi], &loaded, &count);
        p.gateup_routes = try one(device, lib, "tf_exl3_fast_gateup_routes", &loaded, &count);
        p.moe_plan = try one(device, lib, "tf_exl3_fast_moe_plan", &loaded, &count);
        for (0..6) |bi| p.moe_buckets[bi] = try one(device, lib, moe_names[bi], &loaded, &count);
        p.moe_multi_plan = try one(device, lib, "tf_exl3_fast_moe_multi_plan", &loaded, &count);
        for (0..5) |bi| p.moe_multi_buckets[bi] = try one(device, lib, moe_multi_names[bi], &loaded, &count);
        for (0..6) |bi| p.moe128_buckets[bi] = try one(device, lib, moe128_names[bi], &loaded, &count);
        p.moe128_direct = try one(device, lib, "tf_exl3_fast_moe128_direct", &loaded, &count);
        p.sgmm_prefill_16 = try one(device, lib, "tf_exl3_sgmm_prefill_16", &loaded, &count);
        p.sgmm_prefill_32 = try one(device, lib, "tf_exl3_sgmm_prefill_32", &loaded, &count);
        p.sgmm_prefill_64 = try one(device, lib, "tf_exl3_sgmm_prefill_64", &loaded, &count);
        p.rot_swiglu_prerotate = try one(device, lib, "tf_exl3_rot_swiglu_prerotate", &loaded, &count);
        p.rot_combine = try one(device, lib, "tf_exl3_rot_combine", &loaded, &count);
        p.rot_combpost = try one(device, lib, "tf_exl3_rot_combpost", &loaded, &count);
        p.codebook_table = try populateCodebookTable(device);
        const dev_name = std.mem.span(device.name());
        p.prefer_moe128 = dispatch.preferMoe128(dev_name, device.generation(), opts.moe128);
        p.narrow_n = opts.narrow_n;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.rotate_in.deinit();
        p.rotate_out.deinit();
        p.rotate_out_reduce.deinit();
        for (0..4) |hi| {
            for (0..5) |ri| p.dense[hi][ri].deinit();
        }
        for (0..4) |hi| {
            for (0..5) |ri| p.narrow[hi][ri].deinit();
        }
        for (0..4) |bi| p.batched[bi].deinit();
        p.routed_narrow.deinit();
        p.routed_narrow32.deinit();
        p.routed_h5mcg32.deinit();
        p.moe_rows_plan.deinit();
        for (0..4) |bi| p.moe_rows[bi].deinit();
        p.gateup_routes.deinit();
        p.moe_plan.deinit();
        for (0..6) |bi| p.moe_buckets[bi].deinit();
        p.moe_multi_plan.deinit();
        for (0..5) |bi| p.moe_multi_buckets[bi].deinit();
        for (0..6) |bi| p.moe128_buckets[bi].deinit();
        p.moe128_direct.deinit();
        p.sgmm_prefill_16.deinit();
        p.sgmm_prefill_32.deinit();
        p.sgmm_prefill_64.deinit();
        p.rot_swiglu_prerotate.deinit();
        p.rot_combine.deinit();
        p.rot_combpost.deinit();
        p.codebook_table.deinit();
    }
};

/// Populates the 3 x 65,536 FP16 codebook lookup table (`.inst3`, `.mcg`, `.mul1`) from the CPU decoder.
pub fn populateCodebookTable(device: mtl.Device) !mtl.Buffer {
    const buf = try device.buffer(3 * 65536 * @sizeOf(f16), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const dst = buf.slice(f16, 3 * 65536);
    for ([_]format.Codebook{ .inst3, .mcg, .mul1 }, 0..) |cb, ci| {
        const base = ci * 65536;
        for (0..65536) |s| dst[base + s] = x3.decoder.value(cb, @intCast(s));
    }
    return buf;
}

pub fn align16(bytes: usize) usize {
    return (bytes + 15) & ~@as(usize, 15);
}

/// Byte offset of FP32 `sums` inside `scratch` after `rows * k` FP16 rotated activations.
pub fn sumsOffset(k: usize, rows: usize) !usize {
    const rot = try std.math.mul(usize, try std.math.mul(usize, rows, k), 2);
    return align16(rot);
}

/// Byte offset of `partials` / `TfMoePlan` inside `scratch` after `rotated` and `sums`.
pub fn partialsOffset(k: usize, n: usize, rows: usize) !usize {
    const s_off = try sumsOffset(k, rows);
    const sums_bytes = align16(try std.math.mul(usize, try std.math.mul(usize, rows, n), 4));
    return std.math.add(usize, s_off, sums_bytes);
}

/// Total scratch bytes for a dense/narrow/SGMM fast projection with up to `max_splits` Split-K partitions.
pub fn scratchBytes(k: usize, n: usize, rows: usize, max_splits: usize) !usize {
    try x3.shape(k, n);
    if (rows == 0) return error.InvalidExl3Rows;
    const p_off = try partialsOffset(k, n, rows);
    const split_bytes = if (max_splits > 1)
        try std.math.mul(usize, max_splits, try std.math.mul(usize, try std.math.mul(usize, rows, n), 4))
    else
        0;
    return std.math.add(usize, p_off, @max(moe_plan_bytes, split_bytes));
}

/// Total scratch bytes for fused routed MoE (`gate+up` over `2 * slots`, `down`, and tail route maps).
pub fn moeScratchBytes(hidden: usize, expert_width: usize, slots: usize) !usize {
    try x3.shape(hidden, expert_width);
    try x3.shape(expert_width, hidden);
    if (slots == 0) return error.InvalidExl3Rows;
    const gu_slots = try std.math.mul(usize, slots, 2);
    const gu_base = try std.math.add(usize, try partialsOffset(hidden, expert_width, gu_slots), moe_plan_bytes);
    const dn_base = try std.math.add(usize, try partialsOffset(expert_width, hidden, slots), moe_plan_bytes);
    const routes_tail = align16(try std.math.mul(usize, gu_slots, 4)) * 2;
    return std.math.add(usize, @max(gu_base, dn_base), routes_tail);
}

test "exl3_fast dispatch and scratch accounting" {
    _ = dispatch;
    try std.testing.expectEqual(@as(usize, 18560), moe_plan_bytes);
    try std.testing.expect(2 * moe_rows_plan_bytes <= moe_plan_bytes);
    try std.testing.expectEqual(moe_rows_plan_bytes, 64 + 2 * moe_rows_max_slots * 24);
    const s = try moeScratchBytes(5120, 2304, 18 * 6);
    try std.testing.expect(s >= 18 * 12 * 5120 * 2 + 18 * 12 * 2304 * 4 + moe_plan_bytes);
    const d = try scratchBytes(5120, 512, 4, 4);
    try std.testing.expect(d >= 4 * 5120 * 2 + 4 * 512 * 4 + 4 * 4 * 512 * 4);
}
