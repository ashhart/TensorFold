//! CUDA TFQ v6 (`TFQ`, 1.5..6.0 bpw zero-LUT pure-ALU native INT8 A8 & A16) dense & MoE runtime.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const tp = fmt.tfq_tp;
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
pub const moe_rt = @import("tfq6_moe.zig");
pub const moe_group = @import("tfq6_moe_group.zig");
pub const moe_plan = @import("tfq6_moe_plan.zig");

/// The plan kernels of tfq6_moe_plan.cuh.
pub const PlanFns = struct { plan: Function, gu: Function, down: Function };
pub const moe_width = @import("tfq6_moe_width.zig");

pub const MoeLayer = moe_rt.MoeLayer;
pub const OwnedMoeLayer = moe_rt.OwnedMoeLayer;
pub const hasDense = moe_rt.hasDense;
pub const findMoeShard = moe_rt.findMoeShard;
pub const hasMoeLayer = moe_rt.hasMoeLayer;
pub const expertSlice = moe_rt.expertSlice;
pub const CompactedMoeSlice = moe_rt.CompactedMoeSlice;
pub const compactMoeSlice = moe_rt.compactMoeSlice;
pub const uploadMoePathSlice = moe_rt.uploadMoePathSlice;
pub const uploadMoeBytesFullFast = moe_rt.uploadMoeBytesFullFast;
pub const uploadMoeLayerSlice = moe_rt.uploadMoeLayerSlice;
pub const maxTiles = moe_rt.maxTiles;
pub const batchScratchBytes = moe_rt.batchScratchBytes;
pub const pickTileBm = moe_rt.pickTileBm;

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

/// One dense TFQ matrix `[n, k]` on device (zero external LUT; uniform `rate_x2 in 3..12` or mixed).
pub const DenseWeight = struct {
    name: [56]u8 = @splat(0),
    words: u64,
    scales: u64,
    su: u64 = 0,
    sv: u64 = 0,
    rowblk_rates: u64 = 0,
    rowblk_word_offs: u64 = 0,
    n: u32,
    k: u32,
    orig_n: u32 = 0,
    orig_k: u32 = 0,
    rate_x2: u8,
    flags: u32 = 0,

    pub fn isMixed(w: DenseWeight) bool {
        return w.rate_x2 == 0 and w.rowblk_rates != 0 and w.rowblk_word_offs != 0;
    }
    pub fn prefersA8(w: DenseWeight) bool {
        return (w.flags & tfq6.flag_a8_hadamard) != 0;
    }
    pub fn effN(w: DenseWeight) u32 {
        return if (w.orig_n != 0) w.orig_n else w.n;
    }
    pub fn effK(w: DenseWeight) u32 {
        return if (w.orig_k != 0) w.orig_k else w.k;
    }

    /// Zero-copy 128-aligned Col-TP view of output rows `[from, from + count)` (uniform rates `3..12` & mixed).
    pub fn sliceRows(w: DenseWeight, from: u32, count: u32) !DenseWeight {
        const rr = try tp.validateAlignedSlice(w.n, from, count);
        if (w.k == 0 or (w.k % 128) != 0) return error.InvalidMatrixGeometry;
        const br0: u64 = rr.blockStart();
        const nbc: u64 = w.k >> 7;
        // a slice through a padded last block keeps only the rows the checkpoint has
        const kept = @min(rr.count, w.effN() -| rr.start);
        if (w.isMixed()) {
            return .{
                .words = w.words,
                .scales = w.scales + br0 * nbc * 2,
                .su = w.su,
                .sv = if (w.sv != 0) w.sv + @as(u64, rr.start) * 2 else 0,
                .rowblk_rates = w.rowblk_rates + br0,
                .rowblk_word_offs = w.rowblk_word_offs + br0 * 8,
                .n = rr.count,
                .k = w.k,
                .orig_n = kept,
                .orig_k = w.effK(),
                .rate_x2 = 0,
                .flags = w.flags,
                .name = w.name,
            };
        }
        const rp = try tfq6.rateSpec(w.rate_x2);
        const w_off: u64 = br0 * nbc * rp.block128Words();
        return .{
            .words = w.words + w_off * 4,
            .scales = w.scales + br0 * nbc * 2,
            .su = w.su,
            .sv = if (w.sv != 0) w.sv + @as(u64, rr.start) * 2 else 0,
            .n = rr.count,
            .k = w.k,
            .orig_n = kept,
            .orig_k = w.effK(),
            .rate_x2 = w.rate_x2,
            .flags = w.flags,
            .name = w.name,
        };
    }
};

/// One projection target inside a shared-`su` group (`[q, k, v]`, `[qkv, z]`, `[gate, up]`).
pub const GroupProj = struct {
    w: DenseWeight,
    out: u64,
    ldo: usize,
};

/// Shape-only Split-K factor in `1..8` (never depends on `rows`): one K-sum order at any batch.
pub fn pickSplitKShape(n: u32, k: u32) u32 {
    if (n < 128 or k < 256) return 1;
    const nbr: u32 = n >> 7;
    if (nbr >= 128) return 1;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min((128 + nbr - 1) / nbr, k >> 7)));
}

/// Picks Split-K factor in `1..8` to saturate SMs on low-batch decode while bounding partials.
pub fn pickSplitK(n: u32, k: u32, rows: usize) u32 {
    if (rows == 0 or rows > 4 or n < 128 or k < 256) return 1;
    const nbr: u32 = n >> 7;
    const nbc: u32 = k >> 7;
    const active: u32 = nbr * @as(u32, @intCast(rows));
    if (active >= 128) return 1;
    const want = (128 + active - 1) / active;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min(want, nbc)));
}

/// Validates that all sibling projections in a shared-`su` group share identical `k`, `orig_k`, and `su`.
pub fn validateSharedGroup(group: []const GroupProj) !struct { k: u32, orig_k: u32, su: u64 } {
    if (group.len == 0) return error.InvalidTfq6Geometry;
    _ = try @import("tfq6_flags.zig").uniformProjections(group);
    const k0 = group[0].w.k;
    const ok0 = group[0].w.effK();
    const su0 = group[0].w.su;
    if (k0 == 0 or (k0 % 128) != 0) return error.InvalidTfq6Geometry;
    for (group) |p| {
        if (p.w.k != k0 or p.w.effK() != ok0 or p.w.su != su0) return error.IncompatibleSharedSuGroup;
        if (p.w.n == 0 or (p.w.n % 128) != 0 or p.ldo < p.w.effN()) return error.InvalidTfq6Geometry;
    }
    return .{ .k = k0, .orig_k = ok0, .su = su0 };
}

/// Rows one tf_tfq6_decode_a16_rows_* block takes (kTfq6RowsMax).
pub const rows_max: usize = 8;

fn rateIndex(rate_x2: u8) !usize {
    if (!tfq6.validRateX2(rate_x2)) return error.InvalidTfq6Rate;
    return @as(usize, rate_x2 - 1);
}

fn rowsRateIndex(rate_x2: u8) !usize {
    if (!tfq6.validRateX2(rate_x2) or rate_x2 < 3) return error.InvalidTfq6Rate;
    return @as(usize, rate_x2 - 3);
}

const decode_a16_names = [12][:0]const u8{
    "tf_tfq6_decode_a16_r1",  "tf_tfq6_decode_a16_r2",
    "tf_tfq6_decode_a16_r3",  "tf_tfq6_decode_a16_r4",
    "tf_tfq6_decode_a16_r5",  "tf_tfq6_decode_a16_r6",
    "tf_tfq6_decode_a16_r7",  "tf_tfq6_decode_a16_r8",
    "tf_tfq6_decode_a16_r9",  "tf_tfq6_decode_a16_r10",
    "tf_tfq6_decode_a16_r11", "tf_tfq6_decode_a16_r12",
};
const decode_a16_rows_names = [10][:0]const u8{
    "tf_tfq6_decode_a16_rows_r3",  "tf_tfq6_decode_a16_rows_r4",  "tf_tfq6_decode_a16_rows_r5",
    "tf_tfq6_decode_a16_rows_r6",  "tf_tfq6_decode_a16_rows_r7",  "tf_tfq6_decode_a16_rows_r8",
    "tf_tfq6_decode_a16_rows_r9",  "tf_tfq6_decode_a16_rows_r10", "tf_tfq6_decode_a16_rows_r11",
    "tf_tfq6_decode_a16_rows_r12",
};
const decode_a8_names = [12][:0]const u8{
    "tf_tfq6_decode_a8_r1",  "tf_tfq6_decode_a8_r2",
    "tf_tfq6_decode_a8_r3",  "tf_tfq6_decode_a8_r4",
    "tf_tfq6_decode_a8_r5",  "tf_tfq6_decode_a8_r6",
    "tf_tfq6_decode_a8_r7",  "tf_tfq6_decode_a8_r8",
    "tf_tfq6_decode_a8_r9",  "tf_tfq6_decode_a8_r10",
    "tf_tfq6_decode_a8_r11", "tf_tfq6_decode_a8_r12",
};
const prefill_a8_names = [12][:0]const u8{
    "tf_tfq6_prefill_a8_r1",  "tf_tfq6_prefill_a8_r2",
    "tf_tfq6_prefill_a8_r3",  "tf_tfq6_prefill_a8_r4",
    "tf_tfq6_prefill_a8_r5",  "tf_tfq6_prefill_a8_r6",
    "tf_tfq6_prefill_a8_r7",  "tf_tfq6_prefill_a8_r8",
    "tf_tfq6_prefill_a8_r9",  "tf_tfq6_prefill_a8_r10",
    "tf_tfq6_prefill_a8_r11", "tf_tfq6_prefill_a8_r12",
};

/// Loaded `fatbin_tfq6` CUDA module + reusable A8 activation, Split-K partial, and MoE scratch buffers.
pub const Kernels = struct {
    d: *const Driver,
    mod: Module,
    fwht_a8: Function,
    rmsnorm_fwht_a8: Function,
    reduce_sv: Function,
    decode_a16: [12]Function,
    decode_a16_rows: [10]Function,
    decode_a8: [12]Function,
    prefill_a8: [12]Function,
    project_a8: [8]Function, // 6 bits, by rows (tfq6_project.cuh)
    f16: ?@import("tfq6_f16.zig").Fns = null, // 6 bits on FP16 inputs
    decode_a16_mixed: Function,
    decode_a8_mixed: Function,
    prefill_a8_mixed: Function,
    moe_own_picks: Function,
    moe_bucket: Function,
    moe_gu: Function,
    moe_gu_half: Function,
    moe_gu_finish: Function,
    moe_down: Function,
    moe_gu_group: Function, // a window's experts grouped by expert (tfq6_moe_group.zig)
    moe_down_group: Function,
    moe_plan: ?PlanFns = null, // several streams' rows grouped by expert (tfq6_moe_plan.zig)
    moe_ergo_up_relu2: Function,
    moe_ergo_finalize: Function,
    moe_gu_mid_m: Function,
    moe_gu_batched: Function,
    moe_down_mid_m: Function,
    moe_down_batched: Function,
    moe_ergo_up_mid_m: Function,
    moe_ergo_up_batched: Function,
    moe_gu_a8_batched: Function,
    moe_down_a8_batched: Function,
    moe_prep_x_a8: Function,
    moe_prep_x_a8_pf: Function,
    moe_gu_smem_a8: Function,
    moe_gu_pair_a8: Function,
    moe_down_smem_a8: Function,
    moe_gu_smem_a8_dedup: Function,
    moe_down_smem_a8_dedup: Function,
    moe_gu_a8_32: Function,
    moe_gu_a8_32_pre: Function,
    moe_down_a8_32: Function,
    moe_down_a8_64: Function,
    moe_a8_xq: Function,
    moe_prompt32: ?moe_rt.tile.Functions = null,
    moe_f16: ?@import("tfq6_moe_f16.zig").Fns = null,
    x_i8: ?DeviceBuffer = null,
    x_i8_elems: usize = 0,
    x_sc: ?DeviceBuffer = null,
    x_sc_floats: usize = 0,
    partials: ?DeviceBuffer = null,
    partials_floats: usize = 0,
    moe_act: ?DeviceBuffer = null,
    moe_act_floats: usize = 0,
    moe_batch: ?DeviceBuffer = null,
    moe_batch_slots: usize = 0,
    moe_xq: ?DeviceBuffer = null, // X ahead's codes and scales (reserveMoeXq): none, no prepass
    moe_xq_pairs: usize = 0,
    moe_xq_width: usize = 0,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.tfq6);
        errdefer mod.unload();
        var da16: [12]Function = undefined;
        var rows16: [10]Function = undefined;
        var da8: [12]Function = undefined;
        var pf8: [12]Function = undefined;
        for (0..12) |i| {
            da16[i] = try mod.function(decode_a16_names[i]);
            da8[i] = try mod.function(decode_a8_names[i]);
            pf8[i] = try mod.function(prefill_a8_names[i]);
        }
        for (0..10) |i| rows16[i] = try mod.function(decode_a16_rows_names[i]);
        var project: [8]Function = undefined;
        inline for (0..8) |i| project[i] = try mod.function(std.fmt.comptimePrint("tf_tfq6_project_a8_m{d}", .{i + 1}));
        return .{
            .d = d,
            .mod = mod,
            .fwht_a8 = try mod.function("tf_tfq6_fwht128_a8"),
            .rmsnorm_fwht_a8 = try mod.function("tf_tfq6_rmsnorm_fwht128_a8"),
            .reduce_sv = try mod.function("tf_tfq6_reduce_sv"),
            .decode_a16 = da16,
            .decode_a16_rows = rows16,
            .decode_a8 = da8,
            .prefill_a8 = pf8,
            .project_a8 = project,
            .f16 = try .load(&mod),
            .moe_f16 = try .load(&mod),
            .decode_a16_mixed = try mod.function("tf_tfq6_decode_a16_mixed"),
            .decode_a8_mixed = try mod.function("tf_tfq6_decode_a8_mixed"),
            .prefill_a8_mixed = try mod.function("tf_tfq6_prefill_a8_mixed"),
            .moe_own_picks = try mod.function("tf_tfq6_moe_own_picks"),
            .moe_bucket = try mod.function("tf_tfq6_moe_bucket_tokens"),
            .moe_gu = try mod.function("tf_tfq6_moe_gu_swiglu"),
            .moe_gu_half = try mod.function("tf_tfq6_moe_gu_half"),
            .moe_gu_finish = try mod.function("tf_tfq6_moe_gu_finish"),
            .moe_down = try mod.function("tf_tfq6_moe_down"),
            .moe_gu_group = try mod.function("tf_tfq6_moe_gu_group"),
            .moe_down_group = try mod.function("tf_tfq6_moe_down_group"),
            .moe_plan = .{
                .plan = try mod.function("tf_tfq6_moe_plan"),
                .gu = try mod.function("tf_tfq6_moe_gu_plan"),
                .down = try mod.function("tf_tfq6_moe_down_plan"),
            },
            .moe_ergo_up_relu2 = try mod.function("tf_tfq6_moe_ergo_up_relu2"),
            .moe_ergo_finalize = try mod.function("tf_tfq6_moe_ergo_finalize"),
            .moe_gu_mid_m = try mod.function("tf_tfq6_moe_gu_swiglu_mid_m"),
            .moe_gu_batched = try mod.function("tf_tfq6_moe_gu_swiglu_batched"),
            .moe_down_mid_m = try mod.function("tf_tfq6_moe_down_mid_m"),
            .moe_down_batched = try mod.function("tf_tfq6_moe_down_batched"),
            .moe_ergo_up_mid_m = try mod.function("tf_tfq6_moe_ergo_up_relu2_mid_m"),
            .moe_ergo_up_batched = try mod.function("tf_tfq6_moe_ergo_up_relu2_batched"),
            .moe_gu_a8_batched = try mod.function("tf_tfq6_moe_gu_swiglu_a8_batched"),
            .moe_down_a8_batched = try mod.function("tf_tfq6_moe_down_a8_batched"),
            .moe_prep_x_a8 = try mod.function("tf_tfq6_moe_prep_x_a8"),
            .moe_prep_x_a8_pf = try mod.function("tf_tfq6_moe_prep_x_a8_pf"),
            .moe_gu_smem_a8 = try mod.function("tf_tfq6_moe_gu_smem_a8"),
            .moe_gu_pair_a8 = try mod.function("tf_tfq6_moe_gu_pair_a8"),
            .moe_down_smem_a8 = try mod.function("tf_tfq6_moe_down_smem_a8"),
            .moe_gu_smem_a8_dedup = try mod.function("tf_tfq6_moe_gu_smem_a8_dedup"),
            .moe_down_smem_a8_dedup = try mod.function("tf_tfq6_moe_down_smem_a8_dedup"),
            .moe_gu_a8_32 = try mod.function("tf_tfq6_moe_gu_a8_32"),
            .moe_gu_a8_32_pre = try mod.function("tf_tfq6_moe_gu_a8_32_pre"),
            .moe_down_a8_32 = try mod.function("tf_tfq6_moe_down_a8_32"),
            .moe_down_a8_64 = try mod.function("tf_tfq6_moe_down_a8_64"),
            .moe_a8_xq = try mod.function("tf_tfq6_moe_a8_xq"),
        };
    }

    pub const reserve = @import("tfq6_scratch.zig").Methods.reserve;

    pub const reserveMoeBatch = @import("tfq6_scratch.zig").Methods.reserveMoeBatch;

    pub const reserveMoe = @import("tfq6_scratch.zig").Methods.reserveMoe;

    pub const reserveMoeXq = @import("tfq6_scratch.zig").Methods.reserveMoeXq;

    pub fn unload(k: *Kernels) void {
        if (k.x_i8) |*b| b.free();
        if (k.x_sc) |*b| b.free();
        if (k.partials) |*b| b.free();
        if (k.moe_act) |*b| b.free();
        if (k.moe_batch) |*b| b.free();
        if (k.moe_xq) |*b| b.free();
        k.mod.unload();
        k.* = undefined;
    }

    pub fn launchFwhtA8(k: *const Kernels, stream: Stream, x: u64, su: u64, x_i8: u64, x_sc: u64, c: u32, orig_c: u32, ldx: usize, rows: usize, in_f32: bool) !void {
        var a: launch_.Args = .{};
        a.add(x);
        a.add(su);
        a.add(x_i8);
        a.add(x_sc);
        a.add(c);
        a.add(orig_c);
        a.add(@as(u32, @intCast(ldx)));
        a.add(@as(u32, @intFromBool(in_f32)));
        try launch_.launch(k.fwht_a8, .{ .grid = .{ .x = c >> 7, .y = @intCast(rows) }, .block = .{ .x = 32 } }, stream, &a);
    }

    pub fn launchRmsNormFwhtA8(k: *const Kernels, stream: Stream, x: u64, norm_w: u64, su: u64, x_i8: u64, x_sc: u64, c: u32, orig_c: u32, ldx: usize, rows: usize, eps: f32, in_f32: bool, norm_w_bf16: bool, unit_offset: bool) !void {
        const flags: u32 = @as(u32, @intFromBool(in_f32)) | (@as(u32, @intFromBool(norm_w_bf16)) << 1) | (@as(u32, @intFromBool(unit_offset)) << 2);
        var a: launch_.Args = .{};
        a.add(x);
        a.add(norm_w);
        a.add(su);
        a.add(x_i8);
        a.add(x_sc);
        a.add(c);
        a.add(orig_c);
        a.add(@as(u32, @intCast(ldx)));
        a.add(eps);
        a.add(flags);
        try launch_.launch(k.rmsnorm_fwht_a8, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn launchReduceSv(k: *const Kernels, stream: Stream, partials: u64, sv: u64, out: u64, n: u32, orig_n: u32, ldo: usize, rows: usize, split_k: u32, out_f32: bool) !void {
        var a: launch_.Args = .{};
        a.add(partials);
        a.add(sv);
        a.add(out);
        a.add(n);
        a.add(orig_n);
        a.add(@as(u32, @intCast(ldo)));
        a.add(split_k);
        a.add(@as(u32, @intFromBool(out_f32)));
        try launch_.launch(k.reduce_sv, .{ .grid = .{ .x = n >> 7, .y = @intCast(rows) }, .block = .{ .x = 32 } }, stream, &a);
    }

    fn requirePartials(k: *const Kernels, rows: usize, n: u32, split_k: u32) !u64 {
        if (split_k <= 1) return 0;
        const need = try std.math.mul(usize, try std.math.mul(usize, rows, n), split_k);
        if (need > k.partials_floats) return error.Tfq6ScratchNotReserved;
        return (k.partials orelse return error.Tfq6ScratchNotReserved).ptr;
    }

    /// The arguments tf_tfq6_decode_a16_* and tf_tfq6_decode_a16_rows_* share.
    fn decodeA16Args(w: DenseWeight, x: u64, out: u64, parts: u64, ldx: usize, ldo: usize, split_k: u32, in_f32: bool, out_f32: bool) launch_.Args {
        var a: launch_.Args = .{};
        inline for (.{ w.words, w.scales, w.su, w.sv, x, out, parts }) |v| a.add(v);
        if (w.isMixed()) {
            a.add(w.rowblk_rates);
            a.add(w.rowblk_word_offs);
        }
        inline for (.{ w.n, w.k, w.orig_n, w.orig_k, @as(u32, @intCast(ldx)), @as(u32, @intCast(ldo)), split_k }) |v| a.add(v);
        a.add(@as(u32, @intFromBool(in_f32)));
        a.add(@as(u32, @intFromBool(out_f32)));
        return a;
    }

    /// Normative A16 Split-K decode (uniform rates `3..12` or `FLAG_PER_ROWBLK_RATE` mixed).
    pub fn matvecDecodeA16(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, split_k_req: u32, in_f32: bool, out_f32: bool) !void {
        if (w.prefersA8()) return k.denseA8(stream, w, x, ldx, out, ldo, rows, in_f32, out_f32);
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.effK() or ldo < w.effN()) return error.InvalidTfq6Geometry;
        const split_k: u32 = if (split_k_req == 0) pickSplitK(w.n, w.k, rows) else @min(split_k_req, w.k >> 7);
        const parts_ptr = try k.requirePartials(rows, w.n, split_k);
        var a = decodeA16Args(w, x, out, parts_ptr, ldx, ldo, split_k, in_f32, out_f32);
        const f = if (w.isMixed()) k.decode_a16_mixed else k.decode_a16[try rateIndex(w.rate_x2)];
        try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = split_k, .z = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
        if (split_k > 1) try k.launchReduceSv(stream, parts_ptr, w.sv, out, w.n, w.orig_n, ldo, rows, split_k, out_f32);
    }

    /// A16 decode reading weights once for 2-8 rows, matching one-row bytes; rates 1-2 and mixed go row by row.
    pub fn matvecDecodeA16Rows(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, split_k_req: u32, in_f32: bool, out_f32: bool) !void {
        const split_k: u32 = if (split_k_req == 0) pickSplitKShape(w.n, w.k) else @min(split_k_req, w.k >> 7);
        if (rows <= 1 or w.prefersA8() or w.isMixed() or w.rate_x2 < 3) return k.matvecDecodeA16(stream, w, x, ldx, out, ldo, rows, split_k, in_f32, out_f32);
        if (w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.effK() or ldo < w.effN()) return error.InvalidTfq6Geometry;
        const parts_ptr = try k.requirePartials(rows, w.n, split_k);
        const groups = (rows + rows_max - 1) / rows_max;
        var a = decodeA16Args(w, x, out, parts_ptr, ldx, ldo, split_k, in_f32, out_f32);
        a.add(@as(u32, @intCast(rows)));
        a.add(@as(u32, @intCast((rows + groups - 1) / groups)));
        const f = k.decode_a16_rows[try rowsRateIndex(w.rate_x2)];
        try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = split_k, .z = @intCast(groups) }, .block = .{ .x = 256 } }, stream, &a);
        if (split_k > 1) try k.launchReduceSv(stream, parts_ptr, w.sv, out, w.n, w.orig_n, ldo, rows, split_k, out_f32);
    }

    /// Normative A8 Split-K decode consuming a shared pre-quantized `(x_i8, x_sc)` buffer (`__dp4a`).
    pub fn matvecDecodeA8FromQuant(k: *const Kernels, stream: Stream, w: DenseWeight, x_i8: u64, x_sc: u64, out: u64, ldo: usize, rows: usize, split_k_req: u32, out_f32: bool) !void {
        if (!w.prefersA8()) return error.Tfq6A8FlagRequired;
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldo < w.effN()) return error.InvalidTfq6Geometry;
        const split_k: u32 = if (split_k_req == 0) pickSplitKShape(w.n, w.k) else @min(split_k_req, w.k >> 7);
        const parts_ptr = try k.requirePartials(rows, w.n, split_k);
        var a: launch_.Args = .{};
        a.add(w.words);
        a.add(w.scales);
        a.add(w.sv);
        a.add(x_i8);
        a.add(x_sc);
        a.add(out);
        a.add(parts_ptr);
        if (w.isMixed()) {
            a.add(w.rowblk_rates);
            a.add(w.rowblk_word_offs);
        }
        a.add(w.n);
        a.add(w.k);
        a.add(w.orig_n);
        a.add(@as(u32, @intCast(ldo)));
        a.add(split_k);
        a.add(@as(u32, @intFromBool(out_f32)));
        const f = if (w.isMixed()) k.decode_a8_mixed else k.decode_a8[try rateIndex(w.rate_x2)];
        try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = split_k, .z = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
        if (split_k > 1) try k.launchReduceSv(stream, parts_ptr, w.sv, out, w.n, w.orig_n, ldo, rows, split_k, out_f32);
    }

    /// Normative A8 `BM=64, BN=128` `mma.sync.aligned.m16n8k32.s8` prefill consuming pre-quantized `(x_i8, x_sc)`.
    pub fn prefillA8FromQuant(k: *const Kernels, stream: Stream, w: DenseWeight, x_i8: u64, x_sc: u64, out: u64, ldo: usize, rows: usize, out_f32: bool) !void {
        if (!w.prefersA8()) return error.Tfq6A8FlagRequired;
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldo < w.effN()) return error.InvalidTfq6Geometry;
        var a: launch_.Args = .{};
        a.add(w.words);
        a.add(w.scales);
        a.add(w.sv);
        a.add(x_i8);
        a.add(x_sc);
        a.add(out);
        if (w.isMixed()) {
            a.add(w.rowblk_rates);
            a.add(w.rowblk_word_offs);
        }
        a.add(@as(u32, @intCast(rows)));
        a.add(w.n);
        a.add(w.k);
        a.add(w.orig_n);
        a.add(@as(u32, @intCast(ldo)));
        a.add(@as(u32, @intFromBool(out_f32)));
        const f = if (w.isMixed()) k.prefill_a8_mixed else k.prefill_a8[try rateIndex(w.rate_x2)];
        try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = @intCast((rows + 63) / 64) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Shared-`su` grouped A8 dispatch: fuses optional RMSNorm+su+FWHT-128+A8 ONCE and reuses across all projections.
    pub fn runGroupA8(k: *const Kernels, stream: Stream, group: []const GroupProj, x: u64, ldx: usize, rows: usize, norm_w: u64, eps: f32, in_f32: bool, norm_w_bf16: bool, out_f32: bool) !void {
        if (rows == 0) return error.InvalidTfq6Geometry;
        _ = try validateSharedGroup(group);
        if (!group[0].w.prefersA8()) {
            if (norm_w != 0) return error.Tfq6A16FusedNormUnsupported;
            for (group) |p| try k.matvecDecodeA16(stream, p.w, x, ldx, p.out, p.ldo, rows, 0, in_f32, out_f32);
            return;
        }
        return k.groupA8(stream, group, x, ldx, rows, norm_w, eps, in_f32, norm_w_bf16, out_f32);
    }

    /// runGroupA8's A8 half: no A16 fallback, so A16 decode -> denseA8 -> here makes no inferred-error-set loop.
    fn groupA8(k: *const Kernels, stream: Stream, group: []const GroupProj, x: u64, ldx: usize, rows: usize, norm_w: u64, eps: f32, in_f32: bool, norm_w_bf16: bool, out_f32: bool) !void {
        if (rows == 0) return error.InvalidTfq6Geometry;
        const shared = try validateSharedGroup(group);
        if (!group[0].w.prefersA8()) return error.Tfq6A8FlagRequired;
        if (ldx < shared.orig_k) return error.InvalidTfq6Geometry;
        // the fused RMSNorm reads norm_w across the padded width, past a norm of orig_k entries
        if (norm_w != 0 and shared.orig_k != shared.k) return error.Tfq6PaddedNormUnsupported;
        const x_i8 = k.x_i8 orelse return error.Tfq6ScratchNotReserved;
        const x_sc = k.x_sc orelse return error.Tfq6ScratchNotReserved;
        const cap_rows: usize = @min(@as(usize, 512), k.x_i8_elems / shared.k);
        if (cap_rows == 0) return error.Tfq6ScratchNotReserved;
        // x and y move four elements at a time: later chunks' bases stay aligned only on strides of whole fours
        if (rows > cap_rows) {
            if (ldx % 4 != 0) return error.Tfq6UnalignedChunkStride;
            for (group) |p| if (p.ldo % 4 != 0) return error.Tfq6UnalignedChunkStride;
        }
        const in_elem: usize = if (in_f32) 4 else 2;
        const out_elem: usize = if (out_f32) 4 else 2;

        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * ldx * in_elem;
            if (norm_w != 0) {
                try k.launchRmsNormFwhtA8(stream, x_off, norm_w, shared.su, x_i8.ptr, x_sc.ptr, shared.k, shared.orig_k, ldx, take, eps, in_f32, norm_w_bf16, false);
            } else {
                try k.launchFwhtA8(stream, x_off, shared.su, x_i8.ptr, x_sc.ptr, shared.k, shared.orig_k, ldx, take, in_f32);
            }
            for (group) |p| {
                const y_off = p.out + done * p.ldo * out_elem;
                if (take <= 8) {
                    try k.matvecDecodeA8FromQuant(stream, p.w, x_i8.ptr, x_sc.ptr, y_off, p.ldo, take, 0, out_f32);
                } else {
                    try k.prefillA8FromQuant(stream, p.w, x_i8.ptr, x_sc.ptr, y_off, p.ldo, take, out_f32);
                }
            }
            done += take;
        }
    }

    /// A 6-bit matrix under A8 for 1 to 8 rows, its weights read once: one-row decodes' bytes. Others: denseA8.
    pub fn projectA8(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, in_f32: bool, out_f32: bool) !void {
        if (rows == 0 or rows > 8 or w.rate_x2 != 12 or !w.prefersA8()) return k.denseA8(stream, w, x, ldx, out, ldo, rows, in_f32, out_f32);
        if (w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0 or ldx < w.effK() or ldo < w.effN()) return error.InvalidTfq6Geometry;
        const xq = k.x_i8 orelse return error.Tfq6ScratchNotReserved;
        const xs = k.x_sc orelse return error.Tfq6ScratchNotReserved;
        const part = k.partials orelse return error.Tfq6ScratchNotReserved;
        if (rows * w.k > k.x_i8_elems or rows * w.n > k.partials_floats) return error.Tfq6ScratchNotReserved;
        try k.launchFwhtA8(stream, x, w.su, xq.ptr, xs.ptr, w.k, w.orig_k, ldx, rows, in_f32);
        var a: launch_.Args = .{};
        inline for (.{ w.words, w.scales, xq.ptr, xs.ptr, part.ptr, @as(c_int, @intCast(w.n)), @as(c_int, @intCast(w.k / 128)) }) |v| a.add(v);
        try launch_.launch(k.project_a8[rows - 1], .{ .grid = .{ .x = w.n / 64 }, .block = .{ .x = 128 } }, stream, &a);
        try k.launchReduceSv(stream, part.ptr, w.sv, out, w.n, w.orig_n, ldo, rows, 1, out_f32);
    }

    pub const projectDense = @import("tfq6_f16.zig").dense;

    pub fn denseA8(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, in_f32: bool, out_f32: bool) !void {
        const one = [_]GroupProj{.{ .w = w, .out = out, .ldo = ldo }};
        return k.groupA8(stream, &one, x, ldx, rows, 0, 0.0, in_f32, false, out_f32);
    }

    pub fn moe(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, lim: f32, mode: tfq6.MoeActMode, in_f32: bool, out_f32: bool) !void {
        return moe_rt.launchMoe(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, mode, lim, 0.0, in_f32, out_f32, null);
    }

    pub fn moeA8(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, lim: f32, mode: tfq6.MoeActMode, in_f32: bool, out_f32: bool) !void {
        return moe_rt.launchMoe(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, mode, lim, 0.0, in_f32, out_f32, null);
    }

    pub fn moeSoftcap(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, gate_cap: f32, up_cap: f32, in_f32: bool, out_f32: bool, _: bool) !void {
        return moe_rt.launchMoe(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, .swiglu_softcap, gate_cap, up_cap, in_f32, out_f32, null);
    }

    pub fn moeBf16(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, picks: u64, out: u64, rows: usize, top_k: u32, act: u64, act_elements: usize) !void {
        return moe_rt.launchMoe(k, stream, l, x, l.dims, picks, top_k, out, top_k, rows, top_k, .swiglu_plain, 0, 0, false, false, .{ .ptr = act, .elements = act_elements, .fp32 = false });
    }

    pub fn remapOwnPicks(k: *const Kernels, stream: Stream, picks_in: u64, picks_out: u64, total: u32, first: u32, count: u32) !void {
        return moe_rt.launchOwnPicks(k, stream, picks_in, picks_out, total, first, count);
    }

    pub fn moeErgo(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, expert_norm_w: u64, picks: u64, pick_stride: u32, weights: u64, weight_stride: u32, out: u64, out_stride: u32, rows: usize, top_k: u32, eps: f32, in_f32: bool, out_f32: bool, norm_w_bf16: bool) !void {
        return moe_rt.launchMoeErgo(k, stream, l, x, x_stride, expert_norm_w, picks, pick_stride, weights, weight_stride, out, out_stride, rows, top_k, eps, in_f32, out_f32, norm_w_bf16);
    }
};

/// Collection of `TFQ` v6 dense shards uploaded to device memory (zero external table file).
pub const Tfp6Store = @import("tfq6_store.zig").Tfp6Store;

test {
    _ = @import("tfq6_host_test.zig");
}
