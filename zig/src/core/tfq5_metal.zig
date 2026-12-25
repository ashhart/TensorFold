//! Apple Silicon Metal TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw) dense, mixed-rowblk, and fused MoE pipelines.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("frags.zig");
const tfq5 = @import("tfq3_format").tfq5;

pub const Params = extern struct {
    M: u32,
    N: u32,
    C: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    split_k: u32,
    flags: u32,
};

pub const MoeParams = extern struct {
    rows: u32,
    dims: u32,
    inter: u32,
    experts: u32,
    top_k: u32,
    pick_stride: u32,
    out_slot_stride: u32,
    act_mode: u32,
    param0: f32,
    param1: f32,
    x_stride: u32,
    flags: u32,
};

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Weight = struct {
    words: Ref,
    scales: Ref,
    lut_fp16: Ref,
    su: ?Ref = null,
    sv: ?Ref = null,
    rowblk_rates: ?Ref = null,
    rowblk_word_offs: ?Ref = null,
    n: u32,
    k: u32,
    rate_x2: u32,

    pub fn isMixed(self: Weight) bool {
        return self.rowblk_rates != null and self.rowblk_word_offs != null;
    }
};

pub const MoeLayer = struct {
    words: Ref,
    scales: Ref,
    su_sv: Ref,
    metas: Ref,
    lut_fp16: Ref,
    num_experts: u32,
    expert_first: u32 = 0,
    dims: u32,
    inter: u32,
};

const decode1_names = [8][]const u8{
    "tf_tfq5_decode1_r3", "tf_tfq5_decode1_r4", "tf_tfq5_decode1_r5", "tf_tfq5_decode1_r6",
    "tf_tfq5_decode1_r7", "tf_tfq5_decode1_r8", "tf_tfq5_decode1_r9", "tf_tfq5_decode1_r10",
};
const decode4_names = [8][]const u8{
    "tf_tfq5_decode4_r3", "tf_tfq5_decode4_r4", "tf_tfq5_decode4_r5", "tf_tfq5_decode4_r6",
    "tf_tfq5_decode4_r7", "tf_tfq5_decode4_r8", "tf_tfq5_decode4_r9", "tf_tfq5_decode4_r10",
};
const prompt_names = [8][]const u8{
    "tf_tfq5_prompt_nax_r3", "tf_tfq5_prompt_nax_r4", "tf_tfq5_prompt_nax_r5", "tf_tfq5_prompt_nax_r6",
    "tf_tfq5_prompt_nax_r7", "tf_tfq5_prompt_nax_r8", "tf_tfq5_prompt_nax_r9", "tf_tfq5_prompt_nax_r10",
};

/// Split-K in `1..8` from the shape alone: one sum order at any batch. Opt-in TF_TFQ5_SHAPE_SPLIT=1.
var shape_split_env: ?bool = null;
pub fn shapeSplit() bool {
    if (shape_split_env == null) shape_split_env = (@import("sys").environment.read(bool, "TF_TFQ5_SHAPE_SPLIT", false) catch false);
    return shape_split_env.?;
}

pub fn pickSplitK(n: u32, k: u32) u32 {
    if (n < 128 or k < 256) return 1;
    const nbr = n >> 7;
    if (nbr >= 128) return 1;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min((128 + nbr - 1) / nbr, k >> 7)));
}

/// Main's row-aware selection: small-R projections saturate the GPU cores, one sum order per row count.
pub fn pickSplitKRows(n: u32, k: u32, rows: u32) u32 {
    if (rows == 0 or rows > 8 or n < 128 or k < 256) return 1;
    const nbr = n >> 7;
    const nbc = k >> 7;
    const r_tiles: u32 = if (rows == 1) 1 else (rows + 3) / 4;
    const active = nbr * r_tiles;
    const target_tgs: u32 = 128;
    if (active >= target_tgs) return 1;
    const want = (target_tgs + active - 1) / active;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min(want, nbc)));
}

/// The selector a decode call uses: the opt-in shape-only split, else main's row-aware split.
pub fn pickSplitKFor(n: u32, k: u32, rows: u32) u32 {
    return if (shapeSplit()) pickSplitK(n, k) else pickSplitKRows(n, k, rows);
}

pub const Pipelines = struct {
    fwht_x: mtl.Pipeline,
    reduce_sv: mtl.Pipeline,
    decode1: [8]mtl.Pipeline,
    decode4: [8]mtl.Pipeline,
    prompt_nax: [8]mtl.Pipeline,
    decode1_mixed: mtl.Pipeline,
    decode4_mixed: mtl.Pipeline,
    prompt_nax_mixed: mtl.Pipeline,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const text = try frags.source(device, gpa, sources.core_tfq5);
        defer gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const fwht_x = try mtl.Pipeline.init(device, lib, "tf_tfq5_fwht_x", false);
        errdefer fwht_x.deinit();
        const reduce_sv = try mtl.Pipeline.init(device, lib, "tf_tfq5_reduce_sv", false);
        errdefer reduce_sv.deinit();

        var d1: [8]mtl.Pipeline = undefined;
        var d4: [8]mtl.Pipeline = undefined;
        var pn: [8]mtl.Pipeline = undefined;
        var made1: usize = 0;
        var made4: usize = 0;
        var madep: usize = 0;
        errdefer {
            for (d1[0..made1]) |p| p.deinit();
            for (d4[0..made4]) |p| p.deinit();
            for (pn[0..madep]) |p| p.deinit();
        }
        for (0..8) |i| {
            d1[i] = try mtl.Pipeline.init(device, lib, decode1_names[i], false);
            made1 += 1;
            d4[i] = try mtl.Pipeline.init(device, lib, decode4_names[i], false);
            made4 += 1;
            pn[i] = try mtl.Pipeline.init(device, lib, prompt_names[i], false);
            madep += 1;
            if (d1[i].simdWidth() != 32 or d1[i].maxThreads() < 256 or pn[i].maxThreads() < 256) {
                return error.UnsupportedTfq5Pipeline;
            }
        }
        const d1m = try mtl.Pipeline.init(device, lib, "tf_tfq5_decode1_mixed", false);
        errdefer d1m.deinit();
        const d4m = try mtl.Pipeline.init(device, lib, "tf_tfq5_decode4_mixed", false);
        errdefer d4m.deinit();
        const pnm = try mtl.Pipeline.init(device, lib, "tf_tfq5_prompt_nax_mixed", false);
        errdefer pnm.deinit();
        if (d1m.maxThreads() < 256 or d4m.maxThreads() < 256 or pnm.maxThreads() < 256) {
            return error.UnsupportedTfq5Pipeline;
        }
        return .{
            .fwht_x = fwht_x,
            .reduce_sv = reduce_sv,
            .decode1 = d1,
            .decode4 = d4,
            .prompt_nax = pn,
            .decode1_mixed = d1m,
            .decode4_mixed = d4m,
            .prompt_nax_mixed = pnm,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.prompt_nax_mixed.deinit();
        self.decode4_mixed.deinit();
        self.decode1_mixed.deinit();
        self.fwht_x.deinit();
        self.reduce_sv.deinit();
        for (self.decode1) |p| p.deinit();
        for (self.decode4) |p| p.deinit();
        for (self.prompt_nax) |p| p.deinit();
    }
};

pub const grouped = @import("tfq5_metal_grouped.zig");

pub const MoePipelines = struct {
    moe_gu: mtl.Pipeline,
    moe_down: mtl.Pipeline,
    own_picks: mtl.Pipeline,
    /// The kernels for 8..64-row calls grouped by expert, or null where their library does not build.
    group: ?grouped.Grouped = null,

    pub fn load(device: mtl.Device) !MoePipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.core_tfq5_moe, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const moe_gu = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_gu_swiglu", false);
        errdefer moe_gu.deinit();
        const moe_down = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_down", false);
        errdefer moe_down.deinit();
        const own_picks = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_own_picks", false);
        errdefer own_picks.deinit();
        if (moe_gu.maxThreads() < 256 or moe_down.maxThreads() < 256) return error.UnsupportedTfq5Pipeline;
        return .{ .moe_gu = moe_gu, .moe_down = moe_down, .own_picks = own_picks, .group = grouped.Grouped.load(device) };
    }

    pub fn deinit(self: *MoePipelines) void {
        if (self.group) |*g| g.deinit();
        self.own_picks.deinit();
        self.moe_down.deinit();
        self.moe_gu.deinit();
    }
};

fn flagsWord(has_su: bool, has_sv: bool, in_f32: bool, out_f32: bool) u32 {
    return @as(u32, @intFromBool(has_su)) |
        (@as(u32, @intFromBool(has_sv)) << 1) |
        (@as(u32, @intFromBool(in_f32)) << 2) |
        (@as(u32, @intFromBool(out_f32)) << 3);
}

/// Encodes Split-K Metal decode (uniform or `FLAG_PER_ROWBLK_RATE` mixed; `split_k_req == 0` picks automatic Split-K).
pub fn encodeDecode(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    y: Ref,
    partials: ?Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    split_k_req: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    if (w.isMixed()) return encodeDecodeMixed(p, e, w, x, y, partials, rows, ldx, ldo, split_k_req, in_f32, out_f32);
    if (!tfq5.validRateX2(w.rate_x2)) return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const idx: usize = @intCast(w.rate_x2 - 3);
    const nbc = w.k >> 7;
    const split_k = if (split_k_req == 0) pickSplitKFor(w.n, w.k, rows) else @min(split_k_req, nbc);
    const part_ref = if (split_k > 1) (partials orelse return error.MissingPartialsBuffer) else y;
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = w.rate_x2,
        .split_k = split_k,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    const use_r4 = rows > 1;
    const row_groups: usize = if (use_r4) (rows + 3) / 4 else rows;
    e.setPipeline(if (use_r4) p.decode4[idx] else p.decode1[idx]);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(su_ref.buf, su_ref.off, 3);
    e.setBuffer(sv_ref.buf, sv_ref.off, 4);
    e.setBuffer(x.buf, x.off, 5);
    e.setBuffer(y.buf, y.off, 6);
    e.setBuffer(part_ref.buf, part_ref.off, 7);
    e.setValue(params, 8);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = split_k, .depth = row_groups }, .{ .width = 256 });

    if (split_k > 1) {
        e.barrier();
        e.setPipeline(p.reduce_sv);
        e.setBuffer(part_ref.buf, part_ref.off, 0);
        e.setBuffer(sv_ref.buf, sv_ref.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(params, 3);
        e.dispatchGroups(.{ .width = w.n >> 7, .height = rows }, .{ .width = 32 });
    }
}

/// Encodes Split-K Metal decode for a `FLAG_PER_ROWBLK_RATE` mixed-width tensor.
pub fn encodeDecodeMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    y: Ref,
    partials: ?Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    split_k_req: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    const rates_ref = w.rowblk_rates orelse return error.InvalidTfq5Rate;
    const offs_ref = w.rowblk_word_offs orelse return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const nbc = w.k >> 7;
    const split_k = if (split_k_req == 0) pickSplitKFor(w.n, w.k, rows) else @min(split_k_req, nbc);
    const part_ref = if (split_k > 1) (partials orelse return error.MissingPartialsBuffer) else y;
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = 0,
        .split_k = split_k,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    const use_r4 = rows > 1;
    const row_groups: usize = if (use_r4) (rows + 3) / 4 else rows;
    e.setPipeline(if (use_r4) p.decode4_mixed else p.decode1_mixed);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(su_ref.buf, su_ref.off, 3);
    e.setBuffer(sv_ref.buf, sv_ref.off, 4);
    e.setBuffer(x.buf, x.off, 5);
    e.setBuffer(y.buf, y.off, 6);
    e.setBuffer(part_ref.buf, part_ref.off, 7);
    e.setValue(params, 8);
    e.setBuffer(rates_ref.buf, rates_ref.off, 9);
    e.setBuffer(offs_ref.buf, offs_ref.off, 10);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = split_k, .depth = row_groups }, .{ .width = 256 });

    if (split_k > 1) {
        e.barrier();
        e.setPipeline(p.reduce_sv);
        e.setBuffer(part_ref.buf, part_ref.off, 0);
        e.setBuffer(sv_ref.buf, sv_ref.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(params, 3);
        e.dispatchGroups(.{ .width = w.n >> 7, .height = rows }, .{ .width = 32 });
    }
}

/// Encodes input `su` + FWHT-128 followed by `BM=64, BN=128` NAX prefill (uniform or mixed-rowblk).
pub fn encodePromptNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    x_rot: Ref,
    y: Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    if (w.isMixed()) return encodePromptNaxMixed(p, e, w, x, x_rot, y, rows, ldx, ldo, in_f32, out_f32);
    if (!tfq5.validRateX2(w.rate_x2)) return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const idx: usize = @intCast(w.rate_x2 - 3);
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = w.rate_x2,
        .split_k = 1,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    e.setPipeline(p.fwht_x);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(su_ref.buf, su_ref.off, 1);
    e.setBuffer(x_rot.buf, x_rot.off, 2);
    e.setValue(params, 3);
    e.dispatchGroups(.{ .width = w.k >> 7, .height = rows }, .{ .width = 32 });
    e.barrier();

    e.setPipeline(p.prompt_nax[idx]);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(sv_ref.buf, sv_ref.off, 3);
    e.setBuffer(x_rot.buf, x_rot.off, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.setValue(params, 6);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = (rows + 63) / 64 }, .{ .width = 256 });
}

/// Encodes `BM=64, BN=128` NAX prefill for a `FLAG_PER_ROWBLK_RATE` mixed-width tensor.
pub fn encodePromptNaxMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    x_rot: Ref,
    y: Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    const rates_ref = w.rowblk_rates orelse return error.InvalidTfq5Rate;
    const offs_ref = w.rowblk_word_offs orelse return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = 0,
        .split_k = 1,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    e.setPipeline(p.fwht_x);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(su_ref.buf, su_ref.off, 1);
    e.setBuffer(x_rot.buf, x_rot.off, 2);
    e.setValue(params, 3);
    e.dispatchGroups(.{ .width = w.k >> 7, .height = rows }, .{ .width = 32 });
    e.barrier();

    e.setPipeline(p.prompt_nax_mixed);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(sv_ref.buf, sv_ref.off, 3);
    e.setBuffer(x_rot.buf, x_rot.off, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.setValue(params, 6);
    e.setBuffer(rates_ref.buf, rates_ref.off, 7);
    e.setBuffer(offs_ref.buf, offs_ref.off, 8);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = (rows + 63) / 64 }, .{ .width = 256 });
}

/// Encodes fused Metal TFQ5 MoE (`tf_tfq5_moe_gu_swiglu` + `tf_tfq5_moe_down`) with mixed per-projection rates.
pub fn encodeMoe(
    p: *const MoePipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    picks: Ref,
    pick_stride: u32,
    act_scratch: Ref,
    ey: Ref,
    out_slot_stride: u32,
    rows: u32,
    top_k: u32,
    act_mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
    act_f32: bool,
) !void {
    if (rows == 0 or top_k == 0 or layer.dims == 0 or layer.inter == 0 or
        (layer.dims % 128) != 0 or (layer.inter % 128) != 0 or x_stride < layer.dims)
    {
        return error.InvalidTfq5Geometry;
    }
    const flags: u32 = @as(u32, @intFromBool(in_f32)) |
        (@as(u32, @intFromBool(out_f32)) << 1) |
        (@as(u32, @intFromBool(act_f32)) << 2);
    const params: MoeParams = .{
        .rows = rows,
        .dims = layer.dims,
        .inter = layer.inter,
        .experts = layer.num_experts,
        .top_k = top_k,
        .pick_stride = pick_stride,
        .out_slot_stride = out_slot_stride,
        .act_mode = @backingInt(act_mode),
        .param0 = param0,
        .param1 = param1,
        .x_stride = x_stride,
        .flags = flags,
    };
    if (p.group) |*g| if (grouped.plan.takes(rows, top_k, layer.num_experts, layer.dims, layer.inter)) {
        g.encode(e, layer, x, picks, act_scratch, ey, params);
        return;
    };
    return encodeMoePairs(p, e, layer, x, picks, act_scratch, ey, params);
}

/// The per-pair kernels: one threadgroup a route pair and output block, each reading its expert's weights.
pub fn encodeMoePairs(p: *const MoePipelines, e: mtl.ComputeEncoder, layer: MoeLayer, x: Ref, picks: Ref, act_scratch: Ref, ey: Ref, params: MoeParams) void {
    const rows = params.rows;
    const top_k = params.top_k;
    const slots: usize = @as(usize, rows) * @as(usize, top_k);

    e.setPipeline(p.moe_gu);
    e.setBuffer(layer.words.buf, layer.words.off, 0);
    e.setBuffer(layer.scales.buf, layer.scales.off, 1);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 2);
    e.setBuffer(layer.metas.buf, layer.metas.off, 3);
    e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 4);
    e.setBuffer(x.buf, x.off, 5);
    e.setBuffer(picks.buf, picks.off, 6);
    e.setBuffer(act_scratch.buf, act_scratch.off, 7);
    e.setValue(params, 8);
    e.dispatchGroups(.{ .width = layer.inter >> 7, .height = slots }, .{ .width = 256 });
    e.barrier();

    e.setPipeline(p.moe_down);
    e.setBuffer(layer.words.buf, layer.words.off, 0);
    e.setBuffer(layer.scales.buf, layer.scales.off, 1);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 2);
    e.setBuffer(layer.metas.buf, layer.metas.off, 3);
    e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 4);
    e.setBuffer(act_scratch.buf, act_scratch.off, 5);
    e.setBuffer(picks.buf, picks.off, 6);
    e.setBuffer(ey.buf, ey.off, 7);
    e.setValue(params, 8);
    e.dispatchGroups(.{ .width = layer.dims >> 7, .height = slots }, .{ .width = 256 });
}

/// Remaps global routed expert ids into `[0, count)` for EP-in-TP on Metal, marking non-owned slots `-1`.
pub fn encodeOwnPicks(
    p: *const MoePipelines,
    e: mtl.ComputeEncoder,
    picks_in: Ref,
    picks_out: Ref,
    total: u32,
    first: u32,
    count: u32,
) void {
    if (total == 0) return;
    e.setPipeline(p.own_picks);
    e.setBuffer(picks_in.buf, picks_in.off, 0);
    e.setBuffer(picks_out.buf, picks_out.off, 1);
    e.setValue([4]u32{ total, first, count, 0 }, 2);
    e.dispatchThreads(.{ .width = total }, .{ .width = 256 });
}

test "TFQ5 Metal: Split-K heuristic saturates cores on small-R projections" {
    try std.testing.expectEqual(@as(u32, 4), pickSplitK(4096, 14336));
    try std.testing.expectEqual(@as(u32, 2), pickSplitK(8192, 14336));
    // 14336/128 = 112 row blocks < 128 threadgroups, so ceil(128/112) = 2 at any row count.
    try std.testing.expectEqual(@as(u32, 2), pickSplitK(14336, 4096));
    try std.testing.expectEqual(@as(u32, 1), pickSplitK(16384, 4096));
}

test "TFQ5 Metal: the shape-only split is opt-in, and the default keeps main's row-aware selection" {
    // default: main's row-aware split, so default serving's fold order is unchanged
    try std.testing.expect(!shapeSplit());
    try std.testing.expectEqual(@as(u32, 4), pickSplitKFor(4096, 512, 1));
    try std.testing.expectEqual(@as(u32, 4), pickSplitKFor(4096, 512, 4));
    try std.testing.expectEqual(@as(u32, 2), pickSplitKFor(4096, 512, 8));
    // the opt-in selects the shape-only split: one sum order at any batch
    shape_split_env = true;
    defer shape_split_env = null;
    try std.testing.expectEqual(@as(u32, 4), pickSplitKFor(4096, 512, 1));
    try std.testing.expectEqual(@as(u32, 4), pickSplitKFor(4096, 512, 4));
    try std.testing.expectEqual(@as(u32, 4), pickSplitKFor(4096, 512, 8));
}
