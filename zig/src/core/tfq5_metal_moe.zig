//! High-throughput Metal TFQ5 MoE dispatch: zero-barrier pre-FWHT + fused SwiGLU-FWHT + bucketed R=1/2/4 Split-K.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("frags.zig");
const fmt = @import("tfq3_format");
const tfq5 = fmt.tfq5;
const tf5m = @import("tfq5_metal.zig");

pub const Ref = tf5m.Ref;
pub const MoeLayer = tf5m.MoeLayer;

pub const FastParams = extern struct {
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
    split_k_gu: u32,
    split_k_dn: u32,
    add_to_out: u32,
    tile_base: u32,
};

pub const DecodeScratch = struct {
    tiles: Ref,
    dispatch: Ref,
    partials: Ref,
    act: Ref,
};

pub const PromptScratch = struct {
    meta: Ref,
    tiles: Ref,
    dispatch: Ref,
    xrot_dn: Ref,
    gu: Ref,
    act_rot: Ref,
};

pub const RateGroup = struct {
    r: [8]mtl.Pipeline,
    mixed: mtl.Pipeline,

    fn load(device: mtl.Device, lib: mtl.Library, comptime prefix: []const u8) !RateGroup {
        const suffixes = [8][]const u8{ "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10" };
        var r: [8]mtl.Pipeline = undefined;
        var n: usize = 0;
        errdefer for (0..n) |i| r[i].deinit();
        inline for (suffixes, 0..) |suf, i| {
            r[i] = try mtl.Pipeline.init(device, lib, prefix ++ "_" ++ suf, false);
            n = i + 1;
        }
        const mixed = try mtl.Pipeline.init(device, lib, prefix ++ "_mixed", false);
        return .{ .r = r, .mixed = mixed };
    }

    fn deinit(self: *RateGroup) void {
        self.mixed.deinit();
        for (self.r) |p| p.deinit();
    }

    pub fn pick(self: *const RateGroup, layer: MoeLayer) mtl.Pipeline {
        if (tfq5.validRateX2(layer.uniform_rate_x2)) return self.r[@intCast(layer.uniform_rate_x2 - 3)];
        return self.mixed;
    }
};

pub const FastPipelines = struct {
    prep_x: mtl.Pipeline,
    group_decode: mtl.Pipeline,
    gu_d1: RateGroup,
    dn_d1: RateGroup,
    gu_t: [4]RateGroup, // bucket 0=cnt1, 1=cnt2, 2=cnt3..4, 3=cnt5..8
    dn_t: [4]RateGroup,
    gu_reduce: mtl.Pipeline,
    dn_reduce: mtl.Pipeline,
    bin_prompt: mtl.Pipeline,
    gather_fwht_prompt: mtl.Pipeline,
    gather_fwht_i8_prompt: mtl.Pipeline,
    nax_gu: [6]RateGroup, // bucket 0=m16, 1=m32, 2=m64, 3=m96, 4=m128, 5=m256
    nax_dn: [6]RateGroup,
    swiglu_fwht_prompt: mtl.Pipeline,
    swiglu_fwht_i8_prompt: mtl.Pipeline,
    scatter_combine_prompt: mtl.Pipeline,
    /// The prompt kernels were built for tensor units: they requantize the LUT and activations to INT8.
    has_nax: bool,

    /// Only an explicit `int8_prompt` on tensor units builds the INT8 prompt kernels; else the stored LUT and FP16.
    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, int8_prompt: bool) !FastPipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const units = int8_prompt and device.tensorUnits();
        const text = try frags.precision.source(gpa, units, sources.core_tfq5_moe_fast, sources.nax, false);
        defer gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const prep_x = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_prep_x", false);
        errdefer prep_x.deinit();
        const group_decode = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_group_decode", false);
        errdefer group_decode.deinit();
        const gu_reduce = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_gu_reduce_swiglu", false);
        errdefer gu_reduce.deinit();
        const dn_reduce = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_dn_reduce_combine", false);
        errdefer dn_reduce.deinit();
        var gu_d1 = try RateGroup.load(device, lib, "tf_tfq5_moe_gu_d1");
        errdefer gu_d1.deinit();
        var dn_d1 = try RateGroup.load(device, lib, "tf_tfq5_moe_dn_d1");
        errdefer dn_d1.deinit();
        var gu_t: [4]RateGroup = .{
            try RateGroup.load(device, lib, "tf_tfq5_moe_gu_t1"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_gu_t2"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_gu_t4"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_gu_t8"),
        };
        errdefer for (&gu_t) |*g| g.deinit();
        var dn_t: [4]RateGroup = .{
            try RateGroup.load(device, lib, "tf_tfq5_moe_dn_t1"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_dn_t2"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_dn_t4"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_dn_t8"),
        };
        errdefer for (&dn_t) |*g| g.deinit();
        const bin_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_bin_prompt", false);
        errdefer bin_prompt.deinit();
        const gather_fwht_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_gather_fwht_prompt", false);
        errdefer gather_fwht_prompt.deinit();
        const gather_fwht_i8_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_gather_fwht_i8_prompt", false);
        errdefer gather_fwht_i8_prompt.deinit();
        var nax_gu: [6]RateGroup = .{
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m16"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m32"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m64"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m96"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m128"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_gu_m256"),
        };
        errdefer for (&nax_gu) |*g| g.deinit();
        var nax_dn: [6]RateGroup = .{
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m16"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m32"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m64"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m96"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m128"),
            try RateGroup.load(device, lib, "tf_tfq5_moe_nax_dn_m256"),
        };
        errdefer for (&nax_dn) |*g| g.deinit();
        const swiglu_fwht_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_swiglu_fwht_prompt", false);
        errdefer swiglu_fwht_prompt.deinit();
        const swiglu_fwht_i8_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_swiglu_fwht_i8_prompt", false);
        errdefer swiglu_fwht_i8_prompt.deinit();
        const scatter_combine_prompt = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_scatter_combine_prompt", false);
        errdefer scatter_combine_prompt.deinit();

        return .{
            .prep_x = prep_x,
            .group_decode = group_decode,
            .gu_d1 = gu_d1,
            .dn_d1 = dn_d1,
            .gu_t = gu_t,
            .dn_t = dn_t,
            .gu_reduce = gu_reduce,
            .dn_reduce = dn_reduce,
            .bin_prompt = bin_prompt,
            .gather_fwht_prompt = gather_fwht_prompt,
            .gather_fwht_i8_prompt = gather_fwht_i8_prompt,
            .nax_gu = nax_gu,
            .nax_dn = nax_dn,
            .swiglu_fwht_prompt = swiglu_fwht_prompt,
            .swiglu_fwht_i8_prompt = swiglu_fwht_i8_prompt,
            .scatter_combine_prompt = scatter_combine_prompt,
            .has_nax = units,
        };
    }

    pub fn deinit(self: *FastPipelines) void {
        self.scatter_combine_prompt.deinit();
        self.swiglu_fwht_i8_prompt.deinit();
        self.swiglu_fwht_prompt.deinit();
        for (&self.nax_dn) |*g| g.deinit();
        for (&self.nax_gu) |*g| g.deinit();
        self.gather_fwht_i8_prompt.deinit();
        self.gather_fwht_prompt.deinit();
        self.bin_prompt.deinit();
        for (&self.dn_t) |*g| g.deinit();
        for (&self.gu_t) |*g| g.deinit();
        self.dn_d1.deinit();
        self.gu_d1.deinit();
        self.dn_reduce.deinit();
        self.gu_reduce.deinit();
        self.group_decode.deinit();
        self.prep_x.deinit();
    }
};

/// Fixed Split-K per `(dims, inter)` independent of `rows` so decode `rows=1` and MTP `rows=2..16` are bit-exact.
pub fn decodeSplitKGu(dims: u32) u32 {
    const nbc = dims >> 7;
    return if (nbc >= 16) 4 else 1;
}

pub fn decodeSplitKDn(inter: u32) u32 {
    const nbc = inter >> 7;
    return if (nbc >= 16) 2 else 1;
}

/// Phase 1: pre-compute `x_rot` (+ tile bucketing for `rows > 1`). Caller emits a barrier before `encodeDecodeBody`.
pub fn encodeDecodePrep(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    picks: Ref,
    pick_stride: u32,
    sc: DecodeScratch,
    rows: u32,
    top_k: u32,
) !void {
    if (rows == 0 or rows > 16 or top_k == 0 or rows * top_k > 256) return error.InvalidTfq5Geometry;
    if (layer.dims == 0 or layer.inter == 0 or (layer.dims % 128) != 0 or (layer.inter % 128) != 0) {
        return error.InvalidTfq5Geometry;
    }
    const params: FastParams = .{
        .rows = rows,
        .dims = layer.dims,
        .inter = layer.inter,
        .experts = layer.num_experts,
        .top_k = top_k,
        .pick_stride = pick_stride,
        .out_slot_stride = top_k,
        .act_mode = 1,
        .param0 = 0,
        .param1 = 0,
        .x_stride = x_stride,
        .flags = 7,
        .split_k_gu = decodeSplitKGu(layer.dims),
        .split_k_dn = decodeSplitKDn(layer.inter),
        .add_to_out = 1,
        .tile_base = 0,
    };
    const xrot_off: usize = sc.partials.off + (18 << 20);
    e.setPipeline(p.prep_x);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
    e.setBuffer(layer.metas.buf, layer.metas.off, 2);
    e.setBuffer(picks.buf, picks.off, 3);
    e.setBuffer(sc.partials.buf, xrot_off, 4);
    e.setValue(params, 5);
    e.dispatchGroups(.{ .width = layer.dims >> 7, .height = @as(usize, rows) * top_k }, .{ .width = 32 });
    if (rows > 1) {
        e.setPipeline(p.group_decode);
        e.setBuffer(picks.buf, picks.off, 0);
        e.setBuffer(sc.tiles.buf, sc.tiles.off, 1);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 2);
        e.setValue(params, 3);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
    }
}

fn decodeParams(layer: MoeLayer, rows: u32, top_k: u32, pick_stride: u32, act_mode: tfq5.MoeActMode, param0: f32, param1: f32, add_to_out: bool) FastParams {
    return .{
        .rows = rows,
        .dims = layer.dims,
        .inter = layer.inter,
        .experts = layer.num_experts,
        .top_k = top_k,
        .pick_stride = pick_stride,
        .out_slot_stride = top_k,
        .act_mode = @backingInt(act_mode),
        .param0 = param0,
        .param1 = param1,
        .x_stride = layer.dims,
        .flags = 7,
        .split_k_gu = decodeSplitKGu(layer.dims),
        .split_k_dn = decodeSplitKDn(layer.inter),
        .add_to_out = @intFromBool(add_to_out),
        .tile_base = 0,
    };
}

/// Phase 2a: zero-barrier Split-K `gu` projection into `sc.partials`.
pub fn encodeDecodeGu(p: *const FastPipelines, e: mtl.ComputeEncoder, layer: MoeLayer, picks: Ref, pick_stride: u32, sc: DecodeScratch, rows: u32, top_k: u32) void {
    var params = decodeParams(layer, rows, top_k, pick_stride, .swiglu_plain, 0, 0, true);
    const xrot_off: usize = sc.partials.off + (18 << 20);
    if (rows == 1) {
        e.setPipeline(p.gu_d1.pick(layer));
        e.setBuffer(layer.words.buf, layer.words.off, 0);
        e.setBuffer(layer.scales.buf, layer.scales.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 3);
        e.setBuffer(sc.partials.buf, xrot_off, 4);
        e.setBuffer(picks.buf, picks.off, 5);
        e.setBuffer(sc.partials.buf, sc.partials.off, 6);
        e.setValue(params, 7);
        e.dispatchGroups(.{ .width = (layer.inter >> 7) * params.split_k_gu, .height = top_k, .depth = 2 }, .{ .width = 256 });
    } else {
        for (0..4) |b| {
            params.tile_base = @intCast(b * 256);
            e.setPipeline(p.gu_t[b].pick(layer));
            e.setBuffer(layer.words.buf, layer.words.off, 0);
            e.setBuffer(layer.scales.buf, layer.scales.off, 1);
            e.setBuffer(layer.metas.buf, layer.metas.off, 2);
            e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 3);
            e.setBuffer(sc.partials.buf, xrot_off, 4);
            e.setBuffer(sc.tiles.buf, sc.tiles.off, 5);
            e.setBuffer(sc.partials.buf, sc.partials.off, 6);
            e.setValue(params, 7);
            e.dispatchIndirect(sc.dispatch.buf, sc.dispatch.off + b * 32, .{ .width = 256 });
        }
    }
}

/// Phase 2b: fused Split-K `gu` reduce + inv-FWHT + sv + SwiGLU + down_su + FWHT -> half `sc.act`.
pub fn encodeDecodeGuReduce(p: *const FastPipelines, e: mtl.ComputeEncoder, layer: MoeLayer, picks: Ref, pick_stride: u32, sc: DecodeScratch, rows: u32, top_k: u32, act_mode: tfq5.MoeActMode, param0: f32, param1: f32) void {
    const params = decodeParams(layer, rows, top_k, pick_stride, act_mode, param0, param1, true);
    e.setPipeline(p.gu_reduce);
    e.setBuffer(sc.partials.buf, sc.partials.off, 0);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
    e.setBuffer(layer.metas.buf, layer.metas.off, 2);
    e.setBuffer(picks.buf, picks.off, 3);
    e.setBuffer(sc.act.buf, sc.act.off, 4);
    e.setValue(params, 5);
    e.dispatchGroups(.{ .width = layer.inter >> 7, .height = @as(usize, rows) * top_k }, .{ .width = 32 });
}

/// Phase 2c: zero-barrier Split-K `dn` projection into `sc.partials`.
pub fn encodeDecodeDn(p: *const FastPipelines, e: mtl.ComputeEncoder, layer: MoeLayer, picks: Ref, pick_stride: u32, sc: DecodeScratch, rows: u32, top_k: u32) void {
    var params = decodeParams(layer, rows, top_k, pick_stride, .swiglu_plain, 0, 0, true);
    if (rows == 1) {
        e.setPipeline(p.dn_d1.pick(layer));
        e.setBuffer(layer.words.buf, layer.words.off, 0);
        e.setBuffer(layer.scales.buf, layer.scales.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 3);
        e.setBuffer(sc.act.buf, sc.act.off, 4);
        e.setBuffer(picks.buf, picks.off, 5);
        e.setBuffer(sc.partials.buf, sc.partials.off, 6);
        e.setValue(params, 7);
        e.dispatchGroups(.{ .width = (layer.dims >> 7) * params.split_k_dn, .height = top_k }, .{ .width = 256 });
    } else {
        for (0..4) |b| {
            params.tile_base = @intCast(b * 256);
            e.setPipeline(p.dn_t[b].pick(layer));
            e.setBuffer(layer.words.buf, layer.words.off, 0);
            e.setBuffer(layer.scales.buf, layer.scales.off, 1);
            e.setBuffer(layer.metas.buf, layer.metas.off, 2);
            e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 3);
            e.setBuffer(sc.act.buf, sc.act.off, 4);
            e.setBuffer(sc.tiles.buf, sc.tiles.off, 5);
            e.setBuffer(sc.partials.buf, sc.partials.off, 6);
            e.setValue(params, 7);
            e.dispatchIndirect(sc.dispatch.buf, sc.dispatch.off + b * 32 + 16, .{ .width = 256 });
        }
    }
}

/// Phase 2d: fixed-order Split-K `dn` reduce + inv-FWHT + sv + weighted combine onto `out`.
pub fn encodeDecodeDnReduce(p: *const FastPipelines, e: mtl.ComputeEncoder, layer: MoeLayer, picks: Ref, pick_stride: u32, wts: Ref, out: Ref, sc: DecodeScratch, rows: u32, top_k: u32, add_to_out: bool) void {
    const params = decodeParams(layer, rows, top_k, pick_stride, .swiglu_plain, 0, 0, add_to_out);
    e.setPipeline(p.dn_reduce);
    e.setBuffer(sc.partials.buf, sc.partials.off, 0);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
    e.setBuffer(layer.metas.buf, layer.metas.off, 2);
    e.setBuffer(picks.buf, picks.off, 3);
    e.setBuffer(wts.buf, wts.off, 4);
    e.setBuffer(out.buf, out.off, 5);
    e.setValue(params, 6);
    e.dispatchGroups(.{ .width = layer.dims >> 7, .height = rows }, .{ .width = 32 });
}

/// Phase 2: zero-barrier Split-K `gu` -> fused `SwiGLU+down_FWHT` -> Split-K `dn` -> fused weighted combine onto `out`.
pub fn encodeDecodeBody(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    picks: Ref,
    pick_stride: u32,
    wts: Ref,
    out: Ref,
    sc: DecodeScratch,
    rows: u32,
    top_k: u32,
    act_mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    add_to_out: bool,
) !void {
    encodeDecodeGu(p, e, layer, picks, pick_stride, sc, rows, top_k);
    e.barrier();
    encodeDecodeGuReduce(p, e, layer, picks, pick_stride, sc, rows, top_k, act_mode, param0, param1);
    e.barrier();
    encodeDecodeDn(p, e, layer, picks, pick_stride, sc, rows, top_k);
    e.barrier();
    encodeDecodeDnReduce(p, e, layer, picks, pick_stride, wts, out, sc, rows, top_k, add_to_out);
}

/// Encodes zero-barrier pre-FWHT + bucketed R=1/2/4 Split-K TFQ5 MoE decode + fused weighted combine onto `out`.
pub fn encodeDecodeFast(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    picks: Ref,
    pick_stride: u32,
    wts: Ref,
    out: Ref,
    sc: DecodeScratch,
    rows: u32,
    top_k: u32,
    act_mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    add_to_out: bool,
) !void {
    try encodeDecodePrep(p, e, layer, x, x_stride, picks, pick_stride, sc, rows, top_k);
    e.barrier();
    try encodeDecodeBody(p, e, layer, picks, pick_stride, wts, out, sc, rows, top_k, act_mode, param0, param1, add_to_out);
}

const prompt = @import("tfq5_metal_moe_prompt.zig");
pub const encodePromptNaxBin = prompt.encodePromptNaxBin;
pub const encodePromptNaxGather = prompt.encodePromptNaxGather;
pub const encodePromptNaxPrep = prompt.encodePromptNaxPrep;
pub const encodePromptNaxBody = prompt.encodePromptNaxBody;
pub const encodePromptNax = prompt.encodePromptNax;
