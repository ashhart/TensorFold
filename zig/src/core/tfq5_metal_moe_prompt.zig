//! GPU-grouped 6-bucket Metal 4 NAX TFQ5 MoE prompt prefill dispatch (exact per-128-block INT8 + M1-M4 fallback).
const mtl = @import("metal");
const fmt = @import("tfq3_format");
const tfq5 = fmt.tfq5;
const moe = @import("tfq5_metal_moe.zig");

const Ref = moe.Ref;
const MoeLayer = moe.MoeLayer;
const FastParams = moe.FastParams;
const FastPipelines = moe.FastPipelines;
const PromptScratch = moe.PromptScratch;

/// Phase 1 of prompt NAX MoE: bin active slots by expert into 6 tile buckets (`m16..m256`) and quantize `lut2048`.
pub fn encodePromptNaxBin(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    picks: Ref,
    pick_stride: u32,
    sc: PromptScratch,
    rows: u32,
    top_k: u32,
) !void {
    if (rows == 0 or top_k == 0 or rows * top_k > 65536 or layer.num_experts > 512) return error.InvalidTfq5Geometry;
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
        .x_stride = layer.dims,
        .flags = 7,
        .split_k_gu = 1,
        .split_k_dn = 1,
        .add_to_out = 1,
        .tile_base = 0,
    };
    e.setPipeline(p.bin_prompt);
    e.setBuffer(picks.buf, picks.off, 0);
    e.setBuffer(sc.meta.buf, sc.meta.off, 1);
    e.setBuffer(sc.tiles.buf, sc.tiles.off, 2);
    e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 3);
    e.setValue(params, 4);
    e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 5);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

/// Phase 2 of prompt NAX MoE: fused gate+up gather + su + FWHT-128 into per-128-block int8 (NAX) or half `x_rot`.
pub fn encodePromptNaxGather(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    sc: PromptScratch,
    rows: u32,
    top_k: u32,
) void {
    const params: FastParams = .{
        .rows = rows,
        .dims = layer.dims,
        .inter = layer.inter,
        .experts = layer.num_experts,
        .top_k = top_k,
        .pick_stride = top_k,
        .out_slot_stride = top_k,
        .act_mode = 1,
        .param0 = 0,
        .param1 = 0,
        .x_stride = x_stride,
        .flags = 7,
        .split_k_gu = 1,
        .split_k_dn = 1,
        .add_to_out = 1,
        .tile_base = 0,
    };
    const slots: usize = @as(usize, rows) * top_k;
    if (p.has_nax) {
        e.setPipeline(p.gather_fwht_i8_prompt);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(sc.meta.buf, sc.meta.off, 3);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 4);
        e.setBuffer(sc.xrot_dn.buf, sc.xrot_dn.off, 5);
        e.setValue(params, 6);
        e.dispatchGroups(.{ .width = layer.dims >> 7, .height = (slots + 7) / 8 }, .{ .width = 256 });
    } else {
        e.setPipeline(p.gather_fwht_prompt);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(sc.meta.buf, sc.meta.off, 3);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 4);
        e.setBuffer(sc.xrot_dn.buf, sc.xrot_dn.off, 5);
        e.setValue(params, 6);
        e.dispatchGroups(.{ .width = layer.dims >> 7, .height = (slots + 7) / 8 }, .{ .width = 256 });
    }
}

/// Encodes prompt NAX MoE phases 1-2 (`bin_prompt` + `gather_fwht`); caller emits barrier before `encodePromptNaxBody`.
pub fn encodePromptNaxPrep(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    picks: Ref,
    pick_stride: u32,
    sc: PromptScratch,
    rows: u32,
    top_k: u32,
) !void {
    try encodePromptNaxBin(p, e, layer, picks, pick_stride, sc, rows, top_k);
    e.barrier();
    encodePromptNaxGather(p, e, layer, x, x_stride, sc, rows, top_k);
}

/// Encodes GPU-grouped NAX TFQ5 MoE prefill phases 3-6 (`nax_gu` -> `swiglu` -> `nax_dn` -> `scatter_combine`).
pub fn encodePromptNaxBody(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    wts: Ref,
    out: Ref,
    sc: PromptScratch,
    rows: u32,
    top_k: u32,
    act_mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    add_to_out: bool,
) !void {
    var params: FastParams = .{
        .rows = rows,
        .dims = layer.dims,
        .inter = layer.inter,
        .experts = layer.num_experts,
        .top_k = top_k,
        .pick_stride = top_k,
        .out_slot_stride = top_k,
        .act_mode = @backingInt(act_mode),
        .param0 = param0,
        .param1 = param1,
        .x_stride = layer.dims,
        .flags = 7,
        .split_k_gu = 1,
        .split_k_dn = 1,
        .add_to_out = @intFromBool(add_to_out),
        .tile_base = 0,
    };
    const slots: usize = @as(usize, rows) * top_k;

    // 3. Indirect 6-bucket exact per-128-block INT8 warp-specialized (4c8p / 8c8p / 16c8p) gate+up.
    for (0..6) |b| {
        const tpg: usize = if (!p.has_nax) 256 else if (b == 5) 768 else if (b >= 3) 512 else 384;
        params.tile_base = @intCast(b * 512);
        e.setPipeline(p.nax_gu[b].pick(layer));
        e.setBuffer(layer.words.buf, layer.words.off, 0);
        e.setBuffer(layer.scales.buf, layer.scales.off, 1);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 2);
        e.setBuffer(layer.metas.buf, layer.metas.off, 3);
        e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 4);
        e.setBuffer(sc.xrot_dn.buf, sc.xrot_dn.off, 5);
        e.setBuffer(sc.tiles.buf, sc.tiles.off, 6);
        e.setBuffer(sc.gu.buf, sc.gu.off, 7);
        e.setValue(params, 8);
        e.dispatchIndirect(sc.dispatch.buf, sc.dispatch.off + b * 32, .{ .width = tpg });
    }
    params.tile_base = 0;
    e.barrier();

    // 4. 1-pass zero-barrier inv-FWHT-128 + gate/up_sv + SwiGLU + down_su + FWHT-128 -> int8 (NAX) or half act_rot.
    if (p.has_nax) {
        e.setPipeline(p.swiglu_fwht_i8_prompt);
        e.setBuffer(sc.gu.buf, sc.gu.off, 0);
        e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(sc.meta.buf, sc.meta.off, 3);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 4);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 5);
        e.setValue(params, 6);
        e.dispatchGroups(.{ .width = layer.inter >> 7, .height = (slots + 7) / 8 }, .{ .width = 256 });
    } else {
        e.setPipeline(p.swiglu_fwht_prompt);
        e.setBuffer(sc.gu.buf, sc.gu.off, 0);
        e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
        e.setBuffer(layer.metas.buf, layer.metas.off, 2);
        e.setBuffer(sc.meta.buf, sc.meta.off, 3);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 4);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 5);
        e.setValue(params, 6);
        e.dispatchGroups(.{ .width = layer.inter >> 7, .height = (slots + 7) / 8 }, .{ .width = 256 });
    }
    e.barrier();

    // 5. Indirect 6-bucket exact per-128-block INT8 warp-specialized (4c8p / 8c8p / 16c8p) down.
    for (0..6) |b| {
        const tpg: usize = if (!p.has_nax) 256 else if (b == 5) 768 else if (b >= 3) 512 else 384;
        params.tile_base = @intCast(b * 512);
        e.setPipeline(p.nax_dn[b].pick(layer));
        e.setBuffer(layer.words.buf, layer.words.off, 0);
        e.setBuffer(layer.scales.buf, layer.scales.off, 1);
        e.setBuffer(sc.dispatch.buf, sc.dispatch.off, 2);
        e.setBuffer(layer.metas.buf, layer.metas.off, 3);
        e.setBuffer(layer.lut_fp16.buf, layer.lut_fp16.off, 4);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 5);
        e.setBuffer(sc.tiles.buf, sc.tiles.off, 6);
        e.setBuffer(sc.xrot_dn.buf, sc.xrot_dn.off, 7);
        e.setValue(params, 8);
        e.dispatchIndirect(sc.dispatch.buf, sc.dispatch.off + b * 32 + 16, .{ .width = tpg });
    }
    params.tile_base = 0;
    e.barrier();

    // 6. 8-simdgroup fused inv-FWHT-128 + down_sv + deterministic weighted combine directly onto out.
    e.setPipeline(p.scatter_combine_prompt);
    e.setBuffer(sc.xrot_dn.buf, sc.xrot_dn.off, 0);
    e.setBuffer(layer.su_sv.buf, layer.su_sv.off, 1);
    e.setBuffer(layer.metas.buf, layer.metas.off, 2);
    e.setBuffer(sc.meta.buf, sc.meta.off, 3);
    e.setBuffer(wts.buf, wts.off, 4);
    e.setBuffer(out.buf, out.off, 5);
    e.setValue(params, 6);
    e.dispatchGroups(.{ .width = layer.dims >> 7, .height = (rows + 7) / 8 }, .{ .width = 256 });
}

/// Encodes GPU-grouped NAX Tensor-Unit TFQ5 MoE prefill + deterministic weighted combine onto `out`.
pub fn encodePromptNax(
    p: *const FastPipelines,
    e: mtl.ComputeEncoder,
    layer: MoeLayer,
    x: Ref,
    x_stride: u32,
    picks: Ref,
    pick_stride: u32,
    wts: Ref,
    out: Ref,
    sc: PromptScratch,
    rows: u32,
    top_k: u32,
    act_mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    add_to_out: bool,
) !void {
    try encodePromptNaxPrep(p, e, layer, x, x_stride, picks, pick_stride, sc, rows, top_k);
    e.barrier();
    try encodePromptNaxBody(p, e, layer, wts, out, sc, rows, top_k, act_mode, param0, param1, add_to_out);
}
