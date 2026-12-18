//! M5+ NAX grouped EXL3 experts, NAX router, and coalesced logits for Inkling 2 Small (H=4608, I=2304, E=384).
const std = @import("std");
const mtl = @import("metal");
const exl3_src = @import("inkling2_exl3_metal");
const exl3_proj = @import("core").exl3_projection;
const dense_units = @import("../metal_exl3/dense_units.zig");
const prompt_nax = @import("../metal_exl3/prefill_attn_nax.zig");
const exl3_ap = @import("../metal_exl3/attention_plan.zig");
const ap = @import("attention_plan.zig");
const kernels = @import("small_exl3_kernels.zig");
const prefill_kernels = @import("small_exl3_prefill.zig");
const f32_kernels = @import("small_f32_kernels.zig");
const st = @import("small_state.zig");

pub const Ref = st.Ref;
pub const meta_words: usize = 4608;
pub const active_byte_offset: usize = 8 * @sizeOf(u32);
pub const w13_indirect_offset: usize = 0;
pub const w2_indirect_offset: usize = 4 * @sizeOf(u32);
pub const swiglu_indirect_offset: usize = 8 * @sizeOf(u32);
pub const rot_in_indirect_offset: usize = 12 * @sizeOf(u32);
pub const work_byte_offset: usize = 512 * @sizeOf(u32);

const SortArgs = extern struct {
    pairs: u32,
    experts: u32,
    w13_tiles: u32,
    w2_tiles: u32,
    sw_tiles: u32,
    band_rows: u32,
};

const RotInArgs = extern struct {
    hidden: u32,
    topk: u32,
};

const GroupCompactArgs = extern struct {
    pairs: u32,
    experts: u32,
    cap: u32,
    w13_tiles: u32,
    w2_tiles: u32,
    band_rows: u32,
};

const SwigluRotArgs = extern struct {
    pairs: u32,
    inter: u32,
    gate_cap: f32,
    up_cap: f32,
};

const CombineArgs = extern struct {
    rows: u32,
    topk: u32,
    hidden: u32,
    experts: u32,
};

const DenseF32Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
};

const RouterTopkArgs = extern struct {
    rows: u32,
};

const ArNormArgs = extern struct {
    sources: u32,
    rows: u32,
    blocks_stride: u32,
    partial_stride: u32,
};

const KappaArgs = extern struct {
    rows: u32,
    stride_s: u32,
    row_off: u32,
    streams: u32,
};

const ConvFusedArgs = extern struct {
    rows: u32,
    channels: u32,
};

pub const Bundle = struct {
    dense: dense_units.Pipelines,
    prompt_nax: prompt_nax.Pipelines,
    group_compact: mtl.Pipeline,
    units_m1: mtl.Pipeline,
    units_m2: mtl.Pipeline,
    units_m4: mtl.Pipeline,
    units_m8: mtl.Pipeline,
    units_m16: mtl.Pipeline,
    units_band: mtl.Pipeline,
    swiglu_rot: mtl.Pipeline,
    combine: mtl.Pipeline,
    conv_dynamic_fused: mtl.Pipeline,
    group_sorted: mtl.Pipeline,
    rot_in_sorted: mtl.Pipeline,
    swiglu_rot_sorted: mtl.Pipeline,
    combine_sorted: mtl.Pipeline,
    logits_r1: mtl.Pipeline,
    logits_r16: mtl.Pipeline,
    router_r1: mtl.Pipeline,
    router_r16: mtl.Pipeline,
    router_r64: mtl.Pipeline,
    router_decode: mtl.Pipeline,
    router_topk: mtl.Pipeline,
    ar_norm: mtl.Pipeline,
    dense_prefill: mtl.Pipeline,
    dspark_kappa: mtl.Pipeline,
    attn_gqa2: mtl.Pipeline,
    conv_static_fused: mtl.Pipeline,
    q4_gemm_8: mtl.Pipeline,
    q4_gemm_16: mtl.Pipeline,
    mlp_partial_widen: mtl.Pipeline,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Bundle {
        var dense = try dense_units.Pipelines.load(device);
        errdefer dense.deinit();
        var pnax = try prompt_nax.Pipelines.load(device);
        errdefer pnax.deinit();

        const exl3_text = try std.mem.concat(gpa, u8, &.{ kernels.exl3_prefix, exl3_src.experts_exl3_units, kernels.exl3_small_suffix, prefill_kernels.exl3_prefill_suffix });
        defer gpa.free(exl3_text);
        const exl3_lib = try mtl.Library.fromSource(device, exl3_text, mtl.CompileOptions.mlx());
        defer exl3_lib.deinit();
        const exl3_names = [_][:0]const u8{
            "tf_ink2_small_exl3_group_compact",
            "tf_ink2_small_exl3_sm_m1",
            "tf_ink2_small_exl3_sm_m2",
            "tf_ink2_small_exl3_sm_m4",
            "tf_ink2_small_exl3_sm_m8",
            "tf_ink2_small_exl3_sm_m16",
            "tf_ink2_small_exl3_prefill",
            "tf_ink2_small_exl3_swiglu_rot",
            "tf_exl3_units_combine",
            "tf_ink2_small_conv_dynamic_fused",
            "tf_ink2_small_exl3_group_sorted",
            "tf_ink2_small_exl3_rot_in_sorted",
            "tf_ink2_small_exl3_swiglu_rot_sorted",
            "tf_exl3_units_combine_vec4_sorted_f32",
        };
        var ep: [exl3_names.len]mtl.Pipeline = undefined;
        var em: usize = 0;
        errdefer for (ep[0..em]) |p| p.deinit();
        for (exl3_names, &ep) |name, *p| {
            p.* = try mtl.Pipeline.init(device, exl3_lib, name, false);
            em += 1;
        }

        const f32_text = try std.mem.concat(gpa, u8, &.{ exl3_src.dense_units, f32_kernels.dense_f32_suffix });
        defer gpa.free(f32_text);
        const f32_lib = try mtl.Library.fromSource(device, f32_text, mtl.CompileOptions.mlx());
        defer f32_lib.deinit();
        const f32_names = [_][:0]const u8{
            "tf_ink2_small_logits_units_1",
            "tf_ink2_small_logits_units_16",
            "tf_ink2_small_router_f32_1",
            "tf_ink2_small_router_f32_16",
            "tf_ink2_small_router_f32_64",
            "tf_ink2_small_router_decode",
            "tf_ink2_small_router_topk",
            "tf_ink2_small_ar_norm",
            "tf_ink2_small_dense_prefill",
            "tf_ink2_small_dspark_kappa_fast",
            "tf_ink2_small_attn_gqa2",
            "tf_ink2_small_conv_static_fused",
            "tf_ink2_small_q4_gemm_8",
            "tf_ink2_small_q4_gemm_16",
            "tf_ink2_small_mlp_partial_widen",
        };
        var fp: [f32_names.len]mtl.Pipeline = undefined;
        var fm: usize = 0;
        errdefer for (fp[0..fm]) |p| p.deinit();
        for (f32_names, &fp) |name, *p| {
            p.* = try mtl.Pipeline.init(device, f32_lib, name, false);
            fm += 1;
        }

        return .{
            .dense = dense,
            .prompt_nax = pnax,
            .group_compact = ep[0],
            .units_m1 = ep[1],
            .units_m2 = ep[2],
            .units_m4 = ep[3],
            .units_m8 = ep[4],
            .units_m16 = ep[5],
            .units_band = ep[6],
            .swiglu_rot = ep[7],
            .combine = ep[8],
            .conv_dynamic_fused = ep[9],
            .group_sorted = ep[10],
            .rot_in_sorted = ep[11],
            .swiglu_rot_sorted = ep[12],
            .combine_sorted = ep[13],
            .logits_r1 = fp[0],
            .logits_r16 = fp[1],
            .router_r1 = fp[2],
            .router_r16 = fp[3],
            .router_r64 = fp[4],
            .router_decode = fp[5],
            .router_topk = fp[6],
            .ar_norm = fp[7],
            .dense_prefill = fp[8],
            .dspark_kappa = fp[9],
            .attn_gqa2 = fp[10],
            .conv_static_fused = fp[11],
            .q4_gemm_8 = fp[12],
            .q4_gemm_16 = fp[13],
            .mlp_partial_widen = fp[14],
        };
    }

    pub fn deinit(b: *Bundle) void {
        b.mlp_partial_widen.deinit();
        b.q4_gemm_16.deinit();
        b.q4_gemm_8.deinit();
        b.conv_static_fused.deinit();
        b.attn_gqa2.deinit();
        b.dspark_kappa.deinit();
        b.dense_prefill.deinit();
        b.ar_norm.deinit();
        b.router_topk.deinit();
        b.router_decode.deinit();
        b.router_r64.deinit();
        b.router_r16.deinit();
        b.router_r1.deinit();
        b.logits_r16.deinit();
        b.logits_r1.deinit();
        b.combine_sorted.deinit();
        b.swiglu_rot_sorted.deinit();
        b.rot_in_sorted.deinit();
        b.group_sorted.deinit();
        b.conv_dynamic_fused.deinit();
        b.combine.deinit();
        b.swiglu_rot.deinit();
        b.units_band.deinit();
        b.units_m16.deinit();
        b.units_m8.deinit();
        b.units_m4.deinit();
        b.units_m2.deinit();
        b.units_m1.deinit();
        b.group_compact.deinit();
        b.prompt_nax.deinit();
        b.dense.deinit();
    }

    fn selectMatmul(b: *const Bundle, rows: usize) mtl.Pipeline {
        if (rows <= 1) return b.units_m1;
        if (rows <= 2) return b.units_m2;
        if (rows <= 4) return b.units_m4;
        if (rows <= 8) return b.units_m8;
        if (rows <= 64) return b.units_m16;
        return b.units_band;
    }

    pub fn encodeRouter(b: *const Bundle, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, scratch_logits: Ref, ids: Ref, weights: Ref, rows: u32) void {
        if (rows <= st.batch_rows) {
            e.setPipeline(b.router_decode);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(weight.buf, weight.off, 1);
            e.setBuffer(scratch_logits.buf, scratch_logits.off, 2);
            e.setValue(DenseF32Args{ .rows = rows, .n = st.expert_count, .k = st.hidden, .ldy = st.expert_count }, 3);
            e.dispatchGroups(mtl.Size.of((st.expert_count + 7) / 8, rows, 1), mtl.Size.of(256, 1, 1));
        } else {
            const pipe = b.router_r64;
            e.setPipeline(pipe);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(weight.buf, weight.off, 1);
            e.setBuffer(scratch_logits.buf, scratch_logits.off, 2);
            e.setValue(DenseF32Args{ .rows = rows, .n = st.expert_count, .k = st.hidden, .ldy = st.expert_count }, 3);
            e.dispatchGroups(mtl.Size.of((st.expert_count + 31) / 32, (rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        e.setPipeline(b.router_topk);
        e.setBuffer(scratch_logits.buf, scratch_logits.off, 0);
        e.setBuffer(bias.buf, bias.off, 1);
        e.setBuffer(ids.buf, ids.off, 2);
        e.setBuffer(weights.buf, weights.off, 3);
        e.setValue(RouterTopkArgs{ .rows = rows }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeRouted(
        b: *const Bundle,
        proj: *const exl3_proj.Pipelines,
        e: mtl.ComputeEncoder,
        s: *st.Scratch,
        w13: exl3_proj.Experts,
        w2: exl3_proj.Experts,
        rows: usize,
    ) !void {
        const pairs = rows * st.experts_per_token;
        const cap: u32 = @intCast(rows);
        const rot_bytes = (pairs * st.hidden * 2 + 15) & ~@as(usize, 15);
        const w13_x: exl3_proj.View = .{ .buffer = s.exl3_scratch, .offset = 0 };
        const sums_buf: exl3_proj.View = .{ .buffer = s.exl3_scratch, .offset = rot_bytes };

        if (rows > 64) {
            const inv_off = pairs * @sizeOf(u32);
            const w13_tiles: u32 = @intCast((2 * st.intermediate + 127) / 128);
            const w2_tiles: u32 = @intCast((st.hidden + 127) / 128);
            const sw_tiles: u32 = @intCast(st.intermediate / 128);

            // 1. Histogram, prefix-sum, band-64 work items, sorted_pair and inv_pos.
            e.setPipeline(b.group_sorted);
            e.setBuffer(s.route_ids, 0, 0);
            e.setBuffer(s.exl3_counts, 0, 1);
            e.setBuffer(s.exl3_members, 0, 2);
            e.setBuffer(s.exl3_members, inv_off, 3);
            e.setBuffer(s.exl3_meta, 0, 4);
            e.setValue(SortArgs{
                .pairs = @intCast(pairs),
                .experts = @intCast(w13.count),
                .w13_tiles = w13_tiles,
                .w2_tiles = w2_tiles,
                .sw_tiles = sw_tiles,
                .band_rows = 64,
            }, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // 2. Band-hoisted vec4 rotate_in directly into expert-sorted w13_x.
            e.setPipeline(b.rot_in_sorted);
            e.setBuffer(s.mlp_normed, 0, 0);
            e.setBuffer(w13.descriptors.buffer, w13.descriptors.offset, 1);
            e.setBuffer(s.exl3_members, 0, 2);
            e.setBuffer(s.exl3_meta, work_byte_offset, 3);
            e.setBuffer(w13_x.buffer, w13_x.offset, 4);
            e.setValue(RotInArgs{ .hidden = st.hidden, .topk = st.experts_per_token }, 5);
            e.dispatchIndirect(s.exl3_meta, rot_in_indirect_offset, mtl.Size.of(256, 1, 1));
            e.barrier();

            // 3. w13 sorted 64x128 BK=32 uint4-prefetched NAX matmul.
            e.setPipeline(b.units_band);
            e.setBuffer(w13_x.buffer, w13_x.offset, 0);
            e.setBuffer(proj.lut, 0, 1);
            e.setBuffer(w13.descriptors.buffer, w13.descriptors.offset, 2);
            e.setBuffer(s.exl3_meta, work_byte_offset, 3);
            e.setBuffer(sums_buf.buffer, sums_buf.offset, 4);
            e.setValue(exl3_proj.UnitsArgs{ .k = st.hidden, .n = 2 * st.intermediate, .cap = cap, .experts = @intCast(w13.count) }, 5);
            e.dispatchIndirect(s.exl3_meta, w13_indirect_offset, mtl.Size.of(256, 1, 1));
            e.barrier();

            // 4. Band-hoisted vec4 interleaved w13 rotate_out + SwiGLU + w2 rotate_in -> sorted s.gu.
            e.setPipeline(b.swiglu_rot_sorted);
            e.setBuffer(sums_buf.buffer, sums_buf.offset, 0);
            e.setBuffer(w13.descriptors.buffer, w13.descriptors.offset, 1);
            e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 2);
            e.setBuffer(s.exl3_meta, work_byte_offset, 3);
            e.setBuffer(s.gu, 0, 4);
            e.setValue(SwigluRotArgs{ .pairs = @intCast(pairs), .inter = st.intermediate, .gate_cap = 4.0, .up_cap = 25.0 }, 5);
            e.dispatchIndirect(s.exl3_meta, swiglu_indirect_offset, mtl.Size.of(256, 1, 1));
            e.barrier();

            // 5. w2 sorted 64x128 BK=32 uint4-prefetched NAX matmul.
            e.setPipeline(b.units_band);
            e.setBuffer(s.gu, 0, 0);
            e.setBuffer(proj.lut, 0, 1);
            e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 2);
            e.setBuffer(s.exl3_meta, work_byte_offset, 3);
            e.setBuffer(sums_buf.buffer, sums_buf.offset, 4);
            e.setValue(exl3_proj.UnitsArgs{ .k = st.intermediate, .n = st.hidden, .cap = cap, .experts = @intCast(w2.count) }, 5);
            e.dispatchIndirect(s.exl3_meta, w2_indirect_offset, mtl.Size.of(256, 1, 1));
            e.barrier();

            // 6. Zero-TG prefetched vec4 sorted combine -> s.mlp_out.
            e.setPipeline(b.combine_sorted);
            e.setBuffer(sums_buf.buffer, sums_buf.offset, 0);
            e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 1);
            e.setBuffer(s.route_ids, 0, 2);
            e.setBuffer(s.route_weights, 0, 3);
            e.setBuffer(s.mlp_out, 0, 4);
            e.setValue(CombineArgs{
                .rows = @intCast(rows),
                .topk = st.experts_per_token,
                .hidden = st.hidden,
                .experts = @intCast(w2.count),
            }, 5);
            e.setBuffer(s.exl3_members, inv_off, 6);
            e.dispatchGroups(mtl.Size.of(st.hidden / 128, (rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            return;
        }

        const w13_tiles: u32 = @intCast((2 * st.intermediate + 31) / 32);
        const w2_tiles: u32 = @intCast((st.hidden + 31) / 32);

        // 1. Group + compact active experts AND rotate-in w13 inputs concurrently.
        e.setPipeline(b.group_compact);
        e.setBuffer(s.route_ids, 0, 0);
        e.setBuffer(s.exl3_counts, 0, 1);
        e.setBuffer(s.exl3_members, 0, 2);
        e.setBuffer(s.exl3_meta, 0, 3);
        e.setValue(GroupCompactArgs{
            .pairs = @intCast(pairs),
            .experts = @intCast(w13.count),
            .cap = cap,
            .w13_tiles = w13_tiles,
            .w2_tiles = w2_tiles,
            .band_rows = if (rows > 8) 16 else 0,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

        try exl3_proj.encodeRotateIndexed(proj, e, w13, .{ .buffer = s.mlp_normed, .offset = 0 }, .{ .buffer = s.route_ids, .offset = 0 }, w13_x, pairs, st.experts_per_token, st.hidden);
        e.barrier();

        // 2. w13 grouped NAX EXL3 matmul (indirect over active experts).
        const mm_pipe = b.selectMatmul(rows);
        e.setPipeline(mm_pipe);
        e.setBuffer(w13_x.buffer, w13_x.offset, 0);
        e.setBuffer(proj.lut, 0, 1);
        e.setBuffer(w13.descriptors.buffer, w13.descriptors.offset, 2);
        e.setBuffer(s.exl3_counts, 0, 3);
        e.setBuffer(s.exl3_members, 0, 4);
        e.setBuffer(s.exl3_meta, active_byte_offset, 5);
        e.setBuffer(sums_buf.buffer, sums_buf.offset, 6);
        e.setValue(exl3_proj.UnitsArgs{ .k = st.hidden, .n = 2 * st.intermediate, .cap = cap, .experts = @intCast(w13.count) }, 7);
        e.dispatchIndirect(s.exl3_meta, w13_indirect_offset, mtl.Size.of(256, 1, 1));
        e.barrier();

        // 3. Fused w13 rotate_out + interleaved SwiGLU + w2 rotate_in -> s.gu (FP16 [pairs, 2304]).
        e.setPipeline(b.swiglu_rot);
        e.setBuffer(sums_buf.buffer, sums_buf.offset, 0);
        e.setBuffer(w13.descriptors.buffer, w13.descriptors.offset, 1);
        e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 2);
        e.setBuffer(s.route_ids, 0, 3);
        e.setBuffer(s.gu, 0, 4);
        e.setValue(SwigluRotArgs{ .pairs = @intCast(pairs), .inter = st.intermediate, .gate_cap = 4.0, .up_cap = 25.0 }, 5);
        e.dispatchGroups(mtl.Size.of(st.intermediate / 128, pairs, 1), mtl.Size.of(64, 1, 1));
        e.barrier();

        // 4. w2 grouped NAX EXL3 matmul (reads rotated FP16 from s.gu, writes FP32 sums to sums_buf).
        e.setPipeline(mm_pipe);
        e.setBuffer(s.gu, 0, 0);
        e.setBuffer(proj.lut, 0, 1);
        e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 2);
        e.setBuffer(s.exl3_counts, 0, 3);
        e.setBuffer(s.exl3_members, 0, 4);
        e.setBuffer(s.exl3_meta, active_byte_offset, 5);
        e.setBuffer(sums_buf.buffer, sums_buf.offset, 6);
        e.setValue(exl3_proj.UnitsArgs{ .k = st.intermediate, .n = st.hidden, .cap = cap, .experts = @intCast(w2.count) }, 7);
        e.dispatchIndirect(s.exl3_meta, w2_indirect_offset, mtl.Size.of(256, 1, 1));
        e.barrier();

        // 5. Fused w2 rotate_out + top-8 weighted combine -> s.mlp_out (BF16 [rows, 4608]).
        e.setPipeline(b.combine);
        e.setBuffer(sums_buf.buffer, sums_buf.offset, 0);
        e.setBuffer(w2.descriptors.buffer, w2.descriptors.offset, 1);
        e.setBuffer(s.route_ids, 0, 2);
        e.setBuffer(s.route_weights, 0, 3);
        e.setBuffer(s.mlp_out, 0, 4);
        e.setValue(CombineArgs{
            .rows = @intCast(rows),
            .topk = st.experts_per_token,
            .hidden = st.hidden,
            .experts = @intCast(w2.count),
        }, 5);
        e.dispatchGroups(mtl.Size.of(st.hidden / 128, rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeArNorm(b: *const Bundle, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, query: Ref, norm_w: Ref, out: Ref, sources: u32, rows: u32) void {
        e.setPipeline(b.ar_norm);
        e.setBuffer(blocks.buf, blocks.off, 0);
        e.setBuffer(partial.buf, partial.off, 1);
        e.setBuffer(query.buf, query.off, 2);
        e.setBuffer(norm_w.buf, norm_w.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setValue(ArNormArgs{
            .sources = sources,
            .rows = rows,
            .blocks_stride = st.block_slots * st.hidden,
            .partial_stride = st.hidden,
        }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(192, 1, 1));
    }

    pub fn encodeDensePrefill(b: *const Bundle, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: u32, n: u32, k: u32) void {
        e.setPipeline(b.dense_prefill);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(DenseF32Args{ .rows = rows, .n = n, .k = k, .ldy = n }, 3);
        e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeDsparkKappa(b: *const Bundle, e: mtl.ComputeEncoder, y: Ref, newest_fs: []const Ref, w_kappa: Ref, bias: Ref, out: Ref, rows: u32, stride_s: u32, row_off: u32) void {
        const n = newest_fs.len;
        e.setPipeline(b.dspark_kappa);
        e.setBuffer(y.buf, y.off, 0);
        for (0..8) |i| {
            const f = newest_fs[if (i < n) i else 0];
            e.setBuffer(f.buf, f.off, 1 + i);
        }
        e.setBuffer(w_kappa.buf, w_kappa.off, 9);
        e.setBuffer(bias.buf, bias.off, 10);
        e.setBuffer(out.buf, out.off, 11);
        e.setValue(KappaArgs{ .rows = rows, .stride_s = stride_s, .row_off = row_off, .streams = @intCast(n) }, 12);
        e.dispatchGroups(mtl.Size.of(96, n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeAttnGqa2(b: *const Bundle, e: mtl.ComputeEncoder, r: ap.Rows, l: ap.Layer, stride: u32, q: Ref, kc: Ref, vc: Ref, rel: Ref, proj: Ref, segs: Ref, part_o: Ref, part_ml: Ref, pos: Ref, seg_of: Ref) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, ap.head_dim));
        e.setPipeline(b.attn_gqa2);
        for ([_]Ref{ q, kc, vc, rel, proj, segs, part_o, part_ml, pos, seg_of }, 0..) |ref, i| {
            e.setBuffer(ref.buf, ref.off, i);
        }
        e.setValue(ap.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = stride, .scale = scale }, 10);
        e.dispatchGroups(mtl.Size.of(r.rows * (r.heads / 2), stride, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodePromptNaxOtf(b: *const Bundle, e: mtl.ComputeEncoder, r: ap.Rows, l: ap.Layer, stride: u32, pos: Ref, seg_of: Ref, segs: Ref, q: Ref, kc: Ref, vc: Ref, rel_prep: Ref, rel_proj: Ref, po: Ref, pml: Ref, sink: Ref, gate: Ref, out: Ref) bool {
        const nr: exl3_ap.Rows = .{ .rows = r.rows, .heads = r.heads, .kv_heads = r.kv_heads, .last_pos = r.last_pos, .streams = r.streams };
        const nl: exl3_ap.Layer = .{ .window = l.window, .ring = l.ring, .chunk = l.chunk, .tau = l.tau };
        const nm: prompt_nax.RowMeta = .{ .pos = .{ .buf = pos.buf, .off = pos.off }, .seg_of = .{ .buf = seg_of.buf, .off = seg_of.off }, .segs = .{ .buf = segs.buf, .off = segs.off } };
        const nkv: prompt_nax.Cache = .{ .k = .{ .buf = kc.buf, .off = kc.off }, .v = .{ .buf = vc.buf, .off = vc.off } };
        const rf = struct {
            fn c(x: Ref) prompt_nax.Ref {
                return .{ .buf = x.buf, .off = x.off };
            }
        }.c;
        if (l.window > 0) {
            b.prompt_nax.encodeSlidingOtf(e, nr, nl, nm, rf(q), nkv, rf(rel_prep), rf(rel_proj), rf(sink), rf(gate), rf(out));
            return false;
        }
        if (stride == 1) {
            b.prompt_nax.encodeGlobalDirectOtf(e, nr, nl, stride, nm, rf(q), nkv, rf(rel_prep), rf(rel_proj), rf(sink), rf(gate), rf(out), rf(po));
            return false;
        }
        b.prompt_nax.encodeGlobalChunkOtf(e, nr, nl, stride, stride, nm, rf(q), nkv, rf(rel_prep), rf(rel_proj), rf(po), rf(pml));
        return true;
    }

    pub fn encodeConvStaticFused(b: *const Bundle, e: mtl.ComputeEncoder, old: Ref, fresh: Ref, weight: Ref, out: Ref, staged: Ref, rows: u32, channels: u32) void {
        e.setPipeline(b.conv_static_fused);
        for ([_]Ref{ old, fresh, weight, out, staged }, 0..) |ref, i| {
            e.setBuffer(ref.buf, ref.off, i);
        }
        e.setValue(ConvFusedArgs{ .rows = rows, .channels = channels }, 5);
        e.dispatchGroups(mtl.Size.of((channels + 255) / 256, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeConvDynamicFused(b: *const Bundle, e: mtl.ComputeEncoder, old: Ref, fresh: Ref, input: Ref, static_w: Ref, projection: Ref, out: Ref, staged: Ref, rows: u32, channels: u32) void {
        e.setPipeline(b.conv_dynamic_fused);
        for ([_]Ref{ old, fresh, input, static_w, projection, out, staged }, 0..) |ref, i| {
            e.setBuffer(ref.buf, ref.off, i);
        }
        e.setValue(ConvFusedArgs{ .rows = rows, .channels = channels }, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeQ4Gemm(b: *const Bundle, e: mtl.ComputeEncoder, w: Ref, scales: Ref, biases: Ref, y: Ref, out: Ref, rows: u32, n: u32, k: u32) void {
        const pipe = if (rows <= 8) b.q4_gemm_8 else b.q4_gemm_16;
        const br: u32 = if (rows <= 8) 8 else 16;
        e.setPipeline(pipe);
        for ([_]Ref{ w, scales, biases, y, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(DenseF32Args{ .rows = rows, .n = n, .k = k, .ldy = n }, 5);
        e.dispatchGroups(mtl.Size.of((n + 31) / 32, (rows + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeMlpPartialWiden(b: *const Bundle, e: mtl.ComputeEncoder, partial: Ref, mlp_conv: Ref, p: Ref, count: usize) void {
        e.setPipeline(b.mlp_partial_widen);
        e.setBuffer(partial.buf, partial.off, 0);
        e.setBuffer(mlp_conv.buf, mlp_conv.off, 1);
        e.setBuffer(p.buf, p.off, 2);
        e.setValue(RouterTopkArgs{ .rows = @intCast(count) }, 3);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeLogits(b: *const Bundle, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) void {
        const pipe = if (rows == 1) b.logits_r1 else b.logits_r16;
        const br: u32 = if (rows == 1) 1 else 16;
        e.setPipeline(pipe);
        e.setBuffer(h.buf, h.off, 0);
        e.setBuffer(unembed.buf, unembed.off, 1);
        e.setBuffer(out.buf, out.off, 2);
        e.setValue(DenseF32Args{ .rows = rows, .n = vocab, .k = st.hidden, .ldy = vocab }, 3);
        e.dispatchGroups(mtl.Size.of((vocab + 31) / 32, (rows + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
    }
};
