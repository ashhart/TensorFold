// CUDA SM12.1 kernel modules, cuBLAS BF16 handle, and launch wrappers for exact BF16 + LBF11 + MXFP4.
const std = @import("std");
const cuda = @import("cuda");
const opts = @import("nemochonk_cuda_options");
const kt = @import("kernel_types.zig");
const cublas_mod = @import("cublas.zig");
const dense_ops = @import("kernels_dense.zig").Ops;
const seq_ops = @import("kernels_seq.zig").Ops;
const df2_k = @import("dflash2_kernels.zig");
const exl3_k = @import("kernels_exl3.zig");
const tp_k = @import("kernels_tp.zig");
const vis_k = @import("vision_kernels.zig");
const hs_k = @import("head_screen.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const Module = cuda.Module;
const Function = cuda.Function;
const Args = cuda.Args;
const launch = cuda.launch.launch;

pub const Ref = kt.Ref;
pub const Bf16Weight = kt.Bf16Weight;
pub const Lbf11Weight = kt.Lbf11Weight;
pub const DenseWeight = kt.DenseWeight;
pub const WideArgs = kt.WideArgs;
pub const WideFastArgs = kt.WideFastArgs;
pub const NormArgs = kt.NormArgs;
pub const RouteArgs = kt.RouteArgs;
pub const DenseArgs = kt.DenseArgs;
pub const GateDownArgs = kt.GateDownArgs;
pub const seg_commit = kt.seg_commit;
pub const seg_tree = kt.seg_tree;
pub const chain_keep_path = kt.chain_keep_path;
pub const GdpSeg = kt.GdpSeg;
pub const GdpArgs = kt.GdpArgs;
pub const GdpState = kt.GdpState;
pub const GdpWeights = kt.GdpWeights;
pub const GdpChunkArgs = kt.GdpChunkArgs;
pub const DsaRow = kt.DsaRow;
pub const DraftTop4Out = kt.DraftTop4Out;
pub const DsaArgs = kt.DsaArgs;
pub const dsa_topk_par_row_bytes = @import("kernels_seq.zig").dsa_topk_par_row_bytes;
pub const ExpertPtrs = kt.ExpertPtrs;
pub const PlanArgs = kt.PlanArgs;
pub const PlanBucketArgs = kt.PlanBucketArgs;
pub const XpArgs = kt.XpArgs;
pub const GemvSet = kt.GemvSet;
pub const Lbf11GemvSet = kt.Lbf11GemvSet;

fn loadAlignedModule(gpa: std.mem.Allocator, d: *const Driver, raw: []const u8) !Module {
    if (@intFromPtr(raw.ptr) % 8 == 0) return Module.load(d, raw);
    const aligned = try gpa.alignedAlloc(u8, .@"8", raw.len);
    defer gpa.free(aligned);
    @memcpy(aligned, raw);
    return Module.load(d, aligned);
}

pub const Kernels = struct {
    gpa: std.mem.Allocator,
    mods: [fatbin_blobs.len]Module,
    cublas: ?*cublas_mod.Cublas = null,
    pdl: bool = false,
    df2: df2_k.Funcs,
    exl3_loaded: ?exl3_k.Loaded = null,
    tp: tp_k.Funcs,
    vis: vis_k.Funcs,
    head_screen: hs_k.Funcs,
    embed_wide: Function,
    embed_one: Function,
    wide_read_norm: Function,
    wide_write_read: Function,
    wide_write: Function,
    wide_read_norm_fast: Function,
    wide_write_read_fast: Function,
    rms_norm: Function,
    add_rms_norm: Function,
    dual_rms_norm: Function,
    layer_norm: Function,
    mtp_prep: Function,
    router_topk: Function,
    router_topk_adaptive: Function,
    argmax_part: Function,
    argmax_join: Function,
    dsa_compact_path: Function,
    bf16: GemvSet,
    bf16_gate_down: [6]Function,
    bf16_lmhead_argmax_r1: Function,
    clamped_relu2_inplace: Function,
    lbf11_hist: Function,
    lbf11_count: Function,
    lbf11_pack: Function,
    lbf11_unpack_bf16: Function,
    lbf11_gather_lut_bf16: Function,
    lbf11: Lbf11GemvSet,
    lbf11_gate_down: [6]Function,
    lbf11_lmhead_argmax_r1: Function,
    lbf11_lmhead_argmax_join: Function,
    draft_top4_softmax: Function,
    gdp_dec: Function,
    gdp_dec4_commit: Function,
    gdp_onorm_tail: Function,
    gdp_conv: Function,
    gdp_state: Function,
    gdp_onorm: Function,
    gdp_chunk_qkv: Function,
    gdp_chunk_wy: Function,
    gdp_chunk_recur_mma: Function,
    dsa_kv_ix_write: Function,
    dsa_ix_scores: Function,
    dsa_ix_scores_mma: Function,
    dsa_ix_topk: Function,
    dsa_ix_topk_fast: Function,
    dsa_ix_topk_par_init: Function,
    dsa_ix_topk_par_hist: Function,
    dsa_ix_topk_par_count: Function,
    dsa_ix_topk_par_scatter: Function,
    dsa_mqa_prefill_mma: Function,
    dsa_mqa_prefill_sparse: Function,
    dsa_mqa_direct: Function,
    dsa_mqa_attend: Function,
    dsa_mqa_merge: Function,
    xp_w1_r1: Function,
    xp_w2_r1: Function,
    xp_combine_norm_r1: Function,
    route_plan: Function,
    route_plan_buckets: Function,
    xp_gather_x: Function,
    xp_w1_rp4: Function,
    xp_w2_rp4: Function,
    xp_w1_rp4_m4: Function,
    xp_w2_rp4_m4: Function,
    xp_w1_mma16: Function,
    xp_w1_mma32: Function,
    xp_w1_mma64: Function,
    xp_w2_mma16: Function,
    xp_w2_mma32: Function,
    xp_w2_mma64: Function,
    xp_combine_norm: Function,
    xp_lut_selftest: Function,

    const fatbin_blobs = [_][]const u8{
        @embedFile("nemochonk_fatbin_wide_res"),     @embedFile("nemochonk_fatbin_wide_res_fast"),
        @embedFile("nemochonk_fatbin_route"),        @embedFile("nemochonk_fatbin_dsa"),
        @embedFile("nemochonk_fatbin_dsa_mma"),      @embedFile("nemochonk_fatbin_gdp_dec"),
        @embedFile("nemochonk_fatbin_gdp_seq"),      @embedFile("nemochonk_fatbin_gdp_chunk"),
        @embedFile("nemochonk_fatbin_experts_dec"),  @embedFile("nemochonk_fatbin_experts_mma"),
        @embedFile("nemochonk_fatbin_dense_bf16"),   @embedFile("nemochonk_fatbin_dense_mma"),
        @embedFile("nemochonk_fatbin_lbf11_pack"),   @embedFile("nemochonk_fatbin_lbf11_gemv"),
        @embedFile("nemochonk_fatbin_lbf11_sk"),     @embedFile("nemochonk_fatbin_dflash2"),
        @embedFile("nemochonk_fatbin_tp"),           @embedFile("nemochonk_fatbin_vision"),
        @embedFile("nemochonk_fatbin_dsa_topk_par"), @embedFile("nemochonk_fatbin_head_screen"),
    };

    pub fn embeddedDigest() [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("nc-fatbins-v1");
        h.update(&.{@intFromBool(opts.with_kernels)});
        for (fatbin_blobs) |b| {
            h.update(std.mem.asBytes(&@as(u64, b.len)));
            h.update(b);
        }
        h.update(std.mem.asBytes(&@as(u64, cuda.kernels.roce_gather.len)));
        h.update(cuda.kernels.roce_gather);
        return h.finalResult();
    }

    pub fn load(gpa: std.mem.Allocator, d: *const Driver) !Kernels {
        if (!opts.with_kernels) return error.KernelsNotEmbedded;
        var mods: [fatbin_blobs.len]Module = undefined;
        var loaded: usize = 0;
        errdefer for (mods[0..loaded]) |*m| m.unload();
        for (fatbin_blobs, 0..) |b, i| {
            mods[i] = try loadAlignedModule(gpa, d, b);
            loaded += 1;
        }
        var cb_ptr: ?*cublas_mod.Cublas = null;
        if (cublas_mod.Cublas.open()) |cb| {
            const p = try gpa.create(cublas_mod.Cublas);
            p.* = cb;
            cb_ptr = p;
        }
        errdefer if (cb_ptr) |p| {
            p.close();
            gpa.destroy(p);
        };

        const m_wide = mods[0];
        const m_wf = mods[1];
        const m_route = mods[2];
        const m_dsa = mods[3];
        const m_dm = mods[4];
        const m_gdp_dec = mods[5];
        const m_gdp_seq = mods[6];
        const m_gdp_chunk = mods[7];
        const m_xp_dec = mods[8];
        const m_xp_mma = mods[9];
        const m_bf16 = mods[10];
        const m_mma = mods[11];
        const m_lp = mods[12];
        const m_lg = mods[13];
        const m_sk = mods[14];
        const m_df2 = mods[15];
        const m_topk_par = mods[18];
        const m_hs = mods[19];
        return .{
            .gpa = gpa,
            .mods = mods,
            .cublas = cb_ptr,
            .pdl = exl3_k.supportsPdl(d.currentCapability() catch 0),
            .df2 = try df2_k.Funcs.load(m_df2, m_route),
            .tp = try tp_k.Funcs.load(mods[16]),
            .vis = try vis_k.Funcs.load(mods[17]),
            .head_screen = try hs_k.Funcs.load(m_hs),
            .embed_wide = try m_wide.function("nc_embed_wide"),
            .embed_one = try m_wide.function("nc_embed_one"),
            .wide_read_norm = try m_wide.function("nc_wide_read_norm"),
            .wide_write_read = try m_wide.function("nc_wide_write_read"),
            .wide_write = try m_wide.function("nc_wide_write"),
            .wide_read_norm_fast = try m_wf.function("nc_wide_read_norm_fast"),
            .wide_write_read_fast = try m_wf.function("nc_wide_write_read_fast"),
            .rms_norm = try m_wide.function("nc_rms_norm"),
            .add_rms_norm = try m_wide.function("nc_add_rms_norm"),
            .dual_rms_norm = try m_wide.function("nc_dual_rms_norm"),
            .layer_norm = try m_wide.function("nc_layer_norm"),
            .mtp_prep = try m_route.function("nc_mtp_prep"),
            .router_topk = try m_route.function("nc_router_topk"),
            .router_topk_adaptive = try m_route.function("nc_router_topk_adaptive"),
            .argmax_part = try m_route.function("nc_argmax_f32_part"),
            .argmax_join = try m_route.function("nc_argmax_f32_join"),
            .dsa_compact_path = try m_route.function("nc_dsa_compact_path"),
            .bf16 = .{
                .bf16 = .{
                    try m_bf16.function("nc_bf16_gemv_bf16_r1"), try m_bf16.function("nc_bf16_gemv_bf16_r2"),
                    try m_bf16.function("nc_bf16_gemv_bf16_r3"), try m_bf16.function("nc_bf16_gemv_bf16_r4"),
                    try m_bf16.function("nc_bf16_gemv_bf16_r5"), try m_bf16.function("nc_bf16_gemv_bf16_r8"),
                },
                .f32 = .{
                    try m_bf16.function("nc_bf16_gemv_f32_r1"), try m_bf16.function("nc_bf16_gemv_f32_r2"),
                    try m_bf16.function("nc_bf16_gemv_f32_r3"), try m_bf16.function("nc_bf16_gemv_f32_r4"),
                    try m_bf16.function("nc_bf16_gemv_f32_r5"), try m_bf16.function("nc_bf16_gemv_f32_r8"),
                },
                .mma_bf16 = try m_mma.function("nc_bf16_mma_bf16"),
                .mma_f32 = try m_mma.function("nc_bf16_mma_f32"),
                .mma_gd = try m_mma.function("nc_bf16_mma_gate_down"),
                .thin_n_bf16 = try m_mma.function("nc_bf16_thin_n_bf16"),
                .thin_n_f32 = try m_mma.function("nc_bf16_thin_n_f32"),
            },
            .bf16_gate_down = .{
                try m_bf16.function("nc_bf16_gate_down_r1"), try m_bf16.function("nc_bf16_gate_down_r2"),
                try m_bf16.function("nc_bf16_gate_down_r3"), try m_bf16.function("nc_bf16_gate_down_r4"),
                try m_bf16.function("nc_bf16_gate_down_r5"), try m_bf16.function("nc_bf16_gate_down_r8"),
            },
            .bf16_lmhead_argmax_r1 = try m_bf16.function("nc_bf16_lmhead_argmax_r1"),
            .clamped_relu2_inplace = try m_bf16.function("nc_clamped_relu2_inplace"),
            .lbf11_hist = try m_lp.function("nc_lbf11_hist"),
            .lbf11_count = try m_lp.function("nc_lbf11_count"),
            .lbf11_pack = try m_lp.function("nc_lbf11_pack"),
            .lbf11_unpack_bf16 = try m_lp.function("nc_lbf11_unpack_bf16"),
            .lbf11_gather_lut_bf16 = try m_lp.function("nc_lbf11_gather_lut_bf16"),
            .lbf11 = .{
                .bf16 = .{
                    try m_lg.function("nc_lbf11_gemv_bf16_r1"), try m_lg.function("nc_lbf11_gemv_bf16_r2"),
                    try m_lg.function("nc_lbf11_gemv_bf16_r3"), try m_lg.function("nc_lbf11_gemv_bf16_r4"),
                    try m_lg.function("nc_lbf11_gemv_bf16_r5"), try m_lg.function("nc_lbf11_gemv_bf16_r8"),
                },
                .f32 = .{
                    try m_lg.function("nc_lbf11_gemv_f32_r1"), try m_lg.function("nc_lbf11_gemv_f32_r2"),
                    try m_lg.function("nc_lbf11_gemv_f32_r3"), try m_lg.function("nc_lbf11_gemv_f32_r4"),
                    try m_lg.function("nc_lbf11_gemv_f32_r5"), try m_lg.function("nc_lbf11_gemv_f32_r8"),
                },
                .bf16_1rw = .{
                    try m_lg.function("nc_lbf11_gemv1_bf16_r1"), try m_lg.function("nc_lbf11_gemv1_bf16_r2"),
                    try m_lg.function("nc_lbf11_gemv1_bf16_r3"), try m_lg.function("nc_lbf11_gemv1_bf16_r4"),
                    try m_lg.function("nc_lbf11_gemv1_bf16_r5"),
                },
                .f32_1rw = .{
                    try m_lg.function("nc_lbf11_gemv1_f32_r1"), try m_lg.function("nc_lbf11_gemv1_f32_r2"),
                    try m_lg.function("nc_lbf11_gemv1_f32_r3"), try m_lg.function("nc_lbf11_gemv1_f32_r4"),
                    try m_lg.function("nc_lbf11_gemv1_f32_r5"),
                },
                .sk2 = .{
                    try m_sk.function("nc_lbf11_sk2_bf16_r1"), try m_sk.function("nc_lbf11_sk2_bf16_r2"),
                    try m_sk.function("nc_lbf11_sk2_bf16_r3"), try m_sk.function("nc_lbf11_sk2_bf16_r4"),
                    try m_sk.function("nc_lbf11_sk2_bf16_r5"), try m_sk.function("nc_lbf11_sk2_bf16_r8"),
                },
                .sk3 = .{
                    try m_sk.function("nc_lbf11_sk3_bf16_r1"), try m_sk.function("nc_lbf11_sk3_bf16_r2"),
                    try m_sk.function("nc_lbf11_sk3_bf16_r3"), try m_sk.function("nc_lbf11_sk3_bf16_r4"),
                    try m_sk.function("nc_lbf11_sk3_bf16_r5"), try m_sk.function("nc_lbf11_sk3_bf16_r8"),
                },
                .sk4 = .{
                    try m_sk.function("nc_lbf11_sk4_bf16_r1"), try m_sk.function("nc_lbf11_sk4_bf16_r2"),
                    try m_sk.function("nc_lbf11_sk4_bf16_r3"), try m_sk.function("nc_lbf11_sk4_bf16_r4"),
                    try m_sk.function("nc_lbf11_sk4_bf16_r5"), try m_sk.function("nc_lbf11_sk4_bf16_r8"),
                },
                .sk4_gd = .{
                    try m_sk.function("nc_lbf11_sk4_gd_r1"), try m_sk.function("nc_lbf11_sk4_gd_r2"),
                    try m_sk.function("nc_lbf11_sk4_gd_r3"), try m_sk.function("nc_lbf11_sk4_gd_r4"),
                    try m_sk.function("nc_lbf11_sk4_gd_r5"), try m_sk.function("nc_lbf11_sk4_gd_r8"),
                },
                .mma_bf16 = try m_sk.function("nc_lbf11_mma_bf16"),
                .mma_f32 = try m_sk.function("nc_lbf11_mma_f32"),
                .mma_gd = try m_sk.function("nc_lbf11_mma_gate_down"),
                .lmh_reg = .{
                    try m_sk.function("nc_lbf11_lmhead_reg_r2"), try m_sk.function("nc_lbf11_lmhead_reg_r3"),
                    try m_sk.function("nc_lbf11_lmhead_reg_r4"), try m_sk.function("nc_lbf11_lmhead_reg_r5"),
                    try m_sk.function("nc_lbf11_lmhead_reg_r8"),
                },
                .lmh_mma = try m_sk.function("nc_lbf11_lmhead_mma_argmax"),
                .lmh_join_mr = try m_sk.function("nc_lbf11_lmhead_argmax_join_mr"),
            },
            .lbf11_gate_down = .{
                try m_lg.function("nc_lbf11_gate_down_r1"), try m_lg.function("nc_lbf11_gate_down_r2"),
                try m_lg.function("nc_lbf11_gate_down_r3"), try m_lg.function("nc_lbf11_gate_down_r4"),
                try m_lg.function("nc_lbf11_gate_down_r5"), try m_lg.function("nc_lbf11_gate_down_r8"),
            },
            .lbf11_lmhead_argmax_r1 = try m_lg.function("nc_lbf11_lmhead_argmax_r1"),
            .lbf11_lmhead_argmax_join = try m_lg.function("nc_lbf11_lmhead_argmax_join"),
            .draft_top4_softmax = try m_lg.function("nc_draft_top4_softmax"),
            .gdp_dec = try m_gdp_dec.function("nc_gdp_dec"),
            .gdp_dec4_commit = try m_gdp_dec.function("nc_gdp_dec4_commit"),
            .gdp_onorm_tail = try m_gdp_dec.function("nc_gdp_onorm_tail"),
            .gdp_conv = try m_gdp_dec.function("nc_gdp_conv"),
            .gdp_state = try m_gdp_seq.function("nc_gdp_state"),
            .gdp_onorm = try m_gdp_seq.function("nc_gdp_onorm"),
            .gdp_chunk_qkv = try m_gdp_seq.function("nc_gdp_chunk_qkv"),
            .gdp_chunk_wy = try m_gdp_chunk.function("nc_gdp_chunk_wy"),
            .gdp_chunk_recur_mma = try m_gdp_chunk.function("nc_gdp_chunk_recur_mma"),
            .dsa_kv_ix_write = try m_dsa.function("nc_dsa_kv_ix_write"),
            .dsa_ix_scores = try m_dsa.function("nc_dsa_ix_scores"),
            .dsa_ix_scores_mma = try m_dm.function("nc_dsa_ix_scores_mma"),
            .dsa_ix_topk = try m_dsa.function("nc_dsa_ix_topk"),
            .dsa_ix_topk_fast = try m_dm.function("nc_dsa_ix_topk_fast"),
            .dsa_ix_topk_par_init = try m_topk_par.function("nc_dsa_ix_topk_par_init"),
            .dsa_ix_topk_par_hist = try m_topk_par.function("nc_dsa_ix_topk_par_hist"),
            .dsa_ix_topk_par_count = try m_topk_par.function("nc_dsa_ix_topk_par_count"),
            .dsa_ix_topk_par_scatter = try m_topk_par.function("nc_dsa_ix_topk_par_scatter"),
            .dsa_mqa_prefill_mma = try m_dsa.function("nc_dsa_mqa_prefill_mma"),
            .dsa_mqa_prefill_sparse = try m_dm.function("nc_dsa_mqa_prefill_sparse"),
            .dsa_mqa_direct = try m_dsa.function("nc_dsa_mqa_direct"),
            .dsa_mqa_attend = try m_dsa.function("nc_dsa_mqa_attend"),
            .dsa_mqa_merge = try m_dsa.function("nc_dsa_mqa_merge"),
            .xp_w1_r1 = try m_xp_dec.function("nc_xp_w1_r1"),
            .xp_w2_r1 = try m_xp_dec.function("nc_xp_w2_r1"),
            .xp_combine_norm_r1 = try m_xp_dec.function("nc_xp_combine_norm_r1"),
            .route_plan = try m_xp_dec.function("nc_route_plan"),
            .route_plan_buckets = try m_xp_mma.function("nc_route_plan_buckets"),
            .xp_gather_x = try m_xp_mma.function("nc_xp_gather_x"),
            .xp_w1_rp4 = try m_xp_dec.function("nc_xp_w1_rp4"),
            .xp_w2_rp4 = try m_xp_dec.function("nc_xp_w2_rp4"),
            .xp_w1_rp4_m4 = try m_xp_dec.function("nc_xp_w1_rp4_m4"),
            .xp_w2_rp4_m4 = try m_xp_dec.function("nc_xp_w2_rp4_m4"),
            .xp_w1_mma16 = try m_xp_mma.function("nc_xp_w1_mma16"),
            .xp_w1_mma32 = try m_xp_mma.function("nc_xp_w1_mma32"),
            .xp_w1_mma64 = try m_xp_mma.function("nc_xp_w1_mma64"),
            .xp_w2_mma16 = try m_xp_mma.function("nc_xp_w2_mma16"),
            .xp_w2_mma32 = try m_xp_mma.function("nc_xp_w2_mma32"),
            .xp_w2_mma64 = try m_xp_mma.function("nc_xp_w2_mma64"),
            .xp_combine_norm = try m_xp_mma.function("nc_xp_combine_norm"),
            .xp_lut_selftest = try m_xp_mma.function("nc_xp_lut_selftest"),
        };
    }

    pub fn loadExl3(k: *Kernels, d: *const Driver) !void {
        if (k.exl3_loaded != null) return;
        k.exl3_loaded = try exl3_k.Loaded.load(k.gpa, d);
    }
    pub fn exl3Funcs(k: *const Kernels) ?*const exl3_k.Funcs {
        return if (k.exl3_loaded) |*l| &l.funcs else null;
    }
    pub fn deinit(k: *Kernels) void {
        if (k.exl3_loaded) |*l| {
            l.deinit();
            k.exl3_loaded = null;
        }
        if (k.cublas) |p| {
            p.close();
            k.gpa.destroy(p);
            k.cublas = null;
        }
        for (&k.mods) |*m| m.unload();
    }

    pub fn lbf11Hist(k: *const Kernels, s: Stream, src: Ref, hist: Ref, total: u32) !void {
        return dense_ops.lbf11Hist(k, s, src, hist, total);
    }
    pub fn lbf11Count(k: *const Kernels, s: Stream, src: Ref, blk_counts: Ref, num_blks: u32, e_base: u32) !void {
        return dense_ops.lbf11Count(k, s, src, blk_counts, num_blks, e_base);
    }
    pub fn lbf11Pack(k: *const Kernels, s: Stream, src: Ref, sm: Ref, bp: Ref, esc_off: Ref, esc: Ref, num_blks: u32, e_base: u32) !void {
        return dense_ops.lbf11Pack(k, s, src, sm, bp, esc_off, esc, num_blks, e_base);
    }
    pub fn lbf11UnpackBf16(k: *const Kernels, s: Stream, w: Lbf11Weight, dst_bf16: Ref) !void {
        return dense_ops.lbf11UnpackBf16(k, s, w, dst_bf16);
    }
    pub fn lbf11GatherLutBf16(k: *const Kernels, s: Stream, lo: Lbf11Weight, hi: Lbf11Weight, row_lut: Ref, dst_bf16: Ref, n_rows: u32, half_v: u32) !void {
        return dense_ops.lbf11GatherLutBf16(k, s, lo, hi, row_lut, dst_bf16, n_rows, half_v);
    }
    pub fn denseMat(k: *const Kernels, s: Stream, x: Ref, w: DenseWeight, y: Ref, tmp_bf16: ?Ref, out_f32: bool, da: DenseArgs) !void {
        return dense_ops.denseMat(k, s, x, w, y, tmp_bf16, out_f32, da);
    }
    pub fn dense(k: *const Kernels, s: Stream, x: Ref, w: DenseWeight, y: Ref, out_f32: bool, da: DenseArgs) !void {
        return dense_ops.denseMat(k, s, x, w, y, null, out_f32, da);
    }
    pub fn gateDown(k: *const Kernels, s: Stream, x: Ref, w: DenseWeight, y_gate: Ref, y_down: Ref, tmp_bf16: ?Ref, ga: GateDownArgs) !void {
        return dense_ops.gateDown(k, s, x, w, y_gate, y_down, tmp_bf16, ga);
    }
    pub fn lmheadArgmaxR1(k: *const Kernels, s: Stream, x: Ref, w_lo: DenseWeight, w_hi: ?DenseWeight, row_lut: ?Ref, parts: Ref, out_tok: Ref, da: DenseArgs) !bool {
        return dense_ops.lmheadArgmaxR1(k, s, x, w_lo, w_hi, row_lut, parts, out_tok, da);
    }
    pub fn lmheadArgmaxMr(k: *const Kernels, s: Stream, x: Ref, w_lo: DenseWeight, w_hi: ?DenseWeight, row_lut: ?Ref, parts: Ref, out_tok: Ref, da: DenseArgs) !bool {
        return dense_ops.lmheadArgmaxMr(k, s, x, w_lo, w_hi, row_lut, parts, out_tok, da);
    }

    pub fn embedWide(k: *const Kernels, s: Stream, ids: Ref, table_lo: Ref, table_hi: Ref, streams: Ref, rows: u32, D: u32, half_v: u32) !void {
        var args = Args{};
        args.add(ids.ptr);
        args.add(table_lo.ptr);
        args.add(table_hi.ptr);
        args.add(streams.ptr);
        args.add(D);
        args.add(rows);
        args.add(half_v);
        try launch(k.embed_wide, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn wideReadNormFast(k: *const Kernels, s: Stream, streams: Ref, nw1: Ref, o1: Ref, nw2: ?Ref, o2: ?Ref, wa: WideFastArgs) !void {
        return seq_ops.wideReadNormFast(k, s, streams, nw1, o1, nw2, o2, wa);
    }
    pub fn wideWriteReadFast(k: *const Kernels, s: Stream, streams: Ref, upd: Ref, extra: ?Ref, nw1: Ref, o1: Ref, nw2: ?Ref, o2: ?Ref, wa: WideFastArgs) !void {
        return seq_ops.wideWriteReadFast(k, s, streams, upd, extra, nw1, o1, nw2, o2, wa);
    }

    pub fn wideWrite(k: *const Kernels, s: Stream, streams: Ref, upd: Ref, extra: ?Ref, wl: Ref, rt: Ref, wa: WideArgs) !void {
        return seq_ops.wideWrite(k, s, streams, upd, extra, wl, rt, wa);
    }
    pub fn addRmsNorm(k: *const Kernels, s: Stream, res: Ref, upd: Ref, extra: ?Ref, w: Ref, y: Ref, wa: WideArgs) !void {
        return seq_ops.addRmsNorm(k, s, res, upd, extra, w, y, wa);
    }
    pub fn layerNorm(k: *const Kernels, s: Stream, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, na: NormArgs) !void {
        return seq_ops.layerNorm(k, s, x, w, b, y, rows, na);
    }
    pub fn mtpPrep(k: *const Kernels, s: Stream, ids: Ref, tok_emb_lo: Ref, tok_emb_hi: Ref, h_in: Ref, ne: Ref, nh: Ref, cat: Ref, rows: u32, na: NormArgs, half_v: u32) !void {
        return seq_ops.mtpPrep(k, s, ids, tok_emb_lo, tok_emb_hi, h_in, ne, nh, cat, rows, na, half_v);
    }
    pub fn dualRmsNorm(k: *const Kernels, s: Stream, x: Ref, w1: Ref, y1: Ref, w2: Ref, y2: Ref, rows: u32, na: NormArgs) !void {
        return seq_ops.dualRmsNorm(k, s, x, w1, y1, w2, y2, rows, na);
    }

    pub fn routeTopk(k: *const Kernels, s: Stream, logits: Ref, bias: Ref, tids: Ref, tw: Ref, rows: u32, ra: RouteArgs) !void {
        var args = Args{};
        args.add(logits.ptr);
        args.add(bias.ptr);
        args.add(tids.ptr);
        args.add(tw.ptr);
        args.add(ra);
        try launch(k.router_topk, .{ .grid = .{ .x = rows }, .block = .{ .x = 32 } }, s, &args);
    }

    /// Fold the routed tail past `min_keep` covering `cover` onto pick 0 at w 0; dup adds zero, folded bytes unread.
    pub fn routeTopkAdaptive(k: *const Kernels, s: Stream, tids: Ref, tw: Ref, rows: u32, a: kt.AdaptiveArgs) !void {
        if (rows == 0 or a.topk <= a.min_keep) return;
        var args = Args{};
        args.add(tids.ptr);
        args.add(tw.ptr);
        args.add(a);
        try launch(k.router_topk_adaptive, .{ .grid = .{ .x = rows }, .block = .{ .x = 32 } }, s, &args);
    }

    pub fn argmaxF32(k: *const Kernels, s: Stream, logits: Ref, parts: Ref, out: Ref, rows: u32, V: u32) !void {
        var a1 = Args{};
        a1.add(logits.ptr);
        a1.add(parts.ptr);
        a1.add(V);
        try launch(k.argmax_part, .{ .grid = .{ .x = 128, .y = rows }, .block = .{ .x = 256 } }, s, &a1);
        var a2 = Args{};
        a2.add(parts.ptr);
        a2.add(out.ptr);
        try launch(k.argmax_join, .{ .grid = .{ .x = rows }, .block = .{ .x = 128 } }, s, &a2);
    }

    pub fn gdpDec(k: *const Kernels, s: Stream, qkvg: Ref, y: Ref, gseg: Ref, nseg: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        return seq_ops.gdpDec(k, s, qkvg, y, gseg, nseg, gst, gw, ga);
    }
    pub fn gdpDec4Commit(k: *const Kernels, s: Stream, qkvg: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        return seq_ops.gdpDec4Commit(k, s, qkvg, gdp_u, o_norm, y, gseg, gst, gw, ga);
    }
    pub fn gdpRound(k: *const Kernels, s: Stream, qkvg: Ref, gdp_gb: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, nseg: u32, rows: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        return seq_ops.gdpRound(k, s, qkvg, gdp_gb, gdp_u, o_norm, y, gseg, nseg, rows, gst, gw, ga);
    }
    pub fn gdpChunkMma(k: *const Kernels, s: Stream, qkvg: Ref, scr: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gst: GdpState, gw: GdpWeights, ca: GdpChunkArgs) !void {
        return seq_ops.gdpChunkMma(k, s, qkvg, scr, gdp_u, o_norm, y, gst, gw, ca);
    }
    pub fn dsaKvIxWrite(k: *const Kernels, s: Stream, qkv: Ref, kv_cache: Ref, ln_w: Ref, ln_b: Ref, ix_cache: Ref, mrows: Ref, da: DsaArgs) !void {
        return seq_ops.dsaKvIxWrite(k, s, qkv, kv_cache, ln_w, ln_b, ix_cache, mrows, da);
    }
    pub fn dsaIxScores(k: *const Kernels, s: Stream, q_ix: Ref, w_ix: Ref, ix_cache: Ref, mrows: Ref, scores: Ref, active_len: u32, da: DsaArgs) !void {
        return seq_ops.dsaIxScores(k, s, q_ix, w_ix, ix_cache, mrows, scores, active_len, da);
    }
    pub fn dsaIxScoresMma(k: *const Kernels, s: Stream, q_ix: Ref, w_ix: Ref, ix_cache: Ref, mrows: Ref, scores: Ref, active_len: u32, da: DsaArgs) !void {
        return seq_ops.dsaIxScoresMma(k, s, q_ix, w_ix, ix_cache, mrows, scores, active_len, da);
    }
    pub fn dsaIxTopk(k: *const Kernels, s: Stream, scores: Ref, mrows: Ref, topk_idx: Ref, da: DsaArgs) !void {
        return seq_ops.dsaIxTopk(k, s, scores, mrows, topk_idx, da);
    }
    pub fn dsaIxTopkPar(k: *const Kernels, s: Stream, scores: Ref, mrows: Ref, topk_idx: Ref, topk_scr: Ref, da: DsaArgs) !void {
        return seq_ops.dsaIxTopkPar(k, s, scores, mrows, topk_idx, topk_scr, da);
    }
    pub fn dsaMqaPrefillMma(k: *const Kernels, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        return seq_ops.dsaMqaPrefillMma(k, s, qkv, kv_cache, mrows, topk_idx, out, da);
    }
    pub fn dsaMqaDirect(k: *const Kernels, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        return seq_ops.dsaMqaDirect(k, s, qkv, kv_cache, mrows, topk_idx, out, da);
    }
    pub fn dsaMqaAttend(k: *const Kernels, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, partial: Ref, da: DsaArgs) !void {
        return seq_ops.dsaMqaAttend(k, s, qkv, kv_cache, mrows, topk_idx, partial, da);
    }
    pub fn dsaMqaMerge(k: *const Kernels, s: Stream, partial: Ref, out: Ref, da: DsaArgs) !void {
        return seq_ops.dsaMqaMerge(k, s, partial, out, da);
    }
    pub fn xpW1R1(k: *const Kernels, s: Stream, x: Ref, table: Ref, tids: Ref, act: Ref, xa: XpArgs) !void {
        return seq_ops.xpW1R1(k, s, x, table, tids, act, xa);
    }
    pub fn xpW2R1(k: *const Kernels, s: Stream, act: Ref, table: Ref, tids: Ref, xout: Ref, xa: XpArgs) !void {
        return seq_ops.xpW2R1(k, s, act, table, tids, xout, xa);
    }
    pub fn xpCombineNormR1(k: *const Kernels, s: Stream, xout: Ref, tw: Ref, nw: Ref, ynorm: Ref, xa: XpArgs) !void {
        return seq_ops.xpCombineNormR1(k, s, xout, tw, nw, ynorm, xa);
    }
    pub fn routePlan(k: *const Kernels, s: Stream, tids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, tiles: Ref, pa: PlanArgs) !void {
        return seq_ops.routePlan(k, s, tids, slots, nslots, pairs, where, tiles, pa);
    }
    pub fn routePlanBuckets(k: *const Kernels, s: Stream, tids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, tiles_b: Ref, pa: PlanBucketArgs) !void {
        return seq_ops.routePlanBuckets(k, s, tids, slots, nslots, pairs, where, tiles_b, pa);
    }
    pub fn xpGatherX(k: *const Kernels, s: Stream, x: Ref, pairs: Ref, x_sorted: Ref, xa: XpArgs) !void {
        return seq_ops.xpGatherX(k, s, x, pairs, x_sorted, xa);
    }
    pub fn xpW1Rp4(k: *const Kernels, s: Stream, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, act: Ref, max_slots: u32, xa: XpArgs, m4_only: bool) !void {
        return seq_ops.xpW1Rp4(k, s, x, table, slots, nslots, pairs, act, max_slots, xa, m4_only);
    }
    pub fn xpW2Rp4(k: *const Kernels, s: Stream, act: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, xout: Ref, max_slots: u32, xa: XpArgs, m4_only: bool) !void {
        return seq_ops.xpW2Rp4(k, s, act, table, slots, nslots, pairs, xout, max_slots, xa, m4_only);
    }
    pub fn xpW1MmaBucket(k: *const Kernels, s: Stream, bucket: u32, x: Ref, table: Ref, tiles: Ref, nslots: Ref, pairs: ?Ref, act: Ref, max_tiles: u32, xa: XpArgs) !void {
        return seq_ops.xpW1MmaBucket(k, s, bucket, x, table, tiles, nslots, pairs, act, max_tiles, xa);
    }
    pub fn xpW2MmaBucket(k: *const Kernels, s: Stream, bucket: u32, act: Ref, table: Ref, tiles: Ref, nslots: Ref, xout: Ref, max_tiles: u32, xa: XpArgs) !void {
        return seq_ops.xpW2MmaBucket(k, s, bucket, act, table, tiles, nslots, xout, max_tiles, xa);
    }
    pub fn xpCombineNorm(k: *const Kernels, s: Stream, xout: Ref, where: Ref, tw: Ref, nw: Ref, ynorm: Ref, xa: XpArgs) !void {
        return seq_ops.xpCombineNorm(k, s, xout, where, tw, nw, ynorm, xa);
    }
    pub fn xpLutSelftest(k: *const Kernels, s: Stream, mismatches: Ref) !void {
        return seq_ops.xpLutSelftest(k, s, mismatches);
    }

    pub fn draftTop4Softmax(k: *const Kernels, s: Stream, logits: Ref, row_lut: ?Ref, out: Ref, rows: u32, vocab: u32, stride: u32) !void {
        var args = Args{};
        args.add(logits.ptr);
        args.add(if (row_lut) |r| r.ptr else @as(u64, 0));
        args.add(out.ptr);
        args.add(vocab);
        args.add(stride);
        try launch(k.draft_top4_softmax, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaCompactPath(k: *const Kernels, s: Stream, kv_cache: Ref, ix_cache: Ref, slot: u32, slot_keys: u32, base_pos: u32, kept: u32, keep_path: u64, has_ix: bool) !void {
        var args = Args{};
        args.add(kv_cache.ptr);
        args.add(ix_cache.ptr);
        args.add(slot);
        args.add(slot_keys);
        args.add(base_pos);
        args.add(kept);
        args.add(keep_path);
        args.add(@as(u32, @intFromBool(has_ix)));
        try launch(k.dsa_compact_path, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &args);
    }
};
