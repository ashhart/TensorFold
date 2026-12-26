//! Pipeline compilation and teardown for lossless Ling Metal kernels (Metal 3 default, gated Metal 4 NAX).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const types = @import("native_kernels_types.zig");

pub const Bf16NaxPipes = struct {
    gemm: mtl.Pipeline,
    gemm_sn: mtl.Pipeline,
    gemm_f32: mtl.Pipeline,
    gu_swiglu: mtl.Pipeline,
    bf16_ks4: ?mtl.Pipeline = null,
    bf16_ks4_f32: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, metal4_kernels: bool) ?Bf16NaxPipes {
        if (!metal4_kernels or !device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = mtl.Library.fromSourceNoLog(device, sources.bf16_nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gemm = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm", false) catch return null;
        errdefer gemm.deinit();
        const gemm_sn = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_sn", false) catch return null;
        errdefer gemm_sn.deinit();
        const gemm_f32 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_f32", false) catch return null;
        errdefer gemm_f32.deinit();
        const gu_swiglu = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gu_swiglu", false) catch return null;
        return .{
            .gemm = gemm,
            .gemm_sn = gemm_sn,
            .gemm_f32 = gemm_f32,
            .gu_swiglu = gu_swiglu,
            .bf16_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_ks4", false) catch null,
            .bf16_ks4_f32 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_ks4_f32", false) catch null,
        };
    }

    pub fn deinit(b: *Bf16NaxPipes) void {
        if (b.bf16_ks4_f32) |*p| p.deinit();
        if (b.bf16_ks4) |*p| p.deinit();
        b.gu_swiglu.deinit();
        b.gemm_f32.deinit();
        b.gemm_sn.deinit();
        b.gemm.deinit();
    }
};

fn compileKimiUnit(a: std.mem.Allocator, device: mtl.Device, unit: []const u8) !mtl.Library {
    const text = try sources.withKimiCommon(a, unit);
    defer a.free(text);
    return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
}

pub fn initKernels(comptime Kernels: type, a: std.mem.Allocator, device: mtl.Device, metal4_kernels: bool) !Kernels {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const use_m4 = metal4_kernels and device.tensorUnits();
    var k: Kernels = undefined;

    const lib_dense = try compileKimiUnit(a, device, sources.kimi_dense);
    defer lib_dense.deinit();
    k.interleave = try mtl.Pipeline.init(device, lib_dense, "k3_interleave", false);
    for (types.row_blocks, 0..) |rb, i| {
        var buf: [32]u8 = undefined;
        k.rows_bf16[i] = try mtl.Pipeline.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_bf16_r{d}", .{rb}), false);
        k.rows_f32[i] = try mtl.Pipeline.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_f32_r{d}", .{rb}), false);
    }

    const lib_mma = try compileKimiUnit(a, device, sources.kimi_dense_mma);
    defer lib_mma.deinit();
    k.slice_mma = try mtl.Pipeline.init(device, lib_mma, "k3_slice_mma", false);
    k.slice_out_bf16 = try mtl.Pipeline.init(device, lib_mma, "k3_slice_out_bf16", false);
    k.slice_out_f32 = try mtl.Pipeline.init(device, lib_mma, "k3_slice_out_f32", false);

    const lib_norms = try compileKimiUnit(a, device, sources.kimi_norms);
    defer lib_norms.deinit();
    k.rms_norm = try mtl.Pipeline.init(device, lib_norms, "k3_rms_norm", false);
    k.add2 = try mtl.Pipeline.init(device, lib_norms, "k3_add2", false);
    k.embed = try mtl.Pipeline.init(device, lib_norms, "k3_embed", false);
    k.argmax = try mtl.Pipeline.init(device, lib_norms, "k3_argmax", false);

    const lib_kda = try compileKimiUnit(a, device, sources.ling_kda);
    defer lib_kda.deinit();
    k.kda = try mtl.Pipeline.init(device, lib_kda, "k3_kda", false);
    k.kda_prefill_prep = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_prep", false);
    k.kda_prefill_scan = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_scan", false);
    k.kda_prefill_onorm = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_onorm", false);
    k.kda_vsplit2_scan = try mtl.Pipeline.init(device, lib_kda, "k3_kda_vsplit2_scan", false);
    k.kda_dec_onorm = try mtl.Pipeline.init(device, lib_kda, "k3_kda_decode_onorm", false);

    const lib_mla = try compileKimiUnit(a, device, sources.kimi_mla);
    defer lib_mla.deinit();
    k.mla_cache = try mtl.Pipeline.init(device, lib_mla, "k3_mla_cache", false);
    k.mla_qlat = try mtl.Pipeline.init(device, lib_mla, "k3_mla_qlat", false);
    k.mla_attend = try mtl.Pipeline.init(device, lib_mla, "k3_mla_attend", false);
    k.mla_merge = try mtl.Pipeline.init(device, lib_mla, "k3_mla_merge", false);
    k.mla_uv = try mtl.Pipeline.init(device, lib_mla, "k3_mla_uv", false);

    const lib_lmla = try mtl.Library.fromSource(device, sources.mla, mtl.CompileOptions.mlx());
    defer lib_lmla.deinit();
    k.mla_rope_cache = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_rope_cache", false);
    k.mla_rope_q = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_rope_q", false);
    k.mla_gate_expand = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_gate_expand", false);

    const lib_route = try mtl.Library.fromSource(device, sources.route, mtl.CompileOptions.mlx());
    defer lib_route.deinit();
    k.ling_route = try mtl.Pipeline.init(device, lib_route, "tf_ling_route", false);

    const lib_ops = try mtl.Library.fromSource(device, sources.ops, mtl.CompileOptions.mlx());
    defer lib_ops.deinit();
    k.swiglu = try mtl.Pipeline.init(device, lib_ops, "tf_ling_swiglu", false);
    k.fp8_dequant = try mtl.Pipeline.init(device, lib_ops, "tf_ling_fp8_dequant", false);
    k.bf16_moe_gu = try mtl.Pipeline.init(device, lib_ops, "tf_ling_bf16_moe_gu", false);
    k.bf16_moe_down_combine = try mtl.Pipeline.init(device, lib_ops, "tf_ling_bf16_moe_down_combine", false);

    const lib_csa = try mtl.Library.fromSource(device, sources.csa_indexer, mtl.CompileOptions.mlx());
    defer lib_csa.deinit();
    k.csa_update_keys = try mtl.Pipeline.init(device, lib_csa, "tf_ling_csa_update_keys", false);
    k.csa_rope_q = try mtl.Pipeline.init(device, lib_csa, "tf_ling_csa_rope_q", false);
    k.csa_score = try mtl.Pipeline.init(device, lib_csa, "tf_ling_csa_score", false);
    k.csa_topk = try mtl.Pipeline.init(device, lib_csa, "tf_ling_csa_topk", false);
    k.mla_sparse_attend = try mtl.Pipeline.init(device, lib_csa, "tf_ling_mla_sparse_attend", false);

    const lib_fp8 = try mtl.Library.fromSource(device, sources.moe_fp8_nax, mtl.CompileOptions.mlx());
    defer lib_fp8.deinit();
    k.fp8_moe_gu = try mtl.Pipeline.init(device, lib_fp8, "tf_ling_fp8_moe_gu", false);
    k.fp8_moe_down = try mtl.Pipeline.init(device, lib_fp8, "tf_ling_fp8_moe_down", false);
    k.add_bf16 = try mtl.Pipeline.init(device, lib_fp8, "tf_ling_add_bf16", false);
    k.fp8_moe_plan = try mtl.Pipeline.init(device, lib_fp8, "tf_ling_fp8_moe_plan", false);
    k.fp8_moe_reduce = try mtl.Pipeline.init(device, lib_fp8, "tf_ling_fp8_moe_reduce", false);
    k.fp8_moe_gu_nax = if (use_m4) mtl.Pipeline.initOptional(device, lib_fp8, "tf_ling_fp8_moe_gu_nax", false) catch null else null;
    k.fp8_moe_down_nax = if (use_m4) mtl.Pipeline.initOptional(device, lib_fp8, "tf_ling_fp8_moe_down_nax", false) catch null else null;

    const lib_proj = try mtl.Library.fromSource(device, sources.bf16_proj, mtl.CompileOptions.mlx());
    defer lib_proj.deinit();
    k.add_rms_norm = try mtl.Pipeline.init(device, lib_proj, "tf_ling_add_rms_norm", false);
    const suffixes = [5][]const u8{ "r1", "r2", "r4", "r8", "r16" };
    for (suffixes, 0..) |suf, i| {
        var nbuf: [48]u8 = undefined;
        k.bf16_gemv[i] = try mtl.Pipeline.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_{s}", .{suf}), false);
        k.bf16_ksplit[i] = try mtl.Pipeline.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_{s}", .{suf}), false);
        k.bf16_gemv_f32[i] = try mtl.Pipeline.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_f32_{s}", .{suf}), false);
        k.bf16_ksplit_f32[i] = try mtl.Pipeline.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_f32_{s}", .{suf}), false);
    }

    k.bf16_nax = Bf16NaxPipes.load(device, metal4_kernels);
    k.mla_nax = null;
    k.mla_qpack_nax = null;
    k.mla_nax_v2 = null;
    k.mla_decode_nax = null;
    k.mla_qpack_dec = null;
    k.mla_decode_nax_v2 = null;
    k.mla_merge_v2 = null;
    k.mla_qlat_nax = null;
    k.mla_uv_nax = null;
    k.mla_uv_nax_ks4 = null;
    k.kda_chunk_prep = null;
    k.kda_chunk_wy = null;
    k.kda_chunk_recur = null;
    k.sample_full = null;
    if (mtl.Library.fromSourceNoLog(device, sources.nemotron_sample, mtl.CompileOptions.mlx())) |lib_samp| {
        defer lib_samp.deinit();
        k.sample_full = mtl.Pipeline.initOptional(device, lib_samp, "tf_sample_full", false) catch null;
    } else |_| {}
    if (use_m4) {
        if (mtl.Library.fromSourceNoLog(device, sources.mla_nax_prefill, mtl.CompileOptions.mlx())) |lib_mp| {
            defer lib_mp.deinit();
            k.mla_nax = mtl.Pipeline.initOptional(device, lib_mp, "tf_ling_mla_attend_nax", false) catch null;
            k.mla_qpack_nax = mtl.Pipeline.initOptional(device, lib_mp, "tf_ling_mla_qpack_nax", false) catch null;
            k.mla_nax_v2 = mtl.Pipeline.initOptional(device, lib_mp, "tf_ling_mla_attend_nax_v2", false) catch null;
        } else |_| {}
        if (mtl.Library.fromSourceNoLog(device, sources.mla_nax_decode, mtl.CompileOptions.mlx())) |lib_md| {
            defer lib_md.deinit();
            k.mla_decode_nax = mtl.Pipeline.initOptional(device, lib_md, "tf_ling_mla_decode_nax", false) catch null;
            k.mla_qpack_dec = mtl.Pipeline.initOptional(device, lib_md, "tf_ling_mla_qpack_dec", false) catch null;
            k.mla_decode_nax_v2 = mtl.Pipeline.initOptional(device, lib_md, "tf_ling_mla_decode_nax_v2", false) catch null;
            k.mla_merge_v2 = mtl.Pipeline.initOptional(device, lib_md, "tf_ling_mla_merge_v2", false) catch null;
        } else |_| {}
        if (mtl.Library.fromSourceNoLog(device, sources.mla_nax_proj, mtl.CompileOptions.mlx())) |lib_mr| {
            defer lib_mr.deinit();
            k.mla_qlat_nax = mtl.Pipeline.initOptional(device, lib_mr, "tf_ling_mla_qlat_nax", false) catch null;
            k.mla_uv_nax = mtl.Pipeline.initOptional(device, lib_mr, "tf_ling_mla_uv_nax", false) catch null;
            k.mla_uv_nax_ks4 = mtl.Pipeline.initOptional(device, lib_mr, "tf_ling_mla_uv_nax_ks4", false) catch null;
        } else |_| {}
        if (mtl.Library.fromSourceNoLog(device, sources.kda_chunk_nax, mtl.CompileOptions.mlx())) |lib_knax| {
            defer lib_knax.deinit();
            k.kda_chunk_prep = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_prep", false) catch null;
            k.kda_chunk_wy = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_wy", false) catch null;
            k.kda_chunk_recur = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_recur", false) catch null;
        } else |_| {}
    }
    return k;
}

pub fn deinitKernels(k: anytype) void {
    if (k.fp8_moe_down_nax) |*p| p.deinit();
    if (k.fp8_moe_gu_nax) |*p| p.deinit();
    if (k.sample_full) |*p| p.deinit();
    if (k.kda_chunk_recur) |*p| p.deinit();
    if (k.kda_chunk_wy) |*p| p.deinit();
    if (k.kda_chunk_prep) |*p| p.deinit();
    if (k.mla_uv_nax_ks4) |*p| p.deinit();
    if (k.mla_uv_nax) |*p| p.deinit();
    if (k.mla_qlat_nax) |*p| p.deinit();
    if (k.mla_merge_v2) |*p| p.deinit();
    if (k.mla_decode_nax_v2) |*p| p.deinit();
    if (k.mla_qpack_dec) |*p| p.deinit();
    if (k.mla_decode_nax) |*p| p.deinit();
    if (k.mla_nax_v2) |*p| p.deinit();
    if (k.mla_qpack_nax) |*p| p.deinit();
    if (k.mla_nax) |*p| p.deinit();
    if (k.bf16_nax) |*b| b.deinit();
    for (&k.rows_bf16) |*p| p.deinit();
    for (&k.rows_f32) |*p| p.deinit();
    for (&k.bf16_gemv) |*p| p.deinit();
    for (&k.bf16_ksplit) |*p| p.deinit();
    for (&k.bf16_gemv_f32) |*p| p.deinit();
    for (&k.bf16_ksplit_f32) |*p| p.deinit();
    inline for (.{
        "slice_mma",        "slice_out_bf16",   "slice_out_f32",         "interleave",
        "rms_norm",         "add2",             "embed",                 "argmax",
        "kda",              "kda_prefill_prep", "kda_prefill_scan",      "kda_prefill_onorm",
        "kda_vsplit2_scan", "kda_dec_onorm",    "mla_cache",             "mla_qlat",
        "mla_attend",       "mla_merge",        "mla_uv",                "mla_rope_cache",
        "mla_rope_q",       "mla_gate_expand",  "ling_route",            "swiglu",
        "fp8_dequant",      "bf16_moe_gu",      "bf16_moe_down_combine", "csa_update_keys",
        "csa_rope_q",       "csa_score",        "csa_topk",              "mla_sparse_attend",
        "fp8_moe_gu",       "fp8_moe_down",     "add_bf16",              "fp8_moe_plan",
        "fp8_moe_reduce",   "add_rms_norm",
    }) |f| @field(k, f).deinit();
}
