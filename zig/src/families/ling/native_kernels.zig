//! Runtime-compiled Metal pipelines for Ling-3.1/3.2 (KDA/MLA/rows, RoPE/route/SwiGLU, Metal 4 NAX EXL3 MoE).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const pipes = @import("native_kernels_pipes.zig");
const proj = @import("native_kernels_proj.zig");
const attn = @import("native_kernels_attn.zig");
const moe = @import("native_kernels_moe.zig");

pub const NaxPipes = pipes.NaxPipes;
pub const Bf16NaxPipes = pipes.Bf16NaxPipes;

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }
};

pub fn addr(r: Ref) u64 {
    return r.buf.gpuAddress() + r.off;
}

pub const RowsArgs = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32, w_stride: u32 = 0, ls: u32 = 8, slice0: u32 = 0, beta: f32 = 0, lin: f32 = 0 };
pub const NormArgs = extern struct { D: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const QuantSetupArgs = extern struct { n: u32, k: u32 };
pub const QuantArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldy: u32, col_off: u32, limit: f32 = 0, pad: u32 = 0 };
pub const Bf16NaxArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32 = 0, limit: f32 = 0, pad0: u32 = 0, pad1: u32 = 0 };
pub const KdaArgs = extern struct { heads: u32, head0: u32, proj_stride: u32, gate_stride: u32, out_stride: u32, log_rows: u32, lower_bound: f32, eps: f32 };
pub const KdaSeg = extern struct { first: u32, rows: u32, kept: u32, flags: u32, slot: u32 };
pub const KdaState = extern struct { S: u64, conv: u64, log_a: u64, log_k: u64, log_u: u64, log_x: u64 };
pub const KdaWeights = extern struct { conv_q: u64, conv_k: u64, conv_v: u64, A_log: u64, dt_bias: u64, o_norm: u64 };
pub const KdaChunkArgs = extern struct {
    heads: u32,
    head0: u32,
    rows: u32,
    nc: u32,
    proj_stride: u32,
    gate_stride: u32,
    out_stride: u32,
    lower_bound: f32,
    eps: f32,
    pad0: u32 = 0,
    off_qhi: u64,
    off_khi: u64,
    off_klo: u64,
    off_vb: u64,
    off_beta: u64,
    off_w: u64,
    off_u: u64,
    off_m: u64,
    off_emid: u64,
    off_o: u64,
};
pub const MlaRow = extern struct { slot: u32, pos: u32 };
pub const MlaArgs = extern struct { cache: u64, slot_keys: u32, heads: u32, head0: u32, rows: u32, q_stride: u32, kv_stride: u32, gate_stride: u32, out_stride: u32, eps: f32, scale: f32 };
pub const LingRouteArgs = extern struct { rows: i32, ne: i32, topk: i32, ng: i32, keep: i32, scale: f32 };
pub const Fp8DequantArgs = extern struct { rows: u32, cols: u32, scale_cols: u32 };
pub const Bf16ExpertDesc = extern struct { gate: u64, up: u64, down: u64 };
pub const Bf16MoeArgs = extern struct { rows: u32, hidden: u32, inter: u32, num_experts: u32, top_k: u32, has_shared: u32, limit: f32 };
pub const Exl3Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, flags: u32, limit: f32, pad: u32 = 0 };
pub const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
pub const Exl3ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

pub const seg_commit: u32 = 1;
pub const mla_splits: u32 = 16;
pub const mla_splits_v2: u32 = 64;
const row_blocks = [_]u32{ 1, 2, 4, 8 };
pub const mma_rows: u32 = 16;

pub fn partFloats(rows_n: u32) usize {
    return 8 * @as(usize, (rows_n + 31) / 32 * 32) * 16384;
}

pub fn rowBlock(rows_n: u32) usize {
    for (row_blocks, 0..) |rb, i| if (rows_n <= rb) return i;
    return row_blocks.len - 1;
}

pub fn quantRowSlot(rows_n: u32) usize {
    if (rows_n <= 1) return 0;
    if (rows_n <= 2) return 1;
    if (rows_n <= 4) return 2;
    if (rows_n <= 8) return 3;
    return 4;
}

pub const Kernels = struct {
    // Kimi primitives (runtime-compiled)
    rows_bf16: [4]mtl.Pipeline,
    rows_f32: [4]mtl.Pipeline,
    slice_mma: mtl.Pipeline,
    slice_out_bf16: mtl.Pipeline,
    slice_out_f32: mtl.Pipeline,
    interleave: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    add2: mtl.Pipeline,
    embed: mtl.Pipeline,
    argmax: mtl.Pipeline,
    kda: mtl.Pipeline,
    kda_prefill_prep: mtl.Pipeline,
    kda_prefill_scan: mtl.Pipeline,
    kda_prefill_onorm: mtl.Pipeline,
    kda_vsplit2_scan: mtl.Pipeline,
    kda_dec_onorm: mtl.Pipeline,
    mla_cache: mtl.Pipeline,
    mla_qlat: mtl.Pipeline,
    mla_attend: mtl.Pipeline,
    mla_merge: mtl.Pipeline,
    mla_uv: mtl.Pipeline,
    // Ling-specific kernels
    mla_rope_cache: mtl.Pipeline,
    mla_rope_q: mtl.Pipeline,
    mla_gate_expand: mtl.Pipeline,
    ling_route: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    fp8_dequant: mtl.Pipeline,
    bf16_moe_gu: mtl.Pipeline,
    bf16_moe_down_combine: mtl.Pipeline,
    // Ling EXL3 MoE
    exl3_rot_gu_in: mtl.Pipeline,
    exl3_gu_matmul: mtl.Pipeline,
    exl3_swiglu_rot_in: mtl.Pipeline,
    exl3_down_matmul: mtl.Pipeline,
    exl3_rot_out_combine: mtl.Pipeline,
    // Fast decode/verify fused add+norm, row-major BF16, and OTF Q8 / Q4 / Q4_g64 backbone kernels
    add_rms_norm: mtl.Pipeline,
    q8_quant: mtl.Pipeline,
    q4_quant: mtl.Pipeline,
    q4g64_quant: mtl.Pipeline,
    q4g64_quant_packed: mtl.Pipeline,
    bf16_gemv: [5]mtl.Pipeline,
    bf16_ksplit: [5]mtl.Pipeline,
    bf16_gemv_f32: [5]mtl.Pipeline,
    bf16_ksplit_f32: [5]mtl.Pipeline,
    q8_gemv: [5]mtl.Pipeline,
    q8_ksplit: [5]mtl.Pipeline,
    q8_gu_swiglu: [5]mtl.Pipeline,
    q4_gemv: [5]mtl.Pipeline,
    q4_ksplit: [5]mtl.Pipeline,
    q4_gu_swiglu: [5]mtl.Pipeline,
    q4g64_gemv: [5]mtl.Pipeline,
    q4g64_ksplit: [5]mtl.Pipeline,
    q4g64_gu_swiglu: [5]mtl.Pipeline,
    // Metal 4 NAX BF16 prefill GEMM, FlashMLA prefill & decode, qlat/uv, & EXL3 MoE (M5 Ultra tensor units)
    bf16_nax: ?Bf16NaxPipes = null,
    mla_nax: ?mtl.Pipeline = null,
    mla_qpack_nax: ?mtl.Pipeline = null,
    mla_nax_v2: ?mtl.Pipeline = null,
    mla_decode_nax: ?mtl.Pipeline = null,
    mla_qpack_dec: ?mtl.Pipeline = null,
    mla_decode_nax_v2: ?mtl.Pipeline = null,
    mla_merge_v2: ?mtl.Pipeline = null,
    mla_qlat_nax: ?mtl.Pipeline = null,
    mla_uv_nax: ?mtl.Pipeline = null,
    mla_uv_nax_ks4: ?mtl.Pipeline = null,
    kda_chunk_prep: ?mtl.Pipeline = null,
    kda_chunk_wy: ?mtl.Pipeline = null,
    kda_chunk_recur: ?mtl.Pipeline = null,
    sample_full: ?mtl.Pipeline = null,
    nax: ?NaxPipes = null,

    fn compileKimiUnit(a: std.mem.Allocator, device: mtl.Device, unit: []const u8) !mtl.Library {
        const text = try sources.withKimiCommon(a, unit);
        defer a.free(text);
        return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Kernels {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var k: Kernels = undefined;
        k.nax = null;

        // 1. Kimi dense (rows + interleave)
        const lib_dense = try compileKimiUnit(a, device, sources.kimi_dense);
        defer lib_dense.deinit();
        k.interleave = try mtl.Pipeline.init(device, lib_dense, "k3_interleave", false);
        for (row_blocks, 0..) |rb, i| {
            var buf: [32]u8 = undefined;
            k.rows_bf16[i] = try mtl.Pipeline.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_bf16_r{d}", .{rb}), false);
            k.rows_f32[i] = try mtl.Pipeline.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_f32_r{d}", .{rb}), false);
        }

        // 2. Kimi dense_mma
        const lib_mma = try compileKimiUnit(a, device, sources.kimi_dense_mma);
        defer lib_mma.deinit();
        k.slice_mma = try mtl.Pipeline.init(device, lib_mma, "k3_slice_mma", false);
        k.slice_out_bf16 = try mtl.Pipeline.init(device, lib_mma, "k3_slice_out_bf16", false);
        k.slice_out_f32 = try mtl.Pipeline.init(device, lib_mma, "k3_slice_out_f32", false);

        // 3. Kimi norms
        const lib_norms = try compileKimiUnit(a, device, sources.kimi_norms);
        defer lib_norms.deinit();
        k.rms_norm = try mtl.Pipeline.init(device, lib_norms, "k3_rms_norm", false);
        k.add2 = try mtl.Pipeline.init(device, lib_norms, "k3_add2", false);
        k.embed = try mtl.Pipeline.init(device, lib_norms, "k3_embed", false);
        k.argmax = try mtl.Pipeline.init(device, lib_norms, "k3_argmax", false);

        // 4. Kimi KDA
        const lib_kda = try compileKimiUnit(a, device, sources.kimi_kda);
        defer lib_kda.deinit();
        k.kda = try mtl.Pipeline.init(device, lib_kda, "k3_kda", false);
        k.kda_prefill_prep = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_prep", false);
        k.kda_prefill_scan = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_scan", false);
        k.kda_prefill_onorm = try mtl.Pipeline.init(device, lib_kda, "k3_kda_prefill_onorm", false);
        k.kda_vsplit2_scan = try mtl.Pipeline.init(device, lib_kda, "k3_kda_vsplit2_scan", false);
        k.kda_dec_onorm = try mtl.Pipeline.init(device, lib_kda, "k3_kda_decode_onorm", false);

        // 5. Kimi MLA
        const lib_mla = try compileKimiUnit(a, device, sources.kimi_mla);
        defer lib_mla.deinit();
        k.mla_cache = try mtl.Pipeline.init(device, lib_mla, "k3_mla_cache", false);
        k.mla_qlat = try mtl.Pipeline.init(device, lib_mla, "k3_mla_qlat", false);
        k.mla_attend = try mtl.Pipeline.init(device, lib_mla, "k3_mla_attend", false);
        k.mla_merge = try mtl.Pipeline.init(device, lib_mla, "k3_mla_merge", false);
        k.mla_uv = try mtl.Pipeline.init(device, lib_mla, "k3_mla_uv", false);

        // 6. Ling MLA RoPE + gate expand
        const lib_lmla = try mtl.Library.fromSource(device, sources.mla, mtl.CompileOptions.mlx());
        defer lib_lmla.deinit();
        k.mla_rope_cache = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_rope_cache", false);
        k.mla_rope_q = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_rope_q", false);
        k.mla_gate_expand = try mtl.Pipeline.init(device, lib_lmla, "tf_ling_mla_gate_expand", false);

        // 7. Ling group-limited router
        const lib_route = try mtl.Library.fromSource(device, sources.route, mtl.CompileOptions.mlx());
        defer lib_route.deinit();
        k.ling_route = try mtl.Pipeline.init(device, lib_route, "tf_ling_route", false);

        // 8. Ling ops (SwiGLU, FP8 dequant, BF16 MoE, EXL3 MoE)
        const lib_ops = try mtl.Library.fromSource(device, sources.ops, mtl.CompileOptions.mlx());
        defer lib_ops.deinit();
        k.swiglu = try mtl.Pipeline.init(device, lib_ops, "tf_ling_swiglu", false);
        k.fp8_dequant = try mtl.Pipeline.init(device, lib_ops, "tf_ling_fp8_dequant", false);
        k.bf16_moe_gu = try mtl.Pipeline.init(device, lib_ops, "tf_ling_bf16_moe_gu", false);
        k.bf16_moe_down_combine = try mtl.Pipeline.init(device, lib_ops, "tf_ling_bf16_moe_down_combine", false);
        k.exl3_rot_gu_in = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_rot_gu_in", false);
        k.exl3_gu_matmul = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_gu_matmul", false);
        k.exl3_swiglu_rot_in = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_swiglu_rot_in", false);
        k.exl3_down_matmul = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_down_matmul", false);
        k.exl3_rot_out_combine = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_rot_out_combine", false);

        // 9. Fast fused add+norm, row-major BF16, and OTF Q8 / Q4 / Q4_g64 backbone kernels
        const lib_quant = try mtl.Library.fromSource(device, sources.quant, mtl.CompileOptions.mlx());
        defer lib_quant.deinit();
        k.add_rms_norm = try mtl.Pipeline.init(device, lib_quant, "tf_ling_add_rms_norm", false);
        k.q8_quant = try mtl.Pipeline.init(device, lib_quant, "tf_ling_q8_quant", false);
        k.q4_quant = try mtl.Pipeline.init(device, lib_quant, "tf_ling_q4_quant", false);
        k.q4g64_quant = try mtl.Pipeline.init(device, lib_quant, "tf_ling_q4g64_quant", false);
        k.q4g64_quant_packed = try mtl.Pipeline.init(device, lib_quant, "tf_ling_q4g64_quant_packed", false);
        const q_suffixes = [5][]const u8{ "r1", "r2", "r4", "r8", "r16" };
        for (q_suffixes, 0..) |suf, i| {
            var nbuf: [48]u8 = undefined;
            k.bf16_gemv[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_{s}", .{suf}), false);
            k.bf16_ksplit[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_{s}", .{suf}), false);
            k.bf16_gemv_f32[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_f32_{s}", .{suf}), false);
            k.bf16_ksplit_f32[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_f32_{s}", .{suf}), false);
            k.q8_gemv[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q8_gemv_{s}", .{suf}), false);
            k.q8_ksplit[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q8_ksplit_{s}", .{suf}), false);
            k.q8_gu_swiglu[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q8_gu_swiglu_{s}", .{suf}), false);
            k.q4_gemv[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4_gemv_{s}", .{suf}), false);
            k.q4_ksplit[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4_ksplit_{s}", .{suf}), false);
            k.q4_gu_swiglu[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4_gu_swiglu_{s}", .{suf}), false);
            k.q4g64_gemv[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4g64_gemv_{s}", .{suf}), false);
            k.q4g64_ksplit[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4g64_ksplit_{s}", .{suf}), false);
            k.q4g64_gu_swiglu[i] = try mtl.Pipeline.init(device, lib_quant, try std.fmt.bufPrint(&nbuf, "tf_ling_q4g64_gu_swiglu_{s}", .{suf}), false);
        }

        // 10. Optional Metal 4 NAX BF16 prefill GEMM, FlashMLA prefill & decode, qlat/uv, & EXL3 MoE
        k.bf16_nax = Bf16NaxPipes.load(device);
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
        if (device.tensorUnits()) {
            if (mtl.Library.fromSourceNoLog(device, sources.mla_nax, mtl.CompileOptions.mlx())) |lib_mnax| {
                defer lib_mnax.deinit();
                k.mla_nax = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_attend_nax", false) catch null;
                k.mla_qpack_nax = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_qpack_nax", false) catch null;
                k.mla_nax_v2 = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_attend_nax_v2", false) catch null;
                k.mla_decode_nax = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_decode_nax", false) catch null;
                k.mla_qpack_dec = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_qpack_dec", false) catch null;
                k.mla_decode_nax_v2 = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_decode_nax_v2", false) catch null;
                k.mla_merge_v2 = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_merge_v2", false) catch null;
                k.mla_qlat_nax = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_qlat_nax", false) catch null;
                k.mla_uv_nax = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_uv_nax", false) catch null;
                k.mla_uv_nax_ks4 = mtl.Pipeline.initOptional(device, lib_mnax, "tf_ling_mla_uv_nax_ks4", false) catch null;
            } else |_| {}
            if (mtl.Library.fromSource(device, sources.kda_chunk_nax, mtl.CompileOptions.mlx())) |lib_knax| {
                defer lib_knax.deinit();
                k.kda_chunk_prep = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_prep", false) catch null;
                k.kda_chunk_wy = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_wy", false) catch null;
                k.kda_chunk_recur = mtl.Pipeline.initOptional(device, lib_knax, "tf_ling_kda_chunk_recur", false) catch null;
            } else |_| {}
        }
        k.nax = NaxPipes.load(device);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.nax) |*n| n.deinit();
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
        for (&k.q8_gemv) |*p| p.deinit();
        for (&k.q8_ksplit) |*p| p.deinit();
        for (&k.q8_gu_swiglu) |*p| p.deinit();
        for (&k.q4_gemv) |*p| p.deinit();
        for (&k.q4_ksplit) |*p| p.deinit();
        for (&k.q4_gu_swiglu) |*p| p.deinit();
        for (&k.q4g64_gemv) |*p| p.deinit();
        for (&k.q4g64_ksplit) |*p| p.deinit();
        for (&k.q4g64_gu_swiglu) |*p| p.deinit();
        inline for (.{
            "slice_mma",          "slice_out_bf16",     "slice_out_f32",         "interleave",
            "rms_norm",           "add2",               "embed",                 "argmax",
            "kda",                "kda_prefill_prep",   "kda_prefill_scan",      "kda_prefill_onorm",
            "kda_vsplit2_scan",   "kda_dec_onorm",      "mla_cache",             "mla_qlat",
            "mla_attend",         "mla_merge",          "mla_uv",                "mla_rope_cache",
            "mla_rope_q",         "mla_gate_expand",    "ling_route",            "swiglu",
            "fp8_dequant",        "bf16_moe_gu",        "bf16_moe_down_combine", "exl3_rot_gu_in",
            "exl3_gu_matmul",     "exl3_swiglu_rot_in", "exl3_down_matmul",      "exl3_rot_out_combine",
            "add_rms_norm",       "q8_quant",           "q4_quant",              "q4g64_quant",
            "q4g64_quant_packed",
        }) |f| @field(k, f).deinit();
    }

    pub const rows = proj.rows;
    pub const addRmsNorm = proj.addRmsNorm;
    pub const quantQ8 = proj.quantQ8;
    pub const quantQ4 = proj.quantQ4;
    pub const canUseQ4g64Packed = proj.canUseQ4g64Packed;
    pub const quantQ4g64 = proj.quantQ4g64;
    pub const bf16RowProj = proj.bf16RowProj;
    pub const bf16NaxGemm = proj.bf16NaxGemm;
    pub const bf16NaxGuSwiglu = proj.bf16NaxGuSwiglu;
    pub const q8Proj = proj.q8Proj;
    pub const q4Proj = proj.q4Proj;
    pub const q4g64Proj = proj.q4g64Proj;
    pub const q8GuSwiglu = proj.q8GuSwiglu;
    pub const q4GuSwiglu = proj.q4GuSwiglu;
    pub const q4g64GuSwiglu = proj.q4g64GuSwiglu;
    pub const interleaved = proj.interleaved;
    pub const fp8Dequant = proj.fp8Dequant;
    pub const rmsNorm = proj.rmsNorm;
    pub const add = proj.add;
    pub const embedRows = proj.embedRows;
    pub const greedy = proj.greedy;
    pub const swigluOp = proj.swigluOp;
    pub const kdaRound = attn.kdaRound;
    pub const kdaDecodeVsplit = attn.kdaDecodeVsplit;
    pub const kdaPrefill = attn.kdaPrefill;
    pub const mlaCache = attn.mlaCache;
    pub const mlaRopeCache = attn.mlaRopeCache;
    pub const mlaQlat = attn.mlaQlat;
    pub const mlaRopeQ = attn.mlaRopeQ;
    pub const mlaAttend = attn.mlaAttend;
    pub const mlaAttendNax = attn.mlaAttendNax;
    pub const kdaChunkLayout = attn.kdaChunkLayout;
    pub const kdaPrefillChunkNax = attn.kdaPrefillChunkNax;
    pub const mlaAttendNaxV2 = attn.mlaAttendNaxV2;
    pub const mlaDecodeNaxV2 = attn.mlaDecodeNaxV2;
    pub const sampleFull = attn.sampleFull;
    pub const mlaQlatNax = attn.mlaQlatNax;
    pub const mlaUvNax = attn.mlaUvNax;
    pub const mlaUvNaxKs4 = attn.mlaUvNaxKs4;
    pub const mlaDecodeNax = attn.mlaDecodeNax;
    pub const mlaMerge = attn.mlaMerge;
    pub const mlaGateExpand = attn.mlaGateExpand;
    pub const mlaUv = attn.mlaUv;
    pub const Exl3Scratch = moe.Exl3Scratch;
    pub const routeLing = moe.routeLing;
    pub const bf16Moe = moe.bf16Moe;
    pub const exl3MoePrep = moe.exl3MoePrep;
    pub const exl3MoeBody = moe.exl3MoeBody;
    pub const exl3Moe = moe.exl3Moe;
};

pub fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}
