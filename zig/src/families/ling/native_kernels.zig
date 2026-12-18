//! Runtime-compiled Metal pipelines for Ling-3.1/3.2 (Kimi KDA/MLA/rows + Ling RoPE/route/SwiGLU + Metal 4 NAX EXL3 MoE).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");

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

fn rowBlock(rows_n: u32) usize {
    for (row_blocks, 0..) |rb, i| if (rows_n <= rb) return i;
    return row_blocks.len - 1;
}

fn quantRowSlot(rows_n: u32) usize {
    if (rows_n <= 1) return 0;
    if (rows_n <= 2) return 1;
    if (rows_n <= 4) return 2;
    if (rows_n <= 8) return 3;
    return 4;
}

pub const NaxPipes = struct {
    bucket: mtl.Pipeline,
    gu: [6][5]mtl.Pipeline,
    down: [6][5]mtl.Pipeline,
    gu_fused: ?[6][2]mtl.Pipeline = null,
    gu_mul1_sk4: ?[3]mtl.Pipeline = null,
    gu_p32_k64: [6]?mtl.Pipeline = @splat(null),
    dn_p32_k64: [6]?mtl.Pipeline = @splat(null),
    gu_p64_8sg: [6]?mtl.Pipeline = @splat(null),
    dn_p64_8sg: [6]?mtl.Pipeline = @splat(null),

    pub fn load(device: mtl.Device) ?NaxPipes {
        if (!device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = mtl.Library.fromSourceNoLog(device, sources.nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gu_names = [6][5][]const u8{
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg", "qwen4_moe_exl3_nax_gu_p32_mcg", "qwen4_moe_exl3_nax_gu_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1", "qwen4_moe_exl3_nax_gu_p32_mul1", "qwen4_moe_exl3_nax_gu_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_5bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_5bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_5bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_5bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_5bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_3bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_3bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_3bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg_3bpw", "qwen4_moe_exl3_nax_gu_m8_mcg_3bpw", "qwen4_moe_exl3_nax_gu_m16_mcg_3bpw", "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw", "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw" },
        };
        const dn_names = [6][5][]const u8{
            .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg", "qwen4_moe_exl3_nax_down_p32_mcg", "qwen4_moe_exl3_nax_down_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1", "qwen4_moe_exl3_nax_down_p32_mul1", "qwen4_moe_exl3_nax_down_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw", "qwen4_moe_exl3_nax_down_p32_mul1_8bpw", "qwen4_moe_exl3_nax_down_p64_mul1_8bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_5bpw", "qwen4_moe_exl3_nax_down_m8_mul1_5bpw", "qwen4_moe_exl3_nax_down_m16_mul1_5bpw", "qwen4_moe_exl3_nax_down_p32_mul1_5bpw", "qwen4_moe_exl3_nax_down_p64_mul1_5bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_3bpw", "qwen4_moe_exl3_nax_down_m8_mul1_3bpw", "qwen4_moe_exl3_nax_down_m16_mul1_3bpw", "qwen4_moe_exl3_nax_down_p32_mul1_3bpw", "qwen4_moe_exl3_nax_down_p64_mul1_3bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mcg_3bpw", "qwen4_moe_exl3_nax_down_m8_mcg_3bpw", "qwen4_moe_exl3_nax_down_m16_mcg_3bpw", "qwen4_moe_exl3_nax_down_p32_mcg_3bpw", "qwen4_moe_exl3_nax_down_p64_mcg_3bpw" },
        };
        const gf_names = [6][2][]const u8{
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_5bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_5bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw_fused" },
        };
        var out: NaxPipes = undefined;
        out.gu_fused = null;
        out.gu_mul1_sk4 = null;
        out.gu_p32_k64 = @splat(null);
        out.dn_p32_k64 = @splat(null);
        out.gu_p64_8sg = @splat(null);
        out.dn_p64_8sg = @splat(null);
        out.bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
        errdefer out.bucket.deinit();
        if (out.bucket.maxThreads() < 256) return null;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| if (i < 30) out.gu[i / 5][i % 5].deinit() else out.down[(i - 30) / 5][(i - 30) % 5].deinit();
        for (0..60) |i| {
            const name = if (i < 30) gu_names[i / 5][i % 5] else dn_names[(i - 30) / 5][(i - 30) % 5];
            const pipe = mtl.Pipeline.initOptional(device, lib, name, false) catch return null;
            if (i < 30) out.gu[i / 5][i % 5] = pipe else out.down[(i - 30) / 5][(i - 30) % 5] = pipe;
            loaded += 1;
            const need_256 = (i < 30 and (i % 5) < 3);
            if (pipe.maxThreads() < (if (need_256) @as(usize, 256) else 128)) return null;
        }
        // Optional fast 3/4bpw mcg/mul1 SK=4 decode & K=64 8-SG pipelined prefill kernels.
        {
            const sk4_names = [3][]const u8{
                "qwen4_moe_exl3_nax_gu_m1_mul1_sk4",
                "qwen4_moe_exl3_nax_gu_m8_mul1_sk4",
                "qwen4_moe_exl3_nax_gu_m16_mul1_sk4",
            };
            var sk4: [3]mtl.Pipeline = undefined;
            var lsk: usize = 0;
            for (sk4_names, 0..) |nm, idx| {
                sk4[idx] = mtl.Pipeline.initOptional(device, lib, nm, false) catch break;
                lsk += 1;
                if (sk4[idx].maxThreads() < 128) break;
            } else {
                out.gu_mul1_sk4 = sk4;
            }
            if (out.gu_mul1_sk4 == null) for (0..lsk) |idx| sk4[idx].deinit();
            inline for (.{
                .{ "qwen4_moe_exl3_nax_gu_p32_mcg_k64", "gu_p32_k64", 0 },
                .{ "qwen4_moe_exl3_nax_down_p32_mcg_k64", "dn_p32_k64", 0 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mcg_8sg", "gu_p64_8sg", 0 },
                .{ "qwen4_moe_exl3_nax_down_p64_mcg_8sg", "dn_p64_8sg", 0 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mul1_k64", "gu_p32_k64", 1 },
                .{ "qwen4_moe_exl3_nax_down_p32_mul1_k64", "dn_p32_k64", 1 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mul1_8sg", "gu_p64_8sg", 1 },
                .{ "qwen4_moe_exl3_nax_down_p64_mul1_8sg", "dn_p64_8sg", 1 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw_k64", "gu_p32_k64", 4 },
                .{ "qwen4_moe_exl3_nax_down_p32_mul1_3bpw_k64", "dn_p32_k64", 4 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw_8sg", "gu_p64_8sg", 4 },
                .{ "qwen4_moe_exl3_nax_down_p64_mul1_3bpw_8sg", "dn_p64_8sg", 4 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw_k64", "gu_p32_k64", 5 },
                .{ "qwen4_moe_exl3_nax_down_p32_mcg_3bpw_k64", "dn_p32_k64", 5 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw_8sg", "gu_p64_8sg", 5 },
                .{ "qwen4_moe_exl3_nax_down_p64_mcg_3bpw_8sg", "dn_p64_8sg", 5 },
            }) |entry| {
                if (mtl.Pipeline.initOptional(device, lib, entry[0], false)) |p| {
                    if (p.maxThreads() >= 256) @field(out, entry[1])[entry[2]] = p else {
                        var tmp = p;
                        tmp.deinit();
                    }
                } else |_| {}
            }
        }
        var gf: [6][2]mtl.Pipeline = undefined;
        var lgf: usize = 0;
        for (0..12) |i| {
            gf[i / 2][i % 2] = mtl.Pipeline.initOptional(device, lib, gf_names[i / 2][i % 2], false) catch break;
            lgf += 1;
            if (gf[i / 2][i % 2].maxThreads() < 128) break;
        } else {
            out.gu_fused = gf;
            return out;
        }
        for (0..lgf) |i| gf[i / 2][i % 2].deinit();
        return out;
    }

    pub fn deinit(n: *NaxPipes) void {
        for (0..6) |c| {
            if (n.dn_p64_8sg[c]) |*p| p.deinit();
            if (n.gu_p64_8sg[c]) |*p| p.deinit();
            if (n.dn_p32_k64[c]) |*p| p.deinit();
            if (n.gu_p32_k64[c]) |*p| p.deinit();
        }
        if (n.gu_mul1_sk4) |*s| for (0..3) |i| s[i].deinit();
        if (n.gu_fused) |*f| for (0..6) |c| for (0..2) |m| f[c][m].deinit();
        for (0..6) |c| for (0..5) |m| {
            n.down[c][m].deinit();
            n.gu[c][m].deinit();
        };
        n.bucket.deinit();
    }
};

pub const Bf16NaxPipes = struct {
    gemm: mtl.Pipeline,
    gemm_sn: mtl.Pipeline,
    gemm_f32: mtl.Pipeline,
    gu_swiglu: mtl.Pipeline,
    bf16_ks4: ?mtl.Pipeline = null,
    bf16_ks4_f32: ?mtl.Pipeline = null,
    q8_ks4: ?mtl.Pipeline = null,
    q4_ks4: ?mtl.Pipeline = null,
    q4g64_ks4: ?mtl.Pipeline = null,
    q4g64_ks8: ?mtl.Pipeline = null,
    q4g64_gu_nax: ?mtl.Pipeline = null,
    q4g64_gu_nax_ks8: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) ?Bf16NaxPipes {
        if (!device.tensorUnits()) return null;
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
            .q8_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q8_nax_ks4", false) catch null,
            .q4_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4_nax_ks4", false) catch null,
            .q4g64_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks4", false) catch null,
            .q4g64_ks8 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks8", false) catch null,
            .q4g64_gu_nax = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks4_gu_swiglu", false) catch null,
            .q4g64_gu_nax_ks8 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks8_gu_swiglu", false) catch null,
        };
    }

    pub fn deinit(b: *Bf16NaxPipes) void {
        if (b.q4g64_gu_nax_ks8) |*p| p.deinit();
        if (b.q4g64_gu_nax) |*p| p.deinit();
        if (b.q4g64_ks8) |*p| p.deinit();
        if (b.q4g64_ks4) |*p| p.deinit();
        if (b.q4_ks4) |*p| p.deinit();
        if (b.q8_ks4) |*p| p.deinit();
        if (b.bf16_ks4_f32) |*p| p.deinit();
        if (b.bf16_ks4) |*p| p.deinit();
        b.gu_swiglu.deinit();
        b.gemm_f32.deinit();
        b.gemm_sn.deinit();
        b.gemm.deinit();
    }
};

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

    pub fn rows(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= mma_rows and a.K % 256 == 0 and a.N % 64 == 0) {
            const chunk: u32 = 16384;
            const ysize: usize = if (f32_out) 4 else 2;
            var c0: u32 = 0;
            while (c0 < a.N) : (c0 += chunk) {
                var sub = a;
                sub.N = @min(chunk, a.N - c0);
                const woff = @as(usize, c0) * sub.w_stride * 2;
                const zero: u32 = 0;
                e.setPipeline(k.slice_mma);
                bind(e, .{ x, w.at(woff), w.at(woff), part });
                e.setValue(sub, 4);
                e.setValue(zero, 5);
                e.dispatchGroups(mtl.Size.of(8, sub.N / 64, (sub.rows + 31) / 32), mtl.Size.of(128, 1, 1));
                e.barrier();
                e.setPipeline(if (f32_out) k.slice_out_f32 else k.slice_out_bf16);
                bind(e, .{ part, y.at(c0 * ysize) });
                e.setValue(sub, 2);
                e.setValue(zero, 3);
                e.dispatchThreads(mtl.Size.of(sub.N, sub.rows, 1), mtl.Size.of(64, 4, 1));
                e.barrier();
            }
            return;
        }
        bind(e, .{ x, w, y });
        e.setPipeline(if (f32_out) k.rows_f32[rowBlock(a.rows)] else k.rows_bf16[rowBlock(a.rows)]);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn addRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, delta: Ref, w: Ref, y: Ref, rows_n: u32, a: NormArgs) void {
        e.setPipeline(k.add_rms_norm);
        bind(e, .{ x, delta, w, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn quantQ8(k: *const Kernels, e: mtl.ComputeEncoder, src_bf16: Ref, dst_wq: Ref, dst_sc: Ref, N: u32, K: u32) void {
        e.setPipeline(k.q8_quant);
        bind(e, .{ src_bf16, dst_wq, dst_sc });
        e.setValue(QuantSetupArgs{ .n = N, .k = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 64, N, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn quantQ4(k: *const Kernels, e: mtl.ComputeEncoder, src_bf16: Ref, dst_wq: Ref, dst_sc: Ref, N: u32, K: u32) void {
        e.setPipeline(k.q4_quant);
        bind(e, .{ src_bf16, dst_wq, dst_sc });
        e.setValue(QuantSetupArgs{ .n = N, .k = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 32, N, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn canUseQ4g64Packed(k: *const Kernels, N: u32, K: u32) bool {
        if (k.bf16_nax) |nax| {
            return nax.q4g64_ks4 != null and nax.q4g64_gu_nax != null and N >= 64 and (N & 15) == 0 and (K & 255) == 0;
        }
        return false;
    }

    pub fn quantQ4g64(k: *const Kernels, e: mtl.ComputeEncoder, src_bf16: Ref, dst_wq: Ref, dst_sc: Ref, N: u32, K: u32) void {
        if (k.canUseQ4g64Packed(N, K)) {
            e.setPipeline(k.q4g64_quant_packed);
            bind(e, .{ src_bf16, dst_wq, dst_sc });
            e.setValue(QuantSetupArgs{ .n = N, .k = K }, 3);
            e.dispatchGroups(mtl.Size.of(K / 64, N / 16, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(k.q4g64_quant);
        bind(e, .{ src_bf16, dst_wq, dst_sc });
        e.setValue(QuantSetupArgs{ .n = N, .k = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 64, N, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn bf16RowProj(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: QuantArgs) void {
        if (f32_out and a.rows >= 1 and a.rows <= 64 and a.n >= 256 and (a.n & 15) == 0 and (a.k & 255) == 0) {
            if (k.bf16_nax) |nax| if (nax.bf16_ks4_f32) |ks4| {
                e.setPipeline(ks4);
                bind(e, .{ x, w, y });
                e.setValue(a, 3);
                e.dispatchGroups(mtl.Size.of(a.n / 16, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                return;
            };
        }
        const slot = quantRowSlot(a.rows);
        const use_ksplit = a.n <= 1536 and a.k >= 1024 and (a.k & 1023) == 0;
        const pipe = if (f32_out)
            (if (use_ksplit) k.bf16_ksplit_f32[slot] else k.bf16_gemv_f32[slot])
        else
            (if (use_ksplit) k.bf16_ksplit[slot] else k.bf16_gemv[slot]);
        e.setPipeline(pipe);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        const gx: u32 = if (use_ksplit) a.n else if (a.rows == 1) (a.n + 7) / 8 else (a.n + 3) / 4;
        e.dispatchGroups(mtl.Size.of(gx, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn bf16NaxGemm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: Bf16NaxArgs) void {
        const p = k.bf16_nax.?;
        const small_n = f32_out or a.n < 1024;
        const bn: u32 = if (small_n) 64 else 128;
        const tg_x: u32 = 128;
        e.setPipeline(if (f32_out) p.gemm_f32 else if (small_n) p.gemm_sn else p.gemm);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.n + bn - 1) / bn, (a.rows + 63) / 64, 1), mtl.Size.of(tg_x, 1, 1));
    }

    pub fn bf16NaxGuSwiglu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wg: Ref, wu: Ref, act: Ref, a: Bf16NaxArgs) void {
        e.setPipeline(k.bf16_nax.?.gu_swiglu);
        bind(e, .{ x, wg, wu, act });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.n + 127) / 128, (a.rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn q8Proj(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, sc: Ref, y: Ref, a: QuantArgs) void {
        if (a.rows >= 1 and a.rows <= 16 and a.n >= 2048 and (a.n & 31) == 0 and (a.k & 255) == 0) {
            if (k.bf16_nax) |nax| if (nax.q8_ks4) |ks4| {
                e.setPipeline(ks4);
                bind(e, .{ x, wq, sc, y });
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(a.n / 32, 1, 1), mtl.Size.of(128, 1, 1));
                return;
            };
        }
        const slot = quantRowSlot(a.rows);
        const use_ksplit = a.n <= 1536 and a.k >= 1024 and (a.k & 1023) == 0;
        e.setPipeline(if (use_ksplit) k.q8_ksplit[slot] else k.q8_gemv[slot]);
        bind(e, .{ x, wq, sc, y });
        e.setValue(a, 4);
        const gx: u32 = if (use_ksplit) a.n else if (a.rows == 1) (a.n + 7) / 8 else (a.n + 3) / 4;
        e.dispatchGroups(mtl.Size.of(gx, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4Proj(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, sc: Ref, y: Ref, a: QuantArgs) void {
        if (a.rows >= 1 and a.rows <= 16 and a.n >= 2048 and (a.n & 31) == 0 and (a.k & 255) == 0) {
            if (k.bf16_nax) |nax| if (nax.q4_ks4) |ks4| {
                e.setPipeline(ks4);
                bind(e, .{ x, wq, sc, y });
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(a.n / 32, 1, 1), mtl.Size.of(128, 1, 1));
                return;
            };
        }
        const slot = quantRowSlot(a.rows);
        const use_ksplit = a.n <= 1536 and a.k >= 1024 and (a.k & 1023) == 0;
        e.setPipeline(if (use_ksplit) k.q4_ksplit[slot] else k.q4_gemv[slot]);
        bind(e, .{ x, wq, sc, y });
        e.setValue(a, 4);
        const gx: u32 = if (use_ksplit) a.n else if (a.rows == 1) (a.n + 7) / 8 else (a.n + 3) / 4;
        e.dispatchGroups(mtl.Size.of(gx, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4g64Proj(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, sc: Ref, y: Ref, a: QuantArgs) void {
        // Tile-coalesced packed BN=16, K=32 NAX ks4/ks8: 0-ULP bit-exact across any R>=1!
        // ks8 (256 threads, 8 SGs) wins on kda.qkv (24576x4096), kda.o/mla.o (K>=8192), and small-N (N<=4096).
        if (a.rows >= 1 and k.canUseQ4g64Packed(a.n, a.k)) {
            const nax = k.bf16_nax.?;
            const use_ks8 = nax.q4g64_ks8 != null and (a.k & 511) == 0 and (a.k >= 8192 or a.n <= 4096 or (a.n >= 16384 and a.n <= 32768));
            e.setPipeline(if (use_ks8) nax.q4g64_ks8.? else nax.q4g64_ks4.?);
            bind(e, .{ x, wq, sc, y });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of(a.n / 16, (a.rows + 15) / 16, 1), mtl.Size.of(if (use_ks8) 256 else 128, 1, 1));
            return;
        }
        const slot = quantRowSlot(a.rows);
        const use_ksplit = a.n <= 1536 and a.k >= 1024 and (a.k & 1023) == 0;
        e.setPipeline(if (use_ksplit) k.q4g64_ksplit[slot] else k.q4g64_gemv[slot]);
        bind(e, .{ x, wq, sc, y });
        e.setValue(a, 4);
        const gx: u32 = if (use_ksplit) a.n else (a.n + 3) / 4;
        e.dispatchGroups(mtl.Size.of(gx, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q8GuSwiglu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wg: Ref, sg: Ref, wu: Ref, su: Ref, act: Ref, a: QuantArgs) void {
        e.setPipeline(k.q8_gu_swiglu[quantRowSlot(a.rows)]);
        bind(e, .{ x, wg, sg, wu, su, act });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4GuSwiglu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wg: Ref, sg: Ref, wu: Ref, su: Ref, act: Ref, a: QuantArgs) void {
        e.setPipeline(k.q4_gu_swiglu[quantRowSlot(a.rows)]);
        bind(e, .{ x, wg, sg, wu, su, act });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn q4g64GuSwiglu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wg: Ref, sg: Ref, wu: Ref, su: Ref, act: Ref, a: QuantArgs) void {
        if (a.rows >= 1 and k.canUseQ4g64Packed(a.n, a.k)) {
            const nax = k.bf16_nax.?;
            const use_ks8 = nax.q4g64_gu_nax_ks8 != null and (a.k & 511) == 0 and a.n <= 4096;
            e.setPipeline(if (use_ks8) nax.q4g64_gu_nax_ks8.? else nax.q4g64_gu_nax.?);
            bind(e, .{ x, wg, sg, wu, su, act });
            e.setValue(a, 6);
            e.dispatchGroups(mtl.Size.of(a.n / 16, (a.rows + 15) / 16, 1), mtl.Size.of(if (use_ks8) 256 else 128, 1, 1));
            return;
        }
        e.setPipeline(k.q4g64_gu_swiglu[quantRowSlot(a.rows)]);
        bind(e, .{ x, wg, sg, wu, su, act });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn interleaved(k: *const Kernels, e: mtl.ComputeEncoder, src: Ref, dst: Ref, N: u32, K: u32) void {
        e.setPipeline(k.interleave);
        bind(e, .{ src, dst });
        e.setValue([2]u32{ K, N }, 2);
        e.dispatchThreads(mtl.Size.of(K / 8, N, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn fp8Dequant(k: *const Kernels, e: mtl.ComputeEncoder, w: Ref, s: Ref, out: Ref, N: u32, K: u32) void {
        e.setPipeline(k.fp8_dequant);
        bind(e, .{ w, s, out });
        e.setValue(Fp8DequantArgs{ .rows = N, .cols = K, .scale_cols = (K + 127) / 128 }, 3);
        e.dispatchThreads(mtl.Size.of(K, N, 1), mtl.Size.of(16, 16, 1));
    }

    pub fn rmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows_n: u32, a: NormArgs) void {
        e.setPipeline(k.rms_norm);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn add(k: *const Kernels, e: mtl.ComputeEncoder, a_ref: Ref, b_ref: Ref, out: Ref, count: u32) void {
        e.setPipeline(k.add2);
        bind(e, .{ a_ref, b_ref, out });
        e.setValue(count / 4, 3);
        e.dispatchThreads(mtl.Size.of(count / 4, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn embedRows(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, table: Ref, out: Ref, rows_n: u32, D: u32) void {
        e.setPipeline(k.embed);
        bind(e, .{ ids, table, out });
        e.setValue(D, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, rows_n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn greedy(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, out: Ref, rows_n: u32, V: u32) void {
        e.setPipeline(k.argmax);
        bind(e, .{ logits, out });
        e.setValue(V, 2);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn swigluOp(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, up: Ref, out: Ref, count: u32, limit: f32) void {
        e.setPipeline(k.swiglu);
        bind(e, .{ gate, up, out });
        e.setValue(count, 3);
        e.setValue(limit, 4);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn kdaRound(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, nseg: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
        e.setPipeline(k.kda);
        bind(e, .{ proj, f, braw, g2, y, segs });
        e.setValue(s, 6);
        e.setValue(w, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.heads, nseg, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn kdaDecodeVsplit(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, nseg: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
        const vec_b = std.mem.alignForward(usize, @as(usize, rows_n) * a.heads * 128 * 4, 16);
        const lx_b = std.mem.alignForward(usize, @as(usize, rows_n) * 3 * a.heads * 128 * 2, 16);
        const to = Ref{ .buf = tmp_buf, .off = 0 };
        const la_tmp = Ref{ .buf = tmp_buf, .off = vec_b };
        const lk_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 2 };
        const lx_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 3 };
        const c_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 3 + lx_b };

        e.setPipeline(k.kda_vsplit2_scan);
        bind(e, .{ proj, f, braw, to, la_tmp, lk_tmp, lx_tmp, c_tmp, segs });
        e.setValue(s, 9);
        e.setValue(w, 10);
        e.setValue(a, 11);
        e.dispatchGroups(mtl.Size.of(a.heads, 8, nseg), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_dec_onorm);
        bind(e, .{ to, g2, y, la_tmp, lk_tmp, lx_tmp, c_tmp, segs });
        e.setValue(s, 8);
        e.setValue(w, 9);
        e.setValue(a, 10);
        e.setValue([2]u32{ rows_n, nseg }, 11);
        e.dispatchGroups(mtl.Size.of(a.heads, @max(rows_n, nseg), 1), mtl.Size.of(32, 1, 1));
    }

    pub fn kdaPrefill(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
        const vec_b = std.mem.alignForward(usize, @as(usize, rows_n) * a.heads * 128 * 4, 16);
        const tq = Ref{ .buf = tmp_buf, .off = 0 };
        const tk = Ref{ .buf = tmp_buf, .off = vec_b };
        const tv = Ref{ .buf = tmp_buf, .off = vec_b * 2 };
        const ta = Ref{ .buf = tmp_buf, .off = vec_b * 3 };
        const to = Ref{ .buf = tmp_buf, .off = vec_b * 4 };
        const tb = Ref{ .buf = tmp_buf, .off = vec_b * 5 };

        e.setPipeline(k.kda_prefill_prep);
        bind(e, .{ proj, f, braw, segs, tq, tk, tv, ta, tb });
        e.setValue(s, 9);
        e.setValue(w, 10);
        e.setValue(a, 11);
        e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_prefill_scan);
        bind(e, .{ tq, tk, tv, ta, tb, to, segs });
        e.setValue(s, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(4, a.heads, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_prefill_onorm);
        bind(e, .{ to, g2, proj, y, segs });
        e.setValue(s, 5);
        e.setValue(w, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn mlaCache(k: *const Kernels, e: mtl.ComputeEncoder, kv: Ref, w: Ref, rows_ref: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_cache);
        bind(e, .{ kv, w, rows_ref });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaRopeCache(k: *const Kernels, e: mtl.ComputeEncoder, rows_ref: Ref, angles: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_rope_cache);
        e.setBuffer(rows_ref.buf, rows_ref.off, 0);
        e.setValue(a, 1);
        e.setBuffer(angles.buf, angles.off, 2);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn mlaQlat(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_qlat);
        bind(e, .{ q, kvb, qlat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(2, a.heads, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaRopeQ(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, angles: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_rope_q);
        e.setBuffer(q.buf, q.off, 0);
        e.setValue(a, 1);
        e.setBuffer(angles.buf, angles.off, 2);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn mlaAttend(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, partial: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_attend);
        bind(e, .{ q, qlat, rows_ref, partial });
        e.setValue(a, 4);
        const fit: u32 = @intCast(@min(32, k.mla_attend.maxThreads() / 32));
        const groups = (a.heads + fit - 1) / fit;
        const per = (a.heads + groups - 1) / groups;
        e.dispatchGroups(mtl.Size.of(groups, mla_splits, a.rows), mtl.Size.of(32 * per, 1, 1));
    }

    pub fn mlaAttendNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_nax.?);
        bind(e, .{ q, qlat, rows_ref, olat });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn kdaChunkLayout(rows_n: u32, heads: u32) struct { args_base: KdaChunkArgs, total_bytes: usize } {
        const nc: u32 = (rows_n + 15) / 16;
        const r_pad: usize = @as(usize, nc) * 16;
        const f32_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 128 * 4, 16);
        const beta_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 4, 16);
        const m_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 16 * 16 * 4, 16);
        const emid_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 128 * 4, 16);
        // Buffers live across recur: Qhi, Klo, W, U, M, Emid (all FP32 for exact parity with k3_kda_prefill)
        const off_qhi: usize = 0;
        const off_klo: usize = off_qhi + f32_b;
        const off_w: usize = off_klo + f32_b;
        const off_u: usize = off_w + f32_b;
        const off_m: usize = off_u + f32_b;
        const off_emid: usize = off_m + m_b;
        // Buffers dead after WY: Khi, Vb, Beta -> O_all (f32: 1 * f32_b) safely aliases [off_khi, off_khi + f32_b)!
        const off_khi: usize = off_emid + emid_b;
        const off_vb: usize = off_khi + f32_b;
        const off_beta: usize = off_vb + f32_b;
        const off_o: usize = off_khi;
        const total = off_beta + beta_b;
        return .{
            .args_base = .{
                .heads = heads,
                .head0 = 0,
                .rows = rows_n,
                .nc = nc,
                .proj_stride = 0,
                .gate_stride = 0,
                .out_stride = 0,
                .lower_bound = 0,
                .eps = 0,
                .off_qhi = off_qhi,
                .off_khi = off_khi,
                .off_klo = off_klo,
                .off_vb = off_vb,
                .off_beta = off_beta,
                .off_w = off_w,
                .off_u = off_u,
                .off_m = off_m,
                .off_emid = off_emid,
                .off_o = off_o,
            },
            .total_bytes = total,
        };
    }

    pub fn kdaPrefillChunkNax(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
        const lay = kdaChunkLayout(rows_n, a.heads);
        var ca = lay.args_base;
        ca.head0 = a.head0;
        ca.proj_stride = a.proj_stride;
        ca.gate_stride = a.gate_stride;
        ca.out_stride = a.out_stride;
        ca.lower_bound = a.lower_bound;
        ca.eps = a.eps;
        const scr = Ref{ .buf = tmp_buf, .off = 0 };

        e.setPipeline(k.kda_chunk_prep.?);
        bind(e, .{ proj, f, braw, segs, scr });
        e.setValue(s, 5);
        e.setValue(w, 6);
        e.setValue(ca, 7);
        e.dispatchGroups(mtl.Size.of(a.heads, ca.nc, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_chunk_wy.?);
        bind(e, .{scr});
        e.setValue(ca, 1);
        e.dispatchGroups(mtl.Size.of(a.heads, (ca.nc + 3) / 4, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        e.setPipeline(k.kda_chunk_recur.?);
        bind(e, .{ scr, segs });
        e.setValue(s, 2);
        e.setValue(ca, 3);
        e.dispatchGroups(mtl.Size.of(8, a.heads, 1), mtl.Size.of(64, 1, 1));
        e.barrier();

        const to = Ref{ .buf = tmp_buf, .off = @intCast(ca.off_o) };
        e.setPipeline(k.kda_prefill_onorm);
        bind(e, .{ to, g2, proj, y, segs });
        e.setValue(s, 5);
        e.setValue(w, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn mlaAttendNaxV2(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, qpack: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_qpack_nax.?);
        bind(e, .{ q, qlat, qpack });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(k.mla_nax_v2.?);
        bind(e, .{ qpack, rows_ref, olat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaDecodeNaxV2(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, qpack: Ref, rows_ref: Ref, partial: Ref, olat: Ref, a: MlaArgs, n_splits: u32) void {
        e.setPipeline(k.mla_qpack_dec.?);
        bind(e, .{ q, qlat, qpack });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(k.mla_decode_nax_v2.?);
        bind(e, .{ qpack, rows_ref, partial });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows * ((a.heads + 31) / 32), n_splits, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(k.mla_merge_v2.?);
        bind(e, .{ partial, olat });
        e.setValue(a, 2);
        e.setValue(n_splits, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn sampleFull(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, seeds: Ref, positions: Ref, cfg: Ref, kcap: Ref, out: Ref, rows_n: u32, V: u32) void {
        e.setPipeline(k.sample_full.?);
        bind(e, .{ logits, seeds, positions, cfg, kcap, out, out });
        e.setValue(V, 7);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn mlaQlatNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_qlat_nax.?);
        bind(e, .{ q, kvb, qlat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 4), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaUvNax(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_uv_nax.?);
        bind(e, .{ olat, kvb, gate, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaUvNaxKs4(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_uv_nax_ks4.?);
        bind(e, .{ olat, kvb, gate, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 15) / 16, 4), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaDecodeNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, partial: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_decode_nax.?);
        bind(e, .{ q, qlat, rows_ref, partial });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.heads + 15) / 16, mla_splits, a.rows), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaMerge(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_merge);
        bind(e, .{ partial, rows_ref, olat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaGateExpand(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, expanded: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_gate_expand);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(expanded.buf, expanded.off, 1);
        e.setValue(a, 2);
        e.dispatchThreads(mtl.Size.of(a.heads * 128, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn mlaUv(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_uv);
        bind(e, .{ olat, kvb, gate, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(128 / 4, a.heads, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn routeLing(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, picks: Ref, weights: Ref, a: LingRouteArgs) void {
        e.setPipeline(k.ling_route);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(bias.buf, bias.off, 1);
        e.setValue(a, 2);
        e.setBuffer(picks.buf, picks.off, 3);
        e.setBuffer(weights.buf, weights.off, 4);
        e.dispatchGroups(mtl.Size.of(@intCast(a.rows), 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn bf16Moe(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, desc: Ref, picks: Ref, weights: Ref, act: Ref, shared: Ref, out: Ref, a: Bf16MoeArgs) void {
        const pairs = a.rows * a.top_k;
        e.setPipeline(k.bf16_moe_gu);
        bind(e, .{ x, desc, picks, act });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.inter + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(k.bf16_moe_down_combine);
        bind(e, .{ act, desc, picks, weights, shared, out });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.hidden + 3) / 4, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub const Exl3Scratch = struct {
        act: Ref,
        xrg: Ref,
        xru: Ref,
        sg: Ref,
        su: Ref,
        sd: Ref,
        buckets: Ref,
        bpairs: Ref,
        p2s: Ref,
        bcount: Ref,
    };

    pub fn exl3MoePrep(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        slab: mtl.Buffer,
        desc_g: Ref,
        desc_u: Ref,
        nax_cb: u8,
        picks: Ref,
        sc: Exl3Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        e.useResource(slab, mtl.ResourceUsage.read);
        const pairs = rows_n * top_k;
        const use_nax = k.nax != null and nax_cb != 0;
        const sorted = use_nax and rows_n >= 32;
        const fused = sorted and std.c.getenv("TF_LING_GU_FUSED") != null and k.nax.?.gu_fused != null;
        const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
        const args = Exl3Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
        const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };

        if (use_nax and rows_n > 1) {
            e.setPipeline(k.nax.?.bucket);
            bind(e, .{ picks, sc.buckets, sc.bpairs, sc.bcount, sc.p2s });
            e.setValue(nargs, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            // When !sorted (rows <= 16), exl3_rot_gu_in does not read bucket_pairs -> run concurrently!
            if (sorted) e.barrier();
        }
        if (!fused) {
            e.setPipeline(k.exl3_rot_gu_in);
            bind(e, .{ x, desc_g, desc_u, picks, sc.xrg, sc.xru });
            e.setValue(args, 6);
            e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 7);
            const rg_w: u32 = if (rows_n == 1) (hidden + 127) / 128 else (hidden + 511) / 512;
            e.dispatchGroups(mtl.Size.of(rg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
            e.barrier();
        }
    }

    pub fn exl3MoeBody(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        desc_g: Ref,
        desc_u: Ref,
        desc_d: Ref,
        nax_cb: u8,
        picks: Ref,
        weights: Ref,
        shared: Ref,
        out: Ref,
        sc: Exl3Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        const pairs = rows_n * top_k;
        const use_nax = k.nax != null and nax_cb != 0;
        const sorted = use_nax and rows_n >= 32;
        const fused = sorted and std.c.getenv("TF_LING_GU_FUSED") != null and k.nax.?.gu_fused != null;
        const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
        const args = Exl3Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
        const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };

        // 3. Gate + Up EXL3 matmul (runs concurrently with any caller-launched shared_down before the barrier!)
        const use_p64 = rows_n >= 3072 or (rows_n >= 1024 and num_experts <= 256);
        if (use_nax) {
            const cbi: usize = @as(usize, nax_cb - 1);
            const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
            if (fused) {
                e.setPipeline(k.nax.?.gu_fused.?[cbi][mi - 3]);
                bind(e, .{ x, desc_g, desc_u, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
                e.setValue(nargs, 8);
                const bmax: u32 = if (mi == 4) 64 else 32;
                e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, num_experts + pairs / bmax), 2), mtl.Size.of(128, 1, 1));
            } else if (mi == 4 and k.nax.?.gu_p64_8sg[cbi] != null and (hidden & 31) == 0) {
                e.setPipeline(k.nax.?.gu_p64_8sg[cbi].?);
                bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
                e.setValue(nargs, 10);
                e.dispatchGroups(mtl.Size.of((inter + 255) / 256, @min(pairs, num_experts + pairs / 64), 2), mtl.Size.of(256, 1, 1));
            } else if (mi == 3 and k.nax.?.gu_p32_k64[cbi] != null and (hidden & 63) == 0) {
                e.setPipeline(k.nax.?.gu_p32_k64[cbi].?);
                bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
                e.setValue(nargs, 10);
                e.dispatchGroups(mtl.Size.of((inter + 255) / 256, @min(pairs, num_experts + pairs / 32), 2), mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(k.nax.?.gu[cbi][mi]);
                bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
                e.setValue(nargs, 10);
                if (mi >= 3) {
                    const bmax: u32 = if (mi == 4) 64 else 32;
                    e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, num_experts + pairs / bmax), 2), mtl.Size.of(128, 1, 1));
                } else {
                    e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
                }
            }
        } else {
            e.setPipeline(k.exl3_gu_matmul);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.sg, sc.su });
            e.setValue(args, 7);
            e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        // 4. Gate/Up rotate_out + clamped SwiGLU + Down rotate_in
        e.setPipeline(k.exl3_swiglu_rot_in);
        bind(e, .{ sc.sg, sc.su, desc_g, desc_u, desc_d, picks, sc.act });
        e.setValue(args, 7);
        e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 8);
        const wg_w: u32 = if (rows_n == 1) (inter + 127) / 128 else (inter + 511) / 512;
        e.dispatchGroups(mtl.Size.of(wg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
        e.barrier();

        // 5. Down EXL3 matmul
        if (use_nax) {
            const cbi: usize = @as(usize, nax_cb - 1);
            const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
            if (mi == 4 and k.nax.?.dn_p64_8sg[cbi] != null and (inter & 31) == 0) {
                e.setPipeline(k.nax.?.dn_p64_8sg[cbi].?);
                bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
                e.setValue(nargs, 7);
                e.dispatchGroups(mtl.Size.of((hidden + 255) / 256, @min(pairs, num_experts + pairs / 64), 1), mtl.Size.of(256, 1, 1));
            } else if (mi == 3 and k.nax.?.dn_p32_k64[cbi] != null and (inter & 63) == 0) {
                e.setPipeline(k.nax.?.dn_p32_k64[cbi].?);
                bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
                e.setValue(nargs, 7);
                e.dispatchGroups(mtl.Size.of((hidden + 255) / 256, @min(pairs, num_experts + pairs / 32), 1), mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(k.nax.?.down[cbi][mi]);
                bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
                e.setValue(nargs, 7);
                if (mi >= 3) {
                    const bmax: u32 = if (mi == 4) 64 else 32;
                    e.dispatchGroups(mtl.Size.of((hidden + 127) / 128, @min(pairs, num_experts + pairs / bmax), 1), mtl.Size.of(128, 1, 1));
                } else {
                    e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
                }
            }
        } else {
            e.setPipeline(k.exl3_down_matmul);
            bind(e, .{ sc.act, desc_d, picks, sc.sd });
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();

        // 6. Down rotate_out + FP32 weighted sum + ungated shared expert add
        e.setPipeline(k.exl3_rot_out_combine);
        bind(e, .{ sc.sd, desc_d, picks, weights, shared, out });
        e.setValue(args, 6);
        e.setBuffer(sc.p2s.buf, sc.p2s.off, 7);
        e.dispatchGroups(mtl.Size.of(hidden / 128, rows_n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn exl3Moe(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        slab: mtl.Buffer,
        desc_g: Ref,
        desc_u: Ref,
        desc_d: Ref,
        nax_cb: u8,
        picks: Ref,
        weights: Ref,
        shared: Ref,
        out: Ref,
        sc: Exl3Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        k.exl3MoePrep(e, x, slab, desc_g, desc_u, nax_cb, picks, sc, rows_n, hidden, inter, num_experts, top_k, has_shared, limit);
        k.exl3MoeBody(e, x, desc_g, desc_u, desc_d, nax_cb, picks, weights, shared, out, sc, rows_n, hidden, inter, num_experts, top_k, has_shared, limit);
    }
};

fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}
