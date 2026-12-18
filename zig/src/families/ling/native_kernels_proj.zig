//! Dense, quantized, norm, and elementwise dispatch helpers for Ling native kernels.
const mtl = @import("metal");
const nk = @import("native_kernels.zig");

const Kernels = nk.Kernels;
const Ref = nk.Ref;
const RowsArgs = nk.RowsArgs;
const NormArgs = nk.NormArgs;
const QuantSetupArgs = nk.QuantSetupArgs;
const QuantArgs = nk.QuantArgs;
const Bf16NaxArgs = nk.Bf16NaxArgs;
const Fp8DequantArgs = nk.Fp8DequantArgs;
const mma_rows = nk.mma_rows;
const rowBlock = nk.rowBlock;
const quantRowSlot = nk.quantRowSlot;
const bind = nk.bind;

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
    // Tile-coalesced packed BN=16, K=32 NAX ks4/ks8; ks8 wins on kda.qkv, kda.o/mla.o (K>=8192), and N<=4096.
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
