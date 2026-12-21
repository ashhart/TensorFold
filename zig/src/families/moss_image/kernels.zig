//! MOSS-Image's Metal pipelines: core_qwen_vision's bf16 and fp32-sum projections, then its own source.
const std = @import("std");
const mtl = @import("metal");
const sys = @import("sys");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");
pub const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

/// The transformer, encoder and decoder share this load-time capability gate.
pub fn available(device: mtl.Device) bool {
    return device.tensorUnits();
}

/// Each pipeline by its function: the tower's four bf16 projections, the two fp32-sum ones, then this family's.
pub const names = [_][]const u8{
    "qwv_gemm_bf16_nt_00",
    "qwv_gemm_bf16_nt_01",
    "qwv_gemm_bf16_nt_10",
    "qwv_gemm_bf16_nt_11",
    "custom_kernel_tf_gemm_splitk_nax_bf16_n_t_n_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float",
    "custom_kernel_tf_gemm_splitk_nax_bf16_n_t_t_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float",
    "mi_norm",
    "mi_qk",
    "mi_situ",
    "mi_gate_add",
    "mi_bias",
    "mi_attention_00",
    "mi_attention_01",
    "mi_attention_11",
    "mi_situ_v4",
    "mi_gate_add_norm",
    "mi_lora_a",
    "mi_lora_b",
    "mi_round_f32_bf16",
    "mi_f32_to_bf16",
    "mi_cfg_euler",
    "mi_cfg_dpmpp2m",
    "mi_sub_bf16_v4",
    "mi_add_bf16_v4",
    "mi_rel_l1_part",
    "mi_copy_bf16_v4",
    "me_norm",
    "me_head",
    "me_attention",
    "me_gate",
    "me_silu_mul",
    "me_conv",
    "me_gdn_prep",
    "me_gdn",
    "me_gated_norm",
};
const tower_count = 6;
const sums = 4;
const attention_first = 11;

pub const Kernels = struct {
    tower: mtl.Library,
    own: mtl.Library,
    p: [names.len]mtl.Pipeline,
    nax_gemm: ?mtl.Pipeline = null,
    flash_attn: ?mtl.Pipeline = null,
    gemm_mode: u8 = 3, // 3 = hybrid optimal (mi_nax_gemm for N<=4096, qwv_gemm for N>4096)
    fast_attn: bool = true,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Kernels {
        const src = try frags.source(device, gpa, sources.core_qwen_vision);
        defer gpa.free(src);
        var k: Kernels = undefined;
        k.nax_gemm = null;
        k.flash_attn = null;
        k.gemm_mode = 3;
        k.fast_attn = true;
        if (sys.environment.rawText("TF_MI_GEMM")) |v| {
            if (std.mem.eql(u8, v, "0")) k.gemm_mode = 0 else if (std.mem.eql(u8, v, "1")) k.gemm_mode = 1;
        }
        if (sys.environment.rawText("TF_MI_FAST_ATTN")) |v| {
            if (std.mem.eql(u8, v, "0")) k.fast_attn = false;
        }
        k.tower = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        errdefer k.tower.deinit();
        const own = try frags.source(device, gpa, sources.moss_image);
        defer gpa.free(own);
        k.own = try mtl.Library.fromSource(device, own, mtl.CompileOptions.mlx());
        errdefer k.own.deinit();
        var made: usize = 0;
        errdefer for (k.p[0..made]) |p| p.deinit();
        for (names, 0..) |name, i| {
            k.p[i] = try mtl.Pipeline.init(device, if (i < tower_count) k.tower else k.own, name, false);
            made += 1;
        }
        k.nax_gemm = mtl.Pipeline.init(device, k.own, "mi_nax_gemm", false) catch null;
        k.flash_attn = mtl.Pipeline.init(device, k.own, "mi_flash_attn_nax", false) catch null;
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.flash_attn) |p| p.deinit();
        if (k.nax_gemm) |p| p.deinit();
        for (k.p) |p| p.deinit();
        k.own.deinit();
        k.tower.deinit();
    }

    pub fn get(k: *const Kernels, comptime name: []const u8) mtl.Pipeline {
        inline for (names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return k.p[i];
        @compileError("no pipeline " ++ name);
    }

    /// y [M, N] = x [M, K] w^T in bf16 with fp32 sums, selecting the fastest NAX kernel by shape.
    pub fn linear(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, M: usize, N: usize, K: usize) void {
        const use_m4 = (k.gemm_mode == 1) or (k.gemm_mode == 3 and N <= 4096 and M >= 64);
        if (use_m4) {
            if (k.nax_gemm) |pipe| {
                naxGemm(e, pipe, x, w, y, M, N, K, N);
                return;
            }
        }
        const tn = (N + 127) / 128;
        const tm = (M + 63) / 64;
        e.setPipeline(k.p[@as(usize, @intFromBool(M % 64 == 0)) * 2 + @intFromBool(N % 128 == 0)]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        var p: [16]i32 = @splat(0);
        const vals = [_]usize{ M, N, K, K, K, N, tn, tm, 2, K / 256 };
        for (vals, 0..) |v, i| p[i] = @intCast(v);
        e.setBytes(std.mem.asBytes(&p), 2);
        e.setBuffer(y.buf, y.off, 3);
        e.dispatchThreads(mtl.Size.of(tn * 4 * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
    }

    /// Vectorized bf16 copy inside the compute encoder (count elements, must be multiple of 4).
    pub fn copyBf16(k: *const Kernels, e: mtl.ComputeEncoder, src: Ref, dst: Ref, count: usize) void {
        copyBf16Pipe(e, k.get("mi_copy_bf16_v4"), src, dst, count);
    }

    /// dst = a - b in bf16 (count elements, multiple of 4).
    pub fn subBf16(k: *const Kernels, e: mtl.ComputeEncoder, a: Ref, b: Ref, dst: Ref, count: usize) void {
        subBf16Pipe(e, k.get("mi_sub_bf16_v4"), a, b, dst, count);
    }

    /// x += res in bf16 (count elements, multiple of 4).
    pub fn addBf16(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, res: Ref, count: usize) void {
        addBf16Pipe(e, k.get("mi_add_bf16_v4"), x, res, count);
    }

    /// Partial L1 reduction for TeaCache: writes `groups * 2` f32 values into `out`.
    pub fn relL1Part(k: *const Kernels, e: mtl.ComputeEncoder, curr: Ref, prev: Ref, out: Ref, count: usize, groups: usize) void {
        relL1PartPipe(e, k.get("mi_rel_l1_part"), curr, prev, out, count, groups);
    }

    /// Vectorized f32 -> bf16 latent cast on GPU (count elements, must be multiple of 4).
    pub fn f32ToBf16(k: *const Kernels, e: mtl.ComputeEncoder, src: Ref, dst: Ref, count: usize) void {
        f32ToBf16Pipe(e, k.get("mi_f32_to_bf16"), src, dst, count);
    }

    /// GPU-resident CFG + Euler update on f32 latents.
    pub fn cfgEuler(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, cond: Ref, uncond: Ref, preview_x: Ref, count: usize, guidance: f32, dt: f32, sigma_next: f32, write_preview: bool) void {
        cfgEulerPipe(e, k.get("mi_cfg_euler"), x, cond, uncond, preview_x, count, guidance, dt, sigma_next, write_preview);
    }

    /// GPU-resident CFG + 2nd-order FlowMatch DPM++ 2M update on f32 latents.
    pub fn cfgDpm2m(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, cond: Ref, uncond: Ref, prev_v: Ref, preview_x: Ref, count: usize, guidance: f32, dt: f32, c_curr: f32, c_prev: f32, sigma_next: f32, has_prev: bool, write_preview: bool) void {
        cfgDpm2mPipe(e, k.get("mi_cfg_dpmpp2m"), x, cond, uncond, prev_v, preview_x, count, guidance, dt, c_curr, c_prev, sigma_next, has_prev, write_preview);
    }

    /// sum [M, N] fp32 = x [M, K] w^T (one split-K part, N % 64 = 0); caller applies bias or LoRA and rounds once.
    pub fn linearSums(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, sum: Ref, M: usize, N: usize, K: usize) void {
        std.debug.assert(N % 64 == 0);
        const tn = N / 64;
        const tm = (M + 63) / 64;
        const swz: u6 = if (tm <= 3) 0 else 1;
        e.setPipeline(k.p[sums + @as(usize, @intFromBool(M % 64 == 0))]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        var p: [16]i32 = @splat(0);
        const vals = [_]usize{ M, N, K, K, K, N, tn, tm, 1, M * N, K, swz, 0, 0 };
        for (vals, 0..) |v, i| p[i] = @intCast(v);
        e.setBytes(std.mem.asBytes(&p), 2);
        e.setBuffer(sum.buf, sum.off, 3);
        const tiles = (tn << swz) * ((tm + (@as(usize, 1) << swz) - 1) >> swz);
        e.dispatchThreads(mtl.Size.of(tiles * 32, 2, 2), mtl.Size.of(32, 2, 2));
    }

    /// y [M, N] = bf16(x w^T + b): one split-K part's fp32 sums into `sum`, the bias, one rounding (N % 64 = 0).
    pub fn linearBias(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, b: Ref, sum: Ref, y: Ref, M: usize, N: usize, K: usize) void {
        k.linearSums(e, x, w, sum, M, N, K);
        bias(e, k.get("mi_bias"), sum, b, y, M, N);
    }

    /// low [rows, rank] fp32 (+)= x [rows, K] bf16 . a [rank, K]^T bf16.
    pub fn loraA(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, a: Ref, low: Ref, rows: usize, rank: usize, K: usize, add: bool) void {
        loraAPipe(e, k.get("mi_lora_a"), x, a, low, rows, rank, K, add);
    }

    /// sums [rows, n] fp32 += scale * low [rows, rank] fp32 . b [n, rank]^T fp32.
    pub fn loraB(k: *const Kernels, e: mtl.ComputeEncoder, low: Ref, b: Ref, sum: Ref, rows: usize, n: usize, rank: usize, scale: f32) void {
        loraBPipe(e, k.get("mi_lora_b"), low, b, sum, rows, n, rank, scale);
    }

    /// y [rows, width] bf16 = bf16(sum [rows, width] fp32), rounded once.
    pub fn roundBf16(k: *const Kernels, e: mtl.ComputeEncoder, sum: Ref, y: Ref, rows: usize, width: usize) void {
        roundBf16Pipe(e, k.get("mi_round_f32_bf16"), sum, y, rows, width);
    }

    /// o = softmax(q k^T / sqrt(128)) v, every row to every row: q, k, v [count, L, 128], o rows [L, count * 128].
    pub fn attention(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kb: Ref, vb: Ref, o: Ref, L: usize, count: usize) void {
        if (k.fast_attn and L >= 64) {
            if (k.flash_attn) |pipe| {
                flashAttend(e, pipe, q, kb, vb, o, L, count);
                return;
            }
        }
        attend(e, k.p[attention_first + attentionForm(L)], q, kb, vb, o, L, count);
    }

    /// One kernel's buffers in order, then its parameters at the next index.
    pub fn bind(e: mtl.ComputeEncoder, p: mtl.Pipeline, refs: []const Ref, params: anytype) void {
        e.setPipeline(p);
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(params, refs.len);
    }
};

/// mi_nax_gemm `p`: Metal 4 tensor matmul2d y [M, N] = x [M, K] w^T with output stride `ldy`.
pub fn naxGemm(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, w: Ref, y: Ref, M: usize, N: usize, K: usize, ldy: usize) void {
    const params = extern struct { rows: u32, n: u32, k: u32, ldy: u32 }{ .rows = @intCast(M), .n = @intCast(N), .k = @intCast(K), .ldy = @intCast(ldy) };
    Kernels.bind(e, p, &.{ x, w, y }, params);
    e.dispatchGroups(mtl.Size.of((N + 127) / 128, (M + 63) / 64, 1), mtl.Size.of(128, 1, 1));
}

/// mi_flash_attn_nax `p`: TG-staged FlashAttention over `count` heads of L rows (D = 128).
pub fn flashAttend(e: mtl.ComputeEncoder, p: mtl.Pipeline, q: Ref, kb: Ref, vb: Ref, o: Ref, L: usize, count: usize) void {
    const params = extern struct { L: u32, heads: u32, scale2: f32, pad0: u32 }{ .L = @intCast(L), .heads = @intCast(count), .scale2 = (1.0 / @sqrt(@as(f32, 128.0))) * 1.44269504089, .pad0 = 0 };
    Kernels.bind(e, p, &.{ q, kb, vb, o }, params);
    e.dispatchGroups(mtl.Size.of((L + 63) / 64, count, 1), mtl.Size.of(128, 1, 1));
}

/// mi_copy_bf16_v4 `p`: copy `count` bf16 elements (`count % 4 == 0`).
pub fn copyBf16Pipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, src: Ref, dst: Ref, count: usize) void {
    const count4: u32 = @intCast(count / 4);
    Kernels.bind(e, p, &.{ src, dst }, count4);
    e.dispatchGroups(mtl.Size.of((count4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_sub_bf16_v4 `p`: dst = bf16(a - b) over `count` elements (`count % 4 == 0`).
pub fn subBf16Pipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, a: Ref, b: Ref, dst: Ref, count: usize) void {
    const count4: u32 = @intCast(count / 4);
    Kernels.bind(e, p, &.{ a, b, dst }, count4);
    e.dispatchGroups(mtl.Size.of((count4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_add_bf16_v4 `p`: x = bf16(x + res) in place over `count` elements (`count % 4 == 0`).
pub fn addBf16Pipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, res: Ref, count: usize) void {
    const count4: u32 = @intCast(count / 4);
    Kernels.bind(e, p, &.{ x, res }, count4);
    e.dispatchGroups(mtl.Size.of((count4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_rel_l1_part `p`: per-group |curr - prev| and |prev| partial L1 sums into `out` (`groups * 2` f32).
pub fn relL1PartPipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, curr: Ref, prev: Ref, out: Ref, count: usize, groups: usize) void {
    const count4: u32 = @intCast(count / 4);
    Kernels.bind(e, p, &.{ curr, prev, out }, count4);
    e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_f32_to_bf16 `p`: vectorized f32 -> bf16 cast over `count` elements (`count % 4 == 0`).
pub fn f32ToBf16Pipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, src: Ref, dst: Ref, count: usize) void {
    const count4: u32 = @intCast(count / 4);
    Kernels.bind(e, p, &.{ src, dst }, count4);
    e.dispatchGroups(mtl.Size.of((count4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_cfg_euler `p`: CFG + Euler latent update with optional clean preview write.
pub fn cfgEulerPipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, cond: Ref, uncond: Ref, preview_x: Ref, count: usize, guidance: f32, dt: f32, sigma_next: f32, write_preview: bool) void {
    const params = extern struct { count: u32, write_preview: u32, guidance: f32, dt: f32, sigma_next: f32 }{ .count = @intCast(count), .write_preview = @intFromBool(write_preview), .guidance = guidance, .dt = dt, .sigma_next = sigma_next };
    Kernels.bind(e, p, &.{ x, cond, uncond, preview_x }, params);
    e.dispatchGroups(mtl.Size.of((count + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_cfg_dpmpp2m `p`: CFG + 2nd-order FlowMatch DPM++ 2M latent update with optional clean preview.
pub fn cfgDpm2mPipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, cond: Ref, uncond: Ref, prev_v: Ref, preview_x: Ref, count: usize, guidance: f32, dt: f32, c_curr: f32, c_prev: f32, sigma_next: f32, has_prev: bool, write_preview: bool) void {
    const params = extern struct { count: u32, write_preview: u32, has_prev: u32, guidance: f32, dt: f32, c_curr: f32, c_prev: f32, sigma_next: f32 }{ .count = @intCast(count), .write_preview = @intFromBool(write_preview), .has_prev = @intFromBool(has_prev), .guidance = guidance, .dt = dt, .c_curr = c_curr, .c_prev = c_prev, .sigma_next = sigma_next };
    Kernels.bind(e, p, &.{ x, cond, uncond, prev_v, preview_x }, params);
    e.dispatchGroups(mtl.Size.of((count + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

/// mi_lora_a `p`: low [rows, rank] fp32 (+)= x [rows, K] bf16 . a [rank, K]^T bf16.
pub fn loraAPipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, a: Ref, low: Ref, rows: usize, rank: usize, K: usize, add: bool) void {
    const params = extern struct { rows: u32, rank: u32, k: u32, add: u32 }{ .rows = @intCast(rows), .rank = @intCast(rank), .k = @intCast(K), .add = @intFromBool(add) };
    Kernels.bind(e, p, &.{ x, a, low }, params);
    e.dispatchGroups(mtl.Size.of(rows, (rank + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

/// mi_lora_b `p`: sums [rows, n] fp32 += scale * low [rows, rank] fp32 . b [n, rank]^T fp32.
pub fn loraBPipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, low: Ref, b: Ref, sum: Ref, rows: usize, n: usize, rank: usize, scale: f32) void {
    const params = extern struct { rows: u32, n: u32, rank: u32, scale: f32 }{ .rows = @intCast(rows), .n = @intCast(n), .rank = @intCast(rank), .scale = scale };
    Kernels.bind(e, p, &.{ low, b, sum }, params);
    e.dispatchThreads(mtl.Size.of(n, rows, 1), mtl.Size.of(256, 1, 1));
}

/// mi_round_f32_bf16 `p`: y [rows, width] bf16 = bf16(sum [rows, width] fp32).
pub fn roundBf16Pipe(e: mtl.ComputeEncoder, p: mtl.Pipeline, sum: Ref, y: Ref, rows: usize, width: usize) void {
    Kernels.bind(e, p, &.{ sum, y }, @as(u32, @intCast(width)));
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}

/// The attention form for L rows: 0 for L % 32 > 0, 1 for 32-aligned, 2 for 64-aligned (its query blocks whole too).
pub fn attentionForm(L: usize) usize {
    return if (L % 64 == 0) 2 else @intFromBool(L % 32 == 0);
}

/// mi_attention_* `p` (the form for L) over `count` heads of L rows.
pub fn attend(e: mtl.ComputeEncoder, p: mtl.Pipeline, q: Ref, kb: Ref, vb: Ref, o: Ref, L: usize, count: usize) void {
    const nq = (L + 63) / 64;
    const nk = (L + 31) / 32;
    e.setPipeline(p);
    for ([_]Ref{ q, kb, vb }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    const d = 128;
    const vals = [_]usize{ 1, count, L, L, 1, nq, nk, L / 64, L / 32, L % 64, L % 32, 0, 0, L * d, d, 0, L * d, d, 0, L * d, d, 0, d, count * d };
    var params: [32]i32 = @splat(0);
    for (vals, 0..) |v, i| params[i] = @intCast(v);
    e.setBytes(std.mem.asBytes(&params), 3);
    var f: [16]f32 = @splat(0);
    f[0] = 1.0 / @sqrt(@as(f32, d));
    e.setBytes(std.mem.asBytes(&f), 4);
    e.setBuffer(o.buf, o.off, 5);
    e.dispatchThreads(mtl.Size.of(nq * 32, count * 4, 1), mtl.Size.of(32, 4, 1));
}

/// y = mi_norm of x's `rows` rows of `width` with weight w, then by s and b when `modulated`; a threadgroup a row.
pub fn norm(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, w: Ref, s: Ref, b: Ref, y: Ref, rows: usize, width: usize, eps: f32, modulated: bool) void {
    const params = extern struct { width: u32, eps: f32, modulated: u32 }{ .width = @intCast(width), .eps = eps, .modulated = @intFromBool(modulated) };
    Kernels.bind(e, p, &.{ x, w, s, b, y }, params);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// q, k, v rows `stride` apart to normed, rotated heads [count, rows, 128] in q, k and v (copied).
pub fn heads(e: mtl.ComputeEncoder, p: mtl.Pipeline, qr: Ref, kr: Ref, vr: Ref, nq: Ref, nk: Ref, cos: Ref, sin: Ref, q: Ref, k: Ref, v: Ref, rows: usize, count: usize, stride: usize, eps: f32) void {
    const params = extern struct { rows: u32, heads: u32, stride: u32, eps: f32 }{ .rows = @intCast(rows), .heads = @intCast(count), .stride = @intCast(stride), .eps = eps };
    Kernels.bind(e, p, &.{ qr, kr, vr, nq, nk, cos, sin, q, k, v }, params);
    e.dispatchGroups(mtl.Size.of(rows, (count + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

/// o [rows, width] = situ(h, g) of rows `stride` apart.
pub fn situ(e: mtl.ComputeEncoder, p: mtl.Pipeline, h: Ref, g: Ref, o: Ref, rows: usize, width: usize, stride: usize) void {
    Kernels.bind(e, p, &.{ h, g, o }, [2]u32{ @intCast(width), @intCast(stride) });
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Vectorized bfloat4 situ for width % 4 == 0 and stride % 4 == 0; bit-exact to situ.
pub fn situV4(e: mtl.ComputeEncoder, p: mtl.Pipeline, h: Ref, g: Ref, o: Ref, rows: usize, width: usize, stride: usize) void {
    Kernels.bind(e, p, &.{ h, g, o }, [2]u32{ @intCast(width), @intCast(stride) });
    e.dispatchThreads(mtl.Size.of(width / 4, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Fused x += g * y followed by modulated RMSNorm into xn (width == 3072); bit-exact to gateAdd + norm.
pub fn gateAddNorm(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, y: Ref, g: Ref, w: Ref, s: Ref, b: Ref, xn: Ref, rows: usize, width: usize, eps: f32, modulated: bool) void {
    const params = extern struct { width: u32, eps: f32, modulated: u32 }{ .width = @intCast(width), .eps = eps, .modulated = @intFromBool(modulated) };
    Kernels.bind(e, p, &.{ x, y, g, w, s, b, xn }, params);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// x [rows, width] += y gated by the vector g, in place.
pub fn gateAdd(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, y: Ref, g: Ref, rows: usize, width: usize) void {
    Kernels.bind(e, p, &.{ x, y, g }, @as(u32, @intCast(width)));
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}

/// y [rows, width] = bf16(c + b): fp32 sums and a bias vector, rounded once.
pub fn bias(e: mtl.ComputeEncoder, p: mtl.Pipeline, c: Ref, b: Ref, y: Ref, rows: usize, width: usize) void {
    Kernels.bind(e, p, &.{ c, b, y }, @as(u32, @intCast(width)));
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}

/// y = Qwen3.5's zero-centered RMSNorm of `rows` rows of `width` (rows `in_stride` and `out_stride` apart).
pub fn encoderNorm(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, w: Ref, y: Ref, rows: usize, width: usize, in_stride: usize, out_stride: usize, eps: f32) void {
    const params = extern struct { width: u32, in_stride: u32, out_stride: u32, eps: f32 }{ .width = @intCast(width), .in_stride = @intCast(in_stride), .out_stride = @intCast(out_stride), .eps = eps };
    Kernels.bind(e, p, &.{ x, w, y }, params);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// 256-wide heads to [count, rows, 256]: normed and turned by cs, sn [rows, 32] when `normed`, else copied.
pub fn encoderHeads(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, w: Ref, cs: Ref, sn: Ref, y: Ref, rows: usize, count: usize, in_stride: usize, head_stride: usize, eps: f32, normed: bool) void {
    const params = extern struct { rows: u32, heads: u32, in_stride: u32, head_stride: u32, eps: f32, normed: u32 }{ .rows = @intCast(rows), .heads = @intCast(count), .in_stride = @intCast(in_stride), .head_stride = @intCast(head_stride), .eps = eps, .normed = @intFromBool(normed) };
    Kernels.bind(e, p, &.{ x, w, cs, sn, y }, params);
    e.dispatchGroups(mtl.Size.of(rows, (count + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

/// o [rows, count * 256] = causal attention of q [count, rows, 256] over k, v [kv_count, rows, 256].
pub fn encoderAttention(e: mtl.ComputeEncoder, p: mtl.Pipeline, q: Ref, k: Ref, v: Ref, o: Ref, rows: usize, count: usize, kv_count: usize, scale: f32) void {
    const params = extern struct { rows: u32, heads: u32, kv_heads: u32, scale: f32 }{ .rows = @intCast(rows), .heads = @intCast(count), .kv_heads = @intCast(kv_count), .scale = scale };
    Kernels.bind(e, p, &.{ q, k, v, o }, params);
    e.dispatchGroups(mtl.Size.of(rows, count, 1), mtl.Size.of(256, 1, 1));
}

/// One of the elementwise steps (me_gate, me_silu_mul, me_conv) over `rows` rows of `width`.
pub fn encoderRows(e: mtl.ComputeEncoder, p: mtl.Pipeline, a: Ref, b: Ref, y: Ref, rows: usize, width: usize) void {
    Kernels.bind(e, p, &.{ a, b, y }, @as(u32, @intCast(width)));
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}

/// The DeltaNet's geometry for me_gdn_prep and me_gdn.
pub const Gdn = extern struct { rows: u32, kheads: u32, vheads: u32, mix_stride: u32, scale: f32 };

/// qn, kn [rows, kheads, 128] and g, beta [rows, vheads] in fp32 from the conv's rows and the a, b projections.
pub fn encoderGdnPrep(e: mtl.ComputeEncoder, p: mtl.Pipeline, mix: Ref, a: Ref, b: Ref, a_log: Ref, dt_bias: Ref, qn: Ref, kn: Ref, g: Ref, beta: Ref, params: Gdn) void {
    Kernels.bind(e, p, &.{ mix, a, b, a_log, dt_bias, qn, kn, g, beta }, params);
    e.dispatchGroups(mtl.Size.of(params.rows, (params.kheads + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

/// The gated delta rule's out [rows, vheads, 128] bf16: a threadgroup a value head.
pub fn encoderGdn(e: mtl.ComputeEncoder, p: mtl.Pipeline, qn: Ref, kn: Ref, mix: Ref, g: Ref, beta: Ref, out: Ref, params: Gdn) void {
    Kernels.bind(e, p, &.{ qn, kn, mix, g, beta, out }, params);
    e.dispatchGroups(mtl.Size.of(params.vheads, 1, 1), mtl.Size.of(128, 1, 1));
}

/// y [rows, width] = the gated norm of x by its 128-wide heads with gate z and weight w.
pub fn encoderGatedNorm(e: mtl.ComputeEncoder, p: mtl.Pipeline, x: Ref, z: Ref, w: Ref, y: Ref, rows: usize, width: usize, eps: f32) void {
    const params = extern struct { width: u32, in_stride: u32, out_stride: u32, eps: f32 }{ .width = @intCast(width), .in_stride = @intCast(width), .out_stride = @intCast(width), .eps = eps };
    Kernels.bind(e, p, &.{ x, z, w, y }, params);
    e.dispatchGroups(mtl.Size.of(rows, (width / 128 + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

test "every MOSS-Image pipeline compiles and loads on this GPU" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var k = try Kernels.load(std.testing.allocator, device);
    k.deinit();
}
