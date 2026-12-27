//! Runtime-compiled Metal kernel handles and row-invariant dispatch wrappers for lossless Ling.
const std = @import("std");
const mtl = @import("metal");
const types = @import("native_kernels_types.zig");
const init_mod = @import("native_kernels_init.zig");
const exl3_mod = @import("native_exl3.zig");
const fitq2_exec = @import("native_fitq2_exec.zig");

pub const Ref = types.Ref;
pub const addr = types.addr;
pub const RowsArgs = types.RowsArgs;
pub const NormArgs = types.NormArgs;
pub const ProjArgs = types.ProjArgs;
pub const Bf16NaxArgs = types.Bf16NaxArgs;
pub const KdaArgs = types.KdaArgs;
pub const KdaSeg = types.KdaSeg;
pub const KdaState = types.KdaState;
pub const KdaWeights = types.KdaWeights;
pub const BikdaWeights = types.BikdaWeights;
pub const Llada3ShortlistArgs = types.Llada3ShortlistArgs;
pub const MlaRow = types.MlaRow;
pub const MlaArgs = types.MlaArgs;
pub const CsaSeg = types.CsaSeg;
pub const CsaArgs = types.CsaArgs;
pub const Fp8ExpertDesc = types.Fp8ExpertDesc;
pub const Fp8MoeArgs = types.Fp8MoeArgs;
pub const Fp8Tile = types.Fp8Tile;
pub const LingRouteArgs = types.LingRouteArgs;
pub const VocabMaskArgs = types.VocabMaskArgs;
pub const Fp8DequantArgs = types.Fp8DequantArgs;
pub const Bf16ExpertDesc = types.Bf16ExpertDesc;
pub const Bf16MoeArgs = types.Bf16MoeArgs;
pub const Bf16NaxPipes = init_mod.Bf16NaxPipes;

pub const seg_commit = types.seg_commit;
pub const mla_splits = types.mla_splits;
pub const partFloats = types.partFloats;
pub const validRdmaSplit = types.validRdmaSplit;
pub const validWorkerRange = types.validWorkerRange;
pub const validFp8MoeArgs = types.validFp8MoeArgs;
pub const validBf16NaxMoeArgs = types.validBf16NaxMoeArgs;

/// Whether Metal 4 NAX kernels are requested via `TF_METAL4` (defaults to `device.tensorUnits()`).
pub fn wantMetal4(device: mtl.Device) !bool {
    return @import("sys").environment.read(bool, "TF_METAL4", device.tensorUnits());
}

pub const Kernels = struct {
    rows_bf16: [4]mtl.Pipeline,
    rows_f32: [4]mtl.Pipeline,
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
    bikda: mtl.Pipeline,
    llada3_shortlist: mtl.Pipeline,
    mla_cache: mtl.Pipeline,
    mla_qlat: mtl.Pipeline,
    mla_attend: mtl.Pipeline,
    mla_merge: mtl.Pipeline,
    mla_uv: mtl.Pipeline,
    mla_rope_cache: mtl.Pipeline,
    mla_rope_q: mtl.Pipeline,
    mla_gate_expand: mtl.Pipeline,
    ling_route: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    mask_vocab: mtl.Pipeline,
    fp8_dequant: mtl.Pipeline,
    bf16_moe_gu: mtl.Pipeline,
    bf16_moe_down_combine: mtl.Pipeline,
    csa_update_keys: mtl.Pipeline,
    csa_rope_q: mtl.Pipeline,
    csa_score: mtl.Pipeline,
    csa_topk: mtl.Pipeline,
    mla_sparse_attend: mtl.Pipeline,
    csa_window: @import("native_csa_window.zig").Pipes,
    fp8_moe_gu: mtl.Pipeline,
    fp8_moe_down: mtl.Pipeline,
    fp8_moe_down_f32: mtl.Pipeline,
    fp8_ep_merge: mtl.Pipeline,
    fp8_moe_plan: mtl.Pipeline,
    fp8_moe_reduce: mtl.Pipeline,
    fp8_moe_reduce_f32: mtl.Pipeline,
    fp8_moe_gu_nax: ?mtl.Pipeline = null,
    fp8_moe_down_nax: ?mtl.Pipeline = null,
    fp8_moe_gu_nax41: ?mtl.Pipeline = null,
    fp8_moe_down_nax41: ?mtl.Pipeline = null,
    add_rms_norm: mtl.Pipeline,
    bf16_gemv: [5]mtl.Pipeline,
    bf16_ksplit: [5]mtl.Pipeline,
    bf16_gemv_f32: [5]mtl.Pipeline,
    bf16_ksplit_f32: [5]mtl.Pipeline,
    bf16_nax: ?Bf16NaxPipes = null,
    bf16_moe_gu_nax: ?mtl.Pipeline = null,
    bf16_moe_down_nax: ?mtl.Pipeline = null,
    mla_qlat_nax: ?mtl.Pipeline = null,
    sample_full: ?mtl.Pipeline = null,
    exl3: exl3_mod.Pipes,
    fitq2: fitq2_exec.Pipes,

    pub const Fp8Scratch = types.Fp8Scratch;

    pub fn init(a: std.mem.Allocator, device: mtl.Device, metal4_kernels: bool) !Kernels {
        return init_mod.initKernels(Kernels, a, device, metal4_kernels);
    }

    pub fn deinit(k: *Kernels) void {
        init_mod.deinitKernels(k);
    }

    /// True when FP8 MoE dispatches on the Metal 4 NAX path instead of Metal 3 SIMD.
    pub fn usesFp8Nax(k: *const Kernels) bool {
        return (k.fp8_moe_gu_nax41 != null or k.fp8_moe_gu_nax != null) and
            (k.fp8_moe_down_nax41 != null or k.fp8_moe_down_nax != null);
    }

    pub fn rows(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        bind(e, .{ x, w, y });
        e.setPipeline(if (f32_out) k.rows_f32[types.rowBlock(a.rows)] else k.rows_bf16[types.rowBlock(a.rows)]);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn addRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, delta: Ref, w: Ref, y: Ref, rows_n: u32, a: NormArgs) void {
        e.setPipeline(k.add_rms_norm);
        bind(e, .{ x, delta, w, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn bf16RowProj(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: ProjArgs) void {
        if (a.rows == 0 or a.n == 0 or a.k == 0) return;
        const slot = types.projRowSlot(a.rows);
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
        if (a.rows == 0 or a.n == 0 or a.k == 0) return;
        const p = k.bf16_nax.?;
        const small_n = f32_out or a.n <= 4096;
        const bn: u32 = if (small_n) 64 else 128;
        e.setPipeline(if (f32_out) p.gemm_f32 else if (small_n) p.gemm_sn else p.gemm);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.n + bn - 1) / bn, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn bf16NaxGuSwiglu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wg: Ref, wu: Ref, act: Ref, a: Bf16NaxArgs) void {
        if (a.rows == 0 or a.n == 0 or a.k == 0) return;
        e.setPipeline(k.bf16_nax.?.gu_swiglu);
        bind(e, .{ x, wg, wu, act });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.n + 127) / 128, (a.rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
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

    pub fn maskVocab(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, rows_n: u32, vocab: u32, valid_vocab: u32, mask_token: ?u32) void {
        const a: VocabMaskArgs = .{
            .rows = rows_n,
            .vocab = vocab,
            .valid_vocab = valid_vocab,
            .mask_token = mask_token orelse std.math.maxInt(u32),
        };
        const n = types.vocabMaskCount(a);
        if (n == 0) return;
        e.setPipeline(k.mask_vocab);
        bind(e, .{logits});
        e.setValue(a, 1);
        e.dispatchThreads(mtl.Size.of(n, rows_n, 1), mtl.Size.of(@min(n, 256), 1, 1));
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

    pub fn mlaQlatNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_qlat_nax.?);
        bind(e, .{ q, kvb, qlat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 4), mtl.Size.of(128, 1, 1));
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

    pub fn sampleFull(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, seeds: Ref, positions: Ref, cfg: Ref, kcap: Ref, out: Ref, rows_n: u32, V: u32) void {
        e.setPipeline(k.sample_full.?);
        bind(e, .{ logits, seeds, positions, cfg, kcap, out, out });
        e.setValue(V, 7);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(1024, 1, 1));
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

    pub fn bf16Moe(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, desc: Ref, picks: Ref, weights: Ref, act: Ref, shared: Ref, out: Ref, sc: ?Fp8Scratch, a: Bf16MoeArgs) void {
        if (a.rows == 0 or a.top_k == 0 or a.hidden == 0 or a.inter == 0) return;
        const pairs = a.rows * a.top_k;
        if (sc != null and k.bf16_moe_gu_nax != null and k.bf16_moe_down_nax != null and validBf16NaxMoeArgs(a)) {
            const fs = sc.?;
            const max_tiles = @min(pairs, a.num_experts + pairs / 16);
            const fa: Fp8MoeArgs = .{
                .rows = a.rows,
                .hidden = a.hidden,
                .inter = a.inter,
                .num_experts = a.num_experts,
                .expert_lo = 0,
                .expert_hi = a.num_experts,
                .top_k = a.top_k,
                .has_shared = a.has_shared,
                .limit = a.limit,
                .ep_mid = a.num_experts / 2,
            };
            e.setPipeline(k.fp8_moe_plan);
            bind(e, .{ picks, fs.tiles, fs.members, fs.tile_count });
            e.setValue(fa, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(k.bf16_moe_gu_nax.?);
            bind(e, .{ x, desc, fs.tiles, fs.members, fs.tile_count, act });
            e.setValue(fa, 6);
            e.dispatchGroups(mtl.Size.of(a.inter / 32, max_tiles, 1), mtl.Size.of(64, 1, 1));
            e.barrier();
            e.setPipeline(k.bf16_moe_down_nax.?);
            bind(e, .{ act, desc, fs.tiles, fs.members, fs.tile_count, fs.slot_out });
            e.setValue(fa, 6);
            e.dispatchGroups(mtl.Size.of(a.hidden / 32, max_tiles, 1), mtl.Size.of(64, 1, 1));
            e.barrier();
            e.setPipeline(k.fp8_moe_reduce);
            bind(e, .{ fs.slot_out, picks, weights, shared, out });
            e.setValue(fa, 5);
            e.dispatchThreads(mtl.Size.of(a.hidden, a.rows, 1), mtl.Size.of(256, 1, 1));
            return;
        }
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

    pub fn bikdaPreview(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, fgate: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, nseg: u32, st: KdaState, w: BikdaWeights, a: KdaArgs) void {
        if (nseg == 0 or a.heads == 0) return;
        e.setPipeline(k.bikda);
        bind(e, .{ proj, fgate, braw, g2, y, segs });
        e.setValue(st, 6);
        e.setValue(w, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.heads, nseg, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn llada3Shortlist(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, out_ids: Ref, out_lp: Ref, a: Llada3ShortlistArgs) !void {
        if (a.rows == 0 or a.vocab < 512 or (a.vocab & 255) != 0) return error.BadVocabMask;
        e.setPipeline(k.llada3_shortlist);
        bind(e, .{ logits, out_ids, out_lp });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn csaUpdateKeys(k: *const Kernels, e: mtl.ComputeEncoder, wk_out: Ref, wkg_out: Ref, wk_gate_ape: Ref, k_norm_w: Ref, k_norm_b: Ref, mrows: Ref, segs: Ref, angles: Ref, nseg: u32, a: CsaArgs) void {
        if (nseg == 0 or a.ratio != 4 or a.idx_dim != 128) return;
        e.setPipeline(k.csa_update_keys);
        bind(e, .{ wk_out, wkg_out, wk_gate_ape, k_norm_w, k_norm_b, mrows, segs, angles });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(nseg, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn csaRopeQ(k: *const Kernels, e: mtl.ComputeEncoder, q_idx: Ref, angles: Ref, a: CsaArgs) void {
        if (a.rows == 0 or a.idx_heads == 0) return;
        e.setPipeline(k.csa_rope_q);
        bind(e, .{ q_idx, angles });
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.idx_heads, a.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn csaScore(k: *const Kernels, e: mtl.ComputeEncoder, q_idx: Ref, w_idx: Ref, mrows: Ref, scores: Ref, a: CsaArgs) void {
        if (a.rows == 0 or a.max_scored_blocks == 0) return;
        e.setPipeline(k.csa_score);
        bind(e, .{ q_idx, w_idx, mrows, scores });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.max_scored_blocks + 3) / 4, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn csaTopk(k: *const Kernels, e: mtl.ComputeEncoder, scores: Ref, mrows: Ref, top_blocks: Ref, top_counts: Ref, a: CsaArgs) void {
        if (a.rows == 0 or a.budget == 0 or a.budget > 512) return;
        e.setPipeline(k.csa_topk);
        bind(e, .{ scores, mrows, top_blocks, top_counts });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaSparseAttend(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, mrows: Ref, top_blocks: Ref, top_counts: Ref, olat: Ref, a: CsaArgs) void {
        if (a.rows == 0 or a.heads == 0) return;
        e.setPipeline(k.mla_sparse_attend);
        bind(e, .{ q, qlat, mrows, top_blocks, top_counts, olat });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.heads + 7) / 8, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn fp8EpMerge(k: *const Kernels, e: mtl.ComputeEncoder, local_f32: Ref, remote_f32: Ref, shared: Ref, out: Ref, count: u32, has_shared: bool) void {
        if (count == 0) return;
        e.setPipeline(k.fp8_ep_merge);
        bind(e, .{ local_f32, remote_f32, shared, out });
        e.setValue([2]u32{ count, @intFromBool(has_shared) }, 4);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn fp8Moe(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, slab: mtl.Buffer, desc: Ref, picks: Ref, weights: Ref, act: Ref, shared: Ref, out: Ref, sc: ?Fp8Scratch, a: Fp8MoeArgs, out_f32: bool) void {
        if (!validFp8MoeArgs(a)) return;
        e.useResource(slab, mtl.ResourceUsage.read);
        const local_n = a.expert_hi - a.expert_lo;
        const pairs = a.rows * a.top_k;
        const use_nax = sc != null and local_n > 0 and local_n <= 512 and k.usesFp8Nax();
        if (use_nax) {
            const fs = sc.?;
            const max_tiles = @min(pairs, local_n + pairs / 16);
            e.setPipeline(k.fp8_moe_plan);
            bind(e, .{ picks, fs.tiles, fs.members, fs.tile_count });
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(k.fp8_moe_gu_nax41 orelse k.fp8_moe_gu_nax.?);
            bind(e, .{ x, desc, fs.tiles, fs.members, fs.tile_count, act });
            e.setValue(a, 6);
            e.dispatchGroups(mtl.Size.of(a.inter / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(k.fp8_moe_down_nax41 orelse k.fp8_moe_down_nax.?);
            bind(e, .{ act, desc, fs.tiles, fs.members, fs.tile_count, fs.slot_out });
            e.setValue(a, 6);
            e.dispatchGroups(mtl.Size.of(a.hidden / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(if (out_f32) k.fp8_moe_reduce_f32 else k.fp8_moe_reduce);
            bind(e, .{ fs.slot_out, picks, weights, shared, out });
            e.setValue(a, 5);
            e.dispatchThreads(mtl.Size.of(a.hidden, a.rows, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        e.setPipeline(k.fp8_moe_gu);
        bind(e, .{ x, desc, picks, act });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.inter + 7) / 8, pairs, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(if (out_f32) k.fp8_moe_down_f32 else k.fp8_moe_down);
        bind(e, .{ act, desc, picks, weights, shared, out });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.hidden + 7) / 8, a.rows, 1), mtl.Size.of(256, 1, 1));
    }
};

pub fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}
