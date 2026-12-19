//! A DFlash2 drafter's load: config, weights (quantized on the GPU or from the cache), buffers and pipelines.
const drafter = @import("drafter.zig");
const gpu = @import("gpu.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const os = @import("os.zig");
const pcache = @import("pack_cache.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const Buffer = drafter.Buffer;
const CacheWriteState = drafter.CacheWriteState;
const DFlashConfig = drafter.DFlashConfig;
const DFlashDrafter = drafter.DFlashDrafter;
const DflashLayer = drafter.DflashLayer;
const LinearWeight = drafter.LinearWeight;
const Model = drafter.Model;
const TopkEntry = drafter.TopkEntry;
const buildDflashAttn = drafter.buildDflashAttn;
const buildDflashBf16RowToF16Safe = drafter.buildDflashBf16RowToF16Safe;
const buildDflashBf16ToF32 = drafter.buildDflashBf16ToF32;
const buildDflashDynConv = drafter.buildDflashDynConv;
const buildDflashDynConvAddRms = drafter.buildDflashDynConvAddRms;
const buildDflashGatherTaps = drafter.buildDflashGatherTaps;
const buildDflashQkRopeStore = drafter.buildDflashQkRopeStore;
const buildDflashSelectorProj = drafter.buildDflashSelectorProj;
const buildDflashTopk16Merge = drafter.buildDflashTopk16Merge;
const buildDflashTopk16Span = drafter.buildDflashTopk16Span;
const ceilDiv = drafter.ceilDiv;
const computeDflashFingerprint = drafter.computeDflashFingerprint;
const dflashCachePath = drafter.dflashCachePath;
const fmtL = drafter.fmtL;
const getL = drafter.getL;
const getLOpt = drafter.getLOpt;
const max_ctx_batch = drafter.max_ctx_batch;
const quantizeTensorToQ4G64 = drafter.quantizeTensorToQ4G64;
const quantizeTensorToQk4 = drafter.quantizeTensorToQk4;
const qwen38_span0_end = drafter.qwen38_span0_end;
const qwen38_span1_len = drafter.qwen38_span1_len;
const qwen38_vocab = drafter.qwen38_vocab;
const topk_k = drafter.topk_k;
const useM16V4 = drafter.useM16V4;
const BufferRef = drafter.BufferRef;
const f32ToBf16 = drafter.f32ToBf16;

pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, target: *Model, drafter_dir: []const u8) !DFlashDrafter {
    const c = try DFlashConfig.load(a, drafter_dir);
    try c.checkTarget(target.c.hidden_size);
    var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
    defer ckpt.close();

    const has_dyn_conv = ckpt.getOptional("layers.0.attention_conv.base_kernel") != null;
    const has_selector = ckpt.getOptional("candidate_selector.predecessor_codebook") != null and
        ckpt.getOptional("candidate_selector.successor_codebook") != null and
        ckpt.getOptional("candidate_selector.hidden_projection.weight") != null;
    const use_trimmed = (target.c.vocab_size == qwen38_vocab);
    const use_wmma = target.use_wmma and ctx.caps.has_wmma_fp16_f32;

    const embed_spv = try kops.buildEmbedLookup(a, target.w.embed.mode);
    defer a.free(embed_spv);
    const rms_spv = try kops.buildRmsNorm(a, .bf16);
    defer a.free(rms_spv);
    const arms_spv = try kops.buildAddRmsNorm(a, .bf16);
    defer a.free(arms_spv);
    const swiglu_spv = try kops.buildSwiGlu(a);
    defer a.free(swiglu_spv);
    const f2h_spv = try kops.buildF32ToF16(a);
    defer a.free(f2h_spv);
    const bf2f_spv = try buildDflashBf16ToF32(a);
    defer a.free(bf2f_spv);
    const bf2h_spv = try buildDflashBf16RowToF16Safe(a);
    defer a.free(bf2h_spv);
    const gv_qk4_spv = try kpack.buildGemvQk4(a);
    defer a.free(gv_qk4_spv);
    const gm_qk4_m8_spv = try kpack.buildGemmQk4M8(a);
    defer a.free(gm_qk4_m8_spv);
    const gm_q4_spv = try kmath.buildGemmQ4(a, 64, true);
    defer a.free(gm_q4_spv);
    const gv_q4_spv = try kmath.buildGemvQ4(a, 64, true);
    defer a.free(gv_q4_spv);
    const gather_spv = try buildDflashGatherTaps(a);
    defer a.free(gather_spv);
    const dc_spv = try buildDflashDynConv(a);
    defer a.free(dc_spv);
    const dca_spv = try buildDflashDynConvAddRms(a);
    defer a.free(dca_spv);
    const qkr_spv = try buildDflashQkRopeStore(a);
    defer a.free(qkr_spv);
    const attn_spv = try buildDflashAttn(a);
    defer a.free(attn_spv);
    const sel_spv = try buildDflashSelectorProj(a);
    defer a.free(sel_spv);
    const tk1_spv = try buildDflashTopk16Span(a);
    defer a.free(tk1_spv);
    const tk2_spv = try buildDflashTopk16Merge(a);
    defer a.free(tk2_spv);

    const base = try acquireBaseResources(a, ctx, c.num_layers, .{ embed_spv, rms_spv, arms_spv, swiglu_spv, f2h_spv, bf2f_spv, bf2h_spv, gv_qk4_spv, gm_qk4_m8_spv, gm_q4_spv, gv_q4_spv, gather_spv, dc_spv, dca_spv, qkr_spv, attn_spv, sel_spv, tk1_spv, tk2_spv });
    var d = DFlashDrafter{
        .a = a,
        .ctx = ctx,
        .target = target,
        .c = c,
        .has_dyn_conv = has_dyn_conv,
        .has_selector = has_selector,
        .use_trimmed_head = use_trimmed,
        .use_wmma = use_wmma,
        .p_embed = base.pipes[0],
        .p_rms_norm = base.pipes[1],
        .p_add_rms_norm = base.pipes[2],
        .p_swiglu = base.pipes[3],
        .p_f32_to_f16 = base.pipes[4],
        .p_bf16_to_f32 = base.pipes[5],
        .p_bf16_to_f16_safe = base.pipes[6],
        .p_gemv_qk4 = base.pipes[7],
        .p_gemm_qk4_m8 = base.pipes[8],
        .p_gemm_q4 = base.pipes[9],
        .p_gemv_q4 = base.pipes[10],
        .p_gather_taps = base.pipes[11],
        .p_dyn_conv = base.pipes[12],
        .p_dyn_conv_add_rms = base.pipes[13],
        .p_qk_rope_store = base.pipes[14],
        .p_attn = base.pipes[15],
        .p_sel_proj = base.pipes[16],
        .p_topk_span = base.pipes[17],
        .p_topk_merge = base.pipes[18],
        .layers = base.layers,
    };
    errdefer d.deinit();

    if (use_wmma) {
        const wqk4_spv = try kpack.buildGemmWmmaQk4(a);
        defer a.free(wqk4_spv);
        d.p_gemm_wmma_qk4 = ctx.createPipeline(wqk4_spv, "df_wmma_qk4", true) catch null;

        const wqk4_m16_spv = try kpack.buildGemmWmmaQk4M16(a);
        defer a.free(wqk4_m16_spv);
        d.p_gemm_wmma_qk4_m16 = ctx.createPipeline(wqk4_m16_spv, "df_wmma_qk4_m16", true) catch null;

        const wqk4_m16_v4_spv = try kpack.buildGemmWmmaQk4M16V4(a);
        defer a.free(wqk4_m16_v4_spv);
        d.p_gemm_wmma_qk4_m16_v4 = ctx.createPipeline(wqk4_m16_v4_spv, "df_wmma_qk4_m16_v4", true) catch null;

        if (d.p_gemm_wmma_qk4_m16 != null or d.p_gemm_wmma_qk4_m16_v4 != null) {
            const sk_spv = try kpack.buildSplitKReduce(a);
            defer a.free(sk_spv);
            d.p_splitk_reduce = ctx.createPipeline(sk_spv, "df_splitk_reduce", false) catch null;
        }

        const wq_spv = try kmath.buildGemmWmmaQ4(a, 64, true);
        defer a.free(wq_spv);
        d.p_gemm_wmma_q4 = ctx.createPipeline(wq_spv, "df_wmma_q4", true) catch null;
    }
    d.use_m16_v4 = useM16V4(os.getEnv("VULKAN_TF_M16_V4"), d.p_gemm_wmma_qk4_m16_v4 != null);

    // Compile head pipeline matching target.w.lm_head dtype for fast WMMA >= 4 rows.
    switch (target.w.lm_head.kind) {
        .bf16 => {
            const spv_bf = try kmath.buildGemvBf16(a);
            defer a.free(spv_bf);
            d.p_gemv_bf16 = try ctx.createPipeline(spv_bf, "df_gemv_bf16", true);
            if (use_wmma and @import("model.zig").useNativeBf16(os.getEnv("VULKAN_TF_NATIVE_BF16"), ctx.caps.has_wmma_bf16_f32)) {
                const wbf_nat = try kmath.buildGemmWmmaBf16Native(a);
                defer a.free(wbf_nat);
                if (ctx.createPipeline(wbf_nat, "df_wmma_bf16_native", true)) |pipe| {
                    d.p_gemm_wmma_bf16 = pipe;
                    d.p_gemm_wmma_bf16_native = true;
                    const f2bf = try kops.buildF32ToBf16(a);
                    defer a.free(f2bf);
                    d.p_f32_to_bf16 = try ctx.createPipeline(f2bf, "df_f2bf", false);
                } else |_| {}
            }
            if (use_wmma and d.p_gemm_wmma_bf16 == null) {
                const wbf = try kmath.buildGemmWmmaBf16(a);
                defer a.free(wbf);
                d.p_gemm_wmma_bf16 = ctx.createPipeline(wbf, "df_wmma_bf16", true) catch null;
            }
        },
        .f16 => {
            const spv_f16 = try kmath.buildGemvF16(a);
            defer a.free(spv_f16);
            d.p_gemv_f16 = try ctx.createPipeline(spv_f16, "df_gemv_f16", true);
            const simd_f16 = try kmath.buildGemmSimdF16(a);
            defer a.free(simd_f16);
            d.p_gemm_simd_f16 = try ctx.createPipeline(simd_f16, "df_simd_f16", false);
            if (use_wmma) {
                const db_f16 = try kpack.buildGemmWmmaF16DoubleBuf(a);
                defer a.free(db_f16);
                d.p_gemm_wmma_f16_nt = ctx.createPipeline(db_f16, "df_wmma_f16_db", true) catch blk: {
                    const wf16 = try kmath.buildGemmWmmaF16NT(a);
                    defer a.free(wf16);
                    break :blk ctx.createPipeline(wf16, "df_wmma_f16", true) catch null;
                };
            }
        },
        .q8 => {
            const lm_gs = target.w.lm_head.group_size;
            const lm_bf = target.w.lm_head.scale_is_bf16;
            const spv_q8 = try kmath.buildGemvQ8(a, lm_gs, lm_bf);
            defer a.free(spv_q8);
            d.p_gemv_q8 = try ctx.createPipeline(spv_q8, "df_gemv_q8", true);
            if (use_wmma) {
                const wq8 = try kmath.buildGemmWmmaQ8(a, lm_gs, lm_bf);
                defer a.free(wq8);
                d.p_gemm_wmma_q8 = ctx.createPipeline(wq8, "df_wmma_q8", true) catch null;
            }
        },
        .q4 => {
            const lm_gs = target.w.lm_head.group_size;
            const lm_bf = target.w.lm_head.scale_is_bf16;
            if (lm_gs != 64 or !lm_bf) {
                const hgv = try kmath.buildGemvQ4(a, lm_gs, lm_bf);
                defer a.free(hgv);
                d.p_head_gemv_q4 = try ctx.createPipeline(hgv, "df_hgemv_q4", true);
                const hgm = try kmath.buildGemmQ4(a, lm_gs, lm_bf);
                defer a.free(hgm);
                d.p_head_gemm_q4 = try ctx.createPipeline(hgm, "df_hgemm_q4", true);
                if (use_wmma) {
                    const hwq = try kmath.buildGemmWmmaQ4(a, lm_gs, lm_bf);
                    defer a.free(hwq);
                    d.p_head_wmma_q4 = ctx.createPipeline(hwq, "df_hwmma_q4", true) catch null;
                }
            }
        },
        .qk4, .tfq3, .tfq5 => {},
    }

    const cache_enabled = !pcache.isDisabled();
    const fp = computeDflashFingerprint(a, drafter_dir, c, ckpt.maps.items);
    const cache_path_opt: ?[]u8 = if (cache_enabled) dflashCachePath(a, fp) catch null else null;
    defer if (cache_path_opt) |p| a.free(p);

    if (cache_path_opt) |cpath| {
        d.pack_cache = try pcache.PackCache.tryLoadPathChecked(a, ctx, cpath, fp, false);
    }

    {
        var cache_writer = pcache.Writer.init(a);
        defer cache_writer.deinit();
        var writer_state = CacheWriteState{
            .writer = &cache_writer,
            .enabled = (cache_path_opt != null and d.pack_cache == null),
        };

        if (has_selector) {
            d.pred_codebook = try @import("drafter_propose.zig").loadCodebookBf16(a, try ckpt.get("candidate_selector.predecessor_codebook"));
            d.succ_codebook = try @import("drafter_propose.zig").loadCodebookBf16(a, try ckpt.get("candidate_selector.successor_codebook"));
            d.sel_hidden_proj = try d.uploadTensorBf16(try ckpt.get("candidate_selector.hidden_projection.weight"));
        }

        d.hidden_norm = try d.uploadTensorBf16(try ckpt.get("hidden_norm.weight"));
        const fn_t = ckpt.getOptional("norm.weight") orelse try ckpt.get("hidden_norm.weight");
        d.final_norm = try d.uploadTensorBf16(fn_t);
        d.fc = try d.loadQuantLinear(&ckpt, &writer_state, "fc", c.hidden_size, c.tapWidth());

        var nb: [160]u8 = undefined;
        for (0..c.num_layers) |li| {
            d.layers[li].input_norm = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "input_layernorm.weight"));
            d.layers[li].post_norm = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "post_attention_layernorm.weight"));
            if (getLOpt(&ckpt, &nb, li, "self_attn.q_norm.weight")) |qn| {
                d.layers[li].q_norm = try d.uploadTensorBf16(qn);
            }
            if (getLOpt(&ckpt, &nb, li, "self_attn.k_norm.weight")) |kn| {
                d.layers[li].k_norm = try d.uploadTensorBf16(kn);
            }
            if (has_dyn_conv) {
                d.layers[li].attn_conv_base = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "attention_conv.base_kernel"));
                d.layers[li].mlp_conv_base = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "mlp_conv.base_kernel"));
                d.layers[li].attn_conv_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "attention_conv.kernel_projection"), c.dynWidth(), c.hidden_size);
                d.layers[li].mlp_conv_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp_conv.kernel_projection"), c.dynWidth(), c.hidden_size);
            }
            d.layers[li].q_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.q_proj"), c.qWidth(), c.hidden_size);
            d.layers[li].k_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.k_proj"), c.kvWidth(), c.hidden_size);
            d.layers[li].v_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.v_proj"), c.kvWidth(), c.hidden_size);
            d.layers[li].o_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.o_proj"), c.hidden_size, c.qWidth());
            d.layers[li].gate_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.gate_proj"), c.intermediate_size, c.hidden_size);
            d.layers[li].up_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.up_proj"), c.intermediate_size, c.hidden_size);
            d.layers[li].down_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.down_proj"), c.hidden_size, c.intermediate_size);
            d.layers[li].k_ctx = try d.allocDevBuf(@as(usize, c.window_size) * c.kvWidth() * 2);
            d.layers[li].v_ctx = try d.allocDevBuf(@as(usize, c.window_size) * c.kvWidth() * 2);
        }

        if (writer_state.enabled and cache_writer.items.items.len > 0) {
            if (cache_path_opt) |cpath| {
                cache_writer.saveToPath(cpath, fp) catch {};
            }
        }
    }

    // Allocate circular tap ring and scratch buffers.
    const bs: usize = c.block_size;
    const h: usize = c.hidden_size;
    const inter: usize = c.intermediate_size;
    const qw: usize = c.qWidth();
    const kvw: usize = c.kvWidth();
    const tw: usize = c.tapWidth();
    const dw: usize = c.dynWidth();
    const max_k_f16 = @max(@max(h, inter), @max(qw, tw));

    d.ring_buf = try d.allocDevBuf(@as(usize, c.window_size) * tw * 2);
    d.tap_rows_buf = try d.allocHostBuf(128 * 4);
    d.tokens_buf = try d.allocHostBuf(bs * 4);
    d.h_buf = try d.allocDevBuf(bs * h * 4);
    d.normed_buf = try d.allocDevBuf(bs * h * 4);
    d.conv_out_buf = try d.allocDevBuf(bs * h * 4);
    d.dyn_buf = try d.allocDevBuf(bs * @max(dw, 64) * 4);
    d.ctx_tap_f32_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * tw * 4);
    d.ctx_h_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * h * 4);
    d.ctx_normed_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * h * 4);
    d.ctx_k_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * kvw * 4);
    d.ctx_v_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * kvw * 4);
    d.x_f16_buf = try d.allocDevBuf(@as(usize, @max(bs, max_ctx_batch)) * max_k_f16 * 2);
    if (d.p_splitk_reduce != null) {
        d.splitk_buf = try d.allocDevBuf(8 * 1024 * 1024);
    }
    d.q_proj_buf = try d.allocDevBuf(bs * qw * 4);
    d.k_proj_buf = try d.allocDevBuf(bs * kvw * 4);
    d.v_proj_buf = try d.allocDevBuf(bs * kvw * 4);
    d.q_block_buf = try d.allocDevBuf(bs * qw * 4);
    d.k_block_buf = try d.allocDevBuf(bs * kvw * 2);
    d.v_block_buf = try d.allocDevBuf(bs * kvw * 2);
    d.attn_out_buf = try d.allocDevBuf(bs * qw * 4);
    d.delta_buf = try d.allocDevBuf(bs * h * 4);
    d.mlp_gate_buf = try d.allocDevBuf(bs * inter * 4);
    d.mlp_up_buf = try d.allocDevBuf(bs * inter * 4);
    d.act_buf = try d.allocDevBuf(bs * inter * 4);

    const half_hd = c.head_dim / 2;
    d.inv_freq_buf = try d.allocDevBuf(@as(usize, half_hd) * 4);
    const inv_host = try a.alloc(f32, half_hd);
    defer a.free(inv_host);
    for (0..half_hd) |i| {
        inv_host[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(c.head_dim))));
    }
    try ctx.upload(d.inv_freq_buf, 0, std.mem.sliceAsBytes(inv_host));

    const span0_n: usize = if (use_trimmed) qwen38_span0_end else target.c.vocab_size;
    const span1_n: usize = if (use_trimmed) qwen38_span1_len else 16;
    d.logits0_buf = try d.allocDevBuf(bs * span0_n * 4);
    d.logits1_buf = try d.allocDevBuf(bs * span1_n * 4);
    const mask_rows = bs - 1;
    d.sel_proj_out_buf = try d.allocHostBuf(mask_rows * @max(c.selector_rank, 16) * 4);
    d.topk_partials_buf = try d.allocDevBuf(mask_rows * 16 * 16 * @sizeOf(TopkEntry));
    d.topk_out_buf = try d.allocHostBuf(mask_rows * topk_k * @sizeOf(TopkEntry));

    return d;
}

pub fn packQ4ToQk4Gpu(self: *DFlashDrafter, w_t: st.Tensor, s_t: st.Tensor, bi_t: st.Tensor, n: u32, k: u32, gs: u32, is_bf16: bool) !Buffer {
    const w_tmp = try self.ctx.allocDeviceBuffer(@max(w_t.bytes.len, 64));
    defer self.ctx.freeBuffer(w_tmp);
    try self.ctx.upload(w_tmp, 0, w_t.bytes);

    const s_tmp = try self.ctx.allocDeviceBuffer(@max(s_t.bytes.len, 64));
    defer self.ctx.freeBuffer(s_tmp);
    try self.ctx.upload(s_tmp, 0, s_t.bytes);

    const b_tmp = try self.ctx.allocDeviceBuffer(@max(bi_t.bytes.len, 64));
    defer self.ctx.freeBuffer(b_tmp);
    try self.ctx.upload(b_tmp, 0, bi_t.bytes);

    const pack_spv = try kpack.buildPackQk4(self.a, gs, is_bf16);
    defer self.a.free(pack_spv);
    const pack_pipe = try self.ctx.createPipeline(pack_spv, "df_pack_qk4", false);
    defer if (!self.ctx.uncertain_submission and self.ctx.waited_tick >= self.ctx.tick) self.ctx.destroyPipeline(pack_pipe);

    const out_buf = try self.allocDevBuf(kpack.qk4ByteSize(n, k));
    const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
    const dma_ops = [_]Buffer{ w_tmp, s_tmp, b_tmp, out_buf };
    try self.ctx.reserveTransfer(&dma_ops);
    const cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(pack_pipe);
    enc.setBuffer(w_tmp, 0, 0);
    enc.setBuffer(s_tmp, 0, 1);
    enc.setBuffer(b_tmp, 0, 2);
    enc.setBuffer(out_buf, 0, 3);
    enc.setU32Pair(k, n, 4);
    enc.dispatchGroups(ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
    enc.end();
    cb.commit() catch |err| {
        if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(&dma_ops);
        return err;
    };
    self.ctx.transferSubmitted(&dma_ops);
    try self.ctx.waitIdle();
    return out_buf;
}

pub fn loadQuantLinear(self: *DFlashDrafter, ckpt: *const st.Checkpoint, cache_ws: *CacheWriteState, stem: []const u8, n: u32, k: u32) !LinearWeight {
    if (kpack.canPackQk4(k, 64)) {
        if (self.pack_cache) |*pc| {
            if (pc.get(stem)) |ct| {
                if (ct.format == pcache.FORMAT_QK4_256 and ct.n == n and ct.k == k and ct.byte_len >= kpack.qk4ByteSize(n, k)) {
                    self.qk4_packed_tensors += 1;
                    self.qk4_cache_hits += 1;
                    return .{
                        .kind = .qk4,
                        .w = ct.ref,
                        .n = n,
                        .k = k,
                        .group_size = 64,
                        .scale_is_bf16 = false,
                    };
                }
            }
        }
    }

    var b0: [192]u8 = undefined;
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    const w_t = try ckpt.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{stem}));
    const s_opt = ckpt.getOptional(try std.fmt.bufPrint(&b1, "{s}.scales", .{stem}));
    const bi_opt = ckpt.getOptional(try std.fmt.bufPrint(&b2, "{s}.biases", .{stem}));

    if (s_opt != null and bi_opt != null and w_t.dtype == .u32) {
        const s_t = s_opt.?;
        const bi_t = bi_opt.?;
        const groups_per_row: usize = s_t.elemCount() / @max(@as(usize, n), 1);
        const gs: u32 = if (groups_per_row > 0) @intCast(@as(usize, k) / groups_per_row) else 64;
        const is_bf16 = (s_t.dtype == .bf16);
        if (kpack.canPackQk4(k, gs) and (s_t.dtype == .bf16 or s_t.dtype == .f16)) {
            const qb = try self.packQ4ToQk4Gpu(w_t, s_t, bi_t, n, k, gs, is_bf16);
            self.qk4_packed_tensors += 1;
            cache_ws.recordGpu(self.ctx, stem, n, k, qb, kpack.qk4ByteSize(n, k));
            return .{
                .kind = .qk4,
                .w = qb.view(0),
                .n = n,
                .k = k,
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }
        const wb = try self.allocDevBuf(w_t.bytes.len);
        try self.ctx.upload(wb, 0, w_t.bytes);
        const sb = try self.uploadTensorBf16(s_t);
        const bb = try self.uploadTensorBf16(bi_t);
        return .{
            .kind = .q4,
            .w = wb.view(0),
            .scales = sb,
            .biases = bb,
            .n = n,
            .k = k,
            .group_size = 64,
            .scale_is_bf16 = true,
        };
    }

    if (kpack.canPackQk4(k, 64)) {
        const qk4_bytes = try quantizeTensorToQk4(self.a, w_t, n, k);
        defer self.a.free(qk4_bytes);
        const qb = try self.allocDevBuf(qk4_bytes.len);
        try self.ctx.upload(qb, 0, qk4_bytes);
        self.qk4_packed_tensors += 1;
        cache_ws.recordBytes(stem, n, k, qk4_bytes);
        return .{
            .kind = .qk4,
            .w = qb.view(0),
            .n = n,
            .k = k,
            .group_size = 64,
            .scale_is_bf16 = false,
        };
    }

    const q = try quantizeTensorToQ4G64(self.a, w_t, n, k);
    defer {
        self.a.free(q.words);
        self.a.free(q.scales);
        self.a.free(q.biases);
    }
    const wb = try self.allocDevBuf(q.words.len * 4);
    try self.ctx.upload(wb, 0, std.mem.sliceAsBytes(q.words));
    const sb = try self.allocDevBuf(q.scales.len * 2);
    try self.ctx.upload(sb, 0, std.mem.sliceAsBytes(q.scales));
    const bb = try self.allocDevBuf(q.biases.len * 2);
    try self.ctx.upload(bb, 0, std.mem.sliceAsBytes(q.biases));
    return .{
        .kind = .q4,
        .w = wb.view(0),
        .scales = sb.view(0),
        .biases = bb.view(0),
        .n = n,
        .k = k,
        .group_size = 64,
        .scale_is_bf16 = true,
    };
}

pub fn uploadTensorBf16(self: *DFlashDrafter, t: st.Tensor) !BufferRef {
    if (t.dtype == .bf16) {
        const b = try self.allocDevBuf(t.bytes.len);
        try self.ctx.upload(b, 0, t.bytes);
        return b.view(0);
    }
    const n = t.elemCount();
    const tmp = try self.a.alloc(u16, n);
    defer self.a.free(tmp);
    if (t.dtype == .f32) {
        const s = t.asSlice(f32);
        for (0..n) |i| tmp[i] = f32ToBf16(s[i]);
    } else if (t.dtype == .f16) {
        const s = t.asSlice(u16);
        for (0..n) |i| tmp[i] = f32ToBf16(@as(f32, @floatCast(@as(f16, @bitCast(s[i])))));
    } else {
        return error.UnsupportedDType;
    }
    const b = try self.allocDevBuf(tmp.len * 2);
    try self.ctx.upload(b, 0, std.mem.sliceAsBytes(tmp));
    return b.view(0);
}

const base_pipeline_specs = [_]struct { name: []const u8, wave32: bool }{
    .{ .name = "df_embed", .wave32 = false },      .{ .name = "df_rms", .wave32 = false },
    .{ .name = "df_add_rms", .wave32 = false },    .{ .name = "df_swiglu", .wave32 = false },
    .{ .name = "df_f2h", .wave32 = false },        .{ .name = "df_bf2f", .wave32 = false },
    .{ .name = "df_bf2h", .wave32 = false },       .{ .name = "df_gemv_qk4", .wave32 = true },
    .{ .name = "df_gemm_qk4_m8", .wave32 = true }, .{ .name = "df_gemm_q4", .wave32 = true },
    .{ .name = "df_gemv_q4", .wave32 = true },     .{ .name = "df_gather_taps", .wave32 = false },
    .{ .name = "df_dyn_conv", .wave32 = false },   .{ .name = "df_dyn_conv_rms", .wave32 = false },
    .{ .name = "df_qk_rope", .wave32 = false },    .{ .name = "df_attn", .wave32 = true },
    .{ .name = "df_sel_proj", .wave32 = true },    .{ .name = "df_topk_span", .wave32 = false },
    .{ .name = "df_topk_merge", .wave32 = false },
};

const BaseResources = struct { pipes: [base_pipeline_specs.len]gpu.Pipeline, layers: []DflashLayer };

fn acquireBaseResources(a: std.mem.Allocator, ctx: anytype, num_layers: usize, spvs: [base_pipeline_specs.len][]const u32) !BaseResources {
    var pipes: [base_pipeline_specs.len]gpu.Pipeline = undefined;
    var created: usize = 0;
    errdefer for (pipes[0..created]) |p| ctx.destroyPipeline(p);
    for (base_pipeline_specs, spvs, 0..) |spec, spv, i| {
        pipes[i] = try ctx.createPipeline(spv, spec.name, spec.wave32);
        created = i + 1;
    }
    const layers = try a.alloc(DflashLayer, num_layers);
    for (layers) |*l| l.* = .{};
    return .{ .pipes = pipes, .layers = layers };
}

test "drafter initial pipeline ownership rolls back" {
    const N = base_pipeline_specs.len;
    const FakeCtx = struct {
        fail_at: ?usize = null,
        created: usize = 0,
        destroyed: [N]u64 = @splat(0),
        destroyed_len: usize = 0,
        names: [N][]const u8 = undefined,
        waves: [N]bool = undefined,
        fn createPipeline(self: *@This(), spv: []const u32, name: []const u8, wave32: bool) gpu.Error!gpu.Pipeline {
            if (spv.len == 0) return error.ShaderFailed;
            if (self.fail_at) |f| if (self.created + 1 == f) return error.PipelineFailed;
            self.names[self.created] = name;
            self.waves[self.created] = wave32;
            self.created += 1;
            return .{ .handle = @intCast(self.created), .wave32 = wave32 };
        }
        fn destroyPipeline(self: *@This(), p: gpu.Pipeline) void {
            self.destroyed[self.destroyed_len] = p.handle;
            self.destroyed_len += 1;
        }
    };
    const dummy = [_]u32{1};
    const spvs: [N][]const u32 = @splat(&dummy);
    for (1..N + 1) |fail_ord| {
        var fake = FakeCtx{ .fail_at = fail_ord };
        try std.testing.expectError(error.PipelineFailed, acquireBaseResources(std.testing.allocator, &fake, 2, spvs));
        try std.testing.expectEqual(fail_ord - 1, fake.created);
        try std.testing.expectEqual(fail_ord - 1, fake.destroyed_len);
        for (0..fail_ord - 1) |i| try std.testing.expectEqual(@as(u64, @intCast(i + 1)), fake.destroyed[i]);
    }
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var oom_fake = FakeCtx{};
    try std.testing.expectError(error.OutOfMemory, acquireBaseResources(failing.allocator(), &oom_fake, 2, spvs));
    try std.testing.expectEqual(N, oom_fake.created);
    try std.testing.expectEqual(N, oom_fake.destroyed_len);
    for (0..N) |i| try std.testing.expectEqual(@as(u64, @intCast(i + 1)), oom_fake.destroyed[i]);
    var ok_fake = FakeCtx{};
    const res = try acquireBaseResources(std.testing.allocator, &ok_fake, 3, spvs);
    defer std.testing.allocator.free(res.layers);
    try std.testing.expectEqual(N, ok_fake.created);
    try std.testing.expectEqual(@as(usize, 0), ok_fake.destroyed_len);
    try std.testing.expectEqual(@as(usize, 3), res.layers.len);
    for (base_pipeline_specs, 0..) |spec, i| {
        try std.testing.expectEqualStrings(spec.name, ok_fake.names[i]);
        try std.testing.expectEqual(spec.wave32, ok_fake.waves[i]);
        try std.testing.expectEqual(@as(u64, @intCast(i + 1)), res.pipes[i].handle);
        ok_fake.destroyPipeline(res.pipes[i]);
    }
    try std.testing.expectEqual(N, ok_fake.destroyed_len);
}
