//! The standard forward: embeddings, each layer's helpers in order, the LM head and argmax; and the commit chain.
const model = @import("model.zig");
const model_params = @import("model_params.zig");
const std = @import("std");
const AffineParams = model_params.AffineParams;
const ArgmaxParams = model_params.ArgmaxParams;
const Buffer = model.Buffer;
const ModelConfig = model.ModelConfig;
const Pipeline = model.Pipeline;
const Model = model.Model;
const NormParams = model.NormParams;
const QkParams = model_params.QkParams;
const ScaleParams = model_params.ScaleParams;
const SoftcapParams = model_params.SoftcapParams;
const SpliceParams = model_params.SpliceParams;
const nowMs = model.nowMs;

pub const Fwd = struct {
    c: *const ModelConfig,
    gdn_qkv_dim: u32,
    gdn_val_dim: u32,
    gdn_all_stride: u32,
    attn_qkv_stride: u32,
    use_fused_gdn_1: bool,
    use_qmv_fused_1: bool,
    use_res_fusion: bool,
    norm_sums_stride: u32,
    hist_src0: u32,
    hist_src1: u32,
    hist_src2: u32,
    scan_pso: ?Pipeline,
    cur_max_seq: u32,
    rows: u32,
    want_logits: bool,
    commit_immediately: bool,
    all_row_logits: bool,
    is_tree: bool,
    scan_slots: u32,
    lin_idx: usize = 0,
    full_idx: usize = 0,
    lfm_conv_idx: usize = 0,
    tap_cursor: usize = 0,
};

pub fn executeForward(
    self: *Model,
    rows: u32,
    want_logits: bool,
    commit_immediately: bool,
    all_row_logits: bool,
    need_full_logits: bool,
    is_tree: bool,
    scan_slots: u32,
    t_start: f64,
) !void {
    // Auto-hybrid Metal 4/3 selector: Metal 4 for multi-row prefill/verify & >=48-layer GDN decode;
    // Metal 3 serial for minimal launch latency on small-model single-token decode.
    try @import("model_prefill_layout.zig").checkForwardContext(self.pos, rows, self.max_context);
    if (self.auto_api and self.ctx.has_metal4) {
        if (rows > 1 or (self.c.arch == .qwen35_hybrid and self.c.num_layers >= 48)) {
            self.ctx.api = .metal4_device;
        } else {
            self.ctx.api = .metal3_serial;
        }
    }
    if (self.c.arch == .ergo) {
        return self.executeErgo(rows, want_logits, all_row_logits, t_start);
    }
    if (self.c.arch == .nemotron_h) {
        return self.executeNemotronH(rows, want_logits, commit_immediately, all_row_logits, need_full_logits, is_tree, t_start);
    }
    const c = self.c;
    const commit_every: usize = if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
    const gdn_qkv_dim: u32 = @intCast(c.gdnQkvDim());
    const gdn_val_dim: u32 = @intCast(c.gdnValDim());
    const gdn_all_stride: u32 = @intCast(c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads);
    const attn_qkv_stride: u32 = @intCast(c.qProjOut() + 2 * c.kvProjOut());

    const use_fused_gdn_1 = (rows == 1 and commit_immediately and Model.use_fused_1 and c.numLinearLayers() > 0 and !self.tape_capture);
    const use_qmv_fused_1 = (rows == 1 and Model.use_qmv_1 and Model.use_fused_1);
    const use_res_fusion = use_qmv_fused_1 and !c.has_post_norms and !c.conv_bias;
    const norm_sums_stride: u32 = if (rows == 1 and Model.use_qmv_1) 0 else self.sums_stride;

    const total_hist: u32 = 3 + rows;
    const hist_src0 = total_hist - 3;
    const hist_src1 = total_hist - 2;
    const hist_src2 = total_hist - 1;

    const scan_pso = if (scan_slots == 0)
        self.p.gdn_scan_1
    else if (scan_slots <= 2)
        self.p.gdn_scan_2
    else if (scan_slots <= 4)
        self.p.gdn_scan_4
    else
        self.p.gdn_scan_8;

    var cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // 1. Embedding lookup -> h_buf (+ optional Gemma embed_scale = sqrt(hidden_size))
    self.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), rows);
    enc.barrier();
    if (c.embed_scale != 1.0) {
        const cnt: u32 = @intCast(@as(usize, rows) * c.hidden_size);
        enc.setPipeline(self.p.scale_bf16);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setValue(ScaleParams{ .count = cnt, .scale = c.embed_scale }, 1);
        enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }
    if (self.splice_embs_ref) |vref| {
        enc.setPipeline(self.p.splice_vision_embs);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(vref, 1);
        enc.setBuffer(self.splice_idx_buf, 0, 2);
        enc.setValue(SpliceParams{ .rows = rows, .hidden = @intCast(c.hidden_size) }, 3);
        enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    // 2. Layer 0 input_layernorm (+ group sums when rows > 1) -> normed_buf, sums_buf
    if (use_qmv_fused_1) {
        self.dispatchRmsNorm1(&enc, self.h_buf.view(0), self.w.layers[0].input_norm, self.normed_buf.view(0));
    } else {
        enc.setPipeline(self.p.rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.w.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(NormParams{
            .rows = rows,
            .hidden = @intCast(c.hidden_size),
            .sums_stride = self.sums_stride,
            .eps = c.rms_eps,
        }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();

    const cur_max_seq: u32 = self.pos + rows;

    var f: Fwd = .{ .c = &self.c, .gdn_qkv_dim = gdn_qkv_dim, .gdn_val_dim = gdn_val_dim, .gdn_all_stride = gdn_all_stride, .attn_qkv_stride = attn_qkv_stride, .use_fused_gdn_1 = use_fused_gdn_1, .use_qmv_fused_1 = use_qmv_fused_1, .use_res_fusion = use_res_fusion, .norm_sums_stride = norm_sums_stride, .hist_src0 = hist_src0, .hist_src1 = hist_src1, .hist_src2 = hist_src2, .scan_pso = scan_pso, .cur_max_seq = cur_max_seq, .rows = rows, .want_logits = want_logits, .commit_immediately = commit_immediately, .all_row_logits = all_row_logits, .is_tree = is_tree, .scan_slots = scan_slots };
    for (0..c.num_layers) |li| {
        const lw = self.w.layers[li];

        if (lw.kind == .linear) {
            self.layerGdn(&f, &enc, li, lw);
        } else if (lw.kind == .short_conv) {
            self.layerShortConv(&f, &enc, li, lw);
        } else if (c.use_mla) {
            self.layerMla(&f, &enc, li, lw);
        } else {
            self.layerAttention(&f, &enc, li, lw);
        }

        self.postAttention(&f, &enc, li, lw);

        if (lw.is_moe) {
            self.mlpMoe(&f, &enc, li, lw);
        } else {
            self.mlpDense(&f, &enc, li, lw);
        }

        self.postMlp(&f, &enc, li, lw);

        if ((li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
            enc.updateFence(self.fence);
            enc.end();
            cb.commit();
            cb = self.ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            enc.waitFence(self.fence);
        }
    }

    // 3. LM Head (+ optional final_logit_softcap) + Batched Multi-Core Argmax
    if (want_logits) {
        const logit_rows: u32 = if (all_row_logits) rows else 1;
        if (logit_rows == 1 and use_qmv_fused_1 and !need_full_logits and c.final_logit_softcap == 0.0 and self.w.lm_head.isQk4()) {
            // Super-fused LM Head + Stage-1 Argmax: eliminates 496 KB logits write/read + argmax_stage1!
            const lm_qk = self.w.lm_head.qk4;
            const lm_tiles: u32 = @intCast(lm_qk.tiles());
            enc.setPipeline(self.p.qmv_1_argmax);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(lm_qk.ref, 1);
            enc.setBuffer(self.argmax_val_buf, 0, 2);
            enc.setBuffer(self.argmax_idx_buf, 0, 3);
            enc.setValue(QkParams{
                .M = 1,
                .K = @intCast(lm_qk.k),
                .N = @intCast(c.vocab_size),
                .G = @intCast(lm_qk.groups()),
                .first_row = 0,
                .sums_stride = 0,
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = lm_tiles, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = 1 };
            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else if (logit_rows == 1 and use_qmv_fused_1 and !need_full_logits and c.final_logit_softcap == 0.0 and self.w.lm_head == .affine and (self.w.lm_head.affine.bits == 6 or self.w.lm_head.affine.bits == 8) and self.w.lm_head.affine.k % 64 == 0 and (self.w.lm_head.affine.gs == 32 or self.w.lm_head.affine.gs == 64 or self.w.lm_head.affine.gs == 128)) {
            const lm_aff = self.w.lm_head.affine;
            const lm_tiles: u32 = @intCast((c.vocab_size + 31) / 32);
            enc.setPipeline(if (lm_aff.bits == 6) self.p.qmv_1_u6_argmax else self.p.qmv_1_u8_argmax);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(lm_aff.codes, 1);
            enc.setRef(lm_aff.scales, 2);
            enc.setRef(lm_aff.biases, 3);
            enc.setBuffer(self.argmax_val_buf, 0, 4);
            enc.setBuffer(self.argmax_idx_buf, 0, 5);
            enc.setValue(AffineParams{
                .rows = 1,
                .N = @intCast(c.vocab_size),
                .K = lm_aff.k,
                .ldx = lm_aff.k,
                .ldo = @intCast(c.vocab_size),
                .bits = lm_aff.bits,
                .gs = lm_aff.gs,
                .sb_dtype = @backingInt(lm_aff.sb_dtype),
                .add_res = 0,
            }, 6);
            enc.dispatchGroups(.{ .width = lm_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = 1 };
            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            self.dispatchQk(&enc, self.normed_buf.view(0), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
            enc.barrier();

            if (c.final_logit_softcap > 0.0) {
                const lcnt: u32 = @intCast(@as(usize, logit_rows) * c.vocab_size);
                enc.setPipeline(self.p.logit_softcap);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setValue(SoftcapParams{ .count = lcnt, .cap = c.final_logit_softcap }, 1);
                enc.dispatchThreads(.{ .width = lcnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }

            const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
            enc.setPipeline(self.p.argmax_stage1);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.argmax_val_buf, 0, 1);
            enc.setBuffer(self.argmax_idx_buf, 0, 2);
            enc.setValue(ap, 3);
            enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    }

    enc.end();
    cb.commit();
    const encode_ms = nowMs() - t_start;

    try self.ctx.waitIdle();
    if (use_fused_gdn_1) {
        std.mem.swap(Buffer, &self.gdn_hist_buf, &self.gdn_hist_alt_buf);
    }
    const wall_ms = nowMs() - t_start;
    self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
}
