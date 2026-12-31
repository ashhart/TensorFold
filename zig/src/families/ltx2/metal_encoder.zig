//! Metal Gemma 4 12B text encoder, FeatureExtractorV2, and dual Embeddings1DConnectors for LTX-2.5.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("core").checkpoint_metal;
const bf16 = @import("core").bf16_round;
const tokenizer_mod = @import("tokenizer");
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const sampler = @import("sampler.zig");
const mk = @import("metal_kernels.zig");
const Ref = mk.Ref;

pub const GemmaDebug = struct {
    h0: ?[]f32 = null,
    h1: ?[]f32 = null,
    h6: ?[]f32 = null,
    h48: ?[]f32 = null,
};

pub const FeatureOutputs = struct {
    v_feats: mtl.Buffer,
    a_feats: mtl.Buffer,

    pub fn deinit(self: *FeatureOutputs) void {
        self.v_feats.deinit();
        self.a_feats.deinit();
        self.* = undefined;
    }
};

pub const ContextOutputs = struct {
    v_ctx: mtl.Buffer,
    a_ctx: mtl.Buffer,

    pub fn deinit(self: *ContextOutputs) void {
        self.v_ctx.deinit();
        self.a_ctx.deinit();
        self.* = undefined;
    }
};

/// Tokenizes `prompt` using the `tokenizer_json` blob embedded inside Gemma 4 safetensors.
pub fn tokenizePrompt(a: std.mem.Allocator, io: std.Io, gemma_path: []const u8, prompt: []const u8) !sampler.PromptTokens {
    var tf = try ckpt.TensorFile.openPrefixes(a, io, gemma_path, &.{"tokenizer_json"});
    defer tf.close(io);
    const json_bytes = try tf.requireU8Bytes("tokenizer_json");
    var tok = try tokenizer_mod.parse(a, json_bytes);
    defer tok.deinit();
    const raw = try tok.encode(a, prompt);
    defer a.free(raw);
    return sampler.formatPromptTokens(raw);
}

const GemmaLayer = struct {
    input_norm: Ref,
    q_proj: Ref,
    k_proj: Ref,
    v_proj: ?Ref,
    o_proj: Ref,
    q_norm: Ref,
    k_norm: Ref,
    post_attn_norm: Ref,
    pre_ff_norm: Ref,
    gate_proj: Ref,
    up_proj: Ref,
    down_proj: Ref,
    post_ff_norm: Ref,
    layer_scalar: Ref,
};

fn reqRef(c: *const ck.Checkpoint, name: []const u8, expected: []const usize) !Ref {
    const t = try c.get(name);
    if (t.dtype != .bf16 or t.rank != expected.len or !std.mem.eql(usize, t.shape[0..t.rank], expected)) {
        std.log.err("ltx2 encoder: bad tensor {s}: {t} {any}", .{ name, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }
    return .{ .buf = t.buffer, .off = t.offset };
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// Runs Gemma 4 12B BF16 prefill + FeatureExtractorV2, returning GPU buffers [1024, 4096] and [1024, 2048].
pub fn runGemma4AndExtract(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    gemma_path: []const u8,
    ids_u32: []const u32,
    mask_u8: []const u8,
    debug: ?*GemmaDebug,
) !FeatureOutputs {
    const seq = cfg.gemma4.max_tokens;
    const dim = cfg.gemma4.hidden;
    const inter = cfg.gemma4.intermediate;
    const n_layers = cfg.gemma4.layers;
    std.debug.assert(ids_u32.len == seq and mask_u8.len == seq);

    const path_z = try a.dupeSentinel(u8, gemma_path, 0);
    defer a.free(path_z);

    var ckp = ck.Checkpoint.init(a);
    defer ckp.deinit();
    try ckp.addFileSplitPrefixes(device, path_z, "", &.{ "model.", "text_embedding_projection." }, null);

    const embed_w = try reqRef(&ckp, "model.embed_tokens.weight", &.{ cfg.gemma4.vocab, dim });
    const final_norm = try reqRef(&ckp, "model.norm.weight", &.{dim});
    const v_agg_w = try reqRef(&ckp, "text_embedding_projection.video_aggregate_embed.weight", &.{ cfg.dit.v_dim, dim * (n_layers + 1) });
    const v_agg_b = try reqRef(&ckp, "text_embedding_projection.video_aggregate_embed.bias", &.{cfg.dit.v_dim});
    const a_agg_w = try reqRef(&ckp, "text_embedding_projection.audio_aggregate_embed.weight", &.{ cfg.dit.a_dim, dim * (n_layers + 1) });
    const a_agg_b = try reqRef(&ckp, "text_embedding_projection.audio_aggregate_embed.bias", &.{cfg.dit.a_dim});

    var layers: [n_layers]GemmaLayer = undefined;
    var nb: [128]u8 = undefined;
    for (0..n_layers) |i| {
        const global = cfg.gemma4.isGlobal(i);
        const hd: usize = if (global) cfg.gemma4.global_dim else cfg.gemma4.sliding_dim;
        const n_kv: usize = if (global) cfg.gemma4.global_kv_heads else cfg.gemma4.sliding_kv_heads;
        const q_dim = cfg.gemma4.heads * hd;
        const kv_dim = n_kv * hd;
        layers[i] = .{
            .input_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.input_layernorm.weight", .{i}), &.{dim}),
            .q_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.q_proj.weight", .{i}), &.{ q_dim, dim }),
            .k_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.k_proj.weight", .{i}), &.{ kv_dim, dim }),
            .v_proj = if (global) null else try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.v_proj.weight", .{i}), &.{ kv_dim, dim }),
            .o_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.o_proj.weight", .{i}), &.{ dim, q_dim }),
            .q_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.q_norm.weight", .{i}), &.{hd}),
            .k_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.self_attn.k_norm.weight", .{i}), &.{hd}),
            .post_attn_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{i}), &.{dim}),
            .pre_ff_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.pre_feedforward_layernorm.weight", .{i}), &.{dim}),
            .gate_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.mlp.gate_proj.weight", .{i}), &.{ inter, dim }),
            .up_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.mlp.up_proj.weight", .{i}), &.{ inter, dim }),
            .down_proj = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.mlp.down_proj.weight", .{i}), &.{ dim, inter }),
            .post_ff_norm = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.post_feedforward_layernorm.weight", .{i}), &.{dim}),
            .layer_scalar = try reqRef(&ckp, fmtName(&nb, "model.layers.{d}.layer_scalar", .{i}), &.{1}),
        };
    }

    var mask_u32: [seq]u32 = undefined;
    for (mask_u8, 0..) |m, idx| mask_u32[idx] = if (m != 0) 1 else 0;
    const ids_buf = try mk.uploadSlice(device, u32, ids_u32);
    defer ids_buf.deinit();
    const mask_buf = try mk.uploadSlice(device, u32, &mask_u32);
    defer mask_buf.deinit();

    var s_rope = try rope.gemma4Rope(a, seq, cfg.gemma4.sliding_dim, cfg.gemma4.sliding_theta, 1.0);
    defer s_rope.deinit(a);
    var g_rope = try rope.gemma4Rope(a, seq, cfg.gemma4.global_dim, cfg.gemma4.global_theta, cfg.gemma4.global_partial_rotary);
    defer g_rope.deinit(a);
    const scos_buf = try mk.uploadSlice(device, u16, s_rope.cos_bf16);
    defer scos_buf.deinit();
    const ssin_buf = try mk.uploadSlice(device, u16, s_rope.sin_bf16);
    defer ssin_buf.deinit();
    const gcos_buf = try mk.uploadSlice(device, u16, g_rope.cos_bf16);
    defer gcos_buf.deinit();
    const gsin_buf = try mk.uploadSlice(device, u16, g_rope.sin_bf16);
    defer gsin_buf.deinit();

    const layer_bytes = seq * dim * 2;
    const stacked_buf = try mk.allocBuf(device, (n_layers + 1) * layer_bytes);
    defer stacked_buf.deinit();
    const norm_buf = try mk.allocBuf(device, layer_bytes);
    defer norm_buf.deinit();
    const mid_buf = try mk.allocBuf(device, layer_bytes);
    defer mid_buf.deinit();
    const q_buf = try mk.allocBuf(device, seq * cfg.gemma4.heads * cfg.gemma4.global_dim * 2);
    defer q_buf.deinit();
    const k_buf = try mk.allocBuf(device, seq * cfg.gemma4.sliding_kv_heads * cfg.gemma4.sliding_dim * 2);
    defer k_buf.deinit();
    const v_buf = try mk.allocBuf(device, seq * cfg.gemma4.sliding_kv_heads * cfg.gemma4.sliding_dim * 2);
    defer v_buf.deinit();
    const attn_buf = try mk.allocBuf(device, seq * cfg.gemma4.heads * cfg.gemma4.global_dim * 2);
    defer attn_buf.deinit();
    const gate_buf = try mk.allocBuf(device, seq * inter * 2);
    defer gate_buf.deinit();
    const up_buf = try mk.allocBuf(device, seq * inter * 2);
    defer up_buf.deinit();

    const ids_ref = Ref{ .buf = ids_buf };
    const mask_ref = Ref{ .buf = mask_buf };
    const stacked_ref = Ref{ .buf = stacked_buf };
    const norm_ref = Ref{ .buf = norm_buf };
    const mid_ref = Ref{ .buf = mid_buf };
    const q_ref = Ref{ .buf = q_buf };
    const k_ref = Ref{ .buf = k_buf };
    const v_ref = Ref{ .buf = v_buf };
    const attn_ref = Ref{ .buf = attn_buf };
    const gate_ref = Ref{ .buf = gate_buf };
    const up_ref = Ref{ .buf = up_buf };

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const EmbP = extern struct { rows: u32, width: u32, vocab: u32, scale: f32 };
        mk.Kernels.bind(e, k.g4("ltx2_g4_embed_scale"), &.{ ids_ref, embed_w, stacked_ref }, EmbP{
            .rows = seq,
            .width = dim,
            .vocab = cfg.gemma4.vocab,
            .scale = @sqrt(@as(f32, @floatFromInt(dim))),
        });
        e.dispatchThreads(mtl.Size.of(dim, seq, 1), mtl.Size.of(256, 1, 1));
        e.end();
        try mk.commitAndWait(cb);
    }

    const QkP = extern struct { seq_len: u32, n_q: u32, n_kv: u32, head_dim: u32, k_eq_v: u32, eps: f32 };
    const AttnP = extern struct { seq_len: u32, n_q: u32, n_kv: u32, head_dim: u32, window: u32, scale: f32 };
    const ResP = extern struct { count: u32, apply_scalar: u32 };

    // Execute in 6-layer command buffers so the GPU never hits a watchdog timeout.
    var l0: usize = 0;
    while (l0 < n_layers) : (l0 += 6) {
        const l1 = @min(l0 + 6, n_layers);
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        for (l0..l1) |i| {
            const ly = layers[i];
            const global = cfg.gemma4.isGlobal(i);
            const hd: usize = if (global) cfg.gemma4.global_dim else cfg.gemma4.sliding_dim;
            const n_kv: usize = if (global) cfg.gemma4.global_kv_heads else cfg.gemma4.sliding_kv_heads;
            const q_dim = cfg.gemma4.heads * hd;
            const kv_dim = n_kv * hd;
            const h_in = stacked_ref.at(i * layer_bytes);
            const h_out = if (i + 1 < n_layers) stacked_ref.at((i + 1) * layer_bytes) else norm_ref;

            k.rmsNorm(e, h_in, ly.input_norm, norm_ref, seq, dim, cfg.gemma4.eps);
            k.gemmBf16(e, norm_ref, ly.q_proj, null, q_ref, seq, q_dim, dim);
            k.gemmBf16(e, norm_ref, ly.k_proj, null, k_ref, seq, kv_dim, dim);
            if (ly.v_proj) |vp| k.gemmBf16(e, norm_ref, vp, null, v_ref, seq, kv_dim, dim);

            const cos_r = Ref{ .buf = if (global) gcos_buf else scos_buf };
            const sin_r = Ref{ .buf = if (global) gsin_buf else ssin_buf };
            mk.Kernels.bind(e, k.g4("ltx2_g4_qk_rope_vnorm"), &.{
                q_ref, k_ref, v_ref, ly.q_norm, ly.k_norm, cos_r, sin_r,
            }, QkP{
                .seq_len = seq,
                .n_q = cfg.gemma4.heads,
                .n_kv = @intCast(n_kv),
                .head_dim = @intCast(hd),
                .k_eq_v = @intFromBool(global),
                .eps = cfg.gemma4.eps,
            });
            e.dispatchGroups(mtl.Size.of(seq, cfg.gemma4.heads + n_kv, 1), mtl.Size.of(256, 1, 1));

            mk.Kernels.bind(e, k.g4("ltx2_g4_causal_attn"), &.{ q_ref, k_ref, v_ref, mask_ref, attn_ref }, AttnP{
                .seq_len = seq,
                .n_q = cfg.gemma4.heads,
                .n_kv = @intCast(n_kv),
                .head_dim = @intCast(hd),
                .window = if (global) 0 else cfg.gemma4.sliding_window,
                .scale = 1.0,
            });
            e.dispatchGroups(mtl.Size.of(seq, cfg.gemma4.heads, 1), mtl.Size.of(256, 1, 1));

            k.gemmBf16(e, attn_ref, ly.o_proj, null, norm_ref, seq, dim, q_dim);
            k.rmsNorm(e, norm_ref, ly.post_attn_norm, norm_ref, seq, dim, cfg.gemma4.eps);
            mk.Kernels.bind(e, k.g4("ltx2_g4_add_scale_residual"), &.{ h_in, norm_ref, k.dummyRef(), mid_ref }, ResP{
                .count = seq * dim,
                .apply_scalar = 0,
            });
            e.dispatchThreads(mtl.Size.of(seq * dim, 1, 1), mtl.Size.of(256, 1, 1));

            k.rmsNorm(e, mid_ref, ly.pre_ff_norm, norm_ref, seq, dim, cfg.gemma4.eps);
            k.gemmBf16(e, norm_ref, ly.gate_proj, null, gate_ref, seq, inter, dim);
            k.gemmBf16(e, norm_ref, ly.up_proj, null, up_ref, seq, inter, dim);
            mk.Kernels.bind(e, k.g4("ltx2_g4_geglu"), &.{ gate_ref, up_ref, gate_ref }, @as(u32, seq * inter));
            e.dispatchThreads(mtl.Size.of(seq * inter, 1, 1), mtl.Size.of(256, 1, 1));
            k.gemmBf16(e, gate_ref, ly.down_proj, null, norm_ref, seq, dim, inter);
            k.rmsNorm(e, norm_ref, ly.post_ff_norm, norm_ref, seq, dim, cfg.gemma4.eps);
            mk.Kernels.bind(e, k.g4("ltx2_g4_add_scale_residual"), &.{ mid_ref, norm_ref, ly.layer_scalar, h_out }, ResP{
                .count = seq * dim,
                .apply_scalar = 1,
            });
            e.dispatchThreads(mtl.Size.of(seq * dim, 1, 1), mtl.Size.of(256, 1, 1));
            if (i + 1 == n_layers) {
                k.rmsNorm(e, h_out, final_norm, stacked_ref.at(n_layers * layer_bytes), seq, dim, cfg.gemma4.eps);
            }
        }
        e.end();
        try mk.commitAndWait(cb);
    }

    if (debug) |dbg| {
        copyLayerF32(stacked_ref.at(0 * layer_bytes), seq * dim, dbg.h0);
        copyLayerF32(stacked_ref.at(1 * layer_bytes), seq * dim, dbg.h1);
        copyLayerF32(stacked_ref.at(6 * layer_bytes), seq * dim, dbg.h6);
        copyLayerF32(stacked_ref.at(48 * layer_bytes), seq * dim, dbg.h48);
    }

    // FeatureExtractorV2: norm + flatten [1024, 188160] + rescale + video/audio aggregate projections.
    const flat_dim = dim * (n_layers + 1);
    const flat_buf = try mk.allocBuf(device, seq * flat_dim * 2);
    defer flat_buf.deinit();
    const flat_ref = Ref{ .buf = flat_buf };
    const v_feats = try mk.allocBuf(device, seq * cfg.dit.v_dim * 2);
    errdefer v_feats.deinit();
    const a_feats = try mk.allocBuf(device, seq * cfg.dit.a_dim * 2);
    errdefer a_feats.deinit();

    const FeatP = extern struct { seq_len: u32, layers: u32, dim: u32, eps: f32, scale: f32 };
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    mk.Kernels.bind(e, k.g4("ltx2_g4_feat_extract_v2"), &.{ stacked_ref, mask_ref, flat_ref }, FeatP{
        .seq_len = seq,
        .layers = n_layers + 1,
        .dim = dim,
        .eps = cfg.gemma4.eps,
        .scale = @sqrt(@as(f32, @floatFromInt(cfg.dit.v_dim)) / @as(f32, @floatFromInt(dim))),
    });
    e.dispatchGroups(mtl.Size.of(seq, n_layers + 1, 1), mtl.Size.of(256, 1, 1));
    k.gemmBf16(e, flat_ref, v_agg_w, v_agg_b, .{ .buf = v_feats }, seq, cfg.dit.v_dim, flat_dim);

    mk.Kernels.bind(e, k.g4("ltx2_g4_feat_extract_v2"), &.{ stacked_ref, mask_ref, flat_ref }, FeatP{
        .seq_len = seq,
        .layers = n_layers + 1,
        .dim = dim,
        .eps = cfg.gemma4.eps,
        .scale = @sqrt(@as(f32, @floatFromInt(cfg.dit.a_dim)) / @as(f32, @floatFromInt(dim))),
    });
    e.dispatchGroups(mtl.Size.of(seq, n_layers + 1, 1), mtl.Size.of(256, 1, 1));
    k.gemmBf16(e, flat_ref, a_agg_w, a_agg_b, .{ .buf = a_feats }, seq, cfg.dit.a_dim, flat_dim);
    e.end();
    try mk.commitAndWait(cb);

    return .{ .v_feats = v_feats, .a_feats = a_feats };
}

fn copyLayerF32(src: Ref, n: usize, dst_opt: ?[]f32) void {
    const dst = dst_opt orelse return;
    const raw = src.constSlice(u16, n);
    for (raw, dst) |v, *o| o.* = bf16.value(v);
}

const ConnBlock = struct {
    to_q_w: Ref,
    to_q_b: Ref,
    to_k_w: Ref,
    to_k_b: Ref,
    to_v_w: Ref,
    to_v_b: Ref,
    q_norm: Ref,
    k_norm: Ref,
    gate_w: Ref,
    gate_b: Ref,
    out_w: Ref,
    out_b: Ref,
    ff0_w: Ref,
    ff0_b: Ref,
    ff2_w: Ref,
    ff2_b: Ref,
};

/// Runs one Embeddings1DConnector (video D=4096 or audio D=2048) using weights inside the DiT checkpoint.
pub fn runConnector(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    dit_ckp: *const ck.Checkpoint,
    prefix: []const u8,
    feats_buf: mtl.Buffer,
    mask_u8: []const u8,
    dim: usize,
    heads: usize,
) !mtl.Buffer {
    const seq = cfg.gemma4.max_tokens;
    const hd = dim / heads;
    const ff_dim = dim * 4;
    var nb: [160]u8 = undefined;

    const regs = try reqRef(dit_ckp, fmtName(&nb, "{s}.learnable_registers", .{prefix}), &.{ cfg.dit.connector_registers, dim });
    var blocks: [cfg.dit.connector_layers]ConnBlock = undefined;
    for (0..cfg.dit.connector_layers) |i| {
        const bp = fmtName(&nb, "{s}.transformer_1d_blocks.{d}", .{ prefix, i });
        var tb: [192]u8 = undefined;
        blocks[i] = .{
            .to_q_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_q.weight", .{bp}), &.{ dim, dim }),
            .to_q_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_q.bias", .{bp}), &.{dim}),
            .to_k_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_k.weight", .{bp}), &.{ dim, dim }),
            .to_k_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_k.bias", .{bp}), &.{dim}),
            .to_v_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_v.weight", .{bp}), &.{ dim, dim }),
            .to_v_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_v.bias", .{bp}), &.{dim}),
            .q_norm = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.q_norm.weight", .{bp}), &.{dim}),
            .k_norm = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.k_norm.weight", .{bp}), &.{dim}),
            .gate_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_gate_logits.weight", .{bp}), &.{ heads, dim }),
            .gate_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_gate_logits.bias", .{bp}), &.{heads}),
            .out_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_out.0.weight", .{bp}), &.{ dim, dim }),
            .out_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.attn1.to_out.0.bias", .{bp}), &.{dim}),
            .ff0_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.ff.net.0.proj.weight", .{bp}), &.{ ff_dim, dim }),
            .ff0_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.ff.net.0.proj.bias", .{bp}), &.{ff_dim}),
            .ff2_w = try reqRef(dit_ckp, fmtName(&tb, "{s}.ff.net.2.weight", .{bp}), &.{ dim, ff_dim }),
            .ff2_b = try reqRef(dit_ckp, fmtName(&tb, "{s}.ff.net.2.bias", .{bp}), &.{dim}),
        };
    }

    var mask_u32: [seq]u32 = undefined;
    for (mask_u8, 0..) |m, idx| mask_u32[idx] = if (m != 0) 1 else 0;
    const mask_buf = try mk.uploadSlice(device, u32, &mask_u32);
    defer mask_buf.deinit();

    var cr = try rope.connector1dRope(a, seq, dim, heads);
    defer cr.deinit(a);
    const cos_buf = try mk.uploadSlice(device, u16, cr.cos_bf16);
    defer cos_buf.deinit();
    const sin_buf = try mk.uploadSlice(device, u16, cr.sin_bf16);
    defer sin_buf.deinit();

    const h_buf = try mk.allocBuf(device, seq * dim * 2);
    errdefer h_buf.deinit();
    const norm_buf = try mk.allocBuf(device, seq * dim * 2);
    defer norm_buf.deinit();
    const q_buf = try mk.allocBuf(device, seq * dim * 2);
    defer q_buf.deinit();
    const k_buf = try mk.allocBuf(device, seq * dim * 2);
    defer k_buf.deinit();
    const v_buf = try mk.allocBuf(device, seq * dim * 2);
    defer v_buf.deinit();
    const attn_buf = try mk.allocBuf(device, seq * dim * 2);
    defer attn_buf.deinit();
    const gate_buf = try mk.allocBuf(device, seq * heads * 2);
    defer gate_buf.deinit();
    const ff_buf = try mk.allocBuf(device, seq * ff_dim * 2);
    defer ff_buf.deinit();

    const h_r = Ref{ .buf = h_buf };
    const n_r = Ref{ .buf = norm_buf };
    const q_r = Ref{ .buf = q_buf };
    const k_r = Ref{ .buf = k_buf };
    const v_r = Ref{ .buf = v_buf };
    const a_r = Ref{ .buf = attn_buf };
    const g_r = Ref{ .buf = gate_buf };
    const f_r = Ref{ .buf = ff_buf };
    const cos_r = Ref{ .buf = cos_buf };
    const sin_r = Ref{ .buf = sin_buf };

    const PackP = extern struct { seq_len: u32, dim: u32, num_regs: u32 };
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    mk.Kernels.bind(e, k.dit("ltx2_connector_pack_registers"), &.{
        .{ .buf = feats_buf }, .{ .buf = mask_buf }, regs, h_r,
    }, PackP{ .seq_len = seq, .dim = @intCast(dim), .num_regs = cfg.dit.connector_registers });
    e.dispatchGroups(mtl.Size.of(seq, 1, 1), mtl.Size.of(256, 1, 1));

    for (blocks) |b| {
        k.rmsNormNoWeight(e, h_r, n_r, seq, dim, cfg.dit.eps);
        k.gemmBf16(e, n_r, b.to_q_w, b.to_q_b, q_r, seq, dim, dim);
        k.gemmBf16(e, n_r, b.to_k_w, b.to_k_b, k_r, seq, dim, dim);
        k.gemmBf16(e, n_r, b.to_v_w, b.to_v_b, v_r, seq, dim, dim);
        k.rmsNorm(e, q_r, b.q_norm, q_r, seq, dim, cfg.dit.eps);
        k.rmsNorm(e, k_r, b.k_norm, k_r, seq, dim, cfg.dit.eps);
        k.splitRope(e, q_r, cos_r, sin_r, seq, heads, hd, heads);
        k.splitRope(e, k_r, cos_r, sin_r, seq, heads, hd, heads);
        k.bidirAttn(e, q_r, k_r, v_r, a_r, seq, seq, heads, heads, hd);
        k.gemmBf16(e, n_r, b.gate_w, b.gate_b, g_r, seq, heads, dim);
        k.headGate(e, a_r, g_r, seq, heads, hd);
        k.gemmBf16(e, a_r, b.out_w, b.out_b, q_r, seq, dim, dim);
        k.addBf16(e, h_r, q_r, h_r, seq * dim);

        k.rmsNormNoWeight(e, h_r, n_r, seq, dim, cfg.dit.eps);
        k.gemmBf16(e, n_r, b.ff0_w, b.ff0_b, f_r, seq, ff_dim, dim);
        k.geluTanh(e, f_r, seq * ff_dim);
        k.gemmBf16(e, f_r, b.ff2_w, b.ff2_b, q_r, seq, dim, ff_dim);
        k.addBf16(e, h_r, q_r, h_r, seq * dim);
    }

    k.rmsNormNoWeight(e, h_r, h_r, seq, dim, cfg.dit.eps);
    e.end();
    try mk.commitAndWait(cb);
    return h_buf;
}
