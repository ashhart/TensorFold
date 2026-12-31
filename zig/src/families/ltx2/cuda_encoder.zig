//! CUDA Gemma 4 12B text encoder, FeatureExtractorV2, and dual Embeddings1DConnectors for LTX-2.5.
const std = @import("std");
const cuda = @import("cuda");
const bf16 = @import("core").bf16_round;
const tokenizer_mod = @import("tokenizer");
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const sampler = @import("sampler.zig");
const ck = @import("cuda_kernels.zig");
const res = @import("cuda_residency.zig");

pub const GemmaDebug = struct {
    h0: ?[]f32 = null,
    h1: ?[]f32 = null,
    h6: ?[]f32 = null,
    h48: ?[]f32 = null,
    v_feats: ?[]f32 = null,
    a_feats: ?[]f32 = null,
};

/// Host-side BF16 text context embeddings returned after unloading Phase 1 encoder and connector VRAM.
pub const TextEmbeddings = struct {
    v_ctx: []u16,
    a_ctx: []u16,
    gemma_mode: res.ResolvedMode,

    pub fn deinit(self: *TextEmbeddings, a: std.mem.Allocator) void {
        a.free(self.v_ctx);
        a.free(self.a_ctx);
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

fn uploadTensor(d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, shape);
    return cuda.DeviceBuffer.fromHost(d, tv.bytes);
}

fn downloadBf16AsF32(gpa: std.mem.Allocator, d: *const cuda.Driver, src: u64, dst_opt: ?[]f32) !void {
    const dst = dst_opt orelse return;
    const tmp = try gpa.alloc(u16, dst.len);
    defer gpa.free(tmp);
    try cuda.memory.download(d, src, std.mem.sliceAsBytes(tmp));
    for (tmp, dst) |bits, *o| o.* = bf16.value(bits);
}

const GemmaSlots = enum(usize) {
    in_ln = 0,
    q_proj = 1,
    k_proj = 2,
    o_proj = 3,
    q_norm = 4,
    k_norm = 5,
    post_attn_ln = 6,
    pre_ff_ln = 7,
    gate_proj = 8,
    up_proj = 9,
    down_proj = 10,
    post_ff_ln = 11,
    layer_scalar = 12,
    v_proj = 13,
};

fn buildGemmaBank(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    mode: res.Mode,
    tf: *const ckpt.TensorFile,
) !res.BlockBank {
    const n = cfg.gemma4.layers;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const blocks = try aa.alloc(res.BlockNames, n);
    for (0..n) |i| {
        const global = cfg.gemma4.isGlobal(i);
        const cnt: usize = if (global) 13 else 14;
        const names = try aa.alloc([]const u8, cnt);
        const p = try std.fmt.allocPrint(aa, "model.layers.{d}", .{i});
        names[@backingInt(GemmaSlots.in_ln)] = try std.fmt.allocPrint(aa, "{s}.input_layernorm.weight", .{p});
        names[@backingInt(GemmaSlots.q_proj)] = try std.fmt.allocPrint(aa, "{s}.self_attn.q_proj.weight", .{p});
        names[@backingInt(GemmaSlots.k_proj)] = try std.fmt.allocPrint(aa, "{s}.self_attn.k_proj.weight", .{p});
        names[@backingInt(GemmaSlots.o_proj)] = try std.fmt.allocPrint(aa, "{s}.self_attn.o_proj.weight", .{p});
        names[@backingInt(GemmaSlots.q_norm)] = try std.fmt.allocPrint(aa, "{s}.self_attn.q_norm.weight", .{p});
        names[@backingInt(GemmaSlots.k_norm)] = try std.fmt.allocPrint(aa, "{s}.self_attn.k_norm.weight", .{p});
        names[@backingInt(GemmaSlots.post_attn_ln)] = try std.fmt.allocPrint(aa, "{s}.post_attention_layernorm.weight", .{p});
        names[@backingInt(GemmaSlots.pre_ff_ln)] = try std.fmt.allocPrint(aa, "{s}.pre_feedforward_layernorm.weight", .{p});
        names[@backingInt(GemmaSlots.gate_proj)] = try std.fmt.allocPrint(aa, "{s}.mlp.gate_proj.weight", .{p});
        names[@backingInt(GemmaSlots.up_proj)] = try std.fmt.allocPrint(aa, "{s}.mlp.up_proj.weight", .{p});
        names[@backingInt(GemmaSlots.down_proj)] = try std.fmt.allocPrint(aa, "{s}.mlp.down_proj.weight", .{p});
        names[@backingInt(GemmaSlots.post_ff_ln)] = try std.fmt.allocPrint(aa, "{s}.post_feedforward_layernorm.weight", .{p});
        names[@backingInt(GemmaSlots.layer_scalar)] = try std.fmt.allocPrint(aa, "{s}.layer_scalar", .{p});
        if (!global) {
            names[@backingInt(GemmaSlots.v_proj)] = try std.fmt.allocPrint(aa, "{s}.self_attn.v_proj.weight", .{p});
        }
        blocks[i] = .{ .names = names };
    }
    return res.BlockBank.initFromSafetensors(gpa, d, ctx, mode, tf, blocks);
}

const RawFeatures = struct {
    v_feats: []u16,
    a_feats: []u16,
    gemma_mode: res.ResolvedMode,

    fn deinit(self: *RawFeatures, a: std.mem.Allocator) void {
        a.free(self.v_feats);
        a.free(self.a_feats);
        self.* = undefined;
    }
};

/// Runs Gemma 4 12B BF16 prefill + FeatureExtractorV2, unloading all 48 layers before aggregate projections.
fn runGemma4AndExtract(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    k: *ck.Kernels,
    mode: res.Mode,
    gemma_path: []const u8,
    ids_u32: []const u32,
    mask_u8: []const u8,
    debug: ?*GemmaDebug,
) !RawFeatures {
    const seq = cfg.gemma4.max_tokens;
    const dim = cfg.gemma4.hidden;
    const inter = cfg.gemma4.intermediate;
    const n_layers = cfg.gemma4.layers;
    const layer_bytes = seq * dim * 2;
    std.debug.assert(ids_u32.len == seq and mask_u8.len == seq);

    var tf = try ckpt.TensorFile.openPrefixes(gpa, io, gemma_path, &.{ "model.", "text_embedding_projection." });
    defer tf.close(io);

    // Gather 1024 embedding rows from host-mmap table to avoid uploading the 2.0 GiB vocab table.
    const embed_tv = try tf.requireTensor("model.embed_tokens.weight", .bf16, &.{ cfg.gemma4.vocab, dim });
    const row_bytes = dim * 2;
    const gathered = try gpa.alloc(u8, seq * row_bytes);
    defer gpa.free(gathered);
    for (ids_u32, 0..) |tok_id, t| {
        if (tok_id >= cfg.gemma4.vocab) return error.TokenOutOfRange;
        @memcpy(gathered[t * row_bytes ..][0..row_bytes], embed_tv.bytes[@as(usize, tok_id) * row_bytes ..][0..row_bytes]);
    }

    var hidden_all = try cuda.DeviceBuffer.alloc(d, (n_layers + 1) * layer_bytes);
    defer hidden_all.free();
    var mask_dev = try cuda.DeviceBuffer.fromHost(d, mask_u8);
    defer mask_dev.free();

    var gemma_mode: res.ResolvedMode = .resident;
    {
        var bank = try buildGemmaBank(gpa, d, ctx, mode, &tf);
        defer bank.deinit();
        gemma_mode = bank.mode;

        var final_norm = try uploadTensor(d, &tf, "model.norm.weight", &.{dim});
        defer final_norm.free();

        var s_rope = try rope.gemma4Rope(gpa, seq, cfg.gemma4.sliding_dim, cfg.gemma4.sliding_theta, 1.0);
        defer s_rope.deinit(gpa);
        var g_rope = try rope.gemma4Rope(gpa, seq, cfg.gemma4.global_dim, cfg.gemma4.global_theta, cfg.gemma4.global_partial_rotary);
        defer g_rope.deinit(gpa);

        var s_cos = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(s_rope.cos_bf16));
        defer s_cos.free();
        var s_sin = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(s_rope.sin_bf16));
        defer s_sin.free();
        var g_cos = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(g_rope.cos_bf16));
        defer g_cos.free();
        var g_sin = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(g_rope.sin_bf16));
        defer g_sin.free();

        var h_buf = try cuda.DeviceBuffer.fromHost(d, gathered);
        defer h_buf.free();
        var x_norm = try cuda.DeviceBuffer.alloc(d, layer_bytes);
        defer x_norm.free();
        var q_buf = try cuda.DeviceBuffer.alloc(d, seq * cfg.gemma4.heads * cfg.gemma4.global_dim * 2);
        defer q_buf.free();
        var k_buf = try cuda.DeviceBuffer.alloc(d, seq * cfg.gemma4.sliding_kv_heads * cfg.gemma4.sliding_dim * 2);
        defer k_buf.free();
        var v_buf = try cuda.DeviceBuffer.alloc(d, seq * cfg.gemma4.sliding_kv_heads * cfg.gemma4.sliding_dim * 2);
        defer v_buf.free();
        var attn_out = try cuda.DeviceBuffer.alloc(d, seq * cfg.gemma4.heads * cfg.gemma4.global_dim * 2);
        defer attn_out.free();
        var proj_out = try cuda.DeviceBuffer.alloc(d, layer_bytes);
        defer proj_out.free();
        var gate_buf = try cuda.DeviceBuffer.alloc(d, seq * inter * 2);
        defer gate_buf.free();
        var up_buf = try cuda.DeviceBuffer.alloc(d, seq * inter * 2);
        defer up_buf.free();

        try k.g4EmbedScale(stream, h_buf.ptr, 0, h_buf.ptr, seq, dim, @sqrt(@as(f32, @floatFromInt(dim))));
        try hidden_all.copyFrom(0, h_buf.ptr, layer_bytes, stream.handle);

        try bank.beginPass();
        for (0..n_layers) |i| {
            const global = cfg.gemma4.isGlobal(i);
            const hd: usize = if (global) cfg.gemma4.global_dim else cfg.gemma4.sliding_dim;
            const n_kv: usize = if (global) cfg.gemma4.global_kv_heads else cfg.gemma4.sliding_kv_heads;
            const q_dim = cfg.gemma4.heads * hd;
            const kv_dim = n_kv * hd;
            const win: usize = if (global) 0 else cfg.gemma4.sliding_window;
            const cs_ptr = if (global) g_cos.ptr else s_cos.ptr;
            const sn_ptr = if (global) g_sin.ptr else s_sin.ptr;

            const base = try bank.acquire(i, stream);
            const in_ln = bank.tensorPtr(base, i, @backingInt(GemmaSlots.in_ln));
            const q_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.q_proj));
            const k_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.k_proj));
            const o_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.o_proj));
            const qn_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.q_norm));
            const kn_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.k_norm));
            const post_a = bank.tensorPtr(base, i, @backingInt(GemmaSlots.post_attn_ln));
            const pre_f = bank.tensorPtr(base, i, @backingInt(GemmaSlots.pre_ff_ln));
            const gate_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.gate_proj));
            const up_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.up_proj));
            const down_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.down_proj));
            const post_f = bank.tensorPtr(base, i, @backingInt(GemmaSlots.post_ff_ln));
            const lsc = bank.tensorPtr(base, i, @backingInt(GemmaSlots.layer_scalar));

            try k.g4RmsNorm(stream, h_buf.ptr, in_ln, x_norm.ptr, seq, dim, cfg.gemma4.eps);
            try k.linearBf16(stream, x_norm.ptr, q_w, null, q_buf.ptr, seq, q_dim, dim);
            try k.linearBf16(stream, x_norm.ptr, k_w, null, k_buf.ptr, seq, kv_dim, dim);
            if (!global) {
                const v_w = bank.tensorPtr(base, i, @backingInt(GemmaSlots.v_proj));
                try k.linearBf16(stream, x_norm.ptr, v_w, null, v_buf.ptr, seq, kv_dim, dim);
            }
            try k.g4QkRopeVnorm(stream, q_buf.ptr, k_buf.ptr, v_buf.ptr, qn_w, kn_w, cs_ptr, sn_ptr, seq, cfg.gemma4.heads, n_kv, hd, global, cfg.gemma4.eps);
            try k.g4CausalAttn(stream, q_buf.ptr, k_buf.ptr, v_buf.ptr, mask_dev.ptr, attn_out.ptr, seq, cfg.gemma4.heads, n_kv, hd, win, 1.0);
            try k.linearBf16(stream, attn_out.ptr, o_w, null, proj_out.ptr, seq, dim, q_dim);
            try k.g4RmsNorm(stream, proj_out.ptr, post_a, x_norm.ptr, seq, dim, cfg.gemma4.eps);
            try k.g4AddScaleResidual(stream, h_buf.ptr, x_norm.ptr, 0, h_buf.ptr, seq * dim);

            try k.g4RmsNorm(stream, h_buf.ptr, pre_f, x_norm.ptr, seq, dim, cfg.gemma4.eps);
            try k.linearBf16(stream, x_norm.ptr, gate_w, null, gate_buf.ptr, seq, inter, dim);
            try k.linearBf16(stream, x_norm.ptr, up_w, null, up_buf.ptr, seq, inter, dim);
            try k.g4Geglu(stream, gate_buf.ptr, up_buf.ptr, gate_buf.ptr, seq * inter);
            try k.linearBf16(stream, gate_buf.ptr, down_w, null, proj_out.ptr, seq, dim, inter);
            try k.g4RmsNorm(stream, proj_out.ptr, post_f, x_norm.ptr, seq, dim, cfg.gemma4.eps);
            try k.g4AddScaleResidual(stream, h_buf.ptr, x_norm.ptr, lsc, h_buf.ptr, seq * dim);
            try bank.release(i, stream);

            if (i + 1 < n_layers) {
                try hidden_all.copyFrom((i + 1) * layer_bytes, h_buf.ptr, layer_bytes, stream.handle);
            } else {
                const dst48 = try hidden_all.at(n_layers * layer_bytes);
                try k.g4RmsNorm(stream, h_buf.ptr, final_norm.ptr, dst48, seq, dim, cfg.gemma4.eps);
            }
        }
        try stream.synchronize();
    }

    if (debug) |dbg| {
        try downloadBf16AsF32(gpa, d, try hidden_all.at(0), dbg.h0);
        try downloadBf16AsF32(gpa, d, try hidden_all.at(1 * layer_bytes), dbg.h1);
        try downloadBf16AsF32(gpa, d, try hidden_all.at(6 * layer_bytes), dbg.h6);
        try downloadBf16AsF32(gpa, d, try hidden_all.at(48 * layer_bytes), dbg.h48);
    }

    // All 48 Gemma 4 layers are now freed; run FeatureExtractorV2 sequentially for video then audio.
    const flat_dim = dim * (n_layers + 1);
    var feat_flat = try cuda.DeviceBuffer.alloc(d, seq * flat_dim * 2);
    defer feat_flat.free();

    const v_feats = try gpa.alloc(u16, seq * cfg.dit.v_dim);
    errdefer gpa.free(v_feats);
    {
        var vw = try uploadTensor(d, &tf, "text_embedding_projection.video_aggregate_embed.weight", &.{ cfg.dit.v_dim, flat_dim });
        defer vw.free();
        var vb = try uploadTensor(d, &tf, "text_embedding_projection.video_aggregate_embed.bias", &.{cfg.dit.v_dim});
        defer vb.free();
        var v_out = try cuda.DeviceBuffer.alloc(d, seq * cfg.dit.v_dim * 2);
        defer v_out.free();
        const v_scale = @sqrt(@as(f32, @floatFromInt(cfg.dit.v_dim)) / @as(f32, @floatFromInt(dim)));
        try k.g4FeatExtractV2(stream, hidden_all.ptr, mask_dev.ptr, feat_flat.ptr, n_layers + 1, seq, dim, cfg.gemma4.eps, v_scale);
        try k.linearBf16(stream, feat_flat.ptr, vw.ptr, vb.ptr, v_out.ptr, seq, cfg.dit.v_dim, flat_dim);
        try stream.synchronize();
        try v_out.download(0, std.mem.sliceAsBytes(v_feats));
    }

    const a_feats = try gpa.alloc(u16, seq * cfg.dit.a_dim);
    errdefer gpa.free(a_feats);
    {
        var aw = try uploadTensor(d, &tf, "text_embedding_projection.audio_aggregate_embed.weight", &.{ cfg.dit.a_dim, flat_dim });
        defer aw.free();
        var ab = try uploadTensor(d, &tf, "text_embedding_projection.audio_aggregate_embed.bias", &.{cfg.dit.a_dim});
        defer ab.free();
        var a_out = try cuda.DeviceBuffer.alloc(d, seq * cfg.dit.a_dim * 2);
        defer a_out.free();
        const a_scale = @sqrt(@as(f32, @floatFromInt(cfg.dit.a_dim)) / @as(f32, @floatFromInt(dim)));
        try k.g4FeatExtractV2(stream, hidden_all.ptr, mask_dev.ptr, feat_flat.ptr, n_layers + 1, seq, dim, cfg.gemma4.eps, a_scale);
        try k.linearBf16(stream, feat_flat.ptr, aw.ptr, ab.ptr, a_out.ptr, seq, cfg.dit.a_dim, flat_dim);
        try stream.synchronize();
        try a_out.download(0, std.mem.sliceAsBytes(a_feats));
    }

    if (debug) |dbg| {
        if (dbg.v_feats) |dst| for (v_feats, dst) |bits, *o| {
            o.* = bf16.value(bits);
        };
        if (dbg.a_feats) |dst| for (a_feats, dst) |bits, *o| {
            o.* = bf16.value(bits);
        };
    }

    return .{ .v_feats = v_feats, .a_feats = a_feats, .gemma_mode = gemma_mode };
}

const ConnSlots = enum(usize) {
    qw = 0,
    qb = 1,
    kw = 2,
    kb = 3,
    vw = 4,
    vb = 5,
    qn = 6,
    kn = 7,
    gw = 8,
    gb = 9,
    ow = 10,
    ob = 11,
    f0w = 12,
    f0b = 13,
    f2w = 14,
    f2b = 15,
};

fn buildConnectorBank(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    mode: res.Mode,
    tf: *const ckpt.TensorFile,
    prefix: []const u8,
) !res.BlockBank {
    const n = cfg.dit.connector_layers;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const blocks = try aa.alloc(res.BlockNames, n);
    for (0..n) |i| {
        const names = try aa.alloc([]const u8, 16);
        const p = try std.fmt.allocPrint(aa, "{s}.transformer_1d_blocks.{d}", .{ prefix, i });
        names[@backingInt(ConnSlots.qw)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_q.weight", .{p});
        names[@backingInt(ConnSlots.qb)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_q.bias", .{p});
        names[@backingInt(ConnSlots.kw)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_k.weight", .{p});
        names[@backingInt(ConnSlots.kb)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_k.bias", .{p});
        names[@backingInt(ConnSlots.vw)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_v.weight", .{p});
        names[@backingInt(ConnSlots.vb)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_v.bias", .{p});
        names[@backingInt(ConnSlots.qn)] = try std.fmt.allocPrint(aa, "{s}.attn1.q_norm.weight", .{p});
        names[@backingInt(ConnSlots.kn)] = try std.fmt.allocPrint(aa, "{s}.attn1.k_norm.weight", .{p});
        names[@backingInt(ConnSlots.gw)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_gate_logits.weight", .{p});
        names[@backingInt(ConnSlots.gb)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_gate_logits.bias", .{p});
        names[@backingInt(ConnSlots.ow)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_out.0.weight", .{p});
        names[@backingInt(ConnSlots.ob)] = try std.fmt.allocPrint(aa, "{s}.attn1.to_out.0.bias", .{p});
        names[@backingInt(ConnSlots.f0w)] = try std.fmt.allocPrint(aa, "{s}.ff.net.0.proj.weight", .{p});
        names[@backingInt(ConnSlots.f0b)] = try std.fmt.allocPrint(aa, "{s}.ff.net.0.proj.bias", .{p});
        names[@backingInt(ConnSlots.f2w)] = try std.fmt.allocPrint(aa, "{s}.ff.net.2.weight", .{p});
        names[@backingInt(ConnSlots.f2b)] = try std.fmt.allocPrint(aa, "{s}.ff.net.2.bias", .{p});
        blocks[i] = .{ .names = names };
    }
    return res.BlockBank.initFromSafetensors(gpa, d, ctx, mode, tf, blocks);
}

fn runOneConnector(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    k: *ck.Kernels,
    mode: res.Mode,
    dit_path: []const u8,
    prefix: []const u8,
    feats_host: []const u16,
    mask_u8: []const u8,
    dim: usize,
    heads: usize,
) ![]u16 {
    const seq = cfg.gemma4.max_tokens;
    const hd = dim / heads;
    const pfx_dot = try std.fmt.allocPrint(gpa, "{s}.", .{prefix});
    defer gpa.free(pfx_dot);
    var tf = try ckpt.TensorFile.openPrefixes(gpa, io, dit_path, &.{pfx_dot});
    defer tf.close(io);

    const reg_name = try std.fmt.allocPrint(gpa, "{s}.learnable_registers", .{prefix});
    defer gpa.free(reg_name);
    var regs = try uploadTensor(d, &tf, reg_name, &.{ cfg.dit.connector_registers, dim });
    defer regs.free();

    var bank = try buildConnectorBank(gpa, d, ctx, mode, &tf, prefix);
    defer bank.deinit();

    var rt = try rope.connector1dRope(gpa, seq, dim, heads);
    defer rt.deinit(gpa);
    var cos_d = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(rt.cos_bf16));
    defer cos_d.free();
    var sin_d = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(rt.sin_bf16));
    defer sin_d.free();

    var src_d = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(feats_host));
    defer src_d.free();
    var mask_d = try cuda.DeviceBuffer.fromHost(d, mask_u8);
    defer mask_d.free();
    var x = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer x.free();
    var x_norm = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer x_norm.free();
    var q_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer q_b.free();
    var k_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer k_b.free();
    var v_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer v_b.free();
    var a_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer a_b.free();
    var g_b = try cuda.DeviceBuffer.alloc(d, seq * heads * 2);
    defer g_b.free();
    var p_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 2);
    defer p_b.free();
    var ff_b = try cuda.DeviceBuffer.alloc(d, seq * dim * 4 * 2);
    defer ff_b.free();

    try k.connectorPackRegisters(stream, src_d.ptr, regs.ptr, mask_d.ptr, x.ptr, seq, dim, cfg.dit.connector_registers);

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    try bank.beginPass();
    for (0..cfg.dit.connector_layers) |i| {
        const base = try bank.acquire(i, stream);
        try k.g4RmsNorm(stream, x.ptr, 0, x_norm.ptr, seq, dim, cfg.dit.eps);
        try k.linearBf16(stream, x_norm.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.qw)), bank.tensorPtr(base, i, @backingInt(ConnSlots.qb)), q_b.ptr, seq, dim, dim);
        try k.linearBf16(stream, x_norm.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.kw)), bank.tensorPtr(base, i, @backingInt(ConnSlots.kb)), k_b.ptr, seq, dim, dim);
        try k.linearBf16(stream, x_norm.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.vw)), bank.tensorPtr(base, i, @backingInt(ConnSlots.vb)), v_b.ptr, seq, dim, dim);
        try k.ditFullQkNorm(stream, q_b.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.qn)), q_b.ptr, seq, dim, cfg.dit.eps);
        try k.ditFullQkNorm(stream, k_b.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.kn)), k_b.ptr, seq, dim, cfg.dit.eps);
        try k.ditApplySplitRope(stream, q_b.ptr, cos_d.ptr, sin_d.ptr, seq, heads, hd, heads);
        try k.ditApplySplitRope(stream, k_b.ptr, cos_d.ptr, sin_d.ptr, seq, heads, hd, heads);
        try k.fa2(stream, q_b.ptr, k_b.ptr, v_b.ptr, a_b.ptr, seq, seq, heads, hd, scale);
        try k.linearBf16(stream, x_norm.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.gw)), bank.tensorPtr(base, i, @backingInt(ConnSlots.gb)), g_b.ptr, seq, heads, dim);
        try k.ditHeadGate(stream, a_b.ptr, g_b.ptr, seq, heads, hd);
        try k.linearBf16(stream, a_b.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.ow)), bank.tensorPtr(base, i, @backingInt(ConnSlots.ob)), p_b.ptr, seq, dim, dim);
        try k.addBf16(stream, x.ptr, p_b.ptr, x.ptr, seq * dim);

        try k.g4RmsNorm(stream, x.ptr, 0, x_norm.ptr, seq, dim, cfg.dit.eps);
        try k.linearBf16(stream, x_norm.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.f0w)), bank.tensorPtr(base, i, @backingInt(ConnSlots.f0b)), ff_b.ptr, seq, dim * 4, dim);
        try k.ditGeluTanh(stream, ff_b.ptr, seq * dim * 4);
        try k.linearBf16(stream, ff_b.ptr, bank.tensorPtr(base, i, @backingInt(ConnSlots.f2w)), bank.tensorPtr(base, i, @backingInt(ConnSlots.f2b)), p_b.ptr, seq, dim, dim * 4);
        try k.addBf16(stream, x.ptr, p_b.ptr, x.ptr, seq * dim);
        try bank.release(i, stream);
    }
    try k.g4RmsNorm(stream, x.ptr, 0, x.ptr, seq, dim, cfg.dit.eps);
    try stream.synchronize();

    const out = try gpa.alloc(u16, seq * dim);
    errdefer gpa.free(out);
    try x.download(0, std.mem.sliceAsBytes(out));
    return out;
}

/// Complete Phase 1 text encoding: Gemma 4 12B -> FeatureExtractorV2 -> dual 1D Connectors -> host BF16 contexts.
pub fn encodeTokens(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    k: *ck.Kernels,
    mode: res.Mode,
    gemma_path: []const u8,
    dit_path: []const u8,
    tokens: *const sampler.PromptTokens,
    debug: ?*GemmaDebug,
) !TextEmbeddings {
    var raw = try runGemma4AndExtract(gpa, io, d, ctx, stream, k, mode, gemma_path, &tokens.ids, &tokens.mask, debug);
    defer raw.deinit(gpa);

    const v_ctx = try runOneConnector(
        gpa,
        io,
        d,
        ctx,
        stream,
        k,
        mode,
        dit_path,
        "model.diffusion_model.video_embeddings_connector",
        raw.v_feats,
        &tokens.mask,
        cfg.dit.v_dim,
        cfg.dit.v_heads,
    );
    errdefer gpa.free(v_ctx);

    const a_ctx = try runOneConnector(
        gpa,
        io,
        d,
        ctx,
        stream,
        k,
        mode,
        dit_path,
        "model.diffusion_model.audio_embeddings_connector",
        raw.a_feats,
        &tokens.mask,
        cfg.dit.a_dim,
        cfg.dit.a_heads,
    );
    errdefer gpa.free(a_ctx);

    return .{ .v_ctx = v_ctx, .a_ctx = a_ctx, .gemma_mode = raw.gemma_mode };
}
