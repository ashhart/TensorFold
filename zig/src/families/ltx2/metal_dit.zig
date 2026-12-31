//! Metal 48-layer Dual-Stream Audio-Video DiT for LTX-2.5 (distilled and dev).
const std = @import("std");
const mtl = @import("metal");
const ck = @import("core").checkpoint_metal;
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const rope = @import("rope.zig");
const mk = @import("metal_kernels.zig");
const enc = @import("metal_encoder.zig");
const Ref = mk.Ref;

const Linear = struct { w: Ref, b: ?Ref };

const AttnWeights = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    q_norm: Ref,
    k_norm: Ref,
    gate: Linear,
    out: Linear,
};

const AdaWeights = struct {
    lin1: Linear,
    lin2: Linear,
    lin_out: Linear,
    dim: usize,
    coeff: usize,
};

const BlockWeights = struct {
    attn1: AttnWeights,
    attn2: AttnWeights,
    ff0: Linear,
    ff2: Linear,
    v_sst: Ref,
    vp_sst: Ref,
    a_attn1: AttnWeights,
    a_attn2: AttnWeights,
    a_ff0: Linear,
    a_ff2: Linear,
    a_sst: Ref,
    ap_sst: Ref,
    a2v: AttnWeights,
    v2a: AttnWeights,
    ca_v_sst: Ref,
    ca_a_sst: Ref,
};

fn req(c: *const ck.Checkpoint, name: []const u8, dtype: ck.DType, shape: []const usize) !Ref {
    const t = try c.get(name);
    if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
        std.log.err("ltx2 dit: bad tensor {s}: {t} {any}", .{ name, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }
    return .{ .buf = t.buffer, .off = t.offset };
}

fn fmt(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

fn loadLinear(c: *const ck.Checkpoint, pfx: []const u8, out_d: usize, in_d: usize, has_bias: bool) !Linear {
    var b: [192]u8 = undefined;
    return .{
        .w = try req(c, fmt(&b, "{s}.weight", .{pfx}), .bf16, &.{ out_d, in_d }),
        .b = if (has_bias) try req(c, fmt(&b, "{s}.bias", .{pfx}), .bf16, &.{out_d}) else null,
    };
}

fn loadAttn(c: *const ck.Checkpoint, pfx: []const u8, q_dim: usize, ctx_dim: usize, inner: usize, heads: usize) !AttnWeights {
    var b: [192]u8 = undefined;
    return .{
        .q = try loadLinear(c, fmt(&b, "{s}.to_q", .{pfx}), inner, q_dim, true),
        .k = try loadLinear(c, fmt(&b, "{s}.to_k", .{pfx}), inner, ctx_dim, true),
        .v = try loadLinear(c, fmt(&b, "{s}.to_v", .{pfx}), inner, ctx_dim, true),
        .q_norm = try req(c, fmt(&b, "{s}.q_norm.weight", .{pfx}), .bf16, &.{inner}),
        .k_norm = try req(c, fmt(&b, "{s}.k_norm.weight", .{pfx}), .bf16, &.{inner}),
        .gate = try loadLinear(c, fmt(&b, "{s}.to_gate_logits", .{pfx}), heads, q_dim, true),
        .out = try loadLinear(c, fmt(&b, "{s}.to_out.0", .{pfx}), q_dim, inner, true),
    };
}

fn loadAda(c: *const ck.Checkpoint, name: []const u8, dim: usize, coeff: usize) !AdaWeights {
    var b: [192]u8 = undefined;
    return .{
        .lin1 = try loadLinear(c, fmt(&b, "model.diffusion_model.{s}.emb.timestep_embedder.linear_1", .{name}), dim, 256, true),
        .lin2 = try loadLinear(c, fmt(&b, "model.diffusion_model.{s}.emb.timestep_embedder.linear_2", .{name}), dim, dim, true),
        .lin_out = try loadLinear(c, fmt(&b, "model.diffusion_model.{s}.linear", .{name}), dim * coeff, dim, true),
        .dim = dim,
        .coeff = coeff,
    };
}

pub const DitModel = struct {
    allocator: std.mem.Allocator,
    ckp: ck.Checkpoint,
    v_patch: Linear,
    a_patch: Linear,
    v_out: Linear,
    a_out: Linear,
    v_out_sst: Ref,
    a_out_sst: Ref,
    kf_pos_emb: ?Ref,
    ada_v: AdaWeights,
    ada_a: AdaWeights,
    ada_vp: AdaWeights,
    ada_ap: AdaWeights,
    ada_v_ca_ss: AdaWeights,
    ada_a_ca_ss: AdaWeights,
    ada_a2v_gate: AdaWeights,
    ada_v2a_gate: AdaWeights,
    blocks: [cfg.dit.layers]BlockWeights,

    pub fn load(a: std.mem.Allocator, device: mtl.Device, path: []const u8) !DitModel {
        const path_z = try a.dupeSentinel(u8, path, 0);
        defer a.free(path_z);
        var ckp = ck.Checkpoint.init(a);
        errdefer ckp.deinit();
        try ckp.addFile(device, path_z, "");

        const vd = cfg.dit.v_dim;
        const ad = cfg.dit.a_dim;
        const vh = cfg.dit.v_heads;
        const ah = cfg.dit.a_heads;
        const kf_name = "model.diffusion_model.keyframes_abs_pos_embedding";
        const kf_emb: ?Ref = if (ckp.tensors.contains(kf_name)) try req(&ckp, kf_name, .bf16, &.{ 1, vd }) else null;

        var blocks: [cfg.dit.layers]BlockWeights = undefined;
        var b0: [160]u8 = undefined;
        var b1: [192]u8 = undefined;
        for (0..cfg.dit.layers) |i| {
            const p = fmt(&b0, "model.diffusion_model.transformer_blocks.{d}", .{i});
            blocks[i] = .{
                .attn1 = try loadAttn(&ckp, fmt(&b1, "{s}.attn1", .{p}), vd, vd, vd, vh),
                .attn2 = try loadAttn(&ckp, fmt(&b1, "{s}.attn2", .{p}), vd, vd, vd, vh),
                .ff0 = try loadLinear(&ckp, fmt(&b1, "{s}.ff.net.0.proj", .{p}), vd * 4, vd, false),
                .ff2 = try loadLinear(&ckp, fmt(&b1, "{s}.ff.net.2", .{p}), vd, vd * 4, false),
                .v_sst = try req(&ckp, fmt(&b1, "{s}.scale_shift_table", .{p}), .f32, &.{ 9, vd }),
                .vp_sst = try req(&ckp, fmt(&b1, "{s}.prompt_scale_shift_table", .{p}), .f32, &.{ 2, vd }),
                .a_attn1 = try loadAttn(&ckp, fmt(&b1, "{s}.audio_attn1", .{p}), ad, ad, ad, ah),
                .a_attn2 = try loadAttn(&ckp, fmt(&b1, "{s}.audio_attn2", .{p}), ad, ad, ad, ah),
                .a_ff0 = try loadLinear(&ckp, fmt(&b1, "{s}.audio_ff.net.0.proj", .{p}), ad * 4, ad, true),
                .a_ff2 = try loadLinear(&ckp, fmt(&b1, "{s}.audio_ff.net.2", .{p}), ad, ad * 4, true),
                .a_sst = try req(&ckp, fmt(&b1, "{s}.audio_scale_shift_table", .{p}), .f32, &.{ 9, ad }),
                .ap_sst = try req(&ckp, fmt(&b1, "{s}.audio_prompt_scale_shift_table", .{p}), .f32, &.{ 2, ad }),
                .a2v = try loadAttn(&ckp, fmt(&b1, "{s}.audio_to_video_attn", .{p}), vd, ad, ad, ah),
                .v2a = try loadAttn(&ckp, fmt(&b1, "{s}.video_to_audio_attn", .{p}), ad, vd, ad, ah),
                .ca_v_sst = try req(&ckp, fmt(&b1, "{s}.scale_shift_table_a2v_ca_video", .{p}), .f32, &.{ 5, vd }),
                .ca_a_sst = try req(&ckp, fmt(&b1, "{s}.scale_shift_table_a2v_ca_audio", .{p}), .f32, &.{ 5, ad }),
            };
        }

        return .{
            .allocator = a,
            .ckp = ckp,
            .v_patch = try loadLinear(&ckp, "model.diffusion_model.patchify_proj", vd, cfg.dit.v_in_ch, true),
            .a_patch = try loadLinear(&ckp, "model.diffusion_model.audio_patchify_proj", ad, cfg.dit.a_in_ch, true),
            .v_out = try loadLinear(&ckp, "model.diffusion_model.proj_out", cfg.dit.v_out_ch, vd, true),
            .a_out = try loadLinear(&ckp, "model.diffusion_model.audio_proj_out", cfg.dit.a_out_ch, ad, true),
            .v_out_sst = try req(&ckp, "model.diffusion_model.scale_shift_table", .f32, &.{ 2, vd }),
            .a_out_sst = try req(&ckp, "model.diffusion_model.audio_scale_shift_table", .f32, &.{ 2, ad }),
            .kf_pos_emb = kf_emb,
            .ada_v = try loadAda(&ckp, "adaln_single", vd, 9),
            .ada_a = try loadAda(&ckp, "audio_adaln_single", ad, 9),
            .ada_vp = try loadAda(&ckp, "prompt_adaln_single", vd, 2),
            .ada_ap = try loadAda(&ckp, "audio_prompt_adaln_single", ad, 2),
            .ada_v_ca_ss = try loadAda(&ckp, "av_ca_video_scale_shift_adaln_single", vd, 4),
            .ada_a_ca_ss = try loadAda(&ckp, "av_ca_audio_scale_shift_adaln_single", ad, 4),
            .ada_a2v_gate = try loadAda(&ckp, "av_ca_a2v_gate_adaln_single", vd, 1),
            .ada_v2a_gate = try loadAda(&ckp, "av_ca_v2a_gate_adaln_single", ad, 1),
            .blocks = blocks,
        };
    }

    pub fn deinit(self: *DitModel) void {
        self.ckp.deinit();
        self.* = undefined;
    }

    /// Runs both Embeddings1DConnectors directly out of the loaded DiT checkpoint.
    pub fn runConnectors(
        self: *const DitModel,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const mk.Kernels,
        v_feats: mtl.Buffer,
        a_feats: mtl.Buffer,
        mask_u8: []const u8,
    ) !enc.ContextOutputs {
        const v_ctx = try enc.runConnector(
            self.allocator,
            device,
            queue,
            k,
            &self.ckp,
            "model.diffusion_model.video_embeddings_connector",
            v_feats,
            mask_u8,
            cfg.dit.v_dim,
            cfg.dit.v_heads,
        );
        errdefer v_ctx.deinit();
        const a_ctx = try enc.runConnector(
            self.allocator,
            device,
            queue,
            k,
            &self.ckp,
            "model.diffusion_model.audio_embeddings_connector",
            a_feats,
            mask_u8,
            cfg.dit.a_dim,
            cfg.dit.a_heads,
        );
        return .{ .v_ctx = v_ctx, .a_ctx = a_ctx };
    }
};

/// Precomputed GPU RoPE tables and reusable scratch workspace for one denoising stage geometry.
pub const DitWorkspace = struct {
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    t_v: usize,
    t_a: usize,
    t_ctx: usize,
    v_cos: mtl.Buffer,
    v_sin: mtl.Buffer,
    a_cos: mtl.Buffer,
    a_sin: mtl.Buffer,
    vc_cos: mtl.Buffer,
    vc_sin: mtl.Buffer,
    // Timestep / AdaLN buffers
    sin_v: mtl.Buffer,
    sin_a: mtl.Buffer,
    ada_tmp: mtl.Buffer,
    v_emb: mtl.Buffer,
    a_emb: mtl.Buffer,
    v_mod: mtl.Buffer,
    a_mod: mtl.Buffer,
    vp_mod: mtl.Buffer,
    ap_mod: mtl.Buffer,
    v_ca_ss: mtl.Buffer,
    a_ca_ss: mtl.Buffer,
    v_ca_gate: mtl.Buffer,
    a_ca_gate: mtl.Buffer,
    // Main streams and scratch
    v_lat_bf: mtl.Buffer,
    a_lat_bf: mtl.Buffer,
    vx: mtl.Buffer,
    ax: mtl.Buffer,
    vx_norm: mtl.Buffer,
    ax_norm: mtl.Buffer,
    ctx_mod: mtl.Buffer,
    q_buf: mtl.Buffer,
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    attn_buf: mtl.Buffer,
    gate_buf: mtl.Buffer,
    proj_buf: mtl.Buffer,
    a2v_out: mtl.Buffer,
    ff_buf: mtl.Buffer,
    v_vel: mtl.Buffer,
    a_vel: mtl.Buffer,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, f_lat: usize, h_lat: usize, w_lat: usize, t_a: usize, fps: f32) !DitWorkspace {
        const t_v = f_lat * h_lat * w_lat;
        const t_ctx = cfg.gemma4.max_tokens;
        const vd = cfg.dit.v_dim;
        const ad = cfg.dit.a_dim;
        const max_t = @max(t_v, @max(t_a, t_ctx));

        var vr = try rope.video3dRope(a, f_lat, h_lat, w_lat, fps);
        defer vr.deinit(a);
        var ar = try rope.audio1dRope(a, t_a);
        defer ar.deinit(a);
        var vcr = try rope.videoCross1dRope(a, f_lat, h_lat, w_lat, fps);
        defer vcr.deinit(a);

        return .{
            .f_lat = f_lat,
            .h_lat = h_lat,
            .w_lat = w_lat,
            .t_v = t_v,
            .t_a = t_a,
            .t_ctx = t_ctx,
            .v_cos = try mk.uploadSlice(device, u16, vr.cos_bf16),
            .v_sin = try mk.uploadSlice(device, u16, vr.sin_bf16),
            .a_cos = try mk.uploadSlice(device, u16, ar.cos_bf16),
            .a_sin = try mk.uploadSlice(device, u16, ar.sin_bf16),
            .vc_cos = try mk.uploadSlice(device, u16, vcr.cos_bf16),
            .vc_sin = try mk.uploadSlice(device, u16, vcr.sin_bf16),
            .sin_v = try mk.allocBuf(device, 256 * 2),
            .sin_a = try mk.allocBuf(device, 256 * 2),
            .ada_tmp = try mk.allocBuf(device, vd * 2),
            .v_emb = try mk.allocBuf(device, vd * 2),
            .a_emb = try mk.allocBuf(device, ad * 2),
            .v_mod = try mk.allocBuf(device, 9 * vd * 2),
            .a_mod = try mk.allocBuf(device, 9 * ad * 2),
            .vp_mod = try mk.allocBuf(device, 2 * vd * 2),
            .ap_mod = try mk.allocBuf(device, 2 * ad * 2),
            .v_ca_ss = try mk.allocBuf(device, 4 * vd * 2),
            .a_ca_ss = try mk.allocBuf(device, 4 * ad * 2),
            .v_ca_gate = try mk.allocBuf(device, vd * 2),
            .a_ca_gate = try mk.allocBuf(device, ad * 2),
            .v_lat_bf = try mk.allocBuf(device, t_v * cfg.dit.v_in_ch * 2),
            .a_lat_bf = try mk.allocBuf(device, t_a * cfg.dit.a_in_ch * 2),
            .vx = try mk.allocBuf(device, t_v * vd * 2),
            .ax = try mk.allocBuf(device, t_a * ad * 2),
            .vx_norm = try mk.allocBuf(device, t_v * vd * 2),
            .ax_norm = try mk.allocBuf(device, t_a * ad * 2),
            .ctx_mod = try mk.allocBuf(device, t_ctx * vd * 2),
            .q_buf = try mk.allocBuf(device, max_t * vd * 2),
            .k_buf = try mk.allocBuf(device, max_t * vd * 2),
            .v_buf = try mk.allocBuf(device, max_t * vd * 2),
            .attn_buf = try mk.allocBuf(device, max_t * vd * 2),
            .gate_buf = try mk.allocBuf(device, max_t * cfg.dit.v_heads * 2),
            .proj_buf = try mk.allocBuf(device, max_t * vd * 2),
            .a2v_out = try mk.allocBuf(device, t_v * vd * 2),
            .ff_buf = try mk.allocBuf(device, @max(t_v * vd * 4, t_a * ad * 4) * 2),
            .v_vel = try mk.allocBuf(device, t_v * cfg.dit.v_out_ch * 2),
            .a_vel = try mk.allocBuf(device, t_a * cfg.dit.a_out_ch * 2),
        };
    }

    pub fn deinit(self: *DitWorkspace) void {
        inline for (.{
            "v_cos",     "v_sin",    "a_cos",    "a_sin",   "vc_cos",  "vc_sin",
            "sin_v",     "sin_a",    "ada_tmp",  "v_emb",   "a_emb",   "v_mod",
            "a_mod",     "vp_mod",   "ap_mod",   "v_ca_ss", "a_ca_ss", "v_ca_gate",
            "a_ca_gate", "v_lat_bf", "a_lat_bf", "vx",      "ax",      "vx_norm",
            "ax_norm",   "ctx_mod",  "q_buf",    "k_buf",   "v_buf",   "attn_buf",
            "gate_buf",  "proj_buf", "a2v_out",  "ff_buf",  "v_vel",   "a_vel",
        }) |f| @field(self, f).deinit();
        self.* = undefined;
    }
};

fn runAda(k: *const mk.Kernels, e: mtl.ComputeEncoder, ada: AdaWeights, sin_r: Ref, tmp_r: Ref, emb_out: Ref, mod_out: Ref) void {
    k.gemmBf16(e, sin_r, ada.lin1.w, ada.lin1.b, tmp_r, 1, ada.dim, 256);
    k.adalnSilu(e, tmp_r, null, tmp_r, 1, ada.dim);
    k.gemmBf16(e, tmp_r, ada.lin2.w, ada.lin2.b, emb_out, 1, ada.dim, ada.dim);
    k.adalnSilu(e, emb_out, null, tmp_r, 1, ada.dim);
    k.gemmBf16(e, tmp_r, ada.lin_out.w, ada.lin_out.b, mod_out, 1, ada.dim * ada.coeff, ada.dim);
}

fn runAttn(
    k: *const mk.Kernels,
    e: mtl.ComputeEncoder,
    w: AttnWeights,
    x: Ref,
    ctx: Ref,
    ws: *const DitWorkspace,
    q_cos: ?Ref,
    q_sin: ?Ref,
    k_cos: ?Ref,
    k_sin: ?Ref,
    out_r: Ref,
    l_q: usize,
    l_kv: usize,
    q_dim: usize,
    ctx_dim: usize,
    inner: usize,
    heads: usize,
) void {
    const hd = inner / heads;
    const q_r = Ref{ .buf = ws.q_buf };
    const k_r = Ref{ .buf = ws.k_buf };
    const v_r = Ref{ .buf = ws.v_buf };
    const a_r = Ref{ .buf = ws.attn_buf };
    const g_r = Ref{ .buf = ws.gate_buf };

    k.gemmBf16(e, x, w.q.w, w.q.b, q_r, l_q, inner, q_dim);
    k.gemmBf16(e, ctx, w.k.w, w.k.b, k_r, l_kv, inner, ctx_dim);
    k.gemmBf16(e, ctx, w.v.w, w.v.b, v_r, l_kv, inner, ctx_dim);
    k.rmsNorm(e, q_r, w.q_norm, q_r, l_q, inner, cfg.dit.eps);
    k.rmsNorm(e, k_r, w.k_norm, k_r, l_kv, inner, cfg.dit.eps);
    if (q_cos) |qc| k.splitRope(e, q_r, qc, q_sin.?, l_q, heads, hd, heads);
    if (k_cos) |kc| k.splitRope(e, k_r, kc, k_sin.?, l_kv, heads, hd, heads);
    k.bidirAttn(e, q_r, k_r, v_r, a_r, l_q, l_kv, heads, heads, hd);
    k.gemmBf16(e, x, w.gate.w, w.gate.b, g_r, l_q, heads, q_dim);
    k.headGate(e, a_r, g_r, l_q, heads, hd);
    k.gemmBf16(e, a_r, w.out.w, w.out.b, out_r, l_q, q_dim, inner);
}

/// Runs one 48-layer Dual-Stream DiT step, converting BF16 velocity into FP32 denoised `x0 = latent - vel * sigma`.
pub fn forwardX0(
    model: *const DitModel,
    ws: *const DitWorkspace,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    v_lat_f32: []const f32,
    a_lat_f32: []const f32,
    v_ctx: mtl.Buffer,
    a_ctx: mtl.Buffer,
    sigma_v: f32,
    sigma_a: f32,
    v_x0_out: []f32,
    a_x0_out: []f32,
) !void {
    const vd = cfg.dit.v_dim;
    const ad = cfg.dit.a_dim;
    const vh = cfg.dit.v_heads;
    const ah = cfg.dit.a_heads;
    const t_v = ws.t_v;
    const t_a = ws.t_a;
    const t_ctx = ws.t_ctx;
    const v_row_bf = vd * 2;
    const a_row_bf = ad * 2;
    const v_row_f32 = vd * 4;
    const a_row_f32 = ad * 4;

    // Quantize current F32 latents to BF16 (matching PyTorch bfloat16 DiT input) and upload sinusoidal timesteps.
    const v_bf_dst = (Ref{ .buf = ws.v_lat_bf }).slice(u16, v_lat_f32.len);
    for (v_lat_f32, v_bf_dst) |v, *d| d.* = bf16.bits(v);
    const a_bf_dst = (Ref{ .buf = ws.a_lat_bf }).slice(u16, a_lat_f32.len);
    for (a_lat_f32, a_bf_dst) |v, *d| d.* = bf16.bits(v);

    var sv_arr: [256]u16 = undefined;
    var sa_arr: [256]u16 = undefined;
    rope.sinusoidalTimestep(sigma_v * cfg.dit.timestep_scale, &sv_arr);
    rope.sinusoidalTimestep(sigma_a * cfg.dit.timestep_scale, &sa_arr);
    @memcpy((Ref{ .buf = ws.sin_v }).slice(u16, 256), &sv_arr);
    @memcpy((Ref{ .buf = ws.sin_a }).slice(u16, 256), &sa_arr);

    const vx = Ref{ .buf = ws.vx };
    const ax = Ref{ .buf = ws.ax };
    const vxn = Ref{ .buf = ws.vx_norm };
    const axn = Ref{ .buf = ws.ax_norm };
    const cmod = Ref{ .buf = ws.ctx_mod };
    const proj = Ref{ .buf = ws.proj_buf };
    const a2vo = Ref{ .buf = ws.a2v_out };
    const ff_r = Ref{ .buf = ws.ff_buf };
    const v_mod = Ref{ .buf = ws.v_mod };
    const a_mod = Ref{ .buf = ws.a_mod };
    const vp_mod = Ref{ .buf = ws.vp_mod };
    const ap_mod = Ref{ .buf = ws.ap_mod };
    const v_ca_ss = Ref{ .buf = ws.v_ca_ss };
    const a_ca_ss = Ref{ .buf = ws.a_ca_ss };
    const v_ca_g = Ref{ .buf = ws.v_ca_gate };
    const a_ca_g = Ref{ .buf = ws.a_ca_gate };
    const v_emb = Ref{ .buf = ws.v_emb };
    const a_emb = Ref{ .buf = ws.a_emb };
    const v_ctx_r = Ref{ .buf = v_ctx };
    const a_ctx_r = Ref{ .buf = a_ctx };

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const sin_vr = Ref{ .buf = ws.sin_v };
        const sin_ar = Ref{ .buf = ws.sin_a };
        const tmp_r = Ref{ .buf = ws.ada_tmp };
        runAda(k, e, model.ada_v, sin_vr, tmp_r, v_emb, v_mod);
        runAda(k, e, model.ada_a, sin_ar, tmp_r, a_emb, a_mod);
        runAda(k, e, model.ada_vp, sin_vr, tmp_r, proj, vp_mod);
        runAda(k, e, model.ada_ap, sin_ar, tmp_r, proj, ap_mod);
        runAda(k, e, model.ada_v_ca_ss, sin_vr, tmp_r, proj, v_ca_ss);
        runAda(k, e, model.ada_a_ca_ss, sin_ar, tmp_r, proj, a_ca_ss);
        // Cross-modality gate timesteps: a2v uses sigma_a, v2a uses sigma_v.
        runAda(k, e, model.ada_a2v_gate, sin_ar, tmp_r, proj, v_ca_g);
        runAda(k, e, model.ada_v2a_gate, sin_vr, tmp_r, proj, a_ca_g);

        k.gemmBf16(e, .{ .buf = ws.v_lat_bf }, model.v_patch.w, model.v_patch.b, vx, t_v, vd, cfg.dit.v_in_ch);
        if (model.kf_pos_emb) |kf| {
            k.addBiasRows(e, vx, kf, 0, ws.h_lat * ws.w_lat, t_v, vd);
        }
        k.gemmBf16(e, .{ .buf = ws.a_lat_bf }, model.a_patch.w, model.a_patch.b, ax, t_a, ad, cfg.dit.a_in_ch);
        e.end();
        try mk.commitAndWait(cb);
    }

    const vc_r = Ref{ .buf = ws.v_cos };
    const vs_r = Ref{ .buf = ws.v_sin };
    const ac_r = Ref{ .buf = ws.a_cos };
    const as_r = Ref{ .buf = ws.a_sin };
    const vcc_r = Ref{ .buf = ws.vc_cos };
    const vcs_r = Ref{ .buf = ws.vc_sin };

    // Execute 48 dual-stream blocks in 8-block command buffers.
    var b0: usize = 0;
    while (b0 < cfg.dit.layers) : (b0 += 8) {
        const b1 = @min(b0 + 8, cfg.dit.layers);
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        for (b0..b1) |i| {
            const bl = model.blocks[i];

            // 1. Video Self-Attention + Text Cross-Attention.
            k.ditModulate(e, .rms, vx, v_mod.at(0), v_mod.at(v_row_bf), bl.v_sst.at(0), bl.v_sst.at(v_row_f32), vxn, t_v, vd, 0, cfg.dit.eps);
            runAttn(k, e, bl.attn1, vxn, vxn, ws, vc_r, vs_r, vc_r, vs_r, proj, t_v, t_v, vd, vd, vd, vh);
            k.gateResidual(e, vx, proj, v_mod.at(2 * v_row_bf), bl.v_sst.at(2 * v_row_f32), t_v, vd, 0);

            k.ditModulate(e, .rms, vx, v_mod.at(6 * v_row_bf), v_mod.at(7 * v_row_bf), bl.v_sst.at(6 * v_row_f32), bl.v_sst.at(7 * v_row_f32), vxn, t_v, vd, 0, cfg.dit.eps);
            k.ditModulate(e, .affine, v_ctx_r, vp_mod.at(0), vp_mod.at(v_row_bf), bl.vp_sst.at(0), bl.vp_sst.at(v_row_f32), cmod, t_ctx, vd, 0, cfg.dit.eps);
            runAttn(k, e, bl.attn2, vxn, cmod, ws, null, null, null, null, proj, t_v, t_ctx, vd, vd, vd, vh);
            k.gateResidual(e, vx, proj, v_mod.at(8 * v_row_bf), bl.v_sst.at(8 * v_row_f32), t_v, vd, 0);

            // 2. Audio Self-Attention + Text Cross-Attention.
            k.ditModulate(e, .rms, ax, a_mod.at(0), a_mod.at(a_row_bf), bl.a_sst.at(0), bl.a_sst.at(a_row_f32), axn, t_a, ad, 0, cfg.dit.eps);
            runAttn(k, e, bl.a_attn1, axn, axn, ws, ac_r, as_r, ac_r, as_r, proj, t_a, t_a, ad, ad, ad, ah);
            k.gateResidual(e, ax, proj, a_mod.at(2 * a_row_bf), bl.a_sst.at(2 * a_row_f32), t_a, ad, 0);

            k.ditModulate(e, .rms, ax, a_mod.at(6 * a_row_bf), a_mod.at(7 * a_row_bf), bl.a_sst.at(6 * a_row_f32), bl.a_sst.at(7 * a_row_f32), axn, t_a, ad, 0, cfg.dit.eps);
            k.ditModulate(e, .affine, a_ctx_r, ap_mod.at(0), ap_mod.at(a_row_bf), bl.ap_sst.at(0), bl.ap_sst.at(a_row_f32), cmod, t_ctx, ad, 0, cfg.dit.eps);
            runAttn(k, e, bl.a_attn2, axn, cmod, ws, null, null, null, null, proj, t_a, t_ctx, ad, ad, ad, ah);
            k.gateResidual(e, ax, proj, a_mod.at(8 * a_row_bf), bl.a_sst.at(8 * a_row_f32), t_a, ad, 0);

            // 3. Bidirectional A2V + V2A Cross-Attention (scale first, shift second; both read pre-AV vx and ax).
            k.ditModulate(e, .rms, vx, v_ca_ss.at(v_row_bf), v_ca_ss.at(0), bl.ca_v_sst.at(v_row_f32), bl.ca_v_sst.at(0), vxn, t_v, vd, 0, cfg.dit.eps);
            k.ditModulate(e, .rms, ax, a_ca_ss.at(a_row_bf), a_ca_ss.at(0), bl.ca_a_sst.at(a_row_f32), bl.ca_a_sst.at(0), axn, t_a, ad, 0, cfg.dit.eps);
            runAttn(k, e, bl.a2v, vxn, axn, ws, vcc_r, vcs_r, ac_r, as_r, a2vo, t_v, t_a, vd, ad, ad, ah);

            k.ditModulate(e, .rms, ax, a_ca_ss.at(3 * a_row_bf), a_ca_ss.at(2 * a_row_bf), bl.ca_a_sst.at(3 * a_row_f32), bl.ca_a_sst.at(2 * a_row_f32), axn, t_a, ad, 0, cfg.dit.eps);
            k.ditModulate(e, .rms, vx, v_ca_ss.at(3 * v_row_bf), v_ca_ss.at(2 * v_row_bf), bl.ca_v_sst.at(3 * v_row_f32), bl.ca_v_sst.at(2 * v_row_f32), vxn, t_v, vd, 0, cfg.dit.eps);
            runAttn(k, e, bl.v2a, axn, vxn, ws, ac_r, as_r, vcc_r, vcs_r, proj, t_a, t_v, ad, vd, ad, ah);

            k.gateResidual(e, vx, a2vo, v_ca_g, bl.ca_v_sst.at(4 * v_row_f32), t_v, vd, 0);
            k.gateResidual(e, ax, proj, a_ca_g, bl.ca_a_sst.at(4 * a_row_f32), t_a, ad, 0);

            // 4. Video FF (no bias) + Audio FF (with bias).
            k.ditModulate(e, .rms, vx, v_mod.at(3 * v_row_bf), v_mod.at(4 * v_row_bf), bl.v_sst.at(3 * v_row_f32), bl.v_sst.at(4 * v_row_f32), vxn, t_v, vd, 0, cfg.dit.eps);
            k.gemmBf16(e, vxn, bl.ff0.w, bl.ff0.b, ff_r, t_v, vd * 4, vd);
            k.geluTanh(e, ff_r, t_v * vd * 4);
            k.gemmBf16(e, ff_r, bl.ff2.w, bl.ff2.b, proj, t_v, vd, vd * 4);
            k.gateResidual(e, vx, proj, v_mod.at(5 * v_row_bf), bl.v_sst.at(5 * v_row_f32), t_v, vd, 0);

            k.ditModulate(e, .rms, ax, a_mod.at(3 * a_row_bf), a_mod.at(4 * a_row_bf), bl.a_sst.at(3 * a_row_f32), bl.a_sst.at(4 * a_row_f32), axn, t_a, ad, 0, cfg.dit.eps);
            k.gemmBf16(e, axn, bl.a_ff0.w, bl.a_ff0.b, ff_r, t_a, ad * 4, ad);
            k.geluTanh(e, ff_r, t_a * ad * 4);
            k.gemmBf16(e, ff_r, bl.a_ff2.w, bl.a_ff2.b, proj, t_a, ad, ad * 4);
            k.gateResidual(e, ax, proj, a_mod.at(5 * a_row_bf), bl.a_sst.at(5 * a_row_f32), t_a, ad, 0);
        }
        e.end();
        try mk.commitAndWait(cb);
    }

    // Final output heads: weightless LayerNorm + (scale_shift_table + embedded_timestep) -> proj_out.
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        k.ditModulate(e, .ln, vx, v_emb, v_emb, model.v_out_sst.at(0), model.v_out_sst.at(v_row_f32), vxn, t_v, vd, 0, cfg.dit.eps);
        k.gemmBf16(e, vxn, model.v_out.w, model.v_out.b, .{ .buf = ws.v_vel }, t_v, cfg.dit.v_out_ch, vd);

        k.ditModulate(e, .ln, ax, a_emb, a_emb, model.a_out_sst.at(0), model.a_out_sst.at(a_row_f32), axn, t_a, ad, 0, cfg.dit.eps);
        k.gemmBf16(e, axn, model.a_out.w, model.a_out.b, .{ .buf = ws.a_vel }, t_a, cfg.dit.a_out_ch, ad);
        e.end();
        try mk.commitAndWait(cb);
    }

    // X0 = latent_f32 - vel_bf16 * sigma (matching PyTorch to_denoised(latent_bf16, vel_bf16, sigma)).
    const v_vel_s = (Ref{ .buf = ws.v_vel }).constSlice(u16, v_lat_f32.len);
    for (v_bf_dst, v_vel_s, v_x0_out) |xh, vh_b, *o| {
        o.* = bf16.value(xh) - bf16.value(vh_b) * sigma_v;
    }
    const a_vel_s = (Ref{ .buf = ws.a_vel }).constSlice(u16, a_lat_f32.len);
    for (a_bf_dst, a_vel_s, a_x0_out) |xh, vh_b, *o| {
        o.* = bf16.value(xh) - bf16.value(vh_b) * sigma_a;
    }
}
