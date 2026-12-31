//! CUDA 48-layer Dual-Stream Audio-Video DiT with resident (GB10) and streamed (RTX 5090) BF16 residency.
const std = @import("std");
const cuda = @import("cuda");
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const ck = @import("cuda_kernels.zig");
const res = @import("cuda_residency.zig");

const LinearDev = struct {
    w: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,

    fn load(d: *const cuda.Driver, tf: *const ckpt.TensorFile, pfx: []const u8, out_d: usize, in_d: usize) !LinearDev {
        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        const wn = std.fmt.bufPrint(&b0, "{s}.weight", .{pfx}) catch unreachable;
        const bn = std.fmt.bufPrint(&b1, "{s}.bias", .{pfx}) catch unreachable;
        var w = try cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor(wn, .bf16, &.{ out_d, in_d })).bytes);
        errdefer w.free();
        const b = try cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor(bn, .bf16, &.{out_d})).bytes);
        return .{ .w = w, .b = b };
    }

    fn free(self: *LinearDev) void {
        self.w.free();
        self.b.free();
    }
};

const AdaDev = struct {
    lin1: LinearDev,
    lin2: LinearDev,
    lin_out: LinearDev,
    dim: usize,
    coeff: usize,

    fn load(d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, dim: usize, coeff: usize) !AdaDev {
        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        const p1 = std.fmt.bufPrint(&b0, "model.diffusion_model.{s}.emb.timestep_embedder.linear_1", .{name}) catch unreachable;
        const p2 = std.fmt.bufPrint(&b1, "model.diffusion_model.{s}.emb.timestep_embedder.linear_2", .{name}) catch unreachable;
        const po = std.fmt.bufPrint(&b2, "model.diffusion_model.{s}.linear", .{name}) catch unreachable;
        var l1 = try LinearDev.load(d, tf, p1, dim, 256);
        errdefer l1.free();
        var l2 = try LinearDev.load(d, tf, p2, dim, dim);
        errdefer l2.free();
        const lo = try LinearDev.load(d, tf, po, dim * coeff, dim);
        return .{ .lin1 = l1, .lin2 = l2, .lin_out = lo, .dim = dim, .coeff = coeff };
    }

    fn free(self: *AdaDev) void {
        self.lin1.free();
        self.lin2.free();
        self.lin_out.free();
    }
};

const AttnPtrs = struct {
    qw: u64,
    qb: u64,
    kw: u64,
    kb: u64,
    vw: u64,
    vb: u64,
    qn: u64,
    kn: u64,
    gw: u64,
    gb: u64,
    ow: u64,
    ob: u64,
};

const attn_tensors: usize = 12;
const block_tensors: usize = 6 * attn_tensors + 2 + 4 + 6;
const idx_attn1: usize = 0;
const idx_attn2: usize = 12;
const idx_a_attn1: usize = 24;
const idx_a_attn2: usize = 36;
const idx_a2v: usize = 48;
const idx_v2a: usize = 60;
const idx_ff0_w: usize = 72;
const idx_ff2_w: usize = 73;
const idx_aff0_w: usize = 74;
const idx_aff0_b: usize = 75;
const idx_aff2_w: usize = 76;
const idx_aff2_b: usize = 77;
const idx_v_sst: usize = 78;
const idx_vp_sst: usize = 79;
const idx_a_sst: usize = 80;
const idx_ap_sst: usize = 81;
const idx_ca_v_sst: usize = 82;
const idx_ca_a_sst: usize = 83;

fn appendAttnNames(aa: std.mem.Allocator, out: [][]const u8, off: usize, pfx: []const u8) !void {
    out[off + 0] = try std.fmt.allocPrint(aa, "{s}.to_q.weight", .{pfx});
    out[off + 1] = try std.fmt.allocPrint(aa, "{s}.to_q.bias", .{pfx});
    out[off + 2] = try std.fmt.allocPrint(aa, "{s}.to_k.weight", .{pfx});
    out[off + 3] = try std.fmt.allocPrint(aa, "{s}.to_k.bias", .{pfx});
    out[off + 4] = try std.fmt.allocPrint(aa, "{s}.to_v.weight", .{pfx});
    out[off + 5] = try std.fmt.allocPrint(aa, "{s}.to_v.bias", .{pfx});
    out[off + 6] = try std.fmt.allocPrint(aa, "{s}.q_norm.weight", .{pfx});
    out[off + 7] = try std.fmt.allocPrint(aa, "{s}.k_norm.weight", .{pfx});
    out[off + 8] = try std.fmt.allocPrint(aa, "{s}.to_gate_logits.weight", .{pfx});
    out[off + 9] = try std.fmt.allocPrint(aa, "{s}.to_gate_logits.bias", .{pfx});
    out[off + 10] = try std.fmt.allocPrint(aa, "{s}.to_out.0.weight", .{pfx});
    out[off + 11] = try std.fmt.allocPrint(aa, "{s}.to_out.0.bias", .{pfx});
}

fn attnAt(bank: *const res.BlockBank, base: u64, bi: usize, off: usize) AttnPtrs {
    return .{
        .qw = bank.tensorPtr(base, bi, off + 0),
        .qb = bank.tensorPtr(base, bi, off + 1),
        .kw = bank.tensorPtr(base, bi, off + 2),
        .kb = bank.tensorPtr(base, bi, off + 3),
        .vw = bank.tensorPtr(base, bi, off + 4),
        .vb = bank.tensorPtr(base, bi, off + 5),
        .qn = bank.tensorPtr(base, bi, off + 6),
        .kn = bank.tensorPtr(base, bi, off + 7),
        .gw = bank.tensorPtr(base, bi, off + 8),
        .gb = bank.tensorPtr(base, bi, off + 9),
        .ow = bank.tensorPtr(base, bi, off + 10),
        .ob = bank.tensorPtr(base, bi, off + 11),
    };
}

fn buildDitBank(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    mode: res.Mode,
    tf: *const ckpt.TensorFile,
) !res.BlockBank {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const blocks = try aa.alloc(res.BlockNames, cfg.dit.layers);
    for (0..cfg.dit.layers) |i| {
        const names = try aa.alloc([]const u8, block_tensors);
        const p = try std.fmt.allocPrint(aa, "model.diffusion_model.transformer_blocks.{d}", .{i});
        try appendAttnNames(aa, names, idx_attn1, try std.fmt.allocPrint(aa, "{s}.attn1", .{p}));
        try appendAttnNames(aa, names, idx_attn2, try std.fmt.allocPrint(aa, "{s}.attn2", .{p}));
        try appendAttnNames(aa, names, idx_a_attn1, try std.fmt.allocPrint(aa, "{s}.audio_attn1", .{p}));
        try appendAttnNames(aa, names, idx_a_attn2, try std.fmt.allocPrint(aa, "{s}.audio_attn2", .{p}));
        try appendAttnNames(aa, names, idx_a2v, try std.fmt.allocPrint(aa, "{s}.audio_to_video_attn", .{p}));
        try appendAttnNames(aa, names, idx_v2a, try std.fmt.allocPrint(aa, "{s}.video_to_audio_attn", .{p}));
        names[idx_ff0_w] = try std.fmt.allocPrint(aa, "{s}.ff.net.0.proj.weight", .{p});
        names[idx_ff2_w] = try std.fmt.allocPrint(aa, "{s}.ff.net.2.weight", .{p});
        names[idx_aff0_w] = try std.fmt.allocPrint(aa, "{s}.audio_ff.net.0.proj.weight", .{p});
        names[idx_aff0_b] = try std.fmt.allocPrint(aa, "{s}.audio_ff.net.0.proj.bias", .{p});
        names[idx_aff2_w] = try std.fmt.allocPrint(aa, "{s}.audio_ff.net.2.weight", .{p});
        names[idx_aff2_b] = try std.fmt.allocPrint(aa, "{s}.audio_ff.net.2.bias", .{p});
        names[idx_v_sst] = try std.fmt.allocPrint(aa, "{s}.scale_shift_table", .{p});
        names[idx_vp_sst] = try std.fmt.allocPrint(aa, "{s}.prompt_scale_shift_table", .{p});
        names[idx_a_sst] = try std.fmt.allocPrint(aa, "{s}.audio_scale_shift_table", .{p});
        names[idx_ap_sst] = try std.fmt.allocPrint(aa, "{s}.audio_prompt_scale_shift_table", .{p});
        names[idx_ca_v_sst] = try std.fmt.allocPrint(aa, "{s}.scale_shift_table_a2v_ca_video", .{p});
        names[idx_ca_a_sst] = try std.fmt.allocPrint(aa, "{s}.scale_shift_table_a2v_ca_audio", .{p});
        blocks[i] = .{ .names = names };
    }
    return res.BlockBank.initFromSafetensors(gpa, d, ctx, mode, tf, blocks);
}

pub const DitModel = struct {
    bank: res.BlockBank,
    v_patch: LinearDev,
    a_patch: LinearDev,
    v_out: LinearDev,
    a_out: LinearDev,
    v_out_sst: cuda.DeviceBuffer,
    a_out_sst: cuda.DeviceBuffer,
    kf_pos_emb: ?cuda.DeviceBuffer,
    ada_v: AdaDev,
    ada_a: AdaDev,
    ada_vp: AdaDev,
    ada_ap: AdaDev,
    ada_v_ca_ss: AdaDev,
    ada_a_ca_ss: AdaDev,
    ada_a2v_gate: AdaDev,
    ada_v2a_gate: AdaDev,

    /// Loads the 48-block Dual-Stream DiT using `.resident` on >= 52 GiB VRAM or `.streamed` on 32 GiB GPUs.
    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        ctx: *const cuda.Context,
        mode: res.Mode,
        path: []const u8,
    ) !DitModel {
        var tf = try ckpt.TensorFile.open(gpa, io, path);
        defer tf.close(io);

        const vd = cfg.dit.v_dim;
        const ad = cfg.dit.a_dim;
        var v_patch = try LinearDev.load(d, &tf, "model.diffusion_model.patchify_proj", vd, cfg.dit.v_in_ch);
        errdefer v_patch.free();
        var a_patch = try LinearDev.load(d, &tf, "model.diffusion_model.audio_patchify_proj", ad, cfg.dit.a_in_ch);
        errdefer a_patch.free();
        var v_out = try LinearDev.load(d, &tf, "model.diffusion_model.proj_out", cfg.dit.v_out_ch, vd);
        errdefer v_out.free();
        var a_out = try LinearDev.load(d, &tf, "model.diffusion_model.audio_proj_out", cfg.dit.a_out_ch, ad);
        errdefer a_out.free();
        var v_out_sst = try cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor("model.diffusion_model.scale_shift_table", .f32, &.{ 2, vd })).bytes);
        errdefer v_out_sst.free();
        var a_out_sst = try cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor("model.diffusion_model.audio_scale_shift_table", .f32, &.{ 2, ad })).bytes);
        errdefer a_out_sst.free();
        const kf_name = "model.diffusion_model.keyframes_abs_pos_embedding";
        var kf_pos: ?cuda.DeviceBuffer = if (tf.hasTensor(kf_name))
            try cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor(kf_name, .bf16, &.{ 1, vd })).bytes)
        else
            null;
        errdefer if (kf_pos) |*b| b.free();

        var ada_v = try AdaDev.load(d, &tf, "adaln_single", vd, 9);
        errdefer ada_v.free();
        var ada_a = try AdaDev.load(d, &tf, "audio_adaln_single", ad, 9);
        errdefer ada_a.free();
        var ada_vp = try AdaDev.load(d, &tf, "prompt_adaln_single", vd, 2);
        errdefer ada_vp.free();
        var ada_ap = try AdaDev.load(d, &tf, "audio_prompt_adaln_single", ad, 2);
        errdefer ada_ap.free();
        var ada_v_ca_ss = try AdaDev.load(d, &tf, "av_ca_video_scale_shift_adaln_single", vd, 4);
        errdefer ada_v_ca_ss.free();
        var ada_a_ca_ss = try AdaDev.load(d, &tf, "av_ca_audio_scale_shift_adaln_single", ad, 4);
        errdefer ada_a_ca_ss.free();
        var ada_a2v_gate = try AdaDev.load(d, &tf, "av_ca_a2v_gate_adaln_single", vd, 1);
        errdefer ada_a2v_gate.free();
        var ada_v2a_gate = try AdaDev.load(d, &tf, "av_ca_v2a_gate_adaln_single", ad, 1);
        errdefer ada_v2a_gate.free();

        const bank = try buildDitBank(gpa, d, ctx, mode, &tf);
        return .{
            .bank = bank,
            .v_patch = v_patch,
            .a_patch = a_patch,
            .v_out = v_out,
            .a_out = a_out,
            .v_out_sst = v_out_sst,
            .a_out_sst = a_out_sst,
            .kf_pos_emb = kf_pos,
            .ada_v = ada_v,
            .ada_a = ada_a,
            .ada_vp = ada_vp,
            .ada_ap = ada_ap,
            .ada_v_ca_ss = ada_v_ca_ss,
            .ada_a_ca_ss = ada_a_ca_ss,
            .ada_a2v_gate = ada_a2v_gate,
            .ada_v2a_gate = ada_v2a_gate,
        };
    }

    pub fn deinit(self: *DitModel) void {
        self.bank.deinit();
        self.ada_v2a_gate.free();
        self.ada_a2v_gate.free();
        self.ada_a_ca_ss.free();
        self.ada_v_ca_ss.free();
        self.ada_ap.free();
        self.ada_vp.free();
        self.ada_a.free();
        self.ada_v.free();
        if (self.kf_pos_emb) |*b| b.free();
        self.a_out_sst.free();
        self.v_out_sst.free();
        self.a_out.free();
        self.v_out.free();
        self.a_patch.free();
        self.v_patch.free();
        self.* = undefined;
    }
};

/// Reusable per-stage CUDA scratch buffers and precomputed RoPE tables for one `(f_lat, h_lat, w_lat, t_a)` shape.
pub const DitWorkspace = struct {
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    t_v: usize,
    t_a: usize,
    t_ctx: usize,
    v_cos: cuda.DeviceBuffer,
    v_sin: cuda.DeviceBuffer,
    a_cos: cuda.DeviceBuffer,
    a_sin: cuda.DeviceBuffer,
    vc_cos: cuda.DeviceBuffer,
    vc_sin: cuda.DeviceBuffer,
    v_ctx: cuda.DeviceBuffer,
    a_ctx: cuda.DeviceBuffer,
    sin_v: cuda.DeviceBuffer,
    sin_a: cuda.DeviceBuffer,
    ada_tmp: cuda.DeviceBuffer,
    v_emb: cuda.DeviceBuffer,
    a_emb: cuda.DeviceBuffer,
    v_mod: cuda.DeviceBuffer,
    a_mod: cuda.DeviceBuffer,
    vp_mod: cuda.DeviceBuffer,
    ap_mod: cuda.DeviceBuffer,
    v_ca_ss: cuda.DeviceBuffer,
    a_ca_ss: cuda.DeviceBuffer,
    v_ca_gate: cuda.DeviceBuffer,
    a_ca_gate: cuda.DeviceBuffer,
    v_lat_bf: cuda.DeviceBuffer,
    a_lat_bf: cuda.DeviceBuffer,
    vx: cuda.DeviceBuffer,
    ax: cuda.DeviceBuffer,
    vx_norm: cuda.DeviceBuffer,
    ax_norm: cuda.DeviceBuffer,
    ctx_mod: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    k_buf: cuda.DeviceBuffer,
    v_buf: cuda.DeviceBuffer,
    attn_buf: cuda.DeviceBuffer,
    gate_buf: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    a2v_out: cuda.DeviceBuffer,
    ff_buf: cuda.DeviceBuffer,
    v_vel: cuda.DeviceBuffer,
    a_vel: cuda.DeviceBuffer,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        t_a: usize,
        fps: f32,
        v_ctx_host: []const u16,
        a_ctx_host: []const u16,
    ) !DitWorkspace {
        const vd = cfg.dit.v_dim;
        const ad = cfg.dit.a_dim;
        const t_v = f_lat * h_lat * w_lat;
        const t_ctx = cfg.gemma4.max_tokens;
        const max_tok = @max(t_v, @max(t_a, t_ctx));

        var v3 = try rope.video3dRope(gpa, f_lat, h_lat, w_lat, fps);
        defer v3.deinit(gpa);
        var a1 = try rope.audio1dRope(gpa, t_a);
        defer a1.deinit(gpa);
        var vc = try rope.videoCross1dRope(gpa, f_lat, h_lat, w_lat, fps);
        defer vc.deinit(gpa);

        var ws: DitWorkspace = .{
            .f_lat = f_lat,
            .h_lat = h_lat,
            .w_lat = w_lat,
            .t_v = t_v,
            .t_a = t_a,
            .t_ctx = t_ctx,
            .v_cos = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v3.cos_bf16)),
            .v_sin = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v3.sin_bf16)),
            .a_cos = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(a1.cos_bf16)),
            .a_sin = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(a1.sin_bf16)),
            .vc_cos = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(vc.cos_bf16)),
            .vc_sin = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(vc.sin_bf16)),
            .v_ctx = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v_ctx_host)),
            .a_ctx = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(a_ctx_host)),
            .sin_v = try cuda.DeviceBuffer.alloc(d, 256 * 2),
            .sin_a = try cuda.DeviceBuffer.alloc(d, 256 * 2),
            .ada_tmp = try cuda.DeviceBuffer.alloc(d, vd * 2),
            .v_emb = try cuda.DeviceBuffer.alloc(d, vd * 2),
            .a_emb = try cuda.DeviceBuffer.alloc(d, ad * 2),
            .v_mod = try cuda.DeviceBuffer.alloc(d, 9 * vd * 2),
            .a_mod = try cuda.DeviceBuffer.alloc(d, 9 * ad * 2),
            .vp_mod = try cuda.DeviceBuffer.alloc(d, 2 * vd * 2),
            .ap_mod = try cuda.DeviceBuffer.alloc(d, 2 * ad * 2),
            .v_ca_ss = try cuda.DeviceBuffer.alloc(d, 4 * vd * 2),
            .a_ca_ss = try cuda.DeviceBuffer.alloc(d, 4 * ad * 2),
            .v_ca_gate = try cuda.DeviceBuffer.alloc(d, vd * 2),
            .a_ca_gate = try cuda.DeviceBuffer.alloc(d, ad * 2),
            .v_lat_bf = try cuda.DeviceBuffer.alloc(d, t_v * cfg.dit.v_in_ch * 2),
            .a_lat_bf = try cuda.DeviceBuffer.alloc(d, t_a * cfg.dit.a_in_ch * 2),
            .vx = try cuda.DeviceBuffer.alloc(d, t_v * vd * 2),
            .ax = try cuda.DeviceBuffer.alloc(d, t_a * ad * 2),
            .vx_norm = try cuda.DeviceBuffer.alloc(d, t_v * vd * 2),
            .ax_norm = try cuda.DeviceBuffer.alloc(d, t_a * ad * 2),
            .ctx_mod = try cuda.DeviceBuffer.alloc(d, t_ctx * vd * 2),
            .q_buf = try cuda.DeviceBuffer.alloc(d, max_tok * vd * 2),
            .k_buf = try cuda.DeviceBuffer.alloc(d, max_tok * vd * 2),
            .v_buf = try cuda.DeviceBuffer.alloc(d, max_tok * vd * 2),
            .attn_buf = try cuda.DeviceBuffer.alloc(d, max_tok * vd * 2),
            .gate_buf = try cuda.DeviceBuffer.alloc(d, max_tok * cfg.dit.v_heads * 2),
            .proj_buf = try cuda.DeviceBuffer.alloc(d, max_tok * vd * 2),
            .a2v_out = try cuda.DeviceBuffer.alloc(d, t_v * vd * 2),
            .ff_buf = try cuda.DeviceBuffer.alloc(d, @max(t_v * vd * 4, t_a * ad * 4) * 2),
            .v_vel = try cuda.DeviceBuffer.alloc(d, t_v * cfg.dit.v_out_ch * 2),
            .a_vel = try cuda.DeviceBuffer.alloc(d, t_a * cfg.dit.a_out_ch * 2),
        };
        errdefer ws.deinit();
        return ws;
    }

    pub fn deinit(self: *DitWorkspace) void {
        inline for (.{
            "v_cos",    "v_sin",    "a_cos",   "a_sin",     "vc_cos",    "vc_sin",   "v_ctx",    "a_ctx",
            "sin_v",    "sin_a",    "ada_tmp", "v_emb",     "a_emb",     "v_mod",    "a_mod",    "vp_mod",
            "ap_mod",   "v_ca_ss",  "a_ca_ss", "v_ca_gate", "a_ca_gate", "v_lat_bf", "a_lat_bf", "vx",
            "ax",       "vx_norm",  "ax_norm", "ctx_mod",   "q_buf",     "k_buf",    "v_buf",    "attn_buf",
            "gate_buf", "proj_buf", "a2v_out", "ff_buf",    "v_vel",     "a_vel",
        }) |field| @field(self, field).free();
        self.* = undefined;
    }
};

fn runAda(k: *ck.Kernels, s: cuda.Stream, ada: *const AdaDev, sin_p: u64, tmp_p: u64, emb_out: u64, mod_out: u64) !void {
    try k.linearBf16(s, sin_p, ada.lin1.w.ptr, ada.lin1.b.ptr, tmp_p, 1, ada.dim, 256);
    try k.ditSilu(s, tmp_p, ada.dim);
    try k.linearBf16(s, tmp_p, ada.lin2.w.ptr, ada.lin2.b.ptr, emb_out, 1, ada.dim, ada.dim);
    try k.dit_mod.d.check(k.dit_mod.d.api.cuMemcpyDtoDAsync_v2(tmp_p, emb_out, ada.dim * 2, s.handle), "cuMemcpyDtoDAsync");
    try k.ditSilu(s, tmp_p, ada.dim);
    try k.linearBf16(s, tmp_p, ada.lin_out.w.ptr, ada.lin_out.b.ptr, mod_out, 1, ada.dim * ada.coeff, ada.dim);
}

fn runAttn(
    k: *ck.Kernels,
    s: cuda.Stream,
    w: AttnPtrs,
    x: u64,
    ctx_p: u64,
    ws: *const DitWorkspace,
    q_cos: u64,
    q_sin: u64,
    k_cos: u64,
    k_sin: u64,
    out_p: u64,
    l_q: usize,
    l_kv: usize,
    q_dim: usize,
    ctx_dim: usize,
    inner: usize,
    heads: usize,
) !void {
    const hd = inner / heads;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    try k.linearBf16(s, x, w.qw, w.qb, ws.q_buf.ptr, l_q, inner, q_dim);
    try k.linearBf16(s, ctx_p, w.kw, w.kb, ws.k_buf.ptr, l_kv, inner, ctx_dim);
    try k.linearBf16(s, ctx_p, w.vw, w.vb, ws.v_buf.ptr, l_kv, inner, ctx_dim);
    try k.ditFullQkNorm(s, ws.q_buf.ptr, w.qn, ws.q_buf.ptr, l_q, inner, cfg.dit.eps);
    try k.ditFullQkNorm(s, ws.k_buf.ptr, w.kn, ws.k_buf.ptr, l_kv, inner, cfg.dit.eps);
    if (q_cos != 0) try k.ditApplySplitRope(s, ws.q_buf.ptr, q_cos, q_sin, l_q, heads, hd, heads);
    if (k_cos != 0) try k.ditApplySplitRope(s, ws.k_buf.ptr, k_cos, k_sin, l_kv, heads, hd, heads);
    try k.fa2(s, ws.q_buf.ptr, ws.k_buf.ptr, ws.v_buf.ptr, ws.attn_buf.ptr, l_q, l_kv, heads, hd, scale);
    try k.linearBf16(s, x, w.gw, w.gb, ws.gate_buf.ptr, l_q, heads, q_dim);
    try k.ditHeadGate(s, ws.attn_buf.ptr, ws.gate_buf.ptr, l_q, heads, hd);
    try k.linearBf16(s, ws.attn_buf.ptr, w.ow, w.ob, out_p, l_q, q_dim, inner);
}

/// Runs one 48-layer Dual-Stream DiT step, converting BF16 velocity into FP32 `x0 = bf16(latent) - bf16(vel)*sigma`.
pub fn forwardX0(
    gpa: std.mem.Allocator,
    model: *DitModel,
    ws: *DitWorkspace,
    stream: cuda.Stream,
    k: *ck.Kernels,
    v_lat_f32: []const f32,
    a_lat_f32: []const f32,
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
    const v_bf = vd * 2;
    const a_bf = ad * 2;
    const v_f32 = vd * 4;
    const a_f32 = ad * 4;

    const v_bf_host = try gpa.alloc(u16, v_lat_f32.len);
    defer gpa.free(v_bf_host);
    for (v_lat_f32, v_bf_host) |v, *o| o.* = bf16.bits(v);
    const a_bf_host = try gpa.alloc(u16, a_lat_f32.len);
    defer gpa.free(a_bf_host);
    for (a_lat_f32, a_bf_host) |v, *o| o.* = bf16.bits(v);

    try ws.v_lat_bf.upload(0, std.mem.sliceAsBytes(v_bf_host));
    try ws.a_lat_bf.upload(0, std.mem.sliceAsBytes(a_bf_host));

    var sv_arr: [256]u16 = undefined;
    var sa_arr: [256]u16 = undefined;
    rope.sinusoidalTimestep(sigma_v * cfg.dit.timestep_scale, &sv_arr);
    rope.sinusoidalTimestep(sigma_a * cfg.dit.timestep_scale, &sa_arr);
    try ws.sin_v.upload(0, std.mem.sliceAsBytes(&sv_arr));
    try ws.sin_a.upload(0, std.mem.sliceAsBytes(&sa_arr));

    try runAda(k, stream, &model.ada_v, ws.sin_v.ptr, ws.ada_tmp.ptr, ws.v_emb.ptr, ws.v_mod.ptr);
    try runAda(k, stream, &model.ada_a, ws.sin_a.ptr, ws.ada_tmp.ptr, ws.a_emb.ptr, ws.a_mod.ptr);
    try runAda(k, stream, &model.ada_vp, ws.sin_v.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.vp_mod.ptr);
    try runAda(k, stream, &model.ada_ap, ws.sin_a.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.ap_mod.ptr);
    try runAda(k, stream, &model.ada_v_ca_ss, ws.sin_v.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.v_ca_ss.ptr);
    try runAda(k, stream, &model.ada_a_ca_ss, ws.sin_a.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.a_ca_ss.ptr);
    // Cross-modality gate timesteps: a2v uses sigma_a, v2a uses sigma_v.
    try runAda(k, stream, &model.ada_a2v_gate, ws.sin_a.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.v_ca_gate.ptr);
    try runAda(k, stream, &model.ada_v2a_gate, ws.sin_v.ptr, ws.ada_tmp.ptr, ws.proj_buf.ptr, ws.a_ca_gate.ptr);

    try k.linearBf16(stream, ws.v_lat_bf.ptr, model.v_patch.w.ptr, model.v_patch.b.ptr, ws.vx.ptr, t_v, vd, cfg.dit.v_in_ch);
    if (model.kf_pos_emb) |kf| try k.ditAddRow0Bias(stream, ws.vx.ptr, kf.ptr, ws.h_lat * ws.w_lat, vd);
    try k.linearBf16(stream, ws.a_lat_bf.ptr, model.a_patch.w.ptr, model.a_patch.b.ptr, ws.ax.ptr, t_a, ad, cfg.dit.a_in_ch);

    const bank = &model.bank;
    try bank.beginPass();
    for (0..cfg.dit.layers) |i| {
        const base = try bank.acquire(i, stream);
        const v_sst = bank.tensorPtr(base, i, idx_v_sst);
        const vp_sst = bank.tensorPtr(base, i, idx_vp_sst);
        const a_sst = bank.tensorPtr(base, i, idx_a_sst);
        const ap_sst = bank.tensorPtr(base, i, idx_ap_sst);
        const ca_v = bank.tensorPtr(base, i, idx_ca_v_sst);
        const ca_a = bank.tensorPtr(base, i, idx_ca_a_sst);

        // 1. Video self-attention and text cross-attention.
        try k.ditRmsModulate(stream, ws.vx.ptr, ws.v_mod.ptr, ws.v_mod.ptr + v_bf, v_sst, v_sst + v_f32, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
        try runAttn(k, stream, attnAt(bank, base, i, idx_attn1), ws.vx_norm.ptr, ws.vx_norm.ptr, ws, ws.v_cos.ptr, ws.v_sin.ptr, ws.v_cos.ptr, ws.v_sin.ptr, ws.proj_buf.ptr, t_v, t_v, vd, vd, vd, vh);
        try k.ditGateResidual(stream, ws.vx.ptr, ws.proj_buf.ptr, ws.v_mod.ptr + 2 * v_bf, v_sst + 2 * v_f32, t_v, vd, 0);

        try k.ditRmsModulate(stream, ws.vx.ptr, ws.v_mod.ptr + 6 * v_bf, ws.v_mod.ptr + 7 * v_bf, v_sst + 6 * v_f32, v_sst + 7 * v_f32, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
        try k.ditModulateOnly(stream, ws.v_ctx.ptr, ws.vp_mod.ptr, ws.vp_mod.ptr + v_bf, vp_sst, vp_sst + v_f32, ws.ctx_mod.ptr, t_ctx, vd, 0);
        try runAttn(k, stream, attnAt(bank, base, i, idx_attn2), ws.vx_norm.ptr, ws.ctx_mod.ptr, ws, 0, 0, 0, 0, ws.proj_buf.ptr, t_v, t_ctx, vd, vd, vd, vh);
        try k.ditGateResidual(stream, ws.vx.ptr, ws.proj_buf.ptr, ws.v_mod.ptr + 8 * v_bf, v_sst + 8 * v_f32, t_v, vd, 0);

        // 2. Audio self-attention and text cross-attention.
        try k.ditRmsModulate(stream, ws.ax.ptr, ws.a_mod.ptr, ws.a_mod.ptr + a_bf, a_sst, a_sst + a_f32, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
        try runAttn(k, stream, attnAt(bank, base, i, idx_a_attn1), ws.ax_norm.ptr, ws.ax_norm.ptr, ws, ws.a_cos.ptr, ws.a_sin.ptr, ws.a_cos.ptr, ws.a_sin.ptr, ws.proj_buf.ptr, t_a, t_a, ad, ad, ad, ah);
        try k.ditGateResidual(stream, ws.ax.ptr, ws.proj_buf.ptr, ws.a_mod.ptr + 2 * a_bf, a_sst + 2 * a_f32, t_a, ad, 0);

        try k.ditRmsModulate(stream, ws.ax.ptr, ws.a_mod.ptr + 6 * a_bf, ws.a_mod.ptr + 7 * a_bf, a_sst + 6 * a_f32, a_sst + 7 * a_f32, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
        try k.ditModulateOnly(stream, ws.a_ctx.ptr, ws.ap_mod.ptr, ws.ap_mod.ptr + a_bf, ap_sst, ap_sst + a_f32, ws.ctx_mod.ptr, t_ctx, ad, 0);
        try runAttn(k, stream, attnAt(bank, base, i, idx_a_attn2), ws.ax_norm.ptr, ws.ctx_mod.ptr, ws, 0, 0, 0, 0, ws.proj_buf.ptr, t_a, t_ctx, ad, ad, ad, ah);
        try k.ditGateResidual(stream, ws.ax.ptr, ws.proj_buf.ptr, ws.a_mod.ptr + 8 * a_bf, a_sst + 8 * a_f32, t_a, ad, 0);

        // 3. Bidirectional A2V + V2A cross-attention (scale first, shift second; both read pre-AV vx and ax).
        try k.ditRmsModulate(stream, ws.vx.ptr, ws.v_ca_ss.ptr + v_bf, ws.v_ca_ss.ptr, ca_v + v_f32, ca_v, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
        try k.ditRmsModulate(stream, ws.ax.ptr, ws.a_ca_ss.ptr + a_bf, ws.a_ca_ss.ptr, ca_a + a_f32, ca_a, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
        try runAttn(k, stream, attnAt(bank, base, i, idx_a2v), ws.vx_norm.ptr, ws.ax_norm.ptr, ws, ws.vc_cos.ptr, ws.vc_sin.ptr, ws.a_cos.ptr, ws.a_sin.ptr, ws.a2v_out.ptr, t_v, t_a, vd, ad, ad, ah);

        try k.ditRmsModulate(stream, ws.ax.ptr, ws.a_ca_ss.ptr + 3 * a_bf, ws.a_ca_ss.ptr + 2 * a_bf, ca_a + 3 * a_f32, ca_a + 2 * a_f32, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
        try k.ditRmsModulate(stream, ws.vx.ptr, ws.v_ca_ss.ptr + 3 * v_bf, ws.v_ca_ss.ptr + 2 * v_bf, ca_v + 3 * v_f32, ca_v + 2 * v_f32, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
        try runAttn(k, stream, attnAt(bank, base, i, idx_v2a), ws.ax_norm.ptr, ws.vx_norm.ptr, ws, ws.a_cos.ptr, ws.a_sin.ptr, ws.vc_cos.ptr, ws.vc_sin.ptr, ws.proj_buf.ptr, t_a, t_v, ad, vd, ad, ah);

        try k.ditGateResidual(stream, ws.vx.ptr, ws.a2v_out.ptr, ws.v_ca_gate.ptr, ca_v + 4 * v_f32, t_v, vd, 0);
        try k.ditGateResidual(stream, ws.ax.ptr, ws.proj_buf.ptr, ws.a_ca_gate.ptr, ca_a + 4 * a_f32, t_a, ad, 0);

        // 4. Video FF (no bias) and Audio FF (with bias).
        try k.ditRmsModulate(stream, ws.vx.ptr, ws.v_mod.ptr + 3 * v_bf, ws.v_mod.ptr + 4 * v_bf, v_sst + 3 * v_f32, v_sst + 4 * v_f32, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
        try k.linearBf16(stream, ws.vx_norm.ptr, bank.tensorPtr(base, i, idx_ff0_w), null, ws.ff_buf.ptr, t_v, vd * 4, vd);
        try k.ditGeluTanh(stream, ws.ff_buf.ptr, t_v * vd * 4);
        try k.linearBf16(stream, ws.ff_buf.ptr, bank.tensorPtr(base, i, idx_ff2_w), null, ws.proj_buf.ptr, t_v, vd, vd * 4);
        try k.ditGateResidual(stream, ws.vx.ptr, ws.proj_buf.ptr, ws.v_mod.ptr + 5 * v_bf, v_sst + 5 * v_f32, t_v, vd, 0);

        try k.ditRmsModulate(stream, ws.ax.ptr, ws.a_mod.ptr + 3 * a_bf, ws.a_mod.ptr + 4 * a_bf, a_sst + 3 * a_f32, a_sst + 4 * a_f32, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
        try k.linearBf16(stream, ws.ax_norm.ptr, bank.tensorPtr(base, i, idx_aff0_w), bank.tensorPtr(base, i, idx_aff0_b), ws.ff_buf.ptr, t_a, ad * 4, ad);
        try k.ditGeluTanh(stream, ws.ff_buf.ptr, t_a * ad * 4);
        try k.linearBf16(stream, ws.ff_buf.ptr, bank.tensorPtr(base, i, idx_aff2_w), bank.tensorPtr(base, i, idx_aff2_b), ws.proj_buf.ptr, t_a, ad, ad * 4);
        try k.ditGateResidual(stream, ws.ax.ptr, ws.proj_buf.ptr, ws.a_mod.ptr + 5 * a_bf, a_sst + 5 * a_f32, t_a, ad, 0);

        try bank.release(i, stream);
    }

    // Final output heads: weightless LayerNorm + (scale_shift_table + embedded_timestep) -> proj_out.
    try k.ditLnModulate(stream, ws.vx.ptr, ws.v_emb.ptr, ws.v_emb.ptr, model.v_out_sst.ptr, model.v_out_sst.ptr + v_f32, ws.vx_norm.ptr, t_v, vd, 0, cfg.dit.eps);
    try k.linearBf16(stream, ws.vx_norm.ptr, model.v_out.w.ptr, model.v_out.b.ptr, ws.v_vel.ptr, t_v, cfg.dit.v_out_ch, vd);
    try k.ditLnModulate(stream, ws.ax.ptr, ws.a_emb.ptr, ws.a_emb.ptr, model.a_out_sst.ptr, model.a_out_sst.ptr + a_f32, ws.ax_norm.ptr, t_a, ad, 0, cfg.dit.eps);
    try k.linearBf16(stream, ws.ax_norm.ptr, model.a_out.w.ptr, model.a_out.b.ptr, ws.a_vel.ptr, t_a, cfg.dit.a_out_ch, ad);
    try stream.synchronize();

    const v_vel_host = try gpa.alloc(u16, v_lat_f32.len);
    defer gpa.free(v_vel_host);
    const a_vel_host = try gpa.alloc(u16, a_lat_f32.len);
    defer gpa.free(a_vel_host);
    try ws.v_vel.download(0, std.mem.sliceAsBytes(v_vel_host));
    try ws.a_vel.download(0, std.mem.sliceAsBytes(a_vel_host));

    for (v_bf_host, v_vel_host, v_x0_out) |xh, vh_b, *o| {
        o.* = bf16.value(xh) - bf16.value(vh_b) * sigma_v;
    }
    for (a_bf_host, a_vel_host, a_x0_out) |xh, vh_b, *o| {
        o.* = bf16.value(xh) - bf16.value(vh_b) * sigma_a;
    }
}
