//! Typed CUDA kernel and cuBLASLt GEMM wrappers for LTX-2.5 (dit.cu, vae3d.cu, audio.cu).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");

fn int(x: usize) c_int {
    return @intCast(x);
}

fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.launch.Dim3, threads: u32, a: *cuda.Args) !void {
    if (grid.x == 0 or grid.y == 0 or grid.z == 0) return;
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

pub const Kernels = struct {
    dit_mod: cuda.Module,
    vae_mod: cuda.Module,
    audio_mod: cuda.Module,
    vit_k: cuda.vit.Kernels,
    gemms: cuda.vit.Gemms,
    fa2_d128: cuda.Function,
    fa2_d64: cuda.Function,
    g4_embed_scale: cuda.Function,
    g4_mul_scalar: cuda.Function,
    g4_zero_pad_rows: cuda.Function,
    g4_feat_extract_v2: cuda.Function,
    g4_rms_norm: cuda.Function,
    g4_add_scale_residual: cuda.Function,
    g4_qk_rope_vnorm: cuda.Function,
    g4_causal_attn: cuda.Function,
    g4_geglu: cuda.Function,
    dit_rms_modulate: cuda.Function,
    dit_ln_modulate: cuda.Function,
    dit_modulate_only: cuda.Function,
    dit_gate_residual: cuda.Function,
    dit_add_row0_bias: cuda.Function,
    dit_full_qk_norm: cuda.Function,
    dit_apply_split_rope: cuda.Function,
    dit_head_gate: cuda.Function,
    dit_gelu_tanh: cuda.Function,
    dit_silu: cuda.Function,
    dit_x0_from_vel: cuda.Function,
    dit_x0_from_vel_bf16: cuda.Function,
    connector_pack_registers: cuda.Function,
    add_bias_bf16: cuda.Function,
    unnorm_5d: cuda.Function,
    unnorm_5d_f32_to_bf16: cuda.Function,
    norm_5d: cuda.Function,
    pixel_norm_silu: cuda.Function,
    group_norm_silu: cuda.Function,
    add_bf16: cuda.Function,
    add_silu_bf16: cuda.Function,
    im2col_3d: cuda.Function,
    im2col_2d: cuda.Function,
    d2s_3d: cuda.Function,
    pixel_shuffle_2d: cuda.Function,
    unpatchify_rgb: cuda.Function,
    na3d_qkv_rope: cuda.Function,
    na3d_attn: cuda.Function,
    swiglu_bf16: cuda.Function,
    patchify_4: cuda.Function,
    vae_rms_mod_bf16: cuda.Function,
    audio_unnorm: cuda.Function,
    audio_unnorm_f32: cuda.Function,
    audio_vae_to_vocoder_f32: cuda.Function,
    causal_im2col_2d: cuda.Function,
    nearest_up2d: cuda.Function,
    drop_t0: cuda.Function,
    conv1d_f32: cuda.Function,
    conv_transpose1d_f32: cuda.Function,
    upsample1d_f32: cuda.Function,
    snakebeta_f32: cuda.Function,
    downsample1d_f32: cuda.Function,
    mel_stft_post_f32: cuda.Function,
    hann_sinc_3x_add_clamp_f32: cuda.Function,
    add_scale_f32: cuda.Function,
    clamp_f32: cuda.Function,

    pub const fa2_d128_smem: u32 = 48 * 1024;
    pub const fa2_d64_smem: u32 = 24 * 1024;

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver) !Kernels {
        if (!diff.images.available) return error.BuiltWithoutKernels;
        var dit_mod = try cuda.Module.load(d, diff.images.ltx2_dit);
        errdefer dit_mod.unload();
        var vae_mod = try cuda.Module.load(d, diff.images.ltx2_vae);
        errdefer vae_mod.unload();
        var audio_mod = try cuda.Module.load(d, diff.images.ltx2_audio);
        errdefer audio_mod.unload();
        var vit_k = try cuda.vit.Kernels.load(d);
        errdefer vit_k.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();

        const fa128 = try dit_mod.function("ltx2_fa2_d128");
        const fa64 = try dit_mod.function("ltx2_fa2_d64");
        try fa128.allowDynamicShared(fa2_d128_smem);
        try fa64.allowDynamicShared(fa2_d64_smem);

        return .{
            .dit_mod = dit_mod,
            .vae_mod = vae_mod,
            .audio_mod = audio_mod,
            .vit_k = vit_k,
            .gemms = gemms,
            .fa2_d128 = fa128,
            .fa2_d64 = fa64,
            .g4_embed_scale = try dit_mod.function("ltx2_g4_embed_scale"),
            .g4_mul_scalar = try dit_mod.function("ltx2_g4_mul_scalar"),
            .g4_zero_pad_rows = try dit_mod.function("ltx2_g4_zero_pad_rows"),
            .g4_feat_extract_v2 = try dit_mod.function("ltx2_g4_feat_extract_v2"),
            .g4_rms_norm = try dit_mod.function("ltx2_g4_rms_norm"),
            .g4_add_scale_residual = try dit_mod.function("ltx2_g4_add_scale_residual"),
            .g4_qk_rope_vnorm = try dit_mod.function("ltx2_g4_qk_rope_vnorm"),
            .g4_causal_attn = try dit_mod.function("ltx2_g4_causal_attn"),
            .g4_geglu = try dit_mod.function("ltx2_g4_geglu"),
            .dit_rms_modulate = try dit_mod.function("ltx2_dit_rms_modulate"),
            .dit_ln_modulate = try dit_mod.function("ltx2_dit_ln_modulate"),
            .dit_modulate_only = try dit_mod.function("ltx2_dit_modulate_only"),
            .dit_gate_residual = try dit_mod.function("ltx2_dit_gate_residual"),
            .dit_add_row0_bias = try dit_mod.function("ltx2_dit_add_row0_bias"),
            .dit_full_qk_norm = try dit_mod.function("ltx2_dit_full_qk_norm"),
            .dit_apply_split_rope = try dit_mod.function("ltx2_dit_apply_split_rope"),
            .dit_head_gate = try dit_mod.function("ltx2_dit_head_gate"),
            .dit_gelu_tanh = try dit_mod.function("ltx2_dit_gelu_tanh"),
            .dit_silu = try dit_mod.function("ltx2_dit_silu"),
            .dit_x0_from_vel = try dit_mod.function("ltx2_dit_x0_from_vel"),
            .dit_x0_from_vel_bf16 = try dit_mod.function("ltx2_dit_x0_from_vel_bf16"),
            .connector_pack_registers = try dit_mod.function("ltx2_connector_pack_registers"),
            .add_bias_bf16 = try dit_mod.function("ltx2_add_bias_bf16"),
            .unnorm_5d = try vae_mod.function("ltx2_unnorm_5d"),
            .unnorm_5d_f32_to_bf16 = try vae_mod.function("ltx2_unnorm_5d_f32_to_bf16"),
            .norm_5d = try vae_mod.function("ltx2_norm_5d"),
            .pixel_norm_silu = try vae_mod.function("ltx2_pixel_norm_silu"),
            .group_norm_silu = try vae_mod.function("ltx2_group_norm_silu"),
            .add_bf16 = try vae_mod.function("ltx2_add_bf16"),
            .add_silu_bf16 = try vae_mod.function("ltx2_add_silu_bf16"),
            .im2col_3d = try vae_mod.function("ltx2_im2col_3d"),
            .im2col_2d = try vae_mod.function("ltx2_im2col_2d"),
            .d2s_3d = try vae_mod.function("ltx2_d2s_3d"),
            .pixel_shuffle_2d = try vae_mod.function("ltx2_pixel_shuffle_2d"),
            .unpatchify_rgb = try vae_mod.function("ltx2_unpatchify_rgb"),
            .na3d_qkv_rope = try vae_mod.function("ltx2_na3d_qkv_rope"),
            .na3d_attn = try vae_mod.function("ltx2_na3d_attn"),
            .swiglu_bf16 = try vae_mod.function("ltx2_swiglu_bf16"),
            .patchify_4 = try vae_mod.function("ltx2_patchify_4"),
            .vae_rms_mod_bf16 = try vae_mod.function("ltx2_vae_rms_mod_bf16"),
            .audio_unnorm = try audio_mod.function("ltx2_audio_unnorm"),
            .audio_unnorm_f32 = try audio_mod.function("ltx2_audio_unnorm_f32"),
            .audio_vae_to_vocoder_f32 = try audio_mod.function("ltx2_audio_vae_to_vocoder_f32"),
            .causal_im2col_2d = try audio_mod.function("ltx2_causal_im2col_2d"),
            .nearest_up2d = try audio_mod.function("ltx2_nearest_up2d"),
            .drop_t0 = try audio_mod.function("ltx2_drop_t0"),
            .conv1d_f32 = try audio_mod.function("ltx2_conv1d_f32"),
            .conv_transpose1d_f32 = try audio_mod.function("ltx2_conv_transpose1d_f32"),
            .upsample1d_f32 = try audio_mod.function("ltx2_upsample1d_f32"),
            .snakebeta_f32 = try audio_mod.function("ltx2_snakebeta_f32"),
            .downsample1d_f32 = try audio_mod.function("ltx2_downsample1d_f32"),
            .mel_stft_post_f32 = try audio_mod.function("ltx2_mel_stft_post_f32"),
            .hann_sinc_3x_add_clamp_f32 = try audio_mod.function("ltx2_hann_sinc_3x_add_clamp_f32"),
            .add_scale_f32 = try audio_mod.function("ltx2_add_scale_f32"),
            .clamp_f32 = try audio_mod.function("ltx2_clamp_f32"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.gemms.deinit();
        k.vit_k.unload();
        k.audio_mod.unload();
        k.vae_mod.unload();
        k.dit_mod.unload();
        k.* = undefined;
    }

    /// BF16 GEMM: y [rows, n] = x [rows, kk] @ w [n, kk]^T (+ optional bias [n] fused via cuBLASLt).
    pub fn linearBf16(k: *Kernels, s: cuda.Stream, x: u64, w: u64, b: ?u64, y: u64, rows: usize, n: usize, kk: usize) !void {
        if (rows == 0 or n == 0 or kk == 0) return;
        if (b) |bias| {
            if (try k.gemms.fused(rows, n, kk)) {
                return cuda.vit.linear(&k.gemms, &k.vit_k, s, 0, x, w, bias, y, rows, n, kk);
            }
            try k.gemms.run(s, x, w, y, rows, n, kk, .bf16);
            return k.addBiasBf16(s, y, bias, rows, n);
        }
        try k.gemms.run(s, x, w, y, rows, n, kk, .bf16);
    }

    pub fn addBiasBf16(k: *const Kernels, s: cuda.Stream, x: u64, bias: u64, rows: usize, width: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, bias }) |p| a.add(p);
        for ([_]usize{ rows, width }) |v| a.add(int(v));
        try go(k.add_bias_bf16, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, &a);
    }

    pub fn fa2(k: *const Kernels, s: cuda.Stream, q: u64, kk: u64, v: u64, out: u64, t_q: usize, t_kv: usize, heads: usize, head_dim: usize, scale: f32) !void {
        if (t_q == 0 or heads == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ q, kk, v, out }) |p| a.add(p);
        for ([_]usize{ t_q, t_kv, heads }) |n| a.add(int(n));
        a.add(scale);
        const f = if (head_dim == 128) k.fa2_d128 else if (head_dim == 64) k.fa2_d64 else return error.UnsupportedHeadDim;
        const smem = if (head_dim == 128) fa2_d128_smem else fa2_d64_smem;
        try cuda.launch.launch(f, .{ .grid = .{ .x = ceil(t_q, 64), .y = @intCast(heads) }, .block = .{ .x = 128 }, .shared = smem }, s, &a);
    }

    pub fn g4EmbedScale(k: *const Kernels, s: cuda.Stream, src: u64, ids: u64, dst: u64, t: usize, d: usize, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ src, ids, dst }) |p| a.add(p);
        for ([_]usize{ t, d }) |v| a.add(int(v));
        a.add(scale);
        try go(k.g4_embed_scale, s, .{ .x = @intCast(t), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn g4MulScalar(k: *const Kernels, s: cuda.Stream, h: u64, scalar: u64, count: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, scalar }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.g4_mul_scalar, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn g4ZeroPadRows(k: *const Kernels, s: cuda.Stream, x: u64, mask: u64, t: usize, d: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, mask }) |p| a.add(p);
        for ([_]usize{ t, d }) |v| a.add(int(v));
        try go(k.g4_zero_pad_rows, s, .{ .x = @intCast(t), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn g4FeatExtractV2(k: *const Kernels, s: cuda.Stream, hidden: u64, mask: u64, out: u64, layers: usize, t: usize, d: usize, eps: f32, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ hidden, mask, out }) |p| a.add(p);
        for ([_]usize{ layers, t, d }) |n| a.add(int(n));
        for ([_]f32{ eps, scale }) |v| a.add(v);
        try go(k.g4_feat_extract_v2, s, .{ .x = @intCast(t), .y = @intCast(layers) }, 256, &a);
    }

    pub fn g4RmsNorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, y }) |p| a.add(p);
        for ([_]usize{ rows, width }) |v| a.add(int(v));
        a.add(eps);
        try go(k.g4_rms_norm, s, .{ .x = @intCast(rows) }, 256, &a);
    }

    pub fn g4AddScaleResidual(k: *const Kernels, s: cuda.Stream, r: u64, x: u64, scalar: u64, dst: u64, count: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ r, x, scalar, dst }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.g4_add_scale_residual, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn g4QkRopeVnorm(k: *const Kernels, s: cuda.Stream, q: u64, kk: u64, v: u64, qn: u64, kn: u64, cs: u64, sn: u64, seq: usize, n_q: usize, n_kv: usize, hd: usize, k_eq_v: bool, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ q, kk, v, qn, kn, cs, sn }) |p| a.add(p);
        for ([_]usize{ seq, n_q, n_kv, hd }) |n| a.add(int(n));
        a.add(@as(c_int, @intFromBool(k_eq_v)));
        a.add(eps);
        try go(k.g4_qk_rope_vnorm, s, .{ .x = @intCast(seq), .y = @intCast(n_q + n_kv) }, 256, &a);
    }

    pub fn g4CausalAttn(k: *const Kernels, s: cuda.Stream, q: u64, kk: u64, v: u64, mask: u64, o: u64, seq: usize, n_q: usize, n_kv: usize, hd: usize, window: usize, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ q, kk, v, mask, o }) |p| a.add(p);
        for ([_]usize{ seq, n_q, n_kv, hd, window }) |n| a.add(int(n));
        a.add(scale);
        try go(k.g4_causal_attn, s, .{ .x = @intCast(seq), .y = @intCast(n_q) }, 256, &a);
    }

    pub fn g4Geglu(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, count: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ gate, up, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.g4_geglu, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn ditRmsModulate(k: *const Kernels, s: cuda.Stream, x: u64, sh_in: u64, sc_in: u64, tbl_sh: u64, tbl_sc: u64, y: u64, t: usize, d: usize, mod_stride: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, sh_in, sc_in, tbl_sh, tbl_sc, y }) |p| a.add(p);
        for ([_]usize{ t, d, mod_stride }) |n| a.add(int(n));
        a.add(eps);
        try go(k.dit_rms_modulate, s, .{ .x = @intCast(t) }, 256, &a);
    }

    pub fn ditLnModulate(k: *const Kernels, s: cuda.Stream, x: u64, sh_in: u64, sc_in: u64, tbl_sh: u64, tbl_sc: u64, y: u64, t: usize, d: usize, mod_stride: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, sh_in, sc_in, tbl_sh, tbl_sc, y }) |p| a.add(p);
        for ([_]usize{ t, d, mod_stride }) |n| a.add(int(n));
        a.add(eps);
        try go(k.dit_ln_modulate, s, .{ .x = @intCast(t) }, 256, &a);
    }

    pub fn ditModulateOnly(k: *const Kernels, s: cuda.Stream, x: u64, sh_in: u64, sc_in: u64, tbl_sh: u64, tbl_sc: u64, y: u64, t: usize, d: usize, mod_stride: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, sh_in, sc_in, tbl_sh, tbl_sc, y }) |p| a.add(p);
        for ([_]usize{ t, d, mod_stride }) |n| a.add(int(n));
        try go(k.dit_modulate_only, s, .{ .x = @intCast(t), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn ditGateResidual(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, gate_in: u64, tbl_gate: u64, t: usize, d: usize, gate_stride: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, y, gate_in, tbl_gate }) |p| a.add(p);
        for ([_]usize{ t, d, gate_stride }) |n| a.add(int(n));
        try go(k.dit_gate_residual, s, .{ .x = @intCast(t), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn ditAddRow0Bias(k: *const Kernels, s: cuda.Stream, vx: u64, bias: u64, n_frame0: usize, d: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ vx, bias }) |p| a.add(p);
        for ([_]usize{ n_frame0, d }) |v| a.add(int(v));
        try go(k.dit_add_row0_bias, s, .{ .x = @intCast(n_frame0), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn ditFullQkNorm(k: *const Kernels, s: cuda.Stream, x: u64, weight: u64, y: u64, t: usize, d_inner: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, weight, y }) |p| a.add(p);
        for ([_]usize{ t, d_inner }) |v| a.add(int(v));
        a.add(eps);
        try go(k.dit_full_qk_norm, s, .{ .x = @intCast(t) }, 256, &a);
    }

    pub fn ditApplySplitRope(k: *const Kernels, s: cuda.Stream, x: u64, cs: u64, sn: u64, t: usize, h: usize, d_head: usize, h_cs: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, cs, sn }) |p| a.add(p);
        for ([_]usize{ t, h, d_head, h_cs }) |n| a.add(int(n));
        try go(k.dit_apply_split_rope, s, .{ .x = @intCast(t), .y = @intCast(h) }, 64, &a);
    }

    pub fn ditHeadGate(k: *const Kernels, s: cuda.Stream, attn_out: u64, logits: u64, t: usize, h: usize, d_head: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ attn_out, logits }) |p| a.add(p);
        for ([_]usize{ t, h, d_head }) |n| a.add(int(n));
        try go(k.dit_head_gate, s, .{ .x = @intCast(t), .y = @intCast(h) }, 128, &a);
    }

    pub fn ditGeluTanh(k: *const Kernels, s: cuda.Stream, x: u64, count: usize) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(i64, @intCast(count)));
        try go(k.dit_gelu_tanh, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn ditSilu(k: *const Kernels, s: cuda.Stream, x: u64, count: usize) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(i64, @intCast(count)));
        try go(k.dit_silu, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn ditX0FromVelBf16(k: *const Kernels, s: cuda.Stream, latent_f32: u64, vel_bf16: u64, x0_f32: u64, count: usize, sigma: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ latent_f32, vel_bf16, x0_f32 }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        a.add(sigma);
        try go(k.dit_x0_from_vel_bf16, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn connectorPackRegisters(k: *const Kernels, s: cuda.Stream, src: u64, regs: u64, mask: u64, dst: u64, t: usize, d: usize, r: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ src, regs, mask, dst }) |p| a.add(p);
        for ([_]usize{ t, d, r }) |n| a.add(int(n));
        try go(k.connector_pack_registers, s, .{ .x = @intCast(t), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn unnorm5d(k: *const Kernels, s: cuda.Stream, in_p: u64, mean: u64, std_p: u64, out_p: u64, n_pix: usize, c: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, mean, std_p, out_p }) |p| a.add(p);
        a.add(@as(i64, @intCast(n_pix)));
        a.add(int(c));
        try go(k.unnorm_5d, s, .{ .x = ceil(n_pix * c, 256) }, 256, &a);
    }

    pub fn unnorm5dF32ToBf16(k: *const Kernels, s: cuda.Stream, in_p: u64, mean: u64, std_p: u64, out_p: u64, n_pix: usize, c: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, mean, std_p, out_p }) |p| a.add(p);
        a.add(@as(i64, @intCast(n_pix)));
        a.add(int(c));
        try go(k.unnorm_5d_f32_to_bf16, s, .{ .x = ceil(n_pix * c, 256) }, 256, &a);
    }

    pub fn norm5d(k: *const Kernels, s: cuda.Stream, in_p: u64, mean: u64, std_p: u64, out_p: u64, n_pix: usize, c: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, mean, std_p, out_p }) |p| a.add(p);
        a.add(@as(i64, @intCast(n_pix)));
        a.add(int(c));
        try go(k.norm_5d, s, .{ .x = ceil(n_pix * c, 256) }, 256, &a);
    }

    pub fn pixelNormSilu(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, n_pix: usize, c: usize, eps: f32, do_silu: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, y }) |p| a.add(p);
        for ([_]usize{ n_pix, c }) |v| a.add(int(v));
        a.add(eps);
        a.add(@as(c_int, @intFromBool(do_silu)));
        try go(k.pixel_norm_silu, s, .{ .x = @intCast(n_pix) }, 256, &a);
    }

    pub fn groupNormSilu(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, n: usize, spatial: usize, c: usize, groups: usize, eps: f32, do_silu: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, b, y }) |p| a.add(p);
        for ([_]usize{ n, spatial, c, groups }) |v| a.add(int(v));
        a.add(eps);
        a.add(@as(c_int, @intFromBool(do_silu)));
        try go(k.group_norm_silu, s, .{ .x = @intCast(n), .y = @intCast(groups) }, 256, &a);
    }

    pub fn addBf16(k: *const Kernels, s: cuda.Stream, pa: u64, pb: u64, out: u64, count: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ pa, pb, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.add_bf16, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn addSiluBf16(k: *const Kernels, s: cuda.Stream, pa: u64, pb: u64, out: u64, count: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ pa, pb, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.add_silu_bf16, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn im2col3d(k: *const Kernels, s: cuda.Stream, x: u64, col: u64, f: usize, h: usize, w: usize, c_in: usize, f0: usize, f_slice: usize, pad_mode: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, col }) |p| a.add(p);
        for ([_]usize{ f, h, w, c_in, f0, f_slice, pad_mode }) |n| a.add(int(n));
        try go(k.im2col_3d, s, .{ .x = @intCast(f_slice * h * w), .y = ceil(27 * c_in, 256) }, 256, &a);
    }

    pub fn im2col2d(k: *const Kernels, s: cuda.Stream, x: u64, col: u64, n: usize, h: usize, w: usize, c_in: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, col }) |p| a.add(p);
        for ([_]usize{ n, h, w, c_in }) |v| a.add(int(v));
        try go(k.im2col_2d, s, .{ .x = @intCast(n * h * w), .y = ceil(9 * c_in, 256) }, 256, &a);
    }

    pub fn d2s3d(k: *const Kernels, s: cuda.Stream, in_p: u64, out_p: u64, f: usize, h: usize, w: usize, c_out: usize, p1: usize, p2: usize, p3: usize, drop0: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, out_p }) |p| a.add(p);
        for ([_]usize{ f, h, w, c_out, p1, p2, p3, drop0 }) |v| a.add(int(v));
        try go(k.d2s_3d, s, .{ .x = ceil((f * p1 - drop0) * (h * p2) * (w * p3) * c_out, 256) }, 256, &a);
    }

    pub fn pixelShuffle2d(k: *const Kernels, s: cuda.Stream, in_p: u64, out_p: u64, f: usize, h: usize, w: usize, c_out: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, out_p }) |p| a.add(p);
        for ([_]usize{ f, h, w, c_out }) |v| a.add(int(v));
        try go(k.pixel_shuffle_2d, s, .{ .x = ceil(f * h * 2 * w * 2 * c_out, 256) }, 256, &a);
    }

    pub fn unpatchifyRgb(k: *const Kernels, s: cuda.Stream, in_p: u64, rgb_u8: u64, rgb_f32: u64, f: usize, h: usize, w: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, rgb_u8, rgb_f32 }) |p| a.add(p);
        for ([_]usize{ f, h, w }) |v| a.add(int(v));
        try go(k.unpatchify_rgb, s, .{ .x = ceil(f * h * 4 * w * 4 * 3, 256) }, 256, &a);
    }

    pub fn patchify4(k: *const Kernels, s: cuda.Stream, rgb: u64, out_p: u64, f: usize, h: usize, w: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ rgb, out_p }) |p| a.add(p);
        for ([_]usize{ f, h, w }) |v| a.add(int(v));
        try go(k.patchify_4, s, .{ .x = ceil(f * h * w * 48, 256) }, 256, &a);
    }

    pub fn na3dQkvRope(k: *const Kernels, s: cuda.Stream, q_in: u64, k_in: u64, v_in: u64, qw: u64, kw: u64, ct: u64, st_p: u64, ch: u64, sh: u64, cw: u64, sw: u64, qo: u64, ko: u64, vo: u64, f: usize, h: usize, w: usize, heads: usize, stride: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ q_in, k_in, v_in, qw, kw, ct, st_p, ch, sh, cw, sw, qo, ko, vo }) |p| a.add(p);
        for ([_]usize{ f, h, w, heads, stride }) |v| a.add(int(v));
        a.add(eps);
        try go(k.na3d_qkv_rope, s, .{ .x = @intCast(f * h * w), .y = @intCast(heads) }, 32, &a);
    }

    pub fn na3dAttn(k: *const Kernels, s: cuda.Stream, q: u64, kk: u64, v: u64, out: u64, f: usize, h: usize, w: usize, heads: usize, kt: usize, kh: usize, kw: usize, causal_t: bool, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ q, kk, v, out }) |p| a.add(p);
        for ([_]usize{ f, h, w, heads, kt, kh, kw }) |val| a.add(int(val));
        a.add(@as(c_int, @intFromBool(causal_t)));
        a.add(scale);
        try go(k.na3d_attn, s, .{ .x = ceil(f * h * w, 4), .y = @intCast(heads) }, 128, &a);
    }

    pub fn swigluBf16(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, n: usize, d: usize, stride: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ gate, up, out }) |p| a.add(p);
        for ([_]usize{ n, d, stride }) |v| a.add(int(v));
        try go(k.swiglu_bf16, s, .{ .x = @intCast(n), .y = ceil(d, 256) }, 256, &a);
    }

    pub fn vaeRmsModBf16(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, sc: u64, sh: u64, tsc: u64, tsh: u64, y: u64, n_pix: usize, c: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, sc, sh, tsc, tsh, y }) |p| a.add(p);
        for ([_]usize{ n_pix, c }) |v| a.add(int(v));
        a.add(eps);
        try go(k.vae_rms_mod_bf16, s, .{ .x = @intCast(n_pix) }, 256, &a);
    }

    pub fn audioUnnormF32(k: *const Kernels, s: cuda.Stream, in_p: u64, mean: u64, std_p: u64, out_p: u64, t: usize, f: usize, c: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, mean, std_p, out_p }) |p| a.add(p);
        for ([_]usize{ t, f, c }) |v| a.add(int(v));
        try go(k.audio_unnorm_f32, s, .{ .x = ceil(t * f * c, 256) }, 256, &a);
    }

    pub fn audioVaeToVocoderF32(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, t: usize, f: usize, c: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ src, dst }) |p| a.add(p);
        for ([_]usize{ t, f, c }) |v| a.add(int(v));
        try go(k.audio_vae_to_vocoder_f32, s, .{ .x = ceil(t * f * c, 256) }, 256, &a);
    }

    pub fn causalIm2col2d(k: *const Kernels, s: cuda.Stream, x: u64, col: u64, t: usize, f: usize, c_in: usize, pad_top: usize, pad_left: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, col }) |p| a.add(p);
        for ([_]usize{ t, f, c_in, pad_top, pad_left }) |v| a.add(int(v));
        try go(k.causal_im2col_2d, s, .{ .x = @intCast(t * f), .y = ceil(9 * c_in, 256) }, 256, &a);
    }

    pub fn nearestUp2d(k: *const Kernels, s: cuda.Stream, in_p: u64, out_p: u64, t: usize, f: usize, c: usize, st: usize, sf: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, out_p }) |p| a.add(p);
        for ([_]usize{ t, f, c, st, sf }) |v| a.add(int(v));
        try go(k.nearest_up2d, s, .{ .x = ceil(t * st * f * sf * c, 256) }, 256, &a);
    }

    pub fn dropT0(k: *const Kernels, s: cuda.Stream, in_p: u64, out_p: u64, t_out: usize, f: usize, c: usize, drop_t: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_p, out_p }) |p| a.add(p);
        for ([_]usize{ t_out, f, c, drop_t }) |v| a.add(int(v));
        try go(k.drop_t0, s, .{ .x = ceil(t_out * f * c, 256) }, 256, &a);
    }

    pub fn conv1dF32(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, bias: u64, y: u64, c_in: usize, l_in: usize, c_out: usize, l_out: usize, kw: usize, stride: usize, pad: usize, dilation: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, bias, y }) |p| a.add(p);
        for ([_]usize{ c_in, l_in, c_out, l_out, kw, stride, pad, dilation }) |v| a.add(int(v));
        try go(k.conv1d_f32, s, .{ .x = ceil(l_out, 256), .y = @intCast(c_out) }, 256, &a);
    }

    pub fn convTranspose1dF32(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, bias: u64, y: u64, c_in: usize, l_in: usize, c_out: usize, l_out: usize, kw: usize, stride: usize, pad: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, bias, y }) |p| a.add(p);
        for ([_]usize{ c_in, l_in, c_out, l_out, kw, stride, pad }) |v| a.add(int(v));
        try go(k.conv_transpose1d_f32, s, .{ .x = ceil(l_out, 256), .y = @intCast(c_out) }, 256, &a);
    }

    pub fn upsample1dF32(k: *const Kernels, s: cuda.Stream, x: u64, filt: u64, y: u64, c: usize, l_in: usize, l_out: usize, kw: usize, pad_rep: usize, crop: usize, gain: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, filt, y }) |p| a.add(p);
        for ([_]usize{ c, l_in, l_out, kw, pad_rep, crop }) |v| a.add(int(v));
        a.add(gain);
        try go(k.upsample1d_f32, s, .{ .x = ceil(l_out, 256), .y = @intCast(c) }, 256, &a);
    }

    pub fn snakebetaF32(k: *const Kernels, s: cuda.Stream, x: u64, alpha: u64, beta: u64, y: u64, c: usize, len: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, alpha, beta, y }) |p| a.add(p);
        for ([_]usize{ c, len }) |v| a.add(int(v));
        try go(k.snakebeta_f32, s, .{ .x = ceil(len, 256), .y = @intCast(c) }, 256, &a);
    }

    pub fn downsample1dF32(k: *const Kernels, s: cuda.Stream, x: u64, filt: u64, y: u64, c: usize, l_in: usize, l_out: usize, kw: usize, stride: usize, pad_left: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, filt, y }) |p| a.add(p);
        for ([_]usize{ c, l_in, l_out, kw, stride, pad_left }) |v| a.add(int(v));
        try go(k.downsample1d_f32, s, .{ .x = ceil(l_out, 256), .y = @intCast(c) }, 256, &a);
    }

    pub fn melStftPostF32(k: *const Kernels, s: cuda.Stream, re: u64, im: u64, basis: u64, log_mel: u64, b_ch: usize, n_freqs: usize, n_mels: usize, t_frames: usize, ch_stride: usize, clamp_min: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ re, im, basis, log_mel }) |p| a.add(p);
        for ([_]usize{ b_ch, n_freqs, n_mels, t_frames }) |v| a.add(int(v));
        a.add(@as(i64, @intCast(ch_stride)));
        a.add(clamp_min);
        try go(k.mel_stft_post_f32, s, .{ .x = ceil(t_frames, 256), .y = @intCast(n_mels), .z = @intCast(b_ch) }, 256, &a);
    }

    pub fn hannSinc3xAddClampF32(k: *const Kernels, s: cuda.Stream, in_low: u64, filt: u64, res: u64, out_pcm: u64, n_ch: usize, l_in: usize, l_out: usize, kw: usize, pad_rep: usize, crop_left: usize, gain: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in_low, filt, res, out_pcm }) |p| a.add(p);
        for ([_]usize{ n_ch, l_in, l_out, kw, pad_rep, crop_left }) |v| a.add(int(v));
        a.add(gain);
        try go(k.hann_sinc_3x_add_clamp_f32, s, .{ .x = ceil(l_out, 256), .y = @intCast(n_ch) }, 256, &a);
    }

    pub fn addScaleF32(k: *const Kernels, s: cuda.Stream, pa: u64, pb: u64, out: u64, count: usize, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ pa, pb, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        a.add(scale);
        try go(k.add_scale_f32, s, .{ .x = ceil(count, 256) }, 256, &a);
    }

    pub fn clampF32(k: *const Kernels, s: cuda.Stream, x: u64, count: usize, lo: f32, hi: f32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(i64, @intCast(count)));
        for ([_]f32{ lo, hi }) |v| a.add(v);
        try go(k.clamp_f32, s, .{ .x = ceil(count, 256) }, 256, &a);
    }
};
