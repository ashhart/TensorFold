//! Metal library compilation and typed kernel dispatchers for LTX-2.5.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("core").frags;

/// Buffer + byte offset reference for zero-copy Metal tensor slices.
pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(self: Ref, delta_bytes: usize) Ref {
        return .{ .buf = self.buf, .off = self.off + delta_bytes };
    }

    pub fn slice(self: Ref, comptime T: type, len: usize) []T {
        const ptr: [*]u8 = self.buf.contents() + self.off;
        return @as([*]T, @ptrCast(@alignCast(ptr)))[0..len];
    }

    pub fn constSlice(self: Ref, comptime T: type, len: usize) []const T {
        const ptr: [*]const u8 = self.buf.contents() + self.off;
        return @as([*]const T, @ptrCast(@alignCast(ptr)))[0..len];
    }
};

pub fn allocBuf(device: mtl.Device, bytes: usize) !mtl.Buffer {
    return device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
}

pub fn uploadSlice(device: mtl.Device, comptime T: type, data: []const T) !mtl.Buffer {
    const bytes = data.len * @sizeOf(T);
    const buf = try allocBuf(device, bytes);
    if (bytes > 0) @memcpy(buf.contents()[0..bytes], std.mem.sliceAsBytes(data));
    return buf;
}

pub fn commitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ltx2 metal gpu failure: {s}", .{msg});
        return error.GpuFailed;
    }
}

const gemm_names = [_][]const u8{
    "qwv_gemm_bf16_nt_00",
    "qwv_gemm_bf16_nt_01",
    "qwv_gemm_bf16_nt_10",
    "qwv_gemm_bf16_nt_11",
};

const g4_names = [_][]const u8{
    "ltx2_g4_embed_scale",
    "ltx2_g4_rms_norm",
    "ltx2_g4_rms_norm_noweight",
    "ltx2_g4_add_scale_residual",
    "ltx2_g4_mul_scalar",
    "ltx2_g4_qk_rope_vnorm",
    "ltx2_g4_causal_attn",
    "ltx2_g4_geglu",
    "ltx2_g4_feat_extract_v2",
};

const dit_names = [_][]const u8{
    "ltx2_dit_rms_modulate",
    "ltx2_dit_ln_modulate",
    "ltx2_dit_gate_residual",
    "ltx2_dit_add_bias_row0",
    "ltx2_dit_full_qk_norm",
    "ltx2_dit_apply_split_rope",
    "ltx2_dit_head_gate",
    "ltx2_dit_gelu_tanh",
    "ltx2_dit_x0_from_vel",
    "ltx2_dit_x0_from_vel_bf16",
    "ltx2_connector_pack_registers",
    "ltx2_adaln_silu_add",
    "ltx2_dit_affine_modulate",
};

const attn_names = [_][]const u8{
    "ltx2_attn_d128_00",
    "ltx2_attn_d128_01",
    "ltx2_attn_d128_10",
    "ltx2_attn_d128_11",
    "ltx2_attn_d64_00",
    "ltx2_attn_d64_01",
    "ltx2_attn_d64_10",
    "ltx2_attn_d64_11",
};

const vae_names = [_][]const u8{
    "ltx2_unnorm_5d",
    "ltx2_unnorm_5d_f32_to_bf16",
    "ltx2_norm_5d",
    "ltx2_pixel_norm_silu",
    "ltx2_group_norm_silu",
    "ltx2_add_silu",
    "ltx2_add_bf16",
    "ltx2_im2col_3d",
    "ltx2_im2col_2d",
    "ltx2_d2s_3d",
    "ltx2_pixel_shuffle_2d",
    "ltx2_unpatchify_rgb",
    "ltx2_patchify_4",
    "ltx2_swiglu_bf16",
    "ltx2_na3d_qkv_rope",
    "ltx2_na3d_attn",
    "ltx2_vae_rms_mod_bf16",
};

const audio_names = [_][]const u8{
    "ltx2_audio_unnorm",
    "ltx2_audio_unnorm_bf16",
    "ltx2_causal_im2col_2d",
    "ltx2_nearest_up2d_drop0",
    "ltx2_audio_vae_to_vocoder_f32",
    "ltx2_conv1d_f32",
    "ltx2_conv_transpose1d_f32",
    "ltx2_upsample1d_f32",
    "ltx2_snakebeta_f32",
    "ltx2_downsample1d_f32",
    "ltx2_mel_stft_post_f32",
    "ltx2_hann_sinc_3x_add_clamp_f32",
    "ltx2_add_f32",
    "ltx2_scale_clamp_f32",
    "ltx2_pad_right_f32",
};

pub const Kernels = struct {
    lib_gemm: mtl.Library,
    lib_g4: mtl.Library,
    lib_dit: mtl.Library,
    lib_attn: mtl.Library,
    lib_vae: mtl.Library,
    lib_audio: mtl.Library,
    p_gemm: [gemm_names.len]mtl.Pipeline,
    p_g4: [g4_names.len]mtl.Pipeline,
    p_dit: [dit_names.len]mtl.Pipeline,
    p_attn: [attn_names.len]mtl.Pipeline,
    p_vae: [vae_names.len]mtl.Pipeline,
    p_audio: [audio_names.len]mtl.Pipeline,
    dummy: mtl.Buffer,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Kernels {
        const gemm_src = try frags.source(device, gpa, sources.core_qwen_vision);
        defer gpa.free(gemm_src);
        const attn_src = try frags.source(device, gpa, sources.ltx2.attn);
        defer gpa.free(attn_src);

        var k: Kernels = undefined;
        const opts = mtl.CompileOptions.mlx();
        k.lib_gemm = try mtl.Library.fromSource(device, gemm_src, opts);
        errdefer k.lib_gemm.deinit();
        k.lib_g4 = try mtl.Library.fromSource(device, sources.ltx2.gemma4_te, opts);
        errdefer k.lib_g4.deinit();
        k.lib_dit = try mtl.Library.fromSource(device, sources.ltx2.dit, opts);
        errdefer k.lib_dit.deinit();
        k.lib_attn = try mtl.Library.fromSource(device, attn_src, opts);
        errdefer k.lib_attn.deinit();
        k.lib_vae = try mtl.Library.fromSource(device, sources.ltx2.vae3d, opts);
        errdefer k.lib_vae.deinit();
        k.lib_audio = try mtl.Library.fromSource(device, sources.ltx2.audio, opts);
        errdefer k.lib_audio.deinit();

        try loadPipes(device, k.lib_gemm, &gemm_names, &k.p_gemm);
        errdefer for (k.p_gemm) |p| p.deinit();
        try loadPipes(device, k.lib_g4, &g4_names, &k.p_g4);
        errdefer for (k.p_g4) |p| p.deinit();
        try loadPipes(device, k.lib_dit, &dit_names, &k.p_dit);
        errdefer for (k.p_dit) |p| p.deinit();
        try loadPipes(device, k.lib_attn, &attn_names, &k.p_attn);
        errdefer for (k.p_attn) |p| p.deinit();
        try loadPipes(device, k.lib_vae, &vae_names, &k.p_vae);
        errdefer for (k.p_vae) |p| p.deinit();
        try loadPipes(device, k.lib_audio, &audio_names, &k.p_audio);
        errdefer for (k.p_audio) |p| p.deinit();

        k.dummy = try allocBuf(device, 64);
        @memset(k.dummy.contents()[0..64], 0);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.dummy.deinit();
        for (k.p_audio) |p| p.deinit();
        for (k.p_vae) |p| p.deinit();
        for (k.p_attn) |p| p.deinit();
        for (k.p_dit) |p| p.deinit();
        for (k.p_g4) |p| p.deinit();
        for (k.p_gemm) |p| p.deinit();
        k.lib_audio.deinit();
        k.lib_vae.deinit();
        k.lib_attn.deinit();
        k.lib_dit.deinit();
        k.lib_g4.deinit();
        k.lib_gemm.deinit();
    }

    pub fn dummyRef(k: *const Kernels) Ref {
        return .{ .buf = k.dummy, .off = 0 };
    }

    pub fn g4(k: *const Kernels, comptime name: []const u8) mtl.Pipeline {
        inline for (g4_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return k.p_g4[i];
        @compileError("no g4 pipeline " ++ name);
    }

    pub fn dit(k: *const Kernels, comptime name: []const u8) mtl.Pipeline {
        inline for (dit_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return k.p_dit[i];
        @compileError("no dit pipeline " ++ name);
    }

    pub fn vae(k: *const Kernels, comptime name: []const u8) mtl.Pipeline {
        inline for (vae_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return k.p_vae[i];
        @compileError("no vae pipeline " ++ name);
    }

    pub fn audio(k: *const Kernels, comptime name: []const u8) mtl.Pipeline {
        inline for (audio_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return k.p_audio[i];
        @compileError("no audio pipeline " ++ name);
    }

    pub fn bind(e: mtl.ComputeEncoder, p: mtl.Pipeline, refs: []const Ref, params: anytype) void {
        e.setPipeline(p);
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(params, refs.len);
    }

    /// BF16 matrix multiply y[M, N] = x[M, K] * w[N, K]^T (+ optional bias[N]).
    pub fn gemmBf16(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: Ref,
        bias: ?Ref,
        y: Ref,
        M: usize,
        N: usize,
        K: usize,
    ) void {
        if (M == 0 or N == 0 or K == 0) return;
        const tn = (N + 127) / 128;
        const tm = (M + 63) / 64;
        const idx = @as(usize, @intFromBool(M % 64 == 0)) * 2 + @intFromBool(N % 128 == 0);
        e.setPipeline(k.p_gemm[idx]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        var p: [16]i32 = @splat(0);
        const vals = [_]usize{ M, N, K, K, K, N, tn, tm, 2, K / 256 };
        for (vals, 0..) |v, i| p[i] = @intCast(v);
        e.setBytes(std.mem.asBytes(&p), 2);
        e.setBuffer(y.buf, y.off, 3);
        e.dispatchThreads(mtl.Size.of(tn * 4 * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
        if (bias) |b| k.addBiasRows(e, y, b, 0, M, M, N);
    }

    pub fn addBiasRows(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        bias: Ref,
        row_start: usize,
        row_count: usize,
        total_rows: usize,
        width: usize,
    ) void {
        const P = extern struct { row_start: u32, row_count: u32, total_rows: u32, width: u32 };
        bind(e, k.dit("ltx2_dit_add_bias_row0"), &.{ x, bias }, P{
            .row_start = @intCast(row_start),
            .row_count = @intCast(row_count),
            .total_rows = @intCast(total_rows),
            .width = @intCast(width),
        });
        e.dispatchThreads(mtl.Size.of(width, row_count, 1), mtl.Size.of(@min(width, 256), 1, 1));
    }

    /// Bidirectional FlashAttention on [T_q, H, D] Q/O and [T_kv, H_kv, D] K/V (D = 64 or 128).
    pub fn bidirAttn(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        q: Ref,
        kb: Ref,
        vb: Ref,
        o: Ref,
        l_q: usize,
        l_kv: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) void {
        std.debug.assert(head_dim == 64 or head_dim == 128);
        const base: usize = if (head_dim == 128) 0 else 4;
        const idx = base + @as(usize, @intFromBool(l_q % 64 == 0)) * 2 + @intFromBool(l_kv % 32 == 0);
        const P = extern struct {
            l_q: i32,
            l_kv: i32,
            n_q: i32,
            n_kv: i32,
            q_stride: i32,
            k_stride: i32,
            v_stride: i32,
            o_stride: i32,
            q_hstride: i32,
            k_hstride: i32,
            v_hstride: i32,
            o_hstride: i32,
            scale: f32,
        };
        const qs: i32 = @intCast(n_q * head_dim);
        const ks: i32 = @intCast(n_kv * head_dim);
        const hd: i32 = @intCast(head_dim);
        bind(e, k.p_attn[idx], &.{ q, kb, vb, o }, P{
            .l_q = @intCast(l_q),
            .l_kv = @intCast(l_kv),
            .n_q = @intCast(n_q),
            .n_kv = @intCast(n_kv),
            .q_stride = qs,
            .k_stride = ks,
            .v_stride = ks,
            .o_stride = qs,
            .q_hstride = hd,
            .k_hstride = hd,
            .v_hstride = hd,
            .o_hstride = hd,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        });
        e.dispatchGroups(mtl.Size.of((l_q + 63) / 64, n_q, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn rmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: usize, width: usize, eps: f32) void {
        const P = extern struct { rows: u32, width: u32, eps: f32 };
        bind(e, k.g4("ltx2_g4_rms_norm"), &.{ x, w, y }, P{ .rows = @intCast(rows), .width = @intCast(width), .eps = eps });
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNormNoWeight(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, y: Ref, rows: usize, width: usize, eps: f32) void {
        const P = extern struct { rows: u32, width: u32, eps: f32 };
        bind(e, k.g4("ltx2_g4_rms_norm_noweight"), &.{ x, y }, P{ .rows = @intCast(rows), .width = @intCast(width), .eps = eps });
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addBf16(k: *const Kernels, e: mtl.ComputeEncoder, a: Ref, b: Ref, dst: Ref, count: usize) void {
        bind(e, k.vae("ltx2_add_bf16"), &.{ a, b, dst }, @as(u32, @intCast(count)));
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addSiluBf16(k: *const Kernels, e: mtl.ComputeEncoder, a: Ref, b: Ref, dst: Ref, count: usize) void {
        bind(e, k.vae("ltx2_add_silu"), &.{ a, b, dst }, @as(u32, @intCast(count)));
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn geluTanh(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, count: usize) void {
        bind(e, k.dit("ltx2_dit_gelu_tanh"), &.{x}, @as(u32, @intCast(count)));
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn adalnSilu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, bias: ?Ref, out: Ref, rows: usize, width: usize) void {
        const P = extern struct { rows: u32, width: u32, has_bias: u32 };
        bind(e, k.dit("ltx2_adaln_silu_add"), &.{ x, bias orelse k.dummyRef(), out }, P{
            .rows = @intCast(rows),
            .width = @intCast(width),
            .has_bias = @intFromBool(bias != null),
        });
        e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
    }

    pub fn splitRope(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, cos: Ref, sin: Ref, seq: usize, heads: usize, head_dim: usize, cos_heads: usize) void {
        const P = extern struct { seq_len: u32, heads: u32, head_dim: u32, cos_heads: u32 };
        bind(e, k.dit("ltx2_dit_apply_split_rope"), &.{ x, cos, sin }, P{
            .seq_len = @intCast(seq),
            .heads = @intCast(heads),
            .head_dim = @intCast(head_dim),
            .cos_heads = @intCast(cos_heads),
        });
        const half = head_dim / 2;
        e.dispatchThreads(mtl.Size.of(half, heads, seq), mtl.Size.of(@min(half, 64), @min(heads, 4), 1));
    }

    pub fn headGate(k: *const Kernels, e: mtl.ComputeEncoder, attn_out: Ref, logits: Ref, seq: usize, heads: usize, head_dim: usize) void {
        const P = extern struct { seq_len: u32, heads: u32, head_dim: u32 };
        bind(e, k.dit("ltx2_dit_head_gate"), &.{ attn_out, logits }, P{
            .seq_len = @intCast(seq),
            .heads = @intCast(heads),
            .head_dim = @intCast(head_dim),
        });
        e.dispatchThreads(mtl.Size.of(head_dim, heads, seq), mtl.Size.of(@min(head_dim, 64), @min(heads, 4), 1));
    }

    pub fn ditModulate(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        comptime kind: enum { rms, ln, affine },
        x: Ref,
        shift_in: Ref,
        scale_in: Ref,
        tab_shift: ?Ref,
        tab_scale: ?Ref,
        y: Ref,
        rows: usize,
        width: usize,
        ada_stride: usize,
        eps: f32,
    ) void {
        const P = extern struct { rows: u32, width: u32, ada_stride: u32, has_table: u32, eps: f32 };
        const name = switch (kind) {
            .rms => "ltx2_dit_rms_modulate",
            .ln => "ltx2_dit_ln_modulate",
            .affine => "ltx2_dit_affine_modulate",
        };
        bind(e, k.dit(name), &.{
            x,
            shift_in,
            scale_in,
            tab_shift orelse k.dummyRef(),
            tab_scale orelse k.dummyRef(),
            y,
        }, P{
            .rows = @intCast(rows),
            .width = @intCast(width),
            .ada_stride = @intCast(ada_stride),
            .has_table = @intFromBool(tab_shift != null),
            .eps = eps,
        });
        if (kind == .affine) {
            e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }

    pub fn gateResidual(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, y: Ref, gate_in: Ref, tab_gate: ?Ref, rows: usize, width: usize, gate_stride: usize) void {
        const P = extern struct { rows: u32, width: u32, gate_stride: u32, has_table: u32 };
        bind(e, k.dit("ltx2_dit_gate_residual"), &.{ x, y, gate_in, tab_gate orelse k.dummyRef() }, P{
            .rows = @intCast(rows),
            .width = @intCast(width),
            .gate_stride = @intCast(gate_stride),
            .has_table = @intFromBool(tab_gate != null),
        });
        e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
    }

    pub fn addF32(k: *const Kernels, e: mtl.ComputeEncoder, a: Ref, b: Ref, dst: Ref, count: usize) void {
        bind(e, k.audio("ltx2_add_f32"), &.{ a, b, dst }, @as(u32, @intCast(count)));
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn scaleClampF32(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, dst: Ref, count: usize, scale: f32, lo: f32, hi: f32) void {
        const P = extern struct { count: u32, scale: f32, lo: f32, hi: f32 };
        bind(e, k.audio("ltx2_scale_clamp_f32"), &.{ x, dst }, P{ .count = @intCast(count), .scale = scale, .lo = lo, .hi = hi });
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }
};

fn loadPipes(device: mtl.Device, lib: mtl.Library, names: []const []const u8, out: []mtl.Pipeline) !void {
    var made: usize = 0;
    errdefer for (out[0..made]) |p| p.deinit();
    for (names, 0..) |name, i| {
        out[i] = try mtl.Pipeline.init(device, lib, name, false);
        made += 1;
    }
}
