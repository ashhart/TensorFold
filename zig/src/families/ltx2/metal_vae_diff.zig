//! Metal CausalDiffusionVAE (Neighborhood-Attention 5-stage 1-step x0 decoder) for LTX-2.5.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("core").checkpoint_metal;
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const rope = @import("rope.zig");
const sampler = @import("sampler.zig");
const mk = @import("metal_kernels.zig");
const vae = @import("metal_vae.zig");
const Ref = mk.Ref;

const Linear = struct { w: Ref, b: ?Ref };

const NaBlockWeights = struct {
    norm1: Ref,
    qkv_w: Ref,
    qkv_b: Ref,
    q_norm: Ref,
    k_norm: Ref,
    proj: Linear,
    norm2: Ref,
    w_gate: Ref,
    w_up: Ref,
    w_down: Ref,
};

const DiffBlockWeights = struct {
    ctx_proj: Linear,
    sst: Ref,
    na: NaBlockWeights,
};

const UpSpec = struct { p1: u32, p2: u32, p3: u32, c_in: usize, c_proj: usize };
const up_specs = [4]UpSpec{
    .{ .p1 = 1, .p2 = 2, .p3 = 2, .c_in = 2048, .c_proj = 4096 },
    .{ .p1 = 2, .p2 = 1, .p3 = 1, .c_in = 1024, .c_proj = 1024 },
    .{ .p1 = 2, .p2 = 2, .p3 = 2, .c_in = 512, .c_proj = 4096 },
    .{ .p1 = 2, .p2 = 2, .p3 = 2, .c_in = 512, .c_proj = 2048 },
};

fn fmt(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

fn req(c: *const ck.Checkpoint, name: []const u8, shape: []const usize) !Ref {
    const t = try c.get(name);
    if (t.dtype != .bf16 or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
        std.log.err("ltx2 diffvae: bad tensor {s}: {t} {any}", .{ name, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }
    return .{ .buf = t.buffer, .off = t.offset };
}

fn loadLinear(c: *const ck.Checkpoint, pfx: []const u8, out_d: usize, in_d: usize, bias: bool) !Linear {
    var b: [160]u8 = undefined;
    return .{
        .w = try req(c, fmt(&b, "{s}.weight", .{pfx}), &.{ out_d, in_d }),
        .b = if (bias) try req(c, fmt(&b, "{s}.bias", .{pfx}), &.{out_d}) else null,
    };
}

fn loadNaBlock(c: *const ck.Checkpoint, pfx: []const u8, dim: usize) !NaBlockWeights {
    var b: [160]u8 = undefined;
    const mlp = dim * 4;
    return .{
        .norm1 = try req(c, fmt(&b, "{s}.norm1.weight", .{pfx}), &.{dim}),
        .qkv_w = try req(c, fmt(&b, "{s}.attn.qkv.weight", .{pfx}), &.{ 3 * dim, dim }),
        .qkv_b = try req(c, fmt(&b, "{s}.attn.qkv.bias", .{pfx}), &.{3 * dim}),
        .q_norm = try req(c, fmt(&b, "{s}.attn.q_norm.weight", .{pfx}), &.{64}),
        .k_norm = try req(c, fmt(&b, "{s}.attn.k_norm.weight", .{pfx}), &.{64}),
        .proj = try loadLinear(c, fmt(&b, "{s}.attn.proj", .{pfx}), dim, dim, true),
        .norm2 = try req(c, fmt(&b, "{s}.norm2.weight", .{pfx}), &.{dim}),
        .w_gate = try req(c, fmt(&b, "{s}.mlp.w_gate.weight", .{pfx}), &.{ mlp, dim }),
        .w_up = try req(c, fmt(&b, "{s}.mlp.w_up.weight", .{pfx}), &.{ mlp, dim }),
        .w_down = try req(c, fmt(&b, "{s}.mlp.w_down.weight", .{pfx}), &.{ dim, mlp }),
    };
}

fn buildInvFreq3d() [32]f32 {
    var out: [32]f32 = undefined;
    const splits = [3]struct { off: usize, d: usize }{ .{ .off = 0, .d = 16 }, .{ .off = 8, .d = 24 }, .{ .off = 20, .d = 24 } };
    for (splits) |s| {
        const pairs = s.d / 2;
        for (0..pairs) |k| {
            const exp = @as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(s.d));
            out[s.off + k] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp));
        }
    }
    return out;
}

/// 5-stage CausalDiffusionVAE decoder (`ltx-2.5-video-vae-bf16.safetensors`).
pub const DiffVideoDecoder = struct {
    ckpt_file: ck.Checkpoint,
    mean_f32: mtl.Buffer,
    std_f32: mtl.Buffer,
    inv_freq_f32: mtl.Buffer,
    conv_in: Linear,
    det_blocks: [16]NaBlockWeights,
    ups: [4]Linear,
    t_mlp0: Linear,
    t_mlp2: Linear,
    adaln_proj: Linear,
    conv_in_xt: Linear,
    diff_blocks: [8]DiffBlockWeights,
    norm_out: Ref,
    conv_out: Linear,

    pub fn load(a: std.mem.Allocator, dev: mtl.Device, path: []const u8) !DiffVideoDecoder {
        const path_z = try a.dupeSentinel(u8, path, 0);
        defer a.free(path_z);
        var c = ck.Checkpoint.init(a);
        errdefer c.deinit();
        try c.addFileSplitPrefixes(dev, path_z, "", &.{ "decoder.", "per_channel_statistics." }, null);
        var out: DiffVideoDecoder = undefined;
        out.ckpt_file = c;
        const m_ref = try req(&out.ckpt_file, "per_channel_statistics.mean-of-means", &.{128});
        const s_ref = try req(&out.ckpt_file, "per_channel_statistics.std-of-means", &.{128});
        out.mean_f32 = try mk.allocBuf(dev, 128 * 4);
        out.std_f32 = try mk.allocBuf(dev, 128 * 4);
        const m_src = m_ref.constSlice(u16, 128);
        const s_src = s_ref.constSlice(u16, 128);
        const m_dst = (Ref{ .buf = out.mean_f32 }).slice(f32, 128);
        const s_dst = (Ref{ .buf = out.std_f32 }).slice(f32, 128);
        for (0..128) |i| {
            m_dst[i] = bf16.value(m_src[i]);
            s_dst[i] = bf16.value(s_src[i]);
        }
        const inv = buildInvFreq3d();
        out.inv_freq_f32 = try mk.uploadSlice(dev, f32, &inv);
        out.conv_in = try loadLinear(&out.ckpt_file, "decoder.conv_in", 2048, 128, true);

        var b: [160]u8 = undefined;
        var bi: usize = 0;
        for (0..4) |s| {
            const dim = cfg.video_vae.diff_stage_channels[s];
            const depth = cfg.video_vae.diff_stage_depths[s];
            for (0..depth) |d| {
                out.det_blocks[bi] = try loadNaBlock(&out.ckpt_file, fmt(&b, "decoder.det_stages.{d}.{d}", .{ s, d }), dim);
                bi += 1;
            }
            out.ups[s] = try loadLinear(&out.ckpt_file, fmt(&b, "decoder.upsamples.{d}.proj", .{s}), up_specs[s].c_proj, up_specs[s].c_in, true);
        }
        out.t_mlp0 = try loadLinear(&out.ckpt_file, "decoder.t_embedder.mlp.0", 384, 256, true);
        out.t_mlp2 = try loadLinear(&out.ckpt_file, "decoder.t_embedder.mlp.2", 384, 384, true);
        out.adaln_proj = try loadLinear(&out.ckpt_file, "decoder.shared_adaln.proj", 7 * 256, 384, true);
        out.conv_in_xt = try loadLinear(&out.ckpt_file, "decoder.conv_in_x_t", 256, 48, true);
        for (0..8) |d| {
            out.diff_blocks[d] = .{
                .ctx_proj = try loadLinear(&out.ckpt_file, fmt(&b, "decoder.diff_blocks.{d}.context_proj", .{d}), 256, 256, true),
                .sst = try req(&out.ckpt_file, fmt(&b, "decoder.diff_blocks.{d}.scale_shift_table", .{d}), &.{ 7, 256 }),
                .na = try loadNaBlock(&out.ckpt_file, fmt(&b, "decoder.diff_blocks.{d}", .{d}), 256),
            };
        }
        out.norm_out = try req(&out.ckpt_file, "decoder.norm_out.weight", &.{256});
        out.conv_out = try loadLinear(&out.ckpt_file, "decoder.conv_out", 48, 256, true);
        return out;
    }

    pub fn deinit(self: *DiffVideoDecoder) void {
        self.mean_f32.deinit();
        self.std_f32.deinit();
        self.inv_freq_f32.deinit();
        self.ckpt_file.deinit();
        self.* = undefined;
    }

    /// Decodes `[f_lat, h_lat, w_lat, 128]` F32 or BF16 latent into RGB8 (and optional F32 `[-1, 1]`).
    pub fn decode(
        self: *const DiffVideoDecoder,
        a: std.mem.Allocator,
        dev: mtl.Device,
        q: mtl.Queue,
        k: *const mk.Kernels,
        latent_f32: []const f32,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        seed: u64,
        want_f32: bool,
    ) !vae.DecodedVideo {
        const f_out = (f_lat - 1) * 8 + 1;
        const h_out = h_lat * 32;
        const w_out = w_lat * 32;

        // Min tile floor (3, 7, 7) plus 2 trailing ghost frames for NATTEN border stability.
        const f_min = @max(f_lat, 3);
        const h_min = @max(h_lat, 7);
        const w_min = @max(w_lat, 7);
        const h_pad_before = (h_min - h_lat) / 2;
        const w_pad_before = (w_min - w_lat) / 2;
        const f0 = f_min + 2;
        const h0 = h_min;
        const w0 = w_min;

        const pad_buf = try mk.allocBuf(dev, f0 * h0 * w0 * 128 * 4);
        defer pad_buf.deinit();
        const pad_f32 = (Ref{ .buf = pad_buf }).slice(f32, f0 * h0 * w0 * 128);
        for (0..f0) |fi| {
            const sf = @min(fi, f_lat - 1);
            for (0..h0) |hi| {
                const sh: usize = if (hi < h_pad_before) 0 else @min(hi - h_pad_before, h_lat - 1);
                for (0..w0) |wi| {
                    const sw: usize = if (wi < w_pad_before) 0 else @min(wi - w_pad_before, w_lat - 1);
                    const s_off = ((sf * h_lat + sh) * w_lat + sw) * 128;
                    const d_off = ((fi * h0 + hi) * w0 + wi) * 128;
                    @memcpy(pad_f32[d_off..][0..128], latent_f32[s_off..][0..128]);
                }
            }
        }

        // Compute peak buffer sizes across stages 0..4 and stage 5.
        var max_elems: usize = f0 * h0 * w0 * 2048;
        var max_mlp: usize = f0 * h0 * w0 * 8192;
        var max_up: usize = f0 * h0 * w0 * 4096;
        var sf_cur = f0;
        var sh_cur = h0;
        var sw_cur = w0;
        for (0..4) |s| {
            const dim = cfg.video_vae.diff_stage_channels[s];
            const n = sf_cur * sh_cur * sw_cur;
            max_elems = @max(max_elems, n * dim);
            max_mlp = @max(max_mlp, n * dim * 4);
            max_up = @max(max_up, n * up_specs[s].c_proj);
            sf_cur = sf_cur * up_specs[s].p1 - @as(usize, if (up_specs[s].p1 == 2) 1 else 0);
            sh_cur *= up_specs[s].p2;
            sw_cur *= up_specs[s].p3;
        }
        const ghost_frames: usize = 2 * 8;
        const content_t = if (sf_cur > ghost_frames) sf_cur - ghost_frames else 1;
        const s5_f = @min(sf_cur, @max(content_t, 11));
        const s5_h = sh_cur;
        const s5_w = sw_cur;
        const s5_tok = s5_f * s5_h * s5_w;
        max_elems = @max(max_elems, s5_tok * 256);
        max_mlp = @max(max_mlp, s5_tok * 1024);

        const unnorm = try mk.allocBuf(dev, f0 * h0 * w0 * 128 * 2);
        defer unnorm.deinit();
        const x_buf = try mk.allocBuf(dev, max_elems * 2);
        defer x_buf.deinit();
        const norm_buf = try mk.allocBuf(dev, max_elems * 2);
        defer norm_buf.deinit();
        const q_buf = try mk.allocBuf(dev, max_elems * 2);
        defer q_buf.deinit();
        const k_buf = try mk.allocBuf(dev, max_elems * 2);
        defer k_buf.deinit();
        const v_buf = try mk.allocBuf(dev, max_elems * 2);
        defer v_buf.deinit();
        const o_buf = try mk.allocBuf(dev, max_elems * 2);
        defer o_buf.deinit();
        const gate_buf = try mk.allocBuf(dev, max_mlp * 2);
        defer gate_buf.deinit();
        const up_buf = try mk.allocBuf(dev, @max(max_mlp, max_up) * 2);
        defer up_buf.deinit();

        // Stages 0..3 deterministic NA + pixel-shuffle upsample.
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            const NP = extern struct { spatial: u32, channels: u32 };
            mk.Kernels.bind(e, k.vae("ltx2_unnorm_5d_f32_to_bf16"), &.{ .{ .buf = pad_buf }, .{ .buf = self.mean_f32 }, .{ .buf = self.std_f32 }, .{ .buf = unnorm } }, NP{ .spatial = @intCast(f0 * h0 * w0), .channels = 128 });
            e.dispatchThreads(mtl.Size.of(128, f0 * h0 * w0, 1), mtl.Size.of(128, 1, 1));
            k.gemmBf16(e, .{ .buf = unnorm }, self.conv_in.w, self.conv_in.b, .{ .buf = x_buf }, f0 * h0 * w0, 2048, 128);

            var cf = f0;
            var ch = h0;
            var cw = w0;
            var bi: usize = 0;
            for (0..4) |s| {
                const dim = cfg.video_vae.diff_stage_channels[s];
                const depth = cfg.video_vae.diff_stage_depths[s];
                const ks = cfg.video_vae.diff_stage_kernels[s];
                for (0..depth) |_| {
                    self.encodeNaBlock(k, e, &self.det_blocks[bi], .{ .buf = x_buf }, .{ .buf = norm_buf }, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = o_buf }, .{ .buf = gate_buf }, .{ .buf = up_buf }, cf, ch, cw, dim, ks, null, null);
                    bi += 1;
                }
                const us = up_specs[s];
                k.gemmBf16(e, .{ .buf = x_buf }, self.ups[s].w, self.ups[s].b, .{ .buf = up_buf }, cf * ch * cw, us.c_proj, us.c_in);
                const drop0: u32 = if (us.p1 == 2) 1 else 0;
                const c_next = us.c_proj / (us.p1 * us.p2 * us.p3);
                const nf = cf * us.p1 - drop0;
                const nh = ch * us.p2;
                const nw = cw * us.p3;
                const D2S = extern struct { f_in: u32, h_in: u32, w_in: u32, c_out: u32, p1: u32, p2: u32, p3: u32, drop0: u32 };
                mk.Kernels.bind(e, k.vae("ltx2_d2s_3d"), &.{ .{ .buf = up_buf }, .{ .buf = x_buf } }, D2S{
                    .f_in = @intCast(cf),
                    .h_in = @intCast(ch),
                    .w_in = @intCast(cw),
                    .c_out = @intCast(c_next),
                    .p1 = us.p1,
                    .p2 = us.p2,
                    .p3 = us.p3,
                    .drop0 = drop0,
                });
                e.dispatchThreads(mtl.Size.of(c_next, nw, nf * nh), mtl.Size.of(@min(c_next, 256), 1, 1));
                cf = nf;
                ch = nh;
                cw = nw;
            }
            e.end();
            try mk.commitAndWait(cb);
        }

        // Stage 5: 1-step x0 diffusion at t = 1.0 (scaled * 1000.0).
        const ctx_buf = try mk.allocBuf(dev, s5_tok * 256 * 2);
        defer ctx_buf.deinit();
        @memcpy(ctx_buf.contents()[0 .. s5_tok * 256 * 2], x_buf.contents()[0 .. s5_tok * 256 * 2]);

        const s5_h_px = s5_h * 4;
        const s5_w_px = s5_w * 4;
        const xt_px_count = s5_f * s5_h_px * s5_w_px * 3;
        const noise_f32 = try a.alloc(f32, xt_px_count);
        defer a.free(noise_f32);
        sampler.fillNormal(seed, noise_f32);
        const xt_pix_buf = try mk.allocBuf(dev, xt_px_count * 2);
        defer xt_pix_buf.deinit();
        const xt_dst = (Ref{ .buf = xt_pix_buf }).slice(u16, xt_px_count);
        const plane = s5_f * s5_h_px * s5_w_px;
        for (0..plane) |i| {
            xt_dst[i * 3 + 0] = bf16.bits(noise_f32[0 * plane + i]);
            xt_dst[i * 3 + 1] = bf16.bits(noise_f32[1 * plane + i]);
            xt_dst[i * 3 + 2] = bf16.bits(noise_f32[2 * plane + i]);
        }

        const xt_pat = try mk.allocBuf(dev, s5_tok * 48 * 2);
        defer xt_pat.deinit();
        var t_sin: [256]u16 = undefined;
        rope.sinusoidalTimestep(1000.0, &t_sin);
        const t_sin_buf = try mk.uploadSlice(dev, u16, &t_sin);
        defer t_sin_buf.deinit();
        const t_h0 = try mk.allocBuf(dev, 384 * 2);
        defer t_h0.deinit();
        const t_h1 = try mk.allocBuf(dev, 384 * 2);
        defer t_h1.deinit();
        const mod_buf = try mk.allocBuf(dev, 7 * 256 * 2);
        defer mod_buf.deinit();
        const full_rgb8 = try mk.allocBuf(dev, xt_px_count);
        defer full_rgb8.deinit();
        const full_f32 = if (want_f32) try mk.allocBuf(dev, xt_px_count * 4) else null;
        defer if (full_f32) |b| b.deinit();

        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            const P4 = extern struct { f: u32, h_out: u32, w_out: u32, c_in: u32 };
            mk.Kernels.bind(e, k.vae("ltx2_patchify_4"), &.{ .{ .buf = xt_pix_buf }, .{ .buf = xt_pat } }, P4{ .f = @intCast(s5_f), .h_out = @intCast(s5_h), .w_out = @intCast(s5_w), .c_in = 3 });
            e.dispatchThreads(mtl.Size.of(48, s5_w, s5_f * s5_h), mtl.Size.of(48, 1, 1));
            k.gemmBf16(e, .{ .buf = xt_pat }, self.conv_in_xt.w, self.conv_in_xt.b, .{ .buf = x_buf }, s5_tok, 256, 48);

            k.gemmBf16(e, .{ .buf = t_sin_buf }, self.t_mlp0.w, self.t_mlp0.b, .{ .buf = t_h0 }, 1, 384, 256);
            k.adalnSilu(e, .{ .buf = t_h0 }, null, .{ .buf = t_h0 }, 1, 384);
            k.gemmBf16(e, .{ .buf = t_h0 }, self.t_mlp2.w, self.t_mlp2.b, .{ .buf = t_h1 }, 1, 384, 384);
            k.adalnSilu(e, .{ .buf = t_h1 }, null, .{ .buf = t_h1 }, 1, 384);
            k.gemmBf16(e, .{ .buf = t_h1 }, self.adaln_proj.w, self.adaln_proj.b, .{ .buf = mod_buf }, 1, 7 * 256, 384);

            const ks5 = cfg.video_vae.diff_stage_kernels[4];
            for (&self.diff_blocks) |*db| {
                k.gemmBf16(e, .{ .buf = ctx_buf }, db.ctx_proj.w, db.ctx_proj.b, .{ .buf = norm_buf }, s5_tok, 256, 256);
                k.addBf16(e, .{ .buf = x_buf }, .{ .buf = norm_buf }, .{ .buf = x_buf }, s5_tok * 256);
                self.encodeNaBlock(k, e, &db.na, .{ .buf = x_buf }, .{ .buf = norm_buf }, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = o_buf }, .{ .buf = gate_buf }, .{ .buf = up_buf }, s5_f, s5_h, s5_w, 256, ks5, .{ .buf = mod_buf }, db.sst);
            }

            k.rmsNorm(e, .{ .buf = x_buf }, self.norm_out, .{ .buf = x_buf }, s5_tok, 256, 1e-6);
            k.gemmBf16(e, .{ .buf = x_buf }, self.conv_out.w, self.conv_out.b, .{ .buf = xt_pat }, s5_tok, 48, 256);
            const UP = extern struct { f: u32, h_in: u32, w_in: u32, write_f32: u32 };
            mk.Kernels.bind(e, k.vae("ltx2_unpatchify_rgb"), &.{
                .{ .buf = xt_pat },
                .{ .buf = full_rgb8 },
                if (full_f32) |b| Ref{ .buf = b } else k.dummyRef(),
            }, UP{ .f = @intCast(s5_f), .h_in = @intCast(s5_h), .w_in = @intCast(s5_w), .write_f32 = @intFromBool(want_f32) });
            e.dispatchThreads(mtl.Size.of(3, s5_w_px, s5_f * s5_h_px), mtl.Size.of(3, @min(s5_w_px, 64), 1));
            e.end();
            try mk.commitAndWait(cb);
        }

        // Crop padded pixel volume back to content (f_out, h_out, w_out).
        const h_off = h_pad_before * 32;
        const w_off = w_pad_before * 32;
        const out_px = f_out * h_out * w_out * 3;
        const rgb8 = try a.alloc(u8, out_px);
        errdefer a.free(rgb8);
        const src8 = full_rgb8.contents();
        for (0..f_out) |fi| {
            for (0..h_out) |hi| {
                const s_row = ((fi * s5_h_px + (h_off + hi)) * s5_w_px + w_off) * 3;
                const d_row = (fi * h_out + hi) * w_out * 3;
                @memcpy(rgb8[d_row..][0 .. w_out * 3], src8[s_row..][0 .. w_out * 3]);
            }
        }
        var rgb_f32: ?[]f32 = null;
        if (full_f32) |b| {
            const out_f = try a.alloc(f32, out_px);
            const srcf = (Ref{ .buf = b }).constSlice(f32, xt_px_count);
            for (0..f_out) |fi| {
                for (0..h_out) |hi| {
                    const s_row = ((fi * s5_h_px + (h_off + hi)) * s5_w_px + w_off) * 3;
                    const d_row = (fi * h_out + hi) * w_out * 3;
                    @memcpy(out_f[d_row..][0 .. w_out * 3], srcf[s_row..][0 .. w_out * 3]);
                }
            }
            rgb_f32 = out_f;
        }
        return .{ .frames = f_out, .height = h_out, .width = w_out, .rgb8 = rgb8, .rgb_f32 = rgb_f32 };
    }

    fn encodeNaBlock(
        self: *const DiffVideoDecoder,
        k: *const mk.Kernels,
        e: mtl.ComputeEncoder,
        nb: *const NaBlockWeights,
        x: Ref,
        norm: Ref,
        q_buf: Ref,
        k_buf: Ref,
        v_buf: Ref,
        o_buf: Ref,
        gate_buf: Ref,
        up_buf: Ref,
        f: usize,
        h: usize,
        w: usize,
        dim: usize,
        ks: [3]usize,
        mod: ?Ref,
        sst: ?Ref,
    ) void {
        const rows = f * h * w;
        const heads = dim / 64;
        if (mod) |m| {
            const RM = extern struct { rows: u32, width: u32, eps: f32 };
            mk.Kernels.bind(e, k.vae("ltx2_vae_rms_mod_bf16"), &.{ x, nb.norm1, m.at(0), m.at(dim * 2), sst.?.at(0), sst.?.at(dim * 2), norm }, RM{ .rows = @intCast(rows), .width = @intCast(dim), .eps = 1e-6 });
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            k.rmsNorm(e, x, nb.norm1, norm, rows, dim, 1e-6);
        }

        const w_stride = dim * dim * 2;
        const b_stride = dim * 2;
        k.gemmBf16(e, norm, nb.qkv_w.at(0), nb.qkv_b.at(0), q_buf, rows, dim, dim);
        k.gemmBf16(e, norm, nb.qkv_w.at(w_stride), nb.qkv_b.at(b_stride), k_buf, rows, dim, dim);
        k.gemmBf16(e, norm, nb.qkv_w.at(2 * w_stride), nb.qkv_b.at(2 * b_stride), v_buf, rows, dim, dim);

        const RP = extern struct { f: u32, h: u32, w: u32, heads: u32, has_qk_norm: u32, eps: f32, q_scale: f32 };
        mk.Kernels.bind(e, k.vae("ltx2_na3d_qkv_rope"), &.{ q_buf, k_buf, .{ .buf = self.inv_freq_f32 }, nb.q_norm, nb.k_norm }, RP{
            .f = @intCast(f),
            .h = @intCast(h),
            .w = @intCast(w),
            .heads = @intCast(heads),
            .has_qk_norm = 1,
            .eps = 1e-6,
            .q_scale = 0.125,
        });
        e.dispatchGroups(mtl.Size.of((heads + 3) / 4, w, f * h), mtl.Size.of(128, 1, 1));

        const AP = extern struct { f: u32, h: u32, w: u32, heads: u32, kt: u32, kh: u32, kw: u32, causal_t: u32, scale: f32 };
        mk.Kernels.bind(e, k.vae("ltx2_na3d_attn"), &.{ q_buf, k_buf, v_buf, o_buf }, AP{
            .f = @intCast(f),
            .h = @intCast(h),
            .w = @intCast(w),
            .heads = @intCast(heads),
            .kt = @intCast(ks[0]),
            .kh = @intCast(ks[1]),
            .kw = @intCast(ks[2]),
            .causal_t = 0,
            .scale = 1.0,
        });
        e.dispatchGroups(mtl.Size.of((heads + 3) / 4, w, f * h), mtl.Size.of(128, 1, 1));

        k.gemmBf16(e, o_buf, nb.proj.w, nb.proj.b, norm, rows, dim, dim);
        k.addBf16(e, x, norm, x, rows * dim);

        if (mod) |m| {
            const RM = extern struct { rows: u32, width: u32, eps: f32 };
            mk.Kernels.bind(e, k.vae("ltx2_vae_rms_mod_bf16"), &.{ x, nb.norm2, m.at(3 * dim * 2), m.at(4 * dim * 2), sst.?.at(3 * dim * 2), sst.?.at(4 * dim * 2), norm }, RM{ .rows = @intCast(rows), .width = @intCast(dim), .eps = 1e-6 });
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            k.rmsNorm(e, x, nb.norm2, norm, rows, dim, 1e-6);
        }

        const mlp = dim * 4;
        k.gemmBf16(e, norm, nb.w_gate, null, gate_buf, rows, mlp, dim);
        k.gemmBf16(e, norm, nb.w_up, null, up_buf, rows, mlp, dim);
        const SP = extern struct { rows: u32, dim: u32, in_stride: u32 };
        mk.Kernels.bind(e, k.vae("ltx2_swiglu_bf16"), &.{ gate_buf, up_buf, gate_buf }, SP{ .rows = @intCast(rows), .dim = @intCast(mlp), .in_stride = @intCast(mlp) });
        e.dispatchThreads(mtl.Size.of(mlp, rows, 1), mtl.Size.of(@min(mlp, 256), 1, 1));
        k.gemmBf16(e, gate_buf, nb.w_down, null, norm, rows, dim, mlp);
        k.addBf16(e, x, norm, x, rows * dim);
    }
};
