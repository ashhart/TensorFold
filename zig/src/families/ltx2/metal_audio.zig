//! Metal AudioVaeDecoder (BF16) and FP32 VocoderWithBWE (48 kHz stereo) for LTX-2.5.
const std = @import("std");
const mtl = @import("metal");
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const mk = @import("metal_kernels.zig");
const vae = @import("metal_vae.zig");
const Ref = mk.Ref;

pub const DecodedAudio = struct {
    mel_frames: usize,
    mel_f32: ?[]f32,
    pcm_frames: usize,
    pcm_48k_interleaved: []f32,

    pub fn deinit(self: *DecodedAudio, a: std.mem.Allocator) void {
        if (self.mel_f32) |p| a.free(p);
        a.free(self.pcm_48k_interleaved);
        self.* = undefined;
    }
};

fn fmt(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

fn uploadF32FromBf16(dev: mtl.Device, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !mtl.Buffer {
    const tv = try tf.requireTensor(name, .bf16, shape);
    var count: usize = 1;
    for (shape) |d| count *= d;
    const buf = try mk.allocBuf(dev, count * 4);
    errdefer buf.deinit();
    const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, tv.bytes));
    const dst = (Ref{ .buf = buf }).slice(f32, count);
    for (0..count) |i| dst[i] = bf16.value(src[i]);
    return buf;
}

fn uploadBf16Direct(dev: mtl.Device, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !mtl.Buffer {
    const tv = try tf.requireTensor(name, .bf16, shape);
    const buf = try mk.allocBuf(dev, tv.bytes.len);
    @memcpy(buf.contents()[0..tv.bytes.len], tv.bytes);
    return buf;
}

const AudioResBlock = struct {
    conv1: vae.ConvWeights,
    conv2: vae.ConvWeights,
    shortcut_w: ?mtl.Buffer = null,
    shortcut_b: ?mtl.Buffer = null,
    c_in: usize,
    c_out: usize,

    fn deinit(self: *AudioResBlock) void {
        self.conv1.deinit();
        self.conv2.deinit();
        if (self.shortcut_w) |b| b.deinit();
        if (self.shortcut_b) |b| b.deinit();
    }
};

fn loadAudioRes(dev: mtl.Device, tf: *const ckpt.TensorFile, pfx: []const u8, c_in: usize, c_out: usize) !AudioResBlock {
    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var rb: AudioResBlock = .{
        .conv1 = try vae.loadTransposedConv(dev, tf, fmt(&b0, "{s}.conv1.conv.weight", .{pfx}), fmt(&b1, "{s}.conv1.conv.bias", .{pfx}), c_out, c_in, &.{ c_out, c_in, 3, 3 }),
        .conv2 = try vae.loadTransposedConv(dev, tf, fmt(&b0, "{s}.conv2.conv.weight", .{pfx}), fmt(&b1, "{s}.conv2.conv.bias", .{pfx}), c_out, c_out, &.{ c_out, c_out, 3, 3 }),
        .c_in = c_in,
        .c_out = c_out,
    };
    if (c_in != c_out) {
        rb.shortcut_w = try uploadBf16Direct(dev, tf, fmt(&b0, "{s}.nin_shortcut.conv.weight", .{pfx}), &.{ c_out, c_in, 1, 1 });
        rb.shortcut_b = try uploadBf16Direct(dev, tf, fmt(&b0, "{s}.nin_shortcut.conv.bias", .{pfx}), &.{c_out});
    }
    return rb;
}

const Act1dWeights = struct {
    alpha: mtl.Buffer,
    beta: mtl.Buffer,
    up_filt: mtl.Buffer,
    down_filt: mtl.Buffer,

    fn load(dev: mtl.Device, tf: *const ckpt.TensorFile, pfx: []const u8, ch: usize) !Act1dWeights {
        var b: [160]u8 = undefined;
        return .{
            .alpha = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.act.alpha", .{pfx}), &.{ch}),
            .beta = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.act.beta", .{pfx}), &.{ch}),
            .up_filt = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.upsample.filter", .{pfx}), &.{ 1, 1, 12 }),
            .down_filt = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.downsample.lowpass.filter", .{pfx}), &.{ 1, 1, 12 }),
        };
    }

    fn deinit(self: *Act1dWeights) void {
        self.alpha.deinit();
        self.beta.deinit();
        self.up_filt.deinit();
        self.down_filt.deinit();
    }
};

const AmpBlockWeights = struct {
    ch: usize,
    k: usize,
    conv1_w: [3]mtl.Buffer,
    conv1_b: [3]mtl.Buffer,
    conv2_w: [3]mtl.Buffer,
    conv2_b: [3]mtl.Buffer,
    acts1: [3]Act1dWeights,
    acts2: [3]Act1dWeights,

    fn load(dev: mtl.Device, tf: *const ckpt.TensorFile, pfx: []const u8, ch: usize, ks: usize) !AmpBlockWeights {
        var b: [160]u8 = undefined;
        var out: AmpBlockWeights = .{ .ch = ch, .k = ks, .conv1_w = undefined, .conv1_b = undefined, .conv2_w = undefined, .conv2_b = undefined, .acts1 = undefined, .acts2 = undefined };
        for (0..3) |j| {
            out.conv1_w[j] = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.convs1.{d}.weight", .{ pfx, j }), &.{ ch, ch, ks });
            out.conv1_b[j] = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.convs1.{d}.bias", .{ pfx, j }), &.{ch});
            out.conv2_w[j] = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.convs2.{d}.weight", .{ pfx, j }), &.{ ch, ch, ks });
            out.conv2_b[j] = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.convs2.{d}.bias", .{ pfx, j }), &.{ch});
            out.acts1[j] = try Act1dWeights.load(dev, tf, fmt(&b, "{s}.acts1.{d}", .{ pfx, j }), ch);
            out.acts2[j] = try Act1dWeights.load(dev, tf, fmt(&b, "{s}.acts2.{d}", .{ pfx, j }), ch);
        }
        return out;
    }

    fn deinit(self: *AmpBlockWeights) void {
        for (0..3) |j| {
            self.conv1_w[j].deinit();
            self.conv1_b[j].deinit();
            self.conv2_w[j].deinit();
            self.conv2_b[j].deinit();
            self.acts1[j].deinit();
            self.acts2[j].deinit();
        }
    }
};

const UpConvTWeights = struct {
    w: mtl.Buffer,
    b: mtl.Buffer,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,

    fn deinit(self: *UpConvTWeights) void {
        self.w.deinit();
        self.b.deinit();
    }
};

const VocoderNet = struct {
    conv_pre_w: mtl.Buffer,
    conv_pre_b: mtl.Buffer,
    init_ch: usize,
    final_ch: usize,
    n_stages: usize,
    ups: [6]UpConvTWeights,
    resblocks: [18]AmpBlockWeights,
    act_post: Act1dWeights,
    conv_post_w: mtl.Buffer,
    clamp_out: bool,

    fn load(
        dev: mtl.Device,
        tf: *const ckpt.TensorFile,
        pfx: []const u8,
        init_ch: usize,
        rates: []const usize,
        kernels: []const usize,
        clamp_out: bool,
    ) !VocoderNet {
        var b: [160]u8 = undefined;
        var out: VocoderNet = undefined;
        out.init_ch = init_ch;
        out.n_stages = rates.len;
        out.clamp_out = clamp_out;
        out.conv_pre_w = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.conv_pre.weight", .{pfx}), &.{ init_ch, 128, 7 });
        out.conv_pre_b = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.conv_pre.bias", .{pfx}), &.{init_ch});
        const rks = [3]usize{ 3, 7, 11 };
        var ch = init_ch;
        for (0..rates.len) |i| {
            const c_next = ch / 2;
            const k = kernels[i];
            const s = rates[i];
            out.ups[i] = .{
                .w = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.ups.{d}.weight", .{ pfx, i }), &.{ ch, c_next, k }),
                .b = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.ups.{d}.bias", .{ pfx, i }), &.{c_next}),
                .c_in = ch,
                .c_out = c_next,
                .k = k,
                .stride = s,
                .pad = (k - s) / 2,
            };
            for (0..3) |ri| {
                out.resblocks[i * 3 + ri] = try AmpBlockWeights.load(dev, tf, fmt(&b, "{s}.resblocks.{d}", .{ pfx, i * 3 + ri }), c_next, rks[ri]);
            }
            ch = c_next;
        }
        out.final_ch = ch;
        out.act_post = try Act1dWeights.load(dev, tf, fmt(&b, "{s}.act_post", .{pfx}), ch);
        out.conv_post_w = try uploadF32FromBf16(dev, tf, fmt(&b, "{s}.conv_post.weight", .{pfx}), &.{ 2, ch, 7 });
        return out;
    }

    fn deinit(self: *VocoderNet) void {
        self.conv_pre_w.deinit();
        self.conv_pre_b.deinit();
        for (0..self.n_stages) |i| {
            self.ups[i].deinit();
            for (0..3) |ri| self.resblocks[i * 3 + ri].deinit();
        }
        self.act_post.deinit();
        self.conv_post_w.deinit();
    }
};

/// Combined AudioVaeDecoder (BF16) and FP32 VocoderWithBWE (`ltx-2.5-audio-vae-bf16.safetensors`).
pub const AudioEngine = struct {
    stats: vae.PerChannelStats,
    conv_in: vae.ConvWeights,
    mid1: AudioResBlock,
    mid2: AudioResBlock,
    up2: [3]AudioResBlock,
    up2_conv: vae.ConvWeights,
    up1: [3]AudioResBlock,
    up1_conv: vae.ConvWeights,
    up0: [3]AudioResBlock,
    conv_out: vae.ConvWeights,
    vocoder: VocoderNet,
    bwe: VocoderNet,
    stft_basis: mtl.Buffer,
    mel_basis: mtl.Buffer,
    hann_filt: mtl.Buffer,

    pub fn load(a: std.mem.Allocator, io: std.Io, dev: mtl.Device, path: []const u8) !AudioEngine {
        var tf = try ckpt.TensorFile.open(a, io, path);
        defer tf.close(io);
        var out: AudioEngine = undefined;
        out.stats = try vae.PerChannelStats.load(dev, &tf, "audio_vae.", 128);
        out.conv_in = try vae.loadTransposedConv(dev, &tf, "audio_vae.decoder.conv_in.conv.weight", "audio_vae.decoder.conv_in.conv.bias", 512, 8, &.{ 512, 8, 3, 3 });
        out.mid1 = try loadAudioRes(dev, &tf, "audio_vae.decoder.mid.block_1", 512, 512);
        out.mid2 = try loadAudioRes(dev, &tf, "audio_vae.decoder.mid.block_2", 512, 512);
        var b: [160]u8 = undefined;
        for (0..3) |i| out.up2[i] = try loadAudioRes(dev, &tf, fmt(&b, "audio_vae.decoder.up.2.block.{d}", .{i}), 512, 512);
        out.up2_conv = try vae.loadTransposedConv(dev, &tf, "audio_vae.decoder.up.2.upsample.conv.conv.weight", "audio_vae.decoder.up.2.upsample.conv.conv.bias", 512, 512, &.{ 512, 512, 3, 3 });
        out.up1[0] = try loadAudioRes(dev, &tf, "audio_vae.decoder.up.1.block.0", 512, 256);
        for (1..3) |i| out.up1[i] = try loadAudioRes(dev, &tf, fmt(&b, "audio_vae.decoder.up.1.block.{d}", .{i}), 256, 256);
        out.up1_conv = try vae.loadTransposedConv(dev, &tf, "audio_vae.decoder.up.1.upsample.conv.conv.weight", "audio_vae.decoder.up.1.upsample.conv.conv.bias", 256, 256, &.{ 256, 256, 3, 3 });
        out.up0[0] = try loadAudioRes(dev, &tf, "audio_vae.decoder.up.0.block.0", 256, 128);
        for (1..3) |i| out.up0[i] = try loadAudioRes(dev, &tf, fmt(&b, "audio_vae.decoder.up.0.block.{d}", .{i}), 128, 128);
        out.conv_out = try vae.loadTransposedConv(dev, &tf, "audio_vae.decoder.conv_out.conv.weight", "audio_vae.decoder.conv_out.conv.bias", 2, 128, &.{ 2, 128, 3, 3 });

        out.vocoder = try VocoderNet.load(dev, &tf, "vocoder.vocoder", 1536, &.{ 5, 2, 2, 2, 2, 2 }, &.{ 11, 4, 4, 4, 4, 4 }, true);
        out.bwe = try VocoderNet.load(dev, &tf, "vocoder.bwe_generator", 512, &.{ 6, 5, 2, 2, 2 }, &.{ 12, 11, 4, 4, 4 }, false);
        out.stft_basis = try uploadF32FromBf16(dev, &tf, "vocoder.mel_stft.stft_fn.forward_basis", &.{ 514, 1, 512 });
        out.mel_basis = try uploadF32FromBf16(dev, &tf, "vocoder.mel_stft.mel_basis", &.{ 64, 257 });
        const hf = rope.hannSinc3xFilter();
        out.hann_filt = try mk.uploadSlice(dev, f32, &hf);
        return out;
    }

    pub fn deinit(self: *AudioEngine) void {
        self.stats.deinit();
        self.conv_in.deinit();
        self.mid1.deinit();
        self.mid2.deinit();
        for (&self.up2) |*r| r.deinit();
        self.up2_conv.deinit();
        for (&self.up1) |*r| r.deinit();
        self.up1_conv.deinit();
        for (&self.up0) |*r| r.deinit();
        self.conv_out.deinit();
        self.vocoder.deinit();
        self.bwe.deinit();
        self.stft_basis.deinit();
        self.mel_basis.deinit();
        self.hann_filt.deinit();
        self.* = undefined;
    }

    /// Decodes `[t_lat, 8, 16]` audio latent into 48 kHz interleaved stereo PCM (and optional `[2, T_mel, 64]` mel).
    pub fn decode(
        self: *const AudioEngine,
        a: std.mem.Allocator,
        dev: mtl.Device,
        q: mtl.Queue,
        k: *const mk.Kernels,
        latent: Ref,
        t_lat: usize,
        input_f32: bool,
        want_mel: bool,
    ) !DecodedAudio {
        const t1 = t_lat * 2 - 1;
        const t2 = t1 * 2 - 1;
        const mel_frames = t2;
        const max_vae_elems = @max(@max(t_lat * 16 * 512, (t_lat * 2) * 32 * 512), (t1 * 2) * 64 * 256);
        const va = try mk.allocBuf(dev, max_vae_elems * 2);
        defer va.deinit();
        const vb = try mk.allocBuf(dev, max_vae_elems * 2);
        defer vb.deinit();
        const vc = try mk.allocBuf(dev, max_vae_elems * 2);
        defer vc.deinit();
        const vcol = try mk.allocBuf(dev, max_vae_elems * 9 * 2);
        defer vcol.deinit();
        const mel_voc = try mk.allocBuf(dev, 128 * mel_frames * 4);
        defer mel_voc.deinit();

        // Part 1: Audio VAE BF16 decoder -> FP32 [128, mel_frames] mel.
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            const UP = extern struct { t_lat: u32, c_lat: u32, f_lat: u32 };
            const unnorm_p = if (input_f32) k.audio("ltx2_audio_unnorm") else k.audio("ltx2_audio_unnorm_bf16");
            mk.Kernels.bind(e, unnorm_p, &.{ latent, .{ .buf = self.stats.mean }, .{ .buf = self.stats.std_dev }, .{ .buf = va } }, UP{ .t_lat = @intCast(t_lat), .c_lat = 8, .f_lat = 16 });
            e.dispatchThreads(mtl.Size.of(8, 16, t_lat), mtl.Size.of(8, 16, 1));
            runCausalConv2d(k, e, .{ .buf = va }, .{ .buf = vcol }, .{ .buf = vb }, &self.conv_in, t_lat, 16);
            runAudioRes(k, e, &self.mid1, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vc }, .{ .buf = vcol }, t_lat, 16);
            runAudioRes(k, e, &self.mid2, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vc }, .{ .buf = vcol }, t_lat, 16);
            for (&self.up2) |*rb| runAudioRes(k, e, rb, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vc }, .{ .buf = vcol }, t_lat, 16);
            runAudioUp2x(k, e, &self.up2_conv, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vcol }, t_lat, 16);
            for (&self.up1) |*rb| runAudioRes(k, e, rb, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vc }, .{ .buf = vcol }, t1, 32);
            runAudioUp2x(k, e, &self.up1_conv, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vcol }, t1, 32);
            for (&self.up0) |*rb| runAudioRes(k, e, rb, .{ .buf = vb }, .{ .buf = va }, .{ .buf = vc }, .{ .buf = vcol }, t2, 64);
            const PN = extern struct { rows: u32, channels: u32, eps: f32, apply_silu: u32 };
            mk.Kernels.bind(e, k.vae("ltx2_pixel_norm_silu"), &.{ .{ .buf = vb }, .{ .buf = vb } }, PN{ .rows = @intCast(t2 * 64), .channels = 128, .eps = cfg.audio_vae.vae_eps, .apply_silu = 1 });
            e.dispatchGroups(mtl.Size.of(t2 * 64, 1, 1), mtl.Size.of(256, 1, 1));
            runCausalConv2d(k, e, .{ .buf = vb }, .{ .buf = vcol }, .{ .buf = va }, &self.conv_out, t2, 64);
            const TV = extern struct { t_len: u32, f_len: u32, channels: u32 };
            mk.Kernels.bind(e, k.audio("ltx2_audio_vae_to_vocoder_f32"), &.{ .{ .buf = va }, .{ .buf = mel_voc } }, TV{ .t_len = @intCast(t2), .f_len = 64, .channels = 2 });
            e.dispatchThreads(mtl.Size.of(t2, 64, 2), mtl.Size.of(@min(t2, 64), 4, 1));
            e.end();
            try mk.commitAndWait(cb);
        }

        var mel_out: ?[]f32 = null;
        errdefer if (mel_out) |p| a.free(p);
        if (want_mel) {
            const m = try a.alloc(f32, 2 * mel_frames * 64);
            const src = (Ref{ .buf = mel_voc }).constSlice(f32, 128 * mel_frames);
            for (0..2) |ch| {
                for (0..mel_frames) |t| {
                    for (0..64) |f| {
                        m[(ch * mel_frames + t) * 64 + f] = src[(ch * 64 + f) * mel_frames + t];
                    }
                }
            }
            mel_out = m;
        }

        const pcm = try self.runVocoderPipeline(a, dev, q, k, .{ .buf = mel_voc }, mel_frames);
        return .{ .mel_frames = mel_frames, .mel_f32 = mel_out, .pcm_frames = mel_frames * 480, .pcm_48k_interleaved = pcm };
    }

    /// Runs FP32 VocoderWithBWE directly on an F32 `[2, mel_frames, 64]` mel spectrogram.
    pub fn runVocoderFromMel(self: *const AudioEngine, a: std.mem.Allocator, dev: mtl.Device, q: mtl.Queue, k: *const mk.Kernels, mel_ctm: []const f32, mel_frames: usize) ![]f32 {
        const mel_voc = try mk.allocBuf(dev, 128 * mel_frames * 4);
        defer mel_voc.deinit();
        const dst = (Ref{ .buf = mel_voc }).slice(f32, 128 * mel_frames);
        for (0..2) |ch| {
            for (0..mel_frames) |t| {
                for (0..64) |f| dst[(ch * 64 + f) * mel_frames + t] = mel_ctm[(ch * mel_frames + t) * 64 + f];
            }
        }
        return self.runVocoderPipeline(a, dev, q, k, .{ .buf = mel_voc }, mel_frames);
    }

    fn runVocoderPipeline(self: *const AudioEngine, a: std.mem.Allocator, dev: mtl.Device, q: mtl.Queue, k: *const mk.Kernels, mel_voc: Ref, mel_frames: usize) ![]f32 {
        const l_16k = mel_frames * 160;
        const l_pad = ((l_16k + 79) / 80) * 80;
        const bwe_frames = l_pad / 80;
        const l_48k_pad = l_pad * 3;
        const l_48k_out = l_16k * 3;
        const x_16k = try runVocoderNet(dev, q, k, &self.vocoder, mel_voc, mel_frames);
        defer x_16k.deinit();

        const x_pad = try mk.allocBuf(dev, 2 * l_pad * 4);
        defer x_pad.deinit();
        const stft_buf = try mk.allocBuf(dev, 2 * 514 * bwe_frames * 4);
        defer stft_buf.deinit();
        const bwe_mel = try mk.allocBuf(dev, 128 * bwe_frames * 4);
        defer bwe_mel.deinit();
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            const PR = extern struct { channels: u32, l_in: u32, l_out: u32 };
            mk.Kernels.bind(e, k.audio("ltx2_pad_right_f32"), &.{ .{ .buf = x_16k }, .{ .buf = x_pad } }, PR{ .channels = 2, .l_in = @intCast(l_16k), .l_out = @intCast(l_pad) });
            e.dispatchThreads(mtl.Size.of(l_pad, 2, 1), mtl.Size.of(256, 1, 1));
            for (0..2) |ch| {
                runConv1dF32(k, e, (Ref{ .buf = x_pad }).at(ch * l_pad * 4), .{ .buf = self.stft_basis }, null, (Ref{ .buf = stft_buf }).at(ch * 514 * bwe_frames * 4), 1, 514, l_pad, bwe_frames, 512, 80, 432, 1, 1, 0);
            }
            const MP = extern struct { batch: u32, n_freq: u32, n_mels: u32, t_frames: u32, clamp_min: f32 };
            mk.Kernels.bind(e, k.audio("ltx2_mel_stft_post_f32"), &.{ .{ .buf = stft_buf }, .{ .buf = self.mel_basis }, .{ .buf = bwe_mel } }, MP{ .batch = 2, .n_freq = 257, .n_mels = 64, .t_frames = @intCast(bwe_frames), .clamp_min = 1e-5 });
            e.dispatchThreads(mtl.Size.of(bwe_frames, 64, 2), mtl.Size.of(@min(bwe_frames, 64), 4, 1));
            e.end();
            try mk.commitAndWait(cb);
        }

        const bwe_res = try runVocoderNet(dev, q, k, &self.bwe, .{ .buf = bwe_mel }, bwe_frames);
        defer bwe_res.deinit();

        const pcm_buf = try mk.allocBuf(dev, l_48k_out * 2 * 4);
        defer pcm_buf.deinit();
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            const HP = extern struct { channels: u32, l_in: u32, l_out: u32, bwe_stride: u32, k: u32, stride: u32, pad_rep: u32, crop_left: u32, has_bwe: u32, gain: f32 };
            mk.Kernels.bind(e, k.audio("ltx2_hann_sinc_3x_add_clamp_f32"), &.{ .{ .buf = x_pad }, .{ .buf = self.hann_filt }, .{ .buf = bwe_res }, .{ .buf = pcm_buf } }, HP{
                .channels = 2,
                .l_in = @intCast(l_pad),
                .l_out = @intCast(l_48k_out),
                .bwe_stride = @intCast(l_48k_pad),
                .k = 43,
                .stride = 3,
                .pad_rep = 7,
                .crop_left = 42,
                .has_bwe = 1,
                .gain = 3.0,
            });
            e.dispatchThreads(mtl.Size.of(l_48k_out, 2, 1), mtl.Size.of(256, 1, 1));
            e.end();
            try mk.commitAndWait(cb);
        }
        const pcm = try a.alloc(f32, l_48k_out * 2);
        @memcpy(pcm, (Ref{ .buf = pcm_buf }).constSlice(f32, l_48k_out * 2));
        return pcm;
    }
};

fn runCausalConv2d(k: *const mk.Kernels, e: mtl.ComputeEncoder, src: Ref, col: Ref, dst: Ref, cw: *const vae.ConvWeights, t_len: usize, f_len: usize) void {
    const P = extern struct { t_len: u32, f_len: u32, c_in: u32, pad_t_top: u32 };
    const col_w = 9 * cw.c_in;
    mk.Kernels.bind(e, k.audio("ltx2_causal_im2col_2d"), &.{ src, col }, P{ .t_len = @intCast(t_len), .f_len = @intCast(f_len), .c_in = @intCast(cw.c_in), .pad_t_top = 2 });
    e.dispatchThreads(mtl.Size.of(col_w, f_len, t_len), mtl.Size.of(@min(col_w, 256), 1, 1));
    k.gemmBf16(e, col, .{ .buf = cw.w }, .{ .buf = cw.b }, dst, t_len * f_len, cw.c_out, col_w);
}

fn runAudioRes(k: *const mk.Kernels, e: mtl.ComputeEncoder, rb: *const AudioResBlock, x: Ref, h_buf: Ref, sc_buf: Ref, col: Ref, t_len: usize, f_len: usize) void {
    const rows = t_len * f_len;
    const PN = extern struct { rows: u32, channels: u32, eps: f32, apply_silu: u32 };
    mk.Kernels.bind(e, k.vae("ltx2_pixel_norm_silu"), &.{ x, h_buf }, PN{ .rows = @intCast(rows), .channels = @intCast(rb.c_in), .eps = cfg.audio_vae.vae_eps, .apply_silu = 1 });
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    runCausalConv2d(k, e, h_buf, col, h_buf, &rb.conv1, t_len, f_len);
    mk.Kernels.bind(e, k.vae("ltx2_pixel_norm_silu"), &.{ h_buf, h_buf }, PN{ .rows = @intCast(rows), .channels = @intCast(rb.c_out), .eps = cfg.audio_vae.vae_eps, .apply_silu = 1 });
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    runCausalConv2d(k, e, h_buf, col, h_buf, &rb.conv2, t_len, f_len);
    if (rb.shortcut_w) |sw| {
        k.gemmBf16(e, x, .{ .buf = sw }, .{ .buf = rb.shortcut_b.? }, sc_buf, rows, rb.c_out, rb.c_in);
        k.addBf16(e, sc_buf, h_buf, x, rows * rb.c_out);
    } else {
        k.addBf16(e, x, h_buf, x, rows * rb.c_out);
    }
}

fn runAudioUp2x(k: *const mk.Kernels, e: mtl.ComputeEncoder, cw: *const vae.ConvWeights, x: Ref, tmp: Ref, col: Ref, t_in: usize, f_in: usize) void {
    const t2 = t_in * 2;
    const f2 = f_in * 2;
    const NP = extern struct { t_in: u32, f_in: u32, channels: u32, drop0: u32 };
    mk.Kernels.bind(e, k.audio("ltx2_nearest_up2d_drop0"), &.{ x, tmp }, NP{ .t_in = @intCast(t_in), .f_in = @intCast(f_in), .channels = @intCast(cw.c_in), .drop0 = 0 });
    e.dispatchThreads(mtl.Size.of(cw.c_in, f2, t2), mtl.Size.of(@min(cw.c_in, 256), 1, 1));
    const col_w = 9 * cw.c_in;
    const IP = extern struct { t_len: u32, f_len: u32, c_in: u32, pad_t_top: u32 };
    mk.Kernels.bind(e, k.audio("ltx2_causal_im2col_2d"), &.{ tmp, col }, IP{ .t_len = @intCast(t2), .f_len = @intCast(f2), .c_in = @intCast(cw.c_in), .pad_t_top = 2 });
    e.dispatchThreads(mtl.Size.of(col_w, f2, t2), mtl.Size.of(@min(col_w, 256), 1, 1));
    const drop_col_bytes = f2 * col_w * 2;
    k.gemmBf16(e, col.at(drop_col_bytes), .{ .buf = cw.w }, .{ .buf = cw.b }, x, (t2 - 1) * f2, cw.c_out, col_w);
}

fn runConv1dF32(k: *const mk.Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, b: ?Ref, y: Ref, c_in: usize, c_out: usize, l_in: usize, l_out: usize, ks: usize, stride: usize, pad_left: i32, dil: usize, groups: usize, pad_mode: u32) void {
    const P = extern struct { c_in: u32, c_out: u32, l_in: u32, l_out: u32, k: u32, stride: u32, pad_left: i32, dilation: u32, groups: u32, pad_mode: u32, has_bias: u32 };
    mk.Kernels.bind(e, k.audio("ltx2_conv1d_f32"), &.{ x, w, b orelse k.dummyRef(), y }, P{
        .c_in = @intCast(c_in),
        .c_out = @intCast(c_out),
        .l_in = @intCast(l_in),
        .l_out = @intCast(l_out),
        .k = @intCast(ks),
        .stride = @intCast(stride),
        .pad_left = pad_left,
        .dilation = @intCast(dil),
        .groups = @intCast(groups),
        .pad_mode = pad_mode,
        .has_bias = @intFromBool(b != null),
    });
    e.dispatchThreads(mtl.Size.of(l_out, c_out, 1), mtl.Size.of(@min(l_out, 256), 1, 1));
}

fn runAct1d(k: *const mk.Kernels, e: mtl.ComputeEncoder, act: *const Act1dWeights, x: Ref, up_buf: Ref, dst: Ref, ch: usize, len: usize) void {
    const UP = extern struct { channels: u32, l_in: u32, l_out: u32, k: u32, stride: u32, pad_rep: u32, crop_left: u32, gain: f32 };
    mk.Kernels.bind(e, k.audio("ltx2_upsample1d_f32"), &.{ x, .{ .buf = act.up_filt }, up_buf }, UP{ .channels = @intCast(ch), .l_in = @intCast(len), .l_out = @intCast(len * 2), .k = 12, .stride = 2, .pad_rep = 5, .crop_left = 15, .gain = 2.0 });
    e.dispatchThreads(mtl.Size.of(len * 2, ch, 1), mtl.Size.of(@min(len * 2, 256), 1, 1));
    const SP = extern struct { channels: u32, length: u32, logscale: u32 };
    mk.Kernels.bind(e, k.audio("ltx2_snakebeta_f32"), &.{ up_buf, .{ .buf = act.alpha }, .{ .buf = act.beta }, up_buf }, SP{ .channels = @intCast(ch), .length = @intCast(len * 2), .logscale = 1 });
    e.dispatchThreads(mtl.Size.of(len * 2, ch, 1), mtl.Size.of(@min(len * 2, 256), 1, 1));
    const DP = extern struct { channels: u32, l_in: u32, l_out: u32, k: u32, stride: u32, pad_left: u32 };
    mk.Kernels.bind(e, k.audio("ltx2_downsample1d_f32"), &.{ up_buf, .{ .buf = act.down_filt }, dst }, DP{ .channels = @intCast(ch), .l_in = @intCast(len * 2), .l_out = @intCast(len), .k = 12, .stride = 2, .pad_left = 5 });
    e.dispatchThreads(mtl.Size.of(len, ch, 1), mtl.Size.of(@min(len, 256), 1, 1));
}

fn runVocoderNet(dev: mtl.Device, q: mtl.Queue, k: *const mk.Kernels, net: *const VocoderNet, mel_in: Ref, t_in: usize) !mtl.Buffer {
    var max_ch_l: usize = net.init_ch * t_in;
    var cur_l = t_in;
    var cur_c = net.init_ch;
    for (0..net.n_stages) |i| {
        cur_l *= net.ups[i].stride;
        cur_c /= 2;
        max_ch_l = @max(max_ch_l, cur_c * cur_l);
    }
    const final_l = cur_l;
    const x_buf = try mk.allocBuf(dev, max_ch_l * 4);
    defer x_buf.deinit();
    const acc_buf = try mk.allocBuf(dev, max_ch_l * 4);
    defer acc_buf.deinit();
    const rb_x = try mk.allocBuf(dev, max_ch_l * 4);
    defer rb_x.deinit();
    const xt_buf = try mk.allocBuf(dev, max_ch_l * 4);
    defer xt_buf.deinit();
    const xt2_buf = try mk.allocBuf(dev, max_ch_l * 4);
    defer xt2_buf.deinit();
    const up2_buf = try mk.allocBuf(dev, max_ch_l * 2 * 4);
    defer up2_buf.deinit();
    const out_buf = try mk.allocBuf(dev, 2 * final_l * 4);
    errdefer out_buf.deinit();

    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    runConv1dF32(k, e, mel_in, .{ .buf = net.conv_pre_w }, .{ .buf = net.conv_pre_b }, .{ .buf = x_buf }, 128, net.init_ch, t_in, t_in, 7, 1, 3, 1, 1, 0);

    cur_l = t_in;
    const dils = [3]usize{ 1, 3, 5 };
    for (0..net.n_stages) |i| {
        const up = &net.ups[i];
        const next_l = cur_l * up.stride;
        const CTP = extern struct { c_in: u32, c_out: u32, l_in: u32, l_out: u32, k: u32, stride: u32, pad: i32, groups: u32, has_bias: u32 };
        mk.Kernels.bind(e, k.audio("ltx2_conv_transpose1d_f32"), &.{ .{ .buf = x_buf }, .{ .buf = up.w }, .{ .buf = up.b }, .{ .buf = acc_buf } }, CTP{
            .c_in = @intCast(up.c_in),
            .c_out = @intCast(up.c_out),
            .l_in = @intCast(cur_l),
            .l_out = @intCast(next_l),
            .k = @intCast(up.k),
            .stride = @intCast(up.stride),
            .pad = @intCast(up.pad),
            .groups = 1,
            .has_bias = 1,
        });
        e.dispatchThreads(mtl.Size.of(next_l, up.c_out, 1), mtl.Size.of(@min(next_l, 256), 1, 1));
        const n_el = up.c_out * next_l;
        // acc_buf holds upsampled x; copy into x_buf via scale=1, accumulate 3 AMPBlocks into acc_buf.
        k.scaleClampF32(e, .{ .buf = acc_buf }, .{ .buf = x_buf }, n_el, 1.0, -1e30, 1e30);
        for (0..3) |ri| {
            const rb = &net.resblocks[i * 3 + ri];
            k.scaleClampF32(e, .{ .buf = x_buf }, .{ .buf = rb_x }, n_el, 1.0, -1e30, 1e30);
            for (0..3) |j| {
                runAct1d(k, e, &rb.acts1[j], .{ .buf = rb_x }, .{ .buf = up2_buf }, .{ .buf = xt_buf }, rb.ch, next_l);
                const pad1: i32 = @intCast((rb.k * dils[j] - dils[j]) / 2);
                runConv1dF32(k, e, .{ .buf = xt_buf }, .{ .buf = rb.conv1_w[j] }, .{ .buf = rb.conv1_b[j] }, .{ .buf = xt2_buf }, rb.ch, rb.ch, next_l, next_l, rb.k, 1, pad1, dils[j], 1, 0);
                runAct1d(k, e, &rb.acts2[j], .{ .buf = xt2_buf }, .{ .buf = up2_buf }, .{ .buf = xt_buf }, rb.ch, next_l);
                const pad2: i32 = @intCast((rb.k - 1) / 2);
                runConv1dF32(k, e, .{ .buf = xt_buf }, .{ .buf = rb.conv2_w[j] }, .{ .buf = rb.conv2_b[j] }, .{ .buf = xt2_buf }, rb.ch, rb.ch, next_l, next_l, rb.k, 1, pad2, 1, 1, 0);
                k.addF32(e, .{ .buf = rb_x }, .{ .buf = xt2_buf }, .{ .buf = rb_x }, n_el);
            }
            if (ri == 0) {
                k.scaleClampF32(e, .{ .buf = rb_x }, .{ .buf = acc_buf }, n_el, 1.0 / 3.0, -1e30, 1e30);
            } else {
                k.scaleClampF32(e, .{ .buf = rb_x }, .{ .buf = rb_x }, n_el, 1.0 / 3.0, -1e30, 1e30);
                k.addF32(e, .{ .buf = acc_buf }, .{ .buf = rb_x }, .{ .buf = acc_buf }, n_el);
            }
        }
        k.scaleClampF32(e, .{ .buf = acc_buf }, .{ .buf = x_buf }, n_el, 1.0, -1e30, 1e30);
        cur_l = next_l;
    }

    runAct1d(k, e, &net.act_post, .{ .buf = x_buf }, .{ .buf = up2_buf }, .{ .buf = xt_buf }, net.final_ch, final_l);
    runConv1dF32(k, e, .{ .buf = xt_buf }, .{ .buf = net.conv_post_w }, null, .{ .buf = out_buf }, net.final_ch, 2, final_l, final_l, 7, 1, 3, 1, 1, 0);
    if (net.clamp_out) k.scaleClampF32(e, .{ .buf = out_buf }, .{ .buf = out_buf }, 2 * final_l, 1.0, -1.0, 1.0);
    e.end();
    try mk.commitAndWait(cb);
    return out_buf;
}
