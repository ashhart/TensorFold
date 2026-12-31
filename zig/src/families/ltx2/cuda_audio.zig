//! CUDA AudioVaeDecoder (BF16) and VocoderWithBWE (FP32) for LTX-2.5 48 kHz stereo audio synthesis.
const std = @import("std");
const cuda = @import("cuda");
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const ck = @import("cuda_kernels.zig");

/// Decoded 48 kHz stereo audio (`[samples * 2]` interleaved FP32) plus optional mel spectrogram for parity checks.
pub const DecodedAudio = struct {
    sample_rate: u32,
    channels: u8,
    pcm_f32: []f32,
    mel_f32: ?[]f32 = null,
    mel_frames: usize = 0,

    pub fn deinit(self: *DecodedAudio, a: std.mem.Allocator) void {
        a.free(self.pcm_f32);
        if (self.mel_f32) |m| a.free(m);
        self.* = undefined;
    }
};

fn fmt(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

fn uploadBf16(d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor(name, .bf16, shape)).bytes);
}

/// Loads any BF16 tensor from safetensors and converts every element to FP32 on host before uploading.
fn uploadBf16AsF32(gpa: std.mem.Allocator, d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, shape);
    const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, tv.bytes);
    const dst = try gpa.alloc(f32, src.len);
    defer gpa.free(dst);
    for (src, dst) |bits, *o| o.* = bf16.value(bits);
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dst));
}

/// Transposes BF16 Conv2d weight `[c_out, c_in, 3, 3]` into GEMM layout `[c_out, 9 * c_in]`.
fn uploadConv2dW(gpa: std.mem.Allocator, d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, c_out: usize, c_in: usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, &.{ c_out, c_in, 3, 3 });
    const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, tv.bytes);
    const dst = try gpa.alloc(u16, c_out * 9 * c_in);
    defer gpa.free(dst);
    for (0..c_out) |co| {
        const dst_row = dst[co * 9 * c_in ..][0 .. 9 * c_in];
        for (0..c_in) |ci| {
            const sbase = (co * c_in + ci) * 9;
            for (0..9) |k_idx| dst_row[k_idx * c_in + ci] = src[sbase + k_idx];
        }
    }
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dst));
}

fn runCausalConv2d(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    pfx: []const u8,
    x: u64,
    y: u64,
    t: usize,
    f: usize,
    c_in: usize,
    c_out: usize,
) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var w = try uploadConv2dW(gpa, d, tf, fmt(&b0, "{s}.conv.weight", .{pfx}), c_out, c_in);
    defer w.free();
    var b = try uploadBf16(d, tf, fmt(&b1, "{s}.conv.bias", .{pfx}), &.{c_out});
    defer b.free();
    var col = try cuda.DeviceBuffer.alloc(d, t * f * 9 * c_in * 2);
    defer col.free();
    try k.causalIm2col2d(stream, x, col.ptr, t, f, c_in, 2, 1);
    try k.linearBf16(stream, col.ptr, w.ptr, b.ptr, y, t * f, c_out, 9 * c_in);
    try stream.synchronize();
}

fn runAudioResBlock(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    pfx: []const u8,
    x: *cuda.DeviceBuffer,
    t: usize,
    f: usize,
    c_in: usize,
    c_out: usize,
) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const n_pix = t * f;
    var h1 = try cuda.DeviceBuffer.alloc(d, n_pix * c_in * 2);
    defer h1.free();
    var h2 = try cuda.DeviceBuffer.alloc(d, n_pix * c_out * 2);
    defer h2.free();
    var h3 = try cuda.DeviceBuffer.alloc(d, n_pix * c_out * 2);
    defer h3.free();

    try k.pixelNormSilu(stream, x.ptr, h1.ptr, n_pix, c_in, cfg.audio_vae.vae_eps, true);
    try runCausalConv2d(gpa, d, stream, k, tf, fmt(&b0, "{s}.conv1", .{pfx}), h1.ptr, h2.ptr, t, f, c_in, c_out);
    try k.pixelNormSilu(stream, h2.ptr, h2.ptr, n_pix, c_out, cfg.audio_vae.vae_eps, true);
    try runCausalConv2d(gpa, d, stream, k, tf, fmt(&b0, "{s}.conv2", .{pfx}), h2.ptr, h3.ptr, t, f, c_out, c_out);

    if (c_in != c_out) {
        var sw = try uploadBf16(d, tf, fmt(&b0, "{s}.nin_shortcut.conv.weight", .{pfx}), &.{ c_out, c_in, 1, 1 });
        defer sw.free();
        var sb = try uploadBf16(d, tf, fmt(&b1, "{s}.nin_shortcut.conv.bias", .{pfx}), &.{c_out});
        defer sb.free();
        try k.linearBf16(stream, x.ptr, sw.ptr, sb.ptr, h2.ptr, n_pix, c_out, c_in);
        try k.addBf16(stream, h2.ptr, h3.ptr, h2.ptr, n_pix * c_out);
        try stream.synchronize();
        x.free();
        x.* = h2;
        h2 = .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
    } else {
        try k.addBf16(stream, x.ptr, h3.ptr, x.ptr, n_pix * c_out);
        try stream.synchronize();
    }
}

fn runAudioUpsample(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    level: usize,
    x: *cuda.DeviceBuffer,
    t: *usize,
    f: *usize,
    c: usize,
) !void {
    var b0: [96]u8 = undefined;
    const t2 = t.* * 2;
    const f2 = f.* * 2;
    var up = try cuda.DeviceBuffer.alloc(d, t2 * f2 * c * 2);
    defer up.free();
    var conv = try cuda.DeviceBuffer.alloc(d, t2 * f2 * c * 2);
    defer conv.free();
    try k.nearestUp2d(stream, x.ptr, up.ptr, t.*, f.*, c, 2, 2);
    try runCausalConv2d(gpa, d, stream, k, tf, fmt(&b0, "audio_vae.decoder.up.{d}.upsample.conv", .{level}), up.ptr, conv.ptr, t2, f2, c, c);
    const t_out = t2 - 1;
    var trimmed = try cuda.DeviceBuffer.alloc(d, t_out * f2 * c * 2);
    errdefer trimmed.free();
    try k.dropT0(stream, conv.ptr, trimmed.ptr, t_out, f2, c, 1);
    try stream.synchronize();
    x.free();
    x.* = trimmed;
    t.* = t_out;
    f.* = f2;
}

/// Runs AudioVaeDecoder (BF16): `[t_lat, 8, 16]` F32 -> `[128, target_t]` FP32 mel spectrogram on GPU.
fn decodeAudioMel(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    a_lat_f32: []const f32,
    t_lat: usize,
) !struct { mel_dev: cuda.DeviceBuffer, target_t: usize } {
    var mean = try uploadBf16AsF32(gpa, d, tf, "audio_vae.per_channel_statistics.mean-of-means", &.{128});
    defer mean.free();
    var std_d = try uploadBf16AsF32(gpa, d, tf, "audio_vae.per_channel_statistics.std-of-means", &.{128});
    defer std_d.free();

    var t = t_lat;
    var f: usize = cfg.audio_vae.lat_mel_bins;
    var x = try cuda.DeviceBuffer.alloc(d, t * f * 512 * 2);
    errdefer x.free();
    {
        var z_in = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(a_lat_f32));
        defer z_in.free();
        var z_bf = try cuda.DeviceBuffer.alloc(d, t * f * 8 * 2);
        defer z_bf.free();
        try k.audioUnnormF32(stream, z_in.ptr, mean.ptr, std_d.ptr, z_bf.ptr, t, f, 8);
        try runCausalConv2d(gpa, d, stream, k, tf, "audio_vae.decoder.conv_in", z_bf.ptr, x.ptr, t, f, 8, 512);
    }

    try runAudioResBlock(gpa, d, stream, k, tf, "audio_vae.decoder.mid.block_1", &x, t, f, 512, 512);
    try runAudioResBlock(gpa, d, stream, k, tf, "audio_vae.decoder.mid.block_2", &x, t, f, 512, 512);

    var nb: [96]u8 = undefined;
    for (0..3) |bi| try runAudioResBlock(gpa, d, stream, k, tf, fmt(&nb, "audio_vae.decoder.up.2.block.{d}", .{bi}), &x, t, f, 512, 512);
    try runAudioUpsample(gpa, d, stream, k, tf, 2, &x, &t, &f, 512);

    try runAudioResBlock(gpa, d, stream, k, tf, "audio_vae.decoder.up.1.block.0", &x, t, f, 512, 256);
    for (1..3) |bi| try runAudioResBlock(gpa, d, stream, k, tf, fmt(&nb, "audio_vae.decoder.up.1.block.{d}", .{bi}), &x, t, f, 256, 256);
    try runAudioUpsample(gpa, d, stream, k, tf, 1, &x, &t, &f, 256);

    try runAudioResBlock(gpa, d, stream, k, tf, "audio_vae.decoder.up.0.block.0", &x, t, f, 256, 128);
    for (1..3) |bi| try runAudioResBlock(gpa, d, stream, k, tf, fmt(&nb, "audio_vae.decoder.up.0.block.{d}", .{bi}), &x, t, f, 128, 128);

    try k.pixelNormSilu(stream, x.ptr, x.ptr, t * f, 128, cfg.audio_vae.vae_eps, true);
    var spec_bf = try cuda.DeviceBuffer.alloc(d, t * f * 2 * 2);
    defer spec_bf.free();
    try runCausalConv2d(gpa, d, stream, k, tf, "audio_vae.decoder.conv_out", x.ptr, spec_bf.ptr, t, f, 128, 2);
    x.free();

    const target_t = @max(t_lat * cfg.audio_vae.downsample_factor - (cfg.audio_vae.downsample_factor - 1), 1);
    const use_t = @min(t, target_t);
    var mel_dev = try cuda.DeviceBuffer.alloc(d, 128 * target_t * 4);
    errdefer mel_dev.free();
    if (use_t < target_t) try mel_dev.fill8(0, stream.handle);
    try k.audioVaeToVocoderF32(stream, spec_bf.ptr, mel_dev.ptr, use_t, f, 2);
    try stream.synchronize();
    return .{ .mel_dev = mel_dev, .target_t = target_t };
}

fn runAct1dF32(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    pfx: []const u8,
    x: u64,
    out: u64,
    c: usize,
    len: usize,
) !void {
    var b0: [128]u8 = undefined;
    var alpha = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.act.alpha", .{pfx}), &.{c});
    defer alpha.free();
    var beta = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.act.beta", .{pfx}), &.{c});
    defer beta.free();
    var up_f = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.upsample.filter", .{pfx}), &.{ 1, 1, 12 });
    defer up_f.free();
    var dn_f = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.downsample.lowpass.filter", .{pfx}), &.{ 1, 1, 12 });
    defer dn_f.free();

    const l_up = len * 2;
    var tmp_up = try cuda.DeviceBuffer.alloc(d, c * l_up * 4);
    defer tmp_up.free();
    try k.upsample1dF32(stream, x, up_f.ptr, tmp_up.ptr, c, len, l_up, 12, 5, 15, 2.0);
    try k.snakebetaF32(stream, tmp_up.ptr, alpha.ptr, beta.ptr, tmp_up.ptr, c, l_up);
    try k.downsample1dF32(stream, tmp_up.ptr, dn_f.ptr, out, c, l_up, len, 12, 2, 5);
    try stream.synchronize();
}

/// Runs one FP32 BigVGANv2 AMP1 generator (`vocoder.vocoder` or `vocoder.bwe_generator`).
fn runVocoderF32(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    pfx: []const u8,
    mel_in: u64,
    l_in: usize,
    init_ch: usize,
    rates: []const usize,
    up_ks: []const usize,
    apply_clamp: bool,
) !struct { wav: cuda.DeviceBuffer, len: usize } {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var cur_c = init_ch;
    var cur_l = l_in;
    var x = try cuda.DeviceBuffer.alloc(d, cur_c * cur_l * 4);
    errdefer x.free();
    {
        var w = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.conv_pre.weight", .{pfx}), &.{ init_ch, 128, 7 });
        defer w.free();
        var b = try uploadBf16AsF32(gpa, d, tf, fmt(&b1, "{s}.conv_pre.bias", .{pfx}), &.{init_ch});
        defer b.free();
        try k.conv1dF32(stream, mel_in, w.ptr, b.ptr, x.ptr, 128, cur_l, init_ch, cur_l, 7, 1, 3, 1);
        try stream.synchronize();
    }

    const rks = [_]usize{ 3, 7, 11 };
    const dils = [_]usize{ 1, 3, 5 };
    for (rates, up_ks, 0..) |stride, kw, si| {
        const next_c = cur_c / 2;
        const next_l = cur_l * stride;
        const pad = (kw - stride) / 2;
        var up_out = try cuda.DeviceBuffer.alloc(d, next_c * next_l * 4);
        defer up_out.free();
        {
            var uw = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.ups.{d}.weight", .{ pfx, si }), &.{ cur_c, next_c, kw });
            defer uw.free();
            var ub = try uploadBf16AsF32(gpa, d, tf, fmt(&b1, "{s}.ups.{d}.bias", .{ pfx, si }), &.{next_c});
            defer ub.free();
            try k.convTranspose1dF32(stream, x.ptr, uw.ptr, ub.ptr, up_out.ptr, cur_c, cur_l, next_c, next_l, kw, stride, pad);
            try stream.synchronize();
        }
        x.free();

        const n_el = next_c * next_l;
        var acc = try cuda.DeviceBuffer.alloc(d, n_el * 4);
        errdefer acc.free();
        try acc.fill8(0, stream.handle);
        var rx = try cuda.DeviceBuffer.alloc(d, n_el * 4);
        defer rx.free();
        var xt = try cuda.DeviceBuffer.alloc(d, n_el * 4);
        defer xt.free();
        var xt2 = try cuda.DeviceBuffer.alloc(d, n_el * 4);
        defer xt2.free();

        for (rks, 0..) |rk, ji| {
            const rb = si * 3 + ji;
            try rx.copyFrom(0, up_out.ptr, n_el * 4, stream.handle);
            for (dils, 0..) |dil, mi| {
                try runAct1dF32(gpa, d, stream, k, tf, fmt(&b0, "{s}.resblocks.{d}.acts1.{d}", .{ pfx, rb, mi }), rx.ptr, xt.ptr, next_c, next_l);
                {
                    var w1 = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.resblocks.{d}.convs1.{d}.weight", .{ pfx, rb, mi }), &.{ next_c, next_c, rk });
                    defer w1.free();
                    var b_1 = try uploadBf16AsF32(gpa, d, tf, fmt(&b1, "{s}.resblocks.{d}.convs1.{d}.bias", .{ pfx, rb, mi }), &.{next_c});
                    defer b_1.free();
                    try k.conv1dF32(stream, xt.ptr, w1.ptr, b_1.ptr, xt2.ptr, next_c, next_l, next_c, next_l, rk, 1, (rk * dil - dil) / 2, dil);
                    try stream.synchronize();
                }
                try runAct1dF32(gpa, d, stream, k, tf, fmt(&b0, "{s}.resblocks.{d}.acts2.{d}", .{ pfx, rb, mi }), xt2.ptr, xt.ptr, next_c, next_l);
                {
                    var w2 = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.resblocks.{d}.convs2.{d}.weight", .{ pfx, rb, mi }), &.{ next_c, next_c, rk });
                    defer w2.free();
                    var b_2 = try uploadBf16AsF32(gpa, d, tf, fmt(&b1, "{s}.resblocks.{d}.convs2.{d}.bias", .{ pfx, rb, mi }), &.{next_c});
                    defer b_2.free();
                    try k.conv1dF32(stream, xt.ptr, w2.ptr, b_2.ptr, xt2.ptr, next_c, next_l, next_c, next_l, rk, 1, (rk - 1) / 2, 1);
                    try k.addScaleF32(stream, rx.ptr, xt2.ptr, rx.ptr, n_el, 1.0);
                    try stream.synchronize();
                }
            }
            const sc: f32 = if (ji + 1 == rks.len) (1.0 / 3.0) else 1.0;
            try k.addScaleF32(stream, acc.ptr, rx.ptr, acc.ptr, n_el, sc);
            try stream.synchronize();
        }
        x = acc;
        cur_c = next_c;
        cur_l = next_l;
    }

    var post_act = try cuda.DeviceBuffer.alloc(d, cur_c * cur_l * 4);
    defer post_act.free();
    try runAct1dF32(gpa, d, stream, k, tf, fmt(&b0, "{s}.act_post", .{pfx}), x.ptr, post_act.ptr, cur_c, cur_l);
    x.free();

    var wav = try cuda.DeviceBuffer.alloc(d, 2 * cur_l * 4);
    errdefer wav.free();
    var pw = try uploadBf16AsF32(gpa, d, tf, fmt(&b0, "{s}.conv_post.weight", .{pfx}), &.{ 2, cur_c, 7 });
    defer pw.free();
    try k.conv1dF32(stream, post_act.ptr, pw.ptr, 0, wav.ptr, cur_c, cur_l, 2, cur_l, 7, 1, 3, 1);
    if (apply_clamp) try k.clampF32(stream, wav.ptr, 2 * cur_l, -1.0, 1.0);
    try stream.synchronize();
    return .{ .wav = wav, .len = cur_l };
}

/// Decodes audio latent `[t_lat, 8, 16]` F32 via AudioVaeDecoder (BF16) + VocoderWithBWE (FP32) to 48 kHz stereo.
pub fn decodeAudio(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    audio_vae_path: []const u8,
    a_lat_f32: []const f32,
    t_lat: usize,
    capture_mel: bool,
) !DecodedAudio {
    var tf = try ckpt.TensorFile.open(gpa, io, audio_vae_path);
    defer tf.close(io);

    var mel_res = try decodeAudioMel(gpa, d, stream, k, &tf, a_lat_f32, t_lat);
    defer mel_res.mel_dev.free();

    var mel_f32: ?[]f32 = null;
    errdefer if (mel_f32) |m| gpa.free(m);
    if (capture_mel) {
        const m = try gpa.alloc(f32, 128 * mel_res.target_t);
        try mel_res.mel_dev.download(0, std.mem.sliceAsBytes(m));
        mel_f32 = m;
    }

    // 1. Main BigVGANv2 AMP1 vocoder (16 kHz stereo, FP32, clamped to [-1, 1]).
    var low = try runVocoderF32(gpa, d, stream, k, &tf, "vocoder.vocoder", mel_res.mel_dev.ptr, mel_res.target_t, 1536, &.{ 5, 2, 2, 2, 2, 2 }, &.{ 11, 4, 4, 4, 4, 4 }, true);
    defer low.wav.free();

    const l_low = low.len;
    const hop = cfg.audio_vae.bwe_hop;
    const l_pad = ((l_low + hop - 1) / hop) * hop;
    var low_pad = try cuda.DeviceBuffer.alloc(d, 2 * l_pad * 4);
    defer low_pad.free();
    try low_pad.fill8(0, stream.handle);
    try low_pad.copyFrom(0, low.wav.ptr, l_low * 4, stream.handle);
    try low_pad.copyFrom(l_pad * 4, low.wav.ptr + l_low * 4, l_low * 4, stream.handle);

    // 2. Causal MelSTFT on 16 kHz stereo waveform -> [128, t_frames] FP32.
    const t_frames = l_pad / hop;
    var bwe_mel = try cuda.DeviceBuffer.alloc(d, 128 * t_frames * 4);
    defer bwe_mel.free();
    {
        var stft_w = try uploadBf16AsF32(gpa, d, &tf, "vocoder.mel_stft.stft_fn.forward_basis", &.{ 514, 1, 512 });
        defer stft_w.free();
        var mel_b = try uploadBf16AsF32(gpa, d, &tf, "vocoder.mel_stft.mel_basis", &.{ 64, 257 });
        defer mel_b.free();
        var spec = try cuda.DeviceBuffer.alloc(d, 2 * 514 * t_frames * 4);
        defer spec.free();
        try k.conv1dF32(stream, low_pad.ptr, stft_w.ptr, 0, spec.ptr, 1, l_pad, 514, t_frames, 512, hop, 432, 1);
        try k.conv1dF32(stream, low_pad.ptr + l_pad * 4, stft_w.ptr, 0, spec.ptr + 514 * t_frames * 4, 1, l_pad, 514, t_frames, 512, hop, 432, 1);
        try k.melStftPostF32(stream, spec.ptr, spec.ptr + 257 * t_frames * 4, mel_b.ptr, bwe_mel.ptr, 2, 257, 64, t_frames, 514 * t_frames, 1e-5);
        try stream.synchronize();
    }

    // 3. BWE generator (FP32, unclamped residual) + 43-tap 3x Hann-sinc skip -> 48 kHz interleaved stereo PCM.
    var bwe_res = try runVocoderF32(gpa, d, stream, k, &tf, "vocoder.bwe_generator", bwe_mel.ptr, t_frames, 512, &.{ 6, 5, 2, 2, 2 }, &.{ 12, 11, 4, 4, 4 }, false);
    defer bwe_res.wav.free();

    const filt = rope.hannSinc3xFilter();
    var filt_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&filt));
    defer filt_dev.free();
    const l_out_pad = l_pad * cfg.audio_vae.bwe_ratio;
    var pcm_dev = try cuda.DeviceBuffer.alloc(d, l_out_pad * 2 * 4);
    defer pcm_dev.free();
    try k.hannSinc3xAddClampF32(stream, low_pad.ptr, filt_dev.ptr, bwe_res.wav.ptr, pcm_dev.ptr, 2, l_pad, l_out_pad, 43, 7, 42, 3.0);
    try stream.synchronize();

    const out_samples = l_low * cfg.audio_vae.bwe_ratio * 2;
    const pcm_f32 = try gpa.alloc(f32, out_samples);
    errdefer gpa.free(pcm_f32);
    try pcm_dev.download(0, std.mem.sliceAsBytes(pcm_f32));

    return .{
        .sample_rate = cfg.audio_vae.sample_rate_out,
        .channels = 2,
        .pcm_f32 = pcm_f32,
        .mel_f32 = mel_f32,
        .mel_frames = mel_res.target_t,
    };
}
