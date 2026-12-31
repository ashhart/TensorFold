//! End-to-end Metal LTX-2.5 two-stage distilled audio-video generation pipeline and metrics.
const std = @import("std");
const mtl = @import("metal");
const bf16 = @import("core").bf16_round;
const tfvideo = @import("engine_api").tfvideo;
pub const cfg = @import("config.zig");
pub const ckpt = @import("checkpoint.zig");
pub const rope = @import("rope.zig");
pub const sampler = @import("sampler.zig");
pub const mk = @import("metal_kernels.zig");
pub const enc = @import("metal_encoder.zig");
pub const dit = @import("metal_dit.zig");
pub const vae = @import("metal_vae.zig");
pub const vae_diff = @import("metal_vae_diff.zig");
pub const audio = @import("metal_audio.zig");
const Ref = mk.Ref;

pub const GenerateOptions = struct {
    model_dir: []const u8,
    prompt: []const u8,
    width: usize = 256,
    height: usize = 256,
    frames: usize = 9,
    fps: f32 = 24.0,
    seed: u64 = 42,
    two_stage: bool = true,
    use_diff_vae: bool = false,
    out_mp4: []const u8,
    out_wav: ?[]const u8 = null,
};

pub const Timings = struct {
    gemma_ms: f64 = 0,
    dit_load_ms: f64 = 0,
    conn_ms: f64 = 0,
    s1_ms: f64 = 0,
    upsample_ms: f64 = 0,
    s2_ms: f64 = 0,
    video_vae_ms: f64 = 0,
    audio_vae_ms: f64 = 0,
    mux_ms: f64 = 0,
    total_ms: f64 = 0,
};

pub const Metrics = struct {
    cosine: f64,
    max_abs: f64,
    mean_abs: f64,
};

pub fn nowMs(io: std.Io) f64 {
    const ts = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(ts.nanoseconds)) / 1e6;
}

/// Computes cosine similarity, max absolute error, and mean absolute error over equal-length F32 slices.
pub fn compareF32(got: []const f32, ref: []const f32) Metrics {
    std.debug.assert(got.len == ref.len);
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nr: f64 = 0;
    var max_abs: f64 = 0;
    var sum_abs: f64 = 0;
    for (got, ref) |g, r| {
        const gf: f64 = g;
        const rf: f64 = r;
        dot += gf * rf;
        ng += gf * gf;
        nr += rf * rf;
        const d = @abs(gf - rf);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    const denom = @sqrt(ng) * @sqrt(nr);
    return .{
        .cosine = if (denom > 0) dot / denom else 0,
        .max_abs = max_abs,
        .mean_abs = if (got.len > 0) sum_abs / @as(f64, @floatFromInt(got.len)) else 0,
    };
}

/// Transposes PyTorch `[C, F, H, W]` F32 volume into channels-last `[F, H, W, C]`.
pub fn cfhwToFhwc(src: []const f32, dst: []f32, c: usize, f: usize, h: usize, w: usize) void {
    const sp = f * h * w;
    for (0..sp) |s| {
        for (0..c) |ci| dst[s * c + ci] = src[ci * sp + s];
    }
}

/// Transposes channels-last `[F, H, W, C]` BF16 volume into PyTorch `[C, F, H, W]` F32.
pub fn fhwcBf16ToCfhwF32(src: []const u16, dst: []f32, c: usize, f: usize, h: usize, w: usize) void {
    const sp = f * h * w;
    for (0..sp) |s| {
        for (0..c) |ci| dst[ci * sp + s] = bf16.value(src[s * c + ci]);
    }
}

/// Transposes PyTorch audio latent `[C=8, T, F=16]` F32 into `[T, 8, 16]` token layout.
pub fn ctfToTcf(src: []const f32, dst: []f32, c: usize, t: usize, f: usize) void {
    for (0..t) |ti| {
        for (0..c) |ci| {
            for (0..f) |fi| dst[(ti * c + ci) * f + fi] = src[(ci * t + ti) * f + fi];
        }
    }
}

/// Writes an IEEE float32 stereo 48 kHz WAV file from interleaved `[frames * 2]` samples.
pub fn writeWavF32(io: std.Io, path: []const u8, interleaved: []const f32, sample_rate: u32, channels: u16) !void {
    const data_bytes: u32 = @intCast(interleaved.len * 4);
    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], 36 + data_bytes, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], 3, .little);
    std.mem.writeInt(u16, hdr[22..24], channels, .little);
    std.mem.writeInt(u32, hdr[24..28], sample_rate, .little);
    std.mem.writeInt(u32, hdr[28..32], sample_rate * channels * 4, .little);
    std.mem.writeInt(u16, hdr[32..34], channels * 4, .little);
    std.mem.writeInt(u16, hdr[34..36], 32, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, &hdr);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(interleaved));
}

fn runDenoiseLoop(
    a: std.mem.Allocator,
    model: *const dit.DitModel,
    ws: *const dit.DitWorkspace,
    q: mtl.Queue,
    k: *const mk.Kernels,
    v_lat: []f32,
    a_lat: []f32,
    v_ctx: mtl.Buffer,
    a_ctx: mtl.Buffer,
    sigmas: []const f32,
    step_seed: u64,
) !void {
    const v_x0 = try a.alloc(f32, v_lat.len);
    defer a.free(v_x0);
    const a_x0 = try a.alloc(f32, a_lat.len);
    defer a.free(a_x0);
    const v_noise = try a.alloc(f32, v_lat.len);
    defer a.free(v_noise);
    const a_noise = try a.alloc(f32, a_lat.len);
    defer a.free(a_noise);

    var tw = sampler.Twister.init(step_seed);
    for (0..sigmas.len - 1) |step| {
        const sig = sigmas[step];
        const sig_next = sigmas[step + 1];
        try dit.forwardX0(model, ws, q, k, v_lat, a_lat, v_ctx, a_ctx, sig, sig, v_x0, a_x0);
        if (sig_next > 0.0) {
            sampler.fillNormalWith(&tw, v_noise);
            sampler.fillNormalWith(&tw, a_noise);
            sampler.ancestralStep(v_lat, v_x0, sig, sig_next, v_noise, v_lat);
            sampler.ancestralStep(a_lat, a_x0, sig, sig_next, a_noise, a_lat);
        } else {
            @memcpy(v_lat, v_x0);
            @memcpy(a_lat, a_x0);
        }
    }
}

/// Runs full end-to-end LTX-2.5 Metal generation and writes an MP4 with 48 kHz stereo AAC audio.
pub fn generate(a: std.mem.Allocator, io: std.Io, opts: GenerateOptions) !Timings {
    var tm: Timings = .{};
    const t_all = nowMs(io);

    const shape = try cfg.Shape.init(opts.width, opts.height, opts.frames, opts.fps, opts.two_stage);
    var layout = try ckpt.Layout.discover(a, io, opts.model_dir);
    defer layout.deinit();

    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var kernels = try mk.Kernels.load(a, dev);
    defer kernels.deinit();

    // Stage 1: Tokenize + Gemma 4 12B + FeatureExtractorV2.
    const t0 = nowMs(io);
    const prompt_toks = try enc.tokenizePrompt(a, io, layout.text_encoder, opts.prompt);
    var feats = try enc.runGemma4AndExtract(a, dev, q, &kernels, layout.text_encoder, &prompt_toks.ids, &prompt_toks.mask, null);
    defer feats.deinit();
    tm.gemma_ms = nowMs(io) - t0;

    // Stage 2: Load DiT, run connectors, denoise Stage 1, optional Spatial Upsampler + Stage 2.
    const v_final = try a.alloc(f32, shape.v_tokens * cfg.dit.v_in_ch);
    defer a.free(v_final);
    const a_final = try a.alloc(f32, shape.a_tokens * cfg.dit.a_in_ch);
    defer a.free(a_final);

    {
        const td0 = nowMs(io);
        var model = try dit.DitModel.load(a, dev, layout.transformer);
        defer model.deinit();
        tm.dit_load_ms = nowMs(io) - td0;

        const tc0 = nowMs(io);
        var ctx = try model.runConnectors(dev, q, &kernels, feats.v_feats, feats.a_feats, &prompt_toks.mask);
        defer ctx.deinit();
        tm.conn_ms = nowMs(io) - tc0;

        const v_s1 = try a.alloc(f32, shape.v_tokens_stage1 * cfg.dit.v_in_ch);
        defer a.free(v_s1);
        var init_tw = sampler.Twister.init(opts.seed);
        sampler.fillNormalWith(&init_tw, v_s1);
        sampler.fillNormalWith(&init_tw, a_final);

        const ts1 = nowMs(io);
        var ws1 = try dit.DitWorkspace.init(a, dev, shape.f_lat, shape.h1_lat, shape.w1_lat, shape.t_audio, opts.fps);
        defer ws1.deinit();
        try runDenoiseLoop(a, &model, &ws1, q, &kernels, v_s1, a_final, ctx.v_ctx, ctx.a_ctx, &cfg.distilled_stage1_sigmas, opts.seed + 10000);
        tm.s1_ms = nowMs(io) - ts1;

        if (opts.two_stage) {
            const up_path = try layout.requireSpatialUpscaler();
            const v_vae_path = layout.video_vae_conv orelse layout.video_vae_diff.?;
            const tup = nowMs(io);
            var up = try vae.SpatialUpsampler.load(a, io, dev, up_path, v_vae_path);
            defer up.deinit();
            const s1_buf = try mk.uploadSlice(dev, f32, v_s1);
            defer s1_buf.deinit();
            const up_buf = try up.run(dev, q, &kernels, .{ .buf = s1_buf }, shape.f_lat, shape.h1_lat, shape.w1_lat, true);
            defer up_buf.deinit();
            const up_bf = (Ref{ .buf = up_buf }).constSlice(u16, v_final.len);
            for (up_bf, v_final) |h, *d| d.* = bf16.value(h);
            tm.upsample_ms = nowMs(io) - tup;

            // Renoise Stage 2 latents at sigma0 = 0.909375 and run 3 Stage-2 steps.
            const nv2 = try a.alloc(f32, v_final.len);
            defer a.free(nv2);
            const na2 = try a.alloc(f32, a_final.len);
            defer a.free(na2);
            var s2_tw = sampler.Twister.init(opts.seed + 1);
            sampler.fillNormalWith(&s2_tw, nv2);
            sampler.fillNormalWith(&s2_tw, na2);
            const s0 = cfg.distilled_stage2_sigmas[0];
            for (v_final, nv2) |*x, n| x.* = (1.0 - s0) * x.* + s0 * n;
            for (a_final, na2) |*x, n| x.* = (1.0 - s0) * x.* + s0 * n;

            const ts2 = nowMs(io);
            var ws2 = try dit.DitWorkspace.init(a, dev, shape.f_lat, shape.h2_lat, shape.w2_lat, shape.t_audio, opts.fps);
            defer ws2.deinit();
            try runDenoiseLoop(a, &model, &ws2, q, &kernels, v_final, a_final, ctx.v_ctx, ctx.a_ctx, &cfg.distilled_stage2_sigmas, opts.seed + 20000);
            tm.s2_ms = nowMs(io) - ts2;
        } else {
            @memcpy(v_final, v_s1);
        }
    }

    // Stage 3: Video VAE decode (Conv or Diff).
    const tv0 = nowMs(io);
    var video = blk: {
        if (opts.use_diff_vae and layout.video_vae_diff != null) {
            var ddec = try vae_diff.DiffVideoDecoder.load(a, dev, layout.video_vae_diff.?);
            defer ddec.deinit();
            break :blk try ddec.decode(a, dev, q, &kernels, v_final, shape.f_lat, shape.h2_lat, shape.w2_lat, opts.seed, false);
        } else {
            const cpath = layout.video_vae_conv orelse return error.MissingVideoVae;
            var cdec = try vae.ConvVideoDecoder.load(a, io, dev, cpath);
            defer cdec.deinit();
            const vf_buf = try mk.uploadSlice(dev, f32, v_final);
            defer vf_buf.deinit();
            break :blk try cdec.decode(a, dev, q, &kernels, .{ .buf = vf_buf }, shape.f_lat, shape.h2_lat, shape.w2_lat, true, false);
        }
    };
    defer video.deinit(a);
    tm.video_vae_ms = nowMs(io) - tv0;

    // Stage 4: Audio VAE + 48 kHz stereo VocoderWithBWE.
    const ta0 = nowMs(io);
    var aeng = try audio.AudioEngine.load(a, io, dev, layout.audio_vae);
    defer aeng.deinit();
    const af_buf = try mk.uploadSlice(dev, f32, a_final);
    defer af_buf.deinit();
    var aud = try aeng.decode(a, dev, q, &kernels, .{ .buf = af_buf }, shape.t_audio, true, false);
    defer aud.deinit(a);
    tm.audio_vae_ms = nowMs(io) - ta0;

    if (opts.out_wav) |wp| try writeWavF32(io, wp, aud.pcm_48k_interleaved, cfg.audio_vae.sample_rate_out, 2);

    // Stage 5: Mux MP4 with synchronized 48 kHz stereo AAC via libtfvideo.
    const tmux0 = nowMs(io);
    const fps_num: u32 = @intFromFloat(@round(opts.fps));
    var venc = try tfvideo.Encoder.openWithAudio(.{
        .width = @intCast(video.width),
        .height = @intCast(video.height),
        .fps_num = fps_num,
        .fps_den = 1,
        .container = .mp4,
        .quality = 85,
    }, .{
        .sample_rate = cfg.audio_vae.sample_rate_out,
        .channels = 2,
        .bitrate = 192000,
    });
    defer venc.deinit();
    const frame_bytes = video.width * video.height * 3;
    for (0..video.frames) |fi| {
        try venc.writeRgb24Frame(video.rgb8[fi * frame_bytes ..][0..frame_bytes]);
    }
    try venc.writeAudioF32(aud.pcm_48k_interleaved);
    const mp4 = try venc.finish();
    defer venc.freeOutput(mp4);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = opts.out_mp4, .data = mp4 });
    tm.mux_ms = nowMs(io) - tmux0;
    tm.total_ms = nowMs(io) - t_all;
    return tm;
}
