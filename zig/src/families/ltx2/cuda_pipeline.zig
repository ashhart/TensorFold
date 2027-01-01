//! End-to-end 2-stage CUDA LTX-2.5 audio-video pipeline with phase-level VRAM cleanup and golden verification.
const std = @import("std");
const cuda = @import("cuda");
const tfvideo = @import("tfvideo");
const bf16 = @import("core").bf16_round;

pub const config = @import("config.zig");
pub const checkpoint = @import("checkpoint.zig");
pub const rope = @import("rope.zig");
pub const sampler = @import("sampler.zig");
pub const kernels = @import("cuda_kernels.zig");
pub const residency = @import("cuda_residency.zig");
pub const encoder = @import("cuda_encoder.zig");
pub const dit = @import("cuda_dit.zig");
pub const vae = @import("cuda_vae.zig");
pub const audio = @import("cuda_audio.zig");

pub const RunOptions = struct {
    model_dir: []const u8,
    prompt: []const u8,
    out_path: ?[]const u8 = null,
    dump_raw_dir: ?[]const u8 = null,
    golden_dir: ?[]const u8 = null,
    width: usize = 768,
    height: usize = 512,
    frames: usize = 121,
    fps: f32 = 24.0,
    seed: u64 = 42,
    two_stage: bool = true,
    residency_mode: residency.Mode = .auto,
    vae_mode: vae.VideoVaeMode = .auto,
    device: c_int = 0,
};

pub const StageStats = struct {
    gemma_mode: residency.ResolvedMode,
    dit_mode: residency.ResolvedMode,
    text_s: f64,
    stage1_s: f64,
    upsample_s: f64,
    stage2_s: f64,
    video_vae_s: f64,
    audio_s: f64,
    mux_s: f64,
    total_s: f64,
};

pub const ParityMetric = struct { cos: f64, max_abs: f64, rmse: f64 };

fn nowSeconds(io: std.Io) f64 {
    return @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds)) / 1e9;
}

pub fn compareF32(got: []const f32, ref: []align(1) const f32) ParityMetric {
    const n = @min(got.len, ref.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var mx: f64 = 0;
    var sq: f64 = 0;
    for (0..n) |i| {
        const a: f64 = got[i];
        const b: f64 = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const d = @abs(a - b);
        if (d > mx) mx = d;
        sq += d * d;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0.0) dot / denom else 0.0,
        .max_abs = mx,
        .rmse = if (n > 0) @sqrt(sq / @as(f64, @floatFromInt(n))) else 0.0,
    };
}

fn readOptionalFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(512 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

fn readGoldenF32(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, count: usize) !?[]f32 {
    const raw = (try readOptionalFile(gpa, io, dir, name)) orelse return null;
    defer gpa.free(raw);
    if (raw.len != count * 4) return null;
    const out = try gpa.alloc(f32, count);
    const src: []align(1) const f32 = std.mem.bytesAsSlice(f32, raw);
    for (src, out) |v, *o| o.* = v;
    return out;
}

fn printMetric(tag: []const u8, label: []const u8, m: ParityMetric) void {
    std.debug.print("[{s}] {s}: cos={d:.6} max_abs={d:.6} rmse={d:.6}\n", .{ tag, label, m.cos, m.max_abs, m.rmse });
}

fn checkGoldenF32(gpa: std.mem.Allocator, io: std.Io, gdir: []const u8, tag: []const u8, label: []const u8, file: []const u8, got: []const f32) !void {
    const raw = (try readOptionalFile(gpa, io, gdir, file)) orelse return;
    defer gpa.free(raw);
    if (raw.len != got.len * 4) {
        std.debug.print("[{s}] {s}: size mismatch got={d} ref={d}\n", .{ tag, label, got.len * 4, raw.len });
        return;
    }
    printMetric(tag, label, compareF32(got, std.mem.bytesAsSlice(f32, raw)));
}

/// Compares `[seq, dim]` F32 hidden states over valid non-pad rows (`mask[t] != 0`) only.
fn checkGoldenMaskedF32(gpa: std.mem.Allocator, io: std.Io, gdir: []const u8, label: []const u8, file: []const u8, got: []const f32, mask: []const u8, dim: usize) !void {
    const raw = (try readOptionalFile(gpa, io, gdir, file)) orelse return;
    defer gpa.free(raw);
    if (raw.len != got.len * 4) return;
    const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, raw);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var mx: f64 = 0;
    var sq: f64 = 0;
    var cnt: usize = 0;
    for (mask, 0..) |m, t| {
        if (m == 0) continue;
        const off = t * dim;
        for (0..dim) |d| {
            const a: f64 = got[off + d];
            const b: f64 = ref[off + d];
            dot += a * b;
            na += a * a;
            nb += b * b;
            const diff = @abs(a - b);
            if (diff > mx) mx = diff;
            sq += diff * diff;
            cnt += 1;
        }
    }
    const denom = @sqrt(na) * @sqrt(nb);
    printMetric("GOLDEN", label, .{
        .cos = if (denom > 0.0) dot / denom else 0.0,
        .max_abs = mx,
        .rmse = if (cnt > 0) @sqrt(sq / @as(f64, @floatFromInt(cnt))) else 0.0,
    });
}

fn checkGoldenBf16(gpa: std.mem.Allocator, io: std.Io, gdir: []const u8, label: []const u8, file: []const u8, got: []const u16) !void {
    const raw = (try readOptionalFile(gpa, io, gdir, file)) orelse return;
    defer gpa.free(raw);
    const got_f = try gpa.alloc(f32, got.len);
    defer gpa.free(got_f);
    for (got, got_f) |bits, *o| o.* = bf16.value(bits);
    if (raw.len == got.len * 4) {
        printMetric("GOLDEN", label, compareF32(got_f, std.mem.bytesAsSlice(f32, raw)));
    } else if (raw.len == got.len * 2) {
        const ref_b: []align(1) const u16 = std.mem.bytesAsSlice(u16, raw);
        const ref_f = try gpa.alloc(f32, got.len);
        defer gpa.free(ref_f);
        for (ref_b, ref_f) |bits, *o| o.* = bf16.value(bits);
        printMetric("GOLDEN", label, compareF32(got_f, ref_f));
    }
}

fn writeFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |dp| try std.Io.Dir.cwd().createDirPath(io, dp);
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

/// Encodes interleaved stereo FP32 PCM in `[-1, 1]` as a 16-bit PCM RIFF WAVE file.
pub fn encodeStereoWav16(gpa: std.mem.Allocator, interleaved: []const f32, rate: u32) ![]u8 {
    const channels: u16 = 2;
    const data_len: u32 = @intCast(@min(interleaved.len * 2, 0xFFFFFFF0));
    const out = try gpa.alloc(u8, 44 + data_len);
    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], data_len +% 36, .little);
    @memcpy(out[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], 1, .little);
    std.mem.writeInt(u16, out[22..24], channels, .little);
    std.mem.writeInt(u32, out[24..28], rate, .little);
    std.mem.writeInt(u32, out[28..32], rate * channels * 2, .little);
    std.mem.writeInt(u16, out[32..34], channels * 2, .little);
    std.mem.writeInt(u16, out[34..36], 16, .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], data_len, .little);
    for (interleaved, 0..) |s, i| {
        const v: i16 = @intFromFloat(@round(std.math.clamp(s, -1.0, 1.0) * 32767.0));
        std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], v, .little);
    }
    return out;
}

fn loadOptionalNoise(gpa: std.mem.Allocator, io: std.Io, gdir: ?[]const u8, name: []const u8, dst: []f32, tw: *sampler.Twister) !void {
    if (gdir) |dir| {
        if (try readOptionalFile(gpa, io, dir, name)) |raw| {
            defer gpa.free(raw);
            if (raw.len == dst.len * 4) {
                const src: []align(1) const f32 = std.mem.bytesAsSlice(f32, raw);
                for (src, dst) |v, *o| o.* = v;
                return;
            }
        }
    }
    sampler.fillNormalWith(tw, dst);
}

fn runDistilledStage(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *kernels.Kernels,
    model: *dit.DitModel,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    t_a: usize,
    fps: f32,
    v_ctx: []const u16,
    a_ctx: []const u16,
    sigmas: []const f32,
    v_lat: []f32,
    a_lat: []f32,
    tw: *sampler.Twister,
    gdir: ?[]const u8,
    stage_tag: []const u8,
) !void {
    var ws = try dit.DitWorkspace.init(gpa, d, f_lat, h_lat, w_lat, t_a, fps, v_ctx, a_ctx);
    defer ws.deinit();

    const v_x0 = try gpa.alloc(f32, v_lat.len);
    defer gpa.free(v_x0);
    const a_x0 = try gpa.alloc(f32, a_lat.len);
    defer gpa.free(a_x0);
    const v_n = try gpa.alloc(f32, v_lat.len);
    defer gpa.free(v_n);
    const a_n = try gpa.alloc(f32, a_lat.len);
    defer gpa.free(a_n);

    var fn_buf: [64]u8 = undefined;
    for (0..sigmas.len - 1) |step| {
        const s_now = sigmas[step];
        const s_next = sigmas[step + 1];
        try dit.forwardX0(gpa, model, &ws, stream, k, v_lat, a_lat, s_now, s_now, v_x0, a_x0);
        if (gdir) |dir| {
            const vl = std.fmt.bufPrint(&fn_buf, "{s}_step{d}_v_x0.bin", .{ stage_tag, step }) catch unreachable;
            try checkGoldenF32(gpa, io, dir, "GOLDEN", vl, vl, v_x0);
            const al = std.fmt.bufPrint(&fn_buf, "{s}_step{d}_a_x0.bin", .{ stage_tag, step }) catch unreachable;
            try checkGoldenF32(gpa, io, dir, "GOLDEN", al, al, a_x0);
        }
        if (s_next > 0.0) {
            const vnf = std.fmt.bufPrint(&fn_buf, "{s}_step{d}_v_noise.bin", .{ stage_tag, step }) catch unreachable;
            try loadOptionalNoise(gpa, io, gdir, vnf, v_n, tw);
            const anf = std.fmt.bufPrint(&fn_buf, "{s}_step{d}_a_noise.bin", .{ stage_tag, step }) catch unreachable;
            try loadOptionalNoise(gpa, io, gdir, anf, a_n, tw);
        }
        sampler.ancestralStep(v_lat, v_x0, s_now, s_next, v_n, v_lat);
        sampler.ancestralStep(a_lat, a_x0, s_now, s_next, a_n, a_lat);
    }
}

/// Runs isolated golden verification feeding exact PyTorch golden inputs into Upsampler, ConvVAE, DiffVAE, and Audio.
fn runIsolatedGoldenChecks(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *kernels.Kernels,
    layout: *const checkpoint.Layout,
    shape: config.Shape,
    gdir: []const u8,
    seed: u64,
    two_stage: bool,
) !void {
    const stats_vae = layout.video_vae_diff orelse layout.video_vae_conv.?;
    if (two_stage) {
        if (layout.spatial_upscaler) |up_p| {
            if (try readGoldenF32(gpa, io, gdir, "v_lat_s1.bin", shape.v_tokens_stage1 * 128)) |z_s1| {
                defer gpa.free(z_s1);
                const z_up = try vae.upsampleSpatialLatent(gpa, io, d, stream, k, up_p, stats_vae, z_s1, shape.f_lat, shape.h1_lat, shape.w1_lat);
                defer gpa.free(z_up);
                try checkGoldenF32(gpa, io, gdir, "GOLDEN-ISO", "v_lat_up", "v_lat_up.bin", z_up);
            }
        }
    }
    const dec_h = if (two_stage) shape.h2_lat else shape.h1_lat;
    const dec_w = if (two_stage) shape.w2_lat else shape.w1_lat;
    const v_file = if (two_stage) "v_lat_s2.bin" else "v_lat_s1.bin";
    if (try readGoldenF32(gpa, io, gdir, v_file, shape.f_lat * dec_h * dec_w * 128)) |z_v| {
        defer gpa.free(z_v);
        if (layout.video_vae_conv) |conv_p| {
            var cv = try vae.decodeConvVideo(gpa, io, d, stream, k, conv_p, z_v, shape.f_lat, dec_h, dec_w, true);
            defer cv.deinit(gpa);
            try checkGoldenF32(gpa, io, gdir, "GOLDEN-ISO", "video_conv_rgb", "video_rgb.bin", cv.rgb_f32.?);
        }
        if (layout.video_vae_diff) |diff_p| {
            var dv = try vae.decodeDiffVideo(gpa, io, d, stream, k, diff_p, z_v, shape.f_lat, dec_h, dec_w, seed, true);
            defer dv.deinit(gpa);
            try checkGoldenF32(gpa, io, gdir, "GOLDEN-ISO", "video_diff_rgb", "video_diff_rgb.bin", dv.rgb_f32.?);
        }
    }
    const a_file = if (two_stage) "a_lat_s2.bin" else "a_lat_s1.bin";
    if (try readGoldenF32(gpa, io, gdir, a_file, shape.a_tokens * 128)) |z_a| {
        defer gpa.free(z_a);
        var au = try audio.decodeAudio(gpa, io, d, stream, k, layout.audio_vae, z_a, shape.a_tokens, true);
        defer au.deinit(gpa);
        if (au.mel_f32) |mf| try checkGoldenF32(gpa, io, gdir, "GOLDEN-ISO", "audio_mel", "audio_mel.bin", mf);
        try checkGoldenF32(gpa, io, gdir, "GOLDEN-ISO", "audio_pcm", "audio_pcm.bin", au.pcm_f32);
    }
}

/// Runs the complete 2-stage LTX-2.5 CUDA pipeline with strict phase-level VRAM cleanup between phases.
pub fn runPipeline(gpa: std.mem.Allocator, io: std.Io, opts: RunOptions) !StageStats {
    const t_all0 = nowSeconds(io);
    const shape = try config.Shape.init(opts.width, opts.height, opts.frames, opts.fps, opts.two_stage);
    var layout = try checkpoint.Layout.discover(gpa, io, opts.model_dir);
    defer layout.deinit();
    try layout.requireDistilled();

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, opts.device);
    defer {
        ctx.synchronize() catch {};
        ctx.deinit();
    }
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var k = try kernels.Kernels.load(gpa, &driver);
    defer k.unload();

    // Phase 1: Gemma 4 12B text encoder + FeatureExtractorV2 + dual 1D Connectors -> unload all Phase 1 VRAM.
    const t_te0 = nowSeconds(io);
    var tokens = try encoder.tokenizePrompt(gpa, io, layout.text_encoder, opts.prompt);
    if (opts.golden_dir) |gdir| {
        if (try readOptionalFile(gpa, io, gdir, "prompt_ids.bin")) |raw| {
            defer gpa.free(raw);
            if (raw.len == tokens.ids.len * 4) {
                for (std.mem.bytesAsSlice(u32, raw), &tokens.ids) |v, *o| o.* = v;
            }
        }
        if (try readOptionalFile(gpa, io, gdir, "prompt_mask.bin")) |raw| {
            defer gpa.free(raw);
            if (raw.len == tokens.mask.len) @memcpy(&tokens.mask, raw);
        }
    }

    var dbg: encoder.GemmaDebug = .{};
    const want_dbg = opts.golden_dir != null;
    if (want_dbg) {
        dbg.h0 = try gpa.alloc(f32, config.gemma4.max_tokens * config.gemma4.hidden);
        dbg.h1 = try gpa.alloc(f32, config.gemma4.max_tokens * config.gemma4.hidden);
        dbg.h6 = try gpa.alloc(f32, config.gemma4.max_tokens * config.gemma4.hidden);
        dbg.h48 = try gpa.alloc(f32, config.gemma4.max_tokens * config.gemma4.hidden);
        dbg.v_feats = try gpa.alloc(f32, config.gemma4.max_tokens * config.dit.v_dim);
        dbg.a_feats = try gpa.alloc(f32, config.gemma4.max_tokens * config.dit.a_dim);
    }
    defer {
        if (dbg.h0) |b| gpa.free(b);
        if (dbg.h1) |b| gpa.free(b);
        if (dbg.h6) |b| gpa.free(b);
        if (dbg.h48) |b| gpa.free(b);
        if (dbg.v_feats) |b| gpa.free(b);
        if (dbg.a_feats) |b| gpa.free(b);
    }

    var emb = try encoder.encodeTokens(gpa, io, &driver, &ctx, stream, &k, opts.residency_mode, layout.text_encoder, layout.transformer, &tokens, if (want_dbg) &dbg else null);
    defer emb.deinit(gpa);
    const text_s = nowSeconds(io) - t_te0;

    if (opts.golden_dir) |gdir| {
        const g_dim = config.gemma4.hidden;
        try checkGoldenMaskedF32(gpa, io, gdir, "gemma_h0", "gemma_h0.bin", dbg.h0.?, &tokens.mask, g_dim);
        try checkGoldenMaskedF32(gpa, io, gdir, "gemma_h1", "gemma_h1.bin", dbg.h1.?, &tokens.mask, g_dim);
        try checkGoldenMaskedF32(gpa, io, gdir, "gemma_h6", "gemma_h6.bin", dbg.h6.?, &tokens.mask, g_dim);
        try checkGoldenMaskedF32(gpa, io, gdir, "gemma_h48", "gemma_h48.bin", dbg.h48.?, &tokens.mask, g_dim);
        try checkGoldenF32(gpa, io, gdir, "GOLDEN", "v_feats", "v_feats.bin", dbg.v_feats.?);
        try checkGoldenF32(gpa, io, gdir, "GOLDEN", "a_feats", "a_feats.bin", dbg.a_feats.?);
        try checkGoldenBf16(gpa, io, gdir, "v_ctx", "v_ctx.bin", emb.v_ctx);
        try checkGoldenBf16(gpa, io, gdir, "a_ctx", "a_ctx.bin", emb.a_ctx);
    }

    // Phase 2: Dual-Stream DiT (loaded once across Stage 1 -> SpatialUpsampler -> Stage 2) -> unload DiT VRAM.
    const t_s1 = nowSeconds(io);
    var tw = sampler.Twister.init(opts.seed);
    var v_lat = try gpa.alloc(f32, shape.v_tokens_stage1 * config.dit.v_in_ch);
    defer gpa.free(v_lat);
    const a_lat = try gpa.alloc(f32, shape.a_tokens * config.dit.a_in_ch);
    defer gpa.free(a_lat);
    try loadOptionalNoise(gpa, io, opts.golden_dir, "v_noise_s1.bin", v_lat, &tw);
    try loadOptionalNoise(gpa, io, opts.golden_dir, "a_noise_s1.bin", a_lat, &tw);

    var dit_mode: residency.ResolvedMode = .streamed;
    var stage1_s: f64 = 0;
    var upsample_s: f64 = 0;
    var stage2_s: f64 = 0;
    const stats_vae_path = layout.video_vae_diff orelse layout.video_vae_conv.?;
    {
        var model = try dit.DitModel.load(gpa, io, &driver, &ctx, opts.residency_mode, layout.transformer);
        defer model.deinit();
        dit_mode = model.bank.mode;

        try runDistilledStage(gpa, io, &driver, stream, &k, &model, shape.f_lat, shape.h1_lat, shape.w1_lat, shape.a_tokens, opts.fps, emb.v_ctx, emb.a_ctx, &config.distilled_stage1_sigmas, v_lat, a_lat, &tw, opts.golden_dir, "s1");
        stage1_s = nowSeconds(io) - t_s1;
        if (opts.golden_dir) |gdir| {
            try checkGoldenF32(gpa, io, gdir, "GOLDEN", "v_lat_s1", "v_lat_s1.bin", v_lat);
            try checkGoldenF32(gpa, io, gdir, "GOLDEN", "a_lat_s1", "a_lat_s1.bin", a_lat);
        }

        if (opts.two_stage) {
            const t_up0 = nowSeconds(io);
            const up_path = try layout.requireSpatialUpscaler();
            const v_up = try vae.upsampleSpatialLatent(gpa, io, &driver, stream, &k, up_path, stats_vae_path, v_lat, shape.f_lat, shape.h1_lat, shape.w1_lat);
            gpa.free(v_lat);
            v_lat = v_up;
            upsample_s = nowSeconds(io) - t_up0;
            if (opts.golden_dir) |gdir| try checkGoldenF32(gpa, io, gdir, "GOLDEN", "v_lat_up", "v_lat_up.bin", v_lat);

            const t_s2 = nowSeconds(io);
            const sigma0 = config.distilled_stage2_sigmas[0];
            const v_n2 = try gpa.alloc(f32, v_lat.len);
            defer gpa.free(v_n2);
            const a_n2 = try gpa.alloc(f32, a_lat.len);
            defer gpa.free(a_n2);
            try loadOptionalNoise(gpa, io, opts.golden_dir, "v_noise_s2.bin", v_n2, &tw);
            try loadOptionalNoise(gpa, io, opts.golden_dir, "a_noise_s2.bin", a_n2, &tw);
            for (v_lat, v_n2) |*x, n| x.* = (1.0 - sigma0) * x.* + sigma0 * n;
            for (a_lat, a_n2) |*x, n| x.* = (1.0 - sigma0) * x.* + sigma0 * n;

            try runDistilledStage(gpa, io, &driver, stream, &k, &model, shape.f_lat, shape.h2_lat, shape.w2_lat, shape.a_tokens, opts.fps, emb.v_ctx, emb.a_ctx, &config.distilled_stage2_sigmas, v_lat, a_lat, &tw, opts.golden_dir, "s2");
            stage2_s = nowSeconds(io) - t_s2;
            if (opts.golden_dir) |gdir| {
                try checkGoldenF32(gpa, io, gdir, "GOLDEN", "v_lat_s2", "v_lat_s2.bin", v_lat);
                try checkGoldenF32(gpa, io, gdir, "GOLDEN", "a_lat_s2", "a_lat_s2.bin", a_lat);
            }
        }
    }

    // Phase 5A: Video VAE decode -> unload Video VAE VRAM.
    const t_v0 = nowSeconds(io);
    const use_diff = switch (opts.vae_mode) {
        .diff => true,
        .conv => false,
        .auto => layout.video_vae_diff != null,
    };
    const dec_h = if (opts.two_stage) shape.h2_lat else shape.h1_lat;
    const dec_w = if (opts.two_stage) shape.w2_lat else shape.w1_lat;
    var vid = if (use_diff)
        try vae.decodeDiffVideo(gpa, io, &driver, stream, &k, layout.video_vae_diff orelse return error.MissingVideoVae, v_lat, shape.f_lat, dec_h, dec_w, opts.seed, opts.golden_dir != null)
    else
        try vae.decodeConvVideo(gpa, io, &driver, stream, &k, layout.video_vae_conv orelse return error.MissingVideoVae, v_lat, shape.f_lat, dec_h, dec_w, opts.golden_dir != null);
    defer vid.deinit(gpa);
    const video_vae_s = nowSeconds(io) - t_v0;
    if (opts.golden_dir) |gdir| if (vid.rgb_f32) |rf| {
        const gf = if (use_diff) "video_diff_rgb.bin" else "video_rgb.bin";
        try checkGoldenF32(gpa, io, gdir, "GOLDEN", if (use_diff) "video_diff_rgb" else "video_rgb", gf, rf);
    };

    // Phase 5B: Audio VAE (BF16) + VocoderWithBWE (FP32) -> 48 kHz stereo PCM.
    const t_a0 = nowSeconds(io);
    var aud = try audio.decodeAudio(gpa, io, &driver, stream, &k, layout.audio_vae, a_lat, shape.a_tokens, opts.golden_dir != null);
    defer aud.deinit(gpa);
    const audio_s = nowSeconds(io) - t_a0;
    if (opts.golden_dir) |gdir| {
        if (aud.mel_f32) |mf| try checkGoldenF32(gpa, io, gdir, "GOLDEN", "audio_mel", "audio_mel.bin", mf);
        try checkGoldenF32(gpa, io, gdir, "GOLDEN", "audio_pcm", "audio_pcm.bin", aud.pcm_f32);
        try runIsolatedGoldenChecks(gpa, io, &driver, stream, &k, &layout, shape, gdir, opts.seed, opts.two_stage);
    }

    // Output: MP4 via libtfvideo AV muxer and/or raw RGB24 + 48 kHz stereo WAV dump.
    const t_m0 = nowSeconds(io);
    if (opts.dump_raw_dir) |rdir| {
        const rgb_path = try std.fs.path.join(gpa, &.{ rdir, "frames.rgb" });
        defer gpa.free(rgb_path);
        try writeFile(io, rgb_path, vid.rgb_u8);
        const wav_bytes = try encodeStereoWav16(gpa, aud.pcm_f32, aud.sample_rate);
        defer gpa.free(wav_bytes);
        const wav_path = try std.fs.path.join(gpa, &.{ rdir, "audio.wav" });
        defer gpa.free(wav_path);
        try writeFile(io, wav_path, wav_bytes);
    }
    if (opts.out_path) |out_p| {
        var enc = try tfvideo.Encoder.openWithAudio(.{
            .width = @intCast(vid.width),
            .height = @intCast(vid.height),
            .fps_num = @intFromFloat(@round(opts.fps)),
            .fps_den = 1,
            .container = .mp4,
        }, .{ .sample_rate = aud.sample_rate, .channels = aud.channels });
        defer enc.deinit();
        const frame_bytes = vid.width * vid.height * 3;
        for (0..vid.frames) |fi| try enc.writeRgb24Frame(vid.rgb_u8[fi * frame_bytes ..][0..frame_bytes]);
        try enc.writeAudioF32(aud.pcm_f32);
        const mp4 = try enc.finish();
        defer enc.freeOutput(mp4);
        try writeFile(io, out_p, mp4);
    }
    return .{
        .gemma_mode = emb.gemma_mode,
        .dit_mode = dit_mode,
        .text_s = text_s,
        .stage1_s = stage1_s,
        .upsample_s = upsample_s,
        .stage2_s = stage2_s,
        .video_vae_s = video_vae_s,
        .audio_s = audio_s,
        .mux_s = nowSeconds(io) - t_m0,
        .total_s = nowSeconds(io) - t_all0,
    };
}

/// Verifies bit-identical single-step DiT output between `.resident` and `.streamed` residency modes.
pub fn verifyResidencyParity(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, device: c_int) !void {
    var layout = try checkpoint.Layout.discover(gpa, io, model_dir);
    defer layout.deinit();
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, device);
    defer {
        ctx.synchronize() catch {};
        ctx.deinit();
    }
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var k = try kernels.Kernels.load(gpa, &driver);
    defer k.unload();

    const v_lat = try gpa.alloc(f32, 18 * config.dit.v_in_ch);
    defer gpa.free(v_lat);
    const a_lat = try gpa.alloc(f32, 9 * config.dit.a_in_ch);
    defer gpa.free(a_lat);
    sampler.fillNormal(1234, v_lat);
    sampler.fillNormal(5678, a_lat);

    const v_ctx = try gpa.alloc(u16, config.gemma4.max_tokens * config.dit.v_dim);
    defer gpa.free(v_ctx);
    const a_ctx = try gpa.alloc(u16, config.gemma4.max_tokens * config.dit.a_dim);
    defer gpa.free(a_ctx);
    for (v_ctx, 0..) |*o, i| o.* = bf16.bits(@as(f32, @floatFromInt(i % 17)) * 0.01);
    for (a_ctx, 0..) |*o, i| o.* = bf16.bits(@as(f32, @floatFromInt(i % 13)) * 0.01);

    const v_res = try gpa.alloc(f32, v_lat.len);
    defer gpa.free(v_res);
    const a_res = try gpa.alloc(f32, a_lat.len);
    defer gpa.free(a_res);
    {
        var m = try dit.DitModel.load(gpa, io, &driver, &ctx, .resident, layout.transformer);
        defer m.deinit();
        var ws = try dit.DitWorkspace.init(gpa, &driver, 2, 3, 3, 9, 24.0, v_ctx, a_ctx);
        defer ws.deinit();
        try dit.forwardX0(gpa, &m, &ws, stream, &k, v_lat, a_lat, 1.0, 1.0, v_res, a_res);
    }

    const v_str = try gpa.alloc(f32, v_lat.len);
    defer gpa.free(v_str);
    const a_str = try gpa.alloc(f32, a_lat.len);
    defer gpa.free(a_str);
    {
        var m = try dit.DitModel.load(gpa, io, &driver, &ctx, .streamed, layout.transformer);
        defer m.deinit();
        var ws = try dit.DitWorkspace.init(gpa, &driver, 2, 3, 3, 9, 24.0, v_ctx, a_ctx);
        defer ws.deinit();
        try dit.forwardX0(gpa, &m, &ws, stream, &k, v_lat, a_lat, 1.0, 1.0, v_str, a_str);
    }

    const vm = compareF32(v_res, v_str);
    const am = compareF32(a_res, a_str);
    std.debug.print("[RESIDENCY PARITY] video max_abs={e:.3} cos={d:.9} | audio max_abs={e:.3} cos={d:.9}\n", .{ vm.max_abs, vm.cos, am.max_abs, am.cos });
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(v_res), std.mem.sliceAsBytes(v_str)) or
        !std.mem.eql(u8, std.mem.sliceAsBytes(a_res), std.mem.sliceAsBytes(a_str)))
    {
        return error.ResidencyParityMismatch;
    }
}
