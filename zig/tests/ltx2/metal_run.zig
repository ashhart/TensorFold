//! Standalone Metal CLI for LTX-2.5 golden parity verification and end-to-end MP4+audio generation.
const std = @import("std");
const mtl = @import("metal");
const bf16 = @import("core").bf16_round;
const pipe = @import("ltx2_metal");
const mk = pipe.mk;
const Ref = mk.Ref;

fn readBin(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, comptime T: type, count: usize) ![]T {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20));
    defer a.free(raw);
    if (raw.len != count * @sizeOf(T)) return error.BadGoldenSize;
    const out = try a.alloc(T, count);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

fn uploadF32AsBf16(a: std.mem.Allocator, io: std.Io, dev: mtl.Device, dir: []const u8, name: []const u8, count: usize) !mtl.Buffer {
    const src = try readBin(a, io, dir, name, f32, count);
    defer a.free(src);
    const tmp = try a.alloc(u16, count);
    defer a.free(tmp);
    for (src, tmp) |v, *d| d.* = bf16.bits(v);
    return mk.uploadSlice(dev, u16, tmp);
}

fn bf16ToF32(a: std.mem.Allocator, buf: mtl.Buffer, count: usize) ![]f32 {
    const out = try a.alloc(f32, count);
    for ((Ref{ .buf = buf }).constSlice(u16, count), out) |h, *d| d.* = bf16.value(h);
    return out;
}

fn report(label: []const u8, m: pipe.Metrics, min_cos: f64, ms: f64, ok: *bool) void {
    const pass = m.cosine >= min_cos;
    if (!pass) ok.* = false;
    std.debug.print(
        "  {s:<22} cos={d:.6} max_abs={d:.6} mean_abs={d:.6} time={d:.1}ms [{s}]\n",
        .{ label, m.cosine, m.max_abs, m.mean_abs, ms, if (pass) "PASS" else "FAIL" },
    );
}

fn hasStage(stage: []const u8, name: []const u8) bool {
    return std.mem.eql(u8, stage, "all") or std.mem.eql(u8, stage, name);
}

fn runGolden(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, gdir: []const u8, stage: []const u8) !u8 {
    var layout = try pipe.ckpt.Layout.discover(a, io, model_dir);
    defer layout.deinit();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var kernels = try mk.Kernels.load(a, dev);
    defer kernels.deinit();

    var all_ok = true;
    const ids_i32 = try readBin(a, io, gdir, "prompt_ids.i32", i32, 1024);
    defer a.free(ids_i32);
    const mask_u8 = try readBin(a, io, gdir, "prompt_mask.u8", u8, 1024);
    defer a.free(mask_u8);
    var ids_u32: [1024]u32 = undefined;
    for (ids_i32, 0..) |v, i| ids_u32[i] = @intCast(v);

    var g_v_feats: ?mtl.Buffer = null;
    var g_a_feats: ?mtl.Buffer = null;
    defer if (g_v_feats) |b| b.deinit();
    defer if (g_a_feats) |b| b.deinit();

    if (hasStage(stage, "gemma")) {
        std.debug.print("[golden] Gemma 4 12B + FeatureExtractorV2\n", .{});
        const toks = try pipe.enc.tokenizePrompt(a, io, layout.text_encoder, "A golden retriever running on a sunny beach with waves crashing");
        var tok_match: usize = 0;
        for (0..1024) |i| if (toks.ids[i] == ids_u32[i] and toks.mask[i] == mask_u8[i]) {
            tok_match += 1;
        };
        std.debug.print("  tokenizer exact_match={d}/1024 valid={d}\n", .{ tok_match, toks.valid_count });
        if (tok_match != 1024) all_ok = false;

        const h0 = try a.alloc(f32, 1024 * 3840);
        defer a.free(h0);
        const h1 = try a.alloc(f32, 1024 * 3840);
        defer a.free(h1);
        const h6 = try a.alloc(f32, 1024 * 3840);
        defer a.free(h6);
        const h48 = try a.alloc(f32, 1024 * 3840);
        defer a.free(h48);
        var dbg: pipe.enc.GemmaDebug = .{ .h0 = h0, .h1 = h1, .h6 = h6, .h48 = h48 };

        const t0 = pipe.nowMs(io);
        const feats = try pipe.enc.runGemma4AndExtract(a, dev, q, &kernels, layout.text_encoder, &ids_u32, mask_u8, &dbg);
        const dt = pipe.nowMs(io) - t0;
        g_v_feats = feats.v_feats;
        g_a_feats = feats.a_feats;

        var vs: usize = 0;
        while (vs < 1024 and mask_u8[vs] == 0) : (vs += 1) {}
        inline for (.{ .{ "gemma4_h0.f32", h0 }, .{ "gemma4_h1.f32", h1 }, .{ "gemma4_h6.f32", h6 }, .{ "gemma4_h48.f32", h48 } }) |p| {
            const ref = try readBin(a, io, gdir, p[0], f32, 1024 * 3840);
            defer a.free(ref);
            report(p[0], pipe.compareF32(p[1][vs * 3840 ..], ref[vs * 3840 ..]), 0.999, dt, &all_ok);
        }
        const vf = try bf16ToF32(a, feats.v_feats, 1024 * 4096);
        defer a.free(vf);
        const af = try bf16ToF32(a, feats.a_feats, 1024 * 2048);
        defer a.free(af);
        const vref = try readBin(a, io, gdir, "gemma4_v_feats.f32", f32, 1024 * 4096);
        defer a.free(vref);
        const aref = try readBin(a, io, gdir, "gemma4_a_feats.f32", f32, 1024 * 2048);
        defer a.free(aref);
        report("gemma4_v_feats", pipe.compareF32(vf, vref), 0.999, dt, &all_ok);
        report("gemma4_a_feats", pipe.compareF32(af, aref), 0.999, dt, &all_ok);
    }

    if (hasStage(stage, "conn") or hasStage(stage, "dit") or hasStage(stage, "gemma")) {
        std.debug.print("[golden] Dual Connectors + 22B DiT Step 0\n", .{});
        const tload = pipe.nowMs(io);
        var model = try pipe.dit.DitModel.load(a, dev, layout.transformer);
        defer model.deinit();
        std.debug.print("  dit loaded in {d:.1}ms\n", .{pipe.nowMs(io) - tload});

        if (hasStage(stage, "conn") or hasStage(stage, "gemma")) {
            const vf_in = if (g_v_feats) |b| b else try uploadF32AsBf16(a, io, dev, gdir, "gemma4_v_feats.f32", 1024 * 4096);
            defer if (g_v_feats == null) vf_in.deinit();
            const af_in = if (g_a_feats) |b| b else try uploadF32AsBf16(a, io, dev, gdir, "gemma4_a_feats.f32", 1024 * 2048);
            defer if (g_a_feats == null) af_in.deinit();
            const t0 = pipe.nowMs(io);
            var ctx = try model.runConnectors(dev, q, &kernels, vf_in, af_in, mask_u8);
            defer ctx.deinit();
            const dt = pipe.nowMs(io) - t0;
            const cv = try bf16ToF32(a, ctx.v_ctx, 1024 * 4096);
            defer a.free(cv);
            const ca = try bf16ToF32(a, ctx.a_ctx, 1024 * 2048);
            defer a.free(ca);
            const cv_ref = try readBin(a, io, gdir, "conn_v.f32", f32, 1024 * 4096);
            defer a.free(cv_ref);
            const ca_ref = try readBin(a, io, gdir, "conn_a.f32", f32, 1024 * 2048);
            defer a.free(ca_ref);
            report("conn_v", pipe.compareF32(cv, cv_ref), 0.999, dt, &all_ok);
            report("conn_a", pipe.compareF32(ca, ca_ref), 0.999, dt, &all_ok);
        }

        if (hasStage(stage, "dit")) {
            const cv_buf = try uploadF32AsBf16(a, io, dev, gdir, "conn_v.f32", 1024 * 4096);
            defer cv_buf.deinit();
            const ca_buf = try uploadF32AsBf16(a, io, dev, gdir, "conn_a.f32", 1024 * 2048);
            defer ca_buf.deinit();
            const v_init = try readBin(a, io, gdir, "s1_init_v.f32", f32, 32 * 128);
            defer a.free(v_init);
            const a_init = try readBin(a, io, gdir, "s1_init_a.f32", f32, 9 * 128);
            defer a.free(a_init);
            const v_x0 = try a.alloc(f32, 32 * 128);
            defer a.free(v_x0);
            const a_x0 = try a.alloc(f32, 9 * 128);
            defer a.free(a_x0);
            var ws = try pipe.dit.DitWorkspace.init(a, dev, 2, 4, 4, 9, 24.0);
            defer ws.deinit();
            const t0 = pipe.nowMs(io);
            try pipe.dit.forwardX0(&model, &ws, q, &kernels, v_init, a_init, cv_buf, ca_buf, 1.0, 1.0, v_x0, a_x0);
            const dt = pipe.nowMs(io) - t0;
            const v_ref = try readBin(a, io, gdir, "s1_step0_v_x0.f32", f32, 32 * 128);
            defer a.free(v_ref);
            const a_ref = try readBin(a, io, gdir, "s1_step0_a_x0.f32", f32, 9 * 128);
            defer a.free(a_ref);
            report("s1_step0_v_x0", pipe.compareF32(v_x0, v_ref), 0.995, dt, &all_ok);
            report("s1_step0_a_x0", pipe.compareF32(a_x0, a_ref), 0.999, dt, &all_ok);
        }
    }

    if (hasStage(stage, "upsample")) {
        std.debug.print("[golden] Spatial Upsampler x2\n", .{});
        const s1_cfhw = try readBin(a, io, gdir, "s1_final_v.f32", f32, 128 * 2 * 4 * 4);
        defer a.free(s1_cfhw);
        const s1_fhwc = try a.alloc(f32, s1_cfhw.len);
        defer a.free(s1_fhwc);
        pipe.cfhwToFhwc(s1_cfhw, s1_fhwc, 128, 2, 4, 4);
        const in_buf = try mk.uploadSlice(dev, f32, s1_fhwc);
        defer in_buf.deinit();
        var up = try pipe.vae.SpatialUpsampler.load(a, io, dev, try layout.requireSpatialUpscaler(), layout.video_vae_conv orelse layout.video_vae_diff.?);
        defer up.deinit();
        const t0 = pipe.nowMs(io);
        const out_buf = try up.run(dev, q, &kernels, .{ .buf = in_buf }, 2, 4, 4, true);
        defer out_buf.deinit();
        const dt = pipe.nowMs(io) - t0;
        const got_cfhw = try a.alloc(f32, 128 * 2 * 8 * 8);
        defer a.free(got_cfhw);
        pipe.fhwcBf16ToCfhwF32((Ref{ .buf = out_buf }).constSlice(u16, got_cfhw.len), got_cfhw, 128, 2, 8, 8);
        const ref = try readBin(a, io, gdir, "s2_upsampled_v.f32", f32, 128 * 2 * 8 * 8);
        defer a.free(ref);
        report("s2_upsampled_v", pipe.compareF32(got_cfhw, ref), 0.999, dt, &all_ok);
    }

    if (hasStage(stage, "conv_vae") and layout.video_vae_conv != null) {
        std.debug.print("[golden] Conv Video VAE Decoder\n", .{});
        const s2_cfhw = try readBin(a, io, gdir, "s2_final_v.f32", f32, 128 * 2 * 8 * 8);
        defer a.free(s2_cfhw);
        const s2_fhwc = try a.alloc(f32, s2_cfhw.len);
        defer a.free(s2_fhwc);
        pipe.cfhwToFhwc(s2_cfhw, s2_fhwc, 128, 2, 8, 8);
        const in_buf = try mk.uploadSlice(dev, f32, s2_fhwc);
        defer in_buf.deinit();
        var dec = try pipe.vae.ConvVideoDecoder.load(a, io, dev, layout.video_vae_conv.?);
        defer dec.deinit();
        const t0 = pipe.nowMs(io);
        var vid = try dec.decode(a, dev, q, &kernels, .{ .buf = in_buf }, 2, 8, 8, true, true);
        defer vid.deinit(a);
        const dt = pipe.nowMs(io) - t0;
        for (vid.rgb_f32.?) |*v| v.* = std.math.clamp((v.* + 1.0) * 0.5, 0.0, 1.0);
        const ref = try readBin(a, io, gdir, "video_conv_rgb.f32", f32, 9 * 256 * 256 * 3);
        defer a.free(ref);
        report("video_conv_rgb", pipe.compareF32(vid.rgb_f32.?, ref), 0.999, dt, &all_ok);
    }

    if (hasStage(stage, "diff_vae") and layout.video_vae_diff != null) {
        std.debug.print("[golden] Diffusion Video VAE Decoder\n", .{});
        const s2_cfhw = try readBin(a, io, gdir, "s2_final_v.f32", f32, 128 * 2 * 8 * 8);
        defer a.free(s2_cfhw);
        const s2_fhwc = try a.alloc(f32, s2_cfhw.len);
        defer a.free(s2_fhwc);
        pipe.cfhwToFhwc(s2_cfhw, s2_fhwc, 128, 2, 8, 8);
        var dec = try pipe.vae_diff.DiffVideoDecoder.load(a, dev, layout.video_vae_diff.?);
        defer dec.deinit();
        const t0 = pipe.nowMs(io);
        var vid = try dec.decode(a, dev, q, &kernels, s2_fhwc, 2, 8, 8, 42, true);
        defer vid.deinit(a);
        const dt = pipe.nowMs(io) - t0;
        for (vid.rgb_f32.?) |*v| v.* = std.math.clamp((v.* + 1.0) * 0.5, 0.0, 1.0);
        const ref = try readBin(a, io, gdir, "video_diff_rgb.f32", f32, 9 * 256 * 256 * 3);
        defer a.free(ref);
        report("video_diff_rgb", pipe.compareF32(vid.rgb_f32.?, ref), 0.999, dt, &all_ok);
    }

    if (hasStage(stage, "audio")) {
        std.debug.print("[golden] Audio VAE + FP32 Stereo 48 kHz Vocoder\n", .{});
        const a_ctf = try readBin(a, io, gdir, "s2_final_a.f32", f32, 8 * 9 * 16);
        defer a.free(a_ctf);
        const a_tcf = try a.alloc(f32, a_ctf.len);
        defer a.free(a_tcf);
        pipe.ctfToTcf(a_ctf, a_tcf, 8, 9, 16);
        const in_buf = try mk.uploadSlice(dev, f32, a_tcf);
        defer in_buf.deinit();
        var aeng = try pipe.audio.AudioEngine.load(a, io, dev, layout.audio_vae);
        defer aeng.deinit();
        const t0 = pipe.nowMs(io);
        var aud = try aeng.decode(a, dev, q, &kernels, .{ .buf = in_buf }, 9, true, true);
        defer aud.deinit(a);
        const dt = pipe.nowMs(io) - t0;
        const mel_ref = try readBin(a, io, gdir, "audio_mel.f32", f32, 2 * 33 * 64);
        defer a.free(mel_ref);
        report("audio_mel", pipe.compareF32(aud.mel_f32.?, mel_ref), 0.999, dt, &all_ok);

        const pcm_planar = try a.alloc(f32, 2 * 15840);
        defer a.free(pcm_planar);
        const pcm_ref = try readBin(a, io, gdir, "audio_pcm_48k.f32", f32, 2 * 15840);
        defer a.free(pcm_ref);
        const tv0 = pipe.nowMs(io);
        const vp = try aeng.runVocoderFromMel(a, dev, q, &kernels, mel_ref, 33);
        defer a.free(vp);
        const dtv = pipe.nowMs(io) - tv0;
        for (0..15840) |t| {
            pcm_planar[t] = vp[t * 2];
            pcm_planar[15840 + t] = vp[t * 2 + 1];
        }
        report("audio_pcm_48k", pipe.compareF32(pcm_planar, pcm_ref), 0.999, dtv, &all_ok);
    }
    return if (all_ok) 0 else 1;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const argv = try init.minimal.args.toSlice(a);
    var model_dir: ?[]const u8 = null;
    var golden_dir: ?[]const u8 = null;
    var stage: []const u8 = "all";
    var opts: pipe.GenerateOptions = .{
        .model_dir = "",
        .prompt = "A golden retriever running on a sunny beach with waves crashing",
        .out_mp4 = "/tmp/ltx25_metal.mp4",
    };

    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        const next = if (i + 1 < argv.len) argv[i + 1] else null;
        if (std.mem.eql(u8, arg, "--model-dir") and next != null) {
            model_dir = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--golden-dir") and next != null) {
            golden_dir = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--stage") and next != null) {
            stage = next.?;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--prompt") and next != null) {
            opts.prompt = next.?;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--out") and next != null) {
            opts.out_mp4 = next.?;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--wav") and next != null) {
            opts.out_wav = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--width") and next != null) {
            opts.width = try std.fmt.parseInt(usize, next.?, 10);
            i += 1;
        } else if (std.mem.eql(u8, arg, "--height") and next != null) {
            opts.height = try std.fmt.parseInt(usize, next.?, 10);
            i += 1;
        } else if (std.mem.eql(u8, arg, "--frames") and next != null) {
            opts.frames = try std.fmt.parseInt(usize, next.?, 10);
            i += 1;
        } else if (std.mem.eql(u8, arg, "--fps") and next != null) {
            opts.fps = try std.fmt.parseFloat(f32, next.?);
            i += 1;
        } else if (std.mem.eql(u8, arg, "--seed") and next != null) {
            opts.seed = try std.fmt.parseInt(u64, next.?, 10);
            i += 1;
        } else if (std.mem.eql(u8, arg, "--diff-vae")) {
            opts.use_diff_vae = true;
        } else if (std.mem.eql(u8, arg, "--one-stage")) {
            opts.two_stage = false;
        }
    }

    const mdir = model_dir orelse {
        std.debug.print("usage: tf-ltx2-metal --model-dir DIR [--golden-dir GDIR [--stage STAGE]] [--out FILE.mp4]\n", .{});
        return 2;
    };
    if (golden_dir) |gd| return runGolden(a, io, mdir, gd, stage);

    opts.model_dir = mdir;
    const tm = try pipe.generate(a, io, opts);
    std.debug.print(
        "LTX-2.5 Metal complete ({d}x{d}, {d}f @ {d:.1}fps -> {s})\n" ++
            "  gemma4={d:.1}ms dit_load={d:.1}ms conn={d:.1}ms s1={d:.1}ms up={d:.1}ms s2={d:.1}ms vvae={d:.1}ms audio={d:.1}ms mux={d:.1}ms total={d:.1}ms\n",
        .{ opts.width, opts.height, opts.frames, opts.fps, opts.out_mp4, tm.gemma_ms, tm.dit_load_ms, tm.conn_ms, tm.s1_ms, tm.upsample_ms, tm.s2_ms, tm.video_vae_ms, tm.audio_vae_ms, tm.mux_ms, tm.total_ms },
    );
    return 0;
}
