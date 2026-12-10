//! CLI runner and real-time Metal benchmark for Magenta RealTime 3 (magenta-rt3-generate).
const std = @import("std");
const mrt = @import("magenta_rt3");

const usage =
    "usage: magenta-rt3-generate [--checkpoint FILE] [--musiccoca-dir DIR] [--prompt TEXT] " ++
    "[--input-audio IN.wav] [--output OUT.wav] [--role bass|drums|other|...] " ++
    "[--cfg-style F] [--cfg-audio F] [--cfg-role F] [--temperature F] [--top-k N] " ++
    "[--dad-alpha F] [--seed N] [--frames N] [--style-tokens c0,...,c11] " ++
    "[--synthetic-bench] [--no-codec] [--codec-roundtrip]";

fn parseStyleTokens(text: []const u8) ![12]i32 {
    var out: [12]i32 = @splat(-1);
    var it = std.mem.splitScalar(u8, text, ',');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= 12) return error.TooManyStyleTokens;
        out[i] = try std.fmt.parseInt(i32, std.mem.trim(u8, part, " \t"), 10);
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var checkpoint: ?[]const u8 = null;
    var musiccoca_dir: ?[]const u8 = null;
    var prompt_text: ?[]const u8 = null;
    var input_wav: ?[]const u8 = null;
    var output_wav: []const u8 = "mrt3_out.wav";
    var role: mrt.config.Role = .masked;
    var scales: mrt.config.CfgScales = .{};
    var sampling: mrt.config.Sampling = .{};
    var frames: usize = 25;
    var style_tokens: ?[12]i32 = null;
    var style_rvq: usize = 6;
    var synth_bench = false;
    var with_codec = true;
    var codec_roundtrip = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print("{s}\n", .{usage});
            return;
        } else if (std.mem.eql(u8, a, "--synthetic-bench")) {
            synth_bench = true;
        } else if (std.mem.eql(u8, a, "--no-codec")) {
            with_codec = false;
        } else if (std.mem.eql(u8, a, "--codec-roundtrip")) {
            codec_roundtrip = true;
        } else if (i + 1 < args.len) {
            i += 1;
            const v = args[i];
            if (std.mem.eql(u8, a, "--checkpoint")) checkpoint = v else if (std.mem.eql(u8, a, "--musiccoca-dir")) musiccoca_dir = v else if (std.mem.eql(u8, a, "--prompt")) prompt_text = v else if (std.mem.eql(u8, a, "--input-audio")) input_wav = v else if (std.mem.eql(u8, a, "--output")) output_wav = v else if (std.mem.eql(u8, a, "--role")) role = try mrt.config.Role.parse(v) else if (std.mem.eql(u8, a, "--cfg-style")) scales.musiccoca = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "--cfg-audio")) scales.audio = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "--cfg-role")) scales.role = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "--temperature")) sampling.temperature = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "--top-k")) sampling.top_k = try std.fmt.parseInt(u32, v, 10) else if (std.mem.eql(u8, a, "--dad-alpha")) sampling.dropout_alpha = try std.fmt.parseFloat(f32, v) else if (std.mem.eql(u8, a, "--seed")) sampling.seed = try std.fmt.parseInt(u64, v, 0) else if (std.mem.eql(u8, a, "--frames")) frames = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "--style-rvq")) style_rvq = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, a, "--style-tokens")) style_tokens = try parseStyleTokens(v) else {
                std.debug.print("unknown flag: {s}\n{s}\n", .{ a, usage });
                return error.InvalidArgument;
            }
        } else {
            std.debug.print("missing value for {s}\n{s}\n", .{ a, usage });
            return error.InvalidArgument;
        }
    }

    if (!synth_bench and checkpoint == null) {
        std.debug.print("specify --checkpoint <mrt3_base.safetensors> or --synthetic-bench\n{s}\n", .{usage});
        return error.InvalidArgument;
    }

    if (prompt_text) |pt| {
        if (style_tokens == null) {
            var dir_buf: [512]u8 = undefined;
            const mc_dir = musiccoca_dir orelse blk: {
                const ck = checkpoint orelse return error.MissingMusicCoCaDir;
                const parent = std.fs.path.dirname(ck) orelse ".";
                break :blk try std.fmt.bufPrint(&dir_buf, "{s}/musiccoca", .{parent});
            };
            const t_mc = std.Io.Clock.awake.now(io);
            var mc = try mrt.musiccoca.MusicCoCa.load(gpa, io, mc_dir);
            defer mc.deinit();
            const toks = try mc.encodePrompt(pt);
            style_tokens = toks;
            const mc_ms: f64 = @as(f64, @floatFromInt(t_mc.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("musiccoca \"{s}\" ({d:.1} ms) -> tokens {any}\n", .{ pt, mc_ms, toks });
        }
    }

    const eng = if (synth_bench)
        try mrt.Engine.openSynthetic(gpa, mrt.config.Config.base, 0x4d525433, with_codec)
    else
        try mrt.Engine.openSafetensors(gpa, io, checkpoint.?, with_codec);
    defer eng.close();

    std.debug.print("magenta-rt3 Metal loaded: depthformer={d:.1} MB codec={s}\n", .{
        @as(f64, @floatFromInt(eng.weights.df.total_bytes)) / 1e6,
        if (eng.codec != null) "on" else "off",
    });

    if (synth_bench) {
        // Warmup 2 frames then time `frames` frames against the 40 ms real-time target.
        var dummy_in: [mrt.config.samples_per_frame][2]f32 = @splat(.{ 0, 0 });
        var dummy_out: [mrt.config.samples_per_frame][2]f32 = undefined;
        for (0..2) |_| {
            if (with_codec)
                _ = try eng.stepAudio(&dummy_in, style_tokens, role, scales, style_rvq, sampling, null, &dummy_out)
            else
                _ = try eng.stepTokens(style_tokens, null, role, scales, style_rvq, sampling, null);
        }
        const t0 = std.Io.Clock.awake.now(io);
        for (0..frames) |_| {
            if (with_codec)
                _ = try eng.stepAudio(&dummy_in, style_tokens, role, scales, style_rvq, sampling, null, &dummy_out)
            else
                _ = try eng.stepTokens(style_tokens, null, role, scales, style_rvq, sampling, null);
        }
        const dt_ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
        const ms_per_frame = (dt_ns / 1e6) / @as(f64, @floatFromInt(frames));
        std.debug.print("bench: {d} frames in {d:.1} ms ({d:.2} ms/frame, {d:.2}x realtime vs 40 ms target)\n", .{
            frames, dt_ns / 1e6, ms_per_frame, 40.0 / ms_per_frame,
        });
        return;
    }

    var in_audio: ?mrt.stft.StereoAudio = null;
    defer if (in_audio) |a| a.deinit(gpa);
    if (input_wav) |path| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(512 * 1024 * 1024));
        defer gpa.free(raw);
        in_audio = try mrt.stft.decodeStereoWav(gpa, raw);
        if (in_audio.?.rate != mrt.config.sample_rate) return error.Expected48kHzWav;
        frames = (in_audio.?.frames.len + mrt.config.samples_per_frame - 1) / mrt.config.samples_per_frame;
    }

    const out_pcm = try gpa.alloc([2]f32, frames * mrt.config.samples_per_frame);
    defer gpa.free(out_pcm);
    const t0 = std.Io.Clock.awake.now(io);
    var t1 = t0;
    for (0..frames) |f| {
        var chunk: [mrt.config.samples_per_frame][2]f32 = @splat(.{ 0, 0 });
        var chunk_ptr: ?*const [mrt.config.samples_per_frame][2]f32 = null;
        if (in_audio) |a| {
            const start = f * mrt.config.samples_per_frame;
            if (start < a.frames.len) {
                const n = @min(mrt.config.samples_per_frame, a.frames.len - start);
                @memcpy(chunk[0..n], a.frames[start..][0..n]);
            }
            chunk_ptr = &chunk;
        }
        const dst: *[mrt.config.samples_per_frame][2]f32 = @ptrCast(out_pcm[f * mrt.config.samples_per_frame ..][0..mrt.config.samples_per_frame]);
        if (codec_roundtrip) {
            const c = &(eng.codec orelse return error.CodecNotLoaded);
            const enc8 = try c.encodeFrame(&chunk);
            var dec12: [12]u32 = @splat(0);
            for (0..8) |r| dec12[r] = enc8[r];
            for (8..12) |r| dec12[r] = @intCast(mrt.config.silent_spectrostream_tokens[r]);
            try c.decodeFrame(&dec12, dst);
        } else {
            _ = try eng.stepAudio(chunk_ptr, style_tokens, role, scales, style_rvq, sampling, null, dst);
        }
        if (f == 0) t1 = std.Io.Clock.awake.now(io);
    }
    const t_end = std.Io.Clock.awake.now(io);
    const first_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const steady_ms: f64 = if (frames > 1)
        (@as(f64, @floatFromInt(t1.durationTo(t_end).nanoseconds)) / 1e6) / @as(f64, @floatFromInt(frames - 1))
    else
        first_ms;
    const wav = try mrt.stft.encodeStereoWav16(gpa, out_pcm, mrt.config.sample_rate);
    defer gpa.free(wav);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = output_wav, .data = wav });
    std.debug.print("wrote {s} ({d} frames, first={d:.1} ms, steady={d:.2} ms/frame, {d:.2}x realtime)\n", .{
        output_wav, frames, first_ms, steady_ms, 40.0 / steady_ms,
    });
}
