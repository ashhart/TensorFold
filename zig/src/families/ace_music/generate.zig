//! Standalone CLI for ACE-Music-V1-Flash song generation and stage-by-stage numerical parity checks on Metal.
const std = @import("std");
const ace = @import("ace_music");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();

    var model_dir: []const u8 = "";
    var caption: []const u8 = "upbeat indie synthpop track with shimmering pads, crisp drums, and warm bass";
    var lyrics: []const u8 = "";
    var out_path: []const u8 = "ace_music_out.wav";
    var duration: ?f64 = 30.0;
    var bpm: ?[]const u8 = null;
    var keyscale: ?[]const u8 = null;
    var timesig: ?[]const u8 = null;
    var seed: u64 = 42;
    var steps: u32 = 15;
    var loop_depth: u32 = 2;
    var sampler: ace.flow.SamplerKind = .ab3;
    var use_abc = false;
    var streaming = true;
    var use_drafter = true;
    var check_draft_exact = false;
    var check_lm_out: ?[]const u8 = null;
    var check_dit_in: ?[]const u8 = null;
    var check_dit_out: ?[]const u8 = null;
    var check_dec_in: ?[]const u8 = null;
    var check_dec_out: ?[]const u8 = null;

    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model") or std.mem.eql(u8, arg, "-m")) {
            model_dir = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--caption") or std.mem.eql(u8, arg, "-c")) {
            caption = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--lyrics") or std.mem.eql(u8, arg, "-l")) {
            lyrics = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            out_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--duration") or std.mem.eql(u8, arg, "-d")) {
            const v = args_it.next() orelse return error.MissingArg;
            duration = if (std.mem.eql(u8, v, "auto")) null else try std.fmt.parseFloat(f64, v);
        } else if (std.mem.eql(u8, arg, "--bpm")) {
            bpm = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--keyscale")) {
            keyscale = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--timesignature")) {
            timesig = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--loop-depth")) {
            loop_depth = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--sampler")) {
            const s = args_it.next() orelse return error.MissingArg;
            sampler = if (std.mem.eql(u8, s, "euler")) .euler else .ab3;
        } else if (std.mem.eql(u8, arg, "--abc")) {
            use_abc = true;
        } else if (std.mem.eql(u8, arg, "--whole")) {
            streaming = false;
        } else if (std.mem.eql(u8, arg, "--no-drafter")) {
            use_drafter = false;
        } else if (std.mem.eql(u8, arg, "--check-draft-exact")) {
            check_draft_exact = true;
        } else if (std.mem.eql(u8, arg, "--check-lm-out")) {
            check_lm_out = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--check-dit-in")) {
            check_dit_in = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--check-dit-out")) {
            check_dit_out = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--check-dec-in")) {
            check_dec_in = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--check-dec-out")) {
            check_dec_out = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        }
    }

    if (model_dir.len == 0) {
        printUsage();
        return error.MissingModelDir;
    }

    std.debug.print("Loading ACE-Music-V1-Flash from {s}...\n", .{model_dir});
    const eng = try ace.pipeline.Engine.open(gpa, io, model_dir, .{ .loop_depth = loop_depth, .load_drafter = use_drafter or check_draft_exact });
    defer eng.deinit();
    std.debug.print("Loaded ({d:.2} GiB Metal unified buffers)\n", .{@as(f64, @floatFromInt(eng.memoryBytes())) / 1073741824.0});

    if (check_lm_out) |p| {
        try runCheckLm(gpa, io, eng, caption, lyrics, p);
        return;
    }
    if (check_draft_exact) {
        try runCheckDraftExact(gpa, eng, caption, lyrics);
        return;
    }
    if (check_dit_in) |in_p| {
        const out_p = check_dit_out orelse return error.MissingArg;
        try runCheckDit(gpa, io, eng, caption, lyrics, in_p, out_p, steps, sampler, seed);
        return;
    }
    if (check_dec_in) |in_p| {
        const out_p = check_dec_out orelse return error.MissingArg;
        try runCheckDecoder(gpa, io, eng, in_p, out_p);
        return;
    }

    var res = try eng.generate(gpa, .{
        .caption = caption,
        .lyrics = lyrics,
        .duration = duration,
        .bpm = bpm,
        .keyscale = keyscale,
        .timesignature = timesig,
        .use_abc = use_abc,
        .seed = seed,
        .steps = steps,
        .sampler = sampler,
        .loop_depth = loop_depth,
        .streaming = streaming,
        .use_drafter = use_drafter,
    }, null);
    defer res.deinit(gpa);

    try writeStereoWav16(io, out_path, res.pcm, ace.release.sample_rate);
    std.debug.print(
        "Wrote {s}: {d:.2}s ({d} samples, {d} frames) | lm={d:.2}s dit={d:.2}s dec={d:.2}s | bpm={s} key={s}\n",
        .{ out_path, res.duration_seconds, res.samples, res.music_frames, res.lm_seconds, res.dit_seconds, res.decoder_seconds, res.bpm, res.keyscale },
    );
}

fn runCheckLm(gpa: std.mem.Allocator, io: std.Io, eng: *ace.pipeline.Engine, caption: []const u8, lyrics: []const u8, out_path: []const u8) !void {
    const up = try ace.prompt.prepareUserPrompt(gpa, caption, lyrics);
    defer gpa.free(up);
    const chat = try ace.prompt.buildChatPrompt(gpa, up, false);
    defer gpa.free(chat);
    const ids = try eng.lm_tok.encode(gpa, chat);
    defer gpa.free(ids);
    eng.lm.reset();
    const logits = try eng.lm.prefill(ids, false, null);
    const f = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(logits));
    const greedy = ace.sampling.argmax(logits);
    std.debug.print("CHECK_LM prompt_tokens={d} top1={d} logit={d:.5} wrote={s}\n", .{ ids.len, greedy, logits[greedy], out_path });
}

fn runCheckDraftExact(gpa: std.mem.Allocator, eng: *ace.pipeline.Engine, caption: []const u8, lyrics: []const u8) !void {
    const up = try ace.prompt.prepareUserPrompt(gpa, caption, lyrics);
    defer gpa.free(up);
    const chat = try ace.prompt.buildChatPrompt(gpa, up, false);
    defer gpa.free(chat);
    const ids = try eng.lm_tok.encode(gpa, chat);
    defer gpa.free(ids);
    const greedy: ace.sampling.StageSampling = .{ .temperature = 0, .top_k = 1, .top_p = 1, .penalty = 1, .window = 0 };
    const plain = try eng.sampleStage(gpa, .plan, ids, &.{}, 32, 42, greedy, false, null);
    defer gpa.free(plain);
    const drafted = try eng.sampleStage(gpa, .plan, ids, &.{}, 32, 42, greedy, true, null);
    defer gpa.free(drafted);
    if (!std.mem.eql(u32, plain, drafted)) {
        std.debug.print("DRAFT MISMATCH: plain={any} drafted={any}\n", .{ plain, drafted });
        return error.DraftParityMismatch;
    }
    std.debug.print("CHECK_DRAFT_EXACT PASS ({d} greedy tokens identical)\n", .{plain.len});
}

fn runCheckDit(
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *ace.pipeline.Engine,
    caption: []const u8,
    lyrics: []const u8,
    in_path: []const u8,
    out_path: []const u8,
    steps: u32,
    sampler: ace.flow.SamplerKind,
    seed: u64,
) !void {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, in_path, gpa, .limited(64 * 1024 * 1024));
    defer gpa.free(raw);
    const n_codes = raw.len / 4;
    const codes = try gpa.alloc(u32, n_codes);
    defer gpa.free(codes);
    @memcpy(std.mem.sliceAsBytes(codes), raw[0 .. n_codes * 4]);
    const dur = @as(f64, @floatFromInt(codes.len)) / @as(f64, ace.prompt.music_rate_hz);
    const cond_text = try ace.prompt.formatDitCondition(gpa, .{
        .caption = caption,
        .lyrics = lyrics,
        .duration_seconds = dur,
        .bpm = "120",
        .timesignature = "4",
        .keyscale = "C major",
        .vocal_language = "zxx",
    });
    defer gpa.free(cond_text.prompt);
    defer gpa.free(cond_text.lyric);
    const pids = try eng.dit_tok.encode(gpa, cond_text.prompt);
    defer gpa.free(pids);
    const lids = try eng.dit_tok.encode(gpa, cond_text.lyric);
    defer gpa.free(lids);
    const cond = try eng.dit.encodeConditions(pids, lids);
    const latent = try eng.dit.generateWindow(gpa, codes, cond, &.{}, 0, seed, steps, sampler, true, null);
    defer gpa.free(latent);
    const f = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(latent));
    std.debug.print("CHECK_DIT frames={d} wrote={s}\n", .{ codes.len, out_path });
}

fn runCheckDecoder(gpa: std.mem.Allocator, io: std.Io, eng: *ace.pipeline.Engine, in_path: []const u8, out_path: []const u8) !void {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, in_path, gpa, .limited(256 * 1024 * 1024));
    defer gpa.free(raw);
    const n_floats = raw.len / 4;
    const latent = try gpa.alloc(f32, n_floats);
    defer gpa.free(latent);
    @memcpy(std.mem.sliceAsBytes(latent), raw[0 .. n_floats * 4]);
    const pcm = try eng.decoder.decode(gpa, latent, 0);
    defer gpa.free(pcm);
    const f = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(pcm));
    std.debug.print("CHECK_DECODER frames={d} samples={d} wrote={s}\n", .{ latent.len / 128, pcm.len / 2, out_path });
}

fn writeStereoWav16(io: std.Io, path: []const u8, stereo: []const f32, rate: u32) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    const data_bytes: u32 = @intCast(stereo.len * 2);
    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], 36 + data_bytes, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], 1, .little);
    std.mem.writeInt(u16, hdr[22..24], 2, .little);
    std.mem.writeInt(u32, hdr[24..28], rate, .little);
    std.mem.writeInt(u32, hdr[28..32], rate * 4, .little);
    std.mem.writeInt(u16, hdr[32..34], 4, .little);
    std.mem.writeInt(u16, hdr[34..36], 16, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);
    try f.writeStreamingAll(io, &hdr);
    var chunk: [4096]i16 = undefined;
    var i: usize = 0;
    while (i < stereo.len) {
        const n = @min(chunk.len, stereo.len - i);
        for (0..n) |j| {
            const v = std.math.clamp(stereo[i + j], -1.0, 1.0);
            chunk[j] = @intFromFloat(@round(v * 32767.0));
        }
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(chunk[0..n]));
        i += n;
    }
}

fn printUsage() void {
    std.debug.print(
        \\Usage: ace-music-generate --model DIR [options]
        \\  --caption, -c TEXT       Song description / style prompt
        \\  --lyrics, -l TEXT        Lyrics text (empty = [Instrumental])
        \\  --duration, -d SEC|auto  Target duration in seconds (default 30)
        \\  --bpm VAL                Fixed BPM in plan
        \\  --keyscale VAL           Fixed keyscale in plan
        \\  --timesignature VAL      Fixed time signature in plan
        \\  --seed N                 PRNG seed (default 42)
        \\  --steps N                DiT flow solver steps (default 15)
        \\  --sampler ab3|euler      Flow solver (default ab3)
        \\  --loop-depth 1|2|3       LM loop depth (default 2)
        \\  --abc                    Enable ABC score stage
        \\  --whole                  Disable streaming windows (whole-song DiT)
        \\  --no-drafter             Disable DSpark speculative decoding
        \\  --out, -o FILE           Output 48 kHz stereo WAV path
        \\
    , .{});
}
