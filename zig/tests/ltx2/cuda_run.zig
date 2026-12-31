//! Standalone CUDA CLI for LTX-2.5 audio-video generation, golden verification, and residency parity.
const std = @import("std");
const ltx = @import("ltx2_cuda");

fn printUsage() void {
    std.debug.print(
        \\Usage: tf-ltx2-cuda --model DIR [options]
        \\  --model DIR               Official LTX-2.5 BF16 checkpoint directory
        \\  --prompt TEXT             Text prompt for video and audio generation
        \\  --out PATH                Output MP4 path (muxes RGB24 video + 48 kHz stereo AAC audio)
        \\  --dump-raw DIR            Dump raw frames.rgb and 48 kHz stereo audio.wav into DIR
        \\  --golden-dir DIR          Verify intermediate stages against golden binary dumps in DIR
        \\  --width N                 Output video width (default: 768)
        \\  --height N                Output video height (default: 512)
        \\  --frames N                Frame count 8k+1 (default: 121)
        \\  --fps F                   Frames per second (default: 24.0)
        \\  --seed N                  PRNG seed (default: 42)
        \\  --residency MODE          auto | resident | streamed (default: auto)
        \\  --vae MODE                auto | conv | diff (default: auto)
        \\  --stage1-only             Run single-stage generation without 2x spatial upscaler
        \\  --device N                CUDA device ordinal (default: 0)
        \\  --verify-residency        Check bit-identical DiT step across resident vs streamed modes
        \\
    , .{});
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var opts: ltx.RunOptions = .{
        .model_dir = "",
        .prompt = "A golden retriever running across a sunlit meadow, crisp natural sound of paws on grass.",
    };
    var verify_residency = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return 0;
        } else if (std.mem.eql(u8, arg, "--model") and i + 1 < args.len) {
            i += 1;
            opts.model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--prompt") and i + 1 < args.len) {
            i += 1;
            opts.prompt = args[i];
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            opts.out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--dump-raw") and i + 1 < args.len) {
            i += 1;
            opts.dump_raw_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--golden-dir") and i + 1 < args.len) {
            i += 1;
            opts.golden_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--width") and i + 1 < args.len) {
            i += 1;
            opts.width = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--height") and i + 1 < args.len) {
            i += 1;
            opts.height = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--frames") and i + 1 < args.len) {
            i += 1;
            opts.frames = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--fps") and i + 1 < args.len) {
            i += 1;
            opts.fps = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--seed") and i + 1 < args.len) {
            i += 1;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--residency") and i + 1 < args.len) {
            i += 1;
            opts.residency_mode = try ltx.residency.Mode.parse(args[i]);
        } else if (std.mem.eql(u8, arg, "--vae") and i + 1 < args.len) {
            i += 1;
            opts.vae_mode = try ltx.vae.VideoVaeMode.parse(args[i]);
        } else if (std.mem.eql(u8, arg, "--stage1-only")) {
            opts.two_stage = false;
        } else if (std.mem.eql(u8, arg, "--device") and i + 1 < args.len) {
            i += 1;
            opts.device = try std.fmt.parseInt(c_int, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--verify-residency")) {
            verify_residency = true;
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            printUsage();
            return 2;
        }
    }

    if (opts.model_dir.len == 0) {
        std.debug.print("Missing required --model DIR\n", .{});
        printUsage();
        return 2;
    }

    if (verify_residency) {
        try ltx.verifyResidencyParity(gpa, io, opts.model_dir, opts.device);
        std.debug.print("[tf-ltx2-cuda] residency parity PASSED (bit-identical)\n", .{});
        return 0;
    }

    const st = try ltx.runPipeline(gpa, io, opts);
    std.debug.print(
        "[tf-ltx2-cuda] done in {d:.2}s | gemma={s} dit={s} | text={d:.2}s s1={d:.2}s up={d:.2}s s2={d:.2}s vae={d:.2}s aud={d:.2}s mux={d:.2}s\n",
        .{
            st.total_s,
            @tagName(st.gemma_mode),
            @tagName(st.dit_mode),
            st.text_s,
            st.stage1_s,
            st.upsample_s,
            st.stage2_s,
            st.video_vae_s,
            st.audio_s,
            st.mux_s,
        },
    );
    return 0;
}
