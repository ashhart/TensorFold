//! Drama 3's TTS burst loop, audio flush and WAV reference encoding over a backend binding `b`.
const std = @import("std");
const cfg = @import("config.zig");
const common = @import("common.zig");
const model = @import("model.zig");
const codec_net = @import("codec_net.zig");
const wav = @import("core").wav;

pub const Sink = common.Sink;
pub const StreamOptions = common.StreamOptions;
pub const Stats = common.Stats;

const W = cfg.frame_width;
const spf = codec_net.samples_per_frame;
pub const max_reference_bytes: usize = 16 << 20;

/// Decode overlap mode: CUDA overlaps codec decode with the next burst; Metal decodes right after each burst.
pub const DecodeOrder = enum { overlap_next_burst, after_each_burst };

/// Output frames and timing stats returned by `speak`.
pub fn Result(comptime FrameWidth: usize) type {
    return struct { frames: [][FrameWidth]i32, stats: Stats };
}

/// Parses a voice reference WAV (<= 16 MiB), validates duration/rate, resamples to 44.1 kHz, and encodes codes.
pub fn encodeWav(b: anytype, gpa: std.mem.Allocator, bytes: []const u8) ![][10]i32 {
    if (bytes.len > max_reference_bytes) return error.BadReference;
    const a = try wav.parse(gpa, bytes);
    defer a.deinit(gpa);
    return encodeSamples(b, gpa, a.samples, a.rate);
}

/// Validates and resamples float PCM samples to 44.1 kHz, then encodes voice reference codes on `b`.
pub fn encodeSamples(b: anytype, gpa: std.mem.Allocator, samples: []const f32, rate: u32) ![][10]i32 {
    try model.reference(samples, rate);
    const x = try wav.resample(gpa, samples, rate, codec_net.sample_rate);
    defer gpa.free(x);
    return b.encodeResampled(x);
}

/// Decodes `frames_out[from..to]` in chunks of at most `max_chunk` and forwards each audio slice to `sink`.
pub fn flush(b: anytype, max_chunk: usize, from: usize, to: usize, sink: Sink) !void {
    var at = from;
    while (at < to) {
        const n = @min(max_chunk, to - at);
        try b.decodeToSink(at, n, sink);
        at += n;
    }
}

/// Generates speech frames in growing bursts and streams checked PCM chunks to `sink`.
pub fn speak(
    b: anytype,
    comptime order: DecodeOrder,
    gpa: std.mem.Allocator,
    io: std.Io,
    rows: []const [W]i32,
    smp: common.Sampling,
    max_frames: usize,
    so: StreamOptions,
    sink: Sink,
) !struct { frames: [][W]i32, stats: Stats } {
    const t0 = common.nowNs(io);
    try b.prepare(rows);
    const t1 = common.nowNs(io);
    const limit = @min(max_frames, b.maxFrames(), b.maxCtx() - rows.len - 1);
    const host = try gpa.alloc([W]i32, limit);
    errdefer gpa.free(host);
    var made: usize = 0;
    var decoded: usize = 0;
    var eos = false;
    var first_audio: f64 = 0;
    const max_chunk = b.maxChunk();
    const eos_id = b.eosId();
    const chunk = @max(1, @min(so.chunk, max_chunk));
    var next: usize = @max(1, @min(so.first_chunk, chunk));
    while (made < limit and !eos) {
        const burst = @min(next, limit - made);
        next = @min(chunk, next + @max(1, next / 4));
        for (0..burst) |_| try b.frameStep(smp);
        if (order == .overlap_next_burst and decoded < made) {
            try flush(b, max_chunk, decoded, made, sink);
            if (decoded == 0) first_audio = common.ms(t0, common.nowNs(io));
            decoded = made;
        }
        try b.downloadFrames(made, host[made .. made + burst]);
        var good = made + burst;
        for (host[made .. made + burst], made..) |f, i| if (f[0] == eos_id) {
            eos = true;
            good = i;
            break;
        };
        if (order == .overlap_next_burst) {
            made = good;
            if (decoded == 0 and made > 0) {
                try flush(b, max_chunk, 0, made, sink);
                first_audio = common.ms(t0, common.nowNs(io));
                decoded = made;
            }
        } else {
            if (good > made) {
                try flush(b, max_chunk, made, good, sink);
                if (made == 0) first_audio = common.ms(t0, common.nowNs(io));
            }
            made = good;
        }
    }
    if (order == .overlap_next_burst and decoded < made) {
        try flush(b, max_chunk, decoded, made, sink);
        if (decoded == 0) first_audio = common.ms(t0, common.nowNs(io));
    }
    const t2 = common.nowNs(io);
    return .{ .frames = try model.finishFrames(gpa, host, made), .stats = .{
        .frames = made,
        .eos = eos,
        .prompt_rows = rows.len,
        .prefill_ms = common.ms(t0, t1),
        .first_audio_ms = first_audio,
        .total_ms = common.ms(t0, t2),
        .audio_s = @as(f64, @floatFromInt(made * spf)) / codec_net.sample_rate,
    } };
}
