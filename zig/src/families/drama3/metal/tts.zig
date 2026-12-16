//! Text to audio on Metal: binds `../tts.zig` with sequential post-burst codec decode.
const std = @import("std");
const cfg = @import("../config.zig");
const gpu = @import("gpu.zig");
const eng = @import("engine.zig");
const codec_ = @import("codec.zig");
const sched = @import("../tts.zig");

pub const Sink = sched.Sink;
pub const StreamOptions = sched.StreamOptions;
pub const Stats = sched.Stats;
const W = cfg.frame_width;
const spf = codec_.samples_per_frame;

const Binding = struct {
    t: *Tts,

    pub fn encodeResampled(b: Binding, x: []const f32) ![][10]i32 {
        return b.t.c.encode(x);
    }

    pub fn decodeToSink(b: Binding, at: usize, n: usize, sink: Sink) !void {
        const t = b.t;
        try t.c.decode(t.e.frames_out + at * W * 4, n, t.audio);
        try t.e.flush();
        try sink.audio(sink.ctx, std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(t.e.g.host(t.audio, n * spf * 4)))));
    }

    pub fn prepare(b: Binding, rows: []const [W]i32) !void {
        try b.t.e.prefill(rows, null);
        try b.t.c.reset();
        try b.t.e.flush();
    }

    pub fn frameStep(b: Binding, smp: eng.Sampling) !void {
        try b.t.e.frameStep(smp, true, null);
    }

    pub fn downloadFrames(b: Binding, made: usize, dst: [][W]i32) !void {
        try b.t.e.download(b.t.e.frames_out + made * W * 4, std.mem.sliceAsBytes(dst));
    }

    pub fn maxFrames(b: Binding) usize {
        return b.t.e.o.max_frames;
    }
    pub fn maxCtx(b: Binding) usize {
        return b.t.e.o.max_ctx;
    }
    pub fn maxChunk(b: Binding) usize {
        return b.t.max_chunk;
    }
    pub fn eosId(b: Binding) i32 {
        return b.t.e.c.ids.eos;
    }
};

pub const Tts = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    c: *codec_.Codec,
    audio: u64,
    max_chunk: usize,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, codec_path: []const u8, max_chunk: usize) !*Tts {
        const t = try gpa.create(Tts);
        errdefer gpa.destroy(t);
        t.gpa = gpa;
        t.e = e;
        t.max_chunk = @max(max_chunk, 1);
        t.c = try codec_.Codec.load(gpa, io, e.g, codec_path, .{});
        errdefer t.c.destroy();
        t.audio = try e.g.alloc(t.max_chunk * spf * 4);
        // warm the codec's pipelines: one silent chunk
        try t.c.reset();
        const warm_frames: usize = @min(t.max_chunk, 4);
        const zero = try e.g.alloc(warm_frames * W * 4);
        try t.c.decode(zero, warm_frames, t.audio);
        try e.flush();
        return t;
    }

    pub fn fork(base: *Tts, e: *eng.Engine) !*Tts {
        const t = try base.gpa.create(Tts);
        errdefer base.gpa.destroy(t);
        t.* = base.*;
        t.e = e;
        t.c = try base.c.fork();
        errdefer t.c.destroy();
        t.audio = try e.g.alloc(t.max_chunk * spf * 4);
        return t;
    }

    pub fn destroy(t: *Tts) void {
        t.c.destroy();
        t.gpa.destroy(t);
    }

    /// Codes [frames, 10] of a voice reference: WAV bytes (any rate, resampled as torchaudio does).
    pub fn encodeWav(t: *Tts, bytes: []const u8) ![][10]i32 {
        return sched.encodeWav(Binding{ .t = t }, t.gpa, bytes);
    }

    /// Decode frames_out rows [from, to) of the current request and hand the samples to the sink.
    pub fn flush(t: *Tts, from: usize, to: usize, sink: Sink) !void {
        return sched.flush(Binding{ .t = t }, t.max_chunk, from, to, sink);
    }

    /// Generate and stream: returns the frames (caller frees) and the stats.
    pub fn speak(t: *Tts, io: std.Io, rows: []const [W]i32, smp: eng.Sampling, max_frames: usize, so: StreamOptions, sink: Sink) !struct { frames: [][W]i32, stats: Stats } {
        const r = try sched.speak(Binding{ .t = t }, .after_each_burst, t.gpa, io, rows, smp, max_frames, so, sink);
        return .{ .frames = r.frames, .stats = r.stats };
    }
};

/// The codec alone, without the backbone: voice references to codes, and frames to audio for --codec-check.
pub const CodecOnly = struct {
    gpa: std.mem.Allocator,
    g: *gpu.Gpu,
    c: *codec_.Codec,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*CodecOnly {
        const o = try gpa.create(CodecOnly);
        errdefer gpa.destroy(o);
        o.gpa = gpa;
        o.g = try gpu.Gpu.open(gpa, @import("drama3_metallib").bytes);
        errdefer o.g.close();
        o.c = try codec_.Codec.load(gpa, io, o.g, path, .{});
        return o;
    }

    pub fn close(o: *CodecOnly) void {
        o.c.destroy();
        o.g.close();
        o.gpa.destroy(o);
    }

    pub fn buffer(o: *CodecOnly, bytes: usize) !u64 {
        return o.g.alloc(bytes);
    }

    pub fn upload(o: *CodecOnly, dst: u64, bytes: []const u8) !void {
        try o.g.put(dst, bytes);
    }

    /// Waits for the GPU, then copies the bytes at `src` out.
    pub fn download(o: *CodecOnly, src: u64, out: []u8) !void {
        try o.g.get(src, out);
    }

    pub fn sync(o: *CodecOnly) !void {
        try o.g.flush();
    }

    pub fn reset(o: *CodecOnly) !void {
        try o.c.reset();
    }

    pub fn decode(o: *CodecOnly, frames: u64, nf: usize, audio: u64) !void {
        try o.c.decode(frames, nf, audio);
    }

    pub fn encode(o: *CodecOnly, x44: []const f32) ![][10]i32 {
        return o.c.encode(x44);
    }

    pub fn weightBytes(o: *const CodecOnly) usize {
        return o.c.w.bytes;
    }

    pub fn setProbe(o: *CodecOnly, p: ?codec_.Probe) void {
        o.c.probe = p;
    }
};
