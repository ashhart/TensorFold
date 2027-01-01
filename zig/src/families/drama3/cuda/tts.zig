//! Text to audio on one GPU: binds `../tts.zig` with overlapped burst decode and CUDA stream ownership.
const std = @import("std");
const cuda = @import("cuda");
const eng = @import("engine.zig");
const codec_ = @import("codec.zig");
const cfg = @import("../config.zig");
const kern = @import("kernels.zig");
const completion = @import("../completion.zig");
const sched = @import("../tts.zig");

pub const Sink = sched.Sink;
pub const StreamOptions = sched.StreamOptions;
pub const Stats = sched.Stats;

const W = cfg.frame_width;

const Binding = struct {
    t: *Tts,

    pub fn encodeResampled(b: Binding, x: []const f32) ![][10]i32 {
        return b.t.c.encode(b.t.cs, x);
    }

    pub fn decodeToSink(b: Binding, at: usize, n: usize, sink: Sink) !void {
        try b.t.decodeStart(at, n);
        try b.t.decodeFinish(n, sink);
    }

    pub fn prepare(b: Binding, rows: []const [W]i32) !void {
        try b.t.e.prefill(rows, null);
        try b.t.c.reset(b.t.cs);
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
    cs: cuda.Stream,
    waiter: cuda.host_wait.Waiter = .{},
    audio_dev: cuda.DeviceBuffer,
    audio_host: []f32,
    max_chunk: usize,
    warm_zero: ?cuda.DeviceBuffer = null,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, codec_path: []const u8, max_chunk: usize) !*Tts {
        const t = try allocate(gpa, io, e, codec_path, max_chunk);
        return warmWith(t, {}, Warm.run);
    }

    fn allocate(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, codec_path: []const u8, max_chunk: usize) !*Tts {
        const t = try gpa.create(Tts);
        errdefer gpa.destroy(t);
        t.gpa = gpa;
        t.e = e;
        t.max_chunk = @max(max_chunk, 1);
        t.waiter = .{};
        t.warm_zero = null;
        t.c = try codec_.Codec.load(gpa, io, &e.driver, &e.k, codec_path, .{});
        errdefer t.c.destroy();
        t.cs = try cuda.Stream.init(&e.driver, true);
        errdefer t.cs.deinit();
        errdefer t.waiter.deinit();
        t.audio_dev = try cuda.DeviceBuffer.alloc(&e.driver, t.max_chunk * codec_.samples_per_frame * 4);
        errdefer t.audio_dev.free();
        t.audio_host = try gpa.alloc(f32, t.max_chunk * codec_.samples_per_frame);
        errdefer gpa.free(t.audio_host);
        return t;
    }

    const Warm = struct {
        fn run(_: void, t: *Tts) !void {
            try t.c.reset(t.cs);
            const frames: usize = @min(t.max_chunk, 4);
            t.warm_zero = try cuda.DeviceBuffer.alloc(&t.e.driver, frames * W * 4);
            try t.warm_zero.?.fill8(0, t.cs.handle);
            try t.c.decode(t.cs, t.warm_zero.?.ptr, frames, t.audio_dev.ptr);
            try t.waiter.synchronize(t.cs);
            t.warm_zero.?.free();
            t.warm_zero = null;
        }
    };
    pub fn warmWith(t: *Tts, ctx: anytype, comptime warm: anytype) !*Tts {
        errdefer t.destroy();
        try warm(ctx, t);
        return t;
    }

    pub fn fork(base: *Tts, e: *eng.Engine) !*Tts {
        const t = try base.gpa.create(Tts);
        errdefer base.gpa.destroy(t);
        t.* = base.*;
        t.e = e;
        t.waiter = .{};
        t.c = try base.c.fork();
        errdefer t.c.destroy();
        t.cs = try cuda.Stream.init(&e.driver, true);
        errdefer t.cs.deinit();
        errdefer t.waiter.deinit();
        t.audio_dev = try cuda.DeviceBuffer.alloc(&e.driver, t.max_chunk * codec_.samples_per_frame * 4);
        errdefer t.audio_dev.free();
        t.audio_host = try t.gpa.alloc(f32, t.max_chunk * codec_.samples_per_frame);
        return t;
    }

    fn waitStream(ctx: *anyopaque) !void {
        const stream: *cuda.Stream = @ptrCast(@alignCast(ctx));
        try stream.synchronize();
    }
    pub fn complete(t: *Tts) !void {
        try completion.drain(&.{ .{ .ctx = &t.e.stream, .call = waitStream }, .{ .ctx = &t.e.stream2, .call = waitStream }, .{ .ctx = &t.cs, .call = waitStream } });
    }
    pub fn releaseOwned(t: *Tts) void {
        t.waiter.deinit();
        if (t.warm_zero) |*b| b.free();
        t.cs.deinit();
        t.gpa.free(t.audio_host);
        t.audio_dev.free();
        t.c.destroy();
        t.gpa.destroy(t);
    }
    pub fn destroy(t: *Tts) void {
        if (!completion.release(t)) {
            t.e.quarantine();
            std.log.warn("Drama readback drain failed: retaining its buffers and engine owner", .{});
        }
    }

    /// Codes [frames, 10] of a voice reference: WAV bytes (any rate, resampled as torchaudio does), or samples.
    pub fn encodeWav(t: *Tts, bytes: []const u8) ![][10]i32 {
        return sched.encodeWav(Binding{ .t = t }, t.gpa, bytes);
    }

    pub fn encodeSamples(t: *Tts, samples: []const f32, rate: u32) ![][10]i32 {
        return sched.encodeSamples(Binding{ .t = t }, t.gpa, samples, rate);
    }

    /// Decode frames [n, 11] (host) to samples [n * 2048] (host), from a fresh codec state.
    pub fn decodeAll(t: *Tts, frames: []const [W]i32, out: []f32) !void {
        try t.c.reset(t.cs);
        var fb = try cuda.DeviceBuffer.alloc(&t.e.driver, @max(frames.len, 1) * W * 4);
        defer fb.free();
        try fb.upload(0, std.mem.sliceAsBytes(frames));
        var done: usize = 0;
        while (done < frames.len) {
            const n = @min(t.max_chunk, frames.len - done);
            try t.c.decode(t.cs, fb.ptr + done * W * 4, n, t.audio_dev.ptr);
            try t.waiter.synchronize(t.cs);
            try t.audio_dev.download(0, std.mem.sliceAsBytes(out[done * codec_.samples_per_frame ..][0 .. n * codec_.samples_per_frame]));
            done += n;
        }
    }

    /// Start decoding frames_out rows [from, from + n) asynchronously on the codec stream.
    pub fn decodeStart(t: *Tts, from: usize, n: usize) !void {
        std.debug.assert(n > 0 and n <= t.max_chunk);
        try t.c.decode(t.cs, t.e.frames_out + from * W * 4, n, t.audio_dev.ptr);
    }

    /// Wait for the in-flight codec stream started by `decodeStart`, download via GB10 bounce, and hand to `sink`.
    pub fn decodeFinish(t: *Tts, n: usize, sink: Sink) !void {
        try t.waiter.synchronize(t.cs);
        const out = t.audio_host[0 .. n * codec_.samples_per_frame];
        try t.audio_dev.download(0, std.mem.sliceAsBytes(out));
        try sink.audio(sink.ctx, out);
    }

    /// Decode frames_out rows [from, to) of the current request on the codec stream and hand the samples to the sink.
    pub fn flush(t: *Tts, from: usize, to: usize, sink: Sink) !void {
        return sched.flush(Binding{ .t = t }, t.max_chunk, from, to, sink);
    }

    /// Generate and stream: returns the frames (caller frees) and the stats.
    pub fn speak(t: *Tts, io: std.Io, rows: []const [W]i32, smp: eng.Sampling, max_frames: usize, so: StreamOptions, sink: Sink) !struct { frames: [][W]i32, stats: Stats } {
        const r = try sched.speak(Binding{ .t = t }, .overlap_next_burst, t.gpa, io, rows, smp, max_frames, so, sink);
        return .{ .frames = r.frames, .stats = r.stats };
    }
};

/// The codec alone, without the backbone: voice references to codes, and frames to audio for --codec-check.
pub const CodecOnly = struct {
    gpa: std.mem.Allocator,
    driver: cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    waiter: cuda.host_wait.Waiter = .{},
    k: *kern.Kernels,
    c: *codec_.Codec,
    bufs: std.ArrayList(cuda.DeviceBuffer),

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*CodecOnly {
        const o = try gpa.create(CodecOnly);
        errdefer gpa.destroy(o);
        o.gpa = gpa;
        o.waiter = .{};
        o.bufs = .empty;
        o.driver = try cuda.Driver.open();
        errdefer o.driver.close();
        o.ctx = try cuda.Context.init(&o.driver, 0);
        errdefer o.ctx.deinit();
        o.stream = try cuda.Stream.init(&o.driver, true);
        errdefer o.stream.deinit();
        errdefer o.waiter.deinit();
        o.k = try gpa.create(kern.Kernels);
        errdefer gpa.destroy(o.k);
        o.k.* = try kern.Kernels.load(&o.driver, &o.ctx);
        errdefer o.k.unload();
        o.c = try codec_.Codec.load(gpa, io, &o.driver, o.k, path, .{});
        return o;
    }

    pub fn close(o: *CodecOnly) void {
        o.waiter.deinit();
        for (o.bufs.items) |*b| b.free();
        o.bufs.deinit(o.gpa);
        o.c.destroy();
        o.k.unload();
        o.gpa.destroy(o.k);
        o.stream.deinit();
        o.ctx.deinit();
        o.driver.close();
        o.gpa.destroy(o);
    }

    pub fn buffer(o: *CodecOnly, bytes: usize) !u64 {
        var b = try cuda.DeviceBuffer.alloc(&o.driver, @max(bytes, 256));
        errdefer b.free();
        try o.bufs.append(o.gpa, b);
        return b.ptr;
    }

    pub fn upload(o: *CodecOnly, dst: u64, bytes: []const u8) !void {
        var b: cuda.DeviceBuffer = .{ .d = &o.driver, .ptr = dst, .len = bytes.len, .borrowed = true };
        try b.upload(0, bytes);
    }

    /// Waits for the stream, then copies device bytes at `src` out.
    pub fn download(o: *CodecOnly, src: u64, out: []u8) !void {
        try o.waiter.synchronize(o.stream);
        var b: cuda.DeviceBuffer = .{ .d = &o.driver, .ptr = src, .len = out.len, .borrowed = true };
        try b.download(0, out);
    }

    pub fn sync(o: *CodecOnly) !void {
        try o.waiter.synchronize(o.stream);
    }

    pub fn reset(o: *CodecOnly) !void {
        try o.c.reset(o.stream);
    }

    /// Enqueue the decode of `nf` device frames [nf, 11] into nf * 2048 fp32 samples at `audio`.
    pub fn decode(o: *CodecOnly, frames: u64, nf: usize, audio: u64) !void {
        try o.c.decode(o.stream, frames, nf, audio);
    }

    pub fn encode(o: *CodecOnly, x44: []const f32) ![][10]i32 {
        return o.c.encode(o.stream, x44);
    }

    pub fn weightBytes(o: *const CodecOnly) usize {
        return o.c.w.bytes;
    }

    pub fn setProbe(o: *CodecOnly, p: ?codec_.Probe) void {
        o.c.probe = p;
    }
};

test "drama3 Tts.releaseOwned drains WFE waiter strictly before stream destroy" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var mem: [64]u8 align(16) = @splat(0);
        var syncs: usize = 0;
        var host_frees: usize = 0;
        var destroyed: bool = false;
        var sync_after_destroy: usize = 0;
        var host_free_after_destroy: usize = 0;
        var syncs_at_destroy: usize = 0;
        var host_frees_at_destroy: usize = 0;
        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) abi.Result {
            out.* = &mem;
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            if (destroyed) host_free_after_destroy += 1;
            host_frees += 1;
            return abi.success;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            if (destroyed) sync_after_destroy += 1;
            syncs += 1;
            return abi.success;
        }
        fn destroyStream(_: abi.Stream) callconv(.c) abi.Result {
            syncs_at_destroy = syncs;
            host_frees_at_destroy = host_frees;
            destroyed = true;
            return abi.success;
        }
    };
    Fake.syncs = 0;
    Fake.host_frees = 0;
    Fake.destroyed = false;
    Fake.sync_after_destroy = 0;
    Fake.host_free_after_destroy = 0;
    Fake.syncs_at_destroy = 0;
    Fake.host_frees_at_destroy = 0;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuStreamDestroy_v2 = Fake.destroyStream;
    const c = try t.allocator.create(codec_.Codec);
    c.* = undefined;
    c.gpa = t.allocator;
    c.owns_weights = false;
    c.root = null;
    c.refs = .init(1);
    c.bufs = .empty;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x79) };
    const marker = try cuda.HostBuffer.alloc(&d, 64);
    const tts = try t.allocator.create(Tts);
    tts.* = .{
        .gpa = t.allocator,
        .e = undefined,
        .c = c,
        .cs = stream,
        .waiter = .{ .buf = marker, .seq = 5, .refused = true, .pending = stream },
        .audio_dev = .{ .d = &d, .ptr = 0, .len = 0, .borrowed = true },
        .audio_host = try t.allocator.alloc(f32, 0),
        .max_chunk = 1,
    };
    tts.releaseOwned();
    try t.expect(Fake.destroyed);
    try t.expectEqual(@as(usize, 2), Fake.syncs_at_destroy);
    try t.expectEqual(@as(usize, 2), Fake.syncs);
    try t.expectEqual(@as(usize, 1), Fake.host_frees_at_destroy);
    try t.expectEqual(@as(usize, 1), Fake.host_frees);
    try t.expectEqual(@as(usize, 0), Fake.sync_after_destroy);
    try t.expectEqual(@as(usize, 0), Fake.host_free_after_destroy);
}
