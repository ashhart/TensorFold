//! libtfvideo (tf_video.c over FFmpeg 9.0.2), loaded on the first video: stream facts as PyAV reads them, RGB frames.
const std = @import("std");
const builtin = @import("builtin");

pub const Info = extern struct {
    frames: i64,
    rate_num: c_int,
    rate_den: c_int,
    width: c_int,
    height: c_int,
    counted: c_int,
};
const FrameFn = *const fn (
    ctx: ?*anyopaque,
    k: c_int,
    index: c_int,
    rgb: [*]const u8,
    width: c_int,
    height: c_int,
    stride: c_int,
) callconv(.c) c_int;

const Fns = struct {
    open: *const fn ([*]const u8, usize, *?*anyopaque, *Info) callconv(.c) c_int,
    frames: *const fn (*anyopaque, [*]const c_int, c_int, FrameFn, ?*anyopaque) callconv(.c) c_int,
    close: *const fn (*anyopaque) callconv(.c) void,
    version: *const fn () callconv(.c) [*:0]const u8,
};

/// The encoder ABI an older libtfvideo may not carry: looked up apart from the decoder's, so decode never regresses.
const EncFns = struct {
    open: *const fn (*?*anyopaque, *const EncOptionsBlob) callconv(.c) c_int,
    frame: *const fn (*anyopaque, [*]const u8, usize) callconv(.c) c_int,
    finish: *const fn (*anyopaque, *?[*]u8, *usize) callconv(.c) c_int,
    free_buf: *const fn (?[*]u8) callconv(.c) void,
    close: *const fn (*anyopaque) callconv(.c) void,
};

/// Optional AV encoder symbols; older libtfvideo builds lacking audio muxing keep video-only working.
const AudioEncFns = struct {
    open_av: *const fn (*?*anyopaque, *const EncAvOptionsBlob) callconv(.c) c_int,
    audio_f32: *const fn (*anyopaque, ?[*]const f32, usize) callconv(.c) c_int,
};

/// tf_video_enc_options in tf_video_enc.h: six ints in C's order.
const EncOptionsBlob = extern struct {
    width: c_int,
    height: c_int,
    fps_num: c_int,
    fps_den: c_int,
    container: c_int,
    quality: c_int,
};

/// tf_video_enc_av_options in tf_video_enc.h: video options plus audio rate, channels, bitrate.
const EncAvOptionsBlob = extern struct {
    width: c_int,
    height: c_int,
    fps_num: c_int,
    fps_den: c_int,
    container: c_int,
    quality: c_int,
    sample_rate: c_int,
    channels: c_int,
    audio_bitrate: c_int,
};

/// Beside the server (zig-out/native/lib, where `zig build video` installs it), then the loader's own search path.
const names: []const [:0]const u8 = if (builtin.os.tag == .macos)
    &.{ "@executable_path/../lib/libtfvideo.dylib", "libtfvideo.dylib" }
else if (builtin.os.tag == .windows)
    &.{"tfvideo.dll"}
else
    &.{"libtfvideo.so"};

const DecoderLib = struct { base: Fns, bounded: ?BoundedFns };

var lib: ?DecoderLib = null;
var library: ?@import("sys").DynLib = null;
var enc_fns: ?EncFns = null;
var enc_missing = false;
var audio_enc_fns: ?AudioEncFns = null;
var audio_enc_missing = false;
var lib_failed = false;
var lib_mutex: std.atomic.Mutex = .unlocked;

fn load() ?DecoderLib {
    while (!lib_mutex.tryLock()) std.atomic.spinLoopHint();
    defer lib_mutex.unlock();
    if (lib) |l| return l;
    if (lib_failed) return null;
    lib_failed = true;
    var dl = (if (builtin.os.tag == .linux) linux: {
        const paths = @import("sys").optional_libraries.video_library;
        var buffer: [std.fs.max_path_bytes]u8 = undefined;
        break :linux paths.open(std.heap.page_allocator, @import("sys"), paths.executableDir(&buffer));
    } else for (names) |name| {
        break @import("sys").DynLib.open(name) catch continue;
    } else null) orelse {
        @import("sys").optional_libraries.warn(.video);
        return null;
    };
    var f: Fns = undefined;
    const info = @typeInfo(Fns).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(f, name) = dl.lookup(T, "tf_video_" ++ name) orelse {
            dl.close();
            @import("sys").optional_libraries.warn(.video);
            return null;
        };
    }
    const loaded: DecoderLib = .{ .base = f, .bounded = BoundedFns.lookup(&dl) };
    lib_failed = false;
    library = dl;
    lib = loaded;
    return loaded;
}

/// The encoder's five symbols, resolved on first use: a library from before this slice lacks them, and says so.
fn encFns() EncError!EncFns {
    _ = load() orelse return error.NoLibrary;
    while (!lib_mutex.tryLock()) std.atomic.spinLoopHint();
    defer lib_mutex.unlock();
    if (enc_fns) |f| return f;
    if (enc_missing) return error.EncoderUnavailable;
    const dl: *@import("sys").DynLib = if (library) |*l| l else return error.EncoderUnavailable;
    var f: EncFns = undefined;
    const info = @typeInfo(EncFns).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(f, name) = dl.lookup(T, "tf_video_enc_" ++ name) orelse {
            enc_missing = true;
            return error.EncoderUnavailable;
        };
    }
    enc_fns = f;
    return f;
}

/// Optional AV symbols, looked up lazily so older libtfvideo libraries still serve video-only encode.
fn audioEncFns() EncError!AudioEncFns {
    _ = try encFns();
    while (!lib_mutex.tryLock()) std.atomic.spinLoopHint();
    defer lib_mutex.unlock();
    if (audio_enc_fns) |f| return f;
    if (audio_enc_missing) return error.EncoderUnavailable;
    const dl: *@import("sys").DynLib = if (library) |*l| l else return error.EncoderUnavailable;
    var f: AudioEncFns = undefined;
    const info = @typeInfo(AudioEncFns).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(f, name) = dl.lookup(T, "tf_video_enc_" ++ name) orelse {
            audio_enc_missing = true;
            return error.EncoderUnavailable;
        };
    }
    audio_enc_fns = f;
    return f;
}

/// The FFmpeg release the loaded library was built against, or null when it can't be loaded.
pub fn version() ?[]const u8 {
    const loaded = load() orelse return null;
    return std.mem.span(loaded.base.version());
}

pub const DecodeLimits = extern struct { side: u32, pixels: u32, packets: u32 };
pub const sequence_limits: DecodeLimits = .{ .side = 1920, .pixels = 1920 * 1080, .packets = 1024 };
const OpenBounded = *const fn ([*]const u8, usize, *const DecodeLimits, *?*anyopaque, *Info) callconv(.c) c_int;

const Timestamps = *const fn (*anyopaque) callconv(.c) ?[*]const f64;
const BoundedFns = struct {
    open: OpenBounded,
    timestamps: Timestamps,

    fn lookup(dl: *@import("sys").DynLib) ?BoundedFns {
        return .{
            .open = dl.lookup(OpenBounded, "tf_video_open_bounded") orelse return null,
            .timestamps = dl.lookup(Timestamps, "tf_video_timestamps") orelse return null,
        };
    }
};

/// Old runtime libraries keep their existing decoder, but cannot serve this opt-in bounded path.
pub fn boundedAvailable() bool {
    const loaded = load() orelse return false;
    return loaded.bounded != null;
}

/// Returns whether `libtfvideo` is loaded and exposes the audio-video MP4 encoder symbols.
pub fn audioEncoderAvailable() bool {
    _ = audioEncFns() catch return false;
    return true;
}

/// Checks that `libtfvideo` is loaded and exposes the audio-video MP4 encoder symbols.
pub fn requireAudioEncoder() EncError!void {
    _ = try audioEncFns();
}

pub const Error = error{ NoLibrary, NoBoundedDecoder, Invalid, NoStream, NoDecoder, OutOfMemory, Decode, Short, Stopped, VideoWorkLimit, VideoTiming };

fn err(rc: c_int) Error {
    return switch (rc) {
        -2 => error.NoStream,
        -3 => error.NoDecoder,
        -4 => error.OutOfMemory,
        -5 => error.Decode,
        -6 => error.Short,
        -7 => error.Stopped,
        -8 => error.VideoWorkLimit,
        -9 => error.VideoTiming,
        else => error.Invalid,
    };
}

/// An open container over bytes the caller keeps alive until `close`.
pub const Video = struct {
    handle: *anyopaque,
    info: Info,
    fns: Fns,
    times: []const f64 = &.{}, // borrowed from a bounded decoder until close

    pub fn open(bytes: []const u8) Error!Video {
        const f = (load() orelse return error.NoLibrary).base;
        var h: ?*anyopaque = null;
        var info: Info = undefined;
        const rc = f.open(bytes.ptr, bytes.len, &h, &info);
        if (rc != 0) return err(rc);
        return .{ .handle = h.?, .info = info, .fns = f };
    }

    pub fn openBounded(bytes: []const u8, limits: DecodeLimits) Error!Video {
        const loaded = load() orelse return error.NoLibrary;
        const f = loaded.base;
        const bounded = loaded.bounded orelse return error.NoBoundedDecoder;
        var h: ?*anyopaque = null;
        var info: Info = undefined;
        const rc = bounded.open(bytes.ptr, bytes.len, &limits, &h, &info);
        if (rc != 0) return err(rc);
        const handle = h orelse return error.Invalid;
        errdefer f.close(handle);
        if (info.frames <= 0 or info.frames > limits.packets) return error.VideoTiming;
        const times = bounded.timestamps(handle) orelse return error.VideoTiming;
        return .{ .handle = handle, .info = info, .fns = f, .times = times[0..@intCast(info.frames)] };
    }

    pub fn close(v: Video) void {
        v.fns.close(v.handle);
    }

    /// The frames at `indices` (ascending, distinct), each to `sink.take(k, rgb, width, height, stride)` in order.
    pub fn frames(v: Video, indices: []const u32, sink: anytype) anyerror!void {
        const S = @TypeOf(sink);
        const Ctx = struct { sink: S, failure: ?anyerror = null };
        var ctx: Ctx = .{ .sink = sink };
        const cb = struct {
            fn take(
                p: ?*anyopaque,
                k: c_int,
                _: c_int,
                rgb: [*]const u8,
                w: c_int,
                h: c_int,
                stride: c_int,
            ) callconv(.c) c_int {
                const c: *Ctx = @ptrCast(@alignCast(p.?));
                if (k < 0 or w <= 0 or h <= 0 or stride < @as(i64, w) * 3) {
                    c.failure = error.Decode;
                    return 1;
                }
                const n: usize = @as(usize, @intCast(stride)) * @as(usize, @intCast(h));
                c.sink.take(@intCast(k), rgb[0..n], @intCast(w), @intCast(h), @intCast(stride)) catch |e| {
                    c.failure = e;
                    return 1;
                };
                return 0;
            }
        }.take;
        const idx = try std.heap.page_allocator.alloc(c_int, indices.len);
        defer std.heap.page_allocator.free(idx);
        for (idx, indices) |*d, s| d.* = @intCast(s);
        const rc = v.fns.frames(v.handle, idx.ptr, @intCast(idx.len), cb, &ctx);
        if (ctx.failure) |e| return e;
        if (rc < 0) return err(rc);
        if (rc != indices.len) return error.Short;
    }
};

/// The container `Encoder.open` muxes into: mp4 (H.264/AV1) or webm (VP9/VP8), permissive encoders only.
pub const Container = enum(c_int) { mp4 = 0, webm = 1 };

pub const EncoderOptions = struct {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32 = 1,
    container: Container = .mp4,
    /// 0 keeps the encoder's default; 1..100 asks for a lower CRF (higher quality) where the encoder takes one.
    quality: u8 = 0,
};

/// PCM float32 audio stream parameters for `Encoder.openWithAudio` (MP4 + built-in AAC).
pub const AudioOptions = struct {
    sample_rate: u32 = 48000,
    channels: u8 = 2,
    /// 0 uses the encoder default (192 kbps stereo, 128 kbps mono).
    bitrate: u32 = 0,
};

/// `EncoderUnavailable` means the loaded libtfvideo predates the encoder symbols; decode is untouched either way.
pub const EncError = error{
    NoLibrary,
    EncoderUnavailable,
    NoEncoder,
    GplEncoder,
    Invalid,
    OutOfMemory,
    State,
    Size,
    Encode,
};

fn encErr(rc: c_int) EncError {
    return switch (rc) {
        -2 => error.NoEncoder,
        -3 => error.OutOfMemory,
        -4 => error.State,
        -5 => error.Size,
        -6 => error.Encode,
        -7 => error.GplEncoder,
        else => error.Invalid,
    };
}

/// Width * height * 3 bytes, refused when a 32-bit usize cannot hold it.
pub fn frameBytes(width: u32, height: u32) EncError!usize {
    const pixels = std.math.mul(usize, width, height) catch return error.Invalid;
    return std.math.mul(usize, pixels, 3) catch return error.Invalid;
}

fn validate(options: EncoderOptions) EncError!EncOptionsBlob {
    if (options.width < 2 or options.height < 2 or options.width > 32768 or options.height > 32768) return error.Invalid;
    if ((options.width & 1) != 0 or (options.height & 1) != 0) return error.Invalid;
    const max_fps: u32 = @intCast(std.math.maxInt(c_int));
    if (options.fps_num == 0 or options.fps_num > max_fps) return error.Invalid;
    if (options.fps_den == 0 or options.fps_den > max_fps) return error.Invalid;
    if (options.quality > 100) return error.Invalid;
    return .{
        .width = @intCast(options.width),
        .height = @intCast(options.height),
        .fps_num = @intCast(options.fps_num),
        .fps_den = @intCast(options.fps_den),
        .container = @backingInt(options.container),
        .quality = options.quality,
    };
}

fn validateAv(options: EncoderOptions, audio: AudioOptions) EncError!EncAvOptionsBlob {
    const base = try validate(options);
    if (options.container != .mp4) return error.Invalid;
    if (audio.sample_rate < 8000 or audio.sample_rate > 96000) return error.Invalid;
    if (audio.channels < 1 or audio.channels > 2) return error.Invalid;
    if (audio.bitrate > 512000) return error.Invalid;
    return .{
        .width = base.width,
        .height = base.height,
        .fps_num = base.fps_num,
        .fps_den = base.fps_den,
        .container = base.container,
        .quality = base.quality,
        .sample_rate = @intCast(audio.sample_rate),
        .channels = audio.channels,
        .audio_bitrate = @intCast(audio.bitrate),
    };
}

/// One streaming RGB24 encoder: `open`, `writeRgb24Frame` per frame, `finish` once, `freeOutput`, then `deinit`.
pub const Encoder = struct {
    handle: *anyopaque,
    fns: EncFns,
    audio_fns: ?AudioEncFns = null,
    width: usize,
    height: usize,
    bytes: usize,
    audio_channels: usize = 0,
    closed: bool = false,

    pub fn open(options: EncoderOptions) EncError!Encoder {
        const blob = try validate(options);
        const bytes = try frameBytes(options.width, options.height);
        const f = try encFns();
        var handle: ?*anyopaque = null;
        const rc = f.open(&handle, &blob);
        if (rc != 0) return encErr(rc);
        return .{
            .handle = handle.?,
            .fns = f,
            .width = options.width,
            .height = options.height,
            .bytes = bytes,
        };
    }

    /// Opens an MP4 encoder with both RGB24 video and interleaved float32 AAC audio streams.
    pub fn openWithAudio(options: EncoderOptions, audio: AudioOptions) EncError!Encoder {
        const blob = try validateAv(options, audio);
        const bytes = try frameBytes(options.width, options.height);
        const f = try encFns();
        const af = try audioEncFns();
        var handle: ?*anyopaque = null;
        const rc = af.open_av(&handle, &blob);
        if (rc != 0) return encErr(rc);
        return .{
            .handle = handle.?,
            .fns = f,
            .audio_fns = af,
            .width = options.width,
            .height = options.height,
            .bytes = bytes,
            .audio_channels = audio.channels,
        };
    }

    /// One packed RGB24 frame: exactly width * height * 3 bytes, refused before reaching the library.
    pub fn writeRgb24Frame(e: *Encoder, rgb: []const u8) EncError!void {
        if (e.closed) return error.State;
        if (rgb.len != e.bytes) return error.Size;
        const rc = e.fns.frame(e.handle, rgb.ptr, rgb.len);
        if (rc != 0) return encErr(rc);
    }

    /// Writes interleaved float32 audio samples (`frames * channels` floats) to an AV encoder.
    pub fn writeAudioF32(e: *Encoder, interleaved: []const f32) EncError!void {
        if (e.closed) return error.State;
        const af = e.audio_fns orelse return error.State;
        if (e.audio_channels == 0 or interleaved.len % e.audio_channels != 0) return error.Size;
        const num_frames = interleaved.len / e.audio_channels;
        if (num_frames == 0) return;
        const rc = af.audio_f32(e.handle, interleaved.ptr, num_frames);
        if (rc != 0) return encErr(rc);
    }

    /// Flushes the encoder and muxer; the bytes are the library's until `freeOutput`, and a second call refuses.
    pub fn finish(e: *Encoder) EncError![]u8 {
        if (e.closed) return error.State;
        var buf: ?[*]u8 = null;
        var len: usize = 0;
        const rc = e.fns.finish(e.handle, &buf, &len);
        if (rc != 0) return encErr(rc);
        return (buf orelse return error.Encode)[0..len];
    }

    /// Releases bytes `finish` returned; call it before `deinit` (the library stays loaded either way).
    pub fn freeOutput(e: *Encoder, bytes: []u8) void {
        e.fns.free_buf(bytes.ptr);
    }

    /// Idempotent: closes a partial or finished handle and frees everything the encoder kept.
    pub fn deinit(e: *Encoder) void {
        if (e.closed) return;
        e.fns.close(e.handle);
        e.closed = true;
    }
};
