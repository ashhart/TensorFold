//! Encoded speech replies from mono PCM16: MP3, Ogg Opus and AAC through libraries loaded on first use.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const log = @import("log.zig");
const loadDynLib = @import("jpeg_out.zig").loadDynLib;
const Allocator = std.mem.Allocator;

pub const Codec = enum { mp3, opus, aac };
pub const Error = error{ OutOfMemory, NoLibrary, EncodeFailed };

const Gfp = ?*anyopaque;
const Lame = struct {
    lame_init: *const fn () callconv(.c) Gfp,
    lame_set_in_samplerate: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_set_num_channels: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_set_mode: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_set_brate: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_set_quality: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_set_bWriteVbrTag: *const fn (Gfp, c_int) callconv(.c) c_int,
    lame_init_params: *const fn (Gfp) callconv(.c) c_int,
    lame_encode_buffer: *const fn (Gfp, [*]const i16, ?[*]const i16, c_int, [*]u8, c_int) callconv(.c) c_int,
    lame_encode_flush: *const fn (Gfp, [*]u8, c_int) callconv(.c) c_int,
    lame_close: *const fn (Gfp) callconv(.c) c_int,
};

pub const Opus = struct {
    opus_encoder_create: *const fn (i32, c_int, c_int, *c_int) callconv(.c) ?*anyopaque,
    opus_encoder_ctl: *const fn (?*anyopaque, c_int, ...) callconv(.c) c_int,
    opus_encode: *const fn (?*anyopaque, [*]const i16, c_int, [*]u8, i32) callconv(.c) i32,
    opus_encoder_destroy: *const fn (?*anyopaque) callconv(.c) void,
};

fn Slot(comptime T: type) type {
    return union(enum) { unknown, missing, ready: T };
}

/// libfdk-aac's buffer list: `numBufs` buffers with their identifiers, byte sizes and element sizes.
const BufDesc = extern struct { numBufs: c_int, bufs: [*]?*anyopaque, bufferIdentifiers: [*]c_int, bufSizes: [*]c_int, bufElSizes: [*]c_int };
const InArgs = extern struct { numInSamples: c_int, numAncBytes: c_int = 0 };
const OutArgs = extern struct { numOutBytes: c_int = 0, numInSamples: c_int = 0, numAncBytes: c_int = 0, bitResState: c_int = 0 };
const Aac = struct {
    aacEncOpen: *const fn (*?*anyopaque, c_uint, c_uint) callconv(.c) c_int,
    aacEncClose: *const fn (*?*anyopaque) callconv(.c) c_int,
    aacEncoder_SetParam: *const fn (?*anyopaque, c_int, c_uint) callconv(.c) c_int,
    aacEncEncode: *const fn (?*anyopaque, ?*const BufDesc, ?*const BufDesc, ?*const InArgs, ?*OutArgs) callconv(.c) c_int,
};

var lame: Slot(Lame) = .unknown;
var opus: Slot(Opus) = .unknown;
var fdk: Slot(Aac) = .unknown;
var mutex: std.Io.Mutex = .init;

fn lameFns(a: Allocator) ?Lame {
    const io = log.io();
    mutex.lockUncancelable(io);
    defer mutex.unlock(io);
    if (lame == .unknown) lame = if (loadDynLib(Lame, .mp3lame, a)) |f| .{ .ready = f } else .missing;
    return if (lame == .ready) lame.ready else null;
}

fn opusFns(a: Allocator) ?Opus {
    const io = log.io();
    mutex.lockUncancelable(io);
    defer mutex.unlock(io);
    if (opus == .unknown) opus = if (loadDynLib(Opus, .opus, a)) |f| .{ .ready = f } else .missing;
    return if (opus == .ready) opus.ready else null;
}

fn aacFns(a: Allocator) ?Aac {
    const io = log.io();
    mutex.lockUncancelable(io);
    defer mutex.unlock(io);
    if (fdk == .unknown) fdk = if (loadDynLib(Aac, .fdkaac, a)) |f| .{ .ready = f } else .missing;
    return if (fdk == .ready) fdk.ready else null;
}

/// Tests: answer as a machine without any of the three libraries does, whatever this one has.
pub fn pretendMissing() void {
    const io = log.io();
    mutex.lockUncancelable(io);
    defer mutex.unlock(io);
    lame = .missing;
    opus = .missing;
    fdk = .missing;
}

/// Whether `codec`'s library loads here; the first call tries.
pub fn available(codec: Codec, a: Allocator) bool {
    return switch (codec) {
        .mp3 => lameFns(a) != null,
        .opus => opusFns(a) != null,
        .aac => aacFns(a) != null,
    };
}

/// What a request for a codec whose library is missing is told.
pub fn missing(codec: Codec) []const u8 {
    return sys.optional_libraries.spec(switch (codec) {
        .opus => .opus,
        .aac => .fdkaac,
        else => .mp3lame,
    }).message;
}

pub fn encode(a: Allocator, codec: Codec, pcm: []const i16, sample_rate: u32) Error![]u8 {
    return switch (codec) {
        .mp3 => mp3(a, pcm, sample_rate),
        .opus => oggOpus(a, pcm, sample_rate),
        .aac => aacAdts(a, pcm, sample_rate),
    };
}

/// AAC-LC at 96 kbit/s, mono, in ADTS frames (each frame its own header, so the bytes play as they are).
fn aacAdts(a: Allocator, pcm: []const i16, sample_rate: u32) Error![]u8 {
    const f = aacFns(a) orelse return error.NoLibrary;
    var h: ?*anyopaque = null;
    if (f.aacEncOpen(&h, 0, 1) != 0) return error.EncodeFailed;
    defer _ = f.aacEncClose(&h);
    // aacenc_lib.h: the object type (2: AAC-LC), bit rate, sample rate, channel mode (1: mono), transport (2: ADTS)
    const params = [_][2]c_uint{ .{ 0x0100, 2 }, .{ 0x0101, 96000 }, .{ 0x0103, sample_rate }, .{ 0x0106, 1 }, .{ 0x0300, 2 } };
    for (params) |p| if (f.aacEncoder_SetParam(h, @intCast(p[0]), p[1]) != 0) return error.EncodeFailed;
    if (f.aacEncEncode(h, null, null, null, null) != 0) return error.EncodeFailed;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var packet: [8192]u8 = undefined;
    var out_ptr: ?*anyopaque = &packet;
    var out_id: c_int = 3; // OUT_BITSTREAM_DATA
    var out_size: c_int = packet.len;
    var out_el: c_int = 1;
    const out_desc: BufDesc = .{ .numBufs = 1, .bufs = @ptrCast(&out_ptr), .bufferIdentifiers = @ptrCast(&out_id), .bufSizes = @ptrCast(&out_size), .bufElSizes = @ptrCast(&out_el) };
    var at: usize = 0;
    const eof = 0x0080; // AACENC_ENCODE_EOF: the flush is done
    while (true) {
        const left = pcm[at..];
        const step = @min(left.len, 1 << 20);
        var in_ptr: ?*anyopaque = @constCast(left.ptr);
        var in_id: c_int = 0; // IN_AUDIO_DATA
        var in_size: c_int = @intCast(step * 2);
        var in_el: c_int = 2;
        const in_desc: BufDesc = .{ .numBufs = 1, .bufs = @ptrCast(&in_ptr), .bufferIdentifiers = @ptrCast(&in_id), .bufSizes = @ptrCast(&in_size), .bufElSizes = @ptrCast(&in_el) };
        // -1 samples asks the encoder to flush what it still holds
        const in_args: InArgs = .{ .numInSamples = if (step == 0) -1 else @intCast(step) };
        var got: OutArgs = .{};
        const rc = f.aacEncEncode(h, &in_desc, &out_desc, &in_args, &got);
        if (rc == eof) break;
        if (rc != 0 or got.numOutBytes < 0 or got.numInSamples < 0) return error.EncodeFailed;
        try out.appendSlice(a, packet[0..@intCast(got.numOutBytes)]);
        at += @intCast(got.numInSamples);
        if (step > 0 and got.numInSamples == 0 and got.numOutBytes == 0) return error.EncodeFailed; // no progress
    }
    return out.toOwnedSlice(a);
}

/// Constant 128 kbit/s mono MPEG audio without a LAME tag frame, so equal samples give equal bytes.
fn mp3(a: Allocator, pcm: []const i16, sample_rate: u32) Error![]u8 {
    const f = lameFns(a) orelse return error.NoLibrary;
    if (pcm.len > std.math.maxInt(c_int) / 2) return error.EncodeFailed;
    const g = f.lame_init() orelse return error.EncodeFailed;
    defer _ = f.lame_close(g);
    const mono = 3; // MPEG_mode MONO
    if (f.lame_set_in_samplerate(g, @intCast(sample_rate)) < 0 or f.lame_set_num_channels(g, 1) < 0 or f.lame_set_mode(g, mono) < 0 or
        f.lame_set_brate(g, 128) < 0 or f.lame_set_quality(g, 2) < 0 or f.lame_set_bWriteVbrTag(g, 0) < 0 or f.lame_init_params(g) < 0)
        return error.EncodeFailed;
    // lame.h: the worst case is 1.25 * samples + 7200 bytes, and a flush needs 7200 more
    const out = try a.alloc(u8, pcm.len + pcm.len / 4 + 14400);
    errdefer a.free(out);
    var n: usize = 0;
    if (pcm.len > 0) {
        const got = f.lame_encode_buffer(g, pcm.ptr, null, @intCast(pcm.len), out.ptr, @intCast(out.len));
        if (got < 0) return error.EncodeFailed;
        n = @intCast(got);
    }
    const tail = f.lame_encode_flush(g, out.ptr + n, @intCast(out.len - n));
    if (tail < 0) return error.EncodeFailed;
    n += @intCast(tail);
    return a.realloc(out, n);
}

const opus_rate = 48000;
const frame = 960; // 20 ms at 48 kHz
const application_audio = 2049;
const set_bitrate = 4002;
const get_lookahead = 4027;
const serial = 0x5446_5353; // one logical stream a file: a fixed serial keeps equal samples as equal bytes

/// Ogg Opus (RFC 7845) at 64 kbit/s: the samples resampled to 48 kHz, 20 ms packets, about a second a page.
fn oggOpus(a: Allocator, pcm: []const i16, sample_rate: u32) Error![]u8 {
    return oggOpusWith(a, pcm, sample_rate, opusFns(a) orelse return error.NoLibrary);
}

/// The Ogg Opus packet loop over an injectable encoder table, so host tests run it without the library.
pub fn oggOpusWith(a: Allocator, pcm: []const i16, sample_rate: u32, f: Opus) Error![]u8 {
    const at48 = try resample(a, pcm, sample_rate, opus_rate);
    defer a.free(at48);
    var err: c_int = 0;
    const st = f.opus_encoder_create(opus_rate, 1, application_audio, &err) orelse return error.EncodeFailed;
    defer f.opus_encoder_destroy(st);
    var lookahead: i32 = 0;
    if (err != 0 or f.opus_encoder_ctl(st, set_bitrate, @as(c_int, 64000)) != 0 or f.opus_encoder_ctl(st, get_lookahead, &lookahead) != 0 or lookahead < 0)
        return error.EncodeFailed;
    const pre_skip: u16 = std.math.cast(u16, lookahead) orelse return error.EncodeFailed;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var head: [19]u8 = undefined;
    @memcpy(head[0..8], "OpusHead");
    head[8] = 1; // version
    head[9] = 1; // channels
    std.mem.writeInt(u16, head[10..12], pre_skip, .little);
    std.mem.writeInt(u32, head[12..16], sample_rate, .little);
    std.mem.writeInt(u16, head[16..18], 0, .little); // output gain
    head[18] = 0; // mapping family: mono or stereo
    var seq: u32 = 0;
    try page(a, &out, 0x02, 0, &seq, &.{&head});
    const vendor = "TensorFold";
    var tags: [8 + 4 + vendor.len + 4]u8 = undefined;
    @memcpy(tags[0..8], "OpusTags");
    std.mem.writeInt(u32, tags[8..12], vendor.len, .little);
    @memcpy(tags[12..][0..vendor.len], vendor);
    std.mem.writeInt(u32, tags[12 + vendor.len ..][0..4], 0, .little); // no comments
    try page(a, &out, 0, 0, &seq, &.{&tags});

    // the encoder's delay is flushed with zeros: every sample must come back after the decoder drops pre_skip
    const total = at48.len + pre_skip;
    const packets = @max(1, (total + frame - 1) / frame);
    const a_page = 50;
    const store = try a.alloc(u8, a_page * 1275);
    defer a.free(store);
    var held: [a_page][]const u8 = undefined;
    var n_held: usize = 0;
    var used: usize = 0;
    var laced: usize = 0;
    var block: [frame]i16 = undefined;
    for (0..packets) |i| {
        const from = i * frame;
        // a flush packet can start at or past the resampled end: copy the samples that exist, zero the rest
        const have = if (from < at48.len) @min(frame, at48.len - from) else 0;
        if (have > 0) @memcpy(block[0..have], at48[from..][0..have]);
        @memset(block[have..], 0);
        const got = f.opus_encode(st, &block, frame, store.ptr + used, 1275);
        if (got <= 0) return error.EncodeFailed;
        var packet = store[used..][0..@intCast(got)];
        // a page laces at most 255 values: a packet that would pass them starts the next page
        if (laced + laces(packet.len) > 255) {
            try page(a, &out, 0, i * frame, &seq, held[0..n_held]);
            std.mem.copyForwards(u8, store[0..packet.len], packet);
            packet = store[0..packet.len];
            n_held = 0;
            used = 0;
            laced = 0;
        }
        held[n_held] = packet;
        n_held += 1;
        used += packet.len;
        laced += laces(packet.len);
        const last = i + 1 == packets;
        if (n_held == a_page or last) {
            // a page's granule is the samples its last packet completes; the last page's ends the stream exactly
            const granule: u64 = if (last) total else (i + 1) * frame;
            try page(a, &out, if (last) 0x04 else 0, granule, &seq, held[0..n_held]);
            n_held = 0;
            used = 0;
            laced = 0;
        }
    }
    return out.toOwnedSlice(a);
}

/// The lacing values one packet takes: a 255 for each whole 255 bytes, then the rest (0 to 254).
fn laces(len: usize) usize {
    return len / 255 + 1;
}

/// One Ogg page holding whole packets (at most 255 lacing values).
fn page(a: Allocator, out: *std.ArrayList(u8), flags: u8, granule: u64, seq: *u32, packets: []const []const u8) Allocator.Error!void {
    var lacing: [255]u8 = undefined;
    var need: usize = 0;
    for (packets) |p| need += laces(p.len);
    std.debug.assert(need <= lacing.len); // oggOpusWith starts a new page before a packet would pass 255
    var n: usize = 0;
    for (packets) |p| {
        var left = p.len;
        while (left >= 255) : (left -= 255) {
            lacing[n] = 255;
            n += 1;
        }
        lacing[n] = @intCast(left);
        n += 1;
    }
    const start = out.items.len;
    try out.appendSlice(a, "OggS");
    try out.append(a, 0); // stream structure version
    try out.append(a, flags);
    var word: [8]u8 = undefined;
    std.mem.writeInt(u64, &word, granule, .little);
    try out.appendSlice(a, &word);
    std.mem.writeInt(u32, word[0..4], serial, .little);
    try out.appendSlice(a, word[0..4]);
    std.mem.writeInt(u32, word[0..4], seq.*, .little);
    try out.appendSlice(a, word[0..4]);
    try out.appendSlice(a, &.{ 0, 0, 0, 0 }); // the checksum, filled below
    try out.append(a, @intCast(n));
    try out.appendSlice(a, lacing[0..n]);
    for (packets) |p| try out.appendSlice(a, p);
    std.mem.writeInt(u32, out.items[start + 22 ..][0..4], crc(out.items[start..]), .little);
    seq.* += 1;
}

/// Ogg's checksum: CRC-32 with polynomial 0x04c11db7, most significant bit first, no reflection, zero start and end.
pub fn crc(bytes: []const u8) u32 {
    var c: u32 = 0;
    for (bytes) |b| c = (c << 8) ^ crc_table[(c >> 24) ^ b];
    return c;
}

const crc_table = table: {
    @setEvalBranchQuota(10_000);
    var t: [256]u32 = undefined;
    for (&t, 0..) |*e, i| {
        var r: u32 = @as(u32, i) << 24;
        for (0..8) |_| r = if (r & 0x8000_0000 != 0) (r << 1) ^ 0x04c1_1db7 else r << 1;
        e.* = r;
    }
    break :table t;
};

const taps = 32;

/// `pcm` at rate `from` as samples at rate `to`: a Kaiser-windowed sinc below the lower Nyquist, 32 taps a sample.
pub fn resample(a: Allocator, pcm: []const i16, from: u32, to: u32) Allocator.Error![]i16 {
    if (from == to) return a.dupe(i16, pcm);
    const g = std.math.gcd(from, to);
    const up: u64 = to / g; // output samples for every `down` input samples
    const down: u64 = from / g;
    const n_out: usize = @intCast((@as(u64, pcm.len) * up + down - 1) / down);
    const out = try a.alloc(i16, n_out);
    errdefer a.free(out);
    // one filter a phase: output j reads the input around j * down / up
    const coef = try a.alloc(f32, @intCast(up * taps));
    defer a.free(coef);
    const cutoff: f64 = @min(1.0, @as(f64, @floatFromInt(to)) / @as(f64, @floatFromInt(from)));
    for (0..@intCast(up)) |phase| {
        const frac = @as(f64, @floatFromInt(phase)) / @as(f64, @floatFromInt(up));
        var sum: f64 = 0;
        var row: [taps]f64 = undefined;
        for (&row, 0..) |*h, k| {
            const x = @as(f64, @floatFromInt(@as(i64, @intCast(k)) - taps / 2 + 1)) - frac;
            h.* = cutoff * sinc(cutoff * x) * kaiser(x / (taps / 2));
            sum += h.*;
        }
        for (row, 0..) |h, k| coef[phase * taps + k] = @floatCast(h / sum);
    }
    for (out, 0..) |*o, j| {
        const at = @as(u64, j) * down;
        const base: i64 = @intCast(at / up);
        const h = coef[@intCast((at % up) * taps)..][0..taps];
        var acc: f32 = 0;
        for (h, 0..) |c, k| {
            const i = base + @as(i64, @intCast(k)) - taps / 2 + 1;
            if (i >= 0 and i < pcm.len) acc += c * @as(f32, @floatFromInt(pcm[@intCast(i)]));
        }
        o.* = @intFromFloat(std.math.clamp(@round(acc), -32768, 32767));
    }
    return out;
}

fn sinc(x: f64) f64 {
    if (x == 0) return 1;
    const y = std.math.pi * x;
    return @sin(y) / y;
}

/// A Kaiser window (beta 8) on [-1, 1], zero outside.
fn kaiser(x: f64) f64 {
    if (@abs(x) >= 1) return 0;
    return bessel0(8.0 * @sqrt(1 - x * x)) / bessel0(8.0);
}

fn bessel0(x: f64) f64 {
    var sum: f64 = 1;
    var term: f64 = 1;
    var k: f64 = 1;
    while (term > 1e-12 * sum) : (k += 1) {
        term *= (x / (2 * k)) * (x / (2 * k));
        sum += term;
    }
    return sum;
}

test "the Ogg checksum of a known page" {
    // RFC 3533's parameters: the check value of "123456789" under CRC-32/MPEG-2 without its start and end inversions
    try std.testing.expectEqual(@as(u32, 0x89a1897f), crc("123456789"));
}

test "a page laces a 600-byte packet as 255, 255, 90 and carries its own checksum" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var seq: u32 = 7;
    const packet: [600]u8 = @splat(0xab);
    try page(a, &out, 0x04, 12345, &seq, &.{&packet});
    try std.testing.expectEqualSlices(u8, "OggS", out.items[0..4]);
    try std.testing.expectEqual(@as(u8, 0x04), out.items[5]);
    try std.testing.expectEqual(@as(u64, 12345), std.mem.readInt(u64, out.items[6..14], .little));
    try std.testing.expectEqual(@as(u32, 7), std.mem.readInt(u32, out.items[18..22], .little));
    try std.testing.expectEqualSlices(u8, &.{ 3, 255, 255, 90 }, out.items[26..30]);
    try std.testing.expectEqual(@as(usize, 30 + 600), out.items.len);
    try std.testing.expectEqual(@as(u32, 8), seq);
    const stored = std.mem.readInt(u32, out.items[22..26], .little);
    @memset(out.items[22..26], 0);
    try std.testing.expectEqual(crc(out.items), stored);
}

test "resampling 44.1 kHz to 48 kHz keeps a 1 kHz tone's level and length" {
    const a = std.testing.allocator;
    var x: [4410]i16 = undefined;
    for (&x, 0..) |*v, i| v.* = @intFromFloat(10000 * @sin(2 * std.math.pi * 1000.0 * @as(f64, @floatFromInt(i)) / 44100.0));
    const y = try resample(a, &x, 44100, 48000);
    defer a.free(y);
    try std.testing.expectEqual(@as(usize, 4800), y.len);
    // away from the ends, each output is the tone at its own time, within the filter's ripple
    for (y[200..4600], 200..) |v, j| {
        const want = 10000 * @sin(2 * std.math.pi * 1000.0 * @as(f64, @floatFromInt(j)) / 48000.0);
        try std.testing.expect(@abs(@as(f64, @floatFromInt(v)) - want) < 30);
    }
    const same = try resample(a, &x, 48000, 48000);
    defer a.free(same);
    try std.testing.expectEqualSlices(i16, &x, same);
}

test "without the libraries each lossy codec is unavailable and names the library to install" {
    pretendMissing();
    for ([_]Codec{ .mp3, .opus, .aac }, [_][]const u8{ "libmp3lame", "libopus", "libfdk-aac" }) |codec, lib| {
        try std.testing.expect(!available(codec, std.testing.allocator));
        try std.testing.expect(std.mem.indexOf(u8, missing(codec), lib) != null);
        try std.testing.expectError(error.NoLibrary, encode(std.testing.allocator, codec, &.{ 1, 2, 3 }, 44100));
    }
}

/// Zig 0.17's LLVM backend has no C va_list for Win64 or aarch64 Linux, so a variadic fake cannot read its arguments.
pub const c_varargs_unreadable = builtin.os.tag == .windows or
    (builtin.cpu.arch == .aarch64 and builtin.os.tag == .linux and builtin.zig_backend == .stage2_llvm);

test "opus flush padding copies only existing samples, never slicing past the resampled end" {
    if (comptime c_varargs_unreadable) return error.SkipZigTest;
    const a = std.testing.allocator;
    var calls: usize = 0;
    var blocks: [8][frame]i16 = undefined;
    const Fake = struct {
        var calls_ptr: ?*usize = null;
        var blocks_ptr: ?*[8][frame]i16 = null;
        var lookahead: i32 = 312;
        fn create(_: i32, _: c_int, _: c_int, _: *c_int) callconv(.c) ?*anyopaque {
            return @ptrFromInt(0x1000);
        }
        // production calls ctl(st, get_lookahead, *i32); the variadic shim reads that pointer as the encoder does
        fn ctl(_: ?*anyopaque, request: c_int, ...) callconv(.c) c_int {
            var ap = @cVaStart();
            defer @cVaEnd(&ap);
            if (request == get_lookahead) {
                const out = @cVaArg(&ap, ?*i32);
                out.?.* = lookahead;
            }
            return 0;
        }
        fn encode(st: ?*anyopaque, samples: [*]const i16, n: c_int, out: [*]u8, max: c_int) callconv(.c) i32 {
            _ = st;
            _ = max;
            const n_calls = calls_ptr.?;
            n_calls.* += 1;
            for (samples[0..@intCast(n)], 0..) |v, k| blocks_ptr.?[@intCast(n_calls.* - 1)][k] = v;
            // a 20 ms packet at 64 kbit/s is about 160 bytes; return a fixed small packet
            out[0] = @intCast(n_calls.*);
            return 160;
        }
        fn destroy(_: ?*anyopaque) callconv(.c) void {}
    };
    const f: Opus = .{ .opus_encoder_create = Fake.create, .opus_encoder_ctl = Fake.ctl, .opus_encode = Fake.encode, .opus_encoder_destroy = Fake.destroy };
    Fake.calls_ptr = &calls;
    Fake.blocks_ptr = &blocks;
    // 800 samples and 312 lookahead: two 960-sample packets, the second past the source (the old slice's fault)
    const pcm: [800]i16 = @splat(0x1234);
    const got = try oggOpusWith(a, &pcm, 48000, f);
    defer a.free(got);
    try std.testing.expectEqual(@as(usize, 2), calls);
    // packet 1 carries the real samples 0..959 of the source (800 real + 160 zeros)
    try std.testing.expectEqualSlices(i16, &pcm, blocks[0][0..800]);
    try std.testing.expectEqual(@as(i16, 0), blocks[0][800]);
    try std.testing.expectEqualSlices(i16, &.{ 0, 0 }, blocks[1][0..2]);
    // the Ogg pages carry the full 1112-sample granule on the last page
    try std.testing.expect(std.mem.indexOf(u8, got, "OggS") != null);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, got, "OggS")); // head, tags, one audio page
    // the last page's granule is the stream's full sample count (real + pre_skip)
    var scan: usize = 0;
    var last_granule: u64 = 0;
    while (std.mem.indexOfPos(u8, got, scan, "OggS")) |found| {
        last_granule = std.mem.readInt(u64, got[found + 6 ..][0..8], .little);
        scan = found + 4;
    }
    try std.testing.expectEqual(@as(u64, 800 + 312), last_granule);
    // zero-only trailing frame: 1 sample with 312 lookahead gives one packet of all zeros past sample 0
    var one: [1]i16 = .{7};
    calls = 0;
    const one_out = try oggOpusWith(a, &one, 48000, f);
    defer a.free(one_out);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(i16, 7), blocks[0][0]);
    try std.testing.expectEqual(@as(i16, 0), blocks[0][1]);
    // zero-length source still encodes one flush packet without a slice
    calls = 0;
    const none = try oggOpusWith(a, &.{}, 48000, f);
    defer a.free(none);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(i16, 0), blocks[0][0]);
    // 648 and 649 samples: the second packet starts at 960 past the end in one case only
    for ([_]usize{ 648, 649, 959, 960, 961 }) |n| {
        calls = 0;
        const buf = try a.alloc(i16, n);
        defer a.free(buf);
        @memset(buf, 0x2a);
        const o = try oggOpusWith(a, buf, 48000, f);
        defer a.free(o);
        const packets = (n + 312 + frame - 1) / frame;
        try std.testing.expectEqual(@as(usize, packets), calls);
        // each packet's real samples match the source at its offset; the rest are zeros
        var at: usize = 0;
        for (blocks[0..calls]) |b| {
            const real = @min(frame, n -| at);
            var k: usize = 0;
            while (k < real) : (k += 1) try std.testing.expectEqual(buf[at + k], b[k]);
            while (k < frame) : (k += 1) try std.testing.expectEqual(@as(i16, 0), b[k]);
            at += frame;
        }
    }
    // lookahead 0 (the fake's ctl leaves the read value at 0): one packet for 1 sample
    calls = 0;
    const Zero = struct {
        fn create(_: i32, _: c_int, _: c_int, _: *c_int) callconv(.c) ?*anyopaque {
            return @ptrFromInt(0x2000);
        }
        fn ctl(_: ?*anyopaque, _: c_int, ...) callconv(.c) c_int {
            return 0;
        }
        fn encode(st: ?*anyopaque, samples: [*]const i16, n: c_int, out: [*]u8, max: c_int) callconv(.c) i32 {
            _ = st;
            _ = max;
            const n_calls = Fake.calls_ptr.?;
            n_calls.* += 1;
            for (samples[0..@intCast(n)], 0..) |v, k| Fake.blocks_ptr.?[@intCast(n_calls.* - 1)][k] = v;
            out[0] = 0x50;
            return 64;
        }
        fn destroy(_: ?*anyopaque) callconv(.c) void {}
    };
    const fz: Opus = .{ .opus_encoder_create = Zero.create, .opus_encoder_ctl = Zero.ctl, .opus_encode = Zero.encode, .opus_encoder_destroy = Zero.destroy };
    // the encoder's lookahead read is ctl's job; a fake returning 0 in ctl leaves the local 0
    var one2: [1]i16 = .{9};
    const z = try oggOpusWith(a, &one2, 48000, fz);
    defer a.free(z);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(i16, 9), blocks[0][0]);
    try std.testing.expectEqual(@as(i16, 0), blocks[0][1]);
}

test "the encoder table's failures free every allocation and name EncodeFailed" {
    const a = std.testing.allocator;
    const Fail = struct {
        fn create(_: i32, _: c_int, _: c_int, err: *c_int) callconv(.c) ?*anyopaque {
            err.* = -1;
            return null;
        }
        fn ctl(_: ?*anyopaque, _: c_int, ...) callconv(.c) c_int {
            return 0;
        }
        fn encode(_: ?*anyopaque, _: [*]const i16, _: c_int, _: [*]u8, _: c_int) callconv(.c) i32 {
            return -1;
        }
        fn destroy(_: ?*anyopaque) callconv(.c) void {}
    };
    const f: Opus = .{ .opus_encoder_create = Fail.create, .opus_encoder_ctl = Fail.ctl, .opus_encode = Fail.encode, .opus_encoder_destroy = Fail.destroy };
    const pcm: [64]i16 = @splat(1);
    try std.testing.expectError(error.EncodeFailed, oggOpusWith(a, &pcm, 48000, f));
    const Negative = struct {
        fn create(_: i32, _: c_int, _: c_int, _: *c_int) callconv(.c) ?*anyopaque {
            return @ptrFromInt(0x3000);
        }
        fn ctl(_: ?*anyopaque, _: c_int, ...) callconv(.c) c_int {
            return 0;
        }
        fn encode(_: ?*anyopaque, _: [*]const i16, _: c_int, _: [*]u8, _: c_int) callconv(.c) i32 {
            return -7; // opus_encode's error convention: negative is a failure
        }
        fn destroy(_: ?*anyopaque) callconv(.c) void {}
    };
    const fneg: Opus = .{ .opus_encoder_create = Negative.create, .opus_encoder_ctl = Negative.ctl, .opus_encode = Negative.encode, .opus_encoder_destroy = Negative.destroy };
    try std.testing.expectError(error.EncodeFailed, oggOpusWith(a, &pcm, 48000, fneg));
}
