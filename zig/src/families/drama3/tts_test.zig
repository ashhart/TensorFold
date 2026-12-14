//! Shared Drama 3 TTS burst-loop and WAV reference tests over a symbolic recording binding.
const std = @import("std");
const cfg = @import("config.zig");
const codec_net = @import("codec_net.zig");
const sched = @import("tts.zig");

const pinned_overlap_calls = @embedFile("fixtures/tts_speak_overlap_calls.txt");
const pinned_sequential_calls = @embedFile("fixtures/tts_speak_sequential_calls.txt");

const W = cfg.frame_width;
const spf = codec_net.samples_per_frame;

const AudioSink = struct {
    gpa: std.mem.Allocator,
    samples: std.ArrayList(f32) = .empty,

    fn deinit(s: *AudioSink) void {
        s.samples.deinit(s.gpa);
    }

    fn sink(s: *AudioSink) sched.Sink {
        return .{ .ctx = s, .audio = push };
    }

    fn push(ctx: *anyopaque, chunk: []const f32) anyerror!void {
        const s: *AudioSink = @ptrCast(@alignCast(ctx));
        try s.samples.appendSlice(s.gpa, chunk);
    }
};

const Rec = struct {
    gpa: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,
    generated: usize = 0,
    eos_at: ?usize = null,
    eos_token: i32 = 99,
    max_frames_limit: usize = 64,
    max_ctx_limit: usize = 128,
    max_chunk_limit: usize = 6,
    encode_calls: usize = 0,
    decode_calls: usize = 0,
    last_resampled_len: usize = 0,

    fn deinit(r: *Rec) void {
        r.out.deinit(r.gpa);
    }

    pub fn maxFrames(r: *const Rec) usize {
        return r.max_frames_limit;
    }
    pub fn maxCtx(r: *const Rec) usize {
        return r.max_ctx_limit;
    }
    pub fn maxChunk(r: *const Rec) usize {
        return r.max_chunk_limit;
    }
    pub fn eosId(r: *const Rec) i32 {
        return r.eos_token;
    }

    pub fn prepare(r: *Rec, rows: []const [W]i32) !void {
        try r.out.print(r.gpa, "prepare rows={d}\n", .{rows.len});
    }

    pub fn frameStep(r: *Rec, smp: anytype) !void {
        const idx = r.generated;
        r.generated += 1;
        try r.out.print(r.gpa, "frameStep #{d} temp={d:.2} k={d} seed={d}\n", .{ idx, smp.temperature, smp.top_k, smp.seed });
    }

    pub fn downloadFrames(r: *Rec, made: usize, dst: [][W]i32) !void {
        try r.out.print(r.gpa, "downloadFrames made={d} n={d}\n", .{ made, dst.len });
        for (dst, 0..) |*row, j| {
            const idx = made + j;
            const is_eos = if (r.eos_at) |at| idx == at else false;
            row[0] = if (is_eos) r.eos_token else @as(i32, @intCast(1000 + idx));
            for (row[1..], 1..) |*cell, c| cell.* = @intCast(idx * 16 + c);
        }
    }

    pub fn decodeToSink(r: *Rec, at: usize, n: usize, sink: sched.Sink) !void {
        r.decode_calls += 1;
        try r.out.print(r.gpa, "decodeToSink at={d} n={d}\n", .{ at, n });
        const buf = try r.gpa.alloc(f32, n * spf);
        defer r.gpa.free(buf);
        for (buf, 0..) |*v, i| v.* = @floatFromInt(at * spf + i);
        try sink.audio(sink.ctx, buf);
    }

    pub fn encodeResampled(r: *Rec, x: []const f32) ![][10]i32 {
        r.encode_calls += 1;
        r.last_resampled_len = x.len;
        const codes = try r.gpa.alloc([10]i32, 2);
        @memset(codes, @splat(7));
        return codes;
    }
};

test "tts schedule: overlap_next_burst call list is pinned to fixture" {
    const gpa = std.testing.allocator;
    var rec: Rec = .{ .gpa = gpa, .eos_at = 13, .max_chunk_limit = 6 };
    defer rec.deinit();
    var as: AudioSink = .{ .gpa = gpa };
    defer as.deinit();
    const rows: [2][W]i32 = @splat(@splat(10));
    const res = try sched.speak(&rec, .overlap_next_burst, gpa, std.testing.io, &rows, .{ .temperature = 0, .top_k = 1, .seed = 3 }, 30, .{ .first_chunk = 4, .chunk = 8 }, as.sink());
    defer gpa.free(res.frames);
    try std.testing.expectEqual(@as(usize, 13), res.frames.len);
    try std.testing.expect(res.stats.eos);
    try std.testing.expectEqual(@as(usize, 13 * spf), as.samples.items.len);
    try std.testing.expectEqualStrings(pinned_overlap_calls, rec.out.items);
}

test "tts schedule: after_each_burst call list is pinned to fixture" {
    const gpa = std.testing.allocator;
    var rec: Rec = .{ .gpa = gpa, .eos_at = 13, .max_chunk_limit = 6 };
    defer rec.deinit();
    var as: AudioSink = .{ .gpa = gpa };
    defer as.deinit();
    const rows: [2][W]i32 = @splat(@splat(10));
    const res = try sched.speak(&rec, .after_each_burst, gpa, std.testing.io, &rows, .{ .temperature = 0, .top_k = 1, .seed = 3 }, 30, .{ .first_chunk = 4, .chunk = 8 }, as.sink());
    defer gpa.free(res.frames);
    try std.testing.expectEqual(@as(usize, 13), res.frames.len);
    try std.testing.expect(res.stats.eos);
    try std.testing.expectEqual(@as(usize, 13 * spf), as.samples.items.len);
    try std.testing.expectEqualStrings(pinned_sequential_calls, rec.out.items);
}

test "tts schedule: immediate EOS emits zero audio for both decode orders" {
    const gpa = std.testing.allocator;
    const rows: [2][W]i32 = @splat(@splat(5));
    inline for ([_]sched.DecodeOrder{ .overlap_next_burst, .after_each_burst }) |order| {
        var rec: Rec = .{ .gpa = gpa, .eos_at = 0 };
        defer rec.deinit();
        var as: AudioSink = .{ .gpa = gpa };
        defer as.deinit();
        const res = try sched.speak(&rec, order, gpa, std.testing.io, &rows, .{}, 16, .{}, as.sink());
        defer gpa.free(res.frames);
        try std.testing.expectEqual(@as(usize, 0), res.frames.len);
        try std.testing.expect(res.stats.eos);
        try std.testing.expectEqual(@as(f64, 0), res.stats.first_audio_ms);
        try std.testing.expectEqual(@as(usize, 0), rec.decode_calls);
        try std.testing.expectEqual(@as(usize, 0), as.samples.items.len);
    }
}

test "tts schedule: flush chunks across max_chunk and speak clamps context limit" {
    const gpa = std.testing.allocator;
    var rec: Rec = .{ .gpa = gpa, .max_chunk_limit = 6, .max_ctx_limit = 10, .max_frames_limit = 50 };
    defer rec.deinit();
    var as: AudioSink = .{ .gpa = gpa };
    defer as.deinit();
    try sched.flush(&rec, 6, 0, 14, as.sink());
    try std.testing.expectEqualStrings("decodeToSink at=0 n=6\ndecodeToSink at=6 n=6\ndecodeToSink at=12 n=2\n", rec.out.items);
    try std.testing.expectEqual(@as(usize, 14 * spf), as.samples.items.len);
    for (as.samples.items, 0..) |v, i| try std.testing.expectEqual(@as(f32, @floatFromInt(i)), v);

    rec.out.clearRetainingCapacity();
    as.samples.clearRetainingCapacity();
    const rows: [3][W]i32 = @splat(@splat(7));
    const res = try sched.speak(&rec, .overlap_next_burst, gpa, std.testing.io, &rows, .{}, 100, .{ .first_chunk = 4, .chunk = 8 }, as.sink());
    defer gpa.free(res.frames);
    try std.testing.expectEqual(@as(usize, 6), res.frames.len);
    try std.testing.expect(!res.stats.eos);
    try std.testing.expectEqual(@as(usize, 6 * spf), as.samples.items.len);
}

test "tts schedule: encodeWav refuses oversized input and resamples valid PCM WAV" {
    const gpa = std.testing.allocator;
    var rec: Rec = .{ .gpa = gpa };
    defer rec.deinit();
    const too_big = try gpa.alloc(u8, sched.max_reference_bytes + 1);
    defer gpa.free(too_big);
    @memset(too_big, 0);
    try std.testing.expectError(error.BadReference, sched.encodeWav(&rec, gpa, too_big));
    try std.testing.expectEqual(@as(usize, 0), rec.encode_calls);

    // 44-byte header + 16 mono 16-bit PCM samples at 22050 Hz (exact 2:1 resample to 44100 Hz).
    const samples_in: usize = 16;
    const data_bytes: u32 = samples_in * 2;
    var wav_buf: [44 + samples_in * 2]u8 = @splat(0);
    @memcpy(wav_buf[0..4], "RIFF");
    std.mem.writeInt(u32, wav_buf[4..8], 36 + data_bytes, .little);
    @memcpy(wav_buf[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, wav_buf[16..20], 16, .little);
    std.mem.writeInt(u16, wav_buf[20..22], 1, .little);
    std.mem.writeInt(u16, wav_buf[22..24], 1, .little);
    std.mem.writeInt(u32, wav_buf[24..28], 22050, .little);
    std.mem.writeInt(u32, wav_buf[28..32], 22050 * 2, .little);
    std.mem.writeInt(u16, wav_buf[32..34], 2, .little);
    std.mem.writeInt(u16, wav_buf[34..36], 16, .little);
    @memcpy(wav_buf[36..40], "data");
    std.mem.writeInt(u32, wav_buf[40..44], data_bytes, .little);
    const codes = try sched.encodeWav(&rec, gpa, &wav_buf);
    defer gpa.free(codes);
    try std.testing.expectEqual(@as(usize, 1), rec.encode_calls);
    try std.testing.expectEqual(@as(usize, 32), rec.last_resampled_len);
    try std.testing.expectEqual(@as(usize, 2), codes.len);
}
