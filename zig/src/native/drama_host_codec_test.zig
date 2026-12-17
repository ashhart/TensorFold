//! Unit tests for Drama CUDA async codec scheduling, cross-lane draining, cancellation and failure paths.
const std = @import("std");
const api = @import("engine_api");
const CodecHost = @import("drama_host_codec.zig");

const spf: usize = 2;

const Flight = struct { lane: usize, from: usize, n: usize };

const Tracker = struct {
    active: ?Flight = null,
    overlap: bool = false,
    starts: usize = 0,
    finishes: usize = 0,
    flushes: usize = 0,
    waits: [2]usize = .{ 0, 0 },
    chunk_log: [64]usize = undefined,
    chunk_len: usize = 0,

    fn recordChunk(tr: *Tracker, n: usize) void {
        if (tr.chunk_len < tr.chunk_log.len) {
            tr.chunk_log[tr.chunk_len] = n;
            tr.chunk_len += 1;
        }
    }
};

const FakeTts = struct {
    lane: usize,
    max_chunk: usize,
    tr: *Tracker,
    fail_start: ?anyerror = null,
    fail_finish: ?anyerror = null,
    nonfinite_finish: bool = false,

    pub fn decodeStart(t: *FakeTts, from: usize, n: usize) !void {
        if (n == 0 or n > t.max_chunk) return error.ChunkTooLarge;
        if (t.tr.active != null) t.tr.overlap = true;
        if (t.fail_start) |e| {
            t.tr.active = .{ .lane = t.lane, .from = from, .n = n };
            return e;
        }
        t.tr.active = .{ .lane = t.lane, .from = from, .n = n };
        t.tr.starts += 1;
        t.tr.recordChunk(n);
    }

    pub fn decodeFinish(t: *FakeTts, n: usize, sink: anytype) !void {
        const a = t.tr.active orelse return error.NothingPending;
        if (a.lane != t.lane or a.n != n) return error.WrongPending;
        t.tr.active = null;
        t.tr.finishes += 1;
        if (t.fail_finish) |e| return e;
        var buf: [64]f32 = undefined;
        const count = n * spf;
        for (0..n) |k| {
            const base: f32 = @floatFromInt((t.lane + 1) * 1000 + a.from + k);
            buf[k * spf] = if (t.nonfinite_finish) std.math.nan(f32) else base;
            buf[k * spf + 1] = base + 0.5;
        }
        try sink.audio(sink.ctx, buf[0..count]);
    }

    pub fn flush(t: *FakeTts, from: usize, to: usize, sink: anytype) !void {
        if (t.tr.active != null) t.tr.overlap = true;
        t.tr.flushes += 1;
        var pos = from;
        while (pos < to) {
            const n = @min(to - pos, t.max_chunk);
            t.tr.recordChunk(n);
            var buf: [64]f32 = undefined;
            for (0..n) |k| {
                const base: f32 = @floatFromInt((t.lane + 1) * 1000 + pos + k);
                buf[k * spf] = base;
                buf[k * spf + 1] = base + 0.5;
            }
            try sink.audio(sink.ctx, buf[0 .. n * spf]);
            pos += n;
        }
    }
};

const SyncOnlyTts = struct {
    lane: usize,
    tr: *Tracker,

    pub fn flush(t: *SyncOnlyTts, from: usize, to: usize, sink: anytype) !void {
        if (t.tr.active != null) t.tr.overlap = true;
        t.tr.flushes += 1;
        var buf: [64]f32 = undefined;
        const n = to - from;
        for (0..n) |k| {
            const base: f32 = @floatFromInt((t.lane + 1) * 1000 + from + k);
            buf[k * spf] = base;
            buf[k * spf + 1] = base + 0.5;
        }
        try sink.audio(sink.ctx, buf[0 .. n * spf]);
    }
};

const SinkLog = struct {
    audio_events: [64]usize = undefined,
    audio_count: usize = 0,
    finished: ?api.Reason = null,
    message: []const u8 = "",
    finish_count: usize = 0,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const api.Event) void {
        const log: *SinkLog = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .audio => |n| {
                if (log.audio_count < log.audio_events.len) {
                    log.audio_events[log.audio_count] = n;
                    log.audio_count += 1;
                }
            },
            .finished => |f| {
                log.finished = f.reason;
                log.message = f.message;
                log.finish_count += 1;
            },
            else => {},
        }
    }
};

const Req = struct {
    stream: bool,
    max_frames: usize,
    pcm: []f32,
};

const Guard = struct {
    limit: usize = 0,
    tripped: bool = false,
    pub fn endSpeech(_: *Guard) void {}
};

const Job = struct {
    id: u64 = 1,
    request: *const Req,
    sink: struct { ctx: *anyopaque, event: *const fn (*anyopaque, u64, *const api.Event) void },
    state: struct { frames: usize = 0 } = .{},
    decoded: usize = 0,
    next_chunk: usize = 0,
    samples: usize = 0,
    guard: Guard = .{},
};

const Host = struct {
    sessions: [2]struct { t: *FakeTts },
    jobs: [2]?Job = .{ null, null },
    queue: struct { cancelled: [2]bool = .{ false, false } } = .{},
    voices: struct { ask: ?u8 = null } = .{},
    closing: bool = false,
    failed: struct { closed: bool = false } = .{},
    codec_pending: CodecHost.State(true) = null,
    locks: isize = 0,
    sync_calls: [2]usize = .{ 0, 0 },

    pub fn lock(h: *Host) void {
        h.locks += 1;
    }
    pub fn unlock(h: *Host) void {
        h.locks -= 1;
    }

    pub fn copyAudio(p: *anyopaque, samples: []const f32) !void {
        const j: *Job = @ptrCast(@alignCast(p));
        if (samples.len > j.request.pcm.len - j.samples) return error.AudioOverflow;
        for (samples) |x| if (!std.math.isFinite(x)) return error.NonFiniteAudio;
        @memcpy(j.request.pcm[j.samples..][0..samples.len], samples);
        j.samples += samples.len;
    }

    pub fn producedSync(h: *Host, i: usize, t: anytype, eos: bool) !void {
        h.sync_calls[i] += 1;
        const j = &h.jobs[i].?;
        const r = j.request;
        if (eos) {
            if (j.decoded < j.state.frames) {
                try t.flush(j.decoded, j.state.frames, .{ .ctx = j, .audio = copyAudio });
                j.decoded = j.state.frames;
            }
            return h.finish(i, .stop, "");
        }
        const from = j.state.frames;
        j.state.frames += 1;
        if (r.stream or j.guard.limit > 0) {
            try t.flush(from, j.state.frames, .{ .ctx = j, .audio = copyAudio });
            j.decoded = j.state.frames;
            if (r.stream) j.sink.event(j.sink.ctx, j.id, &.{ .audio = j.samples });
        } else if (j.state.frames == r.max_frames) {
            try t.flush(0, j.state.frames, .{ .ctx = j, .audio = copyAudio });
            j.decoded = j.state.frames;
        }
        if (j.state.frames == r.max_frames) h.finish(i, .length, "");
    }

    pub fn finish(h: *Host, lane: usize, reason: api.Reason, message: []const u8) void {
        const tr = h.sessions[lane].t.tr;
        tr.waits[lane] += 1;
        if (tr.active) |a| if (a.lane == lane) {
            tr.active = null;
        };
        Codec.clearForLane(h, lane);
        const j = h.jobs[lane].?;
        h.jobs[lane] = null;
        j.sink.event(j.sink.ctx, j.id, &.{ .finished = .{ .reason = reason, .message = message } });
    }
};

const Codec = CodecHost.For(Host, Job, true);

fn expectLanePcm(pcm: []const f32, lane: usize, frames: usize) !void {
    for (0..frames) |f| {
        const base: f32 = @floatFromInt((lane + 1) * 1000 + f);
        try std.testing.expectEqual(base, pcm[f * spf]);
        try std.testing.expectEqual(base + 0.5, pcm[f * spf + 1]);
    }
}

fn initJob(req: *const Req, log: *SinkLog, guard_limit: usize) Job {
    return .{
        .request = req,
        .sink = .{ .ctx = log, .event = SinkLog.onEvent },
        .guard = .{ .limit = guard_limit },
    };
}

test "drama codec: default chunk=1 preserves exact synchronous producedSync path" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 1, .tr = &tr };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 1, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm: [32]f32 = @splat(0);
    const req: Req = .{ .stream = true, .max_frames = 10, .pcm = &pcm };
    var log: SinkLog = .{};
    h.jobs[0] = initJob(&req, &log, 0);

    for (0..4) |_| try Codec.produced(&h, 0, &t0, false);
    try Codec.produced(&h, 0, &t0, true);

    try std.testing.expect(!tr.overlap);
    try std.testing.expect(h.codec_pending == null);
    try std.testing.expectEqual(@as(usize, 0), tr.starts);
    try std.testing.expectEqual(@as(usize, 5), h.sync_calls[0]);
    try std.testing.expectEqual(api.Reason.stop, log.finished.?);
    try std.testing.expectEqual(@as(usize, 4), log.audio_count);
    try expectLanePcm(&pcm, 0, 4);
    for (tr.chunk_log[0..tr.chunk_len]) |c| try std.testing.expectEqual(@as(usize, 1), c);
}

test "drama codec: streaming chunk=16 publishes first chunk synchronously, ramps, and flushes tails" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 16, .tr = &tr };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 16, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm: [256]f32 = @splat(0);
    const req: Req = .{ .stream = true, .max_frames = 80, .pcm = &pcm };
    var log: SinkLog = .{};
    h.jobs[0] = initJob(&req, &log, 0);

    for (0..3) |_| try Codec.produced(&h, 0, &t0, false);
    try std.testing.expectEqual(@as(usize, 0), log.audio_count);
    try Codec.produced(&h, 0, &t0, false);
    try std.testing.expectEqual(@as(usize, 1), log.audio_count);
    try std.testing.expectEqual(@as(usize, 4 * spf), log.audio_events[0]);
    try std.testing.expect(h.codec_pending == null);

    for (4..70) |_| try Codec.produced(&h, 0, &t0, false);
    try Codec.produced(&h, 0, &t0, true);

    try std.testing.expect(!tr.overlap);
    try std.testing.expectEqual(api.Reason.stop, log.finished.?);
    try expectLanePcm(&pcm, 0, 70);
    const expected = [_]usize{ 4, 5, 6, 7, 8, 10, 12, 15, 3 };
    try std.testing.expectEqualSlices(usize, &expected, tr.chunk_log[0..tr.chunk_len]);

    tr = .{};
    var pcm2: [64]f32 = @splat(0);
    const req2: Req = .{ .stream = false, .max_frames = 20, .pcm = &pcm2 };
    var log2: SinkLog = .{};
    h.jobs[0] = initJob(&req2, &log2, 0);
    for (0..20) |_| try Codec.produced(&h, 0, &t0, false);
    try std.testing.expect(!tr.overlap);
    try std.testing.expectEqual(api.Reason.length, log2.finished.?);
    try std.testing.expectEqual(@as(usize, 0), log2.audio_count);
    try expectLanePcm(&pcm2, 0, 20);
    try std.testing.expectEqualSlices(usize, &.{ 16, 4 }, tr.chunk_log[0..tr.chunk_len]);
}

test "drama codec: mixed guarded and unguarded lanes drain pending decode before synchronous flush" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 16, .tr = &tr };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 16, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm0: [64]f32 = @splat(0);
    var pcm1: [64]f32 = @splat(0);
    const r0: Req = .{ .stream = true, .max_frames = 20, .pcm = &pcm0 };
    const r1: Req = .{ .stream = true, .max_frames = 20, .pcm = &pcm1 };
    var log0: SinkLog = .{};
    var log1: SinkLog = .{};
    h.jobs[0] = initJob(&r0, &log0, 0);
    h.jobs[1] = initJob(&r1, &log1, 1);

    for (0..9) |_| try Codec.produced(&h, 0, &t0, false);
    try std.testing.expect(h.codec_pending != null);
    try std.testing.expectEqual(@as(usize, 0), h.codec_pending.?.lane);

    try Codec.produced(&h, 1, &t1, false);
    try std.testing.expect(!tr.overlap);
    try std.testing.expect(h.codec_pending == null);
    try std.testing.expectEqual(@as(usize, 1), h.sync_calls[1]);
    try std.testing.expectEqual(@as(usize, 9 * spf), h.jobs[0].?.samples);

    try Codec.produced(&h, 0, &t0, true);
    try Codec.produced(&h, 1, &t1, true);
    try std.testing.expect(!tr.overlap);
    try expectLanePcm(&pcm0, 0, 9);
    try expectLanePcm(&pcm1, 1, 1);
}

test "drama codec: cancellation discards pending PCM for cancelled lane while preserving sibling lane" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 16, .tr = &tr };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 16, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm0: [64]f32 = @splat(0);
    var pcm1: [64]f32 = @splat(0);
    const r0: Req = .{ .stream = false, .max_frames = 32, .pcm = &pcm0 };
    const r1: Req = .{ .stream = false, .max_frames = 32, .pcm = &pcm1 };
    var log0: SinkLog = .{};
    var log1: SinkLog = .{};
    h.jobs[0] = initJob(&r0, &log0, 0);
    h.jobs[1] = initJob(&r1, &log1, 0);

    for (0..16) |_| try Codec.produced(&h, 0, &t0, false);
    try std.testing.expect(h.codec_pending != null);

    h.queue.cancelled[1] = true;
    h.finish(1, .cancelled, "");
    try std.testing.expect(h.codec_pending != null);
    try std.testing.expectEqual(@as(usize, 0), h.codec_pending.?.lane);

    h.queue.cancelled[0] = true;
    try Codec.finishPending(&h);
    try std.testing.expect(h.codec_pending == null);
    try std.testing.expect(tr.active == null);
    try std.testing.expectEqual(api.Reason.cancelled, log0.finished.?);
    try std.testing.expectEqual(@as(usize, 0), log0.audio_count);
    try std.testing.expectEqual(@as(f32, 0), pcm0[0]);
    try std.testing.expectEqual(@as(usize, 1), tr.waits[0]);
}

test "drama codec: cross-lane decodeFinish failure and drainBeforeVoice attribute error to pending lane" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 16, .tr = &tr, .fail_finish = error.LaunchFailed };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 16, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm0: [64]f32 = @splat(0);
    var pcm1: [64]f32 = @splat(0);
    const r0: Req = .{ .stream = false, .max_frames = 32, .pcm = &pcm0 };
    const r1: Req = .{ .stream = true, .max_frames = 32, .pcm = &pcm1 };
    var log0: SinkLog = .{};
    var log1: SinkLog = .{};
    h.jobs[0] = initJob(&r0, &log0, 0);
    h.jobs[1] = initJob(&r1, &log1, 1);

    for (0..16) |_| try Codec.produced(&h, 0, &t0, false);
    try std.testing.expectError(error.CodecPendingFailed, Codec.produced(&h, 1, &t1, false));
    try std.testing.expect(h.failed.closed);
    try std.testing.expect(h.codec_pending == null);
    try std.testing.expect(tr.active == null);
    try std.testing.expectEqual(api.Reason.failed, log0.finished.?);
    try std.testing.expectEqualStrings("LaunchFailed", log0.message);
    try std.testing.expectEqual(@as(usize, 1), log0.finish_count);
    try std.testing.expectEqual(@as(usize, 0), h.sync_calls[1]);

    tr = .{};
    t0 = .{ .lane = 0, .max_chunk = 16, .tr = &tr, .nonfinite_finish = true };
    h = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };
    log0 = .{};
    h.jobs[0] = initJob(&r0, &log0, 0);
    for (0..16) |_| try Codec.produced(&h, 0, &t0, false);
    h.voices.ask = 1;
    h.lock();
    try std.testing.expect(Codec.drainBeforeVoice(&h));
    try std.testing.expectEqual(@as(isize, 0), h.locks);
    try std.testing.expect(h.failed.closed);
    try std.testing.expectEqual(api.Reason.failed, log0.finished.?);
    try std.testing.expectEqualStrings("NonFiniteAudio", log0.message);
}

test "drama codec: sync-only TTS without decodeStart drains pending work and uses producedSync" {
    var tr: Tracker = .{};
    var t0: FakeTts = .{ .lane = 0, .max_chunk = 16, .tr = &tr };
    var t1: FakeTts = .{ .lane = 1, .max_chunk = 16, .tr = &tr };
    var sync1: SyncOnlyTts = .{ .lane = 1, .tr = &tr };
    var h: Host = .{ .sessions = .{ .{ .t = &t0 }, .{ .t = &t1 } } };

    var pcm0: [64]f32 = @splat(0);
    var pcm1: [64]f32 = @splat(0);
    const r0: Req = .{ .stream = false, .max_frames = 32, .pcm = &pcm0 };
    const r1: Req = .{ .stream = true, .max_frames = 8, .pcm = &pcm1 };
    var log0: SinkLog = .{};
    var log1: SinkLog = .{};
    h.jobs[0] = initJob(&r0, &log0, 0);
    h.jobs[1] = initJob(&r1, &log1, 0);

    for (0..16) |_| try Codec.produced(&h, 0, &t0, false);
    try Codec.produced(&h, 1, &sync1, false);
    try std.testing.expect(!tr.overlap);
    try std.testing.expect(h.codec_pending == null);
    try std.testing.expectEqual(@as(usize, 1), h.sync_calls[1]);
}
