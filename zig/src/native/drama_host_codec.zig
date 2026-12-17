//! Async-overlapped CUDA codec decoding for the Drama speech host.
const std = @import("std");

pub const Pending = struct {
    lane: usize,
    n: usize,
};

pub fn State(comptime is_cuda: bool) type {
    return if (is_cuda) ?Pending else void;
}

pub fn For(comptime Host: type, comptime Job: type, comptime is_cuda: bool) type {
    return struct {
        /// Drop this lane's pending codec publication after Host.finish drains its stream.
        pub fn clearForLane(h: *Host, lane: usize) void {
            if (comptime is_cuda) {
                if (h.codec_pending) |p| if (p.lane == lane) {
                    h.codec_pending = null;
                };
            }
        }

        /// Drain an in-flight CUDA codec decode and flush PCM; errors close the host on the pending lane.
        pub fn finishPending(h: *Host) !void {
            if (comptime is_cuda) {
                const p = h.codec_pending orelse return;
                h.lock();
                const closed = h.failed.closed;
                const stop = h.queue.cancelled[p.lane] or h.closing or closed;
                h.unlock();
                if (stop) {
                    h.finish(p.lane, if (closed) .failed else .cancelled, if (closed) "speech engine closed after execution failure" else "");
                    return;
                }
                const j = &h.jobs[p.lane].?;
                const t = h.sessions[p.lane].t;
                t.decodeFinish(p.n, .{ .ctx = j, .audio = Host.copyAudio }) catch |err| {
                    h.lock();
                    h.failed.closed = true;
                    h.unlock();
                    h.finish(p.lane, .failed, @errorName(err));
                    return error.CodecPendingFailed;
                };
                h.codec_pending = null;
                if (j.request.stream) {
                    h.lock();
                    const suppressed = h.queue.cancelled[p.lane] or h.closing or h.failed.closed;
                    h.unlock();
                    if (!suppressed) j.sink.event(j.sink.ctx, j.id, &.{ .audio = j.samples });
                }
            }
        }

        /// Drain an in-flight CUDA codec before Voice.step shares cuBLAS workspace; true when drained.
        pub fn drainBeforeVoice(h: *Host) bool {
            if (comptime !is_cuda) return false;
            if (h.voices.ask == null or h.closing or h.failed.closed or h.codec_pending == null) return false;
            h.unlock();
            finishPending(h) catch {};
            return true;
        }

        fn flushTail(h: *Host, i: usize, t: anytype) !bool {
            try finishPending(h);
            if (h.jobs[i] == null) return false;
            const j: *Job = &h.jobs[i].?;
            if (j.decoded < j.state.frames) {
                try t.flush(j.decoded, j.state.frames, .{ .ctx = j, .audio = Host.copyAudio });
                j.decoded = j.state.frames;
                if (j.request.stream) j.sink.event(j.sink.ctx, j.id, &.{ .audio = j.samples });
            }
            return true;
        }

        /// Decode one frame step asynchronously on CUDA up to `t.max_chunk`, draining sibling lanes before sync paths.
        pub fn produced(h: *Host, i: usize, t: anytype, eos: bool) !void {
            if (comptime !is_cuda) return h.producedSync(i, t, eos);
            if (comptime !@hasDecl(std.meta.Child(@TypeOf(t)), "decodeStart")) {
                try finishPending(h);
                if (h.jobs[i] == null) return;
                return h.producedSync(i, t, eos);
            }
            const j: *Job = &h.jobs[i].?;
            const r = j.request;
            const cap: usize = t.max_chunk;
            if (j.guard.limit > 0 or cap <= 1) {
                try finishPending(h);
                if (h.jobs[i] == null) return;
                return h.producedSync(i, t, eos);
            }
            if (eos) {
                if (!try flushTail(h, i, t)) return;
                j.guard.endSpeech();
                return h.finish(i, if (j.guard.tripped) .silence else .stop, "");
            }
            j.state.frames += 1;
            if (j.next_chunk == 0) j.next_chunk = if (r.stream) @min(@as(usize, 4), cap) else cap;
            const avail = j.state.frames - j.decoded;
            if (j.state.frames == r.max_frames) {
                if (!try flushTail(h, i, t)) return;
                h.finish(i, .length, "");
            } else if (avail >= j.next_chunk) {
                try finishPending(h);
                if (h.jobs[i] == null) return;
                const n = @min(avail, cap);
                if (r.stream and j.decoded == 0) {
                    // Decode the first streaming chunk synchronously so TTFA publishes immediately.
                    try t.flush(0, n, .{ .ctx = j, .audio = Host.copyAudio });
                    j.decoded = n;
                    j.sink.event(j.sink.ctx, j.id, &.{ .audio = j.samples });
                } else {
                    try t.decodeStart(j.decoded, n);
                    h.codec_pending = .{ .lane = i, .n = n };
                    j.decoded += n;
                }
                if (r.stream) j.next_chunk = @min(cap, j.next_chunk + @max(@as(usize, 1), j.next_chunk / 4));
            }
        }
    };
}

test {
    _ = @import("drama_host_codec_test.zig");
}
