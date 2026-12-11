//! TENSORFOLD_PREFILL_BETWEEN's test backend: a Fake cutting long prompts by Qwen4's step rule, every call recorded.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const Stream = lanes.Stream;
const api = @import("engine_api.zig");
const short_rows = @import("lane_host_fill.zig").Share.short_rows;

pub const max_calls = 1024;
const max_ends = 512;

/// One prompt call as the backend got it: the prompt's lead token, rows before and after, max_rows as passed.
pub const Call = struct { lead: u32, from: u32, to: u32, cap: u32, failed: bool = false };

/// A long prompt's planned chunk ends from where its pass began.
const Track = struct { s: *Stream, start: u32, ends: [max_ends]u32 = undefined, n: usize = 0, i: usize = 0 };

/// Chunk ends from `from` as qwen4/lanes_adapter.zig cuts them: window, next request cut, next mark or `len`.
pub fn plan(len: u32, from: u32, window: u32, cuts: []const u32, marks: []const u32, out: []u32) usize {
    var at = from;
    var n: usize = 0;
    while (at < len) : (n += 1) {
        var end = @min(len, at + window);
        for (cuts) |c| if (c > at) {
            end = @min(end, c);
            break;
        };
        for (marks) |c| if (c > at) {
            end = @min(end, c);
            break;
        };
        out[n] = end;
        at = end;
    }
    return n;
}

pub const Rig = struct {
    target: lanes.fake.Fake,
    window: u32 = 16, // Qwen4 CUDA's serving window (native_admission.zig)
    marks: []const u32 = &.{}, // cache marks stand-in: Qwen4 cuts at s.reuse.marks as at s.chunks
    restore: u32 = 0, // rows a long prompt's pass finds restored at its first call
    fail_call: ?usize = null, // this long call fails with `fail_with` (counted over all long prompts)
    fail_lead: ?u32 = null, // with it, `fail_call` counts only this prompt's calls in its pass
    fail_with: anyerror = error.Unbound,
    stall_call: ?usize = null, // this long call returns with no rows added
    cancel_call: ?usize = null, // before this long call, `engine` cancels request `cancel_id`
    engine: ?api.Engine = null,
    cancel_id: api.Id = 0,
    long_calls: usize = 0,
    calls: [max_calls]Call = undefined,
    n: usize = 0,
    tracks: [4]Track = undefined,
    tracks_n: usize = 0,
    trace: std.hash.Wyhash = .init(0), // every backend call and argument in order (the frozen-main oracle)
    events: u64 = 0,
    vt: be.Backend.VTable = undefined,
    inner: be.Backend.VTable = undefined,

    pub fn init(gpa: std.mem.Allocator) Rig {
        return .{ .target = .{ .gpa = gpa, .prefill_chunks = 1 } };
    }

    pub fn backend(r: *Rig, stepped: bool) be.Backend {
        r.inner = r.target.stepped().vtable.*;
        r.vt = r.inner;
        r.vt.prefill_step = if (stepped) prefillStep else null;
        r.vt.prefill = prefill;
        r.vt.first = first;
        r.vt.queue = queue;
        r.vt.verify = verify;
        r.vt.release = release;
        return .{ .ptr = &r.target, .vtable = &r.vt, .chunk_invariant = false }; // as Qwen4's backend()
    }

    /// The fill ends of the long prompt led by `lead`, in call order, failed and stalled calls left out.
    pub fn ends(r: *const Rig, lead: u32, out: []u32) []u32 {
        var k: usize = 0;
        for (r.calls[0..r.n]) |c| if (c.lead == lead and !c.failed and c.to > c.from) {
            out[k] = c.to;
            k += 1;
        };
        return out[0..k];
    }

    pub fn note(r: *Rig, words: []const u64) void {
        for (words) |w| r.trace.update(std.mem.asBytes(&w));
        r.events += 1;
    }

    fn self(ptr: *anyopaque) *Rig {
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", target);
    }

    fn leadOf(s: *const Stream) u32 {
        return s.prompt()[0];
    }

    fn track(r: *Rig, s: *Stream) *Track {
        for (r.tracks[0..r.tracks_n]) |*t| if (t.s == s) return t;
        const t = &r.tracks[r.tracks_n];
        r.tracks_n += 1;
        t.* = .{ .s = s, .start = r.restore };
        if (r.restore > 0) { // as Qwen4's acquire after a restore: cached and the cursor at the kept rows
            s.cached = r.restore;
            s.fill_at.store(r.restore, .monotonic);
        }
        t.n = plan(@intCast(s.prompt_len), t.start, r.window, s.chunks, r.marks, &t.ends);
        return t;
    }

    fn record(r: *Rig, c: Call) void {
        r.calls[r.n] = c;
        r.n += 1;
        r.note(&.{ 1, c.lead, c.from, c.to, c.cap, @intFromBool(c.failed) });
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const r = self(ptr);
        if (s.prompt_len <= short_rows) { // decoders and short prompts: one call, as the Fake fills them
            const from = s.fill_at.load(.monotonic);
            const done = r.inner.prefill_step.?(ptr, s, max_rows) catch |e| {
                r.record(.{ .lead = leadOf(s), .from = from, .to = from, .cap = max_rows, .failed = true });
                return e;
            };
            r.record(.{ .lead = leadOf(s), .from = from, .to = s.fill_at.load(.monotonic), .cap = max_rows });
            return done;
        }
        const t = r.track(s);
        const from = if (t.i == 0) t.start else t.ends[t.i - 1];
        const call = if (r.fail_lead) |l| (if (l == leadOf(s)) t.i else max_calls) else r.long_calls;
        r.long_calls += 1;
        if (r.cancel_call == call) r.engine.?.cancel(r.cancel_id);
        if (r.fail_call == call or r.stall_call == call) {
            r.record(.{ .lead = leadOf(s), .from = from, .to = from, .cap = max_rows, .failed = r.fail_call == call });
            if (r.fail_call == call) return r.fail_with;
            return false;
        }
        r.target.prefill_chunks = t.n;
        defer r.target.prefill_chunks = 1;
        const done = r.inner.prefill_step.?(ptr, s, max_rows) catch |e| {
            r.record(.{ .lead = leadOf(s), .from = from, .to = from, .cap = max_rows, .failed = true });
            return e;
        };
        t.i += 1;
        if (!done) s.fill_at.store(t.ends[t.i - 1], .monotonic);
        r.record(.{ .lead = leadOf(s), .from = from, .to = t.ends[t.i - 1], .cap = max_rows });
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const r = self(ptr);
        r.note(&.{ 2, leadOf(s), s.prompt_len });
        return r.inner.prefill(ptr, s);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const r = self(ptr);
        r.note(&.{ 3, leadOf(s), position });
        return r.inner.first(ptr, s, position);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const r = self(ptr);
        r.note(&.{ 4, leadOf(s), position });
        return r.inner.queue(ptr, s, feed, position);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const r = self(ptr);
        for (windows) |w| r.note(&.{ 5, leadOf(w.stream), w.positions.len, if (w.positions.len > 0) w.positions[0] else 0 });
        return r.inner.verify(ptr, windows, out);
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const r = self(ptr);
        r.note(&.{ 6, leadOf(s) });
        for (r.tracks[0..r.tracks_n], 0..) |t, i| if (t.s == s) { // a requeued pass plans again from its start
            r.tracks[i] = r.tracks[r.tracks_n - 1];
            r.tracks_n -= 1;
            break;
        };
        r.inner.release(ptr, s);
    }
};

test "prefill between: the rig's plan cuts at window, request cuts, marks and the tail" {
    var out: [16]u32 = undefined;
    const n = plan(70, 0, 16, &.{ 20, 50 }, &.{37}, &out);
    try std.testing.expectEqualSlices(u32, &.{ 16, 20, 36, 37, 50, 66, 70 }, out[0..n]);
    const m = plan(40, 30, 16, &.{}, &.{}, &out); // a restored floor
    try std.testing.expectEqualSlices(u32, &.{40}, out[0..m]);
}
