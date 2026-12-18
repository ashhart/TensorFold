//! TENSORFOLD_PREFILL_BETWEEN's test backend: a Fake cutting long prompts by Qwen4's step rule, every call recorded.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const Stream = lanes.Stream;
const api = @import("engine_api.zig");
const short_rows = @import("lane_host_fill.zig").Share.short_rows;

pub const max_calls = 1024;
const max_ends = 512;
const max_owned = 256;

/// Each recorded backend operation; a call notes `op`, its return `op + 32`, an error `op + 64`.
pub const Op = enum(u8) { prefill_step = 1, prefill, first, queue, verify, release, read, keep, draft, features, first_row, own };
const op_count = 16;

/// Oracle controls: each alters one observation, and the digest must then differ from main's.
pub const Control = enum { none, omit_queue, feed_value, split_verify, omit_release, verify_position, step_error };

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
    fail_lead: ?u32 = null, // with it, `fail_call` counts only this prompt's calls in its pass; whole prompts: it fails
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
    trace: std.hash.Wyhash = .init(0), // every backend call, argument, return and error in order (the frozen-main oracle)
    events: u64 = 0,
    ops: [op_count]u64 = @splat(0), // calls a backend operation took, by `Op`
    owned: [max_owned]?*Stream = @splat(null), // streams the backend holds, by the ordinal it first saw them at
    owned_n: usize = 0,
    control: Control = .none, // an observation the oracle's controls alter, to show the digest sees it
    control_at: u64 = 0, // which call of the control's operation it alters (0: the first; split: the first of 2+ windows)
    controlled: bool = false, // the control altered an observation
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
        r.vt.read = read;
        r.vt.keep = keep;
        r.vt.draft = draft;
        if (r.inner.features != null) r.vt.features = features;
        if (r.inner.first_row != null) r.vt.first_row = firstRow;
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

    /// Hashes a slice's length and values into the current event (no event of its own).
    pub fn more(r: *Rig, comptime T: type, items: []const T) void {
        const len: u64 = items.len;
        r.trace.update(std.mem.asBytes(&len));
        r.trace.update(std.mem.sliceAsBytes(items));
    }

    /// Hashes a slice of a value-or-none into the current event: presence, then the values.
    fn maybe(r: *Rig, comptime T: type, items: ?[]const T) void {
        r.more(u64, &.{@intFromBool(items != null)});
        if (items) |v| r.more(T, v);
    }

    /// Notes a call of `op` with its words; true when this is the call the control alters.
    fn noteCall(r: *Rig, op: Op, words: []const u64) u64 {
        const k = r.ops[@backingInt(op)];
        r.ops[@backingInt(op)] += 1;
        r.trace.update(&[_]u8{@backingInt(op)});
        r.note(words);
        return k;
    }

    fn returned(r: *Rig, op: Op, words: []const u64) void {
        r.trace.update(&[_]u8{@backingInt(op) + 32});
        r.note(words);
    }

    /// An error return: the operation and the error's name (its value is not stable across builds).
    fn failed(r: *Rig, op: Op, e: anyerror) void {
        r.trace.update(&[_]u8{@backingInt(op) + 64});
        const observed = if (op == .prefill_step and r.control == .step_error) changed: {
            r.controlled = true;
            break :changed error.OracleObservedError;
        } else e;
        r.trace.update(@errorName(observed));
        r.note(&.{});
    }

    /// The stream's ordinal: the backend's first sight of it is an ownership event; release ends it.
    fn ord(r: *Rig, s: *const Stream) u64 {
        for (r.owned[0..r.owned_n], 1..) |o, i| if (o == s) return i;
        r.owned[r.owned_n] = @constCast(s);
        r.owned_n += 1;
        _ = r.noteCall(.own, &.{ r.owned_n, s.prompt_len, s.prompt()[0] });
        return r.owned_n;
    }

    fn feedWords(f: be.Feed) [2]u64 {
        return switch (f) {
            .handle => |h| .{ 1, h },
            .value => |v| .{ 2, v },
        };
    }

    /// One window's every argument: stream, pending, held, host drafts, parents, positions, early and masks.
    fn noteWindow(r: *Rig, w: be.Window) void {
        r.more(u64, &.{ r.ord(w.stream), leadOf(w.stream), w.pending, w.held, @intFromBool(w.early) });
        r.more(u32, w.tokens);
        r.maybe(i32, w.parents);
        r.more(u64, w.positions);
        r.more(u32, w.masks);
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
        r.trace.update(&[_]u8{@backingInt(Op.prefill_step) + 32});
        r.note(&.{ c.lead, c.from, c.to, c.cap, @intFromBool(c.failed) });
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const r = self(ptr);
        _ = r.noteCall(.prefill_step, &.{ r.ord(s), leadOf(s), s.prompt_len, s.fill_at.load(.monotonic), s.cached, max_rows });
        const done_ = r.prefillStepIn(ptr, s, max_rows) catch |e| {
            r.failed(.prefill_step, e);
            return e;
        };
        r.more(u64, &.{@intFromBool(done_)});
        return done_;
    }

    fn prefillStepIn(r: *Rig, ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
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
        _ = r.noteCall(.prefill, &.{ r.ord(s), leadOf(s), s.prompt_len, s.cached });
        if (r.vt.prefill_step == null and r.fail_lead == leadOf(s)) { // whole prompts: `fail_lead`'s pass fails
            r.failed(.prefill, r.fail_with);
            return r.fail_with;
        }
        r.inner.prefill(ptr, s) catch |e| {
            r.failed(.prefill, e);
            return e;
        };
        r.returned(.prefill, &.{ s.cached, s.fill_at.load(.monotonic) });
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const r = self(ptr);
        _ = r.noteCall(.first, &.{ r.ord(s), leadOf(s), position });
        const h = r.inner.first(ptr, s, position) catch |e| {
            r.failed(.first, e);
            return e;
        };
        r.returned(.first, &.{h});
        return h;
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const r = self(ptr);
        var f = feedWords(feed);
        const k = r.ops[@backingInt(Op.queue)];
        if (r.control == .feed_value and k == r.control_at) {
            f[1] +%= 1;
            r.controlled = true;
        }
        if (r.control == .omit_queue and k == r.control_at) {
            r.ops[@backingInt(Op.queue)] += 1; // the call happens; its observation is left out
            r.controlled = true;
        } else _ = r.noteCall(.queue, &.{ r.ord(s), leadOf(s), f[0], f[1], position });
        const h = r.inner.queue(ptr, s, feed, position) catch |e| {
            r.failed(.queue, e);
            return e;
        };
        r.returned(.queue, &.{h});
        return h;
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const r = self(ptr);
        _ = r.noteCall(.read, &.{handle});
        const v = r.inner.read(ptr, handle) catch |e| {
            r.failed(.read, e);
            return e;
        };
        r.returned(.read, &.{v});
        return v;
    }

    /// One call, its window count, every window's arguments; then each window's sampled rows and verified drafts.
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const r = self(ptr);
        const k = r.ops[@backingInt(Op.verify)];
        const split = r.control == .split_verify and !r.controlled and windows.len > 1;
        const moves = r.control == .verify_position and k == r.control_at;
        if (split or moves) r.controlled = true;
        for (windows, 0..) |w, i| { // one call, or (control) one call a window, as several calls would note it
            if (i == 0 or split) _ = r.noteCall(.verify, &.{if (split) 1 else windows.len});
            var v = w;
            var moved: [64]u64 = undefined;
            if (moves and i == 0 and w.positions.len > 0) {
                @memcpy(moved[0..w.positions.len], w.positions);
                moved[w.positions.len - 1] +%= 1;
                v.positions = moved[0..w.positions.len];
            }
            r.noteWindow(v);
        }
        if (split) r.ops[@backingInt(Op.verify)] -= windows.len - 1;
        r.inner.verify(ptr, windows, out) catch |e| {
            r.failed(.verify, e);
            return e;
        };
        r.returned(.verify, &.{out.len});
        for (out) |o| {
            r.more(u32, o.sampled);
            r.more(u32, o.drafts);
            r.more(u64, &.{o.rows.len});
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const r = self(ptr);
        _ = r.noteCall(.keep, &.{ windows.len, paths.len });
        for (windows) |w| r.noteWindow(w);
        for (paths) |p| r.more(u32, p);
        r.inner.keep(ptr, windows, paths) catch |e| {
            r.failed(.keep, e);
            return e;
        };
        r.returned(.keep, &.{});
    }

    /// Every request's stream, follow tokens, first feed, kept rows, start, position, depth and flags.
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const r = self(ptr);
        _ = r.noteCall(.draft, &.{requests.len});
        for (requests) |q| {
            const f: [2]u64 = if (q.first) |feed| feedWords(feed) else .{ 0, 0 };
            r.more(u64, &.{ r.ord(q.stream), leadOf(q.stream), f[0], f[1], q.start, q.position, q.depth });
            r.more(u64, &.{ @intFromBool(q.early), @intFromBool(q.lanes != null), @intFromBool(q.plan != null), @intFromBool(q.ranks) });
            r.more(u32, q.follow);
            r.maybe(u32, q.rows);
        }
        r.inner.draft(ptr, requests) catch |e| {
            r.failed(.draft, e);
            return e;
        };
        r.returned(.draft, &.{});
    }

    /// Taps, start and count in; rows, row bytes, offset, space and type out (the buffer address is not stable).
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const r = self(ptr);
        _ = r.noteCall(.features, &.{ r.ord(s), leadOf(s), start, count });
        r.more(u32, taps);
        const f = r.inner.features.?(ptr, s, taps, start, count) catch |e| {
            r.failed(.features, e);
            return e;
        };
        r.returned(.features, &.{ f.rows, f.row_bytes, f.offset, @backingInt(f.space), @backingInt(f.dtype) });
        return f;
    }

    fn firstRow(ptr: *anyopaque, s: *Stream) anyerror!lanes.LogprobRow {
        const r = self(ptr);
        _ = r.noteCall(.first_row, &.{ r.ord(s), leadOf(s) });
        const row = r.inner.first_row.?(ptr, s) catch |e| {
            r.failed(.first_row, e);
            return e;
        };
        r.returned(.first_row, &.{ row.token, @as(u32, @bitCast(row.logprob)), row.count });
        r.more(u32, row.ids[0..row.count]);
        r.more(f32, row.logprobs[0..row.count]);
        return row;
    }

    /// Ownership ends: the stream's ordinal is freed, and a later stream at its address is a new one.
    fn release(ptr: *anyopaque, s: *Stream) void {
        const r = self(ptr);
        const k = r.ops[@backingInt(Op.release)];
        if (r.control == .omit_release and k == r.control_at) {
            r.ops[@backingInt(Op.release)] += 1;
            r.controlled = true;
        } else _ = r.noteCall(.release, &.{ r.ord(s), leadOf(s), s.fill_at.load(.monotonic), @intFromBool(s.finished) });
        for (r.owned[0..r.owned_n]) |*o| if (o.* == s) {
            o.* = null;
        };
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
