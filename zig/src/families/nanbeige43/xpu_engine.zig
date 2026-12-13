//! Nanbeige4.3-3B behind the Intel GPU lane host, as LFM3's: a sequence a stream, windows equal to the steps.
const std = @import("std");
const xpu = @import("xpu");
const model = @import("xpu_model.zig");

/// Rows of one prompt window (the scratch is sized for it).
pub const prompt_rows: u32 = 128;
/// Rows whose logits one forward keeps: a verified window, or a teacher-forced oracle's window.
pub const Options = struct { context: u32 = model.context_limit, window_rows: u32 = prompt_rows, logit_rows: u32 = model.window_rows };

/// KV slots of timeRounds' stream: its windows never pass position window_rows - 1.
const timing_slots: u32 = model.window_rows;

pub const Engine = struct {
    pub const Sequence = model.Seq;
    pub const Snapshot = model.Snap;
    /// The lane core drafts by copying the context (no head): windows of up to 16 rows, bit for bit the steps.
    pub const copy_only = true;
    head: ?u8 = null,
    gpa: std.mem.Allocator,
    stream: xpu.Stream,
    r: xpu.rt.Runtime,
    m: model.Model,
    max_len: usize,
    window_rows: u32,
    load_seconds: f64,
    /// The first stream's state, held here so the lane host can tell it from the streams it adds (newSeq).
    own: Sequence,
    /// Each slot's sequence (0 is `own`); verifyMulti names streams by slot.
    slots: [model.max_streams]?*Sequence,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, ctx: *const xpu.Context, dir: []const u8, o: Options) !*Engine {
        const t0 = std.Io.Clock.awake.now(io);
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.head = null;
        e.stream = try xpu.Stream.init(ctx);
        errdefer e.stream.deinit();
        e.r = try xpu.rt.Runtime.init(ctx, e.stream);
        errdefer e.r.deinit();
        e.window_rows = o.window_rows;
        e.m = try model.Model.load(gpa, io, &e.r, dir, o.context, o.window_rows, o.logit_rows);
        e.own = e.m.own.*;
        gpa.destroy(e.m.own);
        e.m.own = &e.own;
        e.m.seq = &e.own;
        e.slots = @splat(null);
        e.slots[0] = &e.own;
        e.max_len = o.context;
        e.load_seconds = xpu.decode.seconds(io, t0);
        return e;
    }

    /// The process exits right after: device memory goes with it once the queue is drained.
    pub fn deinit(e: *Engine) void {
        e.r.deinit();
        e.stream.deinit();
        e.gpa.destroy(e);
    }

    pub fn deviceBytes(e: *const Engine) u64 {
        return e.m.device_bytes;
    }

    pub fn vocab(_: *const Engine) usize {
        return @import("core").nanbeige43.vocab;
    }

    pub fn reset(e: *Engine) !void {
        e.m.reset();
    }

    pub fn feed(e: *Engine, token: u32, logits: bool) !void {
        try e.m.forward(&.{token}, logits, null);
    }

    pub fn sync(e: *Engine) !void {
        try e.r.sync();
    }

    pub fn argmax(e: *Engine) !u32 {
        return e.m.argmax();
    }

    pub fn fetchLogits(e: *Engine, out: []f32) !void {
        try e.m.fetchLogits(out);
    }

    pub fn newSeq(e: *Engine) !*Sequence {
        const slot = for (e.slots[1..], 1..) |q, i| {
            if (q == null) break i;
        } else return error.NoFreeSlot;
        const q = try e.m.newSeq();
        q.slot = @intCast(slot);
        e.slots[slot] = q;
        return q;
    }

    pub fn freeSeq(e: *Engine, q: *Sequence) void {
        e.slots[q.slot] = null;
        e.m.freeSeq(q);
    }

    pub fn slotOf(_: *const Engine, q: *const Sequence) u32 {
        return q.slot;
    }

    pub fn bind(e: *Engine, q: *Sequence) void {
        e.m.bind(q);
    }

    /// Prompt tokens [from, to) of the bound stream in windows of at most `rows`; the last window keeps logits.
    pub fn prefillSpan(e: *Engine, ids: []const u32, from: usize, to: usize, rows: u32) !void {
        if (e.m.pos != from) return error.PositionMismatch;
        const w = @min(rows, e.window_rows);
        var t = from;
        while (t < to) {
            const n = @min(w, to - t);
            try e.m.forward(ids[t .. t + n], t + n == ids.len, null);
            t += n;
        }
    }

    /// The pending token and drafts of the bound stream as one window; every row keeps its logits and argmax.
    pub fn verifyRows(e: *Engine, ids: []const u32) !void {
        try e.m.forwardSegs(&.{.{ .q = e.m.seq, .ids = ids }}, .rows, true, null);
    }

    /// Windows of several streams (by slot) in one forward over the weights, each row at its stream's position.
    pub fn verifyMulti(e: *Engine, slots: []const u32, windows: []const []const u32) !void {
        var segs: [model.max_streams]model.Seg = undefined;
        if (slots.len > segs.len) return error.WindowTooWide;
        for (slots, windows, segs[0..slots.len]) |sl, ids, *g| g.* = .{ .q = e.slots[sl] orelse return error.UnknownStream, .ids = ids };
        try e.m.forwardSegs(segs[0..slots.len], .rows, true, null);
    }

    pub fn keepRows(e: *Engine, c: u32) !void {
        try e.m.keepRows(c);
    }

    pub fn rowTokens(e: *Engine, out: []i32) !void {
        try e.m.rowTokens(out);
    }

    pub fn rowLogits(e: *Engine, out: []f32) !void {
        try e.m.rowLogits(out);
    }

    /// No head: the lane core's copies are the drafts.
    pub fn draftKept(_: *Engine, _: []const u32, _: u32, _: u32, _: []u32) !usize {
        return 0;
    }

    pub fn draftFirst(_: *Engine, _: u32, _: u32, _: []u32) !usize {
        return 0;
    }

    /// Window ms by rows on a 16-slot scratch sequence: 1, 2, 4, 8, 16 timed (best of 3), the rest interpolated.
    pub fn timeRounds(e: *Engine, ms: []f64) !f64 {
        const prev = e.m.seq;
        const q = try e.m.newSeqSlots(timing_slots);
        e.m.bind(q);
        defer {
            e.m.bind(prev);
            e.m.freeSeq(q);
        }
        const ids: [model.window_rows]u32 = @splat(1);
        const timed = [_]usize{ 1, 2, 4, 8, model.window_rows };
        std.debug.assert(ms.len == model.window_rows);
        for (timed) |w| {
            var best: f64 = std.math.inf(f64);
            for (0..3) |_| {
                e.m.reset();
                try e.r.sync();
                var ts0: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts0);
                try e.m.forwardSegs(&.{.{ .q = q, .ids = ids[0..w] }}, .rows, true, null);
                try e.r.sync();
                var ts1: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts1);
                best = @min(best, @as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1e3 + @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) / 1e6);
            }
            ms[w - 1] = best;
        }
        for (timed[0 .. timed.len - 1], timed[1..]) |a, b| for (a + 1..b) |w| {
            const f = @as(f64, @floatFromInt(w - a)) / @as(f64, @floatFromInt(b - a));
            ms[w - 1] = ms[a - 1] + f * (ms[b - 1] - ms[a - 1]);
        };
        e.m.reset();
        return 0;
    }

    /// One decode step of the bound stream, with its logits.
    pub fn stepRow(e: *Engine, token: u32) !void {
        try e.m.forward(&.{token}, true, null);
    }

    pub fn snapBytes(e: *const Engine, at: u32) u64 {
        return e.m.snapBytes(at);
    }

    /// The bound stream's state at prompt position `at`, which it has just reached.
    pub fn snapSave(e: *Engine, at: u32) !*Snapshot {
        if (at != e.m.pos) return error.PositionMismatch;
        return e.m.snapSave();
    }

    pub fn snapRestore(e: *Engine, sn: *const Snapshot) !void {
        try e.m.snapRestore(sn);
    }

    pub fn snapDrop(e: *Engine, sn: *Snapshot) void {
        e.m.snapDrop(sn);
    }

    /// The prompt head in windows of at most `rows` tokens, without logits.
    pub fn prefillWindows(e: *Engine, head: []const u32, rows: u32) !void {
        var t: usize = 0;
        const w = @min(rows, e.window_rows);
        while (t < head.len) {
            const n = @min(w, head.len - t);
            try e.m.forward(head[t .. t + n], false, null);
            t += n;
        }
        try e.r.sync();
    }
};

test "nanbeige xpu timing stream: KV for its 16 positions, not the context's (2048: 352 MiB -> 2.75 MiB)" {
    try std.testing.expectEqual(@as(u64, 44 * 2 * 16 * 8 * 128 * 2), model.seqBytes(timing_slots));
    try std.testing.expectEqual(@as(u64, 352 << 20), model.seqBytes(model.context_limit));
    try std.testing.expect(timing_slots >= model.window_rows);
}
