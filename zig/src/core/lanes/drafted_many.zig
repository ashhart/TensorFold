//! Batched prompt prefill for Drafted: streams chunk taps into the drafter or absorbs once after the pass.
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;

pub fn prefillMany(x: anytype, streams: []const *Stream) anyerror!bool {
    if (x.drafter.facts().one_stream) return false;
    var any_drafts = false;
    for (streams) |s| {
        if (x.lanes.contains(s) or x.others.contains(s)) return false;
        any_drafts = any_drafts or s.drafts;
    }
    if (!any_drafts) return x.target.vtable.prefill_many.?(x.target.ptr, streams);
    if (x.target.vtable.prefill_many_features) |streamed| return prefillManyStreamed(x, streamed, streams);
    if (!try x.target.vtable.prefill_many.?(x.target.ptr, streams)) return false;
    errdefer rollbackOpened(x, streams);
    for (streams) |s| if (s.drafts) {
        try openLane(x, s);
        if (x.wantsPromptAbsorb(s)) try x.absorbPromptRange(s, x.passStart(s), s.prompt_len);
    };
    return true;
}

fn prefillManyStreamed(
    x: anytype,
    streamed: *const fn (*anyopaque, []const *Stream, []const u32, be.FeatureSink) anyerror!bool,
    streams: []const *Stream,
) anyerror!bool {
    const X = @TypeOf(x.*);
    const Sink = struct {
        d: *X,
        fn take(ptr: *anyopaque, s: *Stream, f: be.Features, start: u64) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            if (!s.drafts) return;
            if (!c.d.lanes.contains(s)) try openLane(c.d, s);
            if (!c.d.wantsPromptAbsorb(s)) return;
            const reach = c.d.drafter.facts().prompt_reach;
            const need_from: u64 = if (reach > 0) (s.prompt().len -| 1) -| reach else 0;
            const end = start + f.rows;
            if (end <= need_from) return;
            const cut = @max(start, need_from);
            const rows = if (cut == start) f else try c.d.target.features(s, c.d.drafter.taps(), cut, @intCast(end - cut));
            try c.d.takeChunk(s, rows, cut);
        }
    };
    var sink: Sink = .{ .d = x };
    var target_ok = false;
    errdefer if (target_ok) rollbackOpened(x, streams) else rollbackDrafter(x, streams);
    if (!try streamed(x.target.ptr, streams, x.drafter.taps(), .{ .ptr = &sink, .take = Sink.take })) return false;
    target_ok = true;
    for (streams) |s| if (s.drafts and !x.lanes.contains(s)) try openLane(x, s);
    return true;
}

fn openLane(x: anytype, s: *Stream) !void {
    try x.lanes.ensureUnusedCapacity(x.gpa, 1);
    try x.drafter.open(s);
    x.lanes.putAssumeCapacity(s, .{});
}

fn rollbackDrafter(x: anytype, streams: []const *Stream) void {
    for (streams) |s| if (x.lanes.remove(s)) x.drafter.release(s);
}

fn rollbackOpened(x: anytype, streams: []const *Stream) void {
    for (streams) |s| {
        x.dropStream(s);
        s.cached = 0;
        s.fill_at.store(0, .release);
    }
}
