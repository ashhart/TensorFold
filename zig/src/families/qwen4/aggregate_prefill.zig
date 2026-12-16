const admission = @import("native_admission.zig");

pub fn run(l: anytype, streams: anytype) !bool {
    const E = @TypeOf(l.e.*);
    if (!l.aggregate_prefill or E.Gpu.kind != .cuda or streams.len < 2 or streams.len > 16) return false;
    if (!l.e.healthy()) return error.Qwen4EngineFailed;
    if (l.e.trace != null or l.e.loopPromptSplit()) return false;
    if (l.e.loop4hc != null or l.e.hc_cascade != null) return false;
    var free: usize = 0;
    for (l.lanes) |lane| free += @intFromBool(lane.stream == null);
    if (streams.len > free) return false;
    const rows = @min(l.e.plan.rows, try admission.verifyRows(l.e.o));
    const window = admission.prefillWindow(l.e.o);
    if (window == 0 or window > l.e.o.window or rows < window) return false;
    for (streams, 0..) |s, i| {
        for (streams[0..i]) |prior| if (prior == s) return false;
        for (l.lanes) |lane| if (lane.stream == s) return false;
        if (s.isCancelled() or s.yields()) return false;
        if (s.prompt_len == 0 or s.prompt_len > l.backend().vtable.many_rows or s.prompt_len > l.e.o.capacity) return false;
        if (s.max_new > l.e.o.capacity - s.prompt_len) return false;
        if (s.images.len != 0 or s.embedding != null or s.reuse.saved != null) return false;
        if (s.logprobs != null or s.prompt_logprobs != null) return false;
        for (s.chunks) |cut| if (cut > 0 and cut < s.prompt_len) return false;
        for (s.reuse.marks) |cut| if (cut > 0 and cut < s.prompt_len) return false;
        for (s.prompt()) |token| if (token >= l.e.c.vocab) return false;
    }
    var acquired: usize = 0;
    errdefer for (streams[0..acquired]) |s| {
        l.backend().release(s);
        s.cached = 0;
        s.fill_at.store(0, .release);
    };
    for (streams) |s| {
        _ = try l.acquire(s);
        acquired += 1;
    }
    var segments: [16]E.Segment = undefined;
    var selected: [16]usize = undefined;
    while (true) {
        var count: usize = 0;
        var used: usize = 0;
        for (streams, 0..) |s, i| {
            if (s.isCancelled()) return error.Cancelled;
            if (s.yields()) return error.Yielded;
            const lane = try l.find(s);
            if (lane.filled == s.prompt_len) continue;
            const n = @min(window, s.prompt_len - lane.filled);
            if (n > rows - used) continue;
            segments[count] = .{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..][0..n] };
            selected[count] = i;
            count += 1;
            used += n;
        }
        if (count == 0) break;
        var problem: @import("config.zig").Problem = .{};
        try l.e.forwardRowsPrefill(segments[0..count], .all, true, false, E.NoDraw{}, &problem);
        for (segments[0..count], selected[0..count]) |seg, i| {
            const lane = try l.find(streams[i]);
            try l.e.keep(lane.slot.?, seg.tokens.len);
        }
        l.e.backend.drain() catch |err| {
            l.e.fail();
            return err;
        };
        for (segments[0..count], selected[0..count]) |seg, i| {
            const lane = try l.find(streams[i]);
            lane.filled += seg.tokens.len;
            streams[i].fill_at.store(@intCast(lane.filled), .release);
        }
    }
    for (streams) |s| for (s.reuse.marks) |cut| {
        if (cut == s.prompt_len) {
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(cut));
            break;
        }
    };
    return true;
}
