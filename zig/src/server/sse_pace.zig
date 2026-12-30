//! Shape live native DeepSeek text bursts on the HTTP reader, with no wait on the engine thread.
const std = @import("std");
const nowNs = @import("clock.zig").nowNs;
const ms = std.time.ns_per_ms;
const hold = 35 * ms;

pub const Pacer = struct {
    previous: ?i96 = null,
    interval: u64 = 16 * ms,

    fn observe(p: *Pacer, now: i96, count: usize) void {
        if (p.previous) |last| {
            const step: u64 = @intCast(std.math.clamp(now - last, 5 * ms, 200 * ms));
            p.interval = std.math.clamp((3 * p.interval + step / count) / 4, 6 * ms, 24 * ms);
        }
        p.previous = now;
    }

    fn delay(p: Pacer, count: usize, elapsed: i96) u64 {
        if (count < 2 or elapsed >= hold) return 0;
        const remaining: u64 = @intCast(hold - @max(elapsed, 0));
        const step = if (count >= 6) p.interval / 2 else p.interval;
        return @min(step, hold / (count - 1), remaining);
    }

    pub fn write(p: *Pacer, g: anytype, gone: anytype, tokens: []const u32, draining: bool, comptime commit: anytype) !void {
        if (!g.srv.config.sse_pace or draining or tokens.len == 0 or g.sink == null or g.sink.?.tokens != null or
            !g.srv.text.native_deepseek or g.srv.text.vtable.format == .kimi or g.tools.len != 0 or g.lp != null or
            g.incremental != null or g.stops.strings.len != 0 or g.deadline_ns != null or g.cancel_sent or
            g.streaming_done or tokens.len >= g.max_tokens -| g.collected.items.len) return commit(g, tokens);
        if (g.asked) |ask| if (ask.load(.acquire)) return commit(g, tokens);
        const m = g.box;
        const start = nowNs(m.io);
        p.observe(start, tokens.len);
        if (tokens.len == 1) return commit(g, tokens);
        for (g.ends) |end| if (std.mem.indexOfScalar(u32, tokens, end) != null) return commit(g, tokens);
        for (tokens, 0..) |_, i| {
            const before = g.streamed.text.items.len + g.streamed_reasoning.text.items.len;
            try commit(g, tokens[i..][0..1]);
            if (i + 1 == tokens.len or g.reason != null) return;
            if (g.streaming_done) return commit(g, tokens[i + 1 ..]);
            const after = g.streamed.text.items.len + g.streamed_reasoning.text.items.len;
            if (before == 0 or after == before) continue;
            const ns = p.delay(tokens.len, nowNs(m.io) - start);
            if (ns == 0) return commit(g, tokens[i + 1 ..]);
            if (g.asked) |ask| if (ask.load(.acquire)) return commit(g, tokens[i + 1 ..]);
            // A new engine event wakes this reader and ends pacing for the rest of the burst.
            m.mutex.lockUncancelable(m.io);
            if (!m.finished and g.chunk_index == m.chunks.items.len) {
                m.cond.waitTimeout(m.io, &m.mutex, .{ .duration = .{ .raw = .fromNanoseconds(ns), .clock = .awake } }) catch {};
            }
            const more = m.finished or g.chunk_index < m.chunks.items.len;
            m.mutex.unlock(m.io);
            if (gone.check()) {
                g.cancel();
                return error.Cancelled;
            }
            if (more) return commit(g, tokens[i + 1 ..]);
        }
    }
};

test "live text pacing bounds each burst, drains larger bursts faster and adapts to the engine" {
    var p: Pacer = .{};
    try std.testing.expectEqual(@as(u64, 0), p.delay(1, 0));
    try std.testing.expectEqual(@as(u64, 16 * ms), p.delay(2, 0));
    try std.testing.expect(p.delay(6, 0) < p.delay(5, 0));
    try std.testing.expectEqual(@as(u64, 1), p.delay(2, hold - 1));
    try std.testing.expectEqual(@as(u64, 0), p.delay(2, hold));
    p.observe(0, 1);
    p.observe(300 * ms, 1);
    try std.testing.expectEqual(@as(u64, 24 * ms), p.interval);
    for (1..16) |i| p.observe(@intCast((300 + i) * ms), 10);
    try std.testing.expectEqual(@as(u64, 6 * ms), p.interval);
    for (2..129) |n| try std.testing.expect(p.delay(n, 0) * (n - 1) <= hold);
}
