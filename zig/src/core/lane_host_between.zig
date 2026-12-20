//! TENSORFOLD_PREFILL_BETWEEN: rows of a long prompt's own chunks a visit beside decoders; unset or 0: main's one.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;

pub const env_name: [:0]const u8 = "TENSORFOLD_PREFILL_BETWEEN";

/// The bound in rows from the env; unset or 0 is off. Startup refuses other text (lane_host_env.zig).
pub fn fromEnv() u32 {
    const environment = @import("sys").environment;
    const text = environment.rawText(env_name) orelse return 0;
    return environment.value(u32, env_name, text, 0) catch fromText(text);
}

/// Whole rows; anything else is off.
pub fn fromText(text: []const u8) u32 {
    const t = std.mem.trim(u8, text, " \t");
    if (t.len == 0 or t[0] < '0' or t[0] > '9') return 0;
    return std.fmt.parseInt(u32, t, 10) catch 0;
}

/// Another chunk while on and a stream decodes: one more `step` fits the bound over `long` and any budget over `used`.
pub fn more(bound: u32, step: u32, long: u64, budget: u64, used: u64, decoding: bool) bool {
    if (bound == 0 or step == 0 or !decoding) return false;
    if (long == 0 or long == std.math.maxInt(u64)) return false; // no progress shown: no second call
    if (budget > 0 and used +| step > budget) return false; // a whole next chunk within the budget, or none
    return long +| step <= bound;
}

/// --decode-gap's test: one more step, at this visit's mean step time so far, still ends within `gap_ns`.
pub fn paced(gap_ns: u64, elapsed_ns: u64, steps: u64) bool {
    if (gap_ns == 0) return true; // off: the row bound alone decides
    if (steps == 0 or elapsed_ns >= gap_ns) return false;
    return elapsed_ns +| elapsed_ns / steps <= gap_ns;
}

/// The row bound and, with --decode-gap, the time since the visit began: both must leave room for a whole chunk.
fn again(h: *LaneHost, long: u64, spent: u64, began: ?std.Io.Timestamp, steps: u64) bool {
    const fill = @import("lane_host_fill.zig");
    const gap_ns = @as(u64, h.info_.decode_gap_ms) * std.time.ns_per_ms;
    const bound = if (h.between_rows == 0 and gap_ns > 0) std.math.maxInt(u32) else h.between_rows; // gap: time
    if (!more(bound, h.info_.prefill_step, long, h.share.rows, spent, fill.runnable(h) > 0)) return false;
    const t0 = began orelse return true;
    const ns = t0.durationTo(std.Io.Clock.awake.now(h.io)).toNanoseconds();
    return paced(gap_ns, @intCast(@max(0, ns)), steps);
}

/// With a bound on: the long step at `at` (`used` rows counted), then that prompt's chunks while `again` allows.
pub fn visit(h: *LaneHost, at: usize, used: u64) void {
    const fill = @import("lane_host_fill.zig");
    const job = h.filling.items[at];
    const began: ?std.Io.Timestamp = if (h.info_.decode_gap_ms > 0) std.Io.Clock.awake.now(h.io) else null;
    var steps: u64 = 1;
    var long = fill.longStep(h, at);
    var spent = used +| long; // charged as a short step's rows: repeats run only while a stream decodes
    while (again(h, long, spent, began, steps)) {
        if (std.mem.indexOfScalar(*LaneHost.Job, h.filling.items, job) == null) return; // it ended, failed or requeued
        fill.between(h);
        // the same prompt only: a cancel ends the visit, and a requeued job begins again unbegun
        const i = std.mem.indexOfScalar(*LaneHost.Job, h.filling.items, job) orelse return;
        if (!job.fill_began or !fill.due(h)) return;
        if (fill.runnable(h) == 0) return; // the cancels just taken may have ended the last decoder
        const rows = fill.longStep(h, i);
        long +|= rows;
        spent +|= rows;
        steps += 1;
    }
}

test "prefill between: the env text is whole rows or off" {
    try std.testing.expectEqual(@as(u32, 0), fromText(""));
    try std.testing.expectEqual(@as(u32, 0), fromText("0"));
    try std.testing.expectEqual(@as(u32, 64), fromText(" 64 "));
    try std.testing.expectEqual(@as(u32, 0), fromText("-16"));
    try std.testing.expectEqual(@as(u32, 0), fromText("1.5"));
    try std.testing.expectEqual(@as(u32, 0), fromText("16k"));
    try std.testing.expectEqual(@as(u32, 0), fromText("99999999999"));
}

test "prefill between: another chunk only while one more fits the bound beside a decoder" {
    try std.testing.expect(!more(0, 16, 16, 0, 16, true)); // off: main's one chunk
    try std.testing.expect(more(64, 16, 16, 0, 16, true));
    try std.testing.expect(more(64, 16, 48, 0, 48, true));
    try std.testing.expect(!more(64, 16, 64, 0, 64, true)); // a fifth chunk would pass 64 rows
    try std.testing.expect(!more(40, 16, 32, 0, 32, true)); // 48 > 40: the bound is never passed after the first chunk
    try std.testing.expect(!more(8, 16, 16, 0, 16, true)); // below one chunk: the first chunk alone
    try std.testing.expect(!more(64, 16, 16, 0, 16, false)); // nothing decodes: no pause to bound, main's visit
    try std.testing.expect(!more(64, 0, 16, 0, 16, true)); // whole-prompt backends are not chunked here
    try std.testing.expect(!more(64, 16, std.math.maxInt(u64), 0, std.math.maxInt(u64), true)); // no progress shown
    try std.testing.expect(!more(64, 16, 0, 0, 0, true));
}

test "decode gap: one more step only while this visit's mean step still ends within the gap" {
    try std.testing.expect(paced(0, 1 << 40, 1)); // off: no time test
    try std.testing.expect(paced(100, 40, 1)); // 40 + 40 = 80 <= 100
    try std.testing.expect(paced(100, 50, 1)); // 100: exactly at the gap
    try std.testing.expect(!paced(100, 51, 1)); // 102 would pass it
    try std.testing.expect(paced(100, 75, 3)); // a mean of 25: 100
    try std.testing.expect(!paced(100, 76, 3));
    try std.testing.expect(!paced(100, 100, 4)); // the gap is spent
    try std.testing.expect(!paced(100, 0, 0)); // no step timed yet: no repeat
    try std.testing.expect(!paced(100, std.math.maxInt(u64), 1)); // saturates, never wraps
}

test "prefill between: a set budget stops repeats a whole chunk early; unset leaves the bound alone" {
    try std.testing.expect(!more(64, 16, 16, 16, 16, true)); // budget 16 spent by the first chunk
    try std.testing.expect(more(64, 16, 16, 48, 32, true)); // 16 short rows + 16: one more fits 48
    try std.testing.expect(!more(64, 16, 32, 48, 48, true));
    try std.testing.expect(!more(64, 16, 16, 40, 32, true)); // 48 > 40: no overshoot by a repeat
    try std.testing.expect(!more(64, 16, 16, 8, 16, true)); // below a chunk: the first chunk alone
    try std.testing.expect(more(64, 16, 48, 0, 48, true)); // budget 0 is none
    try std.testing.expect(!more(64, 16, 16, 64, std.math.maxInt(u64), true)); // a step with no progress spent it
}

test {
    _ = @import("lane_host_gap_test.zig");
    _ = @import("stream_capacity.zig");
}
