//! Where a prompt chunk may end: at a solo pass's own cuts, or between them on the grid its family keeps exact.
const std = @import("std");
const step_cap = @import("lanes").step_cap;

/// One prompt's cuts. A solo pass starts a forward at each of `starts` and every `step` rows after it.
pub const Cuts = struct {
    step: u32 = 0, // rows of a solo forward; 0: it runs to the next start or to the prompt's end
    grid: u32 = 0, // rows between the cuts allowed inside a solo forward; 0: none, it runs whole
    starts: []const u32 = &.{}, // ascending rows where a solo pass cuts too: request starts and kept states

    pub const Span = struct { from: u32, to: u32 };

    /// The solo forward that runs row `at` of a prompt of `len` rows.
    pub fn solo(c: Cuts, len: u32, at: u32) Span {
        std.debug.assert(at < len);
        var span: Span = .{ .from = 0, .to = len };
        for (c.starts) |s| {
            if (s > at) {
                span.to = @min(len, s);
                break;
            }
            span.from = s;
        }
        if (c.step == 0) return span;
        span.from += (at - span.from) / c.step * c.step;
        span.to = @min(span.to, span.from +| c.step);
        return span;
    }

    /// Where the chunk from `at` ends with `room` rows to spend: within them if a cut allows it, else the nearest.
    pub fn end(c: Cuts, len: u32, at: u32, room: u32) u32 {
        const to = c.solo(len, at).to;
        if (c.grid == 0) return to;
        return @intCast(step_cap.end(at, to, @max(1, room), c.grid));
    }
};

test "a solo pass cuts at every start and every step after it; the last forward ends with the prompt" {
    const t = std.testing;
    const c: Cuts = .{ .step = 4096, .starts = &.{ 5096, 5100 } };
    const Case = struct { at: u32, from: u32, to: u32 };
    for ([_]Case{
        .{ .at = 0, .from = 0, .to = 4096 },
        .{ .at = 4095, .from = 0, .to = 4096 },
        .{ .at = 4096, .from = 4096, .to = 5096 },
        .{ .at = 5097, .from = 5096, .to = 5100 },
        .{ .at = 5100, .from = 5100, .to = 9196 },
        .{ .at = 9999, .from = 9196, .to = 10000 },
    }) |x| try t.expectEqualDeep(Cuts.Span{ .from = x.from, .to = x.to }, c.solo(10000, x.at));
    try t.expectEqualDeep(Cuts.Span{ .from = 0, .to = 700 }, (Cuts{}).solo(700, 699));
    try t.expectEqualDeep(Cuts.Span{ .from = 0, .to = 600 }, (Cuts{ .starts = &.{ 600, 900 } }).solo(700, 0));
}

test "a chunk ends within its rows on the grid, whole where nothing may cut it, and never past a solo cut" {
    const t = std.testing;
    const cut: Cuts = .{ .step = 4096, .grid = 128 };
    try t.expectEqual(1920, cut.end(9000, 0, 2040));
    try t.expectEqual(4096, cut.end(9000, 3968, 2040));
    for ([_]u32{ 0, 5 }) |room| try t.expectEqual(128, cut.end(9000, 0, room)); // the nearest cut when none fits
    try t.expectEqual(9000, cut.end(9000, 8192, 2040));
    const whole: Cuts = .{ .step = 4096 };
    try t.expectEqual(4096, whole.end(9000, 0, 5));
    try t.expectEqual(9000, (Cuts{}).end(9000, 0, 5));
}
