//! The paired prompt's one lane, with unchanged layer hooks and host-owned submission at each handoff.
const segments = @import("../../core/segments.zig");

pub fn run(r: anytype, hooks: anytype, layers: usize) !f64 {
    const tp = r.tp.?;
    const fence = try @import("../../core/fence.zig").Fence.init(r.device);
    defer fence.deinit();
    const cb = r.queue.commandBuffer();
    r.begin(cb, if (r.serial) .serial else .concurrent);
    errdefer r.abort();
    var lane: segments.Lane = .{ .k = 0, .cb = cb, .enc = r.enc, .fence = fence };
    try hooks.begin(&lane);
    for (0..layers) |i| {
        lane.enc = r.enc;
        try hooks.pre(&lane, i);
        lane.enc = r.enc;
        try hooks.mixer(&lane, i);
        lane.enc = r.enc;
        try hooks.post(&lane, i);
    }
    lane.enc = r.enc;
    try hooks.finish(&lane);
    const final = try r.finishEncoding(cb);
    try tp.sync.submit(final);
    return tp.sync.takeSeconds();
}
