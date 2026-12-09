//! Shared-round copy width ramp for lanes windows.
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;

/// Config.shared_copy_ramp: a shared round's copy takes its stream's ramp, to the stream's share of the rows less one.
pub fn width(e: *const Engine, s: *const Stream, fallback: u32) u32 {
    if (e.alone or !e.cfg.shared_copy_ramp) return fallback;
    var live: u32 = 0;
    for (e.live.items) |x| live += @intFromBool(!x.finished and !x.paused);
    return @min(s.copy_width orelse e.cfg.first_copy, @max(e.cfg.first_copy, e.cfg.batch_rows / @max(live, 1) -| 1));
}
