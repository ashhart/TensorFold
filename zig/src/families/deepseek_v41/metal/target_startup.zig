//! Slot prefix resume (zero-copy in-place reuse or snapshot restore) and end-of-turn prompt-cache save.
const std = @import("std");
const snapshots = @import("snapshots.zig");
const vrows = @import("vision_rows.zig");
const target_ = @import("target.zig");
const Target = target_.Target;
const Slot = target_.Slot;

/// Longest valid prefix hit: prefers zero-copy in-place reuse with tail clear, else cached snapshot or full clear.
pub fn resumeSlot(t: *Target, s: *Slot, ids: []const u32, images: []const vrows.Image) !?*snapshots.Entry {
    const c = t.env.c;
    const replay = t.opt.prompt.isReplay();
    const prev_kept = s.kept_len;
    const prev_replay = s.kept_replay;
    s.kept_len = 0;
    var in_place = t.pool == null and t.cache.on() and !s.prompt_rows_mode and
        prev_kept > 0 and prev_kept < ids.len and prev_replay == replay and
        s.hist.items.len >= prev_kept and std.mem.eql(u32, s.hist.items[0..prev_kept], ids[0..prev_kept]);
    if (in_place) for (images) |im| if (prev_kept > im.at and prev_kept < im.at + im.tokens) {
        in_place = false;
    };
    var hit = if (t.cache.on() and !s.prompt_rows_mode) t.cache.best(ids, replay) else null;
    if (hit) |e| for (images) |im| if (e.ids.len > im.at and e.ids.len < im.at + im.tokens) {
        hit = null;
    };
    const store_len: usize = if (hit) |e| e.ids.len else 0;
    var at: u32 = 0;
    if (in_place and prev_kept >= store_len) {
        hit = null;
        at = prev_kept;
        snapshots.clearTail(c, &s.kv, at, s.high);
        t.stats.hits += 1;
        t.stats.cached_rows += at;
        s.hist.shrinkRetainingCapacity(at);
        try s.hist.appendSlice(t.a, ids[at..]);
    } else if (hit) |e| {
        at = @intCast(e.ids.len);
        t.cache.restore(c, e, &s.kv, s.high, s.ring);
        t.stats.hits += 1;
        t.stats.cached_rows += at;
        s.hist.clearRetainingCapacity();
        try s.hist.appendSlice(t.a, ids);
    } else {
        snapshots.clear(c, &s.kv, s.high);
        s.hist.clearRetainingCapacity();
        try s.hist.appendSlice(t.a, ids);
    }
    // rows a failed whole prompt left are freed; the shared prompt runner reads this slot's rows, or none
    if (s.image_rows) |*r| r.deinit();
    s.image_rows = null;
    if (images.len > 0) s.image_rows = try vrows.Rows.build(t.a, t.env.device, &t.tower.?, images, @intCast(ids.len), t.pr.?.max_chunk, at);
    t.pr.?.images = if (s.image_rows) |*r| r else null;
    s.resumed = at;
    s.tail.end = at;
    s.tail.done = at;
    s.high = @max(at, ids.len);
    return hit;
}

/// Keeps a cleanly released slot state in place for zero-copy reuse and stores it in the prompt cache.
pub fn saveReleased(t: *Target, s: *Slot, was_open: bool) void {
    if (!s.whole or was_open or !t.cache.on() or s.prompt_rows_mode) return;
    if (t.pool == null) {
        s.kept_len = @intCast(s.hist.items.len);
        s.kept_replay = t.opt.prompt.isReplay();
    }
    t.cache.save(t.env.c, &s.kv, s.hist.items, s.ring, null, t.opt.prompt.isReplay()) catch {};
}
