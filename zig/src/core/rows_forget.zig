//! Remove a token prefix without fencing unrelated saves or unlinking blocks another state still references.
const std = @import("std");
const rows = @import("rows_store.zig");
const write = rows.write;
const matches = @import("prompt_forget.zig").matches;
const Counts = @import("prompt_forget.zig").Counts;
const Stem = rows.chain.Stem;
const Cut = struct { name: rows.chain.Name, first: usize, end: usize, stems: []Stem };

/// Retryable orphan-block cleanup for states whose `.st` unlink succeeded before a later unlink failed.
pub const Pending = struct {
    entries: std.ArrayList(Leftover) = .empty,

    const Leftover = struct { tokens: []u32, stems: []Stem };

    pub fn deinit(p: *Pending, gpa: std.mem.Allocator) void {
        p.clear(gpa);
        p.entries.deinit(gpa);
    }

    pub fn clear(p: *Pending, gpa: std.mem.Allocator) void {
        for (p.entries.items) |item| {
            gpa.free(item.tokens);
            gpa.free(item.stems);
        }
        p.entries.clearRetainingCapacity();
    }

    pub fn matchesAny(p: *const Pending, prefix: []const u32) bool {
        for (p.entries.items) |item| if (matches(item.tokens, prefix)) return true;
        return false;
    }
};

fn writingPrefix(r: *rows.Rows, prefix: []const u32) bool {
    if (r.worker) |w| {
        var jobs: [write.io.max_jobs]?*write.io.Job = undefined;
        w.cancellations(&jobs);
        for (jobs) |job| if (job) |j| if (matches(j.tokens, prefix)) return true;
    }
    return false;
}

pub fn forget(r: *rows.Rows, prefix: []const u32) !Counts {
    if (prefix.len == 0) return error.EmptyPrefix;
    if (r.eviction) |tier| {
        const seen = tier.snapshot();
        return .{ .states = @intCast(seen.records), .bytes = tier.forget() };
    }
    var targeted = writingPrefix(r, prefix) or r.forget_pending.matchesAny(prefix);
    for (r.states.items) |s| targeted = targeted or matches(s.tokens, prefix);
    for (r.queue.items) |q| targeted = targeted or matches(q.entry.tokens, prefix);
    for (r.cadence.deferred.items) |d| targeted = targeted or matches(d.entry.tokens, prefix);
    if (r.job) |j| targeted = targeted or matches(j.entry.tokens, prefix);
    if (!targeted) return .{};
    // Finish staged images before deleting their shared dependencies; queued keeps are never started here.
    if (writingPrefix(r, prefix)) while (r.worker) |w| {
        write.reap(r);
        if (w.pending() == 0) break;
        if (!write.slice.gatherSlice(r, write.slice.idle_slice_ns)) write.io.nap();
    };
    var wants: std.ArrayList(write.Want) = .empty;
    defer wants.deinit(r.gpa);
    var cuts: std.ArrayList(Cut) = .empty;
    defer {
        for (cuts.items) |cut| r.gpa.free(cut.stems);
        cuts.deinit(r.gpa);
    }
    for (r.states.items) |*s| if (matches(s.tokens, prefix)) {
        const first = wants.items.len;
        try r.wantsOf(r.gpa, s, &wants);
        const stems = try r.gpa.alloc(Stem, wants.items.len - first);
        errdefer r.gpa.free(stems);
        for (wants.items[first..], stems) |w, *stem| stem.* = rows.chain.stem(w.name);
        try cuts.append(r.gpa, .{ .name = s.name, .first = first, .end = wants.items.len, .stems = stems });
    };
    try r.forget_pending.entries.ensureUnusedCapacity(r.gpa, cuts.items.len);
    // All fallible allocation precedes invalidation, including retryable pending-block cleanup metadata.
    const before = r.held();
    var i = r.queue.items.len;
    while (i > 0) {
        i -= 1;
        const e = r.queue.items[i].entry;
        if (matches(e.tokens, prefix)) write.dropped(r, e);
    }
    i = r.cadence.deferred.items.len;
    while (i > 0) {
        i -= 1;
        const e = r.cadence.deferred.items[i].entry;
        if (matches(e.tokens, prefix)) write.dropped(r, e);
    }
    if (r.job) |j| if (matches(j.entry.tokens, prefix)) write.abort(r, j);
    var out: Counts = .{};
    for (cuts.items) |*cut| {
        const index = r.find(cut.name).?;
        try r.file_io.unlinkName(r.dir, cut.name, ".st");
        const s = r.states.orderedRemove(index);
        r.read_cache.invalidate(r.gpa, s.name, .state);
        r.ref(wants.items[cut.first..cut.end], -1);
        r.gpa.free(s.spans);
        r.gpa.free(s.starts);
        r.forget_pending.entries.appendAssumeCapacity(.{ .tokens = s.tokens, .stems = cut.stems });
        cut.stems = &.{};
        out.states += 1;
    }
    // No global fence: unrelated staged writes retain the blocks they name.
    var pi: usize = 0;
    while (pi < r.forget_pending.entries.items.len) {
        const item = &r.forget_pending.entries.items[pi];
        if (!matches(item.tokens, prefix)) {
            pi += 1;
            continue;
        }
        for (item.stems) |stem| {
            if (r.blocks.get(stem)) |blk| if (blk.refs != 0) continue;
            if (write.wanted(r, stem)) continue;
            try r.file_io.unlinkName(r.dir, stem, ".blk");
            r.read_cache.invalidateStem(r.gpa, stem);
            _ = r.blocks.remove(stem);
        }
        r.gpa.free(item.tokens);
        r.gpa.free(item.stems);
        _ = r.forget_pending.entries.orderedRemove(pi);
    }
    out.bytes = before - r.held();
    return out;
}
