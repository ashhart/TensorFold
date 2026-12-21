//! Cache invalidation is immediate; storage and peer drops wait for a host boundary and the last restore borrower.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");

/// Called inside backend operations: no destruction, allocation, or peer command is allowed here.
pub fn expired(s: *pc.Store, saved: pc.Saved) void {
    for (s.entries.items) |e| if (e.saved == saved and !e.expired) {
        e.expired = true;
        e.removed_as = .expired;
        e.gone = .expired;
        s.counts.evicted += 1;
        return;
    };
}

/// Deadline-stamp the entries a `keep_seconds` request kept under the salt: serials past `since`.
pub fn confine(s: *pc.Store, since: u64, keep_s: u32) void {
    const until = @import("rows_io.zig").monoMs() + @as(i64, keep_s) * 1000;
    for (s.entries.items) |e| if (!e.expired and e.salt == s.salt and e.serial > since) {
        e.deadline_ms = until;
    };
}

/// A confidential keep past its keep_seconds is expired now; its drop wipes the kept state.
pub fn sweepDeadlines(s: *pc.Store) void {
    if (!s.confidential_keep) return;
    const now = @import("rows_io.zig").monoMs();
    for (s.entries.items) |e| if (!e.expired and e.deadline_ms != 0 and now >= e.deadline_ms) {
        e.expired = true;
        e.removed_as = .expired;
        e.gone = .expired;
        s.counts.evicted += 1;
    };
}

/// Release a host token copy the store owns; a confidential keep zeroes it first, so freed memory holds no prompt.
pub fn freeTokens(s: *pc.Store, tokens: []u32) void {
    if (!s.confidential_keep or tokens.len == 0) return s.gpa.free(tokens);
    std.crypto.secureZero(u32, tokens);
    // rawFree: Allocator.free would fill the zeros with `undefined` first, so the zeros are the last write
    s.gpa.rawFree(std.mem.sliceAsBytes(tokens), .fromByteUnits(@alignOf(u32)), @returnAddress());
}

/// Free an entry and each copy it owns once: `own` backs `tokens` and the first `last`, else each owns its own.
pub fn free(s: *pc.Store, e: *pc.Entry) void {
    if (s.disk) |r| pc.rows.write.dropped(r, e);
    s.family.vtable.drop(s.family.ptr, e.saved);
    freeTokens(s, if (e.own.len > 0) e.own else e.tokens);
    s.gpa.free(e.decode_spans);
    s.gpa.free(e.images);
    if (e.own.len == 0 or e.last.ptr != e.own.ptr) freeTokens(s, e.last);
    e.ext.deinit(s.gpa);
    s.gpa.destroy(e);
}

/// Turn on confidential keeps: records already in the removal ring are wiped, and `remove` writes no new one.
pub fn confide(s: *pc.Store) void {
    s.confidential_keep = true;
    forgetGone(s);
}

/// Zero the removal ring, whose records carry two token ids of each removed prefix, and restart it.
pub fn forgetGone(s: *pc.Store) void {
    std.crypto.secureZero(u8, std.mem.asBytes(&s.gone.recs));
    s.gone.next = 0;
}

/// Reclaim invalid entries between backend operations, keeping every outstanding lookup alive.
pub fn collect(s: *pc.Store) void {
    sweepDeadlines(s);
    var i: usize = 0;
    while (i < s.entries.items.len) {
        const e = s.entries.items[i];
        if (e.expired and e.borrowers == 0 and e.spill_pins == 0) s.remove(i) else i += 1;
    }
}

/// Release a lookup without reporting a restore, including cancellation and admission failure.
pub fn release(s: *pc.Store, e: *pc.Entry) void {
    if (e.borrowers > 0) e.borrowers -= 1;
    collect(s);
}

/// A completed restore updates reuse history; a refusal expires the exact borrowed state.
pub fn resumedWithReason(s: *pc.Store, e: *pc.Entry, prompt: []const u32, failure: ?anyerror) void {
    if (std.mem.indexOfScalar(*pc.Entry, s.entries.items, e) == null) return;
    defer s.release(e);
    if (failure) |err| {
        @import("prompt_cache_restore.zig").report(s.restore_log, .{ .kept = e.at, .prompt = prompt.len, .expired = e.expired, .err = err });
        s.counts.failed += 1;
        e.expired = true;
        e.removed_as = .restore_failed;
        e.gone = .restore_failed;
        return;
    }
    s.clock += 1;
    e.used = e.seen.hit(if (s.keep_warm) e.used else s.clock); // a warm pass's hit does not move the state newer
    @import("prompt_cache_decay.zig").resumed(s, e);
    const branch = @import("prompt_cache_policy.zig").continuedLater(s, e) and !std.mem.eql(u32, prompt, e.last);
    e.branched = e.branched or branch; // an identical re-send adds no branch
    s.counts.hits += 1;
    const last = s.gpa.dupe(u32, prompt) catch return;
    if (e.own.len == 0 or e.last.ptr != e.own.ptr) freeTokens(s, e.last); // the first `last` is the tokens' copy
    e.last = last;
}

/// The longest state `prompt` resumes, in RAM or on disk as a lookup's, borrowed: resumed or release reports it.
pub fn borrow(s: *pc.Store, prompt: []const u32, born: u32, starts: []const u32, spans: []const modes.Span) ?*pc.Entry {
    const ram = s.find(prompt, starts, spans);
    const e = pc.rows.read.recall(s, prompt, born, starts, spans, s.recall(prompt, born, starts, spans, ram)) orelse return null;
    e.borrowers += 1;
    return e;
}
