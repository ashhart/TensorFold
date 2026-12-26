//! Read-only reporting and the unchanged shared-cut identity used by the paged cache.
const std = @import("std");
pub fn sharedKey(k: anytype) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update(std.mem.sliceAsBytes(k.tokens));
    if (k.ns.namespace != 0 or k.ns.frame != 0 or k.ns.salt != null or k.images.len > 0) { // text in the default Ns hashes as before
        h.update(std.mem.asBytes(&k.ns.namespace));
        h.update(std.mem.asBytes(&k.ns.frame));
        if (k.ns.salt) |salt| h.update(std.mem.asBytes(&salt));
        for (k.images) |i| if (i.at < k.tokens.len) h.update(std.mem.asBytes(&[_]u64{ i.at, i.tokens, i.gh, i.gw, i.hash }));
    }
    return h.final();
}

/// One log line after a prompt pass: where it resumed, how many states it kept, and what the tree holds.
pub fn report(s: anytype, prompt: usize, from: u32, kept: u64) void {
    if (@import("builtin").is_test) return;
    const t = &s.tree;
    std.log.info("prompt cache: {d} tokens, resumed at {d}, kept {d}; {d} states and {d} pages ({d} MiB) of {d} states and {d} pages (hits {d}, misses {d}, evicted {d}, refused {d}, failed {d})", .{ prompt, from, kept, t.snaps, t.heldPages(), t.held() >> 20, s.limits.snaps, s.limits.pages, t.counts.hits, t.counts.misses, t.counts.evicted, t.counts.refused, t.counts.failed });
    if (s.disk) |d| std.log.info("prompt cache disk pages: restored {d}, no page {d}, key mismatch {d}, budget {d}, corrupt {d}, I/O {d}", .{ d.counts.restored, d.counts.no_page, d.counts.key_mismatch, d.counts.budget, d.counts.corrupt, d.counts.io });
    if (s.shm) |x| std.log.info("prompt cache shared pages: restored {d}, published {d}, already shared {d}, no room {d}, failed {d}; {d} MiB in this process's segment", .{ x.counts.restored, x.counts.published, x.counts.known, x.counts.room, x.counts.failed, x.publisher.held >> 20 });
}
