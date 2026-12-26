//! O(1) segmented hot-cold frame queues and epoch-decayed page frequency tracker for `kv_tier.Tier`.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Sentinel matching `kv_tier.none`: no frame link.
pub const none: u32 = std.math.maxInt(u32);

/// Eviction policy: segmented hot-cold frequency tiering or strict O(1) LRU.
pub const Policy = enum(u8) { hot_cold, lru };

/// Placement zone of one device frame.
pub const Zone = enum(u8) { free, cold, hot, lent };

/// Configuration for hot-cold frame partitioning and access-frequency decay.
pub const Options = struct {
    policy: Policy = .hot_cold,
    hot_cap: ?usize = null,
    promote_hits: u8 = 2,
    decay_period: u64 = 0,
};

/// Cumulative tier access, promotion, demotion, cooling, and eviction counts.
pub const Stats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    hot_hits: u64 = 0,
    cold_hits: u64 = 0,
    promotions: u64 = 0,
    demotions: u64 = 0,
    evictions: u64 = 0,
    cooled: u64 = 0,
};

/// Intrusive cold/hot doubly-linked frame queues paired with O(1) epoch-decayed per-page hit counters.
pub const Queues = struct {
    prev: []u32,
    next: []u32,
    zone: []Zone,
    page_hits: []u8,
    page_epoch: []u32,
    cold_head: u32 = none,
    cold_tail: u32 = none,
    hot_head: u32 = none,
    hot_tail: u32 = none,
    ncold: usize = 0,
    nhot: usize = 0,
    policy: Policy,
    hot_cap: usize,
    promote_hits: u8,
    decay_period: u64,
    decay_left: u64,
    epoch: u32 = 0,
    accesses: u64 = 0,
    stats: Stats = .{},

    pub fn init(gpa: Allocator, npages: usize, frames: usize, opts: Options) !Queues {
        if (opts.promote_hits == 0) return error.BadTierGeometry;
        const prev = try gpa.alloc(u32, frames);
        errdefer gpa.free(prev);
        const next = try gpa.alloc(u32, frames);
        errdefer gpa.free(next);
        const zone = try gpa.alloc(Zone, frames);
        errdefer gpa.free(zone);
        const page_hits = try gpa.alloc(u8, npages);
        errdefer gpa.free(page_hits);
        const page_epoch = try gpa.alloc(u32, npages);
        @memset(prev, none);
        @memset(next, none);
        @memset(zone, .free);
        @memset(page_hits, 0);
        @memset(page_epoch, 0);
        const default_hot: usize = if (frames >= 2) frames - @max(@as(usize, 1), frames / 4) else 0;
        const max_hot: usize = if (frames >= 2) frames - 1 else 0;
        const hot_cap = @min(opts.hot_cap orelse default_hot, max_hot);
        const decay_period = if (opts.decay_period > 0) opts.decay_period else @max(@as(u64, frames) * 4, 64);
        return .{
            .prev = prev,
            .next = next,
            .zone = zone,
            .page_hits = page_hits,
            .page_epoch = page_epoch,
            .policy = opts.policy,
            .hot_cap = hot_cap,
            .promote_hits = opts.promote_hits,
            .decay_period = decay_period,
            .decay_left = decay_period,
        };
    }

    pub fn deinit(q: *Queues, gpa: Allocator) void {
        gpa.free(q.prev);
        gpa.free(q.next);
        gpa.free(q.zone);
        gpa.free(q.page_hits);
        gpa.free(q.page_epoch);
        q.* = undefined;
    }

    /// Maximum protected hot frames for current non-lent capacity (reserves one cold frame when >= 2).
    pub fn effectiveHotCap(q: *const Queues, frames: usize, nlent: usize) usize {
        if (q.policy == .lru) return 0;
        const avail = frames -| nlent;
        if (avail <= 1) return 0;
        return @min(q.hot_cap, avail - 1);
    }

    /// Current decayed access count of logical `page` without mutating epoch or counters.
    pub fn decayedHits(q: *const Queues, page: u32) u8 {
        const delta = q.epoch -| q.page_epoch[page];
        return if (delta >= 8) 0 else q.page_hits[page] >> @intCast(delta);
    }

    /// Map a newly taken frame at the MRU tail of the cold probation queue.
    pub fn onMap(q: *Queues, f: u32) void {
        std.debug.assert(q.zone[f] == .free);
        q.attachTail(f, .cold);
    }

    /// Record an access on mapped frame `f` of `page`, updating frequency and promoting to hot when eligible.
    pub fn onTouch(q: *Queues, f: u32, page: u32, frames: usize, nlent: usize, page_of: []const u32) void {
        const hits = q.recordAccess(page);
        if (q.policy == .lru) {
            q.moveToTail(f, .cold);
            return;
        }
        if (q.zone[f] == .hot) {
            q.moveToTail(f, .hot);
            return;
        }
        const cap = q.effectiveHotCap(frames, nlent);
        if (hits >= q.promote_hits and cap > 0) {
            q.detach(f);
            q.attachTail(f, .hot);
            q.stats.promotions += 1;
            q.rebalanceHot(frames, nlent, page_of);
        } else {
            q.moveToTail(f, .cold);
        }
    }

    /// Demote a paused session's clean unpinned page to the front of the cold victim queue and clear its hot credit.
    pub fn onCool(q: *Queues, f_opt: ?u32, page: u32) bool {
        q.page_hits[page] = 0;
        q.page_epoch[page] = q.epoch;
        const f = f_opt orelse return false;
        const was_hot = q.zone[f] == .hot;
        q.detach(f);
        q.attachHead(f, .cold);
        if (was_hot) q.stats.demotions += 1;
        q.stats.cooled += 1;
        return true;
    }

    /// Unlink a mapped frame and return it to the free zone.
    pub fn onUnmap(q: *Queues, f: u32) void {
        q.detach(f);
        q.zone[f] = .free;
    }

    /// Mark `f` lent and demote excess hot frames if remaining cache capacity shrank below `nhot`.
    pub fn onLend(q: *Queues, f: u32, frames: usize, nlent: usize, page_of: []const u32) void {
        std.debug.assert(q.zone[f] == .free);
        q.zone[f] = .lent;
        q.rebalanceHot(frames, nlent, page_of);
    }

    /// Return a lent frame to the free zone.
    pub fn onGiveBack(q: *Queues, f: u32) void {
        std.debug.assert(q.zone[f] == .lent);
        q.zone[f] = .free;
    }

    /// Clear ghost frequency history when a logical page's last pool reference is dropped.
    pub fn onFreePage(q: *Queues, page: u32) void {
        q.page_hits[page] = 0;
        q.page_epoch[page] = 0;
    }

    /// Switch policy in place; moving to `.lru` merges hot and cold queues in ascending `stamp` order.
    pub fn setPolicy(q: *Queues, policy: Policy, frames: usize, nlent: usize, page_of: []const u32, stamp: []const u64) void {
        if (q.policy == policy) return;
        q.policy = policy;
        if (policy == .lru) {
            q.mergeHotIntoColdByStamp(stamp);
        } else {
            q.rebalanceHot(frames, nlent, page_of);
        }
    }

    /// First evictable frame in the cold queue (head-to-tail: cooled first, then oldest probation/demoted).
    pub fn victimCold(q: *const Queues, page_of: []const u32, pinned: []const u32, dirty: []const bool, ignore_pins: bool, ignore_dirty: bool) ?u32 {
        return walkVictim(q.cold_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty);
    }

    /// Select the victim frame for a miss on `incoming`: prefers cold, reclaiming stale hot on a ghost hit.
    pub fn victimForMiss(
        q: *const Queues,
        incoming: u32,
        page_of: []const u32,
        pinned: []const u32,
        dirty: []const bool,
        stamp: []const u64,
        ignore_pins: bool,
        ignore_dirty: bool,
    ) ?u32 {
        const cf = walkVictim(q.cold_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty);
        if (q.policy == .hot_cold and cf != null and q.decayedHits(incoming) >= 1) {
            const cp = page_of[cf.?];
            if (cp != none and q.decayedHits(cp) > 0) {
                if (walkVictim(q.hot_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty)) |hf| {
                    if (stamp[hf] < stamp[cf.?]) return hf;
                }
            }
        }
        return cf orelse walkVictim(q.hot_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty);
    }

    /// First evictable frame across cold first, then hot LRU head when no cold frame can be evicted.
    pub fn victimAny(q: *const Queues, page_of: []const u32, pinned: []const u32, dirty: []const bool, ignore_pins: bool, ignore_dirty: bool) ?u32 {
        return walkVictim(q.cold_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty) orelse
            walkVictim(q.hot_head, q.next, page_of, pinned, dirty, ignore_pins, ignore_dirty);
    }

    /// Verify every intrusive list link, zone assignment, count, and hot capacity invariant.
    pub fn audit(q: *const Queues, page_of: []const u32, lent_mark: []const bool, nfree: usize, nlent: usize) error{Broken}!void {
        const frames = page_of.len;
        if (q.ncold + q.nhot + nfree + nlent != frames) return error.Broken;
        if (q.nhot > q.effectiveHotCap(frames, nlent)) return error.Broken;
        for (q.zone, page_of, lent_mark, 0..) |z, p, lm, f| {
            switch (z) {
                .free => if (p != none or lm or q.prev[f] != none or q.next[f] != none) return error.Broken,
                .lent => if (p != none or !lm or q.prev[f] != none or q.next[f] != none) return error.Broken,
                .cold, .hot => if (p == none or lm) return error.Broken,
            }
        }
        try q.auditList(q.cold_head, q.cold_tail, q.ncold, .cold);
        try q.auditList(q.hot_head, q.hot_tail, q.nhot, .hot);
    }

    /// Mix hot-cold queue topology, policy, and frequency state into the lockstep rank digest.
    pub fn hashInto(q: *const Queues, h: *std.hash.Wyhash) void {
        h.update(std.mem.sliceAsBytes(q.zone));
        h.update(std.mem.sliceAsBytes(q.prev));
        h.update(std.mem.sliceAsBytes(q.next));
        h.update(q.page_hits);
        h.update(std.mem.sliceAsBytes(q.page_epoch));
        const scalars = [_]u64{
            q.cold_head,    q.cold_tail,    q.hot_head,            q.hot_tail,
            q.ncold,        q.nhot,         @backingInt(q.policy), q.hot_cap,
            q.promote_hits, q.decay_period, q.decay_left,          q.epoch,
            q.accesses,
        };
        h.update(std.mem.sliceAsBytes(&scalars));
    }

    fn recordAccess(q: *Queues, page: u32) u8 {
        q.accesses +|= 1;
        q.decay_left -= 1;
        if (q.decay_left == 0) {
            q.decay_left = q.decay_period;
            q.epoch +|= 1;
        }
        const h = q.decayedHits(page) +| 1;
        q.page_hits[page] = h;
        q.page_epoch[page] = q.epoch;
        return h;
    }

    pub fn rebalanceHot(q: *Queues, frames: usize, nlent: usize, page_of: []const u32) void {
        const cap = q.effectiveHotCap(frames, nlent);
        const clamp = q.promote_hits -| 1;
        while (q.nhot > cap) {
            const f = q.hot_head;
            q.detach(f);
            const p = page_of[f];
            if (p != none) {
                q.page_hits[p] = @min(q.decayedHits(p), clamp);
                q.page_epoch[p] = q.epoch;
            }
            q.attachTail(f, .cold);
            q.stats.demotions += 1;
        }
    }

    fn mergeHotIntoColdByStamp(q: *Queues, stamp: []const u64) void {
        const total = q.ncold + q.nhot;
        if (q.nhot > 0) {
            if (q.cold_tail != none) {
                q.next[q.cold_tail] = q.hot_head;
                q.prev[q.hot_head] = q.cold_tail;
            } else {
                q.cold_head = q.hot_head;
            }
            q.cold_tail = q.hot_tail;
            var f = q.hot_head;
            while (f != none) : (f = q.next[f]) q.zone[f] = .cold;
            q.hot_head = none;
            q.hot_tail = none;
            q.ncold = total;
            q.nhot = 0;
        }
        if (total <= 1) return;
        q.sortColdByStamp(stamp);
    }

    fn sortColdByStamp(q: *Queues, stamp: []const u64) void {
        var width: usize = 1;
        while (width < q.ncold) : (width *= 2) {
            var new_head: u32 = none;
            var new_tail: u32 = none;
            var cur = q.cold_head;
            while (cur != none) {
                const left = cur;
                const right = splitRun(q.next, left, width);
                const rest = splitRun(q.next, right, width);
                var a = left;
                var b = right;
                while (a != none or b != none) {
                    const pick_a = b == none or (a != none and (stamp[a] < stamp[b] or (stamp[a] == stamp[b] and a < b)));
                    const f = if (pick_a) a else b;
                    if (pick_a) a = q.next[f] else b = q.next[f];
                    q.prev[f] = new_tail;
                    q.next[f] = none;
                    if (new_tail != none) q.next[new_tail] = f else new_head = f;
                    new_tail = f;
                }
                cur = rest;
            }
            q.cold_head = new_head;
            q.cold_tail = new_tail;
        }
    }

    fn moveToTail(q: *Queues, f: u32, target: Zone) void {
        const tail = if (target == .hot) q.hot_tail else q.cold_tail;
        if (q.zone[f] == target and tail == f) return;
        q.detach(f);
        q.attachTail(f, target);
    }

    fn attachHead(q: *Queues, f: u32, target: Zone) void {
        const head = if (target == .hot) &q.hot_head else &q.cold_head;
        const tail = if (target == .hot) &q.hot_tail else &q.cold_tail;
        const count = if (target == .hot) &q.nhot else &q.ncold;
        q.prev[f] = none;
        q.next[f] = head.*;
        if (head.* != none) q.prev[head.*] = f else tail.* = f;
        head.* = f;
        q.zone[f] = target;
        count.* += 1;
    }

    fn attachTail(q: *Queues, f: u32, target: Zone) void {
        const head = if (target == .hot) &q.hot_head else &q.cold_head;
        const tail = if (target == .hot) &q.hot_tail else &q.cold_tail;
        const count = if (target == .hot) &q.nhot else &q.ncold;
        q.prev[f] = tail.*;
        q.next[f] = none;
        if (tail.* != none) q.next[tail.*] = f else head.* = f;
        tail.* = f;
        q.zone[f] = target;
        count.* += 1;
    }

    fn detach(q: *Queues, f: u32) void {
        const head = if (q.zone[f] == .hot) &q.hot_head else &q.cold_head;
        const tail = if (q.zone[f] == .hot) &q.hot_tail else &q.cold_tail;
        const count = if (q.zone[f] == .hot) &q.nhot else &q.ncold;
        const p = q.prev[f];
        const n = q.next[f];
        if (p != none) q.next[p] = n else head.* = n;
        if (n != none) q.prev[n] = p else tail.* = p;
        q.prev[f] = none;
        q.next[f] = none;
        count.* -= 1;
    }

    fn auditList(q: *const Queues, head: u32, tail: u32, expected: usize, z: Zone) error{Broken}!void {
        if (expected == 0) {
            if (head != none or tail != none) return error.Broken;
            return;
        }
        if (head == none or tail == none or q.prev[head] != none or q.next[tail] != none) return error.Broken;
        var seen: usize = 0;
        var cur = head;
        var prev_f: u32 = none;
        while (cur != none) {
            if (seen >= expected or q.zone[cur] != z or q.prev[cur] != prev_f) return error.Broken;
            seen += 1;
            prev_f = cur;
            cur = q.next[cur];
        }
        if (seen != expected or prev_f != tail) return error.Broken;
    }
};

fn splitRun(next: []u32, head: u32, len: usize) u32 {
    if (head == none) return none;
    var cur = head;
    var i: usize = 1;
    while (i < len and next[cur] != none) : (i += 1) cur = next[cur];
    const rest = next[cur];
    next[cur] = none;
    return rest;
}

fn walkVictim(head: u32, next: []const u32, page_of: []const u32, pinned: []const u32, dirty: []const bool, ignore_pins: bool, ignore_dirty: bool) ?u32 {
    var f = head;
    while (f != none) : (f = next[f]) {
        const p = page_of[f];
        if (p == none) continue;
        if (pinned[f] > 0 and !ignore_pins) continue;
        if (dirty[p] and !ignore_dirty) continue;
        return f;
    }
    return null;
}
