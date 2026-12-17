//! Bounded 2Q and TinyLFU hot-root prefix pinning with lease safety and fail-closed revision checks.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_tracked_sessions: usize = 32;
pub const sketch_rows: usize = 4;
pub const sketch_width: usize = 256;

pub const Tier = enum(u8) { probation = 0, protected = 1 };
pub const AdmitStatus = enum(u8) { admitted = 0, hit = 1, bypassed = 2 };

pub const BlockFingerprint = struct {
    content_hash: u64,
    weight_revision_sha: [32]u8,
    kv_format_id: u32,
};

pub const Config = struct {
    max_blocks: usize,
    pin_budget_bytes: u64,
    protected_budget_bytes: u64,
    min_sessions: u32 = 2,
    promote_hits: u32 = 3,
    decay_interval: u64 = 256,
    weight_revision_sha: [32]u8,
    kv_format_id: u32,

    pub fn validate(self: Config) !void {
        if (self.max_blocks == 0 or self.pin_budget_bytes == 0) return error.InvalidConfig;
        if (self.protected_budget_bytes == 0 or self.protected_budget_bytes > self.pin_budget_bytes)
            return error.InvalidConfig;
        if (self.min_sessions == 0 or self.min_sessions > max_tracked_sessions) return error.InvalidConfig;
        if (self.promote_hits == 0 or self.decay_interval == 0 or self.kv_format_id == 0)
            return error.InvalidConfig;
        if (isZeroDigest(&self.weight_revision_sha)) return error.InvalidConfig;
    }
};

pub const AdmitRequest = struct {
    fingerprint: BlockFingerprint,
    page_id: u64,
    token_count: u32,
    byte_len: u64,
    session_id: u64,
    has_snapshot_lineage: bool = false,
};

pub const ReclaimedPage = struct {
    content_hash: u64,
    page_id: u64,
    byte_len: u64,
    prior_tier: Tier,
    must_zero_before_reuse: bool,
};

pub const AdmitResult = struct {
    status: AdmitStatus,
    tier: ?Tier,
    evicted_count: usize = 0,
    evicted_bytes: u64 = 0,
    must_zero_evictions: usize = 0,
    must_zero_before_reuse: bool = false,
};

pub const RotateResult = struct {
    reclaimed_count: usize,
    reclaimed_bytes: u64,
    must_zero_reclaims: usize,
    deferred_leased_count: usize,
};

pub const BlockView = struct {
    fingerprint: BlockFingerprint,
    page_id: u64,
    token_count: u32,
    byte_len: u64,
    tier: Tier,
    active_leases: u32,
    decayed_hits: u32,
    distinct_sessions: u32,
    had_snapshot_lineage: bool,
};

pub const LeaseToken = struct { lease_id: u64, content_hash: u64, generation: u64 };

pub const Stats = struct {
    total_blocks: usize,
    probation_blocks: usize,
    protected_blocks: usize,
    resident_bytes: u64,
    probation_bytes: u64,
    protected_bytes: u64,
    active_leases: usize,
    decay_epochs: u64,
    evictions: u64,
    bypassed_admissions: u64,
    must_zero_reclaims: u64,
};

const Entry = struct {
    fingerprint: BlockFingerprint,
    page_id: u64,
    token_count: u32,
    byte_len: u64,
    last_touch_seq: u64,
    generation: u64,
    had_snapshot_lineage: bool,
    tier: Tier = .probation,
    active_leases: u32 = 0,
    decayed_hits: u32 = 1,
    stale: bool = false,
    sessions: [max_tracked_sessions]u64 = @splat(0),
    session_count: u8 = 0,
    extra_sessions: u32 = 0,

    fn distinctSessions(self: *const Entry) u32 {
        return @as(u32, self.session_count) +| self.extra_sessions;
    }

    fn recordSession(self: *Entry, session_id: u64) void {
        for (self.sessions[0..self.session_count]) |sid| {
            if (sid == session_id) return;
        }
        if (self.session_count < max_tracked_sessions) {
            self.sessions[self.session_count] = session_id;
            self.session_count += 1;
        } else self.extra_sessions +|= 1;
    }

    fn detachSession(self: *Entry, session_id: u64) void {
        for (self.sessions[0..self.session_count], 0..) |sid, idx| {
            if (sid == session_id) {
                self.session_count -= 1;
                self.sessions[idx] = self.sessions[self.session_count];
                return;
            }
        }
    }

    fn toView(self: *const Entry) BlockView {
        return .{
            .fingerprint = self.fingerprint,
            .page_id = self.page_id,
            .token_count = self.token_count,
            .byte_len = self.byte_len,
            .tier = self.tier,
            .active_leases = self.active_leases,
            .decayed_hits = self.decayed_hits,
            .distinct_sessions = self.distinctSessions(),
            .had_snapshot_lineage = self.had_snapshot_lineage,
        };
    }
};

const ActiveLease = struct { content_hash: u64, generation: u64, session_id: u64 };

const Sketch = struct {
    rows: [sketch_rows][sketch_width]u8 = @splat(@splat(0)),
    ops_since_decay: u64 = 0,
    decay_epochs: u64 = 0,

    fn slot(row: usize, hash: u64) usize {
        const seeds = [_]u64{ 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0xd6e8feb86659fd93 };
        var x = hash ^ seeds[row];
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return @intCast((x ^ (x >> 31)) & (sketch_width - 1));
    }

    fn increment(self: *Sketch, hash: u64, decay_interval: u64) bool {
        for (0..sketch_rows) |r| self.rows[r][slot(r, hash)] +|= 1;
        self.ops_since_decay += 1;
        if (self.ops_since_decay < decay_interval) return false;
        for (0..sketch_rows) |r| {
            for (&self.rows[r]) |*cell| cell.* >>= 1;
        }
        self.ops_since_decay = 0;
        self.decay_epochs += 1;
        return true;
    }

    fn estimate(self: *const Sketch, hash: u64) u8 {
        var best: u8 = std.math.maxInt(u8);
        for (0..sketch_rows) |r| best = @min(best, self.rows[r][slot(r, hash)]);
        return best;
    }
};

pub const PinTable = struct {
    allocator: Allocator,
    config: Config,
    active_weight_revision_sha: [32]u8,
    active_kv_format_id: u32,
    entries: std.AutoHashMapUnmanaged(u64, Entry) = .empty,
    leases: std.AutoHashMapUnmanaged(u64, ActiveLease) = .empty,
    sketch: Sketch = .{},
    seq: u64 = 0,
    next_generation: u64 = 1,
    next_lease_id: u64 = 1,
    tier_blocks: [2]usize = .{ 0, 0 },
    tier_bytes: [2]u64 = .{ 0, 0 },
    evictions: u64 = 0,
    bypassed_admissions: u64 = 0,
    must_zero_reclaims: u64 = 0,

    pub fn init(allocator: Allocator, config: Config) !PinTable {
        try config.validate();
        return .{
            .allocator = allocator,
            .config = config,
            .active_weight_revision_sha = config.weight_revision_sha,
            .active_kv_format_id = config.kv_format_id,
        };
    }

    pub fn deinit(self: *PinTable) void {
        self.entries.deinit(self.allocator);
        self.leases.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn tryDeinit(self: *PinTable) !void {
        if (self.leases.count() != 0) return error.ActiveLeasesRemaining;
        self.deinit();
    }

    pub fn residentBytes(self: *const PinTable) u64 {
        return self.tier_bytes[0] + self.tier_bytes[1];
    }

    pub fn stats(self: *const PinTable) Stats {
        return .{
            .total_blocks = self.entries.count(),
            .probation_blocks = self.tier_blocks[0],
            .protected_blocks = self.tier_blocks[1],
            .resident_bytes = self.residentBytes(),
            .probation_bytes = self.tier_bytes[0],
            .protected_bytes = self.tier_bytes[1],
            .active_leases = self.leases.count(),
            .decay_epochs = self.sketch.decay_epochs,
            .evictions = self.evictions,
            .bypassed_admissions = self.bypassed_admissions,
            .must_zero_reclaims = self.must_zero_reclaims,
        };
    }

    pub fn lookup(self: *const PinTable, fp: BlockFingerprint) !?BlockView {
        try verifyRevision(fp, self.active_weight_revision_sha, self.active_kv_format_id);
        const entry = self.entries.getPtr(fp.content_hash) orelse return null;
        try verifyEntryMatches(entry, fp);
        return entry.toView();
    }

    pub fn touch(self: *PinTable, fp: BlockFingerprint, session_id: u64) !?BlockView {
        try verifyRevision(fp, self.active_weight_revision_sha, self.active_kv_format_id);
        if (session_id == 0) return error.InvalidSessionId;
        const entry = self.entries.getPtr(fp.content_hash) orelse return null;
        try verifyEntryMatches(entry, fp);
        self.recordSketchAndDecay(fp.content_hash);
        try self.touchEntry(entry, session_id);
        self.maybePromote(fp.content_hash);
        return self.entries.getPtr(fp.content_hash).?.toView();
    }

    pub fn admit(self: *PinTable, req: AdmitRequest) !AdmitResult {
        return self.admitWithReport(req, &.{});
    }

    pub fn admitWithReport(self: *PinTable, req: AdmitRequest, reclaimed_out: []ReclaimedPage) !AdmitResult {
        try verifyRevision(req.fingerprint, self.active_weight_revision_sha, self.active_kv_format_id);
        if (req.byte_len == 0 or req.token_count == 0) return error.InvalidBlockSize;
        if (req.session_id == 0) return error.InvalidSessionId;
        if (req.byte_len > self.config.pin_budget_bytes) return error.BlockExceedsBudget;
        if (self.entries.getPtr(req.fingerprint.content_hash)) |existing| {
            try verifyEntryMatches(existing, req.fingerprint);
            if (existing.byte_len != req.byte_len or existing.token_count != req.token_count)
                return error.GeometryMismatch;
            self.recordSketchAndDecay(req.fingerprint.content_hash);
            try self.touchEntry(existing, req.session_id);
            existing.had_snapshot_lineage = existing.had_snapshot_lineage or req.has_snapshot_lineage;
            self.maybePromote(req.fingerprint.content_hash);
            return .{ .status = .hit, .tier = self.entries.getPtr(req.fingerprint.content_hash).?.tier };
        }
        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const gen = try std.math.add(u64, self.next_generation, 1);
        const seq = try std.math.add(u64, self.seq, 1);
        var victims: std.ArrayList(u64) = .empty;
        defer victims.deinit(self.allocator);
        const incoming_freq: u32 = @as(u32, self.sketch.estimate(req.fingerprint.content_hash)) +| 1;
        const can_fit = try self.planEvictions(&victims, req.byte_len, incoming_freq);
        self.recordSketchAndDecay(req.fingerprint.content_hash);
        if (!can_fit) {
            self.bypassed_admissions += 1;
            return .{ .status = .bypassed, .tier = null };
        }
        var evicted_bytes: u64 = 0;
        var must_zero_evictions: usize = 0;
        for (victims.items, 0..) |victim_hash, idx| {
            const page = self.removeEntryUnchecked(victim_hash);
            evicted_bytes += page.byte_len;
            if (page.must_zero_before_reuse) must_zero_evictions += 1;
            if (idx < reclaimed_out.len) reclaimed_out[idx] = page;
        }
        var entry: Entry = .{
            .fingerprint = req.fingerprint,
            .page_id = req.page_id,
            .token_count = req.token_count,
            .byte_len = req.byte_len,
            .last_touch_seq = seq,
            .generation = self.next_generation,
            .had_snapshot_lineage = req.has_snapshot_lineage,
        };
        entry.recordSession(req.session_id);
        self.seq = seq;
        self.next_generation = gen;
        self.entries.putAssumeCapacityNoClobber(req.fingerprint.content_hash, entry);
        self.tier_blocks[0] += 1;
        self.tier_bytes[0] += req.byte_len;
        self.maybePromote(req.fingerprint.content_hash);
        return .{
            .status = .admitted,
            .tier = self.entries.getPtr(req.fingerprint.content_hash).?.tier,
            .evicted_count = victims.items.len,
            .evicted_bytes = evicted_bytes,
            .must_zero_evictions = must_zero_evictions,
            .must_zero_before_reuse = must_zero_evictions > 0,
        };
    }

    pub fn acquireLease(self: *PinTable, fp: BlockFingerprint, session_id: u64) !LeaseToken {
        try verifyRevision(fp, self.active_weight_revision_sha, self.active_kv_format_id);
        if (session_id == 0) return error.InvalidSessionId;
        const entry = self.entries.getPtr(fp.content_hash) orelse return error.BlockNotFound;
        try verifyEntryMatches(entry, fp);
        const next_leases = try std.math.add(u32, entry.active_leases, 1);
        const next_id = try std.math.add(u64, self.next_lease_id, 1);
        const seq = try std.math.add(u64, self.seq, 1);
        try self.leases.ensureUnusedCapacity(self.allocator, 1);
        const lease_id = self.next_lease_id;
        self.next_lease_id = next_id;
        self.seq = seq;
        self.recordSketchAndDecay(fp.content_hash);
        entry.active_leases = next_leases;
        entry.last_touch_seq = seq;
        entry.decayed_hits +|= 1;
        entry.recordSession(session_id);
        const generation = entry.generation;
        self.leases.putAssumeCapacityNoClobber(lease_id, .{
            .content_hash = fp.content_hash,
            .generation = generation,
            .session_id = session_id,
        });
        self.maybePromote(fp.content_hash);
        return .{ .lease_id = lease_id, .content_hash = fp.content_hash, .generation = generation };
    }

    pub fn releaseLease(self: *PinTable, token: LeaseToken) !void {
        if (token.lease_id == 0) return error.InvalidLease;
        const active = self.leases.get(token.lease_id) orelse {
            return if (token.lease_id < self.next_lease_id) error.DoubleRelease else error.UnknownLease;
        };
        if (active.content_hash != token.content_hash or active.generation != token.generation)
            return error.InvalidLease;
        const entry = self.entries.getPtr(active.content_hash) orelse return error.InvalidLease;
        if (entry.active_leases == 0 or entry.generation != token.generation) return error.InvalidLease;
        _ = self.leases.remove(token.lease_id);
        entry.active_leases -= 1;
    }

    pub fn evictBlock(self: *PinTable, content_hash: u64) !ReclaimedPage {
        const entry = self.entries.getPtr(content_hash) orelse return error.BlockNotFound;
        if (entry.active_leases > 0) return error.BlockLeased;
        return self.removeEntryUnchecked(content_hash);
    }

    pub fn rotateRevision(
        self: *PinTable,
        new_weight_revision_sha: [32]u8,
        new_kv_format_id: u32,
        reclaimed_out: []ReclaimedPage,
    ) !RotateResult {
        if (new_kv_format_id == 0 or isZeroDigest(&new_weight_revision_sha)) return error.InvalidConfig;
        var to_reclaim: std.ArrayList(u64) = .empty;
        defer to_reclaim.deinit(self.allocator);
        var deferred_leased: usize = 0;
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            const e = kv.value_ptr;
            if (!matchesRevision(e.fingerprint, new_weight_revision_sha, new_kv_format_id)) {
                if (e.active_leases == 0) try to_reclaim.append(self.allocator, kv.key_ptr.*) else deferred_leased += 1;
            }
        }
        std.mem.sort(u64, to_reclaim.items, {}, std.sort.asc(u64));
        self.active_weight_revision_sha = new_weight_revision_sha;
        self.active_kv_format_id = new_kv_format_id;
        var mark_it = self.entries.valueIterator();
        while (mark_it.next()) |e| {
            if (!matchesRevision(e.fingerprint, new_weight_revision_sha, new_kv_format_id)) e.stale = true;
        }
        var reclaimed_bytes: u64 = 0;
        var must_zero_count: usize = 0;
        for (to_reclaim.items, 0..) |hash, idx| {
            const page = self.removeEntryUnchecked(hash);
            reclaimed_bytes += page.byte_len;
            if (page.must_zero_before_reuse) must_zero_count += 1;
            if (idx < reclaimed_out.len) reclaimed_out[idx] = page;
        }
        return .{
            .reclaimed_count = to_reclaim.items.len,
            .reclaimed_bytes = reclaimed_bytes,
            .must_zero_reclaims = must_zero_count,
            .deferred_leased_count = deferred_leased,
        };
    }

    pub fn detachSession(self: *PinTable, session_id: u64) void {
        if (session_id == 0) return;
        var it = self.entries.valueIterator();
        while (it.next()) |entry| entry.detachSession(session_id);
    }

    fn touchEntry(self: *PinTable, entry: *Entry, session_id: u64) !void {
        self.seq = try std.math.add(u64, self.seq, 1);
        entry.last_touch_seq = self.seq;
        entry.decayed_hits +|= 1;
        entry.recordSession(session_id);
    }

    fn recordSketchAndDecay(self: *PinTable, hash: u64) void {
        if (!self.sketch.increment(hash, self.config.decay_interval)) return;
        var it = self.entries.valueIterator();
        while (it.next()) |entry| entry.decayed_hits = @max(@as(u32, 1), entry.decayed_hits >> 1);
    }

    fn moveToTier(self: *PinTable, entry: *Entry, target: Tier) void {
        if (entry.tier == target) return;
        const src: usize = @backingInt(entry.tier);
        const dst: usize = @backingInt(target);
        self.tier_blocks[src] -= 1;
        self.tier_bytes[src] -= entry.byte_len;
        self.tier_blocks[dst] += 1;
        self.tier_bytes[dst] += entry.byte_len;
        entry.tier = target;
    }

    fn maybePromote(self: *PinTable, content_hash: u64) void {
        const entry = self.entries.getPtr(content_hash) orelse return;
        const hot = !entry.stale and (entry.distinctSessions() >= self.config.min_sessions or
            entry.decayed_hits >= self.config.promote_hits);
        if (entry.tier == .protected or !hot or entry.byte_len > self.config.protected_budget_bytes) return;
        const remaining_bytes = self.config.protected_budget_bytes - entry.byte_len;
        var projected_bytes = self.tier_bytes[1];
        var it = self.entries.valueIterator();
        while (projected_bytes > remaining_bytes) {
            const cur = it.next() orelse return;
            if (cur.tier == .protected and cur.active_leases == 0 and isStrictlyHotter(entry, cur))
                projected_bytes -= cur.byte_len;
        }
        while (self.tier_bytes[1] > remaining_bytes) {
            const demote_hash = self.findColdestDemotableProtected(content_hash, entry) orelse return;
            self.moveToTier(self.entries.getPtr(demote_hash).?, .probation);
        }
        self.moveToTier(self.entries.getPtr(content_hash).?, .protected);
    }

    fn findColdestDemotableProtected(self: *const PinTable, exclude_hash: u64, candidate: *const Entry) ?u64 {
        var best_hash: ?u64 = null;
        var best_entry: ?*const Entry = null;
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.* == exclude_hash) continue;
            const cur = kv.value_ptr;
            if (cur.tier != .protected or cur.active_leases > 0 or !isStrictlyHotter(candidate, cur)) continue;
            if (best_entry == null or isColderVictim(cur, kv.key_ptr.*, best_entry.?, best_hash.?)) {
                best_hash = kv.key_ptr.*;
                best_entry = cur;
            }
        }
        return best_hash;
    }

    fn planEvictions(self: *const PinTable, victims: *std.ArrayList(u64), needed_bytes: u64, incoming_freq: u32) !bool {
        var projected_blocks = self.entries.count();
        var projected_bytes = self.residentBytes();
        while (projected_blocks >= self.config.max_blocks or
            needed_bytes > self.config.pin_budget_bytes - projected_bytes)
        {
            const next_hash = self.pickNextVictim(victims.items, incoming_freq) orelse return false;
            try victims.append(self.allocator, next_hash);
            projected_blocks -= 1;
            projected_bytes -= self.entries.getPtr(next_hash).?.byte_len;
        }
        return true;
    }

    fn pickNextVictim(self: *const PinTable, already_picked: []const u64, incoming_freq: u32) ?u64 {
        var best_hash: ?u64 = null;
        var best_prio: u8 = 255;
        var best_entry: ?*const Entry = null;
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            const hash = kv.key_ptr.*;
            const entry = kv.value_ptr;
            if (entry.active_leases > 0 or containsHash(already_picked, hash)) continue;
            const can_evict_prot = entry.distinctSessions() < self.config.min_sessions and
                incoming_freq > @max(self.config.promote_hits, entry.decayed_hits);
            const prio: u8 = if (entry.stale) 0 else if (entry.tier == .probation) 1 else if (can_evict_prot) 2 else continue;
            if (best_entry == null or prio < best_prio or
                (prio == best_prio and isEarlierLru(entry, hash, best_entry.?, best_hash.?)))
            {
                best_hash = hash;
                best_prio = prio;
                best_entry = entry;
            }
        }
        return best_hash;
    }

    fn removeEntryUnchecked(self: *PinTable, content_hash: u64) ReclaimedPage {
        const entry = self.entries.fetchRemove(content_hash).?.value;
        const idx: usize = @backingInt(entry.tier);
        self.tier_blocks[idx] -= 1;
        self.tier_bytes[idx] -= entry.byte_len;
        self.evictions += 1;
        if (entry.had_snapshot_lineage) self.must_zero_reclaims += 1;
        return .{
            .content_hash = content_hash,
            .page_id = entry.page_id,
            .byte_len = entry.byte_len,
            .prior_tier = entry.tier,
            .must_zero_before_reuse = entry.had_snapshot_lineage,
        };
    }
};

fn verifyRevision(fp: BlockFingerprint, rev: [32]u8, fmt: u32) !void {
    if (!std.crypto.timing_safe.eql([32]u8, fp.weight_revision_sha, rev)) return error.RevisionMismatch;
    if (fp.kv_format_id != fmt) return error.KvFormatMismatch;
}

fn verifyEntryMatches(entry: *const Entry, fp: BlockFingerprint) !void {
    if (entry.stale) return error.RevisionMismatch;
    try verifyRevision(entry.fingerprint, fp.weight_revision_sha, fp.kv_format_id);
}

fn matchesRevision(fp: BlockFingerprint, rev: [32]u8, fmt: u32) bool {
    return fp.kv_format_id == fmt and std.crypto.timing_safe.eql([32]u8, fp.weight_revision_sha, rev);
}

fn containsHash(haystack: []const u64, needle: u64) bool {
    for (haystack) |item| if (item == needle) return true;
    return false;
}

fn isStrictlyHotter(a: *const Entry, b: *const Entry) bool {
    if (a.distinctSessions() != b.distinctSessions()) return a.distinctSessions() > b.distinctSessions();
    return a.decayed_hits > b.decayed_hits;
}

fn isColderVictim(a: *const Entry, ha: u64, b: *const Entry, hb: u64) bool {
    if (a.distinctSessions() != b.distinctSessions()) return a.distinctSessions() < b.distinctSessions();
    if (a.decayed_hits != b.decayed_hits) return a.decayed_hits < b.decayed_hits;
    return isEarlierLru(a, ha, b, hb);
}

fn isEarlierLru(a: *const Entry, ha: u64, b: *const Entry, hb: u64) bool {
    return if (a.last_touch_seq != b.last_touch_seq) a.last_touch_seq < b.last_touch_seq else ha < hb;
}

fn isZeroDigest(digest: *const [32]u8) bool {
    var acc: u8 = 0;
    for (digest) |b| acc |= b;
    return acc == 0;
}
