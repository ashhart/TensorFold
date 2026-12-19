const std = @import("std");

pub const Policy = enum { parallel, pipelined, strict_l1_first };
pub const Config = struct { max_inflight: usize = 8, policy: Policy = .strict_l1_first };
pub const Key = struct {
    table_layer: u8,
    row_id: u64,

    fn eql(a: Key, b: Key) bool {
        return a.table_layer == b.table_layer and a.row_id == b.row_id;
    }

    fn before(a: Key, b: Key) bool {
        return a.table_layer < b.table_layer or (a.table_layer == b.table_layer and a.row_id < b.row_id);
    }
};

// Token/hash mapping belongs to the caller; candidates carry the resolved table row and its branch lineage.
pub const Candidate = struct { branch_id: u64, key: Key, committed: bool = false };
pub const Ticket = struct { round_gen_id: u64, request_id: u64, key: Key };
pub const Completion = enum { ready, retry, discarded, stale };
const State = enum { queued, inflight, ready };
const Row = struct { round_gen_id: u64, key: Key, state: State = .queued, request_id: u64 = 0 };

const RowKey = struct { round_gen_id: u64, key: Key };
const RefKey = struct { branch_id: u64, key: Key };

// One owner drives this planner; tickets own no buffers and terminal I/O completion must return each ticket.
pub const Scheduler = struct {
    allocator: std.mem.Allocator,
    config: Config,
    round_gen_id: u64 = 0,
    next_request_id: u64 = 0,
    sealed: bool = false,
    rows: std.ArrayList(Row) = .empty,
    refs: std.ArrayList(Candidate) = .empty,
    // Live count of refs holding each key, so membership checks are O(1) instead of rescanning refs.
    ref_keys: std.AutoHashMap(Key, u32),

    pub fn init(allocator: std.mem.Allocator, config: Config) !Scheduler {
        if (config.max_inflight == 0) return error.InvalidQueueDepth;
        return .{ .allocator = allocator, .config = config, .ref_keys = std.AutoHashMap(Key, u32).init(allocator) };
    }

    pub fn deinit(self: *Scheduler) void {
        self.rows.deinit(self.allocator);
        self.refs.deinit(self.allocator);
        self.ref_keys.deinit();
        self.* = undefined;
    }

    // A rollback advances the generation but keeps retired physical reads counted until completion.
    pub fn beginRound(self: *Scheduler) !u64 {
        for (self.refs.items) |ref| if (ref.committed) return error.CommittedRowsPending;
        if (self.round_gen_id == std.math.maxInt(u64)) return error.GenerationExhausted;
        self.round_gen_id += 1;
        self.sealed = false;
        self.refs.clearRetainingCapacity();
        self.ref_keys.clearRetainingCapacity();
        self.prune();
        return self.round_gen_id;
    }

    fn checkRound(self: *const Scheduler, generation: u64) !void {
        if (generation == 0 or generation != self.round_gen_id) return error.StaleRound;
    }

    // Both capacities are reserved before mutation; an OOM admits none of the submitted batch.
    pub fn plan(self: *Scheduler, generation: u64, candidates: []const Candidate) !void {
        try self.checkRound(generation);
        if (self.sealed) return error.RoundSealed;
        for (candidates) |candidate| {
            if (candidate.key.table_layer < 1 or candidate.key.table_layer > 14) return error.InvalidLayer;
        }
        // The batch's dedup lookups index rows and refs once instead of scanning each per candidate.
        var row_index = std.AutoHashMap(RowKey, usize).init(self.allocator);
        defer row_index.deinit();
        try row_index.ensureTotalCapacity(@intCast(self.rows.items.len + candidates.len));
        var ref_index = std.AutoHashMap(RefKey, usize).init(self.allocator);
        defer ref_index.deinit();
        try ref_index.ensureTotalCapacity(@intCast(self.refs.items.len + candidates.len));
        try self.rows.ensureUnusedCapacity(self.allocator, candidates.len);
        try self.refs.ensureUnusedCapacity(self.allocator, candidates.len);
        try self.ref_keys.ensureUnusedCapacity(@intCast(candidates.len));
        for (self.rows.items, 0..) |row, index| {
            row_index.putAssumeCapacity(.{ .round_gen_id = row.round_gen_id, .key = row.key }, index);
        }
        for (self.refs.items, 0..) |ref, index| {
            ref_index.putAssumeCapacity(.{ .branch_id = ref.branch_id, .key = ref.key }, index);
        }
        for (candidates) |candidate| {
            const row_key: RowKey = .{ .round_gen_id = generation, .key = candidate.key };
            if (!row_index.contains(row_key)) {
                self.rows.appendAssumeCapacity(.{ .round_gen_id = generation, .key = candidate.key });
                row_index.putAssumeCapacity(row_key, self.rows.items.len - 1);
            }
            const ref_key: RefKey = .{ .branch_id = candidate.branch_id, .key = candidate.key };
            if (ref_index.get(ref_key)) |index| {
                self.refs.items[index].committed = self.refs.items[index].committed or candidate.committed;
            } else {
                self.refs.appendAssumeCapacity(candidate);
                ref_index.putAssumeCapacity(ref_key, self.refs.items.len - 1);
                const gop = self.ref_keys.getOrPutAssumeCapacity(candidate.key);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }
    }

    // Seal after collecting sibling batches: admitting a late L1 would otherwise violate an L14 barrier.
    pub fn seal(self: *Scheduler, generation: u64) !void {
        try self.checkRound(generation);
        self.sealed = true;
    }

    pub fn rejectBranch(self: *Scheduler, generation: u64, branch: u64) !void {
        try self.checkRound(generation);
        for (self.refs.items) |ref| {
            if (ref.branch_id == branch and ref.committed) return error.CommittedBranch;
        }
        var index: usize = 0;
        while (index < self.refs.items.len) {
            if (self.refs.items[index].branch_id == branch) {
                self.dropRef(self.refs.items[index].key);
                _ = self.refs.swapRemove(index);
            } else index += 1;
        }
        self.prune();
    }

    // Existing target commitments survive selection; shared rows retain the accepted branch reference.
    pub fn acceptBranch(self: *Scheduler, generation: u64, branch: u64) !void {
        try self.checkRound(generation);
        var found = false;
        for (self.refs.items) |ref| {
            if (ref.branch_id == branch) found = true;
        }
        if (!found) return error.UnknownBranch;
        var index: usize = 0;
        while (index < self.refs.items.len) {
            const ref = &self.refs.items[index];
            if (ref.branch_id == branch) ref.committed = true;
            if (ref.committed) {
                index += 1;
            } else {
                self.dropRef(ref.key);
                _ = self.refs.swapRemove(index);
            }
        }
        self.prune();
    }

    pub fn inflight(self: *const Scheduler) usize {
        var count: usize = 0;
        for (self.rows.items) |row| {
            if (row.state == .inflight) count += 1;
        }
        return count;
    }

    // Parallel orders submissions; pipelined overlaps adjacent layers; strict waits for each layer to finish.
    pub fn nextRead(self: *Scheduler, generation: u64) !?Ticket {
        try self.checkRound(generation);
        if (!self.sealed) return error.UnsealedRound;
        if (self.inflight() >= self.config.max_inflight) return null;
        var selected: ?usize = null;
        var first_layer: u8 = 15;
        for (self.rows.items, 0..) |row, index| {
            if (row.round_gen_id != generation or !self.ref_keys.contains(row.key)) continue;
            if (row.state != .ready) first_layer = @min(first_layer, row.key.table_layer);
            if (row.state != .queued) continue;
            if (selected == null or row.key.before(self.rows.items[selected.?].key)) selected = index;
        }
        const row = &self.rows.items[selected orelse return null];
        const window: u8 = switch (self.config.policy) {
            .parallel => 14,
            .pipelined => first_layer + 1,
            .strict_l1_first => first_layer,
        };
        if (row.key.table_layer > window) return null;
        if (self.next_request_id == std.math.maxInt(u64)) return error.RequestIdExhausted;
        self.next_request_id += 1;
        row.request_id = self.next_request_id;
        row.state = .inflight;
        return .{ .round_gen_id = generation, .request_id = row.request_id, .key = row.key };
    }

    // Publish only a ready completion; discarded/stale tickets must never enter a caller's row cache.
    pub fn complete(self: *Scheduler, ticket: Ticket, success: bool) Completion {
        const index = self.findRow(ticket.round_gen_id, ticket.key) orelse return .stale;
        const row = &self.rows.items[index];
        if (row.state != .inflight or row.request_id != ticket.request_id) return .stale;
        if (ticket.round_gen_id != self.round_gen_id or !self.ref_keys.contains(ticket.key)) {
            _ = self.rows.swapRemove(index);
            return .discarded;
        }
        row.state = if (success) .ready else .queued;
        return if (success) .ready else .retry;
    }

    pub fn ready(self: *const Scheduler, generation: u64, branch: u64, key: Key) bool {
        if (generation == 0 or generation != self.round_gen_id or self.findRef(branch, key) == null) return false;
        const index = self.findRow(generation, key) orelse return false;
        return self.rows.items[index].state == .ready;
    }

    // The consumer explicitly releases a ready reference; committed rows cannot disappear through rollback.
    pub fn consume(self: *Scheduler, generation: u64, branch: u64, key: Key) !void {
        try self.checkRound(generation);
        if (!self.ready(generation, branch, key)) return error.RowNotReady;
        _ = self.refs.swapRemove(self.findRef(branch, key).?);
        self.dropRef(key);
        self.prune();
    }

    fn findRow(self: *const Scheduler, generation: u64, key: Key) ?usize {
        for (self.rows.items, 0..) |row, index| {
            if (row.round_gen_id == generation and row.key.eql(key)) return index;
        }
        return null;
    }

    fn findRef(self: *const Scheduler, branch: u64, key: Key) ?usize {
        for (self.refs.items, 0..) |ref, index| {
            if (ref.branch_id == branch and ref.key.eql(key)) return index;
        }
        return null;
    }

    fn dropRef(self: *Scheduler, key: Key) void {
        const count = self.ref_keys.getPtr(key) orelse return;
        count.* -= 1;
        if (count.* == 0) _ = self.ref_keys.remove(key);
    }

    fn prune(self: *Scheduler) void {
        var index: usize = 0;
        while (index < self.rows.items.len) {
            const row = self.rows.items[index];
            if (row.state != .inflight and (row.round_gen_id != self.round_gen_id or !self.ref_keys.contains(row.key))) {
                _ = self.rows.swapRemove(index);
            } else index += 1;
        }
    }
};
