const std = @import("std");
const keys = @import("keys.zig");
const Key = keys.Key;
pub const RequestId = u64;

pub const Config = struct {
    block_tokens: usize,
    max_requests: usize,
    max_blocks: usize,
    max_request_blocks: usize,
};

pub const JoinPlan = struct {
    cached_blocks: usize = 0,
    shared_inflight_blocks: usize = 0,
    private_blocks: usize = 0,
    bypass_active: bool = false,
    tail_tokens: usize = 0,
};

pub const Registration = struct { request_id: RequestId, plan: JoinPlan };
pub const Work = struct { request_id: RequestId, block_index: usize, key: Key };

// Join counters count successful registrations; promotions and reaps count individual blocks.
pub const Counters = struct {
    requests_joined: u64 = 0,
    blocks_deduped_inflight: u64 = 0,
    blocks_reused_committed: u64 = 0,
    leader_promotions: u64 = 0,
    cancel_reaps: u64 = 0,
    bypass_requests: u64 = 0,
};

pub const BlockInfo = struct {
    state: enum { in_flight, committed },
    leader: ?RequestId,
    claimed: bool = false,
};

pub const RequestStatus = struct {
    complete_blocks: usize,
    total_blocks: usize,
    bypass_active: bool,
    tail_tokens: usize,
};

const Entry = struct { key: Key, info: BlockInfo };
const Request = struct {
    id: RequestId,
    chain: []Key,
    bypass: bool,
    tail_tokens: usize,
    completed: usize = 0,
    claimed: bool = false,
};

// Caller serializes access, retains committed KV, and retires canceled device work before handing off.
pub const Coordinator = struct {
    allocator: std.mem.Allocator,
    config: Config,
    requests: []?Request,
    entries: []?Entry,
    counters: Counters = .{},
    next_id: RequestId = 1,

    pub fn init(allocator: std.mem.Allocator, config: Config) !Coordinator {
        if (config.block_tokens == 0 or config.max_requests == 0 or
            config.max_blocks == 0 or config.max_request_blocks == 0) return error.InvalidConfig;
        const requests = try allocator.alloc(?Request, config.max_requests);
        errdefer allocator.free(requests);
        const entries = try allocator.alloc(?Entry, config.max_blocks);
        @memset(requests, null);
        @memset(entries, null);
        return .{ .allocator = allocator, .config = config, .requests = requests, .entries = entries };
    }

    pub fn deinit(self: *Coordinator) void {
        for (self.requests) |request| if (request) |r| self.allocator.free(r.chain);
        self.allocator.free(self.requests);
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    // Only complete blocks participate; a partial tail always remains private to the caller.
    pub fn registerRequest(
        self: *Coordinator,
        revision_seal: keys.RevisionSeal,
        tokens: []const u32,
        bypass_cache: bool,
    ) !Registration {
        const count = tokens.len / self.config.block_tokens;
        if (count > self.config.max_request_blocks) return error.RequestTooLarge;
        const slot = for (self.requests, 0..) |request, i| {
            if (request == null) break i;
        } else return error.RequestCapacity;
        if (self.next_id == std.math.maxInt(RequestId)) return error.IdExhausted;
        const chain = try self.allocator.alloc(Key, count);
        errdefer self.allocator.free(chain);
        var parent = keys.root_parent;
        var plan: JoinPlan = .{ .bypass_active = bypass_cache, .tail_tokens = tokens.len % self.config.block_tokens };
        for (chain, 0..) |*key, i| {
            const start = i * self.config.block_tokens;
            key.* = keys.blockKey(revision_seal, parent, tokens[start..][0..self.config.block_tokens]);
            parent = key.*;
            if (!bypass_cache) {
                if (self.entryIndex(key.*)) |index| {
                    switch (self.entries[index].?.info.state) {
                        .committed => plan.cached_blocks += 1,
                        .in_flight => plan.shared_inflight_blocks += 1,
                    }
                    continue;
                }
            }
            plan.private_blocks += 1;
        }
        if (!bypass_cache and plan.private_blocks > self.config.max_blocks - self.blockCount())
            return error.BlockCapacity;
        const id = self.next_id;
        self.requests[slot] = .{ .id = id, .chain = chain, .bypass = bypass_cache, .tail_tokens = plan.tail_tokens };
        self.next_id += 1;
        if (bypass_cache) {
            self.counters.bypass_requests += 1;
        } else {
            var vacancy: usize = 0;
            for (chain) |key| {
                if (self.entryIndex(key) != null) continue;
                while (self.entries[vacancy] != null) vacancy += 1;
                self.entries[vacancy] = .{ .key = key, .info = .{ .state = .in_flight, .leader = id } };
            }
            if (plan.shared_inflight_blocks != 0) self.counters.requests_joined += 1;
            self.counters.blocks_deduped_inflight += @intCast(plan.shared_inflight_blocks);
            self.counters.blocks_reused_committed += @intCast(plan.cached_blocks);
        }
        return .{ .request_id = id, .plan = plan };
    }

    // Claim at most one block per request; blocked followers and already claimed work return null.
    pub fn claimNext(self: *Coordinator, id: RequestId) !?Work {
        const request = &self.requests[try self.requestIndex(id)].?;
        if (request.bypass) {
            if (request.claimed or request.completed == request.chain.len) return null;
            request.claimed = true;
            return .{ .request_id = id, .block_index = request.completed, .key = request.chain[request.completed] };
        }
        for (request.chain, 0..) |key, i| {
            const entry = &self.entries[self.entryIndex(key).?].?;
            if (entry.info.state == .committed) continue;
            if (entry.info.leader != id or entry.info.claimed) return null;
            entry.info.claimed = true;
            return .{ .request_id = id, .block_index = i, .key = key };
        }
        return null;
    }

    // Publish the caller's exact KV before committing; the commit releases followers' next block.
    pub fn commitBlock(self: *Coordinator, work: Work) !void {
        const request = &self.requests[try self.requestIndex(work.request_id)].?;
        if (work.block_index >= request.chain.len or
            !std.mem.eql(u8, &request.chain[work.block_index], &work.key)) return error.InvalidWork;
        if (request.bypass) {
            if (!request.claimed or request.completed != work.block_index) return error.InvalidWork;
            request.completed += 1;
            request.claimed = false;
        } else {
            const entry = &self.entries[self.entryIndex(work.key).?].?;
            if (entry.info.state != .in_flight or entry.info.leader != work.request_id or
                !entry.info.claimed) return error.InvalidWork;
            entry.info = .{ .state = .committed, .leader = null };
        }
    }

    pub fn requestStatus(self: *const Coordinator, id: RequestId) !RequestStatus {
        const request = self.requests[try self.requestIndex(id)].?;
        var completed = request.completed;
        if (!request.bypass) {
            for (request.chain) |key| {
                if (self.entries[self.entryIndex(key).?].?.info.state != .committed) break;
                completed += 1;
            }
        }
        return .{
            .complete_blocks = completed,
            .total_blocks = request.chain.len,
            .bypass_active = request.bypass,
            .tail_tokens = request.tail_tokens,
        };
    }

    pub fn finishRequest(self: *Coordinator, id: RequestId) !void {
        const status = try self.requestStatus(id);
        if (status.complete_blocks != status.total_blocks) return error.NotComplete;
        const index = try self.requestIndex(id);
        self.allocator.free(self.requests[index].?.chain);
        self.requests[index] = null;
    }

    pub fn cancelRequest(self: *Coordinator, id: RequestId) !void {
        const index = try self.requestIndex(id);
        const request = self.requests[index].?;
        self.requests[index] = null;
        defer self.allocator.free(request.chain);
        if (request.bypass) return;
        for (self.entries) |*entry| {
            if (entry.*) |*e| {
                if (e.info.state != .in_flight or e.info.leader != id) continue;
                if (self.earliestFollower(e.key)) |follower| {
                    e.info.leader = follower;
                    e.info.claimed = false;
                    self.counters.leader_promotions += 1;
                } else {
                    entry.* = null;
                    self.counters.cancel_reaps += 1;
                }
            }
        }
    }

    pub const failRequest = cancelRequest;

    // Returns removed identities so the caller can evict the corresponding unreferenced KV.
    pub fn evictCommitted(self: *Coordinator, removed: []Key) usize {
        var count: usize = 0;
        for (self.entries) |*entry| {
            if (count == removed.len) break;
            if (entry.*) |e| {
                if (e.info.state == .committed and self.earliestFollower(e.key) == null) {
                    removed[count] = e.key;
                    count += 1;
                    entry.* = null;
                }
            }
        }
        return count;
    }

    pub fn blockInfo(self: *const Coordinator, key: Key) ?BlockInfo {
        const index = self.entryIndex(key) orelse return null;
        return self.entries[index].?.info;
    }

    pub fn blockCount(self: *const Coordinator) usize {
        var count: usize = 0;
        for (self.entries) |entry| if (entry != null) {
            count += 1;
        };
        return count;
    }

    pub fn inflightCount(self: *const Coordinator) usize {
        var count: usize = 0;
        for (self.entries) |entry| if (entry) |e| {
            if (e.info.state == .in_flight) count += 1;
        };
        return count;
    }

    pub fn requestCount(self: *const Coordinator) usize {
        var count: usize = 0;
        for (self.requests) |request| if (request != null) {
            count += 1;
        };
        return count;
    }

    fn entryIndex(self: *const Coordinator, key: Key) ?usize {
        for (self.entries, 0..) |entry, i| if (entry) |e| {
            if (std.mem.eql(u8, &e.key, &key)) return i;
        };
        return null;
    }

    fn requestIndex(self: *const Coordinator, id: RequestId) !usize {
        for (self.requests, 0..) |request, i| if (request) |r| {
            if (r.id == id) return i;
        };
        return error.UnknownRequest;
    }

    fn earliestFollower(self: *const Coordinator, key: Key) ?RequestId {
        var earliest: ?RequestId = null;
        for (self.requests) |request| if (request) |r| {
            if (r.bypass or (earliest != null and earliest.? < r.id)) continue;
            for (r.chain) |candidate| {
                if (std.mem.eql(u8, &candidate, &key)) {
                    earliest = r.id;
                    break;
                }
            }
        };
        return earliest;
    }
};
