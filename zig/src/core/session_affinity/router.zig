//! Deterministic locality-aware multi-agent session affinity scheduler using integer fixed-point scoring.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ppm_scale: u128 = 1_000_000;

pub const PrefixBlock = struct {
    content_hash: u64,
    token_count: u32,
    byte_len: u64,
};

pub const ScoreWeights = struct {
    prefix_reuse_weight: u32 = 6000,
    load_headroom_weight: u32 = 2500,
    kv_headroom_weight: u32 = 1000,
    sticky_affinity_bonus: u32 = 500,

    pub fn validate(self: ScoreWeights) !void {
        const sum: u64 = @as(u64, self.prefix_reuse_weight) + @as(u64, self.load_headroom_weight) +
            @as(u64, self.kv_headroom_weight) + @as(u64, self.sticky_affinity_bonus);
        if (sum == 0) return error.InvalidWeights;
    }
};

pub const WorkerCandidate = struct {
    worker_id: u32,
    free_kv_bytes: u64,
    total_kv_bytes: u64,
    active_requests: u32,
    max_active_requests: u32,
    exactness_seal: [32]u8,
    resident_blocks: []const u64,
    sticky_sessions: []const u64 = &.{},
};

pub const RouteRequest = struct {
    session_id: u64,
    expected_exactness_seal: [32]u8,
    prefix_blocks: []const PrefixBlock,
    extra_decode_kv_bytes: u64 = 0,
    preferred_worker_id: ?u32 = null,
};

pub const RouteDecision = struct {
    worker_id: u32,
    score: u64,
    matched_blocks: usize,
    matched_tokens: u64,
    matched_bytes: u64,
    uncached_tokens: u64,
    uncached_bytes: u64,
    required_free_bytes: u64,
    sticky_hit: bool,
    eligible_workers: usize,
    rejected_seal_mismatch: usize,
    rejected_insufficient_kv: usize,
    rejected_overloaded: usize,
};

pub const RouterConfig = struct {
    max_workers: usize = 64,
    max_blocks_per_worker: usize = 4096,
    max_sticky_sessions: usize = 1024,
    weights: ScoreWeights = .{},

    pub fn validate(self: RouterConfig) !void {
        if (self.max_workers == 0 or self.max_blocks_per_worker == 0 or self.max_sticky_sessions == 0)
            return error.InvalidConfig;
        try self.weights.validate();
    }
};

pub const WorkerRegistration = struct {
    worker_id: u32,
    free_kv_bytes: u64,
    total_kv_bytes: u64,
    active_requests: u32,
    max_active_requests: u32,
    exactness_seal: [32]u8,
    resident_blocks: []const u64 = &.{},
};

const PrefixTotals = struct {
    tokens: u64,
    bytes: u64,
};

const Overlap = struct {
    blocks: usize,
    tokens: u64,
    bytes: u64,
};

const EvalResult = struct {
    worker_id: u32,
    score: u64,
    matched_blocks: usize,
    matched_tokens: u64,
    matched_bytes: u64,
    uncached_tokens: u64,
    uncached_bytes: u64,
    required_free_bytes: u64,
    sticky_hit: bool,
};

/// Selects the optimal worker purely from candidate snapshots with strict permutation invariance.
pub fn selectWorker(
    candidates: []const WorkerCandidate,
    req: RouteRequest,
    weights: ScoreWeights,
) !RouteDecision {
    try weights.validate();
    const totals = try validateRequestAndSum(req);
    for (candidates, 0..) |worker, i| {
        try validateWorkerGeometry(worker.free_kv_bytes, worker.total_kv_bytes, worker.max_active_requests);
        for (candidates[i + 1 ..]) |other| {
            if (worker.worker_id == other.worker_id) return error.DuplicateWorkerId;
        }
    }
    var best: ?EvalResult = null;
    var eligible: usize = 0;
    var rejected_seal: usize = 0;
    var rejected_kv: usize = 0;
    var rejected_load: usize = 0;
    for (candidates) |worker| {
        if (!sealMatches(&worker.exactness_seal, &req.expected_exactness_seal)) {
            rejected_seal += 1;
            continue;
        }
        if (worker.active_requests >= worker.max_active_requests) {
            rejected_load += 1;
            continue;
        }
        const overlap = longestPrefixOverlapSlice(req.prefix_blocks, worker.resident_blocks);
        const uncached_bytes = totals.bytes - overlap.bytes;
        if (uncached_bytes > worker.free_kv_bytes or
            req.extra_decode_kv_bytes > worker.free_kv_bytes - uncached_bytes)
        {
            rejected_kv += 1;
            continue;
        }
        const required_free = uncached_bytes + req.extra_decode_kv_bytes;
        const sticky = (req.preferred_worker_id != null and req.preferred_worker_id.? == worker.worker_id) or
            sliceContainsU64(worker.sticky_sessions, req.session_id);
        const eval = buildEvalResult(
            worker.worker_id,
            worker.free_kv_bytes,
            worker.total_kv_bytes,
            worker.active_requests,
            worker.max_active_requests,
            totals,
            overlap,
            required_free,
            sticky,
            weights,
        );
        eligible += 1;
        if (best == null or isBetter(eval, best.?)) best = eval;
    }
    const winner = best orelse return error.NoEligibleWorker;
    return finalizeDecision(winner, eligible, rejected_seal, rejected_kv, rejected_load);
}

const ManagedWorker = struct {
    worker_id: u32,
    free_kv_bytes: u64,
    total_kv_bytes: u64,
    active_requests: u32,
    max_active_requests: u32,
    exactness_seal: [32]u8,
    resident_blocks: std.AutoHashMapUnmanaged(u64, void) = .empty,

    fn deinit(self: *ManagedWorker, allocator: Allocator) void {
        self.resident_blocks.deinit(allocator);
    }
};

/// Bounded stateful pool of workers and sticky session bindings with O(1) prefix block lookup.
pub const SessionRouter = struct {
    allocator: Allocator,
    config: RouterConfig,
    workers: std.AutoHashMapUnmanaged(u32, ManagedWorker) = .empty,
    sticky_sessions: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn init(allocator: Allocator, config: RouterConfig) !SessionRouter {
        try config.validate();
        return .{ .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *SessionRouter) void {
        var it = self.workers.valueIterator();
        while (it.next()) |worker| worker.deinit(self.allocator);
        self.workers.deinit(self.allocator);
        self.sticky_sessions.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn workerCount(self: *const SessionRouter) usize {
        return self.workers.count();
    }

    pub fn stickyCount(self: *const SessionRouter) usize {
        return self.sticky_sessions.count();
    }

    pub fn registerWorker(self: *SessionRouter, reg: WorkerRegistration) !void {
        try validateWorkerGeometry(reg.free_kv_bytes, reg.total_kv_bytes, reg.max_active_requests);
        if (self.workers.contains(reg.worker_id)) return error.DuplicateWorkerId;
        if (self.workers.count() >= self.config.max_workers) return error.WorkerCapacityExceeded;
        try self.workers.ensureUnusedCapacity(self.allocator, 1);
        var blocks: std.AutoHashMapUnmanaged(u64, void) = .empty;
        errdefer blocks.deinit(self.allocator);
        for (reg.resident_blocks) |hash| {
            if (!blocks.contains(hash) and blocks.count() >= self.config.max_blocks_per_worker)
                return error.BlockCapacityExceeded;
            try blocks.put(self.allocator, hash, {});
        }
        self.workers.putAssumeCapacityNoClobber(reg.worker_id, .{
            .worker_id = reg.worker_id,
            .free_kv_bytes = reg.free_kv_bytes,
            .total_kv_bytes = reg.total_kv_bytes,
            .active_requests = reg.active_requests,
            .max_active_requests = reg.max_active_requests,
            .exactness_seal = reg.exactness_seal,
            .resident_blocks = blocks,
        });
    }

    pub fn unregisterWorker(self: *SessionRouter, worker_id: u32) !void {
        var kv = self.workers.fetchRemove(worker_id) orelse return error.UnknownWorker;
        kv.value.deinit(self.allocator);
        while (findStickyForWorker(&self.sticky_sessions, worker_id)) |sid| {
            _ = self.sticky_sessions.remove(sid);
        }
    }

    pub fn updateWorkerLoad(self: *SessionRouter, worker_id: u32, free_kv_bytes: u64, active_requests: u32) !void {
        const worker = self.workers.getPtr(worker_id) orelse return error.UnknownWorker;
        if (free_kv_bytes > worker.total_kv_bytes) return error.InvalidWorkerState;
        worker.free_kv_bytes = free_kv_bytes;
        worker.active_requests = active_requests;
    }

    pub fn addWorkerBlock(self: *SessionRouter, worker_id: u32, content_hash: u64) !void {
        const worker = self.workers.getPtr(worker_id) orelse return error.UnknownWorker;
        if (worker.resident_blocks.contains(content_hash)) return;
        if (worker.resident_blocks.count() >= self.config.max_blocks_per_worker)
            return error.BlockCapacityExceeded;
        try worker.resident_blocks.put(self.allocator, content_hash, {});
    }

    pub fn removeWorkerBlock(self: *SessionRouter, worker_id: u32, content_hash: u64) !void {
        const worker = self.workers.getPtr(worker_id) orelse return error.UnknownWorker;
        _ = worker.resident_blocks.remove(content_hash);
    }

    pub fn bindSession(self: *SessionRouter, session_id: u64, worker_id: u32) !void {
        if (session_id == 0) return error.InvalidSessionId;
        if (!self.workers.contains(worker_id)) return error.UnknownWorker;
        if (!self.sticky_sessions.contains(session_id) and
            self.sticky_sessions.count() >= self.config.max_sticky_sessions)
            return error.StickyCapacityExceeded;
        try self.sticky_sessions.put(self.allocator, session_id, worker_id);
    }

    pub fn unbindSession(self: *SessionRouter, session_id: u64) void {
        _ = self.sticky_sessions.remove(session_id);
    }

    pub fn route(self: *const SessionRouter, req: RouteRequest) !RouteDecision {
        const totals = try validateRequestAndSum(req);
        const bound_worker = req.preferred_worker_id orelse self.sticky_sessions.get(req.session_id);
        var best: ?EvalResult = null;
        var eligible: usize = 0;
        var rejected_seal: usize = 0;
        var rejected_kv: usize = 0;
        var rejected_load: usize = 0;
        var it = self.workers.valueIterator();
        while (it.next()) |worker| {
            if (!sealMatches(&worker.exactness_seal, &req.expected_exactness_seal)) {
                rejected_seal += 1;
                continue;
            }
            if (worker.active_requests >= worker.max_active_requests) {
                rejected_load += 1;
                continue;
            }
            const overlap = longestPrefixOverlapMap(req.prefix_blocks, &worker.resident_blocks);
            const uncached_bytes = totals.bytes - overlap.bytes;
            if (uncached_bytes > worker.free_kv_bytes or
                req.extra_decode_kv_bytes > worker.free_kv_bytes - uncached_bytes)
            {
                rejected_kv += 1;
                continue;
            }
            const required_free = uncached_bytes + req.extra_decode_kv_bytes;
            const sticky = bound_worker != null and bound_worker.? == worker.worker_id;
            const eval = buildEvalResult(
                worker.worker_id,
                worker.free_kv_bytes,
                worker.total_kv_bytes,
                worker.active_requests,
                worker.max_active_requests,
                totals,
                overlap,
                required_free,
                sticky,
                self.config.weights,
            );
            eligible += 1;
            if (best == null or isBetter(eval, best.?)) best = eval;
        }
        const winner = best orelse return error.NoEligibleWorker;
        return finalizeDecision(winner, eligible, rejected_seal, rejected_kv, rejected_load);
    }

    pub fn routeAndBind(self: *SessionRouter, req: RouteRequest) !RouteDecision {
        const decision = try self.route(req);
        if (!self.sticky_sessions.contains(req.session_id) and
            self.sticky_sessions.count() >= self.config.max_sticky_sessions)
            return error.StickyCapacityExceeded;
        try self.sticky_sessions.put(self.allocator, req.session_id, decision.worker_id);
        return decision;
    }
};

fn validateRequestAndSum(req: RouteRequest) !PrefixTotals {
    if (req.session_id == 0) return error.InvalidSessionId;
    if (isZeroDigest(&req.expected_exactness_seal)) return error.UnsealedRequest;
    var tokens: u64 = 0;
    var bytes: u64 = 0;
    for (req.prefix_blocks) |block| {
        if (block.token_count == 0 or block.byte_len == 0) return error.InvalidPrefixBlock;
        tokens = try std.math.add(u64, tokens, block.token_count);
        bytes = try std.math.add(u64, bytes, block.byte_len);
    }
    return .{ .tokens = tokens, .bytes = bytes };
}

fn validateWorkerGeometry(free_kv_bytes: u64, total_kv_bytes: u64, max_active_requests: u32) !void {
    if (total_kv_bytes == 0 or max_active_requests == 0) return error.InvalidWorkerState;
    if (free_kv_bytes > total_kv_bytes) return error.InvalidWorkerState;
}

fn sealMatches(worker_seal: *const [32]u8, expected_seal: *const [32]u8) bool {
    if (isZeroDigest(worker_seal)) return false;
    return std.crypto.timing_safe.eql([32]u8, worker_seal.*, expected_seal.*);
}

fn sliceContainsU64(slice: []const u64, target: u64) bool {
    for (slice) |item| if (item == target) return true;
    return false;
}

fn longestPrefixOverlapSlice(prefix_blocks: []const PrefixBlock, resident: []const u64) Overlap {
    var out: Overlap = .{ .blocks = 0, .tokens = 0, .bytes = 0 };
    for (prefix_blocks) |block| {
        if (!sliceContainsU64(resident, block.content_hash)) break;
        out.blocks += 1;
        out.tokens += block.token_count;
        out.bytes += block.byte_len;
    }
    return out;
}

fn longestPrefixOverlapMap(
    prefix_blocks: []const PrefixBlock,
    resident: *const std.AutoHashMapUnmanaged(u64, void),
) Overlap {
    var out: Overlap = .{ .blocks = 0, .tokens = 0, .bytes = 0 };
    for (prefix_blocks) |block| {
        if (!resident.contains(block.content_hash)) break;
        out.blocks += 1;
        out.tokens += block.token_count;
        out.bytes += block.byte_len;
    }
    return out;
}

fn buildEvalResult(
    worker_id: u32,
    free_kv_bytes: u64,
    total_kv_bytes: u64,
    active_requests: u32,
    max_active_requests: u32,
    totals: PrefixTotals,
    overlap: Overlap,
    required_free_bytes: u64,
    sticky_hit: bool,
    weights: ScoreWeights,
) EvalResult {
    const reuse_ppm: u128 = if (totals.tokens == 0)
        0
    else
        (@as(u128, overlap.tokens) * ppm_scale) / @as(u128, totals.tokens);
    const load_headroom: u128 = @as(u128, max_active_requests - active_requests);
    const load_ppm: u128 = (load_headroom * ppm_scale) / @as(u128, max_active_requests);
    const remaining_kv: u128 = @as(u128, free_kv_bytes - required_free_bytes);
    const kv_ppm: u128 = (remaining_kv * ppm_scale) / @as(u128, total_kv_bytes);
    const sticky_ppm: u128 = if (sticky_hit) ppm_scale else 0;
    const total_score: u128 = reuse_ppm * @as(u128, weights.prefix_reuse_weight) +
        load_ppm * @as(u128, weights.load_headroom_weight) +
        kv_ppm * @as(u128, weights.kv_headroom_weight) +
        sticky_ppm * @as(u128, weights.sticky_affinity_bonus);
    return .{
        .worker_id = worker_id,
        .score = @intCast(total_score),
        .matched_blocks = overlap.blocks,
        .matched_tokens = overlap.tokens,
        .matched_bytes = overlap.bytes,
        .uncached_tokens = totals.tokens - overlap.tokens,
        .uncached_bytes = totals.bytes - overlap.bytes,
        .required_free_bytes = required_free_bytes,
        .sticky_hit = sticky_hit,
    };
}

fn isBetter(a: EvalResult, b: EvalResult) bool {
    if (a.score != b.score) return a.score > b.score;
    if (a.matched_tokens != b.matched_tokens) return a.matched_tokens > b.matched_tokens;
    return a.worker_id < b.worker_id;
}

fn finalizeDecision(
    winner: EvalResult,
    eligible: usize,
    rejected_seal: usize,
    rejected_kv: usize,
    rejected_load: usize,
) RouteDecision {
    return .{
        .worker_id = winner.worker_id,
        .score = winner.score,
        .matched_blocks = winner.matched_blocks,
        .matched_tokens = winner.matched_tokens,
        .matched_bytes = winner.matched_bytes,
        .uncached_tokens = winner.uncached_tokens,
        .uncached_bytes = winner.uncached_bytes,
        .required_free_bytes = winner.required_free_bytes,
        .sticky_hit = winner.sticky_hit,
        .eligible_workers = eligible,
        .rejected_seal_mismatch = rejected_seal,
        .rejected_insufficient_kv = rejected_kv,
        .rejected_overloaded = rejected_load,
    };
}

fn findStickyForWorker(sticky: *const std.AutoHashMapUnmanaged(u64, u32), worker_id: u32) ?u64 {
    var it = sticky.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* == worker_id) return entry.key_ptr.*;
    }
    return null;
}

fn isZeroDigest(digest: *const [32]u8) bool {
    var acc: u8 = 0;
    for (digest) |b| acc |= b;
    return acc == 0;
}
