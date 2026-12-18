//! In-flight prefix sharing coordinator for concurrent coding-agent subagents.

const std = @import("std");

pub const Hash = [32]u8;

/// Bit-exact identity of an active prefix prefill job across weight revisions and KV layouts.
pub const PrefixKey = struct {
    model_rev_hash: Hash,
    token_prefix_hash: Hash,
    prefix_len: u32,
    kv_layout_tag: u64,

    pub fn eql(a: PrefixKey, b: PrefixKey) bool {
        return a.prefix_len == b.prefix_len and
            a.kv_layout_tag == b.kv_layout_tag and
            std.mem.eql(u8, &a.model_rev_hash, &b.model_rev_hash) and
            std.mem.eql(u8, &a.token_prefix_hash, &b.token_prefix_hash);
    }
};

const KeyContext = struct {
    pub fn hash(_: KeyContext, key: PrefixKey) u64 {
        var hasher = std.hash.Wyhash.init(0x7466_6167_656e_7401);
        hasher.update(&key.model_rev_hash);
        hasher.update(&key.token_prefix_hash);
        const len_le = std.mem.nativeToLittle(u32, key.prefix_len);
        hasher.update(std.mem.asBytes(&len_le));
        const tag_le = std.mem.nativeToLittle(u64, key.kv_layout_tag);
        hasher.update(std.mem.asBytes(&tag_le));
        return hasher.final();
    }

    pub fn eql(_: KeyContext, a: PrefixKey, b: PrefixKey) bool {
        return PrefixKey.eql(a, b);
    }
};

pub const Config = struct {
    max_active_jobs: usize = 64,
    max_waiters_per_job: usize = 32,
};

pub const LeaderTicket = struct {
    job_id: u64,
    request_id: u64,
    leader_gen: u64,
};

pub const WaiterTicket = struct {
    job_id: u64,
    waiter_id: u64,
    request_id: u64,
    queue_pos: usize,
};

pub const JoinResult = union(enum) {
    leader: LeaderTicket,
    waiter: WaiterTicket,
};

pub const PrefillArtifact = struct {
    checkpoint_slot: u64,
    model_rev_hash: Hash,
    token_prefix_hash: Hash,
    prefix_len: u32,
    kv_layout_tag: u64,

    pub fn matchesKey(self: PrefillArtifact, key: PrefixKey) bool {
        return self.prefix_len == key.prefix_len and
            self.kv_layout_tag == key.kv_layout_tag and
            std.mem.eql(u8, &self.model_rev_hash, &key.model_rev_hash) and
            std.mem.eql(u8, &self.token_prefix_hash, &key.token_prefix_hash);
    }
};

pub const WaiterNotice = struct {
    waiter_id: u64,
    request_id: u64,
};

pub const CancelLeaderResult = union(enum) {
    abandoned,
    promoted: struct {
        waiter_id: u64,
        ticket: LeaderTicket,
    },
};

pub const Stats = struct {
    active_jobs: usize = 0,
    active_waiters: usize = 0,
    total_leaders_started: u64 = 0,
    total_coalesced_waiters: u64 = 0,
    total_waiter_cancels: u64 = 0,
    total_leader_handoffs: u64 = 0,
    total_completed: u64 = 0,
    total_failed: u64 = 0,
};

pub const Error = error{
    InvalidConfig,
    EmptyPrefix,
    PrefixTooLong,
    MaxActiveJobsReached,
    WaiterQueueFull,
    DuplicateRequest,
    InvalidTicket,
    ArtifactMismatch,
    BufferTooSmall,
    IdExhausted,
    OutOfMemory,
};

/// Packs KV dtype, page size, loop gear, and recurrent layout into one bit-exact tag.
pub fn packKvLayoutTag(kv_dtype_id: u16, page_tokens: u16, loop_gear_tag: u16, recurrent_tag: u16) u64 {
    return (@as(u64, kv_dtype_id) << 48) |
        (@as(u64, page_tokens) << 32) |
        (@as(u64, loop_gear_tag) << 16) |
        @as(u64, recurrent_tag);
}

/// Computes a domain-separated SHA-256 digest of a token sequence in canonical little-endian order.
pub fn hashTokens(tokens: []const u32) Hash {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update("tf.agent_loop.prefix.v1\x00");
    const len_le = std.mem.nativeToLittle(u64, @as(u64, tokens.len));
    sha.update(std.mem.asBytes(&len_le));
    for (tokens) |tok| {
        const tok_le = std.mem.nativeToLittle(u32, tok);
        sha.update(std.mem.asBytes(&tok_le));
    }
    return sha.finalResult();
}

/// Builds a PrefixKey from weight revision, exact token prefix, and KV/loop-gear layout tag.
pub fn makeKey(model_rev_hash: Hash, tokens: []const u32, kv_layout_tag: u64) error{ EmptyPrefix, PrefixTooLong }!PrefixKey {
    if (tokens.len == 0) return error.EmptyPrefix;
    if (tokens.len > std.math.maxInt(u32)) return error.PrefixTooLong;
    return .{
        .model_rev_hash = model_rev_hash,
        .token_prefix_hash = hashTokens(tokens),
        .prefix_len = @intCast(tokens.len),
        .kv_layout_tag = kv_layout_tag,
    };
}

const WaiterEntry = struct {
    waiter_id: u64,
    request_id: u64,
};

const Job = struct {
    key: PrefixKey,
    leader_request_id: u64,
    leader_gen: u64,
    waiters: std.ArrayList(WaiterEntry) = .empty,

    fn deinit(self: *Job, gpa: std.mem.Allocator) void {
        self.waiters.deinit(gpa);
    }
};

/// Coordinates in-flight prefix prefills with bounded waiter queues and handle-based detachment.
pub const Coordinator = struct {
    gpa: std.mem.Allocator,
    config: Config,
    by_key: std.HashMapUnmanaged(PrefixKey, u64, KeyContext, std.hash_map.default_max_load_percentage) = .empty,
    by_id: std.AutoHashMapUnmanaged(u64, Job) = .empty,
    next_job_id: u64 = 1,
    next_waiter_id: u64 = 1,
    active_waiters: usize = 0,
    total_leaders_started: u64 = 0,
    total_coalesced_waiters: u64 = 0,
    total_waiter_cancels: u64 = 0,
    total_leader_handoffs: u64 = 0,
    total_completed: u64 = 0,
    total_failed: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, config: Config) Error!Coordinator {
        if (config.max_active_jobs == 0) return error.InvalidConfig;
        return .{ .gpa = gpa, .config = config };
    }

    pub fn deinit(self: *Coordinator) void {
        var it = self.by_id.valueIterator();
        while (it.next()) |job| job.deinit(self.gpa);
        self.by_id.deinit(self.gpa);
        self.by_key.deinit(self.gpa);
    }

    pub fn stats(self: *const Coordinator) Stats {
        return .{
            .active_jobs = self.by_id.count(),
            .active_waiters = self.active_waiters,
            .total_leaders_started = self.total_leaders_started,
            .total_coalesced_waiters = self.total_coalesced_waiters,
            .total_waiter_cancels = self.total_waiter_cancels,
            .total_leader_handoffs = self.total_leader_handoffs,
            .total_completed = self.total_completed,
            .total_failed = self.total_failed,
        };
    }

    /// Joins an active exact-match prefill as a waiter or starts a new job as leader.
    pub fn joinOrStart(self: *Coordinator, key: PrefixKey, request_id: u64) Error!JoinResult {
        if (key.prefix_len == 0) return error.EmptyPrefix;
        if (self.by_key.get(key)) |job_id| {
            const job = self.by_id.getPtr(job_id) orelse unreachable;
            if (job.leader_request_id == request_id) return error.DuplicateRequest;
            for (job.waiters.items) |w| {
                if (w.request_id == request_id) return error.DuplicateRequest;
            }
            if (job.waiters.items.len >= self.config.max_waiters_per_job) return error.WaiterQueueFull;
            if (self.next_waiter_id == std.math.maxInt(u64)) return error.IdExhausted;
            const waiter_id = self.next_waiter_id;
            const queue_pos = job.waiters.items.len;
            try job.waiters.append(self.gpa, .{
                .waiter_id = waiter_id,
                .request_id = request_id,
            });
            self.next_waiter_id += 1;
            self.active_waiters += 1;
            self.total_coalesced_waiters += 1;
            return .{ .waiter = .{
                .job_id = job_id,
                .waiter_id = waiter_id,
                .request_id = request_id,
                .queue_pos = queue_pos,
            } };
        }

        if (self.by_id.count() >= self.config.max_active_jobs) return error.MaxActiveJobsReached;
        if (self.next_job_id == std.math.maxInt(u64)) return error.IdExhausted;
        const job_id = self.next_job_id;
        try self.by_id.putNoClobber(self.gpa, job_id, .{
            .key = key,
            .leader_request_id = request_id,
            .leader_gen = 1,
        });
        errdefer _ = self.by_id.remove(job_id);
        try self.by_key.putNoClobber(self.gpa, key, job_id);
        self.next_job_id += 1;
        self.total_leaders_started += 1;
        return .{ .leader = .{
            .job_id = job_id,
            .request_id = request_id,
            .leader_gen = 1,
        } };
    }

    /// Detaches a waiting request safely; returns false if already cancelled or resolved.
    pub fn cancelWaiter(self: *Coordinator, ticket: WaiterTicket) bool {
        const job = self.by_id.getPtr(ticket.job_id) orelse return false;
        for (job.waiters.items, 0..) |w, idx| {
            if (w.waiter_id == ticket.waiter_id and w.request_id == ticket.request_id) {
                _ = job.waiters.orderedRemove(idx);
                self.active_waiters -= 1;
                self.total_waiter_cancels += 1;
                return true;
            }
        }
        return false;
    }

    /// Cancels the active leader, promoting the oldest waiter in FIFO order or tearing down the job.
    pub fn cancelLeader(self: *Coordinator, ticket: LeaderTicket) Error!CancelLeaderResult {
        const job = self.by_id.getPtr(ticket.job_id) orelse return error.InvalidTicket;
        if (job.leader_request_id != ticket.request_id or job.leader_gen != ticket.leader_gen) {
            return error.InvalidTicket;
        }
        if (job.waiters.items.len > 0) {
            if (job.leader_gen == std.math.maxInt(u64)) return error.IdExhausted;
            const next_waiter = job.waiters.orderedRemove(0);
            self.active_waiters -= 1;
            job.leader_request_id = next_waiter.request_id;
            job.leader_gen += 1;
            self.total_leader_handoffs += 1;
            return .{ .promoted = .{
                .waiter_id = next_waiter.waiter_id,
                .ticket = .{
                    .job_id = ticket.job_id,
                    .request_id = next_waiter.request_id,
                    .leader_gen = job.leader_gen,
                },
            } };
        }
        const key = job.key;
        job.deinit(self.gpa);
        _ = self.by_key.remove(key);
        _ = self.by_id.remove(ticket.job_id);
        return .abandoned;
    }

    /// Completes an active job after verifying artifact identity and returns FIFO waiter notices.
    pub fn complete(
        self: *Coordinator,
        ticket: LeaderTicket,
        artifact: PrefillArtifact,
        out_waiters: []WaiterNotice,
    ) Error![]WaiterNotice {
        return self.finishJob(ticket, artifact, out_waiters);
    }

    /// Fails an active job and returns FIFO waiter notices for fallback or cancellation.
    pub fn fail(
        self: *Coordinator,
        ticket: LeaderTicket,
        out_waiters: []WaiterNotice,
    ) Error![]WaiterNotice {
        return self.finishJob(ticket, null, out_waiters);
    }

    fn finishJob(
        self: *Coordinator,
        ticket: LeaderTicket,
        maybe_artifact: ?PrefillArtifact,
        out_waiters: []WaiterNotice,
    ) Error![]WaiterNotice {
        const job = self.by_id.getPtr(ticket.job_id) orelse return error.InvalidTicket;
        if (job.leader_request_id != ticket.request_id or job.leader_gen != ticket.leader_gen) {
            return error.InvalidTicket;
        }
        if (maybe_artifact) |artifact| {
            if (!artifact.matchesKey(job.key)) return error.ArtifactMismatch;
        }
        const count = job.waiters.items.len;
        if (out_waiters.len < count) return error.BufferTooSmall;
        for (job.waiters.items, 0..) |w, idx| {
            out_waiters[idx] = .{ .waiter_id = w.waiter_id, .request_id = w.request_id };
        }
        const key = job.key;
        job.deinit(self.gpa);
        _ = self.by_key.remove(key);
        _ = self.by_id.remove(ticket.job_id);
        self.active_waiters -= count;
        if (maybe_artifact != null) {
            self.total_completed += 1;
        } else {
            self.total_failed += 1;
        }
        return out_waiters[0..count];
    }
};
