//! Committed-prefill progress accounting with rolling KV lineage sealing and clean uncommitted rollback.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;

/// Domain tag mixed into every prefill chunk lineage digest so hashes cannot collide across protocols.
pub const lineage_domain = "tensorfold.mem-governor.prefill-lineage.v1\x00";

pub const PrefillError = error{
    InvalidPromptLength,
    InvalidChunkSize,
    SessionNotRunning,
    SessionNotPaused,
    ChunkAlreadyStaged,
    NoStagedChunk,
    NonContiguousChunkStart,
    ChunkExceedsPrompt,
    TokenCountMismatch,
    PartialProgressOutOfRange,
    LineageMismatch,
    DuplicateRequestId,
    UnknownRequestId,
    OutOfMemory,
    ReclamationPending,
};

pub const SessionState = enum(u8) {
    running,
    paused,
    completed,
    aborted,
};

/// One durably sealed KV chunk whose tokens are permanently preserved across memory-pressure preemption.
pub const CommittedChunk = struct {
    chunk_index: u32,
    start_token: u32,
    token_count: u32,
    kv_bytes: u64,
    page_ids: []u32,
    kv_payload_digest: Digest,
    lineage_hash: Digest,

    pub fn deinit(self: *CommittedChunk, a: Allocator) void {
        a.free(self.page_ids);
        self.* = undefined;
    }
};

/// In-flight uncommitted chunk scratch that is rolled back cleanly if preemption strikes before commit.
pub const StagedChunk = struct {
    chunk_index: u32,
    start_token: u32,
    planned_tokens: u32,
    computed_tokens: u32,
    scratch_bytes: u64,
    scratch_page_ids: []u32,

    pub fn deinit(self: *StagedChunk, a: Allocator) void {
        a.free(self.scratch_page_ids);
        self.* = undefined;
    }
};

/// Receipt emitted when an in-flight chunk is atomically sealed into durable committed progress.
pub const CommitReceipt = struct {
    request_id: u64,
    chunk_index: u32,
    committed_tokens: u32,
    committed_bytes: u64,
    lineage_hash: Digest,
    completed: bool,
};

/// Receipt emitted when pressure preempts a running prefill and rolls back only uncommitted scratch.
pub const RollbackReceipt = struct {
    request_id: u64,
    preserved_committed_tokens: u32,
    preserved_committed_bytes: u64,
    preserved_lineage_hash: Digest,
    rolled_back_partial_tokens: u32,
    reclaimed_scratch_bytes: u64,
    reclaimed_page_count: usize,
};

/// Verified resume coordinate guaranteeing zero committed-chunk reprocessing and zero lineage drift.
pub const ResumePoint = struct {
    request_id: u64,
    next_token_offset: u32,
    next_chunk_index: u32,
    committed_bytes: u64,
    lineage_hash: Digest,
};

/// Computes the initial lineage hash bound to the model/KV layout seal before chunk 0.
pub fn initialLineageHash(seal_digest: Digest) Digest {
    var h = Sha256.init(.{});
    h.update(lineage_domain);
    h.update(&seal_digest);
    return h.finalResult();
}

/// Computes the exact SHA-256 digest of a raw KV payload slice (bit-exact across NaN/subnormal patterns).
pub fn hashKvPayload(kv_payload: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update(kv_payload);
    return h.finalResult();
}

/// Advances the rolling chunk lineage hash deterministically over token IDs, page IDs, and KV payload digest.
pub fn stepLineageHash(
    prev_lineage: Digest,
    chunk_index: u32,
    start_token: u32,
    token_ids: []const u32,
    page_ids: []const u32,
    kv_payload_digest: Digest,
) Digest {
    var h = Sha256.init(.{});
    h.update(lineage_domain);
    h.update(&prev_lineage);
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], chunk_index, .little);
    std.mem.writeInt(u32, hdr[4..8], start_token, .little);
    std.mem.writeInt(u32, hdr[8..12], @intCast(token_ids.len), .little);
    std.mem.writeInt(u32, hdr[12..16], @intCast(page_ids.len), .little);
    h.update(&hdr);
    for (token_ids) |tok| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, tok, .little);
        h.update(&b);
    }
    for (page_ids) |pid| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, pid, .little);
        h.update(&b);
    }
    h.update(&kv_payload_digest);
    return h.finalResult();
}

/// Per-request chunked prefill tracker separating durable committed KV from rollbackable scratch.
pub const PrefillSession = struct {
    request_id: u64,
    priority: u8,
    admitted_seq: u64,
    total_prompt_tokens: u32,
    chunk_tokens: u32,
    seal_digest: Digest,
    committed_tokens: u32 = 0,
    committed_bytes: u64 = 0,
    lineage_hash: Digest,
    committed_chunks: std.ArrayListUnmanaged(CommittedChunk) = .empty,
    staged: ?StagedChunk = null,
    state: SessionState = .running,
    pending_reclaim: bool = false,
    preempt_count: u32 = 0,
    resume_count: u32 = 0,
    rolled_back_tokens: u64 = 0,
    rolled_back_bytes: u64 = 0,

    pub fn init(
        request_id: u64,
        priority: u8,
        admitted_seq: u64,
        total_prompt_tokens: u32,
        chunk_tokens: u32,
        seal_digest: Digest,
    ) PrefillError!PrefillSession {
        if (total_prompt_tokens == 0) return error.InvalidPromptLength;
        if (chunk_tokens == 0) return error.InvalidChunkSize;
        return .{
            .request_id = request_id,
            .priority = priority,
            .admitted_seq = admitted_seq,
            .total_prompt_tokens = total_prompt_tokens,
            .chunk_tokens = chunk_tokens,
            .seal_digest = seal_digest,
            .lineage_hash = initialLineageHash(seal_digest),
        };
    }

    pub fn deinit(self: *PrefillSession, a: Allocator) void {
        if (self.staged) |*s| s.deinit(a);
        for (self.committed_chunks.items) |*c| c.deinit(a);
        self.committed_chunks.deinit(a);
        self.* = undefined;
    }

    pub fn scratchBytes(self: *const PrefillSession) u64 {
        return if (self.staged) |s| s.scratch_bytes else 0;
    }

    pub fn isPreemptible(self: *const PrefillSession) bool {
        return self.state == .running and self.committed_tokens < self.total_prompt_tokens;
    }

    pub fn remainingTokens(self: *const PrefillSession) u32 {
        return self.total_prompt_tokens - self.committed_tokens;
    }

    /// Opens an uncommitted chunk starting strictly at `committed_tokens` with owned scratch page IDs.
    pub fn beginChunk(
        self: *PrefillSession,
        a: Allocator,
        start_token: u32,
        planned_tokens: u32,
        scratch_page_ids: []const u32,
        scratch_bytes: u64,
    ) PrefillError!void {
        if (self.state != .running) return error.SessionNotRunning;
        if (self.staged != null) return error.ChunkAlreadyStaged;
        if (start_token != self.committed_tokens) return error.NonContiguousChunkStart;
        if (planned_tokens == 0 or planned_tokens > self.remainingTokens()) {
            return error.ChunkExceedsPrompt;
        }
        const owned_pages = try a.dupe(u32, scratch_page_ids);
        self.staged = .{
            .chunk_index = @intCast(self.committed_chunks.items.len),
            .start_token = start_token,
            .planned_tokens = planned_tokens,
            .computed_tokens = 0,
            .scratch_bytes = scratch_bytes,
            .scratch_page_ids = owned_pages,
        };
    }

    /// Records partial compute inside the staged chunk without mutating committed progress or lineage.
    pub fn recordPartialProgress(self: *PrefillSession, computed_tokens: u32) PrefillError!void {
        if (self.state != .running) return error.SessionNotRunning;
        const s = &(self.staged orelse return error.NoStagedChunk);
        if (computed_tokens > s.planned_tokens) return error.PartialProgressOutOfRange;
        s.computed_tokens = computed_tokens;
    }

    /// Atomically seals the staged chunk into committed KV progress with exact token + page lineage hash.
    pub fn commitChunk(
        self: *PrefillSession,
        a: Allocator,
        token_ids: []const u32,
        kv_payload: []const u8,
    ) PrefillError!CommitReceipt {
        if (self.state != .running) return error.SessionNotRunning;
        const s = self.staged orelse return error.NoStagedChunk;
        if (token_ids.len != s.planned_tokens) return error.TokenCountMismatch;

        try self.committed_chunks.ensureUnusedCapacity(a, 1);
        const payload_digest = hashKvPayload(kv_payload);
        const next_lineage = stepLineageHash(
            self.lineage_hash,
            s.chunk_index,
            s.start_token,
            token_ids,
            s.scratch_page_ids,
            payload_digest,
        );
        self.committed_chunks.appendAssumeCapacity(.{
            .chunk_index = s.chunk_index,
            .start_token = s.start_token,
            .token_count = s.planned_tokens,
            .kv_bytes = @intCast(kv_payload.len),
            .page_ids = s.scratch_page_ids,
            .kv_payload_digest = payload_digest,
            .lineage_hash = next_lineage,
        });
        self.staged = null;
        self.committed_tokens += s.planned_tokens;
        self.committed_bytes +|= @intCast(kv_payload.len);
        self.lineage_hash = next_lineage;
        if (self.committed_tokens == self.total_prompt_tokens) {
            self.state = .completed;
        }
        return .{
            .request_id = self.request_id,
            .chunk_index = s.chunk_index,
            .committed_tokens = self.committed_tokens,
            .committed_bytes = self.committed_bytes,
            .lineage_hash = self.lineage_hash,
            .completed = self.state == .completed,
        };
    }

    /// Preempts a running session, evicting only uncommitted scratch while keeping all committed chunks.
    pub fn preemptAndRollback(
        self: *PrefillSession,
        a: Allocator,
        reclaimed_pages: ?*std.ArrayListUnmanaged(u32),
    ) PrefillError!RollbackReceipt {
        if (self.state != .running) return error.SessionNotRunning;
        var discarded_tokens: u32 = 0;
        var reclaimed_bytes: u64 = 0;
        var reclaimed_count: usize = 0;

        if (self.staged) |*s| {
            if (reclaimed_pages) |out| {
                try out.appendSlice(a, s.scratch_page_ids);
            }
            discarded_tokens = s.computed_tokens;
            reclaimed_bytes = s.scratch_bytes;
            reclaimed_count = s.scratch_page_ids.len;
            s.deinit(a);
            self.staged = null;
        }

        self.state = .paused;
        self.preempt_count += 1;
        self.rolled_back_tokens +|= discarded_tokens;
        self.rolled_back_bytes +|= reclaimed_bytes;

        return .{
            .request_id = self.request_id,
            .preserved_committed_tokens = self.committed_tokens,
            .preserved_committed_bytes = self.committed_bytes,
            .preserved_lineage_hash = self.lineage_hash,
            .rolled_back_partial_tokens = discarded_tokens,
            .reclaimed_scratch_bytes = reclaimed_bytes,
            .reclaimed_page_count = reclaimed_count,
        };
    }

    /// Records a pause without releasing external scratch or its page IDs before the owner acknowledges it.
    pub fn journalPause(self: *PrefillSession) RollbackReceipt {
        self.state = .paused;
        self.pending_reclaim = true;
        self.preempt_count += 1;
        return self.pendingReceipt();
    }

    pub fn pendingReceipt(self: *const PrefillSession) RollbackReceipt {
        const s = self.staged;
        return .{
            .request_id = self.request_id,
            .preserved_committed_tokens = self.committed_tokens,
            .preserved_committed_bytes = self.committed_bytes,
            .preserved_lineage_hash = self.lineage_hash,
            .rolled_back_partial_tokens = if (s) |v| v.computed_tokens else 0,
            .reclaimed_scratch_bytes = if (s) |v| v.scratch_bytes else 0,
            .reclaimed_page_count = if (s) |v| v.scratch_page_ids.len else 0,
        };
    }

    pub fn acknowledge(self: *PrefillSession, a: Allocator) bool {
        if (!self.pending_reclaim) return false;
        if (self.staged) |*s| {
            self.rolled_back_tokens +|= s.computed_tokens;
            self.rolled_back_bytes +|= s.scratch_bytes;
            s.deinit(a);
            self.staged = null;
        }
        self.pending_reclaim = false;
        return true;
    }

    /// Resumes a paused session strictly at committed_tokens after verifying exact lineage continuity.
    pub fn resumeSession(self: *PrefillSession, expected_lineage: Digest) PrefillError!ResumePoint {
        if (self.state != .paused) return error.SessionNotPaused;
        if (self.pending_reclaim) return error.ReclamationPending;
        if (!std.mem.eql(u8, &self.lineage_hash, &expected_lineage)) return error.LineageMismatch;
        self.state = .running;
        self.resume_count += 1;
        return .{
            .request_id = self.request_id,
            .next_token_offset = self.committed_tokens,
            .next_chunk_index = @intCast(self.committed_chunks.items.len),
            .committed_bytes = self.committed_bytes,
            .lineage_hash = self.lineage_hash,
        };
    }
};

/// Multi-session ledger tracking all active and paused prefills and deterministic preemption ordering.
pub const PrefillLedger = struct {
    sessions: std.AutoHashMapUnmanaged(u64, PrefillSession) = .empty,
    next_admit_seq: u64 = 1,

    pub fn deinit(self: *PrefillLedger, a: Allocator) void {
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| sess.deinit(a);
        self.sessions.deinit(a);
        self.* = undefined;
    }

    pub fn addSession(
        self: *PrefillLedger,
        a: Allocator,
        request_id: u64,
        priority: u8,
        total_prompt_tokens: u32,
        chunk_tokens: u32,
        seal_digest: Digest,
    ) PrefillError!*PrefillSession {
        if (self.sessions.contains(request_id)) return error.DuplicateRequestId;
        const seq = self.next_admit_seq;
        const session = try PrefillSession.init(
            request_id,
            priority,
            seq,
            total_prompt_tokens,
            chunk_tokens,
            seal_digest,
        );
        try self.sessions.put(a, request_id, session);
        self.next_admit_seq += 1;
        return self.sessions.getPtr(request_id).?;
    }

    pub fn get(self: *PrefillLedger, request_id: u64) ?*PrefillSession {
        return self.sessions.getPtr(request_id);
    }

    pub fn getConst(self: *const PrefillLedger, request_id: u64) ?*const PrefillSession {
        return self.sessions.getPtr(request_id);
    }

    pub fn removeSession(self: *PrefillLedger, a: Allocator, request_id: u64) bool {
        if (self.sessions.fetchRemove(request_id)) |kv| {
            var sess = kv.value;
            sess.deinit(a);
            return true;
        }
        return false;
    }

    pub fn committedBytes(self: *const PrefillLedger) u64 {
        var total: u64 = 0;
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| {
            if (sess.state != .aborted) total = total +| sess.committed_bytes;
        }
        return total;
    }

    pub fn inflightScratchBytes(self: *const PrefillLedger) u64 {
        var total: u64 = 0;
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| {
            if (sess.state == .running or sess.pending_reclaim) total = total +| sess.scratchBytes();
        }
        return total;
    }

    pub fn runningCount(self: *const PrefillLedger) usize {
        var n: usize = 0;
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| {
            if (sess.state == .running) n += 1;
        }
        return n;
    }

    pub fn pausedCount(self: *const PrefillLedger) usize {
        var n: usize = 0;
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| {
            if (sess.state == .paused) n += 1;
        }
        return n;
    }

    /// Selects the deterministic preemption victim: lowest priority, then newest admitted_seq, then highest id.
    pub fn selectPreemptionVictim(self: *const PrefillLedger) ?u64 {
        var best: ?*const PrefillSession = null;
        var it = self.sessions.valueIterator();
        while (it.next()) |sess| {
            if (!sess.isPreemptible()) continue;
            if (best) |cur| {
                const lower_prio = sess.priority < cur.priority;
                const same_prio_newer = sess.priority == cur.priority and sess.admitted_seq > cur.admitted_seq;
                const tie_break = sess.priority == cur.priority and
                    sess.admitted_seq == cur.admitted_seq and
                    sess.request_id > cur.request_id;
                if (lower_prio or same_prio_newer or tie_break) best = sess;
            } else {
                best = sess;
            }
        }
        return if (best) |b| b.request_id else null;
    }
};
