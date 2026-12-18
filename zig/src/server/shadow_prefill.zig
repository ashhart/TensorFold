//! Opt-in idle-peer post-think shadow prefill and SHA-256 bit-exact Turn-2 KV handoff controller.
const std = @import("std");

pub const Sha256 = std.crypto.hash.sha2.Sha256;
pub const Digest = [Sha256.digest_length]u8;
pub const CHUNK_256: u32 = 256;
pub const CHUNK_512: u32 = 512;
pub const DEFAULT_MAX_SESSIONS: u32 = 16;
pub const DEFAULT_MAX_TOKENS_PER_SESSION: u32 = 131_072;

/// Reasoning retention mode isolated across dual-branch Turn-2 handoffs.
pub const BranchMode = enum(u8) { stripped_think, keep_reply };

/// Lifecycle state for one peer shadow-prefill session.
pub const SessionState = enum(u8) { streaming, ready, preempted, claimed, aborted };

/// Fail-closed reason returned when Turn-2 handoff declines reuse and falls back to standard prefill.
pub const MissReason = enum(u8) { disabled, not_found, peer_preempted, session_aborted, already_claimed, no_committed_chunks, inflight_pending, branch_mismatch, lineage_mismatch, prefix_too_short, token_mismatch, token_digest_mismatch, kv_digest_mismatch, seal_mismatch, same_device_violation };

pub const ConfigError = error{ InvalidChunkSize, ZeroMaxSessions, TokenBudgetTooSmall };

pub const ShadowError = error{ SameDeviceForbidden, Disabled, PeerBusy, ThinkNotClosed, EmptyAnchor, TokenBudgetExceeded, SessionCapacityExhausted, SessionAlreadyActive, SessionNotFound, SessionNotStreaming, SessionPreempted, StaleJob, JobAlreadyInFlight, DispatchFailed, OutOfMemory };

/// Immutable model, tokenizer, KV format and positional identity bound into every shadow KV seal.
pub const ModelLineage = struct {
    model_digest: Digest,
    tokenizer_sha: Digest,
    kv_dtype_tag: u32,
    rope_digest: Digest,

    pub fn eql(a: ModelLineage, b: ModelLineage) bool {
        return a.kv_dtype_tag == b.kv_dtype_tag and std.mem.eql(u8, &a.model_digest, &b.model_digest) and
            std.mem.eql(u8, &a.tokenizer_sha, &b.tokenizer_sha) and std.mem.eql(u8, &a.rope_digest, &b.rope_digest);
    }
};

/// Aligned chunk job dispatched strictly to an idle peer rank; `tokens` stays valid until next session mutation.
pub const ChunkJob = struct {
    session_id: u64,
    job_id: u64,
    conversation_id: u64,
    decode_rank: u32,
    peer_rank: u32,
    branch: BranchMode,
    chunk_index: u32,
    start_token: u32,
    end_token: u32,
    is_tail: bool,
    tokens: []const u32,

    pub fn tokenCount(self: ChunkJob) u32 {
        return self.end_token - self.start_token;
    }
};

/// Optional peer execution callbacks for scheduling chunks, immediate preemption cancel and slot release.
pub const PeerHooks = struct { ctx: *anyopaque, schedule: *const fn (ctx: *anyopaque, job: ChunkJob) anyerror!void, cancel: *const fn (ctx: *anyopaque, session_id: u64, job_id: u64, peer_rank: u32) void, release: *const fn (ctx: *anyopaque, session_id: u64, peer_rank: u32) void };

/// Opt-in shadow prefill configuration; disabled by default so single-rank serving is untouched.
pub const Config = struct {
    enabled: bool = false,
    chunk_tokens: u32 = CHUNK_256,
    max_sessions: u32 = DEFAULT_MAX_SESSIONS,
    max_tokens_per_session: u32 = DEFAULT_MAX_TOKENS_PER_SESSION,
    peer_hooks: ?PeerHooks = null,

    pub fn validate(self: Config) ConfigError!void {
        if (self.chunk_tokens != CHUNK_256 and self.chunk_tokens != CHUNK_512) return error.InvalidChunkSize;
        if (self.max_sessions == 0) return error.ZeroMaxSessions;
        if (self.max_tokens_per_session < self.chunk_tokens) return error.TokenBudgetTooSmall;
    }
};

/// Sealed Turn-2 handoff receipt binding committed prefix tokens and peer KV payload to model lineage.
pub const HandoffReceipt = struct { session_id: u64, conversation_id: u64, decode_rank: u32, peer_rank: u32, branch: BranchMode, lineage: ModelLineage, anchor_tokens: u32, committed_tokens: u32, committed_chunks: u32, committed_tokens_sha256: Digest, kv_payload_sha256: Digest, lineage_seal: Digest };

/// Deterministic controller telemetry counters.
pub const Telemetry = struct { chunks_scheduled: u64 = 0, chunks_committed: u64 = 0, peer_preemptions: u64 = 0, handoff_hits: u64 = 0, handoff_misses: u64 = 0, same_device_rejects: u64 = 0 };

/// Inputs required to open a post-`</think>` shadow prefill session on an idle peer rank.
pub const BeginRequest = struct { conversation_id: u64, decode_rank: u32, peer_rank: u32, peer_active_requests: u32, branch: BranchMode = .stripped_think, think_closed: bool, lineage: ModelLineage, anchor_tokens: []const u32, anchor_kv_sha256: ?Digest = null };

/// Summary returned when real work arrives on `peer_rank` and immediately yields active shadow work.
pub const PreemptSummary = struct { peer_rank: u32, aborted_sessions: usize = 0, cancelled_inflight_chunks: usize = 0, preserved_committed_tokens: usize = 0, released_slots: usize = 0 };

/// Read-only point-in-time session view for diagnostics and deterministic tests.
pub const SessionSnapshot = struct { session_id: u64, conversation_id: u64, decode_rank: u32, peer_rank: u32, branch: BranchMode, state: SessionState, anchor_tokens: u32, total_tokens: u32, committed_tokens: u32, committed_chunks: u32, tail_tokens: u32, has_inflight: bool, preempted: bool, peer_slot_held: bool };

/// Turn-2 handoff verification request; requires exact received KV digest, prefix, lineage and seal match.
pub const ClaimRequest = struct { conversation_id: u64, session_id: ?u64 = null, branch: BranchMode = .stripped_think, lineage: ModelLineage, turn2_tokens: []const u32, received_kv_payload_sha256: Digest, expected_seal: ?Digest = null };

pub const HandoffHit = struct { receipt: HandoffReceipt, reused_tokens: u32, remaining_suffix_tokens: usize };
pub const ClaimResult = union(enum) { hit: HandoffHit, miss: MissReason };

fn hashLe(h: *Sha256, comptime T: type, value: T) void {
    const le = std.mem.nativeToLittle(T, value);
    h.update(std.mem.asBytes(&le));
}

/// Incremental domain-separated SHA-256 hasher over little-endian u32 token streams.
pub const TokenStreamHash = struct {
    state: Sha256,
    count: u64 = 0,

    pub fn init() TokenStreamHash {
        var h = Sha256.init(.{});
        h.update("tf.shadow_prefill.tokens.v1\x00");
        return .{ .state = h, .count = 0 };
    }

    pub fn update(self: *TokenStreamHash, tokens: []const u32) void {
        for (tokens) |tok| hashLe(&self.state, u32, tok);
        self.count += tokens.len;
    }

    pub fn digest(self: TokenStreamHash) Digest {
        var copy = self.state;
        hashLe(&copy, u64, self.count);
        var out: Digest = undefined;
        copy.final(&out);
        return out;
    }
};

/// Computes canonical SHA-256 over a token slice, bit-identical to incremental `TokenStreamHash`.
pub fn hashTokens(tokens: []const u32) Digest {
    var h = TokenStreamHash.init();
    h.update(tokens);
    return h.digest();
}

/// Computes domain-separated SHA-256 over raw KV payload bytes.
pub fn hashKvPayload(bytes: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update("tf.shadow_prefill.kv.v1\x00");
    hashLe(&h, u64, bytes.len);
    h.update(bytes);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Folds a committed chunk's KV payload and exact token span onto the previous cumulative KV digest.
pub fn foldKvChunk(prev: ?Digest, chunk_kv_bytes: []const u8, start_token: u32, end_token: u32) Digest {
    var h = Sha256.init(.{});
    h.update("tf.shadow_prefill.kv_fold.v1\x00");
    h.update(&.{if (prev != null) 1 else 0});
    if (prev) |p| h.update(&p);
    hashLe(&h, u32, start_token);
    hashLe(&h, u32, end_token);
    const chunk_digest = hashKvPayload(chunk_kv_bytes);
    h.update(&chunk_digest);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes the master SHA-256 seal binding model, tokenizer, KV dtype, RoPE, branch, tokens and KV payload.
pub fn computeSeal(lineage: ModelLineage, branch: BranchMode, committed_tokens: u32, committed_tokens_sha256: Digest, kv_payload_sha256: Digest) Digest {
    var h = Sha256.init(.{});
    h.update("tf.shadow_prefill.seal.v1\x00");
    h.update(&lineage.model_digest);
    h.update(&lineage.tokenizer_sha);
    hashLe(&h, u32, lineage.kv_dtype_tag);
    h.update(&lineage.rope_digest);
    h.update(&.{@backingInt(branch)});
    hashLe(&h, u32, committed_tokens);
    h.update(&committed_tokens_sha256);
    h.update(&kv_payload_sha256);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

const InFlight = struct { job_id: u64, chunk_index: u32, start_token: u32, end_token: u32, is_tail: bool };

const Session = struct {
    receipt: HandoffReceipt,
    state: SessionState = .streaming,
    next_chunk_index: u32 = 0,
    tokens: std.ArrayListUnmanaged(u32) = .empty,
    token_hash: TokenStreamHash,
    has_sealed_kv: bool = false,
    in_flight: ?InFlight = null,
    preempted: bool = false,
    reply_finished: bool = false,
    peer_slot_held: bool = false,

    fn isActive(self: Session) bool {
        return self.state == .streaming or self.state == .ready;
    }

    fn pendingUnscheduled(self: Session) u32 {
        const covered: u32 = if (self.in_flight) |f| f.end_token else self.receipt.committed_tokens;
        const total: u32 = @intCast(self.tokens.items.len);
        return if (total > covered) total - covered else 0;
    }

    fn refreshReceipt(self: *Session) void {
        const tok_sha = self.token_hash.digest();
        self.receipt.committed_tokens_sha256 = tok_sha;
        self.receipt.lineage_seal = computeSeal(self.receipt.lineage, self.receipt.branch, self.receipt.committed_tokens, tok_sha, self.receipt.kv_payload_sha256);
        self.has_sealed_kv = self.receipt.committed_tokens > 0;
    }

    fn snapshot(self: Session) SessionSnapshot {
        const total: u32 = @intCast(self.tokens.items.len);
        const r = self.receipt;
        return .{ .session_id = r.session_id, .conversation_id = r.conversation_id, .decode_rank = r.decode_rank, .peer_rank = r.peer_rank, .branch = r.branch, .state = self.state, .anchor_tokens = r.anchor_tokens, .total_tokens = total, .committed_tokens = r.committed_tokens, .committed_chunks = r.committed_chunks, .tail_tokens = if (total > r.committed_tokens) total - r.committed_tokens else 0, .has_inflight = self.in_flight != null, .preempted = self.preempted, .peer_slot_held = self.peer_slot_held };
    }
};

/// Multi-rank idle-peer shadow prefill and Turn-2 KV handoff controller.
pub const Controller = struct {
    gpa: std.mem.Allocator,
    config: Config,
    sessions: std.ArrayListUnmanaged(Session) = .empty,
    peer_active: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    next_session_id: u64 = 1,
    next_job_id: u64 = 1,
    telemetry: Telemetry = .{},

    pub fn init(gpa: std.mem.Allocator, config: Config) ConfigError!Controller {
        try config.validate();
        return .{ .gpa = gpa, .config = config };
    }

    pub fn deinit(self: *Controller) void {
        for (self.sessions.items) |*s| {
            self.cleanupPeerResources(s);
            s.tokens.deinit(self.gpa);
        }
        self.sessions.deinit(self.gpa);
        self.peer_active.deinit(self.gpa);
    }

    pub fn telemetrySnapshot(self: *const Controller) Telemetry {
        return self.telemetry;
    }

    pub fn activeSessionCount(self: *const Controller) usize {
        var count: usize = 0;
        for (self.sessions.items) |s| if (s.isActive()) {
            count += 1;
        };
        return count;
    }

    pub fn peerActiveRequests(self: *const Controller, peer_rank: u32) u32 {
        return self.peer_active.get(peer_rank) orelse 0;
    }

    /// Updates live request count for `peer_rank` and preempts shadow work immediately when non-zero.
    pub fn setPeerActiveRequests(self: *Controller, peer_rank: u32, active_requests: u32) ShadowError!PreemptSummary {
        if (active_requests == 0) {
            _ = self.peer_active.remove(peer_rank);
            return .{ .peer_rank = peer_rank };
        }
        const summary = self.preemptRank(peer_rank);
        try self.peer_active.put(self.gpa, peer_rank, active_requests);
        return summary;
    }

    /// Immediately yields `peer_rank` when a real request arrives, aborting shadow work cleanly.
    pub fn notifyPeerBusy(self: *Controller, peer_rank: u32) ShadowError!PreemptSummary {
        const summary = self.preemptRank(peer_rank);
        try self.peer_active.put(self.gpa, peer_rank, self.peerActiveRequests(peer_rank) +| 1);
        return summary;
    }

    /// Marks `peer_rank` idle again so subsequent turns may schedule shadow prefill on it.
    pub fn notifyPeerIdle(self: *Controller, peer_rank: u32) void {
        _ = self.peer_active.remove(peer_rank);
    }

    /// Opens an isolated post-`</think>` shadow session strictly on an idle peer distinct from `decode_rank`.
    pub fn beginPostThink(self: *Controller, req: BeginRequest) ShadowError!u64 {
        if (req.peer_rank == req.decode_rank) {
            self.telemetry.same_device_rejects += 1;
            return error.SameDeviceForbidden;
        }
        if (!self.config.enabled) return error.Disabled;
        if (@max(req.peer_active_requests, self.peerActiveRequests(req.peer_rank)) > 0) return error.PeerBusy;
        if (req.branch == .stripped_think and !req.think_closed) return error.ThinkNotClosed;
        if (req.anchor_tokens.len == 0) return error.EmptyAnchor;
        if (req.anchor_tokens.len > self.config.max_tokens_per_session) return error.TokenBudgetExceeded;
        if (self.findIndexByConvBranch(req.conversation_id, req.branch)) |idx| {
            if (self.sessions.items[idx].isActive()) return error.SessionAlreadyActive;
            self.removeAt(idx);
        }
        if (self.sessions.items.len >= self.config.max_sessions) {
            const evict = self.findOldestTerminalIndex() orelse return error.SessionCapacityExhausted;
            self.removeAt(evict);
        }
        const session_id = self.next_session_id;
        var toks: std.ArrayListUnmanaged(u32) = .empty;
        errdefer toks.deinit(self.gpa);
        try toks.appendSlice(self.gpa, req.anchor_tokens);
        var token_hash = TokenStreamHash.init();
        var committed_tokens: u32 = 0;
        var kv_digest: Digest = @splat(0);
        var slot_held = false;
        if (req.anchor_kv_sha256) |akv| {
            token_hash.update(req.anchor_tokens);
            committed_tokens = @intCast(req.anchor_tokens.len);
            kv_digest = akv;
            slot_held = true;
        }
        var session = Session{
            .receipt = .{ .session_id = session_id, .conversation_id = req.conversation_id, .decode_rank = req.decode_rank, .peer_rank = req.peer_rank, .branch = req.branch, .lineage = req.lineage, .anchor_tokens = @intCast(req.anchor_tokens.len), .committed_tokens = committed_tokens, .committed_chunks = 0, .committed_tokens_sha256 = @splat(0), .kv_payload_sha256 = kv_digest, .lineage_seal = @splat(0) },
            .tokens = toks,
            .token_hash = token_hash,
            .peer_slot_held = slot_held,
        };
        session.refreshReceipt();
        try self.sessions.append(self.gpa, session);
        self.next_session_id += 1;
        return session_id;
    }

    /// Appends post-`</think>` assistant reply tokens and emits the next aligned chunk job when ready.
    pub fn appendReplyTokens(self: *Controller, session_id: u64, reply_tokens: []const u32) ShadowError!?ChunkJob {
        const s = try self.requireActiveSession(session_id, false);
        const max_toks: usize = self.config.max_tokens_per_session;
        if (reply_tokens.len > max_toks - s.tokens.items.len) return error.TokenBudgetExceeded;
        try s.tokens.appendSlice(self.gpa, reply_tokens);
        return self.maybeScheduleAligned(s);
    }

    /// Polls for the next aligned `256`/`512`-token chunk job when buffered tokens already cover a chunk.
    pub fn pollNextChunk(self: *Controller, session_id: u64) ShadowError!?ChunkJob {
        return self.maybeScheduleAligned(try self.requireActiveSession(session_id, false));
    }

    /// Emits a bounded chunk or final sub-chunk tail job for remaining tokens after GPU 0 reaches reply end.
    pub fn flushTail(self: *Controller, session_id: u64) ShadowError!?ChunkJob {
        const s = try self.requireActiveSession(session_id, true);
        if (s.in_flight != null) return error.JobAlreadyInFlight;
        const total: u32 = @intCast(s.tokens.items.len);
        if (total <= s.receipt.committed_tokens) return null;
        s.state = .streaming;
        const remaining = total - s.receipt.committed_tokens;
        if (remaining >= self.config.chunk_tokens) {
            return try self.dispatchSpan(s, s.receipt.committed_tokens, s.receipt.committed_tokens + self.config.chunk_tokens, false);
        }
        return try self.dispatchSpan(s, s.receipt.committed_tokens, total, true);
    }

    /// Commits a finished peer chunk, refreshes the SHA-256 lineage seal and chains the next aligned chunk.
    pub fn completeChunk(self: *Controller, session_id: u64, job_id: u64, kv_payload_sha256: Digest) ShadowError!?ChunkJob {
        const s = self.findMutable(session_id) orelse return error.SessionNotFound;
        if (s.state == .preempted or s.preempted) return error.SessionPreempted;
        const inflight = s.in_flight orelse return error.StaleJob;
        if (inflight.job_id != job_id) return error.StaleJob;
        if (self.peerActiveRequests(s.receipt.peer_rank) > 0) return error.PeerBusy;
        s.token_hash.update(s.tokens.items[inflight.start_token..inflight.end_token]);
        s.receipt.committed_tokens = inflight.end_token;
        s.receipt.committed_chunks += 1;
        s.receipt.kv_payload_sha256 = kv_payload_sha256;
        s.in_flight = null;
        s.refreshReceipt();
        self.telemetry.chunks_committed += 1;
        if (s.reply_finished and s.pendingUnscheduled() < self.config.chunk_tokens) {
            s.state = .ready;
            return null;
        }
        return self.maybeScheduleAligned(s);
    }

    /// Marks Turn-1 decode complete on GPU 0; promotes idle sessions directly to `.ready`.
    pub fn finalizeReply(self: *Controller, session_id: u64) ShadowError!void {
        const s = self.findMutable(session_id) orelse return error.SessionNotFound;
        if (s.state == .preempted or s.preempted) return error.SessionPreempted;
        if (!s.isActive()) return error.SessionNotStreaming;
        s.reply_finished = true;
        if (s.in_flight == null) s.state = .ready;
    }

    /// Aborts a session cleanly, cancelling any in-flight peer work and releasing its peer slot.
    pub fn abortSession(self: *Controller, session_id: u64) ShadowError!void {
        const s = self.findMutable(session_id) orelse return error.SessionNotFound;
        self.cleanupPeerResources(s);
        s.tokens.shrinkRetainingCapacity(s.receipt.committed_tokens);
        s.state = .aborted;
    }

    /// Removes a session and frees all memory and held peer resources.
    pub fn dropSession(self: *Controller, session_id: u64) bool {
        const idx = self.findIndexById(session_id) orelse return false;
        self.removeAt(idx);
        return true;
    }

    pub fn sessionSnapshot(self: *const Controller, session_id: u64) ?SessionSnapshot {
        const idx = self.findIndexById(session_id) orelse return null;
        return self.sessions.items[idx].snapshot();
    }

    pub fn receiptFor(self: *const Controller, session_id: u64) ?HandoffReceipt {
        const idx = self.findIndexById(session_id) orelse return null;
        const s = self.sessions.items[idx];
        return if (s.has_sealed_kv) s.receipt else null;
    }

    /// Verifies exact prefix, model lineage, branch and SHA-256 seal; returns `.miss` on any divergence.
    pub fn tryClaimHandoff(self: *Controller, req: ClaimRequest) ClaimResult {
        if (!self.config.enabled) return self.recordMiss(.disabled);
        const idx = if (req.session_id) |sid| self.findIndexById(sid) else self.findIndexByConvBranch(req.conversation_id, req.branch);
        const s = &self.sessions.items[idx orelse return self.recordMiss(.not_found)];
        const r = s.receipt;
        if (r.conversation_id != req.conversation_id) return self.recordMiss(.not_found);
        if (r.decode_rank == r.peer_rank) return self.recordMiss(.same_device_violation);
        if (s.preempted or s.state == .preempted) return self.recordMiss(.peer_preempted);
        if (s.state == .aborted) return self.recordMiss(.session_aborted);
        if (s.state == .claimed) return self.recordMiss(.already_claimed);
        if (r.branch != req.branch) return self.recordMiss(.branch_mismatch);
        if (s.in_flight != null) return self.recordMiss(.inflight_pending);
        if (!s.has_sealed_kv or r.committed_tokens == 0) return self.recordMiss(.no_committed_chunks);
        if (!r.lineage.eql(req.lineage)) return self.recordMiss(.lineage_mismatch);
        const committed: usize = r.committed_tokens;
        if (req.turn2_tokens.len < committed) return self.recordMiss(.prefix_too_short);
        const turn2_prefix = req.turn2_tokens[0..committed];
        if (!std.mem.eql(u32, turn2_prefix, s.tokens.items[0..committed])) return self.recordMiss(.token_mismatch);
        const computed_tok_sha = hashTokens(turn2_prefix);
        if (!std.mem.eql(u8, &computed_tok_sha, &r.committed_tokens_sha256)) return self.recordMiss(.token_digest_mismatch);
        if (!std.mem.eql(u8, &req.received_kv_payload_sha256, &r.kv_payload_sha256)) return self.recordMiss(.kv_digest_mismatch);
        const computed_seal = computeSeal(req.lineage, req.branch, r.committed_tokens, computed_tok_sha, req.received_kv_payload_sha256);
        if (!std.mem.eql(u8, &computed_seal, &r.lineage_seal)) return self.recordMiss(.seal_mismatch);
        if (req.expected_seal) |want_seal| {
            if (!std.mem.eql(u8, &want_seal, &computed_seal)) return self.recordMiss(.seal_mismatch);
        }
        s.state = .claimed;
        s.peer_slot_held = false;
        self.telemetry.handoff_hits += 1;
        return .{ .hit = .{ .receipt = r, .reused_tokens = r.committed_tokens, .remaining_suffix_tokens = req.turn2_tokens.len - committed } };
    }

    fn requireActiveSession(self: *Controller, session_id: u64, allow_ready: bool) ShadowError!*Session {
        const s = self.findMutable(session_id) orelse return error.SessionNotFound;
        if (s.receipt.peer_rank == s.receipt.decode_rank) {
            self.telemetry.same_device_rejects += 1;
            return error.SameDeviceForbidden;
        }
        if (s.state == .preempted or s.preempted) return error.SessionPreempted;
        if (s.state != .streaming and !(allow_ready and s.state == .ready)) return error.SessionNotStreaming;
        if (self.peerActiveRequests(s.receipt.peer_rank) > 0) return error.PeerBusy;
        return s;
    }

    fn recordMiss(self: *Controller, reason: MissReason) ClaimResult {
        self.telemetry.handoff_misses += 1;
        return .{ .miss = reason };
    }

    fn maybeScheduleAligned(self: *Controller, s: *Session) ShadowError!?ChunkJob {
        if (s.in_flight != null or s.pendingUnscheduled() < self.config.chunk_tokens) return null;
        return try self.dispatchSpan(s, s.receipt.committed_tokens, s.receipt.committed_tokens + self.config.chunk_tokens, false);
    }

    fn dispatchSpan(self: *Controller, s: *Session, start: u32, end: u32, is_tail: bool) ShadowError!ChunkJob {
        const r = s.receipt;
        if (r.peer_rank == r.decode_rank) {
            self.telemetry.same_device_rejects += 1;
            return error.SameDeviceForbidden;
        }
        const job = ChunkJob{ .session_id = r.session_id, .job_id = self.next_job_id, .conversation_id = r.conversation_id, .decode_rank = r.decode_rank, .peer_rank = r.peer_rank, .branch = r.branch, .chunk_index = s.next_chunk_index, .start_token = start, .end_token = end, .is_tail = is_tail, .tokens = s.tokens.items[start..end] };
        if (self.config.peer_hooks) |hooks| hooks.schedule(hooks.ctx, job) catch return error.DispatchFailed;
        self.next_job_id += 1;
        s.next_chunk_index += 1;
        s.peer_slot_held = true;
        s.in_flight = .{ .job_id = job.job_id, .chunk_index = job.chunk_index, .start_token = start, .end_token = end, .is_tail = is_tail };
        self.telemetry.chunks_scheduled += 1;
        return job;
    }

    fn preemptRank(self: *Controller, peer_rank: u32) PreemptSummary {
        var summary = PreemptSummary{ .peer_rank = peer_rank };
        for (self.sessions.items) |*s| {
            if (s.receipt.peer_rank != peer_rank or !s.isActive()) continue;
            if (s.in_flight != null) summary.cancelled_inflight_chunks += 1;
            if (s.peer_slot_held) summary.released_slots += 1;
            self.cleanupPeerResources(s);
            s.tokens.shrinkRetainingCapacity(s.receipt.committed_tokens);
            summary.preserved_committed_tokens += s.receipt.committed_tokens;
            s.state = .preempted;
            s.preempted = true;
            summary.aborted_sessions += 1;
            self.telemetry.peer_preemptions += 1;
        }
        return summary;
    }

    fn cleanupPeerResources(self: *Controller, s: *Session) void {
        if (s.in_flight) |inflight| {
            if (self.config.peer_hooks) |hooks| hooks.cancel(hooks.ctx, s.receipt.session_id, inflight.job_id, s.receipt.peer_rank);
            s.in_flight = null;
        }
        if (s.peer_slot_held) {
            if (self.config.peer_hooks) |hooks| hooks.release(hooks.ctx, s.receipt.session_id, s.receipt.peer_rank);
            s.peer_slot_held = false;
        }
    }

    fn findIndexById(self: *const Controller, session_id: u64) ?usize {
        for (self.sessions.items, 0..) |s, i| if (s.receipt.session_id == session_id) return i;
        return null;
    }

    fn findMutable(self: *Controller, session_id: u64) ?*Session {
        return &self.sessions.items[self.findIndexById(session_id) orelse return null];
    }

    fn findIndexByConvBranch(self: *const Controller, conversation_id: u64, branch: BranchMode) ?usize {
        for (self.sessions.items, 0..) |s, i| if (s.receipt.conversation_id == conversation_id and s.receipt.branch == branch) return i;
        return null;
    }

    fn findOldestTerminalIndex(self: *const Controller) ?usize {
        for (self.sessions.items, 0..) |s, i| if (!s.isActive()) return i;
        return null;
    }

    fn removeAt(self: *Controller, idx: usize) void {
        var removed = self.sessions.orderedRemove(idx);
        self.cleanupPeerResources(&removed);
        removed.tokens.deinit(self.gpa);
    }
};
