//! Connects agent_loop leaf modules to lanes and lane_host without introducing circular imports.
const std = @import("std");
const api = @import("../engine_api.zig");
const lanes = @import("lanes");
const inflight_mod = @import("inflight_prefix.zig");
const partial_mod = @import("partial_resume.zig");
const adaptive_mod = @import("adaptive_draft.zig");
const spf_mod = @import("shortest_prefill.zig");

const Allocator = std.mem.Allocator;

/// Adapts adaptive_draft.Controller onto lanes.stream.DraftBudget without widening target verification.
pub const AdaptiveDraftAdapter = struct {
    controller: adaptive_mod.Controller,
    last_decision: adaptive_mod.DraftDecision,

    /// Initializes the adaptive draft controller from explicit config and workload shape hint.
    pub fn init(cfg: adaptive_mod.Config, hint: adaptive_mod.ShapeHint) adaptive_mod.Error!AdaptiveDraftAdapter {
        const shape = adaptive_mod.classifyShape(hint);
        const controller = try adaptive_mod.Controller.init(cfg, shape);
        return .{ .controller = controller, .last_decision = controller.nextDraft() };
    }

    /// Returns a lanes.stream.DraftBudget vtable bound to this adapter instance.
    pub fn draftBudget(self: *AdaptiveDraftAdapter) lanes.stream.DraftBudget {
        return .{ .ctx = self, .max_drafts = maxDraftsFn, .observe = observeFn };
    }

    fn maxDraftsFn(ctx: *anyopaque) u16 {
        const self: *AdaptiveDraftAdapter = @ptrCast(@alignCast(ctx));
        return self.controller.nextDraft().draft_tokens;
    }

    fn observeFn(ctx: *anyopaque, proposed: u16, accepted: u16) void {
        const self: *AdaptiveDraftAdapter = @ptrCast(@alignCast(ctx));
        const clamped_accepted = @min(accepted, proposed);
        self.last_decision = self.controller.observeVerify(.{
            .proposed = proposed,
            .accepted = clamped_accepted,
        }) catch self.last_decision;
    }
};

/// Derives a deterministic 32-byte model revision hash from engine Info fields.
pub fn modelRevisionHash(info: api.Info) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tf.agent_loop.model_rev.v1\x00");
    h.update(info.name);
    h.update(&.{0});
    h.update(info.policy);
    h.update(&.{0});
    h.update(info.startup);
    var buf: [12]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], info.context_window, .little);
    std.mem.writeInt(u32, buf[4..8], info.lanes, .little);
    std.mem.writeInt(u32, buf[8..12], info.prefill_step, .little);
    h.update(&buf);
    return h.finalResult();
}

/// Derives the engine-global KV/loop-gear layout tag independent of per-request cache salts.
pub fn engineKvLayoutTag(info: api.Info) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tf.agent_loop.engine_kv_layout.v1\x00");
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], info.prefill_step, .little);
    std.mem.writeInt(u32, buf[4..8], info.prefill_min_chunk, .little);
    std.mem.writeInt(u32, buf[8..12], info.context_window, .little);
    std.mem.writeInt(u32, buf[12..16], @as(u32, @intFromBool(info.loop_guard)) | (@as(u32, @intFromBool(info.reasoning)) << 1), .little);
    h.update(&buf);
    const digest = h.finalResult();
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Derives a per-request tenant binding hash from an optional request cache salt.
pub fn tenantSaltHash(cache_salt: ?u64) u64 {
    const salt = cache_salt orelse return 0;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tf.agent_loop.tenant_salt.v1\x00");
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, salt, .little);
    h.update(&buf);
    const digest = h.finalResult();
    const out = std.mem.readInt(u64, digest[0..8], .little);
    return if (out == 0) 1 else out;
}

/// Combines engine-global KV layout identity with per-request tenant salt binding.
pub fn combineLayoutAndTenant(layout_tag: u64, tenant_salt: u64) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tf.agent_loop.layout_tenant.v1\x00");
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], layout_tag, .little);
    std.mem.writeInt(u64, buf[8..16], tenant_salt, .little);
    h.update(&buf);
    const digest = h.finalResult();
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Derives a deterministic KV/loop-gear layout tag from engine Info and cache salt.
pub fn kvLayoutTag(info: api.Info, cache_salt: u64) u64 {
    return combineLayoutAndTenant(engineKvLayoutTag(info), tenantSaltHash(cache_salt));
}

/// Lazily initialized in-flight prefix tracker that guarantees zero retained state on terminal paths.
pub const InflightPrefixTracker = struct {
    gpa: ?Allocator = null,
    coordinator: ?inflight_mod.Coordinator = null,
    leaders: std.AutoHashMapUnmanaged(usize, LeaderRecord) = .empty,
    next_waiter_seq: u64 = 1,

    const LeaderRecord = struct {
        key: inflight_mod.PrefixKey,
        ticket: inflight_mod.LeaderTicket,
        waiters: u32 = 0,
    };

    /// Releases all coordinator and leader-map memory.
    pub fn deinit(self: *InflightPrefixTracker) void {
        if (self.coordinator) |*c| {
            c.deinit();
            self.coordinator = null;
        }
        if (self.gpa) |gpa| self.leaders.deinit(gpa);
        self.leaders = .empty;
        self.gpa = null;
    }

    /// Registers a leader (if needed) and joins a waiter, rolling back newly created leaders on error.
    pub fn registerOrJoin(
        self: *InflightPrefixTracker,
        gpa: Allocator,
        leader_ptr: usize,
        leader_req_id: u64,
        waiter_req_id: u64,
        model_rev: [32]u8,
        tokens: []const u32,
        kv_layout_tag: u64,
    ) ?inflight_mod.WaiterTicket {
        const key = inflight_mod.makeKey(model_rev, tokens, kv_layout_tag) catch return null;
        if (self.gpa == null) self.gpa = gpa;
        if (self.coordinator == null) {
            self.coordinator = inflight_mod.Coordinator.init(gpa, .{}) catch return null;
        }
        const c = &self.coordinator.?;
        var created_leader = false;
        var created_ticket: inflight_mod.LeaderTicket = undefined;

        if (!self.leaders.contains(leader_ptr)) {
            const started = c.joinOrStart(key, leader_req_id) catch {
                self.releaseIfEmpty();
                return null;
            };
            switch (started) {
                .leader => |lt| {
                    self.leaders.put(gpa, leader_ptr, .{ .key = key, .ticket = lt, .waiters = 0 }) catch {
                        _ = c.cancelLeader(lt) catch {};
                        self.releaseIfEmpty();
                        return null;
                    };
                    created_leader = true;
                    created_ticket = lt;
                },
                .waiter => |wt| {
                    _ = c.cancelWaiter(wt);
                },
            }
        }

        var waiter_id = waiter_req_id;
        if (waiter_id == 0 or waiter_id == leader_req_id) {
            waiter_id = (@as(u64, 1) << 63) | self.next_waiter_seq;
            self.next_waiter_seq +%= 1;
            if (self.next_waiter_seq == 0) self.next_waiter_seq = 1;
        }
        const joined = c.joinOrStart(key, waiter_id) catch {
            if (created_leader) self.rollbackCreatedLeader(leader_ptr, created_ticket);
            self.releaseIfEmpty();
            return null;
        };
        switch (joined) {
            .waiter => |wt| {
                if (self.leaders.getPtr(leader_ptr)) |rec| rec.waiters +|= 1;
                return wt;
            },
            .leader => |lt| {
                _ = c.cancelLeader(lt) catch {};
                if (created_leader) self.rollbackCreatedLeader(leader_ptr, created_ticket);
                self.releaseIfEmpty();
                return null;
            },
        }
    }

    /// Detaches a waiting request ticket and immediately retires the leader job once zero waiters remain.
    pub fn detachWaiter(self: *InflightPrefixTracker, ticket: inflight_mod.WaiterTicket) void {
        if (self.coordinator) |*c| _ = c.cancelWaiter(ticket);
        var drop_ptr: ?usize = null;
        var it = self.leaders.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.ticket.job_id == ticket.job_id) {
                entry.value_ptr.waiters -|= 1;
                if (entry.value_ptr.waiters == 0) drop_ptr = entry.key_ptr.*;
                break;
            }
        }
        if (drop_ptr) |ptr| self.cancelLeader(ptr) else self.releaseIfEmpty();
    }

    /// Completes a tracked leader prefill job and releases coordinator storage when empty.
    pub fn finishLeader(self: *InflightPrefixTracker, leader_ptr: usize) void {
        const rec = self.leaders.fetchRemove(leader_ptr) orelse {
            self.releaseIfEmpty();
            return;
        };
        if (self.coordinator) |*c| {
            var notices: [64]inflight_mod.WaiterNotice = undefined;
            const artifact: inflight_mod.PrefillArtifact = .{
                .checkpoint_slot = rec.value.ticket.job_id,
                .model_rev_hash = rec.value.key.model_rev_hash,
                .token_prefix_hash = rec.value.key.token_prefix_hash,
                .prefix_len = rec.value.key.prefix_len,
                .kv_layout_tag = rec.value.key.kv_layout_tag,
            };
            _ = c.complete(rec.value.ticket, artifact, &notices) catch {
                _ = c.fail(rec.value.ticket, &notices) catch {};
            };
        }
        self.releaseIfEmpty();
    }

    /// Cancels a tracked leader prefill job on abort/failure and releases coordinator storage when empty.
    pub fn cancelLeader(self: *InflightPrefixTracker, leader_ptr: usize) void {
        const rec = self.leaders.fetchRemove(leader_ptr) orelse {
            self.releaseIfEmpty();
            return;
        };
        if (self.coordinator) |*c| {
            var notices: [64]inflight_mod.WaiterNotice = undefined;
            _ = c.fail(rec.value.ticket, &notices) catch {};
        }
        self.releaseIfEmpty();
    }

    /// Retires any tracked leader no longer actively filling so abandoned leaders never accumulate.
    pub fn sweepInactiveLeaders(self: *InflightPrefixTracker, active_filling: []const usize) void {
        if (self.leaders.count() == 0) {
            self.releaseIfEmpty();
            return;
        }
        var stale: [64]usize = undefined;
        while (true) {
            var n: usize = 0;
            var it = self.leaders.keyIterator();
            while (it.next()) |k| {
                if (std.mem.indexOfScalar(usize, active_filling, k.*) == null) {
                    stale[n] = k.*;
                    n += 1;
                    if (n == stale.len) break;
                }
            }
            if (n == 0) break;
            for (stale[0..n]) |ptr| self.finishLeader(ptr);
        }
    }

    /// Number of currently tracked in-flight prefix jobs.
    pub fn activeJobs(self: *const InflightPrefixTracker) usize {
        return if (self.coordinator) |*c| c.stats().active_jobs else 0;
    }

    /// Number of tracked leader records currently held.
    pub fn leaderCount(self: *const InflightPrefixTracker) usize {
        return self.leaders.count();
    }

    fn rollbackCreatedLeader(self: *InflightPrefixTracker, leader_ptr: usize, ticket: inflight_mod.LeaderTicket) void {
        _ = self.leaders.remove(leader_ptr);
        if (self.coordinator) |*c| _ = c.cancelLeader(ticket) catch {};
    }

    fn releaseIfEmpty(self: *InflightPrefixTracker) void {
        if (self.leaders.count() != 0) return;
        if (self.coordinator) |*c| {
            if (c.stats().active_jobs == 0) {
                c.deinit();
                self.coordinator = null;
                if (self.gpa) |gpa| {
                    self.leaders.deinit(gpa);
                    self.leaders = .empty;
                }
            }
        }
    }
};

/// Bridges partial_resume.planResume onto lanes.preempt.ResumeValidator using real saved provenance.
pub const PartialResumeAdapter = struct {
    /// Returns a stateless lanes.preempt.ResumeValidator backed by partial_resume.planResume.
    pub fn validator() lanes.preempt.ResumeValidator {
        return .{ .ctx = undefined, .validate = validateFn };
    }

    fn validateFn(
        _: *anyopaque,
        gpa: Allocator,
        provenance: lanes.preempt.CheckpointProvenance,
        prev_tokens: []const u32,
        new_tokens: []const u32,
        requested: lanes.stream.CheckpointMeta,
        utf8_boundaries: []const u32,
    ) anyerror!lanes.preempt.ResumeDecision {
        const committed_pos: u32 = @intCast(@min(provenance.committed_kv_len, prev_tokens.len));
        const saved_tag = combineLayoutAndTenant(provenance.kv_layout_tag, provenance.tenant_salt_hash);
        const req_tag = combineLayoutAndTenant(requested.kv_layout_tag, requested.tenant_salt_hash);
        const saved = [_]partial_mod.SavedCheckpoint{.{
            .token_pos = committed_pos,
            .checkpoint_slot = provenance.checkpoint_id,
            .model_rev_hash = provenance.weight_revision_hash,
            .kv_layout_tag = saved_tag,
            .reasoning_tag = provenance.reasoning_boundary_tag,
        }};
        const recurrent = [_]u32{committed_pos};
        const plan = try partial_mod.planResume(gpa, .{
            .previous_tokens = prev_tokens[0..committed_pos],
            .new_tokens = new_tokens,
            .saved_checkpoints = &saved,
            .recurrent_checkpoint_positions = if (provenance.recurrent_only) &recurrent else &.{},
            .utf8_boundaries = utf8_boundaries,
            .model_rev_hash = requested.weight_revision_hash,
            .kv_layout_tag = req_tag,
            .reasoning_tag = requested.reasoning_boundary_tag,
            .require_recurrent_checkpoint = provenance.recurrent_only,
            .require_utf8_boundary = utf8_boundaries.len > 0,
            .keep_final_token_for_logits = false,
        });
        const exact_restore = plan.fallback_reason == .none and
            plan.invalidated_tail == 0 and
            plan.recompute_tokens == 0 and
            plan.checkpoint_slot != null and
            plan.checkpoint_slot.? == provenance.checkpoint_id and
            plan.reuse_tokens == committed_pos and
            plan.reuse_tokens == new_tokens.len;
        return .{
            .reuse_tokens = plan.reuse_tokens,
            .recompute_tokens = plan.recompute_tokens,
            .checkpoint_slot = plan.checkpoint_slot,
            .invalidated_tail = plan.invalidated_tail > 0 or plan.fallback_reason != .none,
            .can_restore_swap = exact_restore,
        };
    }
};

/// One queued prefill candidate evaluated by the opt-in Shortest-Prefill-First picker.
pub const QueuedCandidate = struct {
    queue_index: usize,
    request_id: u64,
    prompt_tokens: u32,
    wait_ticks: u64,
};

/// Picks the next queue index using Shortest-Prefill-First with starvation-proof aging.
pub fn pickShortestPrefill(
    gpa: Allocator,
    cfg: spf_mod.Config,
    parallel_limit: usize,
    candidates: []const QueuedCandidate,
) ?usize {
    if (candidates.len == 0) return null;
    var eff = cfg;
    eff.parallel_limit = @max(@as(usize, 1), parallel_limit);
    eff.max_queued_and_running = @max(eff.max_queued_and_running, candidates.len);
    var sched = spf_mod.Scheduler.init(gpa, eff) catch return candidates[0].queue_index;
    defer sched.deinit();

    var max_wait: u64 = 0;
    for (candidates) |c| max_wait = @max(max_wait, c.wait_ticks);

    const order = gpa.alloc(usize, candidates.len) catch return candidates[0].queue_index;
    defer gpa.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    const SortCtx = struct {
        items: []const QueuedCandidate,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            const ca = ctx.items[a];
            const cb = ctx.items[b];
            if (ca.wait_ticks != cb.wait_ticks) return ca.wait_ticks > cb.wait_ticks;
            return ca.queue_index < cb.queue_index;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .items = candidates }, SortCtx.lessThan);

    var cur_tick: u64 = 0;
    for (order) |idx| {
        const c = candidates[idx];
        const arrival_tick = max_wait - c.wait_ticks;
        if (arrival_tick > cur_tick) {
            sched.advanceTick(arrival_tick - cur_tick) catch return candidates[0].queue_index;
            cur_tick = arrival_tick;
        }
        sched.enqueue(c.request_id, c.prompt_tokens) catch return candidates[0].queue_index;
    }
    if (max_wait > cur_tick) {
        sched.advanceTick(max_wait - cur_tick) catch return candidates[0].queue_index;
    }
    const decision = sched.dispatchNext() orelse return candidates[0].queue_index;
    for (candidates) |c| {
        if (c.request_id == decision.request_id) return c.queue_index;
    }
    return candidates[0].queue_index;
}
