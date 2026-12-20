//! Continuous multi-slot batching scheduler for Mistral 5 HIP TP2 server (decode barrier, slot pool, MTP routing).
const std = @import("std");
const engine_mod = @import("hip_engine.zig");
const hip_batch = @import("hip_batch.zig");
const hip_batch_mtp = @import("hip_batch_mtp.zig");
const hip_mtp = @import("hip_mtp.zig");
const auto_cont = @import("hip_auto_cont.zig");
const hip_batch_prefill = @import("hip_batch_prefill.zig");
const hip_prefix = @import("hip_prefix.zig");
const hip_metrics = @import("hip_metrics.zig");
const mtp_mod = @import("mtp.zig");
const sampling = @import("hip_sampling.zig");
const vision_mod = @import("vision.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

pub const AcquireResult = struct {
    slot: usize,
    reuse_kind: hip_prefix.ReuseKind = .none,
    reuse_len: usize = 0,
    reuse_mtp_valid: bool = false,
};

pub const PrefillJob = hip_batch_prefill.PrefillJob;
pub const DecodeStream = auto_cont.DecodeStream;
pub const RoundChunk = auto_cont.RoundChunk;

pub const PrefillTicket = struct {
    held_barrier: bool = false,
    allow_mtp: bool = false,
};

pub const DecodeTicket = struct {
    slot: usize,
    tok: u32,
    pos: u32,
    mtp_pos: u32,
    mtp_depth: u32 = 3,
    use_mtp: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,
    out_emitted: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0),
    out_count: usize = 0,
    out_proposed: usize = 0,
    out_accepted: usize = 0,
    mtp_invalidated: bool = false,
    err: ?anyerror = null,
    done: bool = false,
};

pub const SharedState = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.HipEngine,
    tk: *const tekken.Tekken,
    model_id: []const u8,
    vision_ep: ?vision_mod.SidecarEndpoint,
    gpu_mu: std.Io.Mutex = .init,
    slot_mu: std.Io.Mutex = .init,
    slot_cond: std.Io.Condition = .init,
    slot_busy: []bool,
    prefix: hip_prefix.PrefixPool,
    metrics: hip_metrics.ServerMetrics,
    batch_mu: std.Io.Mutex = .init,
    leader_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    prefill_done_cond: std.Io.Condition = .init,
    batch_active: bool = false,
    batch_stop: bool = false,
    batch_thread: ?std.Thread = null,
    arriving_reqs: usize = 0,
    pending_prefills: usize = 0,
    in_flight_prefills: usize = 0,
    active_decoders: usize = 0,
    last_single_mtp_slot: ?usize = null,
    post_err: ?anyerror = null,
    decode_q: [engine_mod.max_decode_batch]*DecodeTicket = undefined,
    decode_len: usize = 0,
    auto_streams: [engine_mod.max_decode_batch]*DecodeStream = undefined,
    auto_len: usize = 0,
    prefill_q: [engine_mod.max_decode_batch]*PrefillJob = undefined,
    prefill_len: usize = 0,

    pub fn init(
        a: Allocator, io: std.Io, eng: *engine_mod.HipEngine, tk: *const tekken.Tekken,
        num_slots: u32, model_id: []const u8, vision_ep: ?vision_mod.SidecarEndpoint,
    ) !SharedState {
        const busy = try a.alloc(bool, num_slots);
        errdefer a.free(busy);
        @memset(busy, false);
        const prefix = try hip_prefix.PrefixPool.init(a, num_slots);
        var kv_cap: u64 = 0;
        for (0..num_slots) |i| kv_cap += eng.ranks[0].slots[i].slot_hot_tokens;
        return .{
            .a = a, .io = io, .eng = eng, .tk = tk, .model_id = model_id, .vision_ep = vision_ep,
            .slot_busy = busy, .prefix = prefix, .metrics = hip_metrics.ServerMetrics.init(kv_cap),
        };
    }

    pub fn deinit(self: *SharedState) void {
        self.batch_mu.lockUncancelable(self.io);
        self.batch_stop = true;
        const th = self.batch_thread; self.batch_thread = null;
        self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
        if (th) |t| t.join();
        self.prefix.deinit(); self.a.free(self.slot_busy);
    }

    pub fn pickBestSlot(busy: []const bool, hot: []const u32, max_seq: []const u32, has_prefix: ?[]const bool, want_hot: u32, min_max: u32) ?usize {
        return pickBestSlotForDepth(busy, hot, max_seq, has_prefix, null, want_hot, min_max, 0);
    }

    fn pickSlotRange(
        busy: []const bool, hot: []const u32, max_seq: []const u32, has_prefix: ?[]const bool,
        mtp_depths: ?[]const u8, start: usize, end: usize, want_hot: u32, min_max: u32, want_depth: u8, smallest_hot: bool,
    ) ?usize {
        var best: ?usize = null;
        var best_hot: u32 = if (smallest_hot) std.math.maxInt(u32) else 0;
        var best_warm = true;
        for (start..end) |i| {
            if (busy[i] or max_seq[i] < min_max) continue;
            if (smallest_hot and hot[i] < want_hot) continue;
            if (mtp_depths) |md| if (want_depth > 3 and md[i] < want_depth) continue;
            const warm = if (has_prefix) |hp| hp[i] else false;
            const better = if (best == null) true else if (hot[i] != best_hot)
                (if (smallest_hot) hot[i] < best_hot else hot[i] > best_hot)
            else if (warm != best_warm) !warm else i > best.?;
            if (better) { best = i; best_hot = hot[i]; best_warm = warm; }
        }
        return best;
    }

    pub fn pickBestSlotForDepth(
        busy: []const bool, hot: []const u32, max_seq: []const u32, has_prefix: ?[]const bool,
        mtp_depths: ?[]const u8, want_hot: u32, min_max: u32, want_depth: u8,
    ) ?usize {
        const mtp_lim = @min(busy.len, 8);
        const prefer_deep = (mtp_depths != null and want_depth > 3);
        inline for (.{ true, false }) |smallest_hot| {
            if (prefer_deep) {
                if (pickSlotRange(busy, hot, max_seq, has_prefix, mtp_depths, 0, mtp_lim, want_hot, min_max, want_depth, smallest_hot)) |i| return i;
            }
            if (pickSlotRange(busy, hot, max_seq, has_prefix, null, 0, mtp_lim, want_hot, min_max, 0, smallest_hot)) |i| return i;
            if (pickSlotRange(busy, hot, max_seq, has_prefix, null, mtp_lim, busy.len, want_hot, min_max, 0, smallest_hot)) |i| return i;
        }
        return null;
    }

    pub fn acquireSlot(self: *SharedState, want_hot: u32, min_max: u32, in_ids: []const u32, allow_prefix: bool) AcquireResult {
        self.slot_mu.lockUncancelable(self.io);
        defer self.slot_mu.unlock(self.io);
        const n = self.slot_busy.len;
        var hot: [engine_mod.max_decode_batch]u32 = undefined; var mseq: [engine_mod.max_decode_batch]u32 = undefined;
        var mdepth: [engine_mod.max_decode_batch]u8 = undefined; var has_pref: [engine_mod.max_decode_batch]bool = undefined;
        for (0..n) |i| {
            hot[i] = self.eng.ranks[0].slots[i].slot_hot_tokens;
            mseq[i] = self.eng.ranks[0].slots[i].slot_max_seq;
            mdepth[i] = self.eng.ranks[0].slots[i].mtp_max_depth;
        }
        const want_depth: u8 = if (self.eng.mtp_enabled) @intCast(@min(@max(self.eng.policy.mtp_depth, self.eng.policy.mtp_batch_depth), 7)) else 0;
        var waited = false;
        while (true) {
            if (allow_prefix and in_ids.len >= 16) {
                var best_s: ?usize = null; var best_m: hip_prefix.PrefixMatch = .{}; var best_mtp = false;
                for (0..n) |i| {
                    if (self.slot_busy[i] or mseq[i] < min_max) continue;
                    const m = self.prefix.matchSlot(i, in_ids);
                    if (m.kind == .none or m.prefix_len > hot[i]) continue;
                    const sp = &self.prefix.slots[i];
                    const mtp_ok = if (m.kind == .live_end) sp.end_mtp_valid else sp.prefill_mtp_valid;
                    if (self.eng.mtp_enabled and i < hip_batch_mtp.max_mtp_batch and !mtp_ok) continue;
                    const better = if (best_s == null) true else if (m.prefix_len != best_m.prefix_len) m.prefix_len > best_m.prefix_len else hot[i] > hot[best_s.?];
                    if (better) { best_s = i; best_m = m; best_mtp = mtp_ok; }
                }
                if (best_s) |i| {
                    self.slot_busy[i] = true; if (waited) self.metrics.decWaiting();
                    return .{ .slot = i, .reuse_kind = best_m.kind, .reuse_len = best_m.prefix_len, .reuse_mtp_valid = best_mtp };
                }
            }
            for (0..n) |i| {
                const sp = &self.prefix.slots[i];
                has_pref[i] = !self.slot_busy[i] and (sp.end_tokens.len > 0 or sp.prefill_tokens.len > 0);
            }
            if (pickBestSlotForDepth(self.slot_busy, hot[0..n], mseq[0..n], has_pref[0..n], mdepth[0..n], want_hot, min_max, want_depth)) |i| {
                self.slot_busy[i] = true; if (waited) self.metrics.decWaiting();
                return .{ .slot = i };
            }
            if (!waited) { self.metrics.incWaiting(); waited = true; }
            self.slot_cond.waitUncancelable(self.io, &self.slot_mu);
        }
    }

    pub fn releaseSlot(self: *SharedState, slot: usize) void {
        self.slot_mu.lockUncancelable(self.io);
        self.slot_busy[slot] = false;
        self.slot_mu.unlock(self.io);
        self.slot_cond.broadcast(self.io);
    }

    pub fn activeDecoders(self: *SharedState) usize {
        self.batch_mu.lockUncancelable(self.io);
        defer self.batch_mu.unlock(self.io);
        return self.active_decoders;
    }

    pub fn beginRequestArrival(self: *SharedState) void {
        self.batch_mu.lockUncancelable(self.io);
        self.arriving_reqs += 1;
        self.batch_mu.unlock(self.io);
    }

    pub fn endRequestArrival(self: *SharedState) void {
        self.batch_mu.lockUncancelable(self.io);
        self.arriving_reqs -|= 1;
        if (self.arriving_reqs == 0 and self.prefill_len > 0) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    fn hasBatchWork(self: *const SharedState) bool {
        if (self.prefill_len > 0) return true;
        if (self.pending_prefills > 0) return false;
        var ready_auto: usize = 0;
        for (self.auto_streams[0..self.auto_len]) |s| {
            if (s.cancelled.load(.acquire) != 0 or !s.isRingFull()) ready_auto += 1;
        }
        if (self.auto_len > 0 and self.auto_len == self.active_decoders and self.decode_len == 0) return ready_auto > 0;
        return self.decode_len > 0 and self.decode_len + self.auto_len >= self.active_decoders;
    }

    fn ensureBatchThreadLocked(self: *SharedState) !void {
        if (self.batch_thread == null) {
            self.batch_thread = try std.Thread.spawn(.{}, batchLoop, .{self});
        }
    }

    pub fn beginPrefill(self: *SharedState, hold_barrier: bool) PrefillTicket {
        self.batch_mu.lockUncancelable(self.io);
        defer self.batch_mu.unlock(self.io);
        self.in_flight_prefills += 1;
        const hold = hold_barrier;
        if (hold) self.pending_prefills += 1;
        return .{
            .held_barrier = hold,
            .allow_mtp = (self.active_decoders + self.in_flight_prefills) <= hip_batch_mtp.max_mtp_batch,
        };
    }

    /// Submits a fresh hot prompt for coalesced batched prefill on the GPU leader thread.
    pub fn runBatchedPrefill(self: *SharedState, job: *PrefillJob, finish_arrival: bool) !void {
        self.batch_mu.lockUncancelable(self.io);
        if (finish_arrival) self.arriving_reqs -|= 1;
        self.ensureBatchThreadLocked() catch |err| {
            self.batch_mu.unlock(self.io);
            return err;
        };
        job.done = false;
        job.err = null;
        self.prefill_q[self.prefill_len] = job;
        self.prefill_len += 1;
        self.leader_cond.signal(self.io);
        while (!job.done) self.prefill_done_cond.waitUncancelable(self.io, &self.batch_mu);
        self.batch_mu.unlock(self.io);
        if (job.err) |e| return e;
    }

    /// Atomically transitions from prefill into steady-state auto-continue decode (0 HTTP-worker round-trips!).
    pub fn enterDecodeStream(self: *SharedState, held_barrier: bool, stream: *DecodeStream) !void {
        self.batch_mu.lockUncancelable(self.io);
        self.in_flight_prefills -|= 1;
        if (held_barrier) self.pending_prefills -|= 1;
        self.ensureBatchThreadLocked() catch |err| {
            if (self.hasBatchWork()) self.leader_cond.signal(self.io);
            self.batch_mu.unlock(self.io);
            return err;
        };
        stream.active = true;
        stream.err = null;
        stream.cancelled.store(0, .monotonic);
        stream.finished.store(0, .monotonic);
        self.auto_streams[self.auto_len] = stream;
        self.auto_len += 1;
        self.active_decoders += 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    /// Pops the next completed round from an auto-continue stream (lock-free fast path, blocks only when empty).
    pub fn popDecodeStream(self: *SharedState, stream: *DecodeStream) !?RoundChunk {
        const was_full = stream.isRingFull();
        if (stream.popChunk()) |chunk| {
            if (was_full) { self.batch_mu.lockUncancelable(self.io); self.leader_cond.signal(self.io); self.batch_mu.unlock(self.io); }
            return chunk;
        }
        self.batch_mu.lockUncancelable(self.io);
        while (true) {
            const full = stream.isRingFull();
            if (stream.popChunk()) |chunk| {
                if (full) self.leader_cond.signal(self.io);
                self.batch_mu.unlock(self.io);
                return chunk;
            }
            if (stream.finished.load(.acquire) != 0) {
                if (stream.popChunk()) |chunk| { self.batch_mu.unlock(self.io); return chunk; }
                const err = stream.err;
                self.batch_mu.unlock(self.io);
                if (err) |e| return e;
                return null;
            }
            self.done_cond.waitUncancelable(self.io, &self.batch_mu);
        }
    }

    /// Cancels an auto-continue stream (e.g. client disconnect) and waits until batchLoop no longer references it.
    pub fn cancelDecodeStream(self: *SharedState, stream: *DecodeStream) void {
        stream.cancelled.store(1, .release);
        self.batch_mu.lockUncancelable(self.io);
        if (stream.active and !self.batch_active) {
            self.removeAutoStreamLocked(stream);
            stream.finished.store(1, .release);
            if (self.hasBatchWork()) self.leader_cond.signal(self.io);
            self.batch_mu.unlock(self.io);
            return;
        }
        if (stream.active or stream.finished.load(.acquire) == 0) {
            self.leader_cond.signal(self.io);
            while (stream.active or stream.finished.load(.acquire) == 0) self.done_cond.waitUncancelable(self.io, &self.batch_mu);
        }
        self.batch_mu.unlock(self.io);
    }

    pub fn removeAutoStreamLocked(self: *SharedState, target: *DecodeStream) void {
        var i: usize = 0;
        while (i < self.auto_len) : (i += 1) {
            if (self.auto_streams[i] == target) {
                self.auto_len -= 1;
                for (i..self.auto_len) |j| self.auto_streams[j] = self.auto_streams[j + 1];
                target.active = false;
                self.active_decoders -|= 1;
                return;
            }
        }
    }

    /// Atomically transitions from prefill into active decode and enqueues ticket #0 (0 barrier stall!).
    pub fn enterDecodeAndSubmit(self: *SharedState, held_barrier: bool, ticket: *DecodeTicket) !void {
        self.batch_mu.lockUncancelable(self.io);
        self.in_flight_prefills -|= 1;
        if (held_barrier) self.pending_prefills -|= 1;
        self.ensureBatchThreadLocked() catch |err| {
            if (self.hasBatchWork()) self.leader_cond.signal(self.io);
            self.batch_mu.unlock(self.io);
            return err;
        };
        self.active_decoders += 1;
        ticket.done = false;
        ticket.err = null;
        self.decode_q[self.decode_len] = ticket;
        self.decode_len += 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    pub fn endPrefillEnterDecode(self: *SharedState, held_barrier: bool) void {
        self.batch_mu.lockUncancelable(self.io);
        self.in_flight_prefills -|= 1;
        if (held_barrier) self.pending_prefills -|= 1;
        self.active_decoders += 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    pub fn abortPrefill(self: *SharedState, held_barrier: bool) void {
        self.batch_mu.lockUncancelable(self.io);
        self.in_flight_prefills -|= 1;
        if (held_barrier) self.pending_prefills -|= 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    pub fn leaveDecode(self: *SharedState) void {
        self.batch_mu.lockUncancelable(self.io);
        self.active_decoders -|= 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    pub fn invalidateSingleMtpCache(self: *SharedState) void {
        self.last_single_mtp_slot = null;
    }

    /// Enqueues a decode ticket onto the dedicated GPU batch worker without blocking (enables SSE overlap).
    pub fn submitDecode(self: *SharedState, ticket: *DecodeTicket) !void {
        self.batch_mu.lockUncancelable(self.io);
        self.ensureBatchThreadLocked() catch |err| {
            self.batch_mu.unlock(self.io);
            return err;
        };
        ticket.done = false;
        ticket.err = null;
        self.decode_q[self.decode_len] = ticket;
        self.decode_len += 1;
        if (self.hasBatchWork()) self.leader_cond.signal(self.io);
        self.batch_mu.unlock(self.io);
    }

    pub fn waitDecode(self: *SharedState, ticket: *DecodeTicket) !void {
        self.batch_mu.lockUncancelable(self.io);
        while (!ticket.done) self.done_cond.waitUncancelable(self.io, &self.batch_mu);
        self.batch_mu.unlock(self.io);
        if (ticket.err) |e| return e;
    }

    pub fn stepDecode(self: *SharedState, ticket: *DecodeTicket) !void { try self.submitDecode(ticket); return self.waitDecode(ticket); }

    /// Canonicalizes batch order by ascending slot index so pointer-table sig caches hit 100% across thread jitter.
    pub fn sortDecodeBatchBySlot(batch: []*DecodeTicket) void {
        var i: usize = 1;
        while (i < batch.len) : (i += 1) {
            const key = batch[i]; var j = i;
            while (j > 0 and batch[j - 1].slot > key.slot) : (j -= 1) batch[j] = batch[j - 1];
            batch[j] = key;
        }
    }

    fn batchLoop(self: *SharedState) void {
        while (true) {
            self.batch_mu.lockUncancelable(self.io);
            while (!self.batch_stop and !self.hasBatchWork()) self.leader_cond.waitUncancelable(self.io, &self.batch_mu);
            if (self.batch_stop and self.decode_len == 0 and self.auto_len == 0 and self.prefill_len == 0) {
                self.batch_mu.unlock(self.io);
                return;
            }
            if (self.prefill_len > 0) {
                var spins: usize = 0;
                while (spins < 20 and !self.batch_stop and self.active_decoders == 0 and self.arriving_reqs > 0 and self.prefill_len < hip_batch_prefill.max_prefill_batch) : (spins += 1) {
                    self.batch_mu.unlock(self.io);
                    std.Io.sleep(self.io, .fromMicroseconds(100), .awake) catch {};
                    self.batch_mu.lockUncancelable(self.io);
                }
                const max_r: usize = if (self.active_decoders > 0) @min(self.eng.prefill_chunk_cap, 2048) else self.eng.prefill_chunk_cap;
                const max_single: usize = @min(max_r, self.eng.cfg.dsa.topk);
                var lens: [engine_mod.max_decode_batch]usize = undefined;
                for (0..self.prefill_len) |i| lens[i] = self.prefill_q[i].token_ids.len;
                const plan = hip_batch_prefill.buildBatchPlan(lens[0..self.prefill_len], max_r, max_single);
                const k: usize = if (plan.count > 0) plan.count else 1;
                var pjobs: [hip_batch_prefill.max_prefill_batch]*PrefillJob = undefined;
                for (0..k) |i| pjobs[i] = self.prefill_q[i];
                const rem = self.prefill_len - k;
                for (0..rem) |i| self.prefill_q[i] = self.prefill_q[i + k];
                self.prefill_len = rem;
                self.batch_mu.unlock(self.io);

                self.gpu_mu.lockUncancelable(self.io);
                self.invalidateSingleMtpCache();
                self.executePrefillBatch(pjobs[0..k], plan.total_rows);
                self.gpu_mu.unlock(self.io);

                self.batch_mu.lockUncancelable(self.io);
                for (0..k) |i| pjobs[i].done = true;
                self.prefill_done_cond.broadcast(self.io);
                self.batch_mu.unlock(self.io);
                continue;
            }
            if (self.auto_len > 0 and self.decode_len == 0) {
                self.batch_active = true;
                self.batch_mu.unlock(self.io);
                auto_cont.runAutoContinueLoop(self);
                if (self.in_flight_prefills > 0) std.Thread.yield() catch {};
                continue;
            }
            self.batch_active = true;
            self.batch_mu.unlock(self.io);

            self.gpu_mu.lockUncancelable(self.io);
            var batch: [engine_mod.max_decode_batch]*DecodeTicket = undefined;
            self.batch_mu.lockUncancelable(self.io);
            const n = self.decode_len;
            for (0..n) |i| batch[i] = self.decode_q[i];
            self.decode_len = 0;
            self.batch_mu.unlock(self.io);

            if (n > 1) sortDecodeBatchBySlot(batch[0..n]);
            const published = if (n > 0) self.executeBatch(batch[0..n]) else false;
            self.gpu_mu.unlock(self.io);
            if (!published) self.publishBatchDone(batch[0..n]);
            if (self.in_flight_prefills > 0) std.Thread.yield() catch {};
        }
    }

    fn publishBatchDone(self: *SharedState, batch: []*DecodeTicket) void {
        self.batch_mu.lockUncancelable(self.io);
        for (batch) |t| t.done = true;
        self.batch_active = false;
        self.done_cond.broadcast(self.io);
        self.batch_mu.unlock(self.io);
    }

    fn executePrefillBatch(self: *SharedState, jobs: []*PrefillJob, total_rows: usize) void {
        if (jobs.len >= 2 and hip_batch_prefill.canUseBatchPrefill(self.eng, jobs, total_rows)) {
            hip_batch_prefill.forwardBatchPrefill(self.eng, jobs) catch |err| {
                for (jobs) |j| j.err = err;
            };
            return;
        }
        for (jobs) |j| {
            self.eng.resetSlot(j.slot) catch |err| { j.err = err; continue; };
            const mtp_next: ?[]const u32 = if (j.prefill_mtp and j.token_ids.len > 1) j.token_ids[1..] else null;
            j.out_tok = self.eng.forwardPrefillChunk(
                j.slot, j.token_ids, 0, null, null, mtp_next, true, j.temperature, j.top_k, j.top_p, j.min_p, j.rng,
            ) catch |err| { j.err = err; continue; };
        }
    }

    fn executeBatch(self: *SharedState, batch: []*DecodeTicket) bool {
        if (self.post_err) |pe| { self.post_err = null; for (batch) |t| t.err = pe; return false; }
        if (batch.len == 1 and batch[0].use_mtp and batch[0].slot < hip_batch_mtp.max_mtp_batch) {
            const t = batch[0]; const slot = t.slot;
            if (self.last_single_mtp_slot != slot) {
                for (self.eng.ranks) |*rk| if (rk.slots[slot].mtp_last_norm != 0) {
                    self.eng.hip.setDevice(rk.device_id) catch {};
                    self.eng.hip.dtodAsync(rk.norm_buf, rk.slots[slot].mtp_last_norm, self.eng.cfg.dim * 2, rk.stream) catch {};
                };
            }
            const max_d: usize = @max(@as(usize, self.eng.ranks[0].slots[slot].mtp_max_depth), 1);
            const depth: usize = @min(@max(@as(usize, t.mtp_depth), 1), max_d);
            const st = hip_mtp.runSingleMtpVerify(self.eng, slot, t.tok, t.pos, t.mtp_pos, depth, t.temperature, t.top_k, t.top_p, t.min_p, t.rng) catch |err| {
                self.last_single_mtp_slot = null; t.err = err; return false;
            };
            self.last_single_mtp_slot = slot;
            t.out_emitted = st.outcome.emitted; t.out_count = st.outcome.emitted_count;
            t.out_proposed = if (st.outcome.proposed_drafts > 0) st.outcome.proposed_drafts else depth;
            t.out_accepted = st.outcome.accepted_drafts;
            self.publishBatchDone(batch);
            hip_mtp.finishSingleMtpPost(self.eng, &st) catch |err| { self.last_single_mtp_slot = null; self.post_err = err; };
            return true;
        }
        self.last_single_mtp_slot = null;
        if (batch.len >= 2 and batch.len <= hip_batch_mtp.max_mtp_batch and self.eng.policy.mtp_depth >= 1) {
            var all_mtp = true;
            var mitems: [hip_batch_mtp.max_mtp_batch]hip_batch_mtp.BatchMtpItem = undefined;
            for (batch, 0..) |t, i| {
                if (!t.use_mtp) { all_mtp = false; break; }
                mitems[i] = .{ .slot = t.slot, .tok = t.tok, .pos = t.pos, .mtp_pos = t.mtp_pos, .temperature = t.temperature, .top_k = t.top_k, .top_p = t.top_p, .min_p = t.min_p, .rng = t.rng };
            }
            if (all_mtp and hip_batch_mtp.canRunBatchMtp(self.eng, mitems[0..batch.len])) {
                var mres: [hip_batch_mtp.max_mtp_batch]mtp_mod.VerifyResult = undefined;
                const post = hip_batch_mtp.forwardBatchMtp3Verify(self.eng, mitems[0..batch.len], mres[0..batch.len]) catch |err| {
                    for (batch) |t| t.err = err; return false;
                };
                for (batch, 0..) |t, i| { t.out_emitted = mres[i].emitted; t.out_count = mres[i].emitted_count; t.out_proposed = post.depth; t.out_accepted = mres[i].accepted_drafts; }
                self.publishBatchDone(batch);
                hip_batch_mtp.finishBatchMtp3Post(self.eng, &post) catch |err| { self.post_err = err; };
                return true;
            }
        }
        var items: [engine_mod.max_decode_batch]hip_batch.BatchItem = undefined;
        var out_toks: [engine_mod.max_decode_batch]u32 = undefined;
        for (batch, 0..) |t, i| items[i] = .{ .slot = t.slot, .token_id = t.tok, .pos = t.pos, .temperature = t.temperature, .top_k = t.top_k, .top_p = t.top_p, .min_p = t.min_p, .rng = t.rng };
        self.eng.forwardBatchDecode(items[0..batch.len], out_toks[0..batch.len]) catch |err| { for (batch) |t| t.err = err; return false; };
        for (batch, 0..) |t, i| { t.out_emitted[0] = out_toks[i]; t.out_count = 1; t.mtp_invalidated = true; }
        return false;
    }
};
