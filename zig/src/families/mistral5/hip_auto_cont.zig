//! Wave 46A: Per-slot lock-free SPSC token ring and steady-state auto-continue state for `hip_sched.zig`.
const std = @import("std");
const mtp_mod = @import("mtp.zig");
const hip_mtp = @import("hip_mtp.zig");
const hip_batch = @import("hip_batch.zig");
const hip_mtp_adapt = @import("hip_mtp_adapt.zig");
const hip_batch_mtp = @import("hip_batch_mtp.zig");

pub const ring_cap: usize = 64;
comptime {
    if ((ring_cap & (ring_cap - 1)) != 0) @compileError("ring_cap must be power of two");
}

pub const RoundChunk = struct {
    in_tok: u32 = 0,
    emitted: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0),
    count: u8 = 0,
    proposed: u8 = 0,
    accepted: u8 = 0,
    mtp_invalidated: bool = false,
};

pub const StepParams = struct {
    depth: u32,
    use_mtp: bool,
};

pub const DecodeStream = struct {
    slot: usize,
    slot_cap: u32,
    slot_hot: u32,
    max_tokens: u32,
    eos_tok: u32,
    max_mdepth: u32,
    gpu_ee: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,

    // Scheduler-owned live decode state (mutated only by batchLoop while active).
    tok: u32,
    pos: u32,
    mtp_pos: u32,
    step: u32,
    mtp_valid: bool,
    mtp_ctrl: hip_mtp_adapt.AdaptiveMtpController,

    // SPSC ring: producer = batchLoop (`head`), consumer = HTTP/SSE worker (`tail`).
    ring: [ring_cap]RoundChunk = undefined,
    head: std.atomic.Value(u32) = .init(0),
    tail: std.atomic.Value(u32) = .init(0),

    cancelled: std.atomic.Value(u8) = .init(0),
    finished: std.atomic.Value(u8) = .init(0),
    err: ?anyerror = null,
    active: bool = false,

    pub fn isRingFull(self: *const DecodeStream) bool {
        const h = self.head.load(.monotonic);
        const t = self.tail.load(.acquire);
        return (h -% t) >= ring_cap;
    }

    pub fn pushChunk(self: *DecodeStream, chunk: RoundChunk) bool {
        const h = self.head.load(.monotonic);
        const t = self.tail.load(.acquire);
        if ((h -% t) >= ring_cap) return false;
        self.ring[h & (ring_cap - 1)] = chunk;
        self.head.store(h +% 1, .release);
        return true;
    }

    pub fn popChunk(self: *DecodeStream) ?RoundChunk {
        const t = self.tail.load(.monotonic);
        const h = self.head.load(.acquire);
        if (t == h) return null;
        const chunk = self.ring[t & (ring_cap - 1)];
        self.tail.store(t +% 1, .release);
        return chunk;
    }

    pub fn nextStepParams(self: *const DecodeStream) StepParams {
        const rem_cap: u32 = if (self.pos + 2 < self.slot_cap) self.slot_cap - self.pos - 2 else 0;
        const max_cap: u32 = @min(self.max_mdepth, rem_cap);
        const cur_depth: u32 = if (self.gpu_ee and self.pos + max_cap + 1 <= self.slot_hot and self.mtp_pos + max_cap <= self.slot_hot)
            max_cap
        else
            self.mtp_ctrl.nextDepth(max_cap);
        return .{
            .depth = cur_depth,
            .use_mtp = self.mtp_valid and cur_depth >= 1 and self.pos + cur_depth + 1 < self.slot_cap,
        };
    }

    /// Pushes one round's output into the ring, advances pos/step/tok, and returns true iff stream reached stop.
    pub fn recordRoundAndAdvance(
        self: *DecodeStream,
        emitted: [mtp_mod.max_mtp_depth + 1]u32,
        count: usize,
        proposed: usize,
        accepted: usize,
        mtp_invalidated: bool,
    ) bool {
        const chunk: RoundChunk = .{
            .in_tok = self.tok,
            .emitted = emitted,
            .count = @intCast(count),
            .proposed = @intCast(proposed),
            .accepted = @intCast(accepted),
            .mtp_invalidated = mtp_invalidated,
        };
        _ = self.pushChunk(chunk);
        if (proposed > 0) self.mtp_ctrl.observe(proposed, accepted, null);
        if (mtp_invalidated) self.mtp_valid = false;
        self.mtp_pos += @intCast(count);
        var hit_stop = (count == 0);
        for (0..count) |ei| {
            const et = emitted[ei];
            self.pos += 1;
            if (et == self.eos_tok) {
                hit_stop = true;
                break;
            }
            self.step += 1;
            if (self.step >= self.max_tokens or self.pos + 1 >= self.slot_cap) {
                hit_stop = true;
                break;
            }
        }
        if (!hit_stop) self.tok = emitted[count - 1];
        return hit_stop or self.cancelled.load(.acquire) != 0;
    }

    pub fn toBatchMtpItem(self: *const DecodeStream) hip_batch_mtp.BatchMtpItem {
        return .{
            .slot = self.slot,
            .tok = self.tok,
            .pos = self.pos,
            .mtp_pos = self.mtp_pos,
            .temperature = self.temperature,
            .top_k = self.top_k,
            .top_p = self.top_p,
            .min_p = self.min_p,
            .rng = self.rng,
        };
    }
};

/// Canonicalizes stream slice order by ascending slot index for 100% BatchMTP pointer-table sig cache hits.
pub fn sortStreamsBySlot(streams: []*DecodeStream) void {
    var i: usize = 1;
    while (i < streams.len) : (i += 1) {
        const key = streams[i];
        var j = i;
        while (j > 0 and streams[j - 1].slot > key.slot) : (j -= 1) streams[j] = streams[j - 1];
        streams[j] = key;
    }
}

/// Returns true iff batchLoop should immediately yield the auto-continue loop for prefill priority (W38B guard).
pub fn shouldYieldAutoContinue(
    batch_stop: bool,
    prefill_len: usize,
    pending_prefills: usize,
    in_flight_prefills: usize,
    decode_len: usize,
) bool {
    return batch_stop or prefill_len > 0 or pending_prefills > 0 or in_flight_prefills > 0 or decode_len > 0;
}

pub fn flushDeferredPosts(sched: anytype, ps: *?hip_mtp.SingleMtpPostState, pb: *?hip_batch_mtp.BatchMtpPostState) void {
    if (ps.*) |st| {
        ps.* = null;
        hip_mtp.finishSingleMtpPost(sched.eng, &st) catch |err| { sched.last_single_mtp_slot = null; sched.post_err = err; };
    }
    if (pb.*) |post| {
        pb.* = null;
        hip_batch_mtp.finishBatchMtp3Post(sched.eng, &post) catch |err| { sched.post_err = err; };
    }
}

/// Steady-state GPU decode loop: runs active slots back-to-back with 0 worker wakeups and 1 graph/rd on B=1.
pub fn runAutoContinueLoop(sched: anytype) void {
    const max_b = @import("hip_engine.zig").max_decode_batch;
    sched.gpu_mu.lockUncancelable(sched.io);
    var pending_single: ?hip_mtp.SingleMtpPostState = null;
    var pending_batch: ?hip_batch_mtp.BatchMtpPostState = null;
    defer {
        flushDeferredPosts(sched, &pending_single, &pending_batch);
        sched.gpu_mu.unlock(sched.io);
    }
    var rounds_ran: usize = 0;
    while (true) {
        var batch: [max_b]*DecodeStream = undefined;
        var n: usize = 0;
        sched.batch_mu.lockUncancelable(sched.io);
        var reaped = false;
        var ri: usize = 0;
        while (ri < sched.auto_len) {
            const s = sched.auto_streams[ri];
            if (s.cancelled.load(.acquire) != 0) {
                sched.removeAutoStreamLocked(s);
                s.finished.store(1, .release);
                reaped = true;
            } else ri += 1;
        }
        if (reaped) sched.done_cond.broadcast(sched.io);
        const pf_wait = if (rounds_ran > 0) sched.in_flight_prefills else 0;
        if (shouldYieldAutoContinue(sched.batch_stop, sched.prefill_len, sched.pending_prefills, pf_wait, sched.decode_len) or sched.auto_len == 0) {
            sched.batch_active = false;
            sched.batch_mu.unlock(sched.io);
            return;
        }
        for (sched.auto_streams[0..sched.auto_len]) |s| {
            if (!s.isRingFull()) { batch[n] = s; n += 1; }
        }
        if (n == 0) {
            sched.batch_active = false;
            sched.batch_mu.unlock(sched.io);
            return;
        }
        sched.batch_mu.unlock(sched.io);
        if (n > 1) sortStreamsBySlot(batch[0..n]);

        var stopped: [max_b]bool = @splat(false);
        executeAutoRound(sched, batch[0..n], &pending_single, &pending_batch, stopped[0..n]);
        rounds_ran += 1;
        var any_stopped = false;
        for (stopped[0..n]) |st| if (st) { any_stopped = true; break; };
        if (any_stopped) flushDeferredPosts(sched, &pending_single, &pending_batch);

        sched.batch_mu.lockUncancelable(sched.io);
        for (batch[0..n], 0..) |s, i| {
            if (stopped[i]) { sched.removeAutoStreamLocked(s); s.finished.store(1, .release); }
        }
        sched.done_cond.broadcast(sched.io);
        if (shouldYieldAutoContinue(sched.batch_stop, sched.prefill_len, sched.pending_prefills, sched.in_flight_prefills, sched.decode_len) or sched.auto_len == 0) {
            sched.batch_active = false;
            sched.batch_mu.unlock(sched.io);
            return;
        }
        sched.batch_mu.unlock(sched.io);
    }
}

fn executeAutoRound(sched: anytype, batch: []*DecodeStream, ps: *?hip_mtp.SingleMtpPostState, pb: *?hip_batch_mtp.BatchMtpPostState, stopped: []bool) void {
    if (sched.post_err) |pe| {
        sched.post_err = null;
        for (batch, 0..) |s, i| { s.err = pe; stopped[i] = true; }
        return;
    }
    if (batch.len == 1) {
        const s = batch[0];
        const sp = s.nextStepParams();
        if (sp.use_mtp and s.slot < hip_batch_mtp.max_mtp_batch) {
            const max_d: usize = @max(@as(usize, sched.eng.ranks[0].slots[s.slot].mtp_max_depth), 1);
            const depth: usize = @min(@max(@as(usize, sp.depth), 1), max_d);
            if (pb.* != null) flushDeferredPosts(sched, ps, pb);
            const can_fuse = if (ps.*) |*prev| (prev.slot == s.slot and hip_mtp.canUseSinglePostFusedVerify(sched.eng, prev, s.pos, s.mtp_pos, depth, s.temperature > 0.0)) else false;
            const st = if (can_fuse) blk: {
                const prev = ps.*.?;
                ps.* = null;
                break :blk hip_mtp.runSingleMtpPostFusedVerify(sched.eng, &prev, s.tok, s.pos, s.mtp_pos, depth, s.temperature, s.top_k, s.top_p, s.min_p, s.rng) catch |err| {
                    sched.last_single_mtp_slot = null; s.err = err; stopped[0] = true; return;
                };
            } else blk: {
                if (ps.* != null) flushDeferredPosts(sched, ps, pb);
                if (sched.last_single_mtp_slot != s.slot) {
                    for (sched.eng.ranks) |*rk| {
                        if (rk.slots[s.slot].mtp_last_norm != 0) {
                            sched.eng.hip.setDevice(rk.device_id) catch {};
                            sched.eng.hip.dtodAsync(rk.norm_buf, rk.slots[s.slot].mtp_last_norm, sched.eng.cfg.dim * 2, rk.stream) catch {};
                        }
                    }
                }
                break :blk hip_mtp.runSingleMtpVerify(sched.eng, s.slot, s.tok, s.pos, s.mtp_pos, depth, s.temperature, s.top_k, s.top_p, s.min_p, s.rng) catch |err| {
                    sched.last_single_mtp_slot = null; s.err = err; stopped[0] = true; return;
                };
            };
            sched.last_single_mtp_slot = s.slot;
            ps.* = st;
            const prop = if (st.outcome.proposed_drafts > 0) st.outcome.proposed_drafts else depth;
            stopped[0] = s.recordRoundAndAdvance(st.outcome.emitted, st.outcome.emitted_count, prop, st.outcome.accepted_drafts, false);
            return;
        }
    }
    sched.last_single_mtp_slot = null;
    flushDeferredPosts(sched, ps, pb);
    if (batch.len >= 2 and batch.len <= hip_batch_mtp.max_mtp_batch and sched.eng.policy.mtp_depth >= 1) {
        var all_mtp = true;
        var mitems: [hip_batch_mtp.max_mtp_batch]hip_batch_mtp.BatchMtpItem = undefined;
        for (batch, 0..) |s, i| {
            if (!s.nextStepParams().use_mtp) { all_mtp = false; break; }
            mitems[i] = s.toBatchMtpItem();
        }
        if (all_mtp and hip_batch_mtp.canRunBatchMtp(sched.eng, mitems[0..batch.len])) {
            var mres: [hip_batch_mtp.max_mtp_batch]mtp_mod.VerifyResult = undefined;
            const post = hip_batch_mtp.forwardBatchMtp3Verify(sched.eng, mitems[0..batch.len], mres[0..batch.len]) catch |err| {
                for (batch, 0..) |s, i| { s.err = err; stopped[i] = true; }
                return;
            };
            pb.* = post;
            for (batch, 0..) |s, i| stopped[i] = s.recordRoundAndAdvance(mres[i].emitted, mres[i].emitted_count, post.depth, mres[i].accepted_drafts, false);
            return;
        }
    }
    var items: [@import("hip_engine.zig").max_decode_batch]hip_batch.BatchItem = undefined;
    var out_toks: [@import("hip_engine.zig").max_decode_batch]u32 = undefined;
    for (batch, 0..) |s, i| {
        items[i] = .{ .slot = s.slot, .token_id = s.tok, .pos = s.pos, .temperature = s.temperature, .top_k = s.top_k, .top_p = s.top_p, .min_p = s.min_p, .rng = s.rng };
    }
    sched.eng.forwardBatchDecode(items[0..batch.len], out_toks[0..batch.len]) catch |err| {
        for (batch, 0..) |s, i| { s.err = err; stopped[i] = true; }
        return;
    };
    for (batch, 0..) |s, i| {
        var em: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
        em[0] = out_toks[i];
        stopped[i] = s.recordRoundAndAdvance(em, 1, 0, 0, true);
    }
}

test "hip_auto_cont: Wave 46A SPSC ring wrap, EOS/max_tokens stop parity, and prefill-priority yield" {
    var rng = std.Random.DefaultPrng.init(0x46a);
    var s: DecodeStream = .{
        .slot = 3, .slot_cap = 1024, .slot_hot = 1024, .max_tokens = 10, .eos_tok = 2,
        .max_mdepth = 3, .gpu_ee = true, .temperature = 0.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0,
        .rng = &rng, .tok = 10, .pos = 32, .mtp_pos = 31, .step = 1, .mtp_valid = true,
        .mtp_ctrl = hip_mtp_adapt.AdaptiveMtpController.init(3, true),
    };

    // 1) Ring push/pop wrap across 2x ring_cap with exact FIFO ordering.
    for (0..ring_cap) |i| {
        try std.testing.expect(s.pushChunk(.{ .in_tok = @intCast(i), .count = 1 }));
    }
    try std.testing.expect(s.isRingFull());
    try std.testing.expect(!s.pushChunk(.{ .in_tok = 999, .count = 1 }));
    for (0..ring_cap) |i| {
        const c = s.popChunk().?;
        try std.testing.expectEqual(@as(u32, @intCast(i)), c.in_tok);
    }
    try std.testing.expect(s.popChunk() == null);

    // 2) Steady-state advance: non-EOS below max_tokens continues; mid-round EOS stops without advancing tok.
    var em1: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
    em1[0] = 11; em1[1] = 12; em1[2] = 13;
    try std.testing.expect(!s.recordRoundAndAdvance(em1, 3, 3, 2, false));
    try std.testing.expectEqual(@as(u32, 13), s.tok);
    try std.testing.expectEqual(@as(u32, 35), s.pos);
    try std.testing.expectEqual(@as(u32, 34), s.mtp_pos);
    try std.testing.expectEqual(@as(u32, 4), s.step);

    var em2: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
    em2[0] = 14; em2[1] = 2; em2[2] = 15; // EOS at index 1
    try std.testing.expect(s.recordRoundAndAdvance(em2, 3, 3, 2, false));
    try std.testing.expectEqual(@as(u32, 5), s.step); // Only 14 counted, EOS not counted
    try std.testing.expectEqual(@as(u32, 37), s.pos);

    // 3) max_tokens exact stop parity.
    var s2 = s;
    s2.head.store(0, .monotonic); s2.tail.store(0, .monotonic);
    s2.step = 8; s2.pos = 50; s2.mtp_pos = 49; s2.tok = 20;
    var em3: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
    em3[0] = 21; em3[1] = 22; em3[2] = 23;
    try std.testing.expect(s2.recordRoundAndAdvance(em3, 3, 3, 2, false));
    try std.testing.expectEqual(@as(u32, 10), s2.step);

    // 4) Prefill-priority yield guard (Wave 38B protection).
    try std.testing.expect(!shouldYieldAutoContinue(false, 0, 0, 0, 0));
    try std.testing.expect(shouldYieldAutoContinue(false, 0, 0, 1, 0)); // in_flight_prefills > 0 yields!
    try std.testing.expect(shouldYieldAutoContinue(false, 1, 0, 0, 0)); // prefill_len > 0 yields!
    try std.testing.expect(shouldYieldAutoContinue(false, 0, 1, 0, 0)); // pending_prefills > 0 yields!
    try std.testing.expect(shouldYieldAutoContinue(false, 0, 0, 0, 1)); // legacy decode_len > 0 yields!
    try std.testing.expect(shouldYieldAutoContinue(true, 0, 0, 0, 0)); // stop yields!
}
