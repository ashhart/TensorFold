//! Deterministic host tests for idle-peer post-think shadow prefill and Turn-2 KV handoff.
const std = @import("std");
const sp = @import("shadow_prefill.zig");
const t = std.testing;

fn digestByte(b: u8) sp.Digest {
    return @splat(b);
}

fn baseLineage() sp.ModelLineage {
    return .{ .model_digest = digestByte(0x11), .tokenizer_sha = digestByte(0x22), .kv_dtype_tag = 0x0B0F, .rope_digest = digestByte(0x33) };
}

fn fillTokens(buf: []u32, base: u32) void {
    for (buf, 0..) |*slot, i| slot.* = base + @as(u32, @intCast(i));
}

fn fakeChunkKv(prev: ?sp.Digest, job: sp.ChunkJob) sp.Digest {
    var bytes: [64]u8 = undefined;
    var h = sp.Sha256.init(.{});
    const tok_sha = sp.hashTokens(job.tokens);
    h.update(&tok_sha);
    h.update(&.{@backingInt(job.branch)});
    var d: sp.Digest = undefined;
    h.final(&d);
    @memcpy(bytes[0..32], &d);
    @memcpy(bytes[32..64], &tok_sha);
    return sp.foldKvChunk(prev, &bytes, job.start_token, job.end_token);
}

const FakePeer = struct {
    fail_schedule: bool = false,
    schedule_calls: usize = 0,
    cancel_calls: usize = 0,
    release_calls: usize = 0,
    last_scheduled_peer: ?u32 = null,
    last_cancelled_job: ?u64 = null,
    last_cancelled_peer: ?u32 = null,
    last_released_session: ?u64 = null,
    held_sessions: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    gpa: std.mem.Allocator,

    fn deinit(self: *FakePeer) void {
        self.held_sessions.deinit(self.gpa);
    }

    fn hooks(self: *FakePeer) sp.PeerHooks {
        return .{ .ctx = self, .schedule = onSchedule, .cancel = onCancel, .release = onRelease };
    }

    fn onSchedule(ctx: *anyopaque, job: sp.ChunkJob) anyerror!void {
        const self: *FakePeer = @ptrCast(@alignCast(ctx));
        if (self.fail_schedule) return error.PeerDispatchBusy;
        if (job.peer_rank == job.decode_rank) return error.SameDeviceBug;
        self.schedule_calls += 1;
        self.last_scheduled_peer = job.peer_rank;
        try self.held_sessions.put(self.gpa, job.session_id, job.peer_rank);
    }

    fn onCancel(ctx: *anyopaque, _: u64, job_id: u64, peer_rank: u32) void {
        const self: *FakePeer = @ptrCast(@alignCast(ctx));
        self.cancel_calls += 1;
        self.last_cancelled_job = job_id;
        self.last_cancelled_peer = peer_rank;
    }

    fn onRelease(ctx: *anyopaque, session_id: u64, _: u32) void {
        const self: *FakePeer = @ptrCast(@alignCast(ctx));
        self.release_calls += 1;
        self.last_released_session = session_id;
        _ = self.held_sessions.remove(session_id);
    }
};

test "shadow prefill: default-off opt-in, config validation and same-device hard rejection" {
    try t.expectEqual(@as(u32, 256), sp.CHUNK_256);
    try t.expectEqual(@as(u32, 512), sp.CHUNK_512);
    try t.expectError(error.InvalidChunkSize, sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 128 }));
    try t.expectError(error.InvalidChunkSize, sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 1024 }));
    try t.expectError(error.ZeroMaxSessions, sp.Controller.init(t.allocator, .{ .enabled = true, .max_sessions = 0 }));
    try t.expectError(error.TokenBudgetTooSmall, sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 512, .max_tokens_per_session = 256 }));

    var anchor: [32]u32 = undefined;
    fillTokens(&anchor, 10);

    var off_ctl = try sp.Controller.init(t.allocator, .{});
    defer off_ctl.deinit();
    try t.expect(!off_ctl.config.enabled);
    try t.expectError(error.Disabled, off_ctl.beginPostThink(.{ .conversation_id = 1, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    try t.expectError(error.SameDeviceForbidden, off_ctl.beginPostThink(.{ .conversation_id = 1, .decode_rank = 0, .peer_rank = 0, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    const off_claim = off_ctl.tryClaimHandoff(.{ .conversation_id = 1, .lineage = baseLineage(), .turn2_tokens = &anchor, .received_kv_payload_sha256 = digestByte(0) });
    try t.expectEqual(sp.ClaimResult{ .miss = .disabled }, off_claim);
    try t.expectEqual(@as(u64, 1), off_ctl.telemetrySnapshot().same_device_rejects);
    try t.expectEqual(@as(u64, 1), off_ctl.telemetrySnapshot().handoff_misses);

    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .peer_hooks = peer.hooks() });
    defer ctl.deinit();
    try t.expectError(error.SameDeviceForbidden, ctl.beginPostThink(.{ .conversation_id = 2, .decode_rank = 0, .peer_rank = 0, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    try t.expectError(error.SameDeviceForbidden, ctl.beginPostThink(.{ .conversation_id = 3, .decode_rank = 3, .peer_rank = 3, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    try t.expectEqual(@as(u64, 2), ctl.telemetrySnapshot().same_device_rejects);
    try t.expectEqual(@as(usize, 0), peer.schedule_calls);
    try t.expectEqual(@as(usize, 0), ctl.activeSessionCount());
}

test "shadow prefill: busy-peer, pre-think-close and budget rejections fail closed" {
    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .max_tokens_per_session = 300, .peer_hooks = peer.hooks() });
    defer ctl.deinit();
    var anchor: [64]u32 = undefined;
    fillTokens(&anchor, 100);

    try t.expectError(error.PeerBusy, ctl.beginPostThink(.{ .conversation_id = 10, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 1, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    _ = try ctl.setPeerActiveRequests(1, 2);
    try t.expectError(error.PeerBusy, ctl.beginPostThink(.{ .conversation_id = 10, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    ctl.notifyPeerIdle(1);
    try t.expectEqual(@as(u32, 0), ctl.peerActiveRequests(1));

    try t.expectError(error.ThinkNotClosed, ctl.beginPostThink(.{ .conversation_id = 10, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .branch = .stripped_think, .think_closed = false, .lineage = baseLineage(), .anchor_tokens = &anchor }));
    try t.expectError(error.EmptyAnchor, ctl.beginPostThink(.{ .conversation_id = 10, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &.{} }));

    const sid = try ctl.beginPostThink(.{ .conversation_id = 10, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = &anchor });
    var big_reply: [250]u32 = undefined;
    fillTokens(&big_reply, 1000);
    try t.expectError(error.TokenBudgetExceeded, ctl.appendReplyTokens(sid, &big_reply));
    try t.expectEqual(@as(usize, 0), peer.schedule_calls);
}

test "shadow prefill: 256-token post-think streaming progression, tail flush and SHA-256 parity" {
    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .peer_hooks = peer.hooks() });
    defer ctl.deinit();

    var all: [676]u32 = undefined;
    fillTokens(&all, 5000);
    const sid = try ctl.beginPostThink(.{ .conversation_id = 21, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = all[0..96] });

    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.appendReplyTokens(sid, all[96..196]));
    try t.expectEqual(@as(u32, 196), ctl.sessionSnapshot(sid).?.tail_tokens);
    try t.expectEqual(@as(u32, 0), ctl.sessionSnapshot(sid).?.committed_chunks);

    const job0 = (try ctl.appendReplyTokens(sid, all[196..296])).?;
    try t.expectEqual(@as(u32, 0), job0.chunk_index);
    try t.expectEqual(@as(u32, 0), job0.start_token);
    try t.expectEqual(@as(u32, 256), job0.end_token);
    try t.expectEqual(@as(u32, 256), job0.tokenCount());
    try t.expect(!job0.is_tail);
    try t.expectEqual(@as(u32, 1), job0.peer_rank);
    try t.expectEqualSlices(u32, all[0..256], job0.tokens);

    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.appendReplyTokens(sid, all[296..556]));
    try t.expect(ctl.sessionSnapshot(sid).?.has_inflight);

    const kv0 = fakeChunkKv(null, job0);
    const job1 = (try ctl.completeChunk(sid, job0.job_id, kv0)).?;
    try t.expectEqual(@as(u32, 1), job1.chunk_index);
    try t.expectEqual(@as(u32, 256), job1.start_token);
    try t.expectEqual(@as(u32, 512), job1.end_token);
    try t.expectEqualSlices(u32, all[256..512], job1.tokens);
    try t.expectEqual(@as(u32, 256), ctl.sessionSnapshot(sid).?.committed_tokens);

    const kv1 = fakeChunkKv(kv0, job1);
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.completeChunk(sid, job1.job_id, kv1));
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.appendReplyTokens(sid, all[556..676]));
    const snap = ctl.sessionSnapshot(sid).?;
    try t.expectEqual(@as(u32, 512), snap.committed_tokens);
    try t.expectEqual(@as(u32, 2), snap.committed_chunks);
    try t.expectEqual(@as(u32, 164), snap.tail_tokens);

    try ctl.finalizeReply(sid);
    try t.expectEqual(sp.SessionState.ready, ctl.sessionSnapshot(sid).?.state);
    const tail_job = (try ctl.flushTail(sid)).?;
    try t.expect(tail_job.is_tail);
    try t.expectEqual(@as(u32, 512), tail_job.start_token);
    try t.expectEqual(@as(u32, 676), tail_job.end_token);
    const kv_tail = fakeChunkKv(kv1, tail_job);
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.completeChunk(sid, tail_job.job_id, kv_tail));

    const receipt = ctl.receiptFor(sid).?;
    try t.expectEqual(@as(u32, 676), receipt.committed_tokens);
    try t.expectEqual(@as(u32, 3), receipt.committed_chunks);
    try t.expectEqualSlices(u8, &sp.hashTokens(&all), &receipt.committed_tokens_sha256);
    try t.expectEqualSlices(u8, &kv_tail, &receipt.kv_payload_sha256);
    try t.expectEqual(@as(u64, 3), ctl.telemetrySnapshot().chunks_scheduled);
    try t.expectEqual(@as(u64, 3), ctl.telemetrySnapshot().chunks_committed);
}

test "shadow prefill: 512-token aligned streaming with pre-seeded anchor KV" {
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 512 });
    defer ctl.deinit();

    var all: [1228]u32 = undefined;
    fillTokens(&all, 9000);
    const anchor_kv = sp.hashKvPayload("anchor-kv-v1");
    const sid = try ctl.beginPostThink(.{ .conversation_id = 31, .decode_rank = 0, .peer_rank = 2, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = all[0..128], .anchor_kv_sha256 = anchor_kv });
    try t.expectEqual(@as(u32, 128), ctl.sessionSnapshot(sid).?.committed_tokens);

    const j0 = (try ctl.appendReplyTokens(sid, all[128..1228])).?;
    try t.expectEqual(@as(u32, 128), j0.start_token);
    try t.expectEqual(@as(u32, 640), j0.end_token);
    try t.expectEqual(@as(u32, 512), j0.tokenCount());

    const kv0 = fakeChunkKv(anchor_kv, j0);
    const j1 = (try ctl.completeChunk(sid, j0.job_id, kv0)).?;
    try t.expectEqual(@as(u32, 640), j1.start_token);
    try t.expectEqual(@as(u32, 1152), j1.end_token);
    try t.expectEqual(@as(u32, 512), j1.tokenCount());

    const kv1 = fakeChunkKv(kv0, j1);
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.completeChunk(sid, j1.job_id, kv1));
    const snap = ctl.sessionSnapshot(sid).?;
    try t.expectEqual(@as(u32, 1152), snap.committed_tokens);
    try t.expectEqual(@as(u32, 2), snap.committed_chunks);
    try t.expectEqual(@as(u32, 76), snap.tail_tokens);
    try t.expectEqualSlices(u8, &sp.hashTokens(all[0..1152]), &ctl.receiptFor(sid).?.committed_tokens_sha256);
}

test "shadow prefill: mid-stream peer preemption aborts cleanly, frees slots and fails Turn-2 closed" {
    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .peer_hooks = peer.hooks() });
    defer ctl.deinit();

    var all: [582]u32 = undefined;
    fillTokens(&all, 2000);
    const sid = try ctl.beginPostThink(.{ .conversation_id = 44, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = all[0..64] });
    const j0 = (try ctl.appendReplyTokens(sid, all[64..582])).?;
    const kv0 = fakeChunkKv(null, j0);
    const j1 = (try ctl.completeChunk(sid, j0.job_id, kv0)).?;
    try t.expectEqual(@as(usize, 1), peer.held_sessions.count());

    const preempt = try ctl.notifyPeerBusy(1);
    try t.expectEqual(@as(u32, 1), preempt.peer_rank);
    try t.expectEqual(@as(usize, 1), preempt.aborted_sessions);
    try t.expectEqual(@as(usize, 1), preempt.cancelled_inflight_chunks);
    try t.expectEqual(@as(usize, 256), preempt.preserved_committed_tokens);
    try t.expectEqual(@as(usize, 1), preempt.released_slots);
    try t.expectEqual(@as(usize, 1), peer.cancel_calls);
    try t.expectEqual(@as(?u64, j1.job_id), peer.last_cancelled_job);
    try t.expectEqual(@as(usize, 1), peer.release_calls);
    try t.expectEqual(@as(usize, 0), peer.held_sessions.count());

    const snap = ctl.sessionSnapshot(sid).?;
    try t.expectEqual(sp.SessionState.preempted, snap.state);
    try t.expect(snap.preempted);
    try t.expect(!snap.has_inflight);
    try t.expect(!snap.peer_slot_held);
    try t.expectEqual(@as(u32, 256), snap.committed_tokens);
    try t.expectEqual(@as(u32, 256), snap.total_tokens);
    try t.expectEqual(@as(u32, 0), snap.tail_tokens);

    try t.expectError(error.SessionPreempted, ctl.completeChunk(sid, j1.job_id, digestByte(0xEE)));
    try t.expectError(error.SessionPreempted, ctl.appendReplyTokens(sid, all[256..260]));
    const claim = ctl.tryClaimHandoff(.{ .conversation_id = 44, .lineage = baseLineage(), .turn2_tokens = &all, .received_kv_payload_sha256 = kv0 });
    try t.expectEqual(sp.ClaimResult{ .miss = .peer_preempted }, claim);
    const tel = ctl.telemetrySnapshot();
    try t.expectEqual(@as(u64, 1), tel.peer_preemptions);
    try t.expectEqual(@as(u64, 1), tel.chunks_committed);
    try t.expectEqual(@as(u64, 1), tel.handoff_misses);

    ctl.notifyPeerIdle(1);
    const sid2 = try ctl.beginPostThink(.{ .conversation_id = 44, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = all[0..64] });
    try t.expect(sid2 > sid);
}

test "shadow prefill: exact Turn-2 0ms-gap handoff hit, single-use claim and mismatch misses" {
    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .peer_hooks = peer.hooks() });
    defer ctl.deinit();

    var turn2: [600]u32 = undefined;
    fillTokens(&turn2, 7000);
    const lin = baseLineage();
    const sid = try ctl.beginPostThink(.{ .conversation_id = 55, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = lin, .anchor_tokens = turn2[0..128] });

    try t.expectEqual(sp.ClaimResult{ .miss = .no_committed_chunks }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = digestByte(0) }));

    const j0 = (try ctl.appendReplyTokens(sid, turn2[128..552])).?;
    try t.expectEqual(sp.ClaimResult{ .miss = .inflight_pending }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = digestByte(0) }));
    const kv0 = fakeChunkKv(null, j0);
    const j1 = (try ctl.completeChunk(sid, j0.job_id, kv0)).?;
    const kv1 = fakeChunkKv(kv0, j1);
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.completeChunk(sid, j1.job_id, kv1));
    const receipt = ctl.receiptFor(sid).?;

    try t.expectEqual(sp.ClaimResult{ .miss = .prefix_too_short }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = turn2[0..511], .received_kv_payload_sha256 = kv1 }));

    var mutated = turn2;
    mutated[511] ^= 1;
    try t.expectEqual(sp.ClaimResult{ .miss = .token_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &mutated, .received_kv_payload_sha256 = kv1 }));

    var bad_model = lin;
    bad_model.model_digest[0] ^= 0xFF;
    try t.expectEqual(sp.ClaimResult{ .miss = .lineage_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = bad_model, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1 }));

    var bad_tok = lin;
    bad_tok.tokenizer_sha[31] ^= 1;
    try t.expectEqual(sp.ClaimResult{ .miss = .lineage_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = bad_tok, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1 }));

    var bad_dtype = lin;
    bad_dtype.kv_dtype_tag += 1;
    try t.expectEqual(sp.ClaimResult{ .miss = .lineage_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = bad_dtype, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1 }));

    var bad_rope = lin;
    bad_rope.rope_digest[7] ^= 0x80;
    try t.expectEqual(sp.ClaimResult{ .miss = .lineage_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = bad_rope, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1 }));

    var bad_kv = kv1;
    bad_kv[0] ^= 1;
    try t.expectEqual(sp.ClaimResult{ .miss = .kv_digest_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = bad_kv }));

    var bad_seal = receipt.lineage_seal;
    bad_seal[15] ^= 1;
    try t.expectEqual(sp.ClaimResult{ .miss = .seal_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1, .expected_seal = bad_seal }));

    const hit = ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1, .expected_seal = receipt.lineage_seal });
    switch (hit) {
        .hit => |h| {
            try t.expectEqual(@as(u32, 512), h.reused_tokens);
            try t.expectEqual(@as(usize, 88), h.remaining_suffix_tokens);
            try t.expectEqualSlices(u8, &receipt.lineage_seal, &h.receipt.lineage_seal);
            try t.expectEqual(@as(u32, 0), h.receipt.decode_rank);
            try t.expectEqual(@as(u32, 1), h.receipt.peer_rank);
        },
        .miss => return error.UnexpectedMiss,
    }
    try t.expectEqual(sp.ClaimResult{ .miss = .already_claimed }, ctl.tryClaimHandoff(.{ .conversation_id = 55, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = kv1 }));
    try t.expectEqual(@as(u64, 1), ctl.telemetrySnapshot().handoff_hits);
    try t.expectEqual(@as(u64, 11), ctl.telemetrySnapshot().handoff_misses);
    try t.expectEqual(@as(usize, 0), peer.release_calls);
}

test "shadow prefill: dual-branch keep_reply vs stripped_think isolation and peer independence" {
    var peer: FakePeer = .{ .gpa = t.allocator };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .peer_hooks = peer.hooks() });
    defer ctl.deinit();

    var stripped_toks: [320]u32 = undefined;
    var keep_toks: [384]u32 = undefined;
    fillTokens(&stripped_toks, 100);
    fillTokens(&keep_toks, 100);
    for (keep_toks[64..128], 0..) |*tok, i| tok.* = 90000 + @as(u32, @intCast(i));
    @memcpy(keep_toks[128..384], stripped_toks[64..320]);

    const lin = baseLineage();
    const sid_strip = try ctl.beginPostThink(.{ .conversation_id = 77, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .branch = .stripped_think, .think_closed = true, .lineage = lin, .anchor_tokens = stripped_toks[0..64] });
    const sid_keep = try ctl.beginPostThink(.{ .conversation_id = 77, .decode_rank = 0, .peer_rank = 2, .peer_active_requests = 0, .branch = .keep_reply, .think_closed = true, .lineage = lin, .anchor_tokens = keep_toks[0..128] });

    const js = (try ctl.appendReplyTokens(sid_strip, stripped_toks[64..320])).?;
    const jk = (try ctl.appendReplyTokens(sid_keep, keep_toks[128..384])).?;
    const kv_strip = fakeChunkKv(null, js);
    const kv_keep = fakeChunkKv(null, jk);
    _ = try ctl.completeChunk(sid_strip, js.job_id, kv_strip);
    _ = try ctl.completeChunk(sid_keep, jk.job_id, kv_keep);

    try t.expectEqual(sp.ClaimResult{ .miss = .branch_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 77, .session_id = sid_strip, .branch = .keep_reply, .lineage = lin, .turn2_tokens = &stripped_toks, .received_kv_payload_sha256 = kv_strip }));
    try t.expectEqual(sp.ClaimResult{ .miss = .branch_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 77, .session_id = sid_keep, .branch = .stripped_think, .lineage = lin, .turn2_tokens = &keep_toks, .received_kv_payload_sha256 = kv_keep }));

    const same_tok_sha = sp.hashTokens(stripped_toks[0..256]);
    const same_kv_sha = sp.hashKvPayload("identical-kv");
    const seal_strip = sp.computeSeal(lin, .stripped_think, 256, same_tok_sha, same_kv_sha);
    const seal_keep = sp.computeSeal(lin, .keep_reply, 256, same_tok_sha, same_kv_sha);
    try t.expect(!std.mem.eql(u8, &seal_strip, &seal_keep));

    const preempt1 = try ctl.notifyPeerBusy(1);
    try t.expectEqual(@as(usize, 1), preempt1.aborted_sessions);
    try t.expectEqual(sp.ClaimResult{ .miss = .peer_preempted }, ctl.tryClaimHandoff(.{ .conversation_id = 77, .branch = .stripped_think, .lineage = lin, .turn2_tokens = &stripped_toks, .received_kv_payload_sha256 = kv_strip }));

    const keep_hit = ctl.tryClaimHandoff(.{ .conversation_id = 77, .branch = .keep_reply, .lineage = lin, .turn2_tokens = &keep_toks, .received_kv_payload_sha256 = kv_keep });
    switch (keep_hit) {
        .hit => |h| {
            try t.expectEqual(sp.BranchMode.keep_reply, h.receipt.branch);
            try t.expectEqual(@as(u32, 2), h.receipt.peer_rank);
            try t.expectEqual(@as(u32, 256), h.reused_tokens);
        },
        .miss => return error.UnexpectedMiss,
    }
}

test "shadow prefill: dispatch rollback, abort cleanup and capacity reclamation" {
    var peer: FakePeer = .{ .gpa = t.allocator, .fail_schedule = true };
    defer peer.deinit();
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = sp.CHUNK_256, .max_sessions = 1, .peer_hooks = peer.hooks() });
    defer ctl.deinit();

    var toks: [300]u32 = undefined;
    fillTokens(&toks, 1);
    const sid = try ctl.beginPostThink(.{ .conversation_id = 88, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = toks[0..256] });
    try t.expectError(error.SessionCapacityExhausted, ctl.beginPostThink(.{ .conversation_id = 89, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = toks[0..64] }));

    try t.expectError(error.DispatchFailed, ctl.pollNextChunk(sid));
    try t.expect(!ctl.sessionSnapshot(sid).?.has_inflight);
    try t.expectEqual(@as(u64, 0), ctl.telemetrySnapshot().chunks_scheduled);

    peer.fail_schedule = false;
    const job = (try ctl.pollNextChunk(sid)).?;
    try t.expectEqual(@as(usize, 1), peer.held_sessions.count());
    try ctl.abortSession(sid);
    try t.expectEqual(@as(usize, 0), peer.held_sessions.count());
    try t.expectEqual(@as(?u64, job.job_id), peer.last_cancelled_job);
    try t.expectEqual(sp.ClaimResult{ .miss = .session_aborted }, ctl.tryClaimHandoff(.{ .conversation_id = 88, .lineage = baseLineage(), .turn2_tokens = &toks, .received_kv_payload_sha256 = digestByte(0) }));

    const sid2 = try ctl.beginPostThink(.{ .conversation_id = 89, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = baseLineage(), .anchor_tokens = toks[0..64] });
    try t.expect(sid2 > sid);
    try t.expect(ctl.dropSession(sid2));
    try t.expect(!ctl.dropSession(sid2));
}

test "shadow prefill: coexisting dual branches on same peer, stale job rejection and hash parity" {
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 256 });
    defer ctl.deinit();

    var strip_toks: [300]u32 = undefined;
    var keep_toks: [340]u32 = undefined;
    fillTokens(&strip_toks, 400);
    fillTokens(&keep_toks, 400);
    for (keep_toks[40..80], 0..) |*slot, i| slot.* = 70000 + @as(u32, @intCast(i));
    @memcpy(keep_toks[80..340], strip_toks[40..300]);

    const lin = baseLineage();
    const s_strip = try ctl.beginPostThink(.{ .conversation_id = 99, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .branch = .stripped_think, .think_closed = true, .lineage = lin, .anchor_tokens = strip_toks[0..40] });
    const s_keep = try ctl.beginPostThink(.{ .conversation_id = 99, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .branch = .keep_reply, .think_closed = true, .lineage = lin, .anchor_tokens = keep_toks[0..80] });
    try t.expectError(error.SessionAlreadyActive, ctl.beginPostThink(.{ .conversation_id = 99, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .branch = .stripped_think, .think_closed = true, .lineage = lin, .anchor_tokens = strip_toks[0..40] }));

    const js = (try ctl.appendReplyTokens(s_strip, strip_toks[40..300])).?;
    const jk = (try ctl.appendReplyTokens(s_keep, keep_toks[80..340])).?;
    const kv_strip = fakeChunkKv(null, js);
    const kv_keep = fakeChunkKv(null, jk);
    try t.expectError(error.StaleJob, ctl.completeChunk(s_strip, js.job_id + 999, digestByte(0xAA)));
    _ = try ctl.completeChunk(s_strip, js.job_id, kv_strip);
    _ = try ctl.completeChunk(s_keep, jk.job_id, kv_keep);
    try t.expectError(error.StaleJob, ctl.completeChunk(s_strip, js.job_id, digestByte(0xAA)));

    var inc = sp.TokenStreamHash.init();
    inc.update(strip_toks[0..73]);
    inc.update(strip_toks[73..256]);
    try t.expectEqualSlices(u8, &sp.hashTokens(strip_toks[0..256]), &inc.digest());

    try t.expectEqual(sp.ClaimResult{ .miss = .kv_digest_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 99, .branch = .keep_reply, .lineage = lin, .turn2_tokens = &keep_toks, .received_kv_payload_sha256 = kv_strip }));
    switch (ctl.tryClaimHandoff(.{ .conversation_id = 99, .branch = .keep_reply, .lineage = lin, .turn2_tokens = &keep_toks, .received_kv_payload_sha256 = kv_keep })) {
        .hit => |h| try t.expectEqual(sp.BranchMode.keep_reply, h.receipt.branch),
        .miss => return error.UnexpectedMiss,
    }
    switch (ctl.tryClaimHandoff(.{ .conversation_id = 99, .branch = .stripped_think, .lineage = lin, .turn2_tokens = &strip_toks, .received_kv_payload_sha256 = kv_strip })) {
        .hit => |h| try t.expectEqual(sp.BranchMode.stripped_think, h.receipt.branch),
        .miss => return error.UnexpectedMiss,
    }
    try t.expectEqual(@as(u64, 2), ctl.telemetrySnapshot().handoff_hits);
}

test "shadow prefill: corrupted received KV payload bytes always fail closed while intact bytes hit" {
    var ctl = try sp.Controller.init(t.allocator, .{ .enabled = true, .chunk_tokens = 256 });
    defer ctl.deinit();

    var turn2: [320]u32 = undefined;
    fillTokens(&turn2, 12000);
    const lin = baseLineage();
    const sid = try ctl.beginPostThink(.{ .conversation_id = 108, .decode_rank = 0, .peer_rank = 1, .peer_active_requests = 0, .think_closed = true, .lineage = lin, .anchor_tokens = turn2[0..64] });
    const job = (try ctl.appendReplyTokens(sid, turn2[64..320])).?;

    var peer_kv_bytes: [128]u8 = undefined;
    for (&peer_kv_bytes, 0..) |*byte, i| byte.* = @truncate(i * 37 + 11);
    const sealed_kv = sp.hashKvPayload(&peer_kv_bytes);
    try t.expectEqual(@as(?sp.ChunkJob, null), try ctl.completeChunk(sid, job.job_id, sealed_kv));
    try ctl.finalizeReply(sid);

    for ([_]usize{ 0, 63, 127 }) |pos| {
        var rx_corrupt = peer_kv_bytes;
        rx_corrupt[pos] ^= 0x01;
        const corrupt_digest = sp.hashKvPayload(&rx_corrupt);
        try t.expectEqual(sp.ClaimResult{ .miss = .kv_digest_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 108, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = corrupt_digest }));
    }
    try t.expectEqual(sp.ClaimResult{ .miss = .kv_digest_mismatch }, ctl.tryClaimHandoff(.{ .conversation_id = 108, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = digestByte(0) }));
    try t.expectEqual(@as(u64, 0), ctl.telemetrySnapshot().handoff_hits);
    try t.expectEqual(@as(u64, 4), ctl.telemetrySnapshot().handoff_misses);

    const rx_intact = peer_kv_bytes;
    const intact_digest = sp.hashKvPayload(&rx_intact);
    switch (ctl.tryClaimHandoff(.{ .conversation_id = 108, .lineage = lin, .turn2_tokens = &turn2, .received_kv_payload_sha256 = intact_digest })) {
        .hit => |h| {
            try t.expectEqual(@as(u32, 256), h.reused_tokens);
            try t.expectEqual(@as(usize, 64), h.remaining_suffix_tokens);
            try t.expectEqualSlices(u8, &sealed_kv, &h.receipt.kv_payload_sha256);
        },
        .miss => return error.UnexpectedMiss,
    }
    try t.expectEqual(@as(u64, 1), ctl.telemetrySnapshot().handoff_hits);
}
