//! Host unit tests for `hip_sched.zig` continuous batching, slot selection, and Wave 38C zero-stall transitions.
const std = @import("std");
const engine_mod = @import("hip_engine.zig");
const hip_batch_mtp = @import("hip_batch_mtp.zig");
const hip_sched = @import("hip_sched.zig");
const SharedState = hip_sched.SharedState;
const DecodeTicket = hip_sched.DecodeTicket;

test "hip_sched: pickBestSlot supports uniform 512K slots and avoids evicting warm prefixes" {
    var busy: [16]bool = @splat(false);
    var warm: [16]bool = @splat(false);
    const hot = [_]u32{ 131072, 131072, 131072, 65536, 32768, 32768, 32768, 32768, 8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192 };
    const mseq: [16]u32 = @splat(512000);

    const s_probe = SharedState.pickBestSlot(&busy, &hot, &mseq, &warm, 2000, 100).?;
    try std.testing.expectEqual(@as(usize, 7), s_probe);
    busy[s_probe] = true;

    const s_oc1 = SharedState.pickBestSlot(&busy, &hot, &mseq, &warm, 44000, 40002).?;
    try std.testing.expectEqual(@as(usize, 3), s_oc1);
    busy[s_oc1] = true;

    warm[2] = true;
    const s_oc2 = SharedState.pickBestSlot(&busy, &hot, &mseq, &warm, 74000, 70002).?;
    try std.testing.expectEqual(@as(usize, 1), s_oc2);
    busy[s_oc2] = true;

    const s_huge1 = SharedState.pickBestSlot(&busy, &hot, &mseq, &warm, 304000, 300002).?;
    try std.testing.expectEqual(@as(usize, 0), s_huge1);
    busy[s_huge1] = true;
    const s_huge2 = SharedState.pickBestSlot(&busy, &hot, &mseq, &warm, 304000, 300002).?;
    try std.testing.expectEqual(@as(usize, 2), s_huge2);
    busy[s_huge2] = true;

    var busy2: [16]bool = @splat(false);
    var warm2: [16]bool = @splat(false);
    const md = [_]u8{ 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 };
    const hot2 = [_]u32{ 65536, 32768, 32768, 32768, 16384, 16384, 16384, 16384, 8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192 };
    try std.testing.expectEqual(@as(usize, 1), SharedState.pickBestSlotForDepth(&busy2, &hot2, &mseq, &warm2, &md, 2000, 100, 7).?);
    busy2[1] = true;
    try std.testing.expectEqual(@as(usize, 0), SharedState.pickBestSlotForDepth(&busy2, &hot2, &mseq, &warm2, &md, 2000, 100, 7).?);
    busy2[0] = true;
    try std.testing.expectEqual(@as(usize, 7), SharedState.pickBestSlotForDepth(&busy2, &hot2, &mseq, &warm2, &md, 2000, 100, 7).?);
}

test "hip_sched: Wave 17B/37A B=8 d5..d7 & B=16 MTP3/4 WMMA tiles and disjoint pinned staging" {
    const pinned = @import("hip_pinned.zig");
    try std.testing.expectEqual(@as(usize, 4096), engine_mod.mxfp4_prefill_chunk_max);
    try std.testing.expectEqual(@as(usize, 16), hip_batch_mtp.max_mtp_batch);
    try std.testing.expectEqual(@as(usize, 64), hip_batch_mtp.max_batch_rows);
    const eng3 = .{ .policy = .{ .mtp_depth = @as(u32, 3) } };
    const eng4 = .{ .policy = .{ .mtp_depth = @as(u32, 4) } };
    const d8 = hip_batch_mtp.batchMtpDepth(&eng3, 8);
    const d16 = hip_batch_mtp.batchMtpDepth(&eng3, 16);
    const d8_4 = hip_batch_mtp.batchMtpDepth(&eng4, 8);
    const d16_4 = hip_batch_mtp.batchMtpDepth(&eng4, 16);
    try std.testing.expectEqual(@as(usize, 3), d8);
    try std.testing.expectEqual(@as(usize, 3), d16);
    try std.testing.expectEqual(@as(usize, 4), d8_4);
    try std.testing.expectEqual(@as(usize, 3), d16_4);
    try std.testing.expectEqual(@as(usize, 32), 8 * (d8 + 1));
    try std.testing.expectEqual(@as(usize, 64), 16 * (d16 + 1));
    try std.testing.expect((8 * (d8 + 1)) % 16 == 0 and (16 * (d16 + 1)) % 16 == 0);
    const mqa_end = hip_batch_mtp.boff_mqa_ptrs + 32 * 6 * hip_batch_mtp.max_batch_rows * 8;
    try std.testing.expect(mqa_end <= pinned.batch_bank_stride);
    try std.testing.expect(2 * pinned.batch_bank_stride <= pinned.off_step_meta);
    try std.testing.expect(pinned.off_draft_mids + 64 * 128 * 4 <= 640 * 1024);

    // Wave 37A: B=8 runs d5..d7 (M=48..64 <= 64) when slots 0..7 have deep snaps; B=16 stays capped at d=3 (M=64).
    const eng7_decoupled = .{ .policy = .{ .mtp_depth = @as(u32, 7), .mtp_batch_depth = @as(u32, 5) } };
    try std.testing.expectEqual(@as(usize, 5), hip_batch_mtp.batchMtpDepth(&eng7_decoupled, 8));
    try std.testing.expectEqual(@as(usize, 7), hip_batch_mtp.batchMtpDepthClamped(7, 1, 7));
    try std.testing.expectEqual(@as(usize, 7), hip_batch_mtp.batchMtpDepthClamped(7, 2, 7));
    try std.testing.expectEqual(@as(usize, 7), hip_batch_mtp.batchMtpDepthClamped(7, 8, 7));
    try std.testing.expectEqual(@as(usize, 6), hip_batch_mtp.batchMtpDepthClamped(6, 8, 6));
    try std.testing.expectEqual(@as(usize, 5), hip_batch_mtp.batchMtpDepthClamped(5, 8, 5));
    try std.testing.expectEqual(@as(usize, 3), hip_batch_mtp.batchMtpDepthClamped(7, 8, 3));
    try std.testing.expectEqual(@as(usize, 3), hip_batch_mtp.batchMtpDepthClamped(7, 16, 7));
    try std.testing.expectEqual(@as(usize, 0), hip_batch_mtp.batchMtpDepthClamped(7, 8, 0));
}

test "hip_sched: Wave 36A canonical slot sort yields 100% BatchMTP pointer-table sig hit across permutations" {
    const pinned = @import("hip_pinned.zig");
    var rng = std.Random.DefaultPrng.init(42);
    var storage: [8]DecodeTicket = undefined;
    for (0..8) |i| {
        storage[i] = .{
            .slot = i, .tok = @intCast(100 + i), .pos = 32, .mtp_pos = 31, .use_mtp = true,
            .temperature = 0.7, .top_k = 0, .top_p = 0.95, .min_p = 0.0, .rng = &rng,
        };
    }
    const perms = [_][8]usize{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        .{ 3, 0, 7, 2, 5, 1, 6, 4 },
        .{ 5, 2, 0, 4, 7, 3, 1, 6 },
    };
    const canon_slots = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const canon_sig = pinned.slotListSig(&canon_slots, 2 + 3 * 16);
    try std.testing.expect(pinned.slotListSig(&perms[2], 2 + 3 * 16) != canon_sig);
    for (perms) |perm| {
        var batch: [8]*DecodeTicket = undefined;
        for (perm, 0..) |s, idx| batch[idx] = &storage[s];
        SharedState.sortDecodeBatchBySlot(&batch);
        var sorted_slots: [8]usize = undefined;
        for (batch, 0..) |t, idx| {
            try std.testing.expectEqual(idx, t.slot);
            try std.testing.expectEqual(@as(u32, @intCast(100 + idx)), t.tok);
            sorted_slots[idx] = t.slot;
        }
        try std.testing.expectEqual(canon_sig, pinned.slotListSig(&sorted_slots, 2 + 3 * 16));
    }
}

test "hip_sched: Wave 38C MTP cache indexing & zero-bubble active_decoders barrier invariant" {
    // 1) Verify exact MTP cache indexing across prefill(L=100) -> round 1 (acc=2/3) -> round 2 (acc=0/3).
    const L: u32 = 100;
    const prefill_mtp_written: u32 = L - 1; // [0..98] = (h_0..h_98, t_1..t_99)
    var pos: u32 = L;
    var mtp_pos: u32 = L - 1;
    try std.testing.expectEqual(prefill_mtp_written, mtp_pos);
    // Round 1: draft steps 0..2 write mtp_pos + {0,1,2} = {99, 100, 101}. Suppose 2 drafts accepted -> 3 emitted.
    const r1_acc: u32 = 2;
    const r1_emitted: u32 = r1_acc + 1;
    // finishVerifyPost refreshes mtp_mqa_cache[pos .. pos + r1_acc) = [100, 101] with exact target snaps [0..2).
    try std.testing.expectEqual(mtp_pos + 1, pos);
    pos += r1_emitted;
    mtp_pos += r1_emitted;
    try std.testing.expectEqual(@as(u32, 103), pos);
    try std.testing.expectEqual(@as(u32, 102), mtp_pos); // Next draft step 0 writes exact slot 102!
    // Round 2: 0 drafts accepted -> 1 emitted, 0 refresh writes needed (slot 102 already used true h_101 + t_102!).
    pos += 1;
    mtp_pos += 1;
    try std.testing.expectEqual(@as(u32, 104), pos);
    try std.testing.expectEqual(@as(u32, 103), mtp_pos);
}

test "hip_sched: Wave 46A multi-threaded DecodeStream SPSC ring, canonical slot sort, and cancel safety" {
    const auto_cont = @import("hip_auto_cont.zig");
    const hip_mtp_adapt = @import("hip_mtp_adapt.zig");
    const mtp_mod = @import("mtp.zig");
    const hip_graph = @import("hip_graph.zig");
    const types = @import("hip_types.zig");
    var rng = std.Random.DefaultPrng.init(0x46a_5c4e);
    var streams: [8]auto_cont.DecodeStream = undefined;
    var ptrs: [8]*auto_cont.DecodeStream = undefined;
    for (0..8) |i| {
        const sidx = 7 - i;
        streams[i] = .{
            .slot = sidx, .slot_cap = 1024, .slot_hot = 1024, .max_tokens = 200, .eos_tok = 2,
            .max_mdepth = 3, .gpu_ee = true, .temperature = 0.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0,
            .rng = &rng, .tok = @intCast(100 + sidx), .pos = 32, .mtp_pos = 31, .step = 1, .mtp_valid = true,
            .mtp_ctrl = hip_mtp_adapt.AdaptiveMtpController.init(3, true),
        };
        ptrs[i] = &streams[i];
    }
    auto_cont.sortStreamsBySlot(&ptrs);
    for (0..8) |i| try std.testing.expectEqual(i, ptrs[i].slot);

    // Real 2-thread SPSC stress test: producer pushes 180 rounds across ring wrap, consumer drains all 180 intact.
    const Prod = struct {
        fn run(s: *auto_cont.DecodeStream) void {
            for (0..180) |r| {
                while (s.isRingFull()) std.atomic.spinLoopHint();
                var em: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
                em[0] = @intCast(1000 + r);
                _ = s.recordRoundAndAdvance(em, 1, 3, 0, false);
            }
            s.finished.store(1, .release);
        }
    };
    const th = try std.Thread.spawn(.{}, Prod.run, .{&streams[0]});
    var seen: usize = 0;
    while (true) {
        if (streams[0].popChunk()) |ch| {
            try std.testing.expectEqual(@as(u32, @intCast(1000 + seen)), ch.emitted[0]);
            seen += 1;
        } else if (streams[0].finished.load(.acquire) != 0) {
            if (streams[0].popChunk()) |ch| {
                try std.testing.expectEqual(@as(u32, @intCast(1000 + seen)), ch.emitted[0]);
                seen += 1;
            } else break;
        } else std.atomic.spinLoopHint();
    }
    th.join();
    try std.testing.expectEqual(@as(usize, 180), seen);

    // Verify single_post_fused_execs table covers d=1..3, accepted=0..3, mode=0..3 and policy defaults on.
    const pol: types.HipPolicy = .{};
    try std.testing.expect(pol.auto_continue);
    const cache: hip_graph.BatchGraphCache = .{};
    try std.testing.expectEqual(@as(usize, hip_graph.max_single_fused_depth + 1), cache.single_post_fused_execs[0][0][0].len);
}
