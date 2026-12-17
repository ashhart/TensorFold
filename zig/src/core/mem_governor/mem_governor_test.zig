//! Host unit tests for mem_governor: hysteresis stability, committed prefill invariance, and ordered shedding.
const std = @import("std");
const mg = @import("mem_governor.zig");

fn syntheticTokenKv(token_id: u32, pos: u32) [16]u8 {
    var out: [16]u8 = undefined;
    switch (pos % 4) {
        0 => {
            std.mem.writeInt(u32, out[0..4], 0x8000_0000, .little);
            std.mem.writeInt(u32, out[4..8], 0x0000_0001, .little);
            std.mem.writeInt(u32, out[8..12], token_id ^ 0x7fc0_1234, .little);
            std.mem.writeInt(u32, out[12..16], pos *% 2654435761, .little);
        },
        1 => {
            std.mem.writeInt(u32, out[0..4], 0x7f80_0001, .little);
            std.mem.writeInt(u32, out[4..8], token_id +% pos, .little);
            std.mem.writeInt(u32, out[8..12], 0x007f_ffff, .little);
            std.mem.writeInt(u32, out[12..16], (token_id << 3) ^ pos, .little);
        },
        2 => {
            std.mem.writeInt(u32, out[0..4], 0x3f80_0000 ^ (token_id & 0xffff), .little);
            std.mem.writeInt(u32, out[4..8], 0xbf80_0000 ^ (pos & 0xffff), .little);
            std.mem.writeInt(u32, out[8..12], token_id *% 0x9e37_79b9, .little);
            std.mem.writeInt(u32, out[12..16], ~pos, .little);
        },
        else => {
            std.mem.writeInt(u32, out[0..4], 0x7fff_ffff, .little);
            std.mem.writeInt(u32, out[4..8], 0xffff_ffff, .little);
            std.mem.writeInt(u32, out[8..12], token_id +% 0x1357_9bdf, .little);
            std.mem.writeInt(u32, out[12..16], pos ^ 0xdead_beef, .little);
        },
    }
    return out;
}

fn fillChunkKv(buf: []u8, start_token: u32, token_ids: []const u32) void {
    for (token_ids, 0..) |tok, idx| {
        const kv = syntheticTokenKv(tok, start_token + @as(u32, @intCast(idx)));
        @memcpy(buf[idx * 16 .. (idx + 1) * 16], &kv);
    }
}

test "zero-overhead disabled default allocates zero bytes and admits everything" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const fa = failing.allocator();

    var gov = mg.Governor.initDisabled();
    defer gov.deinit(fa);

    try std.testing.expect(!gov.isEnabled());
    try std.testing.expectEqual(mg.PressureStage.normal, gov.currentStage());
    try std.testing.expect(gov.checkAdmission(.{ .kind = .prefill, .estimated_bytes = 1 << 40 }, 0).isAdmitted());

    var report = try gov.reconcile(fa, 1 << 40, null);
    defer report.deinit(fa);
    try std.testing.expectEqual(mg.PressureStage.normal, report.final_stage);
    try std.testing.expect(!report.backpressure_active);
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
}

test "hysteresis config validation rejects malformed thresholds" {
    try std.testing.expectError(
        error.ZeroHysteresisGap,
        mg.PressureMachine.init(.{ .warn_enter_bps = 7500, .warn_exit_bps = 7500 }),
    );
    try std.testing.expectError(
        error.InvalidThresholdOrder,
        mg.PressureMachine.init(.{ .warn_enter_bps = 8600, .shed_enter_bps = 8500 }),
    );
    try std.testing.expectError(
        error.ThresholdOutOfRange,
        mg.PressureMachine.init(.{ .oom_guard_bps = 10_001 }),
    );
    try std.testing.expectError(
        error.InvalidDwellTicks,
        mg.PressureMachine.init(.{ .min_dwell_ticks = 0 }),
    );
}

test "4-stage hysteresis eliminates flapping across oscillating boundary telemetry" {
    var pm = try mg.PressureMachine.init(.{
        .warn_enter_bps = 7500,
        .warn_exit_bps = 7000,
        .shed_enter_bps = 8500,
        .shed_exit_bps = 8000,
        .critical_enter_bps = 9200,
        .critical_exit_bps = 8700,
        .oom_guard_bps = 9600,
        .min_dwell_ticks = 2,
    });
    const budget: u64 = 10_000;

    try std.testing.expectEqual(mg.PressureStage.normal, pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7499 }).stage);
    const enter_warn = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7500 });
    try std.testing.expectEqual(mg.PressureStage.warn, enter_warn.stage);
    try std.testing.expect(enter_warn.transitioned);

    for (0..40) |i| {
        const used: u64 = if (i % 2 == 0) 7001 else 7499;
        const out = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = used });
        try std.testing.expectEqual(mg.PressureStage.warn, out.stage);
        try std.testing.expect(!out.transitioned);
    }

    try std.testing.expectEqual(mg.PressureStage.warn, pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7000 }).stage);
    try std.testing.expectEqual(mg.PressureStage.warn, pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7100 }).stage);
    try std.testing.expectEqual(mg.PressureStage.warn, pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 6999 }).stage);
    const exit_warn = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 6950 });
    try std.testing.expectEqual(mg.PressureStage.normal, exit_warn.stage);
    try std.testing.expect(exit_warn.transitioned);

    const spike = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 9300 });
    try std.testing.expectEqual(mg.PressureStage.critical, spike.stage);
    try std.testing.expect(spike.transitioned);

    for (0..30) |i| {
        const used: u64 = if (i % 2 == 0) 8701 else 9199;
        const out = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = used });
        try std.testing.expectEqual(mg.PressureStage.critical, out.stage);
        try std.testing.expect(!out.transitioned);
    }

    _ = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 8600 });
    const to_shed = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 8550 });
    try std.testing.expectEqual(mg.PressureStage.shed, to_shed.stage);

    _ = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7800 });
    const to_warn = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 7700 });
    try std.testing.expectEqual(mg.PressureStage.warn, to_warn.stage);

    _ = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 5000 });
    const to_normal = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = 4900 });
    try std.testing.expectEqual(mg.PressureStage.normal, to_normal.stage);
    try std.testing.expectEqual(@as(u64, 2), pm.stats.escalations);
    try std.testing.expectEqual(@as(u64, 4), pm.stats.deescalations);
}

test "committed-prefill preemption rollback and resume are 100 percent bit-exact with zero reprocessing" {
    const a = std.testing.allocator;
    const total_tokens: u32 = 160;
    const chunk_tokens: u32 = 32;
    const seal: mg.Digest = @splat(0x5a);

    var prompt: [total_tokens]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(1000 + i * 7);

    var baseline_session = try mg.PrefillSession.init(1, 100, 1, total_tokens, chunk_tokens, seal);
    defer baseline_session.deinit(a);
    var baseline_kv: [total_tokens * 16]u8 = undefined;

    var offset: u32 = 0;
    var chunk_idx: u32 = 0;
    while (offset < total_tokens) : ({
        offset += chunk_tokens;
        chunk_idx += 1;
    }) {
        const pages = [_]u32{ chunk_idx * 2, chunk_idx * 2 + 1 };
        try baseline_session.beginChunk(a, offset, chunk_tokens, &pages, chunk_tokens * 16);
        try baseline_session.recordPartialProgress(chunk_tokens);
        const slice = baseline_kv[offset * 16 .. (offset + chunk_tokens) * 16];
        fillChunkKv(slice, offset, prompt[offset .. offset + chunk_tokens]);
        _ = try baseline_session.commitChunk(a, prompt[offset .. offset + chunk_tokens], slice);
    }
    try std.testing.expectEqual(mg.SessionState.completed, baseline_session.state);

    var preempted_session = try mg.PrefillSession.init(2, 100, 2, total_tokens, chunk_tokens, seal);
    defer preempted_session.deinit(a);
    var assembled_kv: [total_tokens * 16]u8 = @splat(0xcc);
    var token_commit_counts: [total_tokens]u32 = @splat(0);
    var reclaimed_pages: std.ArrayListUnmanaged(u32) = .empty;
    defer reclaimed_pages.deinit(a);

    var next_scratch_page: u32 = 500;
    var cur_offset: u32 = 0;
    var cur_chunk: u32 = 0;
    while (cur_offset < total_tokens) : ({
        cur_offset += chunk_tokens;
        cur_chunk += 1;
    }) {
        if (cur_chunk == 1 or cur_chunk == 3) {
            const scratch_pages = [_]u32{ next_scratch_page, next_scratch_page + 1 };
            next_scratch_page += 2;
            try preempted_session.beginChunk(a, cur_offset, chunk_tokens, &scratch_pages, chunk_tokens * 16);
            try preempted_session.recordPartialProgress(19);
            const saved_lineage = preempted_session.lineage_hash;
            const receipt = try preempted_session.preemptAndRollback(a, &reclaimed_pages);

            try std.testing.expectEqual(cur_offset, receipt.preserved_committed_tokens);
            try std.testing.expectEqual(@as(u32, 19), receipt.rolled_back_partial_tokens);
            try std.testing.expectEqual(@as(u64, chunk_tokens * 16), receipt.reclaimed_scratch_bytes);
            try std.testing.expectEqual(@as(usize, 2), receipt.reclaimed_page_count);
            try std.testing.expectEqualSlices(u8, &saved_lineage, &receipt.preserved_lineage_hash);

            var bad_lineage = saved_lineage;
            bad_lineage[0] ^= 0x01;
            try std.testing.expectError(error.LineageMismatch, preempted_session.resumeSession(bad_lineage));

            const resume_pt = try preempted_session.resumeSession(saved_lineage);
            try std.testing.expectEqual(cur_offset, resume_pt.next_token_offset);
            try std.testing.expectEqual(cur_chunk, resume_pt.next_chunk_index);
        }

        const commit_pages = [_]u32{ cur_chunk * 2, cur_chunk * 2 + 1 };
        try preempted_session.beginChunk(a, cur_offset, chunk_tokens, &commit_pages, chunk_tokens * 16);
        const slice = assembled_kv[cur_offset * 16 .. (cur_offset + chunk_tokens) * 16];
        fillChunkKv(slice, cur_offset, prompt[cur_offset .. cur_offset + chunk_tokens]);
        const commit_rcpt = try preempted_session.commitChunk(a, prompt[cur_offset .. cur_offset + chunk_tokens], slice);
        try std.testing.expectEqual(cur_offset + chunk_tokens, commit_rcpt.committed_tokens);
        for (cur_offset..cur_offset + chunk_tokens) |t| token_commit_counts[t] += 1;
    }

    try std.testing.expectEqual(mg.SessionState.completed, preempted_session.state);
    try std.testing.expectEqual(@as(u32, 2), preempted_session.preempt_count);
    try std.testing.expectEqual(@as(u32, 2), preempted_session.resume_count);
    try std.testing.expectEqual(@as(usize, 4), reclaimed_pages.items.len);
    for (token_commit_counts) |c| try std.testing.expectEqual(@as(u32, 1), c);
    try std.testing.expectEqualSlices(u8, &baseline_kv, &assembled_kv);
    try std.testing.expectEqualSlices(u8, &baseline_session.lineage_hash, &preempted_session.lineage_hash);
}

test "prefill session rejects non-contiguous start and double-staged chunks" {
    const a = std.testing.allocator;
    const seal: mg.Digest = @splat(0x11);
    var sess = try mg.PrefillSession.init(9, 10, 1, 64, 32, seal);
    defer sess.deinit(a);

    try std.testing.expectError(error.NonContiguousChunkStart, sess.beginChunk(a, 16, 32, &.{1}, 512));
    try sess.beginChunk(a, 0, 32, &.{1}, 512);
    try std.testing.expectError(error.ChunkAlreadyStaged, sess.beginChunk(a, 0, 32, &.{2}, 512));
    try std.testing.expectError(error.PartialProgressOutOfRange, sess.recordPartialProgress(33));
}

test "ordered shedding trims idle snapshots first, pauses lowest-priority newest prefill, preserves decode, returns 503" {
    const a = std.testing.allocator;
    const budget: u64 = 10_000;
    var gov = try mg.Governor.init(.{
        .enabled = true,
        .total_budget_bytes = budget,
        .hysteresis = .{
            .warn_enter_bps = 7500,
            .warn_exit_bps = 7000,
            .shed_enter_bps = 8500,
            .shed_exit_bps = 8000,
            .critical_enter_bps = 9200,
            .critical_exit_bps = 8700,
            .oom_guard_bps = 9600,
            .min_dwell_ticks = 2,
        },
    });
    defer gov.deinit(a);

    try gov.decodes.register(a, 101, 2_200, 1024);
    try gov.decodes.register(a, 102, 2_200, 2048);

    try gov.snapshots.register(a, 1, 600, false);
    try gov.snapshots.register(a, 2, 600, false);
    try gov.snapshots.register(a, 3, 600, true);
    try gov.snapshots.register(a, 4, 600, false);
    try gov.snapshots.acquireRef(4);
    try gov.snapshots.touch(1);

    const seal: mg.Digest = @splat(0x77);
    const hi_prio = try gov.prefills.addSession(a, 201, 200, 128, 32, seal);
    try hi_prio.beginChunk(a, 0, 32, &.{ 10, 11 }, 400);
    var kv32: [32 * 16]u8 = @splat(0x22);
    var toks32: [32]u32 = undefined;
    for (&toks32, 0..) |*t, i| t.* = @intCast(i + 1);
    _ = try hi_prio.commitChunk(a, &toks32, &kv32);
    try hi_prio.beginChunk(a, 32, 32, &.{ 12, 13 }, 500);

    const lo_old = try gov.prefills.addSession(a, 202, 50, 128, 32, seal);
    try lo_old.beginChunk(a, 0, 32, &.{ 20, 21 }, 400);
    _ = try lo_old.commitChunk(a, &toks32, &kv32);
    try lo_old.beginChunk(a, 32, 32, &.{ 22, 23 }, 600);
    try lo_old.recordPartialProgress(12);

    const lo_new = try gov.prefills.addSession(a, 203, 50, 128, 32, seal);
    try lo_new.beginChunk(a, 0, 32, &.{ 30, 31 }, 400);
    _ = try lo_new.commitChunk(a, &toks32, &kv32);
    try lo_new.beginChunk(a, 32, 32, &.{ 32, 33 }, 800);
    try lo_new.recordPartialProgress(25);

    var reclaimed_pages: std.ArrayListUnmanaged(u32) = .empty;
    defer reclaimed_pages.deinit(a);

    var report = try gov.reconcile(a, 0, &reclaimed_pages);
    defer report.deinit(a);

    try std.testing.expectEqual(mg.PressureStage.critical, report.initial_stage);
    try std.testing.expectEqual(@as(usize, 2), report.evicted_snapshots.items.len);
    try std.testing.expectEqual(@as(u64, 2), report.evicted_snapshots.items[0].snapshot_id);
    try std.testing.expectEqual(@as(u64, 1), report.evicted_snapshots.items[1].snapshot_id);
    try std.testing.expect(gov.snapshots.contains(3));
    try std.testing.expect(gov.snapshots.contains(4));

    try std.testing.expectEqual(@as(usize, 2), report.paused_prefills.items.len);
    try std.testing.expectEqual(@as(u64, 203), report.paused_prefills.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 32), report.paused_prefills.items[0].preserved_committed_tokens);
    try std.testing.expectEqual(@as(u32, 25), report.paused_prefills.items[0].rolled_back_partial_tokens);
    try std.testing.expectEqual(@as(u64, 202), report.paused_prefills.items[1].request_id);
    try std.testing.expectEqual(@as(u32, 32), report.paused_prefills.items[1].preserved_committed_tokens);
    try std.testing.expectEqual(@as(u32, 12), report.paused_prefills.items[1].rolled_back_partial_tokens);
    try std.testing.expectEqual(mg.SessionState.running, gov.prefills.getConst(201).?.state);

    try std.testing.expectEqual(@as(usize, 2), report.active_decode_streams_preserved);
    try std.testing.expectEqual(@as(usize, 0), report.aborted_decode_streams);
    try std.testing.expect(gov.decodes.contains(101));
    try std.testing.expect(gov.decodes.contains(102));
    try std.testing.expectEqual(@as(usize, 4), reclaimed_pages.items.len);
    try std.testing.expect(report.backpressure_active);
    try std.testing.expect(report.suggested_retry_after_s >= 1);

    const denied = gov.checkAdmission(.{ .kind = .prefill, .estimated_bytes = 500 }, 0);
    switch (denied) {
        .admit => return error.ExpectedBackpressureRejection,
        .reject => |resp| {
            try std.testing.expectEqual(@as(u16, 503), resp.http_status);
            try std.testing.expect(resp.retry_after_seconds >= 1);
            var hdr_buf: [256]u8 = undefined;
            const hdr = try resp.formatHttpHeaders(&hdr_buf);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "HTTP/1.1 503 Service Unavailable") != null);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "Retry-After: ") != null);
            var json_buf: [256]u8 = undefined;
            const body = try resp.formatJsonBody(&json_buf);
            try std.testing.expect(std.mem.indexOf(u8, body, "\"status\":503") != null);
            try std.testing.expect(std.mem.indexOf(u8, body, "\"retry_after\":") != null);
        },
    }

    const decode_ok = gov.checkAdmission(.{ .kind = .decode_continuation, .estimated_bytes = 64 }, 0);
    try std.testing.expect(decode_ok.isAdmitted());
}

test "projected OOM returns HTTP 503 before admission even from normal stage" {
    const a = std.testing.allocator;
    var gov = try mg.Governor.init(mg.GovernorConfig.active(10_000));
    defer gov.deinit(a);

    try gov.decodes.register(a, 1, 5_000, 512);
    try std.testing.expectEqual(mg.PressureStage.normal, gov.currentStage());

    const small_ok = gov.checkAdmission(.{ .kind = .prefill, .estimated_bytes = 2_000 }, 0);
    try std.testing.expect(small_ok.isAdmitted());

    const huge_denied = gov.checkAdmission(.{ .kind = .prefill, .estimated_bytes = 4_500 }, 0);
    switch (huge_denied) {
        .admit => return error.ExpectedProjectedOomRejection,
        .reject => |resp| {
            try std.testing.expectEqual(@as(u16, 503), resp.http_status);
            try std.testing.expectEqual(mg.BackpressureReason.projected_oom, resp.reason);
            try std.testing.expectEqual(@as(u16, 9_500), resp.projected_pressure_bps);
            try std.testing.expect(resp.retry_after_seconds >= 1);
        },
    }
}

test "idle snapshot trimming alone relieves shed pressure without pausing running prefills" {
    const a = std.testing.allocator;
    var gov = try mg.Governor.init(mg.GovernorConfig.active(10_000));
    defer gov.deinit(a);

    try gov.decodes.register(a, 1, 5_000, 1024);
    try gov.snapshots.register(a, 10, 1_500, false);
    try gov.snapshots.register(a, 11, 1_500, false);
    const seal: mg.Digest = @splat(0x44);
    const sess = try gov.prefills.addSession(a, 77, 10, 128, 32, seal);
    try sess.beginChunk(a, 0, 32, &.{ 1, 2 }, 900);

    var reclaimed_pages: std.ArrayListUnmanaged(u32) = .empty;
    defer reclaimed_pages.deinit(a);

    var report = try gov.reconcile(a, 0, &reclaimed_pages);
    defer report.deinit(a);

    try std.testing.expectEqual(mg.PressureStage.shed, report.initial_stage);
    try std.testing.expectEqual(@as(usize, 1), report.evicted_snapshots.items.len);
    try std.testing.expectEqual(@as(u64, 10), report.evicted_snapshots.items[0].snapshot_id);
    try std.testing.expectEqual(@as(usize, 0), report.paused_prefills.items.len);
    try std.testing.expectEqual(@as(usize, 0), reclaimed_pages.items.len);
    try std.testing.expectEqual(mg.SessionState.running, gov.prefills.getConst(77).?.state);
    try std.testing.expectEqual(@as(u16, 7_400), report.final_pressure_bps);
}

test "FailingAllocator sweep across governor lifecycle leaks zero memory" {
    const scenario = struct {
        fn run(a: std.mem.Allocator) !void {
            var gov = try mg.Governor.init(mg.GovernorConfig.active(4_000));
            defer gov.deinit(a);
            try gov.decodes.register(a, 1, 1_800, 256);
            try gov.snapshots.register(a, 10, 600, false);
            try gov.snapshots.register(a, 11, 600, false);
            const seal: mg.Digest = @splat(0xab);
            const sess = try gov.prefills.addSession(a, 50, 10, 64, 32, seal);
            try sess.beginChunk(a, 0, 32, &.{ 1, 2 }, 700);
            var toks: [32]u32 = @splat(42);
            var kv: [64]u8 = @splat(0x55);
            _ = try sess.commitChunk(a, &toks, &kv);
            try sess.beginChunk(a, 32, 32, &.{ 3, 4 }, 900);
            var reclaimed: std.ArrayListUnmanaged(u32) = .empty;
            defer reclaimed.deinit(a);
            var report = try gov.reconcile(a, 0, &reclaimed);
            defer report.deinit(a);
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, scenario.run, .{});
}
