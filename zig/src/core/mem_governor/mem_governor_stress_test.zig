//! Randomized deterministic stress tests for mem_governor: hysteresis stability and bit-exact prefill resume.
const std = @import("std");
const mg = @import("mem_governor.zig");

fn synthChunkBytes(out: []u8, req_id: u64, start_token: u32, token_ids: []const u32) void {
    for (token_ids, 0..) |tok, i| {
        const pos = start_token + @as(u32, @intCast(i));
        const mix: u64 = (@as(u64, tok) *% 0x9e37_79b9_7f4a_7c15) ^
            (@as(u64, pos) *% 0xbf58_476d_1ce4_e5b9) ^
            (req_id *% 0x94d0_49bb_1331_11eb);
        std.mem.writeInt(u64, out[i * 8 ..][0..8], mix, .little);
    }
}

test "stress: 3000-tick oscillating telemetry obeys hysteresis deadband with zero flapping" {
    const cfg = mg.HysteresisConfig{
        .warn_enter_bps = 7500,
        .warn_exit_bps = 7000,
        .shed_enter_bps = 8500,
        .shed_exit_bps = 8000,
        .critical_enter_bps = 9200,
        .critical_exit_bps = 8700,
        .oom_guard_bps = 9600,
        .min_dwell_ticks = 3,
    };
    var pm = try mg.PressureMachine.init(cfg);
    var prng = std.Random.DefaultPrng.init(0x5eed_1201);
    const rng = prng.random();
    const budget: u64 = 100_000;

    var prev_stage = pm.currentStage();
    var consecutive_below: u32 = 0;
    for (0..3000) |tick| {
        const used: u64 = switch (tick % 600) {
            0...149 => rng.intRangeAtMost(u64, 70_001, 74_999),
            150...299 => rng.intRangeAtMost(u64, 80_001, 84_999),
            300...449 => rng.intRangeAtMost(u64, 87_001, 91_999),
            else => rng.intRangeAtMost(u64, 40_000, 98_000),
        };
        const out = pm.sample(.{ .total_budget_bytes = budget, .active_kv_bytes = used });
        const bps = out.pressure_bps;

        if (out.stage.severity() > prev_stage.severity()) {
            try std.testing.expect(bps >= cfg.enterThreshold(out.stage));
            consecutive_below = 0;
        } else if (out.stage.severity() < prev_stage.severity()) {
            try std.testing.expect(bps <= cfg.exitThreshold(prev_stage));
            try std.testing.expect(consecutive_below + 1 >= cfg.min_dwell_ticks);
            consecutive_below = 0;
        } else if (prev_stage != .normal and bps <= cfg.exitThreshold(prev_stage)) {
            consecutive_below +|= 1;
        } else {
            consecutive_below = 0;
        }
        prev_stage = out.stage;
    }
    try std.testing.expectEqual(@as(u64, 3000), pm.stats.samples);
}

test "stress: randomized multi-session long-prompt preemption preserves bit-exact KV and decode streams" {
    const a = std.testing.allocator;
    const num_sessions: usize = 6;
    const chunk_tokens: u32 = 64;
    const chunks_per_session: u32 = 16;
    const total_tokens: u32 = chunk_tokens * chunks_per_session;
    const bytes_per_chunk: u64 = chunk_tokens * 8;
    const seal: mg.Digest = @splat(0x3c);

    const SimSession = struct {
        request_id: u64,
        priority: u8,
        tokens: []u32,
        baseline_kv: []u8,
        baseline_lineage: mg.Digest,
        assembled_kv: []u8,
        commit_hits: []u32,
        saved_lineage: mg.Digest,
        completed: bool = false,
    };

    var prng = std.Random.DefaultPrng.init(0x5eed_1202);
    const rng = prng.random();

    var sims: [num_sessions]SimSession = undefined;
    var init_done: usize = 0;
    defer for (sims[0..init_done]) |s| {
        a.free(s.tokens);
        a.free(s.baseline_kv);
        a.free(s.assembled_kv);
        a.free(s.commit_hits);
    };

    for (&sims, 0..) |*sim, idx| {
        const req_id: u64 = @intCast(1000 + idx);
        const tokens = try a.alloc(u32, total_tokens);
        errdefer a.free(tokens);
        for (tokens) |*t| t.* = rng.intRangeAtMost(u32, 1, 128_000);

        const baseline_kv = try a.alloc(u8, total_tokens * 8);
        errdefer a.free(baseline_kv);
        const assembled_kv = try a.alloc(u8, total_tokens * 8);
        errdefer a.free(assembled_kv);
        @memset(assembled_kv, 0xaa);
        const commit_hits = try a.alloc(u32, total_tokens);
        errdefer a.free(commit_hits);
        @memset(commit_hits, 0);

        var ref_sess = try mg.PrefillSession.init(req_id, @intCast(20 + idx * 30), idx + 1, total_tokens, chunk_tokens, seal);
        defer ref_sess.deinit(a);
        for (0..chunks_per_session) |c| {
            const c_u32: u32 = @intCast(c);
            const start = c_u32 * chunk_tokens;
            const pid: u32 = @intCast(idx * 1000 + c);
            try ref_sess.beginChunk(a, start, chunk_tokens, &.{pid}, bytes_per_chunk);
            const slice = baseline_kv[start * 8 .. (start + chunk_tokens) * 8];
            synthChunkBytes(slice, req_id, start, tokens[start .. start + chunk_tokens]);
            _ = try ref_sess.commitChunk(a, tokens[start .. start + chunk_tokens], slice);
        }

        sim.* = .{
            .request_id = req_id,
            .priority = @intCast(20 + idx * 30),
            .tokens = tokens,
            .baseline_kv = baseline_kv,
            .baseline_lineage = ref_sess.lineage_hash,
            .assembled_kv = assembled_kv,
            .commit_hits = commit_hits,
            .saved_lineage = mg.initialLineageHash(seal),
        };
        init_done += 1;
    }

    const budget: u64 = 96_000;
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

    try gov.decodes.register(a, 1, 4_000, 4096);
    try gov.decodes.register(a, 2, 4_000, 8192);
    for (sims) |sim| {
        _ = try gov.prefills.addSession(a, sim.request_id, sim.priority, total_tokens, chunk_tokens, seal);
    }

    var next_snap_id: u64 = 1;
    var total_allocated_scratch_pages: usize = 0;
    var total_committed_pages: usize = 0;
    var reclaimed_pages: std.ArrayListUnmanaged(u32) = .empty;
    defer reclaimed_pages.deinit(a);
    var completed_count: usize = 0;
    var rejected_503_count: u64 = 0;
    var steps: usize = 0;

    while (completed_count < num_sessions and steps < 2_500) : (steps += 1) {
        if (rng.uintLessThan(u8, 3) == 0 and gov.snapshots.count() < 12) {
            try gov.snapshots.register(a, next_snap_id, rng.intRangeAtMost(u64, 512, 2048), next_snap_id % 5 == 0);
            next_snap_id += 1;
        }

        const other_burst: u64 = if (steps % 12 < 3) rng.intRangeAtMost(u64, 34_000, 56_000) else 0;
        const admit_probe = gov.checkAdmission(.{ .kind = .prefill, .estimated_bytes = 4_096 }, other_burst);
        if (admit_probe == .reject) {
            try std.testing.expectEqual(@as(u16, 503), admit_probe.reject.http_status);
            rejected_503_count += 1;
        }

        var report = try gov.reconcile(a, other_burst, &reclaimed_pages);
        defer report.deinit(a);
        for (report.evicted_snapshots.items) |item| _ = gov.snapshots.acknowledge(item.snapshot_id);
        for (report.paused_prefills.items) |item| _ = gov.prefills.get(item.request_id).?.acknowledge(a);
        try std.testing.expectEqual(@as(usize, 0), report.aborted_decode_streams);
        try std.testing.expectEqual(@as(usize, 2), report.active_decode_streams_preserved);

        for (report.paused_prefills.items) |rcpt| {
            for (&sims) |*sim| {
                if (sim.request_id == rcpt.request_id) {
                    sim.saved_lineage = rcpt.preserved_lineage_hash;
                }
            }
        }

        for (&sims, 0..) |*sim, idx| {
            if (sim.completed) continue;
            const sess = gov.prefills.get(sim.request_id).?;
            if (sess.state == .paused) {
                if (!gov.currentStage().isAtLeast(.shed)) {
                    const rp = try sess.resumeSession(sim.saved_lineage);
                    try std.testing.expectEqual(sess.committed_tokens, rp.next_token_offset);
                }
                continue;
            }
            if (sess.state != .running) continue;

            if (sess.staged == null) {
                const start = sess.committed_tokens;
                const chunk_idx = start / chunk_tokens;
                const pid: u32 = @intCast(idx * 1000 + chunk_idx);
                try sess.beginChunk(a, start, chunk_tokens, &.{pid}, bytes_per_chunk);
                total_allocated_scratch_pages += 1;
                try sess.recordPartialProgress(rng.intRangeAtMost(u32, 1, chunk_tokens - 1));
            } else if (rng.boolean()) {
                const s = sess.staged.?;
                const start = s.start_token;
                const slice = sim.assembled_kv[start * 8 .. (start + chunk_tokens) * 8];
                synthChunkBytes(slice, sim.request_id, start, sim.tokens[start .. start + chunk_tokens]);
                const rcpt = try sess.commitChunk(a, sim.tokens[start .. start + chunk_tokens], slice);
                sim.saved_lineage = rcpt.lineage_hash;
                total_committed_pages += 1;
                for (start..start + chunk_tokens) |t| sim.commit_hits[t] += 1;
                if (rcpt.completed) {
                    sim.completed = true;
                    completed_count += 1;
                }
            }
        }
    }

    try std.testing.expectEqual(num_sessions, completed_count);
    try std.testing.expect(gov.stats.prefills_paused > 0);
    try std.testing.expect(gov.stats.snapshots_evicted > 0);
    try std.testing.expect(rejected_503_count > 0);
    try std.testing.expectEqual(@as(u64, 0), gov.stats.aborted_decode_streams);
    try std.testing.expect(gov.decodes.contains(1));
    try std.testing.expect(gov.decodes.contains(2));
    try std.testing.expectEqual(total_allocated_scratch_pages, total_committed_pages + reclaimed_pages.items.len);

    for (sims) |sim| {
        const sess = gov.prefills.getConst(sim.request_id).?;
        try std.testing.expectEqual(mg.SessionState.completed, sess.state);
        try std.testing.expectEqualSlices(u8, sim.baseline_kv, sim.assembled_kv);
        try std.testing.expectEqualSlices(u8, &sim.baseline_lineage, &sess.lineage_hash);
        for (sim.commit_hits) |hits| try std.testing.expectEqual(@as(u32, 1), hits);
    }
}

test "stress: 512K-token chunked prefill preserves bit-exact lineage across repeated preemptions" {
    const a = std.testing.allocator;
    const total_tokens: u32 = 512 * 1024;
    const chunk_tokens: u32 = 4096;
    const num_chunks: u32 = total_tokens / chunk_tokens;
    const seal: mg.Digest = @splat(0x9d);

    const chunk_toks = try a.alloc(u32, chunk_tokens);
    defer a.free(chunk_toks);
    const chunk_kv = try a.alloc(u8, chunk_tokens * 8);
    defer a.free(chunk_kv);

    var baseline = try mg.PrefillSession.init(1, 50, 1, total_tokens, chunk_tokens, seal);
    defer baseline.deinit(a);
    for (0..num_chunks) |c| {
        const c_u32: u32 = @intCast(c);
        const start = c_u32 * chunk_tokens;
        for (chunk_toks, 0..) |*t, i| t.* = start + @as(u32, @intCast(i)) + 1;
        synthChunkBytes(chunk_kv, 1, start, chunk_toks);
        try baseline.beginChunk(a, start, chunk_tokens, &.{c_u32}, 32 * 1024 * 1024);
        _ = try baseline.commitChunk(a, chunk_toks, chunk_kv);
    }
    try std.testing.expectEqual(mg.SessionState.completed, baseline.state);

    var resumed = try mg.PrefillSession.init(2, 50, 2, total_tokens, chunk_tokens, seal);
    defer resumed.deinit(a);
    var reclaimed: std.ArrayListUnmanaged(u32) = .empty;
    defer reclaimed.deinit(a);
    var committed_chunks_seen: u32 = 0;

    for (0..num_chunks) |c| {
        const c_u32: u32 = @intCast(c);
        const start = c_u32 * chunk_tokens;
        if (c_u32 % 17 == 5) {
            try resumed.beginChunk(a, start, chunk_tokens, &.{900_000 + c_u32}, 32 * 1024 * 1024);
            try resumed.recordPartialProgress(2_048);
            const saved = resumed.lineage_hash;
            const rb = try resumed.preemptAndRollback(a, &reclaimed);
            try std.testing.expectEqual(start, rb.preserved_committed_tokens);
            try std.testing.expectEqual(@as(u32, 2_048), rb.rolled_back_partial_tokens);
            const rp = try resumed.resumeSession(saved);
            try std.testing.expectEqual(start, rp.next_token_offset);
            try std.testing.expectEqual(c_u32, rp.next_chunk_index);
        }
        for (chunk_toks, 0..) |*t, i| t.* = start + @as(u32, @intCast(i)) + 1;
        synthChunkBytes(chunk_kv, 1, start, chunk_toks);
        try resumed.beginChunk(a, start, chunk_tokens, &.{c_u32}, 32 * 1024 * 1024);
        const rcpt = try resumed.commitChunk(a, chunk_toks, chunk_kv);
        try std.testing.expectEqual(start + chunk_tokens, rcpt.committed_tokens);
        committed_chunks_seen += 1;
    }

    try std.testing.expectEqual(num_chunks, committed_chunks_seen);
    try std.testing.expectEqual(total_tokens, resumed.committed_tokens);
    try std.testing.expectEqual(mg.SessionState.completed, resumed.state);
    try std.testing.expect(resumed.preempt_count >= 7);
    try std.testing.expectEqual(resumed.preempt_count, @as(u32, @intCast(reclaimed.items.len)));
    try std.testing.expectEqualSlices(u8, &baseline.lineage_hash, &resumed.lineage_hash);
}
