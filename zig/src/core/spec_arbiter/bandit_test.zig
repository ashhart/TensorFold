//! Host tests for L1 online verify-width bandit, batch budget allocator, persistence, and rollback.
const std = @import("std");
const testing = std.testing;
const sa = @import("root.zig");
const bandit = @import("bandit.zig");
const store = @import("bandit_store.zig");

fn makeSig(tag: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = tag ^ @as(u8, @truncate(i *% 29 +% 5));
    return out;
}

test "hard repetition-loop veto drops verify width immediately to K=0" {
    var b = try bandit.VerifyWidthBandit.init(.{ .max_k = 6 });
    const easy = bandit.StepFeatures{
        .context_len = 2048,
        .prev_k = 4,
        .accept_rate_bps = 9_200,
        .logit_margin_milli = 5_000,
        .entropy_milli = 200,
        .active_streams = 1,
        .latency_drift_bps = 0,
        .repetition_loop_veto = false,
    };
    try b.update(easy, 0, 100_000, 0, 0);
    for (0..12) |_| try b.update(easy, 4, 240_000, 4, 4);

    // Without repetition veto, bandit favors a non-zero speculative depth.
    const normal = b.select(easy, null, false);
    try testing.expect(normal.k > 0);

    // Setting repetition_loop_veto forces K=0 unconditionally regardless of learned reward.
    var looping = easy;
    looping.repetition_loop_veto = true;
    const vetoed = b.select(looping, null, false);
    try testing.expectEqual(@as(u8, 0), vetoed.k);
    try testing.expectEqual(bandit.WidthReason.repetition_loop_veto, vetoed.reason);
    try testing.expectEqual(@as(u64, 1), b.veto_count);
}

test "L1 bandit select runs well under 1 us per decision and adapts across 8-feature regimes" {
    var b = try bandit.VerifyWidthBandit.init(.{ .max_k = 6, .explore_c_q12 = 128 });
    const confident = bandit.StepFeatures{
        .context_len = 4096,
        .prev_k = 4,
        .accept_rate_bps = 9_000,
        .logit_margin_milli = 6_000,
        .entropy_milli = 300,
        .active_streams = 1,
        .latency_drift_bps = -200,
        .repetition_loop_veto = false,
    };
    const noisy = bandit.StepFeatures{
        .context_len = 28_000,
        .prev_k = 4,
        .accept_rate_bps = 1_000,
        .logit_margin_milli = 100,
        .entropy_milli = 7_000,
        .active_streams = 16,
        .latency_drift_bps = 3_500,
        .repetition_loop_veto = false,
    };

    try b.update(confident, 0, 100_000, 0, 0);
    for (0..20) |_| {
        try b.update(confident, 5, 220_000, 5, 5);
        try b.update(confident, 0, 100_000, 0, 0);
        try b.update(noisy, 5, 65_000, 0, 5);
        try b.update(noisy, 0, 100_000, 0, 0);
    }

    // Drain exploration across arms 1..6 once so contextual weights govern selection cleanly.
    for (1..7) |k| {
        if (k != 5) {
            try b.update(confident, @intCast(k), 110_000, 1, @intCast(k));
            try b.update(noisy, @intCast(k), 85_000, 0, @intCast(k));
        }
    }
    const pick_conf = b.select(confident, null, false);
    const pick_noisy = b.select(noisy, null, false);
    try testing.expectEqual(@as(u8, 5), pick_conf.k);
    try testing.expect(pick_noisy.k < pick_conf.k);

    // Measure hot-path select latency over 4096 calls to verify sub-microsecond execution.
    const t0 = std.Io.Clock.awake.now(testing.io).toNanoseconds();
    var sink: u64 = 0;
    for (0..4096) |_| {
        sink +%= b.select(confident, null, false).k;
    }
    const t1 = std.Io.Clock.awake.now(testing.io).toNanoseconds();
    std.mem.doNotOptimizeAway(sink);
    const elapsed_ns: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;
    const ns_per_call: u64 = elapsed_ns / 4096;
    const limit_ns: u64 = if (@import("builtin").mode == .debug) 20_000 else 1_000;
    try testing.expect(ns_per_call < limit_ns);
}

test "shared-budget batch width allocator maximizes expected tokens and honors repetition veto" {
    const streams = [_]bandit.BatchStreamInput{
        .{ .stream_id = 1, .survival_bps = 9_000, .max_width = 6 },
        .{ .stream_id = 2, .survival_bps = 4_000, .max_width = 6 },
        .{ .stream_id = 3, .survival_bps = 9_500, .max_width = 6, .repetition_loop_veto = true },
    };
    var widths: [3]u16 = undefined;
    const summary = try bandit.allocateBatchVerifyWidths(&streams, 9, 500, &widths);

    try testing.expectEqual(@as(usize, 3), summary.streams_allocated);
    try testing.expectEqual(@as(u32, 9), summary.total_rows_used);
    // Stream 3 is repetition-vetoed -> locked strictly to W=1 (K=0).
    try testing.expectEqual(@as(u16, 1), widths[2]);
    // High-survival stream 1 must receive strictly more verify rows than low-survival stream 2.
    try testing.expect(widths[0] > widths[1]);
    try testing.expectEqual(@as(u16, 9), widths[0] + widths[1] + widths[2]);

    // Compare against uniform allocation (3, 3, 3) on streams 0..1 (stream 2 stays 1): (4, 4, 1).
    try testing.expect(summary.expected_tokens_bps > 60_000);
    try testing.expectError(error.InsufficientRowBudget, bandit.allocateBatchVerifyWidths(&streams, 2, 0, &widths));
}

test "atomic per-(hw_sig, model_sha) persistence round-trips and detects corruption or stale keys" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const home = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(home);
    const state_dir = try store.resolveStateDir(gpa, home, null);
    defer gpa.free(state_dir);
    try testing.expect(std.mem.endsWith(u8, state_dir, ".local/state/tensorfold/spec-bandit") or
        std.mem.endsWith(u8, state_dir, ".local\\state\\tensorfold\\spec-bandit"));

    const hw_sig = makeSig(0x12);
    const model_sha = makeSig(0x9A);
    const abi_tag: u64 = 0x2026_1221_0001;

    var b = try bandit.VerifyWidthBandit.init(.{ .max_k = 6 });
    const f = bandit.StepFeatures{ .accept_rate_bps = 8_500, .logit_margin_milli = 4_000 };
    try b.update(f, 0, 100_000, 0, 0);
    for (0..8) |_| try b.update(f, 3, 175_000, 3, 3);

    const snap = store.PersistedBanditState.fromBandit(&b, hw_sig, model_sha, abi_tag);
    try store.saveAtomic(io, state_dir, &snap);

    const loaded = store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag);
    try testing.expect(loaded == .loaded);
    try testing.expectEqual(@as(u8, 3), loaded.loaded.promoted_k);
    try testing.expectEqual(@as(u64, 100_000), loaded.loaded.native_floor_mtps);

    // Hardware or binary ABI change rejects persisted record as stale.
    const wrong_abi = store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag + 1);
    try testing.expectEqual(store.LoadOutcome.stale_key, wrong_abi);
    const wrong_hw = store.loadVerified(io, state_dir, makeSig(0xFE), model_sha, abi_tag);
    try testing.expectEqual(store.LoadOutcome.missing, wrong_hw);

    // Flipping one byte on disk fails SHA-256 verification cleanly as corrupt.
    const fname = store.stateFileName(hw_sig, model_sha);
    const fpath = try std.fs.path.join(gpa, &.{ state_dir, &fname });
    defer gpa.free(fpath);
    var raw = try std.Io.Dir.cwd().readFileAlloc(io, fpath, gpa, .limited(store.state_wire_bytes + 64));
    defer gpa.free(raw);
    raw[100] ^= 0x55;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fpath, .data = raw });
    try testing.expectEqual(store.LoadOutcome.corrupt, store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag));
}

test "startup native-floor gate promotes healthy winner and auto-rolls back on >10% regression" {
    var b_ok = try bandit.VerifyWidthBandit.init(.{ .max_k = 6, .startup_verify_rounds = 3 });
    b_ok.beginStartupVerify(100_000, 4);
    try testing.expectEqual(@as(u8, 4), b_ok.select(.{}, null, false).k);
    try testing.expectEqual(bandit.StartupGateOutcome.pending, b_ok.recordStartupVerifyRound(120_000, true));
    try testing.expectEqual(bandit.StartupGateOutcome.pending, b_ok.recordStartupVerifyRound(125_000, true));
    try testing.expectEqual(bandit.StartupGateOutcome.promoted, b_ok.recordStartupVerifyRound(130_000, true));
    try testing.expectEqual(bandit.FloorGateState.active_bandit, b_ok.floor_state);

    // >10% slower than native floor (85_000 < 90_000) triggers automatic rollback to K=0.
    var b_reg = try bandit.VerifyWidthBandit.init(.{ .max_k = 6, .startup_verify_rounds = 3 });
    b_reg.beginStartupVerify(100_000, 4);
    try testing.expectEqual(bandit.StartupGateOutcome.pending, b_reg.recordStartupVerifyRound(85_000, true));
    try testing.expectEqual(bandit.StartupGateOutcome.pending, b_reg.recordStartupVerifyRound(84_000, true));
    try testing.expectEqual(bandit.StartupGateOutcome.rolled_back, b_reg.recordStartupVerifyRound(86_000, true));
    try testing.expectEqual(bandit.FloorGateState.rolled_back_native, b_reg.floor_state);
    try testing.expectEqual(@as(u64, 1), b_reg.rollback_count);

    const after_rb = b_reg.select(.{ .accept_rate_bps = 9_500 }, null, false);
    try testing.expectEqual(@as(u8, 0), after_rb.k);
    try testing.expectEqual(bandit.WidthReason.startup_rolled_back_native, after_rb.reason);

    // Batch allocator also locks every stream to W=1 after rollback.
    const batch = [_]bandit.BatchStreamInput{.{ .stream_id = 7, .survival_bps = 9_000, .max_width = 6 }};
    var widths: [1]u16 = undefined;
    _ = try b_reg.allocateForBatch(&batch, 6, 100, &widths);
    try testing.expectEqual(@as(u16, 1), widths[0]);

    // Reference token mismatch rolls back immediately on the very first round.
    var b_tok = try bandit.VerifyWidthBandit.init(.{ .max_k = 6, .startup_verify_rounds = 4 });
    b_tok.beginStartupVerify(100_000, 3);
    try testing.expectEqual(bandit.StartupGateOutcome.rolled_back, b_tok.recordStartupVerifyRound(200_000, false));
    try testing.expectEqual(bandit.FloorGateState.rolled_back_native, b_tok.floor_state);
    _ = sa;
}

test "saveAtomic refuses preexisting staging files and symlinks and stays safe under concurrent writers" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const home = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(home);
    const state_dir = try store.resolveStateDir(gpa, home, null);
    defer gpa.free(state_dir);
    try std.Io.Dir.cwd().createDirPath(io, state_dir);

    const hw_sig = makeSig(0x34);
    const model_sha = makeSig(0x78);
    const abi_tag: u64 = 0x2026_1221_0002;
    var b = try bandit.VerifyWidthBandit.init(.{ .max_k = 6 });
    try b.update(.{ .accept_rate_bps = 8_000 }, 0, 120_000, 0, 0);
    const snap = store.PersistedBanditState.fromBandit(&b, hw_sig, model_sha, abi_tag);

    // Pre-existing regular staging file at candidate 0 must never be overwritten or truncated.
    const existing_path = try std.fs.path.join(gpa, &.{ state_dir, "staged-collide.tmp" });
    defer gpa.free(existing_path);
    const existing_bytes = "KEEP_PREEXISTING_STAGING_FILE";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = existing_path, .data = existing_bytes });

    const CollideHook = struct {
        fn pick(attempt: usize, buf: *[64]u8) []const u8 {
            return if (attempt == 0)
                std.fmt.bufPrint(buf, "staged-collide.tmp", .{}) catch unreachable
            else
                std.fmt.bufPrint(buf, "staged-clean-{d}.tmp", .{attempt}) catch unreachable;
        }
    };
    try store.saveAtomicWithHook(io, state_dir, &snap, CollideHook.pick);
    const kept = try std.Io.Dir.cwd().readFileAlloc(io, existing_path, gpa, .limited(1024));
    defer gpa.free(kept);
    try testing.expectEqualStrings(existing_bytes, kept);
    try testing.expect(store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag) == .loaded);

    // Pre-existing staging symlink to an unrelated sentinel must be refused via exclusive open.
    if (@import("builtin").os.tag != .windows) {
        const sentinel_path = try std.fs.path.join(gpa, &.{ home, "sentinel.txt" });
        defer gpa.free(sentinel_path);
        const sentinel_bytes = "UNRELATED_SENTINEL_MUST_STAY_UNTOUCHED";
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = sentinel_path, .data = sentinel_bytes });

        var sdir = try std.Io.Dir.cwd().openDir(io, state_dir, .{});
        defer sdir.close(io);
        try sdir.symLink(io, sentinel_path, "staged-link.tmp", .{});

        const LinkHook = struct {
            fn pick(attempt: usize, buf: *[64]u8) []const u8 {
                return if (attempt == 0)
                    std.fmt.bufPrint(buf, "staged-link.tmp", .{}) catch unreachable
                else
                    std.fmt.bufPrint(buf, "staged-after-link-{d}.tmp", .{attempt}) catch unreachable;
            }
        };
        try store.saveAtomicWithHook(io, state_dir, &snap, LinkHook.pick);

        const after_sentinel = try std.Io.Dir.cwd().readFileAlloc(io, sentinel_path, gpa, .limited(1024));
        defer gpa.free(after_sentinel);
        try testing.expectEqualStrings(sentinel_bytes, after_sentinel);
        try testing.expect(store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag) == .loaded);
    }

    // Concurrent writers hammering the same key must never collide or leave corrupt state.
    const WorkerCtx = struct {
        io: std.Io,
        dir: []const u8,
        hw: [32]u8,
        model: [32]u8,
        abi: u64,
        tid: u64,
        failed: *std.atomic.Value(bool),

        fn run(ctx: @This()) void {
            var local_b = bandit.VerifyWidthBandit.init(.{ .max_k = 6 }) catch {
                ctx.failed.store(true, .release);
                return;
            };
            for (0..20) |iter| {
                local_b.native_floor_mtps = 100_000 + ctx.tid * 1_000 + @as(u64, iter);
                const s = store.PersistedBanditState.fromBandit(&local_b, ctx.hw, ctx.model, ctx.abi);
                store.saveAtomic(ctx.io, ctx.dir, &s) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
            }
        }
    };

    var failed: std.atomic.Value(bool) = .init(false);
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .io = io,
            .dir = state_dir,
            .hw = hw_sig,
            .model = model_sha,
            .abi = abi_tag,
            .tid = @as(u64, i) + 1,
            .failed = &failed,
        }});
    }
    for (threads) |t| t.join();
    try testing.expect(!failed.load(.acquire));

    const final = store.loadVerified(io, state_dir, hw_sig, model_sha, abi_tag);
    try testing.expect(final == .loaded);
    try testing.expect(final.loaded.native_floor_mtps >= 101_000);
}
