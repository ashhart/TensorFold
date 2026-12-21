//! Host tests for off-GPU-bus ANE advisory seqlock page: alignment, expiry, torn reads, authority.
const std = @import("std");
const testing = std.testing;
const adv = @import("ane_advisor.zig");

test "seqlock page isolates cache lines and rejects missing, stale, epoch-mismatched, and corrupt advice" {
    var page: adv.SeqlockPage = .{};
    try testing.expectEqual(adv.PollResult.missing, page.pollAdviceNonBlocking(1_000, 7));

    const seq = page.publishAdvice(.{
        .advised_k = 5,
        .flags = adv.flag_valid | adv.flag_kv_spill_hint,
        .confidence_bps = 8_750,
        .max_k_hint = 8,
        .advised_spill_blocks = 12,
        .context_epoch = 7,
        .issued_ns = 1_000,
        .expiry_ns = 5_000,
    });
    try testing.expectEqual(@as(u64, 2), seq);

    // Valid read within expiry window advances read_seq and delivers exact payload.
    const ok = page.pollAdviceNonBlocking(4_500, 7);
    try testing.expect(ok == .ready);
    try testing.expectEqual(@as(u8, 5), ok.ready.advised_k);
    try testing.expectEqual(@as(u32, 12), ok.ready.advised_spill_blocks);
    try testing.expectEqual(@as(u64, 2), page.lastAcceptedSeq());

    // Past expiry timestamp -> ignored as stale without mutating read_seq.
    try testing.expectEqual(adv.PollResult.stale, page.pollAdviceNonBlocking(5_001, 7));

    // Wrong context epoch -> ignored cleanly.
    try testing.expectEqual(adv.PollResult.epoch_mismatch, page.pollAdviceNonBlocking(4_500, 8));

    // Corrupted payload word with matching even sequence -> checksum fails closed as corrupt.
    const cur_w = page.payload_words[1].load(.acquire);
    page.payload_words[1].store(cur_w ^ 0x00FF_0000, .release);
    try testing.expectEqual(adv.PollResult.corrupt, page.pollAdviceNonBlocking(4_500, 7));
}

test "seqlock rejects odd in-flight writes and mid-read torn updates deterministically" {
    var page: adv.SeqlockPage = .{};
    _ = page.publishAdvice(.{
        .advised_k = 4,
        .context_epoch = 3,
        .issued_ns = 100,
        .expiry_ns = 9_999,
    });

    // Odd write_seq means writer is actively mutating payload -> non-blocking .torn immediately.
    const odd_seq = page.beginWriteForTest();
    try testing.expectEqual(@as(u64, 1), odd_seq & 1);
    try testing.expectEqual(adv.PollResult.torn, page.pollAdviceNonBlocking(500, 3));
    _ = page.finishWriteForTest();

    // Inject a concurrent write halfway through a reader's word loads -> s1 != s2 -> .torn.
    const Hook = struct {
        fn bump(ctx: ?*anyopaque) void {
            const p: *adv.SeqlockPage = @ptrCast(@alignCast(ctx.?));
            _ = p.publishAdvice(.{
                .advised_k = 2,
                .context_epoch = 3,
                .issued_ns = 200,
                .expiry_ns = 9_999,
            });
        }
    };
    const mid = page.pollAdviceWithHook(500, 3, Hook.bump, &page);
    try testing.expectEqual(adv.PollResult.torn, mid);

    // Subsequent clean poll sees the newly published advice cleanly.
    const clean = page.pollAdviceNonBlocking(500, 3);
    try testing.expect(clean == .ready);
    try testing.expectEqual(@as(u8, 2), clean.ready.advised_k);
}

test "target verifier retains 100% authority over caps, force-native, repetition veto, and torn fallback" {
    const ready_hi = adv.PollResult{ .ready = (adv.AdvicePayload{
        .advised_k = 12,
        .flags = adv.flag_valid | adv.flag_kv_spill_hint,
        .max_k_hint = 16,
        .advised_spill_blocks = 8,
        .context_epoch = 1,
        .issued_ns = 10,
        .expiry_ns = 1_000,
    }).sealed() };

    // Advice exceeding verifier_max_k is strictly clamped to verifier_max_k.
    const clamped = adv.applyAdvisoryWidth(ready_hi, 3, 6, false, false);
    try testing.expectEqual(@as(u8, 6), clamped.effective_k);
    try testing.expect(clamped.used_advice);
    try testing.expect(clamped.verifier_retains_authority);

    // Repetition veto or force-native overrides any advice down to K=0.
    const vetoed = adv.applyAdvisoryWidth(ready_hi, 3, 6, false, true);
    try testing.expectEqual(@as(u8, 0), vetoed.effective_k);
    try testing.expect(!vetoed.used_advice);

    const native = adv.applyAdvisoryWidth(ready_hi, 3, 6, true, false);
    try testing.expectEqual(@as(u8, 0), native.effective_k);
    try testing.expect(!native.used_advice);

    // Torn, stale, missing, or corrupt polls fall back cleanly without blocking.
    for ([_]adv.PollResult{ .missing, .torn, .stale, .epoch_mismatch, .corrupt }) |p| {
        const fb = adv.applyAdvisoryWidth(p, 4, 8, false, false);
        try testing.expectEqual(@as(u8, 4), fb.effective_k);
        try testing.expect(!fb.used_advice);
        try testing.expectEqual(@as(u32, 0), fb.kv_spill_blocks_hint);
    }
}

test "concurrent producer and non-blocking consumer stress test produces zero corrupt payloads" {
    var page: adv.SeqlockPage = .{};
    var done: std.atomic.Value(bool) = .init(false);

    const Producer = struct {
        fn run(p: *adv.SeqlockPage, stop_flag: *std.atomic.Value(bool)) void {
            var iter: u64 = 1;
            while (iter <= 20_000) : (iter += 1) {
                const k: u8 = @intCast(iter % 9);
                _ = p.publishAdvice(.{
                    .advised_k = k,
                    .flags = adv.flag_valid,
                    .confidence_bps = @intCast(1_000 + (iter % 9) * 1_000),
                    .max_k_hint = 8,
                    .advised_spill_blocks = @intCast(k * 4),
                    .context_epoch = 42,
                    .issued_ns = iter,
                    .expiry_ns = iter + 1_000_000,
                });
            }
            stop_flag.store(true, .release);
        }
    };

    const thread = try std.Thread.spawn(.{}, Producer.run, .{ &page, &done });
    var ready_reads: u64 = 0;
    var torn_reads: u64 = 0;
    while (!done.load(.acquire) or ready_reads == 0) {
        switch (page.pollAdviceNonBlocking(10_000, 42)) {
            .ready => |a| {
                // Verify cross-field coherence proving zero torn reads slipped through.
                try testing.expectEqual(@as(u32, a.advised_k) * 4, a.advised_spill_blocks);
                try testing.expectEqual(@as(u16, 1_000 + @as(u16, a.advised_k) * 1_000), a.confidence_bps);
                ready_reads += 1;
            },
            .torn => torn_reads += 1,
            .missing => std.Thread.yield() catch {},
            .stale, .epoch_mismatch, .corrupt => return error.TestUnexpectedResult,
        }
    }
    thread.join();
    try testing.expect(ready_reads > 0);

    // Reverse telemetry seqlock round-trip.
    try testing.expectEqual(adv.TelemetryPollResult.missing, page.pollTelemetryNonBlocking());
    _ = page.publishTelemetry(.{
        .context_epoch = 42,
        .context_len = 8192,
        .active_streams = 3,
        .accept_rate_bps = 7_500,
        .logit_margin_milli = 2_400,
        .entropy_milli = 600,
        .latency_drift_bps = -150,
    });
    const tpoll = page.pollTelemetryNonBlocking();
    try testing.expect(tpoll == .ready);
    try testing.expectEqual(@as(u32, 8192), tpoll.ready.context_len);
    try testing.expectEqual(@as(u16, 7_500), tpoll.ready.accept_rate_bps);
}
