//! Tests for GPU sleep/wake lifecycle state machine and safe NVMe KV spill guard.
const std = @import("std");
const msw = @import("model_sleep_wake.zig");

const gib: u64 = 1 << 30;

test "sleep wake: terminal wake paths release waiter scratch before the next cycle" {
    var counting = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var sm = msw.SleepWakeMachine.init(counting.allocator(), .{ .disconnect_policy = .rollback_to_sleep });
    defer sm.deinit();
    try sm.beginWarmup();
    try sm.finishWarmup();
    try sm.sleepToHost();
    const End = enum { complete, rollback, disconnect, timeout, fault };
    for (0..3) |_| {
        for (std.enums.values(End)) |ending| {
            const generation = try sm.beginWake(0, 100);
            for (1..64) |client| _ = try sm.joinWake(client);
            try std.testing.expect(counting.allocated_bytes > counting.freed_bytes);
            switch (ending) {
                .complete => {
                    try std.testing.expectEqual(msw.WakeCompletion.resident, try sm.completeWake(generation, 110));
                    try sm.sleepToHost();
                },
                .rollback => try sm.rollbackWake(generation, .to_origin),
                .disconnect => {
                    for (0..64) |client| _ = sm.disconnectWakeWaiter(client);
                    try std.testing.expectEqual(msw.WakeCompletion.rolled_back, try sm.completeWake(generation, 110));
                },
                .timeout => try std.testing.expect(sm.expireWakeIfStalled(110, 10)),
                .fault => {
                    try sm.markFaulted();
                    try sm.resetFromFault();
                    try sm.beginWarmup();
                    try sm.finishWarmup();
                    try sm.sleepToHost();
                },
            }
            try std.testing.expect(sm.health().healthy_invariant_ok);
            try std.testing.expectEqual(@as(usize, 0), counting.allocated_bytes - counting.freed_bytes);
        }
    }
}

fn sampleKey(slot: []const u8, rev: []const u8, layout: []const u8, gear: []const u8) msw.SpillKey {
    return .{
        .slot_hash = msw.hashBytes(slot),
        .binding = .{
            .weight_revision_hash = msw.hashBytes(rev),
            .kv_layout_hash = msw.hashBytes(layout),
            .loop_gear_tag = msw.hashTag(gear),
        },
    };
}

test "sleep wake: strict transition table covers all 8 states and blocks illegal jumps" {
    try std.testing.expect(msw.canTransition(.unloaded, .warming));
    try std.testing.expect(msw.canTransition(.warming, .resident));
    try std.testing.expect(msw.canTransition(.resident, .draining));
    try std.testing.expect(msw.canTransition(.draining, .sleeping_host));
    try std.testing.expect(msw.canTransition(.draining, .sleeping_disk));
    try std.testing.expect(msw.canTransition(.sleeping_host, .waking));
    try std.testing.expect(msw.canTransition(.sleeping_disk, .waking));
    try std.testing.expect(msw.canTransition(.waking, .resident));
    try std.testing.expect(msw.canTransition(.waking, .sleeping_host));
    try std.testing.expect(msw.canTransition(.waking, .sleeping_disk));
    try std.testing.expect(msw.canTransition(.faulted, .unloaded));

    // Illegal jumps must be refused.
    try std.testing.expect(!msw.canTransition(.unloaded, .resident));
    try std.testing.expect(!msw.canTransition(.unloaded, .waking));
    try std.testing.expect(!msw.canTransition(.sleeping_host, .resident));
    try std.testing.expect(!msw.canTransition(.sleeping_disk, .resident));
    try std.testing.expect(!msw.canTransition(.faulted, .resident));
    try std.testing.expect(!msw.canTransition(.faulted, .waking));
    try std.testing.expect(!msw.canTransition(.resident, .waking));
}

test "sleep wake: drain guards active requests and disk spill admission before sleep" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{});
    defer sm.deinit();

    try std.testing.expectEqual(msw.LifecycleState.unloaded, sm.state);
    try std.testing.expect(!sm.health().ready_for_inference);

    try sm.beginWarmup();
    try sm.finishWarmup();
    try std.testing.expectEqual(msw.LifecycleState.resident, sm.state);
    try std.testing.expect(sm.health().ready_for_inference);
    try std.testing.expect(sm.health().healthy_invariant_ok);

    // Active request blocks immediate sleep until drained.
    try sm.beginRequest();
    try std.testing.expectError(error.ActiveRequests, sm.sleepToHost());
    try std.testing.expectError(error.ActiveRequests, sm.sleepToDisk(true));

    // Disk drain refuses commit when spill admission is denied, preserving recoverable draining state.
    try sm.beginDrain(.sleeping_disk);
    try std.testing.expectEqual(msw.LifecycleState.draining, sm.state);
    try std.testing.expectError(error.NotResident, sm.beginRequest());
    try std.testing.expectError(error.ActiveRequests, sm.completeDrain(true));
    try sm.endRequest();
    try std.testing.expectError(error.SpillNotAdmitted, sm.completeDrain(false));
    try std.testing.expectEqual(msw.LifecycleState.draining, sm.state);
    try sm.cancelDrain();
    try std.testing.expectEqual(msw.LifecycleState.resident, sm.state);

    // Host drain and host-to-disk demotion honor spill admission cleanly.
    try sm.beginDrain(.sleeping_host);
    try sm.completeDrain(false);
    try std.testing.expectEqual(msw.LifecycleState.sleeping_host, sm.state);
    try std.testing.expect(sm.health().accepts_requests);
    try std.testing.expect(sm.health().healthy_invariant_ok);

    try std.testing.expectError(error.SpillNotAdmitted, sm.demoteHostToDisk(false));
    try sm.demoteHostToDisk(true);
    try std.testing.expectEqual(msw.LifecycleState.sleeping_disk, sm.state);
}

test "sleep wake: finishWarmup and unload cannot bypass wake or drain fencing" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{});
    defer sm.deinit();

    try sm.beginWarmup();
    try sm.finishWarmup();

    // finishWarmup must fail during draining without clearing drain_target.
    try sm.beginDrain(.sleeping_host);
    try std.testing.expectError(error.InvalidTransition, sm.finishWarmup());
    try std.testing.expectEqual(msw.LifecycleState.draining, sm.state);
    try sm.completeDrain(false);

    // finishWarmup and unload must fail during waking without disturbing wake metadata.
    const g = try sm.beginWake(10, 100);
    try std.testing.expectError(error.InvalidTransition, sm.finishWarmup());
    try std.testing.expectError(error.InvalidTransition, sm.unload());
    try std.testing.expectEqual(msw.LifecycleState.waking, sm.state);
    try std.testing.expect(sm.health().healthy_invariant_ok);
    try std.testing.expectEqual(msw.WakeCompletion.resident, try sm.completeWake(g, 110));
    try std.testing.expect(sm.health().healthy_invariant_ok);
}

test "sleep wake: mid-wake disconnect with complete_wake finishes cleanly for next request" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{ .disconnect_policy = .complete_wake });
    defer sm.deinit();

    try sm.beginWarmup();
    try sm.finishWarmup();
    try sm.sleepToHost();

    // Client 1 starts wake, then disconnects mid-wake before GPU remap finishes.
    const gen1 = try sm.beginWake(101, 1000);
    try std.testing.expectEqual(msw.LifecycleState.waking, sm.state);
    try std.testing.expect(!sm.health().ready_for_inference);
    try std.testing.expect(sm.health().accepts_requests);

    try std.testing.expect(sm.disconnectWakeWaiter(101) == .keep_waking);
    try std.testing.expectEqual(msw.LifecycleState.waking, sm.state);
    try std.testing.expect(sm.health().healthy_invariant_ok);

    // A new client arriving mid-wake attaches cleanly to the same in-flight wake.
    try std.testing.expectEqual(gen1, try sm.joinWake(202));
    try std.testing.expectEqual(msw.WakeCompletion.resident, try sm.completeWake(gen1, 1050));
    try std.testing.expectEqual(msw.LifecycleState.resident, sm.state);
    try std.testing.expect(sm.health().ready_for_inference);

    // Subsequent requests are immediately accepted (never stuck rejecting while healthy).
    try sm.beginRequest();
    try sm.endRequest();
    try std.testing.expectEqual(@as(u64, 1), sm.stats.wakes_completed);
    try std.testing.expectEqual(@as(u64, 1), sm.stats.mid_wake_disconnects);
}

test "sleep wake: disconnect rollback token prevents revived waiter from being dropped" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{ .disconnect_policy = .rollback_to_sleep });
    defer sm.deinit();

    try sm.beginWarmup();
    try sm.finishWarmup();
    try sm.sleepToDisk(true);

    // Two clients wait; disconnecting only the first must NOT cancel the second.
    const gen1 = try sm.beginWake(1, 500);
    try std.testing.expectEqual(gen1, try sm.joinWake(2));
    try std.testing.expect(sm.disconnectWakeWaiter(1) == .keep_waking);
    try std.testing.expect(sm.health().accepts_requests);

    // Disconnecting the last waiter issues a cancel token; a new join supersedes it.
    const tok1 = sm.disconnectWakeWaiter(2).begin_rollback;
    try std.testing.expect(!sm.health().ready_for_inference);
    try std.testing.expect(sm.health().healthy_invariant_ok);
    try std.testing.expectEqual(gen1, try sm.joinWake(3));

    // Late disconnect rollback for tok1 is refused so revived waiter 3 stays intact.
    try std.testing.expectError(error.RollbackSuperseded, sm.commitDisconnectRollback(gen1, tok1));
    try std.testing.expectEqual(msw.LifecycleState.waking, sm.state);
    try std.testing.expect(sm.health().accepts_requests);

    // If waiter 3 also disconnects, a fresh tok2 is issued; stale tok1 stays rejected, tok2 commits.
    const tok2 = sm.disconnectWakeWaiter(3).begin_rollback;
    try std.testing.expect(tok2 != tok1);
    try std.testing.expectError(error.RollbackSuperseded, sm.commitDisconnectRollback(gen1, tok1));
    try sm.commitDisconnectRollback(gen1, tok2);
    try std.testing.expectEqual(msw.LifecycleState.sleeping_disk, sm.state);
    try std.testing.expect(sm.health().accepts_requests);

    // Stale completion from gen1 is rejected; a fresh wake gen2 succeeds cleanly.
    const gen2 = try sm.beginWake(4, 600);
    try std.testing.expect(gen2 > gen1);
    try std.testing.expectError(error.StaleGeneration, sm.completeWake(gen1, 610));
    try std.testing.expectEqual(msw.WakeCompletion.resident, try sm.completeWake(gen2, 620));
    try sm.beginRequest();
    try sm.endRequest();
}

test "sleep wake: stalled wake timeout and fault recovery reset cleanly" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{ .disconnect_policy = .complete_wake });
    defer sm.deinit();

    try sm.beginWarmup();
    try sm.finishWarmup();
    try sm.sleepToHost();

    const gen1 = try sm.beginWake(7, 1000);
    try std.testing.expect(!sm.expireWakeIfStalled(1500, 1000));
    try std.testing.expect(sm.expireWakeIfStalled(2500, 1000));
    try std.testing.expectEqual(msw.LifecycleState.sleeping_host, sm.state);
    try std.testing.expectEqual(@as(u64, 1), sm.stats.wake_timeouts);

    // A new wake starts at a newer generation so late callbacks from gen1 cannot race.
    const gen2 = try sm.beginWake(8, 2600);
    try std.testing.expectError(error.StaleGeneration, sm.completeWake(gen1, 2650));
    try sm.rollbackWake(gen2, .to_faulted);
    try std.testing.expectEqual(msw.LifecycleState.faulted, sm.state);
    try std.testing.expect(!sm.health().live);
    try std.testing.expect(!sm.health().accepts_requests);

    // Faulted state blocks wake until explicit resetFromFault.
    try std.testing.expectError(error.InvalidTransition, sm.beginWake(9, 2700));
    try sm.resetFromFault();
    try std.testing.expectEqual(msw.LifecycleState.unloaded, sm.state);
    try std.testing.expect(sm.health().live);
    try std.testing.expect(sm.health().healthy_invariant_ok);
}

test "nvme spill: refuses tmpfs, ramfs, rotational HDD, low free space, and opt-out preemption" {
    const good_nvme: msw.SpillTarget = .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 64 * gib };
    const default_pol: msw.SpillPolicy = .{ .min_free_headroom_bytes = 4 * gib, .max_spill_bytes = 32 * gib };

    // Filesystem magic classification aligns with Linux statfs magics.
    try std.testing.expectEqual(msw.FilesystemKind.tmpfs, msw.classifyLinuxFsMagic(0x01021994));
    try std.testing.expectEqual(msw.FilesystemKind.ramfs, msw.classifyLinuxFsMagic(0x858458f6));
    try std.testing.expectEqual(msw.FilesystemKind.ramfs, msw.classifyLinuxFsMagic(0xffffffff_858458f6));
    try std.testing.expectEqual(msw.FilesystemKind.ext4, msw.classifyLinuxFsMagic(0xef53));

    try std.testing.expectEqual(
        msw.AdmissionDenial.tmpfs_refused,
        msw.evaluateAdmission(default_pol, .{ .fs_kind = .tmpfs, .media = .nvme, .free_bytes = 64 * gib }, 0, gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.ramfs_refused,
        msw.evaluateAdmission(default_pol, .{ .fs_kind = .ramfs, .media = .nvme, .free_bytes = 64 * gib }, 0, gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.rotational_hdd_refused,
        msw.evaluateAdmission(default_pol, .{ .fs_kind = .ext4, .media = .rotational_hdd, .free_bytes = 64 * gib }, 0, gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.non_local_fs_refused,
        msw.evaluateAdmission(default_pol, .{ .fs_kind = .nfs, .media = .network, .free_bytes = 64 * gib }, 0, gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.insufficient_free_space,
        msw.evaluateAdmission(default_pol, .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 5 * gib }, 0, 2 * gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.spill_cap_exceeded,
        msw.evaluateAdmission(default_pol, good_nvme, 30 * gib, 4 * gib, .explicit_sleep).denied,
    );
    try std.testing.expectEqual(
        msw.AdmissionDenial.byte_overflow,
        msw.evaluateAdmission(default_pol, good_nvme, 0, std.math.maxInt(u64), .explicit_sleep).denied,
    );

    // store_on_preemption is opt-in (off by default).
    try std.testing.expectEqual(
        msw.AdmissionDenial.preemption_spill_disabled,
        msw.evaluateAdmission(default_pol, good_nvme, 0, gib, .preemption).denied,
    );
    var opt_in = default_pol;
    opt_in.store_on_preemption = true;
    try std.testing.expect(msw.evaluateAdmission(opt_in, good_nvme, 0, gib, .preemption) == .allowed);
}

test "nvme spill: repeated stores debit cumulative free-space budget and honor headroom" {
    const a = std.testing.allocator;
    var guard = msw.SpillGuard.init(a, .{ .min_free_headroom_bytes = 100, .max_spill_bytes = 0 }, .{
        .fs_kind = .ext4,
        .media = .nvme,
        .free_bytes = 1000,
    });
    defer guard.deinit();

    // Each 236-byte payload encodes to a 400-byte frame (164-byte header + 236-byte payload).
    const payload: [236]u8 = @splat(0x42);
    const k1 = sampleKey("s1", "r1", "l1", "g1");
    const k2 = sampleKey("s2", "r1", "l1", "g1");
    const k3 = sampleKey("s3", "r1", "l1", "g1");

    try std.testing.expect((try guard.store(k1, &payload, .explicit_sleep)) == .stored);
    try std.testing.expectEqual(@as(u64, 600), guard.remainingFreeBytes());
    try std.testing.expect((try guard.store(k2, &payload, .explicit_sleep)) == .stored);
    try std.testing.expectEqual(@as(u64, 200), guard.remainingFreeBytes());

    // Third 400-byte store would exceed 1000-byte budget and 100-byte headroom -> denied.
    try std.testing.expectEqual(
        msw.AdmissionDenial.insufficient_free_space,
        (try guard.store(k3, &payload, .explicit_sleep)).denied,
    );

    // Overwriting k2 credits its prior 400 bytes: 500-byte frame leaves exact 100-byte headroom.
    const big_ok: [336]u8 = @splat(0x55);
    try std.testing.expect((try guard.store(k2, &big_ok, .explicit_sleep)) == .stored);
    try std.testing.expectEqual(@as(u64, 100), guard.remainingFreeBytes());

    // Overwriting k2 with 501 bytes violates headroom -> denied and prior k2 stays intact.
    const big_over: [337]u8 = @splat(0x66);
    try std.testing.expectEqual(
        msw.AdmissionDenial.insufficient_free_space,
        (try guard.store(k2, &big_over, .explicit_sleep)).denied,
    );
    try std.testing.expectEqualSlices(u8, &big_ok, guard.load(k2).hit);

    // Evicting k1 restores 400 bytes of budget so k3 now succeeds.
    try std.testing.expect(guard.evict(k1.slot_hash));
    try std.testing.expectEqual(@as(u64, 500), guard.remainingFreeBytes());
    try std.testing.expect((try guard.store(k3, &payload, .explicit_sleep)) == .stored);
    try std.testing.expectEqual(@as(u64, 100), guard.remainingFreeBytes());
}

test "nvme spill: binds keys to weight revision, kv layout, and loop gear tag" {
    const a = std.testing.allocator;
    var guard = msw.SpillGuard.init(a, .{ .min_free_headroom_bytes = 4096 }, .{
        .fs_kind = .ext4,
        .media = .nvme,
        .free_bytes = 64 * gib,
    });
    defer guard.deinit();

    const k_v1 = sampleKey("conv-42", "weights-sha-v1", "kv-bf16-gqa8", "gear-2");
    const payload = "exact-kv-block-bytes-0123456789";

    try std.testing.expect((try guard.store(k_v1, payload, .explicit_sleep)) == .stored);
    try std.testing.expectEqualStrings(payload, guard.load(k_v1).hit);

    // Changing weight revision invalidates hit and auto-quarantines stale entry.
    const k_new_weights = sampleKey("conv-42", "weights-sha-v2", "kv-bf16-gqa8", "gear-2");
    try std.testing.expectEqual(msw.MissReason.stale_binding, guard.load(k_new_weights).miss);
    try std.testing.expectEqual(@as(u64, 1), guard.stats.quarantined_stale);
    try std.testing.expectEqual(@as(u64, 0), guard.stats.spilled_bytes);

    // Changing kv_layout_hash also misses cleanly and evacuates stale entry.
    _ = try guard.store(k_v1, payload, .explicit_sleep);
    const k_new_layout = sampleKey("conv-42", "weights-sha-v1", "kv-fp8-gqa8", "gear-2");
    try std.testing.expectEqual(msw.MissReason.stale_binding, guard.load(k_new_layout).miss);
    try std.testing.expectEqual(@as(u64, 2), guard.stats.quarantined_stale);

    // Changing loop_gear_tag also misses cleanly and evacuates stale entry.
    _ = try guard.store(k_v1, payload, .explicit_sleep);
    const k_new_gear = sampleKey("conv-42", "weights-sha-v1", "kv-bf16-gqa8", "gear-3");
    try std.testing.expectEqual(msw.MissReason.stale_binding, guard.load(k_new_gear).miss);
    try std.testing.expectEqual(@as(u64, 3), guard.stats.quarantined_stale);
}

test "nvme spill: torn, truncated, and corrupted frames recover as clean cache misses" {
    const a = std.testing.allocator;
    var guard = msw.SpillGuard.init(a, .{ .min_free_headroom_bytes = 4096 }, .{
        .fs_kind = .xfs,
        .media = .nvme,
        .free_bytes = 64 * gib,
    });
    defer guard.deinit();

    const key = sampleKey("session-7", "rev-1", "layout-1", "gear-1");
    const payload = "kv-page-payload-data-for-torn-recovery-test";
    const full_frame = try msw.encodeFrame(a, key, payload);
    defer a.free(full_frame);

    try guard.putRawFrame(key.slot_hash, full_frame[0..32]);
    try std.testing.expectEqual(msw.MissReason.torn_header, guard.load(key).miss);
    try std.testing.expectEqual(@as(u64, 1), guard.stats.quarantined_torn);
    try std.testing.expectEqual(@as(u64, 0), guard.stats.spilled_bytes);

    try guard.putRawFrame(key.slot_hash, full_frame[0 .. full_frame.len - 5]);
    try std.testing.expectEqual(msw.MissReason.torn_payload, guard.load(key).miss);
    try std.testing.expectEqual(@as(u64, 2), guard.stats.quarantined_torn);

    const bad_payload = try a.dupe(u8, full_frame);
    defer a.free(bad_payload);
    bad_payload[bad_payload.len - 1] ^= 0xff;
    try guard.putRawFrame(key.slot_hash, bad_payload);
    try std.testing.expectEqual(msw.MissReason.checksum_mismatch, guard.load(key).miss);
    try std.testing.expectEqual(@as(u64, 3), guard.stats.quarantined_torn);

    const bad_hdr = try a.dupe(u8, full_frame);
    defer a.free(bad_hdr);
    bad_hdr[20] ^= 0x55;
    try guard.putRawFrame(key.slot_hash, bad_hdr);
    try std.testing.expectEqual(msw.MissReason.header_corrupt, guard.load(key).miss);
    try std.testing.expectEqual(@as(u64, 4), guard.stats.quarantined_torn);

    // After quarantine, storing a fresh entry succeeds cleanly with no lingering failure.
    try std.testing.expect((try guard.store(key, payload, .explicit_sleep)) == .stored);
    try std.testing.expectEqualStrings(payload, guard.load(key).hit);
}

test "sleep wake and nvme spill: torn wake falls back to cold warmup cleanly" {
    const a = std.testing.allocator;
    var sm = msw.SleepWakeMachine.init(a, .{ .disconnect_policy = .rollback_to_sleep });
    defer sm.deinit();

    try sm.beginWarmup();
    try sm.abortWarmup();
    try std.testing.expectEqual(msw.LifecycleState.unloaded, sm.state);
    try sm.beginWarmup();
    try sm.finishWarmup();

    var guard = msw.SpillGuard.init(a, .{ .min_free_headroom_bytes = 4096 }, .{
        .fs_kind = .ext4,
        .media = .nvme,
        .free_bytes = 64 * gib,
    });
    defer guard.deinit();

    const key = sampleKey("slot-wake", "rev-a", "layout-a", "gear-1");
    try std.testing.expect((try guard.store(key, "resident-kv-snapshot", .explicit_sleep)) == .stored);
    try sm.sleepToDisk(true);

    // Simulate torn disk file on wake -> cache miss quarantines file and wakes cleanly via cold load.
    try guard.putRawFrame(key.slot_hash, "bad-magic-short");
    const g = try sm.beginWake(3, 200);
    try std.testing.expectEqual(msw.MissReason.torn_header, guard.load(key).miss);
    try sm.rollbackWake(g, .to_unloaded);
    try std.testing.expectEqual(msw.LifecycleState.unloaded, sm.state);
    try sm.beginWarmup();
    try sm.finishWarmup();
    try std.testing.expect(sm.health().ready_for_inference);
    try std.testing.expect(sm.health().healthy_invariant_ok);
}

fn oomProbe(allocator: std.mem.Allocator) !void {
    var sm = msw.SleepWakeMachine.init(allocator, .{ .disconnect_policy = .rollback_to_sleep });
    defer sm.deinit();
    try sm.beginWarmup();
    try sm.finishWarmup();
    try sm.sleepToDisk(true);
    const g = try sm.beginWake(1, 10);
    _ = try sm.joinWake(2);
    _ = sm.disconnectWakeWaiter(1);
    _ = try sm.completeWake(g, 20);

    var guard = msw.SpillGuard.init(allocator, .{ .min_free_headroom_bytes = 64 }, .{
        .fs_kind = .ext4,
        .media = .nvme,
        .free_bytes = gib,
    });
    defer guard.deinit();
    const key = sampleKey("s", "r", "l", "g");
    _ = try guard.store(key, "payload", .explicit_sleep);
    _ = guard.load(key);
}

test "sleep wake and nvme spill: zero leaks under exhaustive OOM injection" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomProbe, .{});
}
