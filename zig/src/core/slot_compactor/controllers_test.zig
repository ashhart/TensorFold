const std = @import("std");
const t = std.testing;
const sc = @import("root.zig");
const h = @import("test_helpers.zig");

fn slaPolicy() sc.SlaPolicy {
    return .{
        .max_tenants = 8,
        .base_step_us = 1_000,
        .per_decode_token_us = 500,
        .per_prefill_token_us = 10,
        .default_itl_budget_us = 25_000,
        .max_prefill_tokens_per_step = 4_096,
    };
}

fn tenantQuota(id: u64, itl_us: u32, guaranteed_decodes: u16) sc.TenantQuota {
    return .{
        .tenant_id = id,
        .max_slots = 4,
        .max_kv_pages = 80,
        .max_decode_itl_us = itl_us,
        .guaranteed_decode_slots = guaranteed_decodes,
        .weight = 1,
    };
}

test "public root exports compile cleanly" {
    t.refAllDecls(sc);
}

test "preemption keeps uncommitted prefills ahead of exact-fit committed prefills" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var uncommitted = h.request(1, .prefill);
    uncommitted.priority_rank = 10;
    uncommitted.kv_pages_held = 8;
    var committed = h.request(2, .prefill);
    committed.priority_rank = 1;
    committed.committed_tokens = 6;
    committed.kv_pages_held = 4;
    _ = try table.admit(uncommitted);
    _ = try table.admit(committed);
    var receipts: [6]sc.PreemptReceipt = undefined;
    const summary = try table.preemptForMemory(4, &receipts);
    try t.expectEqual(@as(u16, 1), summary.victim_count);
    try t.expectEqual(@as(u64, 1), receipts[0].request_id);
    try t.expectEqual(@as(u64, 6), table.get(2).?.committed_tokens);
}

test "compactDense rejects corrupted slot index without partial mutation" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    _ = try table.admit(h.request(1, .prefill));
    _ = try table.admit(h.request(2, .decode));
    try table.finish(1);
    table.slots[1].?.slot_id = 0;
    const before = h.Snapshot.take(&table);
    var moves: [6]sc.SlotMove = @splat(.{ .request_id = 99, .from = 99, .to = 99 });
    const moves_before = moves;
    try t.expectError(error.SlotIndexMismatch, table.compactDense(&moves));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    try t.expectEqualDeep(moves_before, moves);
}

test "sla policy and tenant quota reject invalid boundaries before allocation" {
    const bad_policies = .{
        .{ "max_tenants", 0, error.InvalidTenantCount },
        .{ "max_tenants", 257, error.InvalidTenantCount },
        .{ "per_decode_token_us", 0, error.InvalidDecodeLatency },
        .{ "per_prefill_token_us", 0, error.InvalidPrefillLatency },
        .{ "default_itl_budget_us", 0, error.InvalidItlBudget },
        .{ "default_itl_budget_us", 999, error.InvalidItlBudget },
        .{ "max_prefill_tokens_per_step", 0, error.InvalidPrefillCap },
    };
    inline for (bad_policies) |case| {
        var p = slaPolicy();
        @field(p, case[0]) = case[1];
        try t.expectError(case[2], sc.SlaGuard.init(t.failing_allocator, p));
    }
    var guard = try sc.SlaGuard.init(t.allocator, slaPolicy());
    defer guard.deinit();
    const bad_quotas = .{
        .{ "max_slots", 0, error.InvalidSlotQuota },
        .{ "max_slots", 257, error.InvalidSlotQuota },
        .{ "max_kv_pages", 0, error.InvalidPageQuota },
        .{ "max_decode_itl_us", 999, error.InvalidItlBudget },
        .{ "guaranteed_decode_slots", 5, error.InvalidDecodeGuarantee },
        .{ "weight", 0, error.InvalidWeight },
    };
    inline for (bad_quotas) |case| {
        var q = tenantQuota(1, 5_000, 1);
        @field(q, case[0]) = case[1];
        try t.expectError(case[2], guard.registerTenant(q));
    }
}

test "multi-tenant sla guard protects decode ITL during a 128K prefill flood" {
    var tp = h.policy();
    tp.max_slots = 8;
    tp.reserved_decode_slots = 2;
    tp.max_step_tokens = 2_060;
    tp.prefill_chunk_cap_tokens = 2_048;
    tp.kv_page_capacity = 200;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    var guard = try sc.SlaGuard.init(t.allocator, slaPolicy());
    defer guard.deinit();
    try guard.registerTenant(tenantQuota(10, 7_000, 2));
    try guard.registerTenant(tenantQuota(20, 40_000, 0));
    _ = try guard.admitChecked(&table, 10, h.request(1, .decode));
    _ = try guard.admitChecked(&table, 10, h.request(2, .decode));
    var flood = h.request(3, .prefill);
    flood.total_prompt_tokens = 131_072;
    flood.kv_pages_held = 40;
    _ = try guard.admitChecked(&table, 20, flood);
    var actions: [8]sc.StepAction = undefined;
    var steps: u32 = 0;
    while (table.get(3).?.committed_tokens < 131_072) : (steps += 1) {
        const res = try guard.planSlaGuardedStep(&table, &actions);
        try t.expectEqual(@as(u32, 7_000), res.budget.effective_itl_budget_us);
        try t.expect(res.estimated_step_us <= 7_000);
        try t.expectEqual(@as(u16, 2), res.plan.decode_count);
        try t.expect(res.prefill_tokens_planned <= 500);
        try t.expect(res.throttled_prefill_tokens > 0 or table.get(3).?.total_prompt_tokens - table.get(3).?.committed_tokens <= 500);
        for (actions[0..res.plan.action_count]) |act| {
            try table.commitTokens(act.request_id, act.token_count, @splat(@truncate(steps)));
        }
    }
    try t.expectEqual(@as(u64, 131_072), table.get(3).?.committed_tokens);
    try t.expectEqual(@as(u32, 263), steps);
    try t.expect(guard.counters.throttled_steps >= 262);
    try t.expect(guard.tenantUsage(10).?.sla_throttled_steps >= 262);
}

test "sla guard enforces tenant quotas decode headroom and admission ITL atomically" {
    var tp = h.policy();
    tp.max_slots = 4;
    tp.reserved_decode_slots = 0;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    var sp = slaPolicy();
    sp.base_step_us = 1_000;
    sp.per_decode_token_us = 2_000;
    var guard = try sc.SlaGuard.init(t.allocator, sp);
    defer guard.deinit();
    var q1 = tenantQuota(1, 3_500, 2);
    q1.max_slots = 2;
    q1.max_kv_pages = 10;
    try guard.registerTenant(q1);
    try guard.registerTenant(tenantQuota(2, 20_000, 0));
    _ = try guard.admitChecked(&table, 2, h.request(10, .prefill));
    _ = try guard.admitChecked(&table, 2, h.request(11, .prefill));
    const snap_a = h.Snapshot.take(&table);
    try t.expectError(error.TenantDecodeReserved, guard.admitChecked(&table, 2, h.request(12, .prefill)));
    try t.expectEqualDeep(snap_a, h.Snapshot.take(&table));
    _ = try guard.admitChecked(&table, 1, h.request(1, .decode));
    const snap_b = h.Snapshot.take(&table);
    try t.expectError(error.DecodeSlaExceeded, guard.admitChecked(&table, 2, h.request(20, .decode)));
    try t.expectEqualDeep(snap_b, h.Snapshot.take(&table));
    var big = h.request(2, .prefill);
    big.kv_pages_held = 6;
    try t.expectError(error.TenantPageQuotaExceeded, guard.admitChecked(&table, 1, big));
    try t.expectError(error.TenantActive, guard.unregisterTenant(1));
    var victims: [4]sc.PreemptReceipt = undefined;
    _ = try guard.preemptChecked(&table, 5, &victims);
    try t.expectEqual(@as(u16, 1), guard.tenantUsage(2).?.active_slots);
    try guard.finishChecked(&table, 1);
    try guard.unregisterTenant(1);
    try t.expect(guard.tenantUsage(1) == null);
}

test "resume ledger preserves committed tokens KV spans and seals across four preempt cycles" {
    var tp = h.policy();
    tp.max_slots = 6;
    tp.max_step_tokens = 8_200;
    tp.prefill_chunk_cap_tokens = 8_192;
    tp.kv_page_capacity = 2_048;
    tp.min_free_kv_pages_for_prefill = 16;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    var ledger = try sc.ResumeLedger.init(t.allocator, 8);
    defer ledger.deinit();
    const stride: u32 = 128;
    const base_offset: u32 = 64;
    var req = h.request(77, .prefill);
    req.total_prompt_tokens = 131_072;
    req.kv_pages_held = 1_024;
    req.exactness_seal = @splat(0x41);
    _ = try table.admit(req);
    const milestones = [_]u64{ 16_384, 49_152, 98_304, 122_880 };
    for (milestones, 0..) |target, cycle| {
        const cur = table.get(77).?.committed_tokens;
        const delta = target - cur;
        const seal: [32]u8 = @splat(@intCast(0x50 + cycle));
        try table.commitTokens(77, delta, seal);
        var receipts: [6]sc.PreemptReceipt = undefined;
        const summary = try ledger.preemptAndCheckpoint(&table, 512, base_offset, stride, &receipts);
        try t.expectEqual(@as(u16, 1), summary.victim_count);
        try t.expect(table.get(77) == null);
        const ckpt = ledger.get(77).?;
        try t.expectEqual(target, ckpt.committed_tokens);
        try t.expectEqual(base_offset, ckpt.kv_span.page_offset);
        try t.expectEqual(@as(u32, 1_024), ckpt.kv_span.committed_pages);
        try t.expectEqual(@as(u32, @intCast(cycle + 1)), ckpt.preempt_count);
        try t.expectEqual(base_offset + 1_024, try ckpt.kv_span.endPageOffset());
        try t.expectError(error.SealMismatch, ledger.resumeIntoTable(&table, 77, 1_024, @splat(0xff), ckpt.generation, 100));
        try t.expectError(error.StaleCheckpoint, ledger.resumeIntoTable(&table, 77, 1_024, seal, ckpt.generation + 1, 100));
        try t.expectError(error.KvPageCoverageShort, ledger.resumeIntoTable(&table, 77, 10, seal, ckpt.generation, 100));
        const resumed = try ledger.resumeIntoTable(&table, 77, 1_024, seal, ckpt.generation, 100 + cycle);
        try t.expectEqual(target, table.slots[resumed.slot_id].?.committed_tokens);
        try t.expectEqualDeep(seal, table.slots[resumed.slot_id].?.exactness_seal);
        try ledger.verifySlotLineage(table.get(77).?);
    }
    try table.commitTokens(77, 131_072 - 122_880, @splat(0x7f));
    try table.transitionToDecode(77);
    try table.finish(77);
    try ledger.completeRequest(77);
    try t.expectEqual(@as(u64, 4), ledger.counters.checkpoints_recorded);
    try t.expectEqual(@as(u64, 4), ledger.counters.resumes_completed);
    try t.expectEqual(@as(u64, 3), ledger.counters.multi_cycle_resumes);
    try t.expectEqual(@as(u16, 0), ledger.active_entries);
}

test "resume ledger rejects regressions drift and full capacity atomically" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var ledger = try sc.ResumeLedger.init(t.allocator, 1);
    defer ledger.deinit();
    _ = try table.admit(h.request(1, .prefill));
    _ = try table.admit(h.request(2, .prefill));
    const table_before = h.Snapshot.take(&table);
    var victims: [6]sc.PreemptReceipt = undefined;
    try t.expectError(error.LedgerFull, ledger.preemptAndCheckpoint(&table, 10, 0, 16, &victims));
    try t.expectEqualDeep(table_before, h.Snapshot.take(&table));
    try t.expectEqual(@as(u16, 0), ledger.active_entries);
    try table.finish(1);
    try table.commitTokens(2, 8, @splat(0x22));
    _ = try ledger.preemptAndCheckpoint(&table, 5, 32, 16, &victims);
    const ckpt = ledger.get(2).?;
    try t.expectError(error.CheckpointParked, ledger.completeRequest(2));
    _ = try ledger.resumeIntoTable(&table, 2, 5, @splat(0x22), ckpt.generation, 50);
    const fake_regress: sc.PreemptReceipt = .{
        .request_id = 2,
        .slot_id = 0,
        .preserved_committed_tokens = 4,
        .released_kv_pages = 5,
        .exactness_seal = @splat(0x22),
    };
    try t.expectError(error.ProgressRegression, ledger.recordPreemption(fake_regress, .prefill, 10, 2, 50, false, 32, 16));
    var drift = fake_regress;
    drift.preserved_committed_tokens = 8;
    try t.expectError(error.KvPageOffsetDrift, ledger.recordPreemption(drift, .prefill, 10, 2, 50, false, 64, 16));
    try t.expectError(error.KvPageStrideMismatch, ledger.recordPreemption(drift, .prefill, 10, 2, 50, false, 32, 32));
    try table.commitTokens(2, 2, @splat(0x23));
    try table.transitionToDecode(2);
    _ = try ledger.preemptAndCheckpoint(&table, 5, 32, 16, &victims);
    const dec_ckpt = ledger.get(2).?;
    _ = try ledger.resumeIntoTable(&table, 2, 5, @splat(0x23), dec_ckpt.generation, 60);
    var phase_reg = drift;
    phase_reg.preserved_committed_tokens = 10;
    try t.expectError(error.PhaseRegression, ledger.recordPreemption(phase_reg, .prefill, 10, 2, 60, false, 32, 16));
}

test "zero-copy relocation planner packs decode first and rolls back bit-exact on hook failure" {
    var tp = h.policy();
    tp.max_slots = 8;
    tp.reserved_decode_slots = 2;
    tp.max_step_tokens = 32;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    _ = try table.admit(h.request(1, .prefill));
    _ = try table.admit(h.request(2, .prefill));
    _ = try table.admit(h.request(3, .decode));
    _ = try table.admit(h.request(4, .prefill));
    _ = try table.admit(h.request(5, .decode));
    try table.finish(2);
    var before_slots: [8]?sc.Slot = undefined;
    @memcpy(&before_slots, table.slots);
    var plan = try sc.planBatchRelocation(t.allocator, &table, .decode_first_dense);
    defer plan.deinit();
    try t.expect(plan.ops.len > 0);
    const Mirror = struct {
        ids: [8]?u64,
        fail_at: usize,
        step: usize = 0,
        fn onOp(self: *@This(), op: sc.RelocationOp) !void {
            if (self.step == self.fail_at) return error.OutOfMemory;
            self.step += 1;
            applyMirror(&self.ids, op);
        }
        fn onUndo(self: *@This(), op: sc.RelocationOp) void {
            applyMirror(&self.ids, op);
        }
        fn applyMirror(ids: *[8]?u64, op: sc.RelocationOp) void {
            switch (op) {
                .move => |m| {
                    ids[m.to] = ids[m.from];
                    ids[m.from] = null;
                },
                .swap => |s| {
                    const tmp = ids[s.slot_a];
                    ids[s.slot_a] = ids[s.slot_b];
                    ids[s.slot_b] = tmp;
                },
            }
        }
    };
    var initial_ids: [8]?u64 = @splat(null);
    for (table.slots, 0..) |entry, i| {
        if (entry) |slot| initial_ids[i] = slot.request_id;
    }
    const before_snap = h.Snapshot.take(&table);
    for (0..plan.ops.len) |fail_idx| {
        var mirror: Mirror = .{ .ids = initial_ids, .fail_at = fail_idx };
        try t.expectError(error.OutOfMemory, sc.applyWithRollback(&plan, &table, &mirror, Mirror.onOp, Mirror.onUndo));
        try t.expectEqualDeep(before_snap, h.Snapshot.take(&table));
        try t.expectEqualDeep(initial_ids, mirror.ids);
    }
    try sc.applyToTable(&plan, &table);
    try sc.verifyRelocationBijection(&before_slots, table.slots, plan.ops, true, true);
    var second = try sc.planBatchRelocation(t.allocator, &table, .decode_first_dense);
    defer second.deinit();
    try t.expectEqual(@as(usize, 0), second.ops.len);
}

test "bijection verifiers detect aliasing write-before-read hazards and metadata drift" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    for (1..5) |id| _ = try table.admit(h.request(id, .prefill));
    try table.finish(1);
    try table.finish(3);
    var before: [6]?sc.Slot = undefined;
    @memcpy(&before, table.slots);
    var moves: [6]sc.SlotMove = undefined;
    const summary = try table.compactDense(&moves);
    try sc.verifyDenseMoves(&before, table.slots, moves[0..summary.move_count]);
    const hazard = [_]sc.SlotMove{
        .{ .request_id = 2, .from = 1, .to = 0 },
        .{ .request_id = 4, .from = 0, .to = 1 },
    };
    try t.expectError(error.WriteBeforeReadHazard, sc.verifyDenseMoves(&before, table.slots, &hazard));
    const alias = [_]sc.SlotMove{
        .{ .request_id = 2, .from = 1, .to = 0 },
        .{ .request_id = 4, .from = 3, .to = 0 },
    };
    try t.expectError(error.SlotAliasing, sc.verifyDenseMoves(&before, table.slots, &alias));
    var drifted: [6]?sc.Slot = undefined;
    @memcpy(&drifted, table.slots);
    drifted[0].?.committed_tokens = 999;
    try t.expectError(error.MetadataMismatch, sc.verifyDenseMoves(&before, &drifted, moves[0..summary.move_count]));
}

fn controllersAllocScenario(allocator: std.mem.Allocator) !void {
    var table = try sc.SlotTable.init(allocator, h.policy());
    defer table.deinit();
    var guard = try sc.SlaGuard.init(allocator, slaPolicy());
    defer guard.deinit();
    var ledger = try sc.ResumeLedger.init(allocator, 6);
    defer ledger.deinit();
    try guard.registerTenant(tenantQuota(1, 10_000, 1));
    _ = try guard.admitChecked(&table, 1, h.request(1, .prefill));
    _ = try guard.admitChecked(&table, 1, h.request(2, .decode));
    var actions: [6]sc.StepAction = undefined;
    _ = try guard.planSlaGuardedStep(&table, &actions);
    var plan = try sc.planBatchRelocation(allocator, &table, .decode_first_dense);
    defer plan.deinit();
    try sc.applyToTable(&plan, &table);
    var victims: [6]sc.PreemptReceipt = undefined;
    _ = try ledger.preemptAndCheckpoint(&table, 5, 0, 16, &victims);
}

test "allocation failures are leak free across sla guard ledger and relocation planner" {
    try t.checkAllAllocationFailures(t.allocator, controllersAllocScenario, .{});
}
